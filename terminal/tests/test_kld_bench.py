#!/usr/bin/env python3
"""Unit tests for kld_bench.py and STPK inspection in logits_dump.py."""
from __future__ import annotations

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

TERMINAL_DIR = pathlib.Path(__file__).resolve().parents[1]
TOOLS_DIR = TERMINAL_DIR / "tools"
REPO_ROOT = TERMINAL_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import kld_bench  # noqa: E402
import logits_dump  # noqa: E402


def _make_dense_logits_and_stpk(
    rng: np.random.Generator,
    n_pos: int,
    n_vocab: int,
    top_k: int,
    noise_sigma: float = 0.0,
    base_logits: np.ndarray | None = None,
) -> tuple[np.ndarray, kld_bench.StpkHeader, list[kld_bench.StpkRecord]]:
    if base_logits is None:
        dense = rng.normal(-4.0, 1.5, size=(n_pos, n_vocab)).astype(np.float32)
        # Create realistic LLM-like peaked distributions so Top-K captures >99% mass
        for i in range(n_pos):
            dense[i, (i * 17) % n_vocab] = 8.5
            dense[i, (i * 31 + 3) % n_vocab] = 7.2
            for j in range(1, 20):
                dense[i, (i * 17 + j * 13) % n_vocab] = 5.0 - 0.25 * j
    else:
        dense = (base_logits + rng.normal(0.0, noise_sigma, size=base_logits.shape)).astype(np.float32)

    records: list[kld_bench.StpkRecord] = []
    for pos in range(n_pos):
        row = dense[pos].astype(np.float64)
        m = float(np.max(row))
        lse = m + math.log(float(np.sum(np.exp(row - m))))
        logps = row - lse
        # Descending sort, ties broken by smallest index
        order = np.lexsort((np.arange(n_vocab), -row))[:top_k]
        tk_ids = order.astype(np.int64)
        tk_lps = logps[order].astype(np.float64)
        tail = max(0.0, 1.0 - float(np.sum(np.exp(tk_lps))))
        tgt_id = (pos * 17) % n_vocab
        records.append(
            kld_bench.StpkRecord(
                pos=pos,
                token_id=(pos + 1) % n_vocab,
                target_token_id=tgt_id,
                target_logp=float(logps[tgt_id]),
                logsumexp=float(lse),
                tail_mass=float(tail),
                topk_ids=tk_ids,
                topk_logps=tk_lps,
            )
        )
    hdr = kld_bench.StpkHeader(1, 64, top_k, n_vocab, n_pos, 3, 24 + 8 * top_k, 0)
    return dense, hdr, records


class TestKldBench(unittest.TestCase):
    def test_stpk_roundtrip_and_logits_dump_inspection(self):
        rng = np.random.default_rng(1234)
        _, hdr, recs = _make_dense_logits_and_stpk(rng, n_pos=6, n_vocab=512, top_k=32)
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "trace.stpk"
            kld_bench.write_stpk(p, hdr, recs)
            self.assertTrue(logits_dump.is_stpk(str(p)))
            read_hdr, read_recs = logits_dump.stpk_records(str(p))
            self.assertEqual(read_hdr["top_k"], 32)
            self.assertEqual(read_hdr["n_vocab"], 512)
            self.assertEqual(len(read_recs), 6)
            self.assertEqual(read_recs[2]["pos"], 2)
            self.assertEqual(list(read_recs[2]["topk_ids"]), recs[2].topk_ids.tolist())
            self.assertEqual(logits_dump.main([str(p)]), 0)
            self.assertEqual(logits_dump.main([str(p), "--rows"]), 0)

    def test_ref_vs_ref_zero_kld_and_bucketed_math(self):
        rng = np.random.default_rng(5678)
        # Span across all 3 buckets: 0-4K, 4-16K, 16-32K using custom positions
        positions = [0, 100, 4096, 8000, 16384, 24000]
        n_vocab, top_k = 1024, 64
        _, hdr, recs = _make_dense_logits_and_stpk(rng, n_pos=len(positions), n_vocab=n_vocab, top_k=top_k)
        for idx, pos in enumerate(positions):
            recs[idx].pos = pos

        with tempfile.TemporaryDirectory() as td:
            ref_p = pathlib.Path(td) / "ref.stpk"
            kld_bench.write_stpk(ref_p, hdr, recs)
            res = kld_bench.score_pair(ref_p, ref_p)
            self.assertEqual(res["n_records"], len(positions))
            for bname, exp_max_pos in (("0-4K", 0), ("4-16K", 4096), ("16-32K", 16384), ("overall", 0)):
                b = res["buckets"][bname]
                self.assertEqual(b["count"], 2 if bname != "overall" else 6)
                self.assertEqual(b["mean_kld"], 0.0)
                self.assertEqual(b["max_kld"], 0.0)
                self.assertEqual(b["max_kld_pos"], exp_max_pos)
                self.assertAlmostEqual(b["top1_agree_pct"], 100.0, places=12)
                self.assertAlmostEqual(b["delta_ppl"], 0.0, places=12)

    def test_disjoint_topk_gibbs_safe_vs_dense_kl_py(self):
        rng = np.random.default_rng(9999)
        n_vocab, top_k, n_pos = 2048, 128, 32
        ref_dense, hdr_r, recs_r = _make_dense_logits_and_stpk(rng, n_pos=n_pos, n_vocab=n_vocab, top_k=top_k)
        cand_dense, hdr_c, recs_c = _make_dense_logits_and_stpk(
            rng, n_pos=n_pos, n_vocab=n_vocab, top_k=top_k, noise_sigma=0.35, base_logits=ref_dense
        )
        # Force disjoint top-1/top-k entries on position 0 to exercise S_P \ S_Q path
        cand_dense[0, recs_r[0].topk_ids[0]] -= 12.0
        row0 = cand_dense[0].astype(np.float64)
        m0 = float(np.max(row0))
        lse0 = m0 + math.log(float(np.sum(np.exp(row0 - m0))))
        lp0 = row0 - lse0
        ord0 = np.lexsort((np.arange(n_vocab), -row0))[:top_k]
        recs_c[0].topk_ids = ord0.astype(np.int64)
        recs_c[0].topk_logps = lp0[ord0].astype(np.float64)
        recs_c[0].tail_mass = max(0.0, 1.0 - float(np.sum(np.exp(recs_c[0].topk_logps))))
        recs_c[0].target_logp = float(lp0[recs_c[0].target_token_id])

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            ref_raw = td_p / "ref.f32"
            cand_raw = td_p / "cand.f32"
            ref_stpk = td_p / "ref.stpk"
            cand_stpk = td_p / "cand.stpk"
            ref_dense.tofile(ref_raw)
            cand_dense.tofile(cand_raw)
            kld_bench.write_stpk(ref_stpk, hdr_r, recs_r)
            kld_bench.write_stpk(cand_stpk, hdr_c, recs_c)

            dense_kls, _ = kld_bench.dense_kl_from_raw(ref_raw, cand_raw, n_vocab)
            res = kld_bench.score_pair(ref_stpk, cand_stpk)
            sparse_mean = res["buckets"]["overall"]["mean_kld"]
            dense_mean = float(np.mean(dense_kls))
            self.assertGreater(sparse_mean, 0.0)
            self.assertLess(abs(sparse_mean - dense_mean), 0.02)

            # On non-disjoint rows (1..31), sparse KLD closely tracks dense KLD
            for idx in range(1, n_pos):
                sk = kld_bench.sparse_kld_pos(recs_r[idx], recs_c[idx], n_vocab)
                self.assertGreaterEqual(sk, 0.0)
                self.assertLess(abs(sk - dense_kls[idx]), 5e-3)

    def test_alignment_mismatch_raises(self):
        rng = np.random.default_rng(42)
        _, hdr, recs1 = _make_dense_logits_and_stpk(rng, n_pos=4, n_vocab=256, top_k=16)
        _, _, recs2 = _make_dense_logits_and_stpk(rng, n_pos=4, n_vocab=256, top_k=16)
        recs2[2].target_token_id += 1
        with tempfile.TemporaryDirectory() as td:
            p1 = pathlib.Path(td) / "a.stpk"
            p2 = pathlib.Path(td) / "b.stpk"
            kld_bench.write_stpk(p1, hdr, recs1)
            kld_bench.write_stpk(p2, hdr, recs2)
            with self.assertRaises(ValueError):
                kld_bench.score_pair(p1, p2)

    def test_length_mismatch_raises(self):
        rng = np.random.default_rng(7)
        _, hdr_n1, recs_n1 = _make_dense_logits_and_stpk(rng, n_pos=5, n_vocab=256, top_k=16)
        _, hdr_n, recs_n = _make_dense_logits_and_stpk(rng, n_pos=4, n_vocab=256, top_k=16)
        for i in range(4):
            recs_n[i] = recs_n1[i]
        with tempfile.TemporaryDirectory() as td:
            p_n1 = pathlib.Path(td) / "n1.stpk"
            p_n = pathlib.Path(td) / "n.stpk"
            kld_bench.write_stpk(p_n1, hdr_n1, recs_n1)
            kld_bench.write_stpk(p_n, hdr_n, recs_n)
            # Both len(ref) == len(cand) + 1 and len(cand) == len(ref) + 1 must raise ValueError
            with self.assertRaises(ValueError):
                kld_bench.score_pair(p_n1, p_n)
            with self.assertRaises(ValueError):
                kld_bench.score_pair(p_n, p_n1)

            # Also verify zip_longest catches stream mismatch even when headers claim equal n_records
            p_n_spoof = pathlib.Path(td) / "n_spoof.stpk"
            raw = bytearray(p_n.read_bytes())
            struct.pack_into("<I", raw, 20, 5)
            p_n_spoof.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                kld_bench.score_pair(p_n1, p_n_spoof)
            with self.assertRaises(ValueError):
                kld_bench.score_pair(p_n_spoof, p_n1)

    def test_truncated_and_unclosed_stpk_raise(self):
        rng = np.random.default_rng(11)
        _, hdr, recs = _make_dense_logits_and_stpk(rng, n_pos=7, n_vocab=256, top_k=16)
        rec_bytes = 24 + 8 * 16
        with tempfile.TemporaryDirectory() as td:
            p_full = pathlib.Path(td) / "full.stpk"
            kld_bench.write_stpk(p_full, hdr, recs)
            full_bytes = p_full.read_bytes()

            # Clean-boundary-truncated: hdr.n_records=7, actual=4
            p_trunc = pathlib.Path(td) / "trunc.stpk"
            p_trunc.write_bytes(full_bytes[: 64 + 4 * rec_bytes])
            with self.assertRaises(ValueError):
                _, it = kld_bench.iter_stpk(p_trunc)
                list(it)
            with self.assertRaises(ValueError):
                kld_bench.score_pair(p_trunc, p_trunc)

            # Unclosed/crashed non-empty file: hdr.n_records=0, actual=7
            p_unclosed = pathlib.Path(td) / "unclosed.stpk"
            raw = bytearray(full_bytes)
            struct.pack_into("<I", raw, 20, 0)
            p_unclosed.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                _, it = kld_bench.iter_stpk(p_unclosed)
                list(it)
            with self.assertRaises(ValueError):
                kld_bench.score_pair(p_unclosed, p_unclosed)

    def test_format_score_markdown_without_targets(self):
        rng = np.random.default_rng(23)
        _, hdr, recs = _make_dense_logits_and_stpk(rng, n_pos=3, n_vocab=256, top_k=16)
        for rec in recs:
            rec.target_token_id = -1
            rec.target_logp = float("-inf")
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "notgt.stpk"
            kld_bench.write_stpk(p, hdr, recs)
            res = kld_bench.score_pair(p, p)
            self.assertIsNone(res["buckets"]["0-4K"]["ref_ppl"])
            self.assertIsNone(res["buckets"]["0-4K"]["ppl"])
            self.assertIsNone(res["buckets"]["0-4K"]["rel_ppl_pct"])
            md = kld_bench.format_score_markdown([("notgt", res)], ["0-4K", "overall"])
            self.assertIn("| N/A | N/A | N/A |", md)

    def test_dense_kl_from_raw_cand_neginf_on_ref_finite(self):
        ref = np.array([[2.0, 0.0, -np.inf, -np.inf]], dtype=np.float32)
        cand = np.array([[2.0, -np.inf, -np.inf, -np.inf]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p_ref = pathlib.Path(td) / "ref.f32"
            p_cand = pathlib.Path(td) / "cand.f32"
            ref.tofile(p_ref)
            cand.tofile(p_cand)
            kls, top1s = kld_bench.dense_kl_from_raw(p_ref, p_cand, 4)
            self.assertEqual(len(kls), 1)
            self.assertTrue(math.isfinite(kls[0]))
            self.assertGreater(kls[0], 0.0)
            self.assertEqual(top1s, [True])

    def test_deterministic_corpus_text(self):
        t1, s1 = kld_bench.build_corpus_text(REPO_ROOT)
        t2, s2 = kld_bench.build_corpus_text(REPO_ROOT)
        self.assertEqual(t1, t2)
        self.assertEqual(s1, s2)
        self.assertGreater(len(t1), 100_000)
        self.assertEqual(json.dumps(s1), json.dumps(s2))


if __name__ == "__main__":
    unittest.main()
