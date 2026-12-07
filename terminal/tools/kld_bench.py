#!/usr/bin/env python3
"""Streaming 8K-32K long-context bucketed KLD / PPL / Top-1 benchmark tool (F6).

Subcommands:
    build-corpus   Build a deterministic repo code+doc corpus tokenized via GGUF tokenizer
    score          Compute bucketed (0-4K, 4-16K, 16-32K, overall) Mean KLD, PPL, Top-1 Agree
    dense-check    Compare sparse STPK KLD against full-vocab dense float32 KLD (kl.py formula)
    sweep          Orchestrate poly_logits_dump across an arm matrix and emit summary.md/json

Uses stdlib + numpy + regex (for GGUF tokenizer) only — zero scipy dependency.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import pathlib
import shlex
import struct
import subprocess
import sys
import time
from typing import Iterator

import numpy as np

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]

STPK_MAGIC = b"STPK"
STPK_VERSION = 1
STPK_HEADER_BYTES = 64
STPK_HEADER_STRUCT = struct.Struct("<4sIIIIIIIQ24s")
STPK_REC_PREFIX = struct.Struct("<Iiifff")

DEFAULT_BUCKETS = (
    ("0-4K", 0, 4096),
    ("4-16K", 4096, 16384),
    ("16-32K", 16384, 32768),
)

# Fixed, sorted manifest of real repository C++/CUDA, Python, and doc files for reproducible 32K+ corpora.
CORPUS_SOURCE_RELPATHS = (
    "README.md",
    "docs/BENCHMARK_PROTOCOL.md",
    "engine/src/poly/engine.hpp",
    "engine/src/poly/engine.cpp",
    "engine/src/poly/inkling2.cpp",
    "engine/src/poly/kernels.cu",
    "engine/src/poly/qwen35.cpp",
    "engine/src/poly/gemma4.cpp",
    "terminal/serve/server.py",
    "terminal/tools/strata_tokenizer.py",
    "terminal/tools/canonical_xcheck.py",
)


@dataclasses.dataclass(frozen=True)
class StpkHeader:
    version: int
    header_bytes: int
    top_k: int
    n_vocab: int
    n_records: int
    flags: int
    record_bytes: int
    eval_start_pos: int


@dataclasses.dataclass
class StpkRecord:
    pos: int
    token_id: int
    target_token_id: int
    target_logp: float
    logsumexp: float
    tail_mass: float
    topk_ids: np.ndarray
    topk_logps: np.ndarray


def read_stpk_header(f) -> StpkHeader:
    head = f.read(STPK_HEADER_BYTES)
    if len(head) < STPK_HEADER_BYTES:
        raise ValueError("truncated STPK header")
    magic, version, hbytes, top_k, n_vocab, n_records, flags, rec_bytes, start_pos, _ = STPK_HEADER_STRUCT.unpack(head)
    if magic != STPK_MAGIC:
        raise ValueError(f"invalid STPK magic {magic!r}")
    if version != STPK_VERSION or hbytes < STPK_HEADER_BYTES or top_k <= 0 or n_vocab <= 0:
        raise ValueError(f"invalid STPK header: version={version}, hbytes={hbytes}, top_k={top_k}, n_vocab={n_vocab}")
    if rec_bytes != 24 + 8 * top_k:
        raise ValueError(f"record_bytes mismatch: got {rec_bytes}, expected {24 + 8 * top_k}")
    if hbytes > STPK_HEADER_BYTES:
        f.seek(hbytes)
    return StpkHeader(version, hbytes, top_k, n_vocab, n_records, flags, rec_bytes, start_pos)


class _StpkStream:
    def __init__(self, path: str | pathlib.Path, hdr: StpkHeader, f) -> None:
        self._path = path
        self._hdr = hdr
        self._f = f
        self._count = 0
        self._done = False

    def __iter__(self) -> _StpkStream:
        return self

    def __next__(self) -> StpkRecord:
        if self._f is None or self._done:
            raise StopIteration
        rec_bytes = self._hdr.record_bytes
        k = self._hdr.top_k
        try:
            buf = self._f.read(rec_bytes)
            if not buf:
                self._done = True
                if self._hdr.n_records != self._count:
                    raise ValueError(
                        f"{self._path}: STPK header n_records={self._hdr.n_records} "
                        f"does not match actual records={self._count}"
                    )
                raise StopIteration
            if len(buf) < rec_bytes:
                raise ValueError(f"{self._path}: truncated STPK record ({len(buf)} < {rec_bytes} bytes)")
            pos, tok_id, tgt_id, tgt_lp, lse, tail = STPK_REC_PREFIX.unpack_from(buf, 0)
            ids = np.frombuffer(buf, dtype="<i4", count=k, offset=24).astype(np.int64, copy=True)
            lps = np.frombuffer(buf, dtype="<f4", count=k, offset=24 + 4 * k).astype(np.float64, copy=True)
            self._count += 1
            return StpkRecord(pos, tok_id, tgt_id, float(tgt_lp), float(lse), float(tail), ids, lps)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._f is not None:
            try:
                self._f.close()
            finally:
                self._f = None

    def __del__(self) -> None:
        self.close()


def iter_stpk(path: str | pathlib.Path) -> tuple[StpkHeader, Iterator[StpkRecord]]:
    """Open an STPK v1 file and stream records in O(K) memory."""
    f = open(path, "rb")
    try:
        hdr = read_stpk_header(f)
    except Exception:
        f.close()
        raise

    return hdr, _StpkStream(path, hdr, f)


def write_stpk(path: str | pathlib.Path, hdr: StpkHeader, records: list[StpkRecord]) -> None:
    """Write an STPK v1 binary trace (mainly for tests and synthetic fixtures)."""
    rec_bytes = 24 + 8 * hdr.top_k
    with open(path, "wb") as f:
        f.write(
            STPK_HEADER_STRUCT.pack(
                STPK_MAGIC,
                STPK_VERSION,
                STPK_HEADER_BYTES,
                hdr.top_k,
                hdr.n_vocab,
                len(records),
                hdr.flags,
                rec_bytes,
                hdr.eval_start_pos,
                b"\x00" * 24,
            )
        )
        for rec in records:
            if len(rec.topk_ids) != hdr.top_k or len(rec.topk_logps) != hdr.top_k:
                raise ValueError("record top_k length mismatch")
            f.write(
                STPK_REC_PREFIX.pack(
                    int(rec.pos),
                    int(rec.token_id),
                    int(rec.target_token_id),
                    float(rec.target_logp),
                    float(rec.logsumexp),
                    float(rec.tail_mass),
                )
            )
            f.write(np.asarray(rec.topk_ids, dtype="<i4").tobytes())
            f.write(np.asarray(rec.topk_logps, dtype="<f4").tobytes())


def sparse_kld_pos(ref: StpkRecord, cand: StpkRecord, n_vocab: int) -> float:
    """Gibbs-safe float64 KL(P_ref || Q_cand) on Top-K support + coarse-grained residual tail."""
    eps = 1e-15

    r_mask = (ref.topk_ids >= 0) & np.isfinite(ref.topk_logps)
    r_ids = ref.topk_ids[r_mask]
    r_lps = ref.topk_logps[r_mask]
    if len(r_ids) == 0:
        return 0.0

    c_mask = (cand.topk_ids >= 0) & np.isfinite(cand.topk_logps)
    c_ids = cand.topk_ids[c_mask]
    c_lps = cand.topk_logps[c_mask]
    if len(c_ids) == 0:
        return float("inf")

    p_top = np.exp(r_lps)
    r_p = max(0.0, 1.0 - float(p_top.sum()))

    q_top = np.exp(c_lps)
    r_q = max(0.0, 1.0 - float(q_top.sum()))
    q_min = float(np.exp(np.min(c_lps)))
    rem_vocab = max(1, int(n_vocab) - len(c_ids))
    q_miss = max(eps, min(q_min, max(r_q, 0.0) / rem_vocab))
    log_q_miss = math.log(q_miss)

    # Fast exact check when ref and cand share identical Top-K IDs in the same order
    if len(r_ids) == len(c_ids) and np.array_equal(r_ids, c_ids):
        lq_on_sp = c_lps
        q_on_sp = q_top
    else:
        cand_map = {int(tid): float(lp) for tid, lp in zip(c_ids.tolist(), c_lps.tolist())}
        lq_on_sp = np.empty_like(r_lps)
        q_on_sp = np.empty_like(r_lps)
        for idx, tid in enumerate(r_ids.tolist()):
            lp = cand_map.get(tid)
            if lp is not None:
                lq_on_sp[idx] = lp
                q_on_sp[idx] = math.exp(lp)
            else:
                lq_on_sp[idx] = log_q_miss
                q_on_sp[idx] = q_miss

    dkl = float(np.sum(p_top * (r_lps - lq_on_sp)))
    if r_p > 1e-12:
        q_tail = max(eps, 1.0 - float(q_on_sp.sum()))
        dkl += r_p * math.log(r_p / q_tail)
    return max(0.0, dkl)


@dataclasses.dataclass
class BucketAcc:
    name: str
    lo: int
    hi: int
    n: int = 0
    sum_kld: float = 0.0
    max_kld: float = 0.0
    max_kld_pos: int = -1
    top1_same: int = 0
    ref_nll_sum: float = 0.0
    ref_nll_n: int = 0
    cand_nll_sum: float = 0.0
    cand_nll_n: int = 0

    def add(self, pos: int, kld: float, top1_eq: bool, r_tgt_lp: float, c_tgt_lp: float, has_target: bool) -> None:
        self.n += 1
        self.sum_kld += kld
        if self.n == 1 or kld > self.max_kld:
            self.max_kld = kld
            self.max_kld_pos = pos
        if top1_eq:
            self.top1_same += 1
        if has_target:
            if math.isfinite(r_tgt_lp):
                self.ref_nll_sum += -r_tgt_lp
            else:
                self.ref_nll_sum += 50.0
            self.ref_nll_n += 1
            if math.isfinite(c_tgt_lp):
                self.cand_nll_sum += -c_tgt_lp
            else:
                self.cand_nll_sum += 50.0
            self.cand_nll_n += 1

    def summary(self) -> dict:
        if self.n == 0:
            return {
                "bucket": self.name,
                "count": 0,
                "mean_kld": None,
                "max_kld": None,
                "max_kld_pos": None,
                "top1_agree_pct": None,
                "ref_ppl": None,
                "ppl": None,
                "delta_ppl": None,
                "rel_ppl_pct": None,
            }
        ref_ppl = math.exp(self.ref_nll_sum / self.ref_nll_n) if self.ref_nll_n > 0 else None
        cand_ppl = math.exp(self.cand_nll_sum / self.cand_nll_n) if self.cand_nll_n > 0 else None
        delta_ppl = (cand_ppl - ref_ppl) if (cand_ppl is not None and ref_ppl is not None) else None
        rel_ppl_pct = (100.0 * delta_ppl / ref_ppl) if (delta_ppl is not None and ref_ppl and ref_ppl > 0.0) else None
        return {
            "bucket": self.name,
            "count": self.n,
            "mean_kld": self.sum_kld / self.n,
            "max_kld": self.max_kld,
            "max_kld_pos": self.max_kld_pos,
            "top1_agree_pct": 100.0 * self.top1_same / self.n,
            "ref_ppl": ref_ppl,
            "ppl": cand_ppl,
            "delta_ppl": delta_ppl,
            "rel_ppl_pct": rel_ppl_pct,
        }


def parse_buckets(spec: str | None) -> list[tuple[str, int, int]]:
    if not spec:
        return list(DEFAULT_BUCKETS)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, lo_s, hi_s = part.split(":")
        out.append((name.strip(), int(lo_s), int(hi_s)))
    return out


def score_pair(
    ref_path: str | pathlib.Path,
    cand_path: str | pathlib.Path,
    buckets: list[tuple[str, int, int]] | None = None,
) -> dict:
    """Stream ref & cand STPK files and compute bucketed KLD / PPL / Top-1 metrics."""
    b_defs = buckets if buckets is not None else list(DEFAULT_BUCKETS)
    accs = [BucketAcc(name, lo, hi) for name, lo, hi in b_defs]
    overall = BucketAcc("overall", 0, 1 << 60)

    r_hdr, r_iter = iter_stpk(ref_path)
    c_hdr, c_iter = iter_stpk(cand_path)
    try:
        if r_hdr.n_vocab != c_hdr.n_vocab:
            raise ValueError(f"n_vocab mismatch: ref={r_hdr.n_vocab} vs cand={c_hdr.n_vocab} ({cand_path})")
        if r_hdr.n_records != c_hdr.n_records:
            raise ValueError(
                f"n_records mismatch: ref={r_hdr.n_records} ({ref_path}) vs cand={c_hdr.n_records} ({cand_path})"
            )

        n_seen = 0
        for r_rec, c_rec in itertools.zip_longest(r_iter, c_iter, fillvalue=None):
            if r_rec is None:
                raise ValueError(f"cand ({cand_path}) has more records than ref ({ref_path}) at index {n_seen}")
            if c_rec is None:
                raise ValueError(f"ref ({ref_path}) has more records than cand ({cand_path}) at index {n_seen}")
            if r_rec.pos != c_rec.pos:
                raise ValueError(f"position mismatch at index {n_seen}: ref={r_rec.pos} vs cand={c_rec.pos}")
            if r_rec.target_token_id != c_rec.target_token_id:
                raise ValueError(
                    f"target_token_id mismatch at pos {r_rec.pos}: ref={r_rec.target_token_id} vs cand={c_rec.target_token_id}"
                )
            kld = sparse_kld_pos(r_rec, c_rec, r_hdr.n_vocab)
            r_top1 = int(r_rec.topk_ids[0]) if len(r_rec.topk_ids) > 0 else -1
            c_top1 = int(c_rec.topk_ids[0]) if len(c_rec.topk_ids) > 0 else -1
            top1_eq = r_top1 == c_top1
            has_tgt = r_rec.target_token_id >= 0

            overall.add(r_rec.pos, kld, top1_eq, r_rec.target_logp, c_rec.target_logp, has_tgt)
            for acc in accs:
                if acc.lo <= r_rec.pos < acc.hi:
                    acc.add(r_rec.pos, kld, top1_eq, r_rec.target_logp, c_rec.target_logp, has_tgt)
            n_seen += 1
    finally:
        r_iter.close()
        c_iter.close()

    return {
        "ref": str(ref_path),
        "cand": str(cand_path),
        "n_vocab": r_hdr.n_vocab,
        "top_k_ref": r_hdr.top_k,
        "top_k_cand": c_hdr.top_k,
        "n_records": n_seen,
        "buckets": {acc.name: acc.summary() for acc in (*accs, overall)},
    }


def format_score_markdown(results: list[tuple[str, dict]], bucket_names: list[str]) -> str:
    lines = [
        "| Arm | Bucket | Count | Mean KLD | Max Pos KLD | Top-1 Agree (%) | Ref PPL | Cand PPL | dPPL (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, res in results:
        for bname in bucket_names:
            b = res["buckets"].get(bname)
            if not b or b["count"] == 0:
                continue
            ref_ppl_s = f"{b['ref_ppl']:.4f}" if b["ref_ppl"] is not None else "N/A"
            cand_ppl_s = f"{b['ppl']:.4f}" if b["ppl"] is not None else "N/A"
            dppl_s = f"{b['rel_ppl_pct']:+.3f}%" if b["rel_ppl_pct"] is not None else "N/A"
            lines.append(
                f"| {label} | {bname} | {b['count']} | {b['mean_kld']:.6e} | "
                f"{b['max_kld']:.4e} (@{b['max_kld_pos']}) | {b['top1_agree_pct']:.2f}% | "
                f"{ref_ppl_s} | {cand_ppl_s} | {dppl_s} |"
            )
    return "\n".join(lines) + "\n"


def build_corpus_text(repo_root: pathlib.Path, relpaths: tuple[str, ...] = CORPUS_SOURCE_RELPATHS) -> tuple[str, list[dict]]:
    chunks = []
    sources = []
    for rel in relpaths:
        p = repo_root / rel
        if not p.is_file():
            continue
        raw = p.read_bytes()
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        sources.append({"path": rel, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        chunks.append(f"# === FILE: {rel} ===\n{text}\n")
    if not chunks:
        raise FileNotFoundError(f"no corpus source files found under {repo_root}")
    return "".join(chunks), sources


def cmd_build_corpus(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(TOOLS_DIR))
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer

    repo_root = pathlib.Path(args.repo).resolve()
    model_path = pathlib.Path(args.model).resolve()
    md = GGUFFile(model_path).metadata
    tok = Tokenizer.from_gguf(model_path)

    base_text, sources = build_corpus_text(repo_root)
    ids: list[int] = []
    add_bos = bool(md.get("tokenizer.ggml.add_bos_token", False))
    bos_id = md.get("tokenizer.ggml.bos_token_id")
    if add_bos and bos_id is not None:
        ids.append(int(bos_id))

    part = 0
    while len(ids) < args.tokens:
        segment = base_text if part == 0 else f"\n# === PART: {part} ===\n{base_text}"
        ids.extend(tok.encode(segment, parse_special=False))
        part += 1

    ids = ids[: args.tokens]
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = ",".join(str(x) for x in ids) + "\n"
    out_path.write_text(payload, encoding="utf-8")

    corpus_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    meta = {
        "model": str(model_path.name),
        "arch": md.get("general.architecture"),
        "vocab_size": len(tok.tokens),
        "n_tokens": len(ids),
        "corpus_sha256": corpus_sha256,
        "add_bos_token": add_bos,
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "sources": sources,
    }
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(ids)} tokens to {out_path} (corpus_sha256={corpus_sha256}, meta={meta_path})")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    b_defs = parse_buckets(args.buckets)
    bucket_names = [b[0] for b in b_defs] + ["overall"]
    labels = args.label or []
    results: list[tuple[str, dict]] = []
    for idx, cand in enumerate(args.cand):
        lbl = labels[idx] if idx < len(labels) else pathlib.Path(cand).stem
        res = score_pair(args.ref, cand, b_defs)
        results.append((lbl, res))

    md = format_score_markdown(results, bucket_names)
    sys.stdout.write(md)

    if args.md:
        pathlib.Path(args.md).write_text(md, encoding="utf-8")
    if args.json:
        out_obj = {"ref": str(args.ref), "arms": [{"label": lbl, **res} for lbl, res in results]}
        pathlib.Path(args.json).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    return 0


def dense_kl_from_raw(ref_raw: pathlib.Path, cand_raw: pathlib.Path, n_vocab: int) -> tuple[list[float], list[bool]]:
    """Exact full-vocab kl.py formula across multi-row raw float32 logit files."""
    a_all = np.fromfile(ref_raw, dtype=np.float32)
    b_all = np.fromfile(cand_raw, dtype=np.float32)
    if a_all.size != b_all.size or a_all.size % n_vocab != 0:
        raise ValueError(f"raw shape mismatch: a={a_all.size}, b={b_all.size}, n_vocab={n_vocab}")
    rows = a_all.size // n_vocab
    a_mat = a_all.reshape(rows, n_vocab).astype(np.float64)
    b_mat = b_all.reshape(rows, n_vocab).astype(np.float64)
    kls: list[float] = []
    top1s: list[bool] = []
    for r in range(rows):
        a = a_mat[r]
        b = b_mat[r]
        finite_a = np.isfinite(a)
        if not np.any(finite_a):
            kls.append(0.0)
            top1s.append(not np.any(np.isfinite(b)))
            continue
        finite_b = np.isfinite(b)
        if not np.any(finite_b):
            kls.append(float("inf"))
            top1s.append(False)
            continue
        af = a[finite_a]
        ma = af.max()
        la = af - ma - np.log(np.exp(af - ma).sum())
        pa = np.exp(la)

        bf_all = b[finite_b]
        mb = bf_all.max()
        lse_b = mb + np.log(np.exp(bf_all - mb).sum())

        bf_on_a = b[finite_a]
        lb_on_a = np.where(np.isfinite(bf_on_a), bf_on_a - lse_b, math.log(1e-15))
        kls.append(max(0.0, float((pa * (la - lb_on_a)).sum())))

        a_top = int(np.flatnonzero(finite_a)[int(np.argmax(af))])
        b_top = int(np.flatnonzero(finite_b)[int(np.argmax(bf_all))])
        top1s.append(a_top == b_top)
    return kls, top1s


def cmd_dense_check(args: argparse.Namespace) -> int:
    r_hdr, r_it = iter_stpk(args.ref_stpk)
    c_hdr, c_it = iter_stpk(args.cand_stpk)
    try:
        n_vocab = args.vocab or r_hdr.n_vocab
        if r_hdr.n_vocab != n_vocab or c_hdr.n_vocab != n_vocab:
            raise ValueError(f"vocab mismatch: stpk ref={r_hdr.n_vocab}, cand={c_hdr.n_vocab}, expected={n_vocab}")
        if r_hdr.n_records != c_hdr.n_records:
            raise ValueError(f"n_records mismatch: stpk ref={r_hdr.n_records} vs cand={c_hdr.n_records}")

        dense_kls, dense_top1 = dense_kl_from_raw(pathlib.Path(args.ref_raw), pathlib.Path(args.cand_raw), n_vocab)
        sparse_kls = []
        sparse_top1 = []
        for idx, (r_rec, c_rec) in enumerate(itertools.zip_longest(r_it, c_it, fillvalue=None)):
            if r_rec is None or c_rec is None:
                raise ValueError(f"STPK length mismatch in dense-check at index {idx}")
            sparse_kls.append(sparse_kld_pos(r_rec, c_rec, n_vocab))
            sparse_top1.append(int(r_rec.topk_ids[0]) == int(c_rec.topk_ids[0]))
    finally:
        r_it.close()
        c_it.close()

    if len(dense_kls) != len(sparse_kls):
        raise ValueError(f"row count mismatch: dense={len(dense_kls)} vs sparse={len(sparse_kls)}")

    diffs = [abs(d - s) for d, s in zip(dense_kls, sparse_kls)]
    top1_match = sum(1 for d, s in zip(dense_top1, sparse_top1) if d == s)
    mean_d = float(np.mean(dense_kls))
    mean_s = float(np.mean(sparse_kls))
    max_diff = max(diffs, default=0.0)
    mean_diff = float(np.mean(diffs))
    print(
        f"dense-check ({len(dense_kls)} rows, V={n_vocab}, K={r_hdr.top_k}): "
        f"dense_mean_kld={mean_d:.6e}, sparse_mean_kld={mean_s:.6e}, "
        f"mean_abs_diff={mean_diff:.6e}, max_abs_diff={max_diff:.6e}, "
        f"top1_parity={top1_match}/{len(dense_top1)}"
    )
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    matrix_path = pathlib.Path(args.matrix)
    spec = json.loads(matrix_path.read_text(encoding="utf-8"))
    arms = spec if isinstance(spec, list) else spec["arms"]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b_defs = parse_buckets(args.buckets)
    bucket_names = [b[0] for b in b_defs] + ["overall"]

    arm_outputs: dict[str, pathlib.Path] = {}
    arm_meta: dict[str, dict] = {}
    for arm in arms:
        name = arm["name"]
        stpk_path = out_dir / f"{name}.stpk"
        log_path = out_dir / f"{name}.log"
        arm_outputs[name] = stpk_path
        arm_meta[name] = arm

        if args.resume and stpk_path.is_file() and stpk_path.stat().st_size > STPK_HEADER_BYTES:
            try:
                hdr, it = iter_stpk(stpk_path)
                count = sum(1 for _ in it)
                if hdr.n_records == count and count > 0:
                    print(f"[sweep] reusing cached {name}: {stpk_path} ({count} records)")
                    continue
            except Exception:
                pass

        cmd = [
            args.bin,
            args.model,
            "--tokens-file",
            args.tokens_file,
            "--out",
            str(stpk_path),
            "--format",
            "bin",
            "--top-k",
            str(args.top_k),
            "--max-context",
            str(args.max_context),
        ]
        cmd.extend(arm.get("flags", []))
        if args.flock:
            inner = " ".join(shlex.quote(c) for c in cmd)
            if args.gpu is not None:
                inner = f"CUDA_VISIBLE_DEVICES={args.gpu} {inner}"
            run_cmd = ["flock", args.flock, "bash", "-lc", inner]
        else:
            run_cmd = cmd
        env = None
        if not args.flock and args.gpu is not None:
            import os

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

        t0 = time.monotonic()
        print(f"[sweep] running {name}: {' '.join(cmd)}")
        proc = subprocess.run(run_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        dt = time.monotonic() - t0
        log_path.write_text(proc.stdout or "", encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"arm {name} failed (exit {proc.returncode}), see {log_path}\n{proc.stdout[-800:]}")
        print(f"[sweep] finished {name} in {dt:.1f}s -> {stpk_path}")

    default_ref = arms[0]["name"]
    results: list[tuple[str, dict]] = []
    for arm in arms:
        name = arm["name"]
        ref_name = arm.get("ref", default_ref)
        res = score_pair(arm_outputs[ref_name], arm_outputs[name], b_defs)
        res["ref_name"] = ref_name
        results.append((name, res))

    md = format_score_markdown(results, bucket_names)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"model": args.model, "tokens_file": args.tokens_file, "arms": [{"label": n, **r} for n, r in results]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    sys.stdout.write(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    bc = sub.add_parser("build-corpus", help="Build deterministic tokenized repo code+doc corpus")
    bc.add_argument("--model", required=True, help="GGUF model carrying tokenizer metadata")
    bc.add_argument("--repo", default=str(REPO_ROOT), help="Repository root containing source/doc files")
    bc.add_argument("--tokens", type=int, default=32769, help="Total tokens to write (N+1 for N scored positions)")
    bc.add_argument("--out", required=True, help="Output .ids path")
    bc.set_defaults(func=cmd_build_corpus)

    sc = sub.add_parser("score", help="Score candidate STPK trace(s) against a reference STPK trace")
    sc.add_argument("--ref", required=True, help="Reference STPK binary file")
    sc.add_argument("--cand", nargs="+", required=True, help="Candidate STPK binary file(s)")
    sc.add_argument("--label", nargs="*", help="Optional display labels matching --cand")
    sc.add_argument("--buckets", default=None, help="Comma-separated name:lo:hi buckets")
    sc.add_argument("--md", default=None, help="Optional Markdown output file")
    sc.add_argument("--json", default=None, help="Optional JSON output file")
    sc.set_defaults(func=cmd_score)

    dc = sub.add_parser("dense-check", help="Compare sparse STPK KLD against dense float32 full-vocab KLD")
    dc.add_argument("--ref-raw", required=True)
    dc.add_argument("--cand-raw", required=True)
    dc.add_argument("--ref-stpk", required=True)
    dc.add_argument("--cand-stpk", required=True)
    dc.add_argument("--vocab", type=int, default=0)
    dc.set_defaults(func=cmd_dense_check)

    sw = sub.add_parser("sweep", help="Run poly_logits_dump across a JSON matrix and score all arms")
    sw.add_argument("--bin", required=True, help="Path to poly_logits_dump binary")
    sw.add_argument("--model", required=True, help="GGUF model path")
    sw.add_argument("--tokens-file", required=True, help="Token IDs file")
    sw.add_argument("--out-dir", required=True, help="Output directory for traces, logs, summary")
    sw.add_argument("--matrix", required=True, help="JSON matrix file defining arms")
    sw.add_argument("--top-k", type=int, default=128)
    sw.add_argument("--max-context", type=int, default=33024)
    sw.add_argument("--gpu", type=int, default=None)
    sw.add_argument("--flock", default=None)
    sw.add_argument("--buckets", default=None)
    sw.add_argument("--resume", action="store_true")
    sw.set_defaults(func=cmd_sweep)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
