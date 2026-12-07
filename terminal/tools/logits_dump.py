#!/usr/bin/env python3
"""logits_dump.py FILE [--rows] - read a STRATA_LOGITS_DUMP ("LOGS") or sparse Top-K ("STPK") file (#6030).

Formats supported:
1. STRATA_LOGITS_DUMP ("LOGS", magic 0x53474F4C):
     int32 magic, int32 T, int32 n_vocab, int32 record, int64 position (24 bytes), then T * n_vocab float32 logits.
2. STPK v1 (magic "STPK"):
     64-byte header followed by compact Top-K sparse logit records written by poly_logits_dump.

    python3 tools/logits_dump.py dump.bin            # summary lines
    python3 tools/logits_dump.py dump.bin --rows     # every row/record
Standard library only (struct, array)."""
import array
import math
import struct
import sys

MAGIC = 0x53474F4C
HEADER = struct.Struct("<iiiiq")
STPK_MAGIC = b"STPK"
STPK_HEADER = struct.Struct("<4sIIIIIIIQ24s")
STPK_REC_PREFIX = struct.Struct("<Iiifff")


def is_stpk(path):
    with open(path, "rb") as f:
        return f.read(4) == STPK_MAGIC


def records(path):
    """Yields (record, T, n_vocab, position, rows) for LOGS files: rows is a list of T array('f') of n_vocab logits."""
    with open(path, "rb") as f:
        at = 0
        while True:
            head = f.read(HEADER.size)
            if not head:
                return
            if len(head) < HEADER.size:
                raise ValueError(f"{path}: a truncated record header at byte {at}")
            magic, t, n_vocab, rec, pos = HEADER.unpack(head)
            if magic != MAGIC:
                raise ValueError(f"{path}: byte {at} holds {magic:#010x}, not the record magic {MAGIC:#010x} (\"LOGS\"): "
                                 "not a STRATA_LOGITS_DUMP file, or a record was cut")
            if t <= 0 or n_vocab <= 0 or t > 4096 or n_vocab > (1 << 24):
                raise ValueError(f"{path}: record {rec} at byte {at}: implausible T={t} n_vocab={n_vocab}")
            rows = []
            for _ in range(t):
                a = array.array("f")
                try:
                    a.fromfile(f, n_vocab)
                except EOFError:
                    raise ValueError(f"{path}: record {rec} at byte {at}: its logits are cut short") from None
                if sys.byteorder != "little":
                    a.byteswap()
                rows.append(a)
            at += HEADER.size + 4 * t * n_vocab
            yield rec, t, n_vocab, pos, rows


def stpk_records(path):
    """Reads an STPK v1 sparse trace, returning (header_dict, iterator of record dicts)."""
    with open(path, "rb") as f:
        head = f.read(STPK_HEADER.size)
        if len(head) < STPK_HEADER.size:
            raise ValueError(f"{path}: truncated STPK header")
        magic, version, hbytes, top_k, n_vocab, n_records, flags, rec_bytes, start_pos, _ = STPK_HEADER.unpack(head)
        if magic != STPK_MAGIC or version != 1 or hbytes < 64 or rec_bytes != 24 + 8 * top_k:
            raise ValueError(f"{path}: invalid STPK header")
        hdr = {
            "version": version,
            "header_bytes": hbytes,
            "top_k": top_k,
            "n_vocab": n_vocab,
            "n_records": n_records,
            "flags": flags,
            "record_bytes": rec_bytes,
            "eval_start_pos": start_pos,
        }
        if hbytes > STPK_HEADER.size:
            f.seek(hbytes)
        ids_struct = struct.Struct(f"<{top_k}i")
        lps_struct = struct.Struct(f"<{top_k}f")
        recs = []
        while True:
            buf = f.read(rec_bytes)
            if not buf:
                break
            if len(buf) < rec_bytes:
                raise ValueError(f"{path}: truncated STPK record")
            pos, tok_id, tgt_id, tgt_lp, lse, tail = STPK_REC_PREFIX.unpack_from(buf, 0)
            ids = ids_struct.unpack_from(buf, 24)
            lps = lps_struct.unpack_from(buf, 24 + 4 * top_k)
            recs.append({
                "pos": pos,
                "token_id": tok_id,
                "target_token_id": tgt_id,
                "target_logp": tgt_lp,
                "logsumexp": lse,
                "tail_mass": tail,
                "topk_ids": ids,
                "topk_logps": lps,
            })
        return hdr, recs


def row_stats(row):
    finite = [(v, i) for i, v in enumerate(row) if math.isfinite(v)]
    top = sorted(finite, reverse=True)[:5]
    return {"nonfinite": len(row) - len(finite), "nonzero": sum(1 for v in row if v != 0.0),
            "max_abs": max((abs(v) for v, _ in finite), default=float("nan")), "top5": [(i, round(v, 4)) for v, i in top]}


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    every = "--rows" in argv
    path = argv[0]
    if is_stpk(path):
        hdr, recs = stpk_records(path)
        print(f"STPK v{hdr['version']} top_k={hdr['top_k']} n_vocab={hdr['n_vocab']} n_records={len(recs)} "
              f"eval_start_pos={hdr['eval_start_pos']}")
        shown = recs if every else (recs[:3] + (recs[-1:] if len(recs) > 3 else []))
        for r in shown:
            top5 = [(r["topk_ids"][i], round(r["topk_logps"][i], 4)) for i in range(min(5, len(r["topk_ids"])))]
            print(f"pos {r['pos']} tok={r['token_id']} target={r['target_token_id']} target_logp={r['target_logp']:.4f} "
                  f"lse={r['logsumexp']:.4f} tail={r['tail_mass']:.3e} top5={top5}")
        print(f"{len(recs)} record(s)")
        return 0

    n = 0
    for rec, t, n_vocab, pos, rows in records(path):
        for k, row in enumerate(rows if every else rows[:1]):
            s = row_stats(row)
            print(f"record {rec} T={t} n_vocab={n_vocab} position {pos + k}: top5 {s['top5']} max|x| {s['max_abs']:.4g} "
                  f"non-zero {s['nonzero']}/{n_vocab} non-finite {s['nonfinite']}")
        n += 1
    print(f"{n} record(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
