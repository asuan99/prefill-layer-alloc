#!/usr/bin/env python3
"""Mooncake FAST25 conversation_trace replay (PREREG sec 2).  CPU only.

  * the trace file is never in the repository; load_trace() refuses a file whose sha256 differs from pf_spec.TRACE_SHA256
  * hash_ids (512-token blocks) -> one deterministic random token block per (token seed, hash id): the prefix sharing of the trace is reproduced exactly
    (same id prefix = same tokens); the last block of a request is cut to the request's input_length
  * timestamps have ~3 s resolution (90 % of requests share the timestamp of their predecessor): the requests of one timestamp are spread evenly over the gap to
    the next distinct timestamp, in file order (as reanalysis_2026-11-16/mooncake_blocking/blocking_sim.py spread=1)
  * arrival rate scale: the arrival times of a window of the (spread) trace are divided by scale = target rate / mean trace rate, so the cell lasts CELL_S seconds
  * requests with input + output > context length are excluded and counted; output length is the trace value (ignore_eos)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import pf_spec as S  # noqa: E402


class TraceError(RuntimeError):
    pass


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_trace(path, expect_sha=S.TRACE_SHA256, expect_rows=S.TRACE_ROWS) -> list:
    """Rows sorted stably by timestamp (file order kept for ties).  Raises TraceError on a sha / row-count / field mismatch."""
    got = file_sha256(path)
    if expect_sha and got != expect_sha:
        raise TraceError(f"trace sha256 {got} != registered {expect_sha}")
    with open(path) as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    if expect_rows is not None and len(rows) != expect_rows:
        raise TraceError(f"trace has {len(rows)} rows != {expect_rows}")
    for i, r in enumerate(rows):
        for k in ("timestamp", "input_length", "output_length", "hash_ids"):
            if k not in r:
                raise TraceError(f"row {i} lacks {k}")
        if len(r["hash_ids"]) != math.ceil(r["input_length"] / S.BLOCK_TOKENS):
            raise TraceError(f"row {i}: {len(r['hash_ids'])} hash ids for input_length {r['input_length']}")
        if r["output_length"] < 1:
            raise TraceError(f"row {i}: output_length {r['output_length']} < 1")
    rows = [dict(r, row=i) for i, r in enumerate(rows)]
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def spread(rows: list) -> list:
    """Spread the requests of one timestamp evenly over the gap to the next distinct timestamp (ms); the last group over SPREAD_LAST_GAP_MS.  Returns new rows with
    `t_ms` (spread arrival, trace time)."""
    distinct = sorted({r["timestamp"] for r in rows})
    nxt = dict(zip(distinct, distinct[1:]))
    groups = {}
    for r in rows:
        groups.setdefault(r["timestamp"], []).append(r)
    out = []
    for t0, g in groups.items():
        gap = nxt.get(t0, t0 + S.SPREAD_LAST_GAP_MS) - t0
        for i, r in enumerate(g):
            out.append(dict(r, t_ms=t0 + gap * i / len(g)))
    out.sort(key=lambda r: (r["t_ms"], r["row"]))
    return out


def trace_stats(rows: list) -> dict:
    """Mean rate over the whole (spread) trace: n / duration, duration = last arrival - first arrival (blocking_sim / sizing.py convention)."""
    ts = [r.get("t_ms", r["timestamp"]) for r in rows]
    dur = (max(ts) - min(ts)) / 1000.0
    return {"n": len(rows), "duration_s": dur, "mean_rate": len(rows) / dur, "t_min_ms": min(ts), "t_max_ms": max(ts)}


def scale_for(rate: float, mean_rate: float) -> float:
    """Time compression factor: arrival_cell = arrival_trace / scale; scale > 1 speeds the trace up."""
    if rate <= 0 or mean_rate <= 0:
        raise ValueError("rates must be positive")
    return rate / mean_rate


def window_start_ms(seed: int, stats: dict) -> float:
    return stats["t_min_ms"] + S.WINDOW_START_FRAC[seed] * (stats["t_max_ms"] - stats["t_min_ms"])


def window_fits(seed: int, rate: float, stats: dict, cell_s: float = S.CELL_S) -> bool:
    """The window of cell_s seconds at this rate and seed lies inside the trace."""
    span_ms = cell_s * 1000.0 * scale_for(rate, stats["mean_rate"])
    return window_start_ms(seed, stats) + span_ms <= stats["t_max_ms"] + S.SPREAD_LAST_GAP_MS


def select_window(rows: list, seed: int, rate: float, stats: dict, cell_s: float = S.CELL_S, context_len: int = S.CONTEXT_LEN) -> dict:
    """Requests of one cell.  -> {"requests": [...], "excluded": {...}, "trace_hash", "realized_rate", "scale"}.
    request = {request_id, arrival_s, input_len, output_len, hash_ids, row}.  Exclusion (input + output > context_len) is counted over the whole window; the share is disclosed."""
    if not window_fits(seed, rate, stats, cell_s):
        raise TraceError(f"window of seed {seed} at {rate} req/s ({cell_s} s) runs past the end of the trace")
    scale = scale_for(rate, stats["mean_rate"])
    t0 = window_start_ms(seed, stats)
    t1 = t0 + cell_s * 1000.0 * scale
    reqs, excl = [], []
    for r in rows:
        if t0 <= r["t_ms"] < t1:
            q = {"request_id": f"s{seed}r{r['row']}", "arrival_s": round((r["t_ms"] - t0) / 1000.0 / scale, 6), "input_len": r["input_length"],
                 "output_len": r["output_length"], "hash_ids": r["hash_ids"], "row": r["row"]}
            (excl if r["input_length"] + r["output_length"] > context_len else reqs).append(q)
    n_all = len(reqs) + len(excl)
    return {"requests": reqs, "excluded": {"n": len(excl), "of": n_all, "share": (len(excl) / n_all) if n_all else 0.0, "rows": [q["row"] for q in excl]},
            "trace_hash": trace_hash(reqs), "realized_rate": n_all / cell_s, "scale": scale, "seed": seed, "rate": rate, "window_start_ms": t0, "window_end_ms": t1}


def trace_hash(reqs: list) -> str:
    """Hash of what is sent (arrival, lengths, block ids): equal for two cells iff they replay the same requests at the same times."""
    h = hashlib.sha256()
    for q in reqs:
        h.update(json.dumps([q["request_id"], q["arrival_s"], q["input_len"], q["output_len"], q["hash_ids"]], separators=(",", ":")).encode())
    return h.hexdigest()


class BlockStore:
    """hash id -> 512 token ids, deterministic in (token seed, hash id); cached for the life of the object."""

    def __init__(self, token_seed: int):
        self.seed = token_seed
        self._c = {}

    def block(self, hid: int) -> list:
        b = self._c.get(hid)
        if b is None:
            rng = random.Random(f"{S.JOB}:blk:{self.seed}:{hid}")
            b = [rng.randrange(S.TOKEN_LO, S.TOKEN_HI) for _ in range(S.BLOCK_TOKENS)]
            self._c[hid] = b
        return b

    def tokens(self, hash_ids: list, input_len: int) -> list:
        ids = []
        for h in hash_ids:
            ids.extend(self.block(h))
        return ids[:input_len]


def token_seed_for(seed: int) -> int:
    """Token ids depend on the cell seed (seed 1 and 2 are different random id sets); every config of one seed uses the same ids."""
    return int(hashlib.sha256(f"{S.JOB}:tok:{seed}".encode()).hexdigest()[:8], 16)


def build_requests(cell: dict, store: BlockStore) -> list:
    """Wire requests of a cell: input ids (exact length), ignore_eos, temperature 0, output length from the trace."""
    out = []
    for q in cell["requests"]:
        ids = store.tokens(q["hash_ids"], q["input_len"])
        if len(ids) != q["input_len"]:
            raise TraceError(f"{q['request_id']}: built {len(ids)} ids for input_len {q['input_len']}")
        out.append({"request_id": q["request_id"], "arrival_s": q["arrival_s"], "input_len": q["input_len"], "output_len": q["output_len"], "input_ids": ids,
                    "sampling_params": {"temperature": 0, "max_new_tokens": q["output_len"], "ignore_eos": True}})
    return out


def shared_prefix_blocks(a: dict, b: dict) -> int:
    n = 0
    for x, y in zip(a["hash_ids"], b["hash_ids"]):
        if x != y:
            break
        n += 1
    return n


def rt_prompt(L: int, i: int, tag: str = "rt") -> list:
    """Forced-retraction prompt: distinct seeded random ids, exact length L (PREREG sec 7: random ids, same bundle across passes)."""
    rng = random.Random(f"{S.JOB}:{tag}:{L}:{i}")
    return [1] + [rng.randrange(S.TOKEN_LO, S.TOKEN_HI) for _ in range(L - 1)]


def ids_sha(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()
