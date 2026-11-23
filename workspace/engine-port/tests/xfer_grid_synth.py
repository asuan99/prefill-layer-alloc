"""Synthetic raw directories for the xfer-grid analyzer tests (no GPU, no server): a decode-step timeline with injected join costs, background-stream chunk stamps,
event records in the runner's format, decode / prefill logs in the servers' format.  Everything the analyzer reads from a real Job is produced here, so a wiring error in
xg_analyze.analyze shows up on a CPU."""
import gzip
import json
import os
import random
import sys
from pathlib import Path

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_grid"))
import xg_spec as G  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_spec as XS  # noqa: E402

WALL0 = 1_795_000_000.0               # wall clock of perf = 0
N_STREAMS = 3                         # chunk stamps of 3 background streams are enough for the analyzer (b only sets the decode-log batch size)


def utc_stamp(t: float) -> str:
    import time
    sec = int(t)
    ms = int(round((t - sec) * 1000))
    if ms == 1000:
        sec, ms = sec + 1, 0
    return time.strftime("[%Y-%m-%d %H:%M:%S", time.gmtime(sec)) + f".{ms:03d}]"


def synth_boot(bdir: Path, boot_id: str, model: str, extra32k_ms, extra4k_ms=0.4, base0_ms=10.0, per_b_ms=0.1, drift_ms_per_s=0.0, noise_ms=0.02, seed=1,
               stalls=(), noise_b=None, event_sd_ms=0.0):
    """extra32k_ms: {b: extra step (ms) a joined 32k request adds}; extra4k_ms the same for 4k (constant).  `stalls` = [(b, k_event_index, dur_s, where)]: all streams silent for
    dur_s (delivery path freeze, the decode log is unaffected); where = 'transfer' (at the transfer window), 'join' (0.3 s into the join window), 'join_end' (0.3 s before the join window ends: delays the last tokens past the window end) or 'quiet' (2.05 s after the join ended).  noise_b = {b: noise sd (ms) override}.  Returns the list of event records."""
    rng = random.Random(seed)
    bdir = Path(bdir)
    (bdir / "bg").mkdir(parents=True, exist_ok=True)
    events, dec_lines, ctr, t = [], [], 1, 100.0                   # perf seconds
    seq = 0
    stall_at = {(b, k): (d, w) for b, k, d, w in stalls}
    for b in sorted(G.B_GRID, key=lambda x: x):                      # one epoch per b, in this order (the analyzer does not care about the order)
        chunks = [[] for _ in range(N_STREAMS)]
        n_tok = 0
        t_epoch = t
        freezes = []
        events.append({"kind": "BG_EPOCH_START", "b": b, "epoch": 1, "settled": True, "t_ns": int(t * 1e9), "wall_ref": {"perf_ns": int(t * 1e9), "wall_s": WALL0 + t}})
        order = [{"L": 4096, "K": 5}, {"L": 32768, "K": 5}]
        seq_L = [blk["L"] for blk in order for _ in range(blk["K"])]
        n_ev = 0

        def step_ms(tt):
            return base0_ms + per_b_ms * b + drift_ms_per_s * (tt - t_epoch)

        def advance(until, running, extra):
            """Run decode steps from the current t until `until`; each step = one token to every stream and one log line."""
            nonlocal t, ctr, n_tok
            while t < until:
                sd = (noise_b or {}).get(b, noise_ms)
                dur = (step_ms(t) + extra + rng.gauss(0, sd)) / 1e3
                t += dur
                ctr += 1
                n_tok += 1
                for si in range(N_STREAMS):
                    chunks[si].append((int((t + si * 1e-5) * 1e9), n_tok))
                dec_lines.append(f"{utc_stamp(WALL0 + t)} Decode batch [{ctr}], #running-req: {running}, #full token: 1, full token usage: 0.00, mamba num: 1, "
                                 f"mamba usage: 0.02, pre-allocated usage: 0.00, #prealloc-req: 0, #transfer-req: 0, #retracted-req: 0, cuda graph: True, "
                                 f"gen throughput (token/s): 1.00, #queue-req: 0")

        advance(t + L.quiet_s(model, "nvlink", seq_L[0], b), b, 0.0)           # the epoch's first event also waits one quiet interval, with the streams running
        for blk in order:
            for k in range(blk["K"]):
                L_ = blk["L"]
                t_send = t
                seq += 1
                ex = (extra32k_ms[b] if L_ == 32768 else extra4k_ms) + rng.gauss(0, event_sd_ms)
                t_q = t_send + 0.3
                xfer = 0.05 if L_ == 4096 else 0.6
                t_c = t_q + xfer
                t_first = t_c + 0.2
                kk = n_ev
                advance(t_first, b, 0.0)                                     # bg-only steps until the long request's first token (its transfer happens meanwhile)
                t_dec_first = t
                n_steps = L.OUT_LONG
                for _ in range(n_steps):
                    advance(t + 1e-9, b + 1, ex)
                t_dec_end = t
                if (b, kk) in stall_at:
                    d, where = stall_at[(b, kk)]
                    lo_t = {"transfer": t_q, "join": t_dec_first + 0.3, "join_end": t_dec_end - 0.3, "quiet": t_dec_end + 2.05}[where]
                    freezes.append((lo_t, d))
                room = 10_000_000 + seq
                events.append({"kind": "R_event", "boot_id": boot_id, "attempt": 0, "seq": seq, "room": room, "b": b, "L": L_, "k": k, "epoch": 1, "in_tokens": L_,
                               "out_requested": 128, "out_tokens": 128, "error": None, "pf_error": None, "dec_error": None, "t_m0_ns": int(t_send * 1e9),
                               "t_m1_ns": int(t_dec_end * 1e9), "kv_xfer_ms": xfer * 1e3, "kv_xfer_count": 1, "xfer_buckets": {}, "stages": {},
                               "bg_alive_before": True, "bg_alive_after": True, "bg_n_before": [], "bg_n_after": [], "t_send_ns": int(t_send * 1e9),
                               "t_pf_resp_ns": int(t_c * 1e9), "prefill_resp_s": 0.1, "t_dec_first_ns": int(t_dec_first * 1e9), "t_dec_end_ns": int(t_dec_end * 1e9),
                               "wall_ref": {"perf_ns": int((t_send - 0.001) * 1e9), "wall_s": WALL0 + t_send - 0.001}, "alive_prefill": True, "alive_decode": True})
                n_ev += 1
                nxt = seq_L[min(n_ev, len(seq_L) - 1)]
                tq_ = L.quiet_s(model, "nvlink", nxt, b)
                advance(t + tq_, b, 0.0)
        for lo_t, d in freezes:                                              # delivery freeze: chunks inside [lo, lo + d) are held and delivered at lo + d
            for si in range(N_STREAMS):
                lo, hi = int(lo_t * 1e9), int((lo_t + d) * 1e9)
                held = [c for c in chunks[si] if lo <= c[0] < hi]
                chunks[si] = [c for c in chunks[si] if not (lo <= c[0] < hi)] + [(hi + j * 1000, c[1]) for j, c in enumerate(held)]
                chunks[si].sort()
        with gzip.open(bdir / "bg" / f"bg_b{b}_e1.jsonl.gz", "wt") as fh:
            for i in range(N_STREAMS):
                fh.write(json.dumps({"i": i, "epoch": 1, "room": 900 + i, "rec": {}, "chunks": [[c[0], c[1]] for c in chunks[i]]}) + "\n")
        events.append({"kind": "BG_EPOCH_END", "b": b, "epoch": 1, "t_ns": int(t * 1e9)})
        t += 1.0
    (bdir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (bdir / "decode.log").write_text("\n".join(dec_lines) + "\n")
    (bdir / "prefill.log").write_text("")
    (bdir / "result.json").write_text(json.dumps({"boot_id": boot_id, "status": "OK", "attempt": 0}))
    return events


def write_raw(raw: Path, boots_meta: list, gate_ok=True, mm_events=None):
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    plan = {"job": G.JOB, "boots": boots_meta, "gate": []}
    (raw / "plan.json").write_text(json.dumps({"plan_sha": G.sha(plan), "plan": plan}))
    (raw / "gate.json").write_text(json.dumps({"paths": {"nvlink": {"status": "PASS" if gate_ok else "FAIL"}}, "invalid_paths": [] if gate_ok else ["nvlink"]}))
    (raw / "RUN_DONE.json").write_text(json.dumps({"boots": [{"boot_id": b["boot_id"], "status": "done", "attempts": [{"attempt": 0, "status": "OK"}]} for b in boots_meta], "reboots_used": 0}))


def meta(boot_id, kind, model, block=None, mode="disagg"):
    return {"boot_id": boot_id, "kind": kind, "idx": 0, "pos": 0, "block": block, "model": model, "mode": mode, "path": None if mode == "unified" else "nvlink",
            "b_order": list(G.B_GRID) if block is not None else None, "program": []}
