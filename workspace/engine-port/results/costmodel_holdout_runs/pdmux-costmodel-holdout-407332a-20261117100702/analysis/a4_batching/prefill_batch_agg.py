#!/usr/bin/env python3
"""Hold-out D* r1 Job: prefill batch composition per cell, from server.log "Prefill batch" lines (post-hoc, CPU).

Each line gives #new-seq (requests in the batch), #new-token (batch token sum), #running-req and #queue-req at
batch formation.  Lines are mapped to cells by the cell wall-clock window (log stamps are UTC, 1 s resolution, so a
batch within 1 s of a cell edge can fall on the wrong side; the per-cell request-count match is reported).
Usage: prefill_batch_agg.py <run_root> <out.json>
"""
import calendar, glob, json, os, re, statistics as st, sys, time

PAT = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Prefill batch, #new-seq: (\d+), #new-token: (\d+),.*?"
                 r"#running-req: (\d+), #queue-req: (\d+)")


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else None


def main(root, out):
    raw = os.path.join(root, "raw")
    cells = []
    for boot in sorted(glob.glob(os.path.join(raw, "boots", "*"))):
        done = json.load(open(os.path.join(boot, "DONE.json")))
        lines = []
        for ln in open(os.path.join(boot, "server.log"), errors="replace"):
            m = PAT.match(ln)
            if m:
                t = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
                lines.append((t,) + tuple(int(x) for x in m.groups()[1:]))
        for rid in done["runs"]:
            run = json.load(open(os.path.join(raw, "runs", rid + ".json")))
            seg = run["segments"][0]
            t0, t1 = seg["wall_start_epoch"], seg["wall_end_epoch"]
            b = [x for x in lines if t0 - 1 <= x[0] <= t1 + 1]
            reqs = seg["requests"]
            ttft = [r["ttft_ms"] for r in reqs if r.get("ttft_ms") is not None and not r.get("error")]
            n = [x[1] for x in b]
            tok = [x[2] for x in b]
            nreq = sum(n)
            cells.append({
                "run": rid, "D": run["arm"]["D"], "rate": run["spec"]["rate"], "seed": run["seed"],
                "requests": len(reqs), "batches": len(b), "seq_in_batches": nreq,
                "n_mean": nreq / len(b) if b else None, "n_p50": q(n, .5), "n_p95": q(n, .95), "n_max": max(n) if n else None,
                "req_share_in_multi": sum(x for x in n if x >= 2) / nreq if nreq else None,
                "tok_p50": q(tok, .5), "tok_p95": q(tok, .95), "tok_max": max(tok) if tok else None,
                "batch_share_tok_ge_0.9Lmax": sum(1 for x in tok if x >= 0.9 * 16384) / len(b) if b else None,
                "running_mean": st.fmean(x[3] for x in b) if b else None, "running_max": max((x[3] for x in b), default=None),
                "queue_p50": q([x[4] for x in b], .5), "queue_p95": q([x[4] for x in b], .95),
                "queue_max": max((x[4] for x in b), default=None),
                "ttft_p50": q(ttft, .5), "ttft_p90": q(ttft, .9), "ttft_p99": q(ttft, .99),
                "in_tok_mean": st.fmean(r["input_tokens"] for r in reqs), "duration_s": seg["duration_s"]})
    json.dump({"cells": cells}, open(out, "w"), indent=1)
    by = {}
    for c in cells:
        by.setdefault((c["D"], c["rate"]), []).append(c)
    print("D rate | seeds match(seq/req) | n mean p95 max | multi-share | tok p50 p95 max | run mean max | queue p50 p95 max | TTFT p50 p90 p99 ms")
    for (D, r), cs in sorted(by.items()):
        f = lambda k: st.fmean(c[k] for c in cs)
        print(f"D{D:<3}{r:7.3f} | {len(cs)} {sum(c['seq_in_batches'] for c in cs)}/{sum(c['requests'] for c in cs)} | "
              f"{f('n_mean'):.2f} {f('n_p95'):.1f} {max(c['n_max'] for c in cs)} | {f('req_share_in_multi'):.2f} | "
              f"{f('tok_p50'):.0f} {f('tok_p95'):.0f} {max(c['tok_max'] for c in cs)} | {f('running_mean'):.1f} {max(c['running_max'] for c in cs)} | "
              f"{f('queue_p50'):.1f} {f('queue_p95'):.1f} {max(c['queue_max'] for c in cs)} | {f('ttft_p50'):.0f} {f('ttft_p90'):.0f} {f('ttft_p99'):.0f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
