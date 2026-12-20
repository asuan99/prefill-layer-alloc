#!/usr/bin/env python3
"""Q7 redesign (C1c_fl FP1 / C2a_fl FN) forecast v2 -- CPU, [유도], DRAFT.  Not a result; the GPU decides realization.

v2 (2026-12-20, after design audit r1 MAJOR-2): an iteration walk on a TIME axis that calls the engine's own pure functions
(src/multiplex/preempt_pb.py: PreemptConfig.from_env, slack, order, should_park, decode_urgent, cost_step, cost_block, cost_theta_g,
cost_theta_p) with the sealed config.  Modelled: FS arrival at FL + 0.5 s (registered send delay), slack-ordered admission and B,
the urgent park path (theta_p) of PB, the decode park of the gate, the forced resume (D2), N6 hold_new, the lost set.
Scheduling = code fact, not an assumption: stock SGLang v0.5.10 runs a new prefill batch whenever get_new_batch_prefill returns one
(sglang/srt/managers/scheduler.py:2273, 2286) and mixed chunk is off in the C boots, so the decoders get no token during a prefill
iteration (audit r1 MINOR-7).  Prefill iteration time = eps x formula F (eps grid = sensitivity), decode iteration time = s.
Not modelled (disclosed): host overhead between iterations, ITER_SYNC, KV limits (far from binding here), per-iteration c0.

Decoder slack when FL arrives S0: measured in G5 c1c / c2a (first cost record of each trial; --raw reads them).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
EP = H.parents[1]
sys.path.insert(0, str(EP / "src" / "multiplex"))
import preempt_pb as P  # noqa: E402

CONFIG = H / "preempt_config_nano_costgate_2026-12-18.json"
CHUNK = 8192
DEC_N, DEC_PROMPT, DEC_OUT = 4, 512, 300
FS_N, FS_LEN, FS_DELAY = 4, 1024, 0.5
VARIANTS = (("V0", 28672), ("V1", 45056), ("V2", 61440))
ARM_ENV = {
    "FP1": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_MAX_PARKED": "1"},
    "FN": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1"},
}


def cfg_of(arm):
    env = dict(ARM_ENV[arm], PDMUX_PREEMPT_CONFIG=str(CONFIG))
    return P.PreemptConfig.from_env(env)


def walk(cfg, L, S0, fs_slo, eps=1.0, g0=30, t_end=90.0):
    """-> dict with per-iteration rows and the realization counts."""
    tp = cfg.tpot
    ft = S0 - g0 * tp                                  # first-token time so that decoder slack at t = 0 is S0 (slack = ft + g tpot - now)
    dec_g = [g0] * DEC_N
    reqs = {"FL": {"arr": 0.0, "L": L, "dl": cfg.ttft_slo(L)}}
    for i in range(FS_N):
        reqs[f"FS{i}"] = {"arr": FS_DELAY, "L": FS_LEN, "dl": FS_DELAY + (fs_slo if fs_slo is not None else cfg.ttft_slo(FS_LEN))}
    pre = {k: 0 for k in reqs}
    done, chunked, parked, lost = set(), None, None, set()
    t, it, rows, ev = 0.0, 0, [], []

    def view(k):
        r = reqs[k]
        return P.View(rid=k, arrival=r["arr"], input_len=r["L"], prefilled=pre[k], generated=0, deadline=r["dl"])

    def dviews():
        return [P.View(rid=f"D{i}", arrival=-10.0, input_len=DEC_PROMPT, prefilled=DEC_PROMPT, generated=g, deadline=0.0, first_token=ft)
                for i, g in enumerate(dec_g) if g < DEC_OUT]

    def decode_step(s):
        for i in range(DEC_N):
            if dec_g[i] < DEC_OUT:
                dec_g[i] += 1
        return s

    while t < t_end and len(done) < len(reqs):
        it += 1
        now = t
        waiting = [k for k in reqs if reqs[k]["arr"] <= now and k not in done and k != chunked and k != parked]
        dv = dviews()
        run = [(DEC_PROMPT, g) for g in dec_g if g < DEC_OUT]
        s = P.cost_step(cfg, run) if run else 0.0
        row = {"it": it, "t": round(now, 3), "chunked": chunked, "parked": parked, "waiting": list(waiting)}
        hold = False
        if cfg.gate and dv:
            cand = [view(k) for k in waiting] + ([view(parked)] if parked else [])
            ordered = [(k, reqs[k]["L"], pre[k]) for k in P.order(cfg, cand, now)]
            can_pause = cfg.pb and parked is None and cfg.max_parked >= 1
            chq = None if chunked is None else (chunked, reqs[chunked]["L"], pre[chunked])
            B, joins, jctx = P.cost_block(cfg, chq, ordered, parked, can_pause, CHUNK)
            th = P.cost_theta_g(cfg, B, s, joins, jctx)
            gate = P.decode_urgent(cfg, dv, now, lost, theta_g=th)
            row.update(B=round(B, 3), theta_g=round(th, 3), min_dec_slack=round(min(P.slack(cfg, v, now) for v in dv), 3), gate=gate,
                       can_pause=can_pause)
            if gate:
                if chunked is not None:
                    if can_pause:
                        ev.append(("park_decode", it, chunked))
                        parked, chunked = chunked, None
                        row["action"] = "park(decode)"
                    elif cfg.pb:
                        row["decode_park_refused"] = True
                if chunked is None:
                    row["kind"] = "decode(gated)"
                    t += decode_step(s)
                    rows.append(row)
                    continue
                hold = True
        if not hold and cfg.pb and chunked is not None and waiting:
            ms_l = [P.slack(cfg, v, now) for v in dv if v.rid not in lost and P.slack(cfg, v, now) >= 0]
            ms = min(ms_l) if ms_l else None
            ordered_w = [(k, reqs[k]["L"], pre[k]) for k in P.order(cfg, [view(k) for k in waiting] + ([view(parked)] if parked else []), now)]
            can_j = cfg.pb and ((1 if parked else 0) + 1) < cfg.max_parked
            B_j, _, _ = P.cost_block(cfg, None, ordered_w, parked, can_j, CHUNK)
            thp, _, _ = P.cost_theta_p(cfg, reqs[chunked]["L"], pre[chunked], CHUNK, s, B_j, ms)
            dec, s_i, s_j, j = P.should_park(cfg, view(chunked), [view(k) for k in waiting], now, theta_p=thp)
            row.update(theta_p=round(thp, 3), s_j=None if s_j is None else round(s_j, 3))
            if dec and parked is None:
                ev.append(("park_urgent", it, chunked))
                parked, chunked = chunked, None
                row["action"] = "park(urgent)"
        if parked is not None and chunked is None and not waiting:
            chunked, parked = parked, None
            ev.append(("resume_forced", it, chunked))
        room, dt, seq = CHUNK, 0.0, []
        if chunked is not None:
            seq.append(chunked)
        if not hold:
            cand = [view(k) for k in waiting] + ([view(parked)] if parked else [])
            seq += list(P.order(cfg, cand, now))
        for k in seq:
            if room <= 0:
                break
            left = reqs[k]["L"] - pre[k]
            n = min(left, room)
            if k == parked:
                parked = None
                ev.append(("resume", it, k))
            dt += cfg.F(pre[k] + n) - cfg.F(pre[k])
            pre[k] += n
            room -= n
            if pre[k] >= reqs[k]["L"]:
                done.add(k)
                if k == chunked:
                    chunked = None
            else:
                chunked = k
                break
        if dt > 0:
            row["kind"] = "prefill(hold_new)" if hold else "prefill"
            t += eps * dt
        elif dv:
            row["kind"] = "decode"
            t += decode_step(s)
        else:
            nxt = [reqs[k]["arr"] for k in reqs if reqs[k]["arr"] > now]
            t = min(nxt) if nxt else t + 0.01
            row["kind"] = "idle"
        rows.append(row)
    FL_F = cfg.F(L)
    fp1_real = [r for r in rows if r.get("gate") and r.get("chunked") is not None and r.get("can_pause")]
    fn_real = [r for r in rows if r.get("gate") and r.get("chunked") is None and r.get("parked") is None and r.get("B", 0) >= 0.9 * FL_F
               and "FL" in r["waiting"]]
    return {"rows": rows, "events": ev, "t_end": round(t, 3), "done": sorted(done), "fp1_realizing_iters": len(fp1_real),
            "fn_realizing_iters": len(fn_real), "fn_hold_new_iters": sum(1 for r in rows if r.get("kind") == "prefill(hold_new)"),
            "urgent_parks": sum(1 for e in ev if e[0] == "park_urgent"), "decode_parks": sum(1 for e in ev if e[0] == "park_decode"),
            "refused": sum(1 for r in rows if r.get("decode_park_refused")), "dec_tokens_max": max(dec_g)}


def measured_s0(raw: Path):
    sys.path.insert(0, str(H))
    import cg_analyze as A  # noqa: E402  (read-only use of the sealed analyzer's raw reader)
    r = A.Raw(raw)
    s0 = {}
    for b, p in (("C1", "c1c"), ("C2", "c2a")):
        vals = []
        for tr in A.closed_trials(r, b, p):
            cs = [e for e in tr["events"] if e.get("ev") == "cost" and e.get("min_slack") is not None]
            if cs:
                vals.append(round(cs[0]["min_slack"], 3))
        s0[p] = vals
    return s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    s0m = measured_s0(Path(a.raw)) if a.raw else None
    meas = sorted({v for vs in (s0m or {}).values() for v in vs}) or [2.56, 2.68]
    S0_GRID = sorted({2.0, min(meas), max(meas), 3.5})
    EPS = (0.95, 1.0, 1.1, 1.2)
    out = {"label": "CPU · [유도] · 예보 v2, 결과 아님", "S0_measured_G5": s0m, "S0_grid": S0_GRID, "eps_grid": EPS, "cases": []}
    for vn, L in VARIANTS:
        for arm in ("FP1", "FN"):
            cfg = cfg_of(arm)
            for fs_slo, fs_name in ((30.0, "FS_slo30"), (None, "FS_default")):
                for S0 in S0_GRID:
                    for eps in EPS:
                        w = walk(cfg, L, S0, fs_slo, eps)
                        out["cases"].append({"variant": vn, "L": L, "arm": arm, "fs": fs_name, "S0": S0, "eps": eps,
                                             **{k: v for k, v in w.items() if k != "rows"}, "rows": w["rows"][:400]})
    for c in out["cases"]:
        key = "fp1_realizing_iters" if c["arm"] == "FP1" else "fn_realizing_iters"
        print(f'{c["variant"]} {c["arm"]:3} {c["fs"]:<10} S0 {c["S0"]:.2f} eps {c["eps"]:.2f}: realizing {c[key]:3d} urgent {c["urgent_parks"]} '
              f'decode-park {c["decode_parks"]} hold_new {c["fn_hold_new_iters"]} refused {c["refused"]} done {len(c["done"])}/5 t_end {c["t_end"]} dec_g {c["dec_tokens_max"]}')
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
