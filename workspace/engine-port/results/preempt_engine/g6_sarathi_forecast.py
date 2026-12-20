"""G6 Sarathi@b capacity / iteration-time CPU forecast (G6 design audit r1 #1 repair; user decision 2026-12-20 "권고대로 진행").

[유도] only: a forecast from the engine cost formula + G5 measured mixed-iteration fixed cost f (Q11, ITER_SYNC-serialized closed batch,
label F_IMPRECISE) + the N3 running-count distribution read from the earlier serving Job server.log.  Not a serving value (gate 1).

Iteration model (the decomposition cg_analyze.m_group_probes used to DEFINE f, cg_analyze.py:1458
f_i = (dt - F(c) - (d_i - a0)) / a0, with d_i = a decode-only iteration = a0 + a1*nr + a2*ctx, so dt = F(c) + a1*nr + a2*ctx + f*a0):
    T(b, nr, ctx) = F(b) + a1*nr + a2*ctx + f(nr)*a0               (nr >= 1, a mixed iteration: one Sarathi chunk b + nr decoders)
  DEFECT REPAIR 1 (G6 design audit r2 N1, 2026-12-20): the first version added a0 once more (F + a0 + a1*nr + ...), double-counting
  a0 = 12.79 ms.  Values of that version are retracted; the FOLD label is unchanged.
    T(b, 0)       = F(b) + c0                                       (prefill-only iteration)
  F(x) = b1 x + b2 x^2 (engine PreemptConfig.F, no c0), a0/a1/a2 = decode_model, b1/b2/c0 = service_model of
  preempt_config_nano_costgate_2026-12-18.json.  f(nr): Q11 per-nr median interval [Lu, Uu] (multiple of a0) at nr 1/8/16/32/56,
  linear interpolation between groups (endpoint-wise), nr > 56 held at the nr56 interval.  ctx = nr * Lbar (descriptive; a2 term < 1 ms).

Registered fold criterion (DECISION_2026-12-20_G6_preconditions.md addendum, fixed before this script ran):
  demote pair B if capacity < 1.1 * 0.4394 req/s, or no feasible b anywhere in the f interval.
  Mechanical reading used here: evaluate both interval endpoints (Lu, Uu).  "feasible b" = some b on the 32-token grid with
  T(b, nr_med) <= TPOT/1.1 (Sarathi-Serve budget rule, the rule the G6 rev0 draft proposed), nr_med = median running count over N3
  prefill lines with nr >= 1.  Capacity (req/s) = 1 / (Lbar * E_nr[T(b, nr)/b]) with nr drawn from the N3 prefill-line distribution
  (nr = 0 lines included), at the chosen b (feasible max b, else the rev0 fallback 256).  FOLD if, at either endpoint, no b is
  feasible OR capacity < 1.1 * rate.
Disclosed direction: under Sarathi the running count would rise (slower prefill), which makes T larger -> the forecast leans
towards NOT folding (conservative for the fold).

Run: python3 -I g6_sarathi_forecast.py   (from this directory or anywhere; paths are relative to this file)
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = HERE / "preempt_config_nano_costgate_2026-12-18.json"
CG = HERE / "cg_runs/pdmux-preempt-engine-180cd92-20261219160505/analysis/CG_RESULT.json"
SV_N3 = sorted(HERE.glob("sv_runs/*/raw/boots/*_N3/server.log"))
RATE = 0.4394                      # PREREG_SERVE rev1 / sv PLAN.json "rate" (req/s), the registered load
TPOT = 0.06902750000000152         # config slo.tpot_s = BASELINE_RULES scoring TPOT 69.03 ms
MARGIN = 1.1
GRID = list(range(32, 8192 + 1, 32))
FALLBACK_B = 256
PREFILL_RE = re.compile(r"Prefill batch \[\d+\], #new-seq: (\d+), #new-token: (\d+).*#running-req: (\d+)")


def load():
    cfg = json.loads(CFG.read_text())
    sm, dm = cfg["service_model"], cfg["decode_model"]
    q11 = json.loads(CG.read_text())["Q11"]["intervals"]
    groups = {int(k.split("nr")[1]): v for k, v in q11.items() if k.startswith("median_nr")}
    nr_all, ns, nt = [], 0, 0
    for p in SV_N3:
        for line in p.read_text(errors="ignore").splitlines():
            m = PREFILL_RE.search(line)
            if m:
                ns += int(m[1]); nt += int(m[2]); nr_all.append(int(m[3]))
    return sm, dm, groups, nr_all, nt / ns


def f_of(nr, groups, end):
    ks = sorted(groups)
    i = 0 if end == "Lu" else 1
    if nr <= ks[0]:
        return groups[ks[0]][i]
    if nr >= ks[-1]:
        return groups[ks[-1]][i]
    for lo, hi in zip(ks, ks[1:]):
        if lo <= nr <= hi:
            w = (nr - lo) / (hi - lo)
            return groups[lo][i] * (1 - w) + groups[hi][i] * w


def T(b, nr, sm, dm, groups, end, lbar):
    F = sm["b1_s_per_tok"] * b + sm["b2_s_per_tok2"] * b * b
    if nr == 0:
        return F + sm["c0_s"]
    a0 = dm["a0_s"]
    return F + dm["a1_s_per_req"] * nr + dm["a2_s_per_tok"] * nr * lbar + f_of(nr, groups, end) * a0


def main():
    sm, dm, groups, nr_all, lbar = load()
    pos = [x for x in nr_all if x >= 1]
    nr_med = st.median(pos)
    q = sorted(nr_all)
    out = {"label": "[유도] CPU forecast, not a serving value (gate 1). G6 design audit r1 #1. 결함 수리 1회(감사 r2 N1: a0 이중 계산): 값 철회, 라벨 FOLD 불변.",
           "inputs": {"config": CFG.name, "cg_result": str(CG.relative_to(HERE)), "n3_logs": [str(p.relative_to(HERE)) for p in SV_N3],
                      "rate_req_s": RATE, "tpot_s": TPOT, "limit_s": TPOT / MARGIN, "f_intervals_by_nr": groups},
           "n3_prefill_lines": {"n": len(nr_all), "frac_nr0": sum(x == 0 for x in nr_all) / len(nr_all), "median_nr_ge1": nr_med,
                                "p10": q[int(.1 * len(q))], "p50": q[len(q) // 2], "p90": q[int(.9 * len(q))], "max": q[-1],
                                "Lbar_tokens_per_request": lbar},
           "fold_threshold_req_s": MARGIN * RATE, "ends": {}}
    fold = False
    for end in ("Lu", "Uu"):
        feas = [b for b in GRID if T(b, nr_med, sm, dm, groups, end, lbar) <= TPOT / MARGIN]
        b_use = max(feas) if feas else FALLBACK_B
        e_tb = st.fmean(T(b_use, nr, sm, dm, groups, end, lbar) / b_use for nr in nr_all)
        cap = 1.0 / (lbar * e_tb)
        t_med = T(b_use, nr_med, sm, dm, groups, end, lbar)
        t32 = T(32, nr_med, sm, dm, groups, end, lbar)
        share_ok = sum(T(b_use, nr, sm, dm, groups, end, lbar) <= TPOT / MARGIN for nr in pos) / len(pos)
        share_over_tpot = sum(T(b_use, nr, sm, dm, groups, end, lbar) > TPOT for nr in pos) / len(pos)
        end_fold = (not feas) or cap < MARGIN * RATE
        fold = fold or end_fold
        out["ends"][end] = {"feasible_b": feas[:3] + (["..."] if len(feas) > 3 else []) + (feas[-1:] if len(feas) > 3 else []),
                            "n_feasible_b": len(feas), "b_used": b_use, "b_used_is_fallback": not feas,
                            "iter_s_at_nr_med_b_used": t_med, "iter_s_at_nr_med_b32": t32,
                            "fixed_part_s_at_nr_med": T(0, nr_med, sm, dm, groups, end, lbar) if nr_med else None,
                            "prefill_tok_s": 1.0 / e_tb, "capacity_req_s": cap,
                            "share_mixed_iters_within_limit": share_ok, "share_mixed_iters_over_tpot": share_over_tpot,
                            "fold": end_fold}
    out["verdict"] = "FOLD" if fold else "KEEP"
    out["verdict_rule"] = "FOLD if at either f endpoint no 32-grid b meets T(b, nr_med) <= TPOT/1.1, or capacity < 1.1 x 0.4394 req/s"
    (HERE / "analysis_g6_sarathi_forecast.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"verdict": out["verdict"], "nr_med": nr_med, "Lbar": round(lbar), **{e: {k: v for k, v in d.items() if k != "feasible_b"} for e, d in out["ends"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
