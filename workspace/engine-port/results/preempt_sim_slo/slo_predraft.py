#!/usr/bin/env python3
"""Inputs of the PREREG draft that need no tuning and no threshold-reading policy.  CPU 재분석·미감사·인용 불가.
 1. S1 table from the sealed EVAL files (k = 3, 5, 10 were tuned and replayed per k).
 2. F0 attainment under the three threshold formulas (F0 never reads the threshold) -- degenerate-cell check only.
 3. Full-hit count: measured cached_tokens of Job 3 (0.6 lambda_sat cells) and the trace-side bound with an unlimited cache.
Output: out_2026-12-16/PREDRAFT_checks.json"""
import json
import sys

import slo_coords as C
from slo_coords import KS, LD, M, OUT, R, SIM, TMIN

sys.path.insert(0, str(SIM))
import ps_gate as G  # noqa: E402
import ps_windows as W  # noqa: E402

BLOCK = 512


def s1():
    out = {}
    for c, k in (("k3", 3), ("main", 5), ("k10", 10)):
        e = json.loads((SIM / f"out_2026-12-14/EVAL_{c}.json").read_text())
        pw = {a: {int(w): v for w, v in e["per_window"][a].items()} for a in ("N*", "P*")}
        s = e["summary"]
        out[k] = {"ttft": {a: s[a]["ttft"]["attain"] for a in ("F0", "N*", "P*")}, "joint": {a: s[a]["joint"]["attain"] for a in ("F0", "N*", "P*")},
                  "d_ttft": e["delta_ttft"], "ci_ttft": e["ci_ttft"], "ci_recomputed": G.boot_ci(pw["P*"], pw["N*"], "ok_ttft", e["windows"]),
                  "d_joint": s["P*"]["joint"]["attain"] - s["N*"]["joint"]["attain"], "ci_joint": G.boot_ci(pw["P*"], pw["N*"], "ok", e["windows"]),
                  "class": {x: {q: v[q] for q in ("n", "eligible", "d_ttft", "ci_ttft", "d_dec")} for x, v in e["class"].items()}, "label": e["label_gate"], "d_dec": e["delta_dec"]}
        assert out[k]["ci_ttft"] == out[k]["ci_recomputed"]
    return out


def forms(p50):
    fl = R.floor_fn()
    s = {k: (k - 1) * fl(p50) for k in KS}
    return {"mult": lambda L, k: max(TMIN, k * fl(L)), "add": lambda L, k: max(TMIN, fl(L) + s[k]), "long_only": lambda L, k: max(TMIN, min(k * fl(L), fl(L) + s[k]))}


def f0_cells(outs, p50):
    res = {}
    for nm, T in forms(p50).items():
        for k in KS:
            ok = {c: [] for c in M.CLASS_NAMES}
            for q in outs:
                ok[M.length_class(q["input_len"])].append(M.ttft(q) <= T(q["input_len"], k))
            n = sum(map(len, ok.values()))
            a = sum(map(sum, ok.values())) / n
            res[f"{nm}_k{k}"] = {"all": a, "class": {c: sum(v) / len(v) for c, v in ok.items()}, "degenerate": not (G.DEGEN[0] <= a <= G.DEGEN[1])}
    return res


def prefix_stats(reqs):
    """Reusable prefix = blocks already sent by earlier requests of the same cell; block 1 is the prefix common to the whole trace."""
    seen, r = set(), {"n": 0, "context_seen_before": 0, "all_but_last_block": 0, "cached_gt_0": 0, "cached_gt_1_block": 0, "cached_max": 0}
    for q in sorted(reqs, key=lambda q: q["arrival_s"]):
        m = 0
        for h in q["hash_ids"]:
            if h not in seen:
                break
            m += 1
        seen.update(q["hash_ids"])
        ct = q.get("cached_tokens") or 0
        r["n"] += 1
        r["context_seen_before"] += m >= 2
        r["all_but_last_block"] += m >= 2 and m >= len(q["hash_ids"]) - 1
        r["cached_gt_0"] += ct > 0
        r["cached_gt_1_block"] += ct > BLOCK
        r["cached_max"] = max(r["cached_max"], ct)
    return r


def main():
    outs = C.replay_f0()
    p50 = json.loads((OUT / "S3_coords.json").read_text())["L_p50"]
    meas = {f"{b}/{c}": prefix_stats(LD.load_cell(LD.JOB3, b, c, True, False)["requests"]) for b in LD.JOB3_BOOTS for c in ("f0.6_s1", "f0.6_s2")}
    tr = [prefix_stats(W.window(k, C.RATE)["requests"]) for k in C.WINS]
    res = {"label": "CPU 재분석·미감사·인용 불가", "s1": s1(), "f0": f0_cells(outs, p50), "full_hit_measured": meas,
           "full_hit_trace_bound": {x: sum(t[x] for t in tr) for x in ("n", "context_seen_before", "all_but_last_block")}}
    (OUT / "PREDRAFT_checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    r = main()
    for k, v in r["s1"].items():
        print(k, v)
    for k, v in r["f0"].items():
        print(k, round(v["all"], 4), {c: round(x, 3) for c, x in v["class"].items()}, v["degenerate"])
    print(r["full_hit_measured"], r["full_hit_trace_bound"])
