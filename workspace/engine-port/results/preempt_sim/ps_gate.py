#!/usr/bin/env python3
"""Tuning, evaluation and the judged rule of the preemption gate (PREREG rev1 sec 3.5, 6).  CPU 재분석·미감사·인용 불가.

  python3 ps_gate.py tune  <cond-name>     tuning windows only -> out_<date>/TUNED_<cond>.json   (commit before eval)
  python3 ps_gate.py eval  <cond-name>     evaluation windows  -> out_<date>/EVAL_<cond>.json    (main cell: only after seal + TUNED commit)
Conditions are named in CONDS.  The main judged cell is "main".
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_metrics as M  # noqa: E402
import ps_run as R  # noqa: E402

DATE = R.DATE
OUT = HERE / f"out_{DATE}"
INF = math.inf
TAUS = [INF, 0.0, 1.0, 5.0]
THETA_P = [0.5, 1.0, 2.0, 4.0]
THETA_G = [0.05, 0.1, 0.2, 0.5]
THETA_D = [2.0, 5.0, 10.0]
DISP = ["pause", "evict"]
MIXED = [False, True]
THRESH = 0.03            # 3 %p (gate 3)
MIN_CLASS_N = 200        # pooled evaluation-window count for a class to be judged
N_BOOT = 10000
BOOT_SEED = 20261214
DEGEN = (0.10, 0.95)

# name -> condition.  main = the single judged cell (PREREG 6.1).  Others are descriptive.
CONDS = {
    "main": {"rate": 0.4394, "k": 5, "tpot_mult": 5, "recompute": "on", "n_win": 32},
    "k3": {"rate": 0.4394, "k": 3, "tpot_mult": 5, "recompute": "on", "n_win": 32},
    "k10": {"rate": 0.4394, "k": 10, "tpot_mult": 5, "recompute": "on", "n_win": 32},
    "tpot3": {"rate": 0.4394, "k": 5, "tpot_mult": 3, "recompute": "on", "n_win": 32},
    "rc_mid": {"rate": 0.4394, "k": 5, "tpot_mult": 5, "recompute": "mid", "n_win": 32},
    "rc_off": {"rate": 0.4394, "k": 5, "tpot_mult": 5, "recompute": "off", "n_win": 32},
    "r0.300": {"rate": 0.30, "k": 5, "tpot_mult": 5, "recompute": "on", "n_win": 32},
    "r0.375": {"rate": 0.375, "k": 5, "tpot_mult": 5, "recompute": "on", "n_win": 32},
    "r0.469": {"rate": 0.4688, "k": 5, "tpot_mult": 5, "recompute": "on", "n_win": 32},
    "r0.659": {"rate": 0.6592, "k": 5, "tpot_mult": 5, "recompute": "on", "n_win": 16},
}


ARM_RANK = {"N1": 0, "N1t": 1, "N2": 2, "N3": 3, "N4": 4, "N5": 5, "N6": 6, "Pb": 10, "Pd": 11, "Pc": 12}   # tie-break: simpler arm first (audit r1 B1)
T_975_DF15 = 2.131


def nonpre_specs():
    s = [{"arm": "N1"}, {"arm": "N2"}, {"arm": "N4"}]
    s += [{"arm": "N1t", "tau": t, "mixed": m} for t, m in itertools.product(TAUS, MIXED)]                       # audit r1 M1
    s += [{"arm": "N6", "order": "sjf", "tau": t, "theta_g": g, "mixed": m} for t, g, m in itertools.product(TAUS, THETA_G, MIXED)]
    s += [{"arm": "N3", "tau": t} for t in TAUS] + [{"arm": "N5", "tau": t} for t in TAUS]
    s += [{"arm": "N6", "tau": t, "theta_g": g, "mixed": m} for t, g, m in itertools.product(TAUS, THETA_G, MIXED)]
    return s


def pre_specs_stage1():
    s = [{"arm": "Pb", "tau": t, "theta_p": p, "mixed": m} for t, p, m in itertools.product(TAUS, THETA_P, MIXED)]
    s += [{"arm": "Pd", "tau": t, "theta_p": p, "theta_g": g, "mixed": m} for t, p, g, m in itertools.product(TAUS, [-INF] + THETA_P, THETA_G, MIXED)]
    return s


def pc_specs(best_pb):
    return [dict(best_pb, arm="Pc", theta_d=d, disp=x) for d, x in itertools.product(THETA_D, DISP)]


def _key(spec):
    return json.dumps(spec, sort_keys=True)


def _wins(split, n_win):
    return [k for k in range(n_win) if R.split_of(k) == split]


def summarize(per_win):
    acts = {}
    for r in per_win.values():
        for k, v in r["disp"].items():
            acts[k] = acts.get(k, 0) + v
    return {"ttft": R.pooled(per_win, "ok_ttft"), "dec": R.pooled(per_win, "ok_dec"), "joint": R.pooled(per_win, "ok"), "acts": acts}


def select_best(keys, summ, grid_index):
    """Highest TTFT attainment; ties -> simpler arm (ARM_RANK), then earlier grid position (audit r1 B1)."""
    return min(keys, key=lambda k: (-summ[k]["ttft"]["attain"], ARM_RANK[json.loads(k)["arm"]], grid_index[k]))


def pc_active(summ_k):
    a = summ_k["acts"]
    return (a.get("pause_d", 0) + a.get("evict", 0)) > 0


def select_stars(summ, grid_index):
    nkeys = [k for k in summ if json.loads(k)["arm"] in ("N1", "N1t", "N2", "N3", "N4", "N5", "N6")]
    n_star = select_best(nkeys, summ, grid_index)
    floor_dec = summ[n_star]["dec"]["attain"] - THRESH
    pre = [k for k in summ if json.loads(k)["arm"] in ("Pb", "Pd") or (json.loads(k)["arm"] == "Pc" and pc_active(summ[k]))]
    ok = [k for k in pre if summ[k]["dec"]["attain"] >= floor_dec]
    return n_star, (select_best(ok, summ, grid_index) if ok else None)


def tune(name):
    cond = CONDS[name]
    wins = _wins("tune", cond["n_win"])
    specs1 = nonpre_specs() + pre_specs_stage1()
    res = R.run_many(specs1, cond, wins)
    summ = {k: summarize(v) for k, v in res.items()}
    grid_index = {_key(sp): i for i, sp in enumerate(specs1)}
    best = lambda keys: select_best(keys, summ, grid_index)  # noqa: E731
    pb_keys = [_key(s) for s in pre_specs_stage1() if s["arm"] == "Pb"]
    best_pb = json.loads(best(pb_keys))
    pcs = pc_specs(best_pb)
    pc = R.run_many(pcs, cond, wins)
    for i, sp in enumerate(pcs):
        grid_index[_key(sp)] = len(specs1) + i
    for k, v in pc.items():
        summ[k] = summarize(v)
    n_star, p_star = select_stars(summ, grid_index)
    comp = {
        "N3": best([_key(s) for s in nonpre_specs() if s["arm"] == "N3"]),
        "N6": best([_key(s) for s in nonpre_specs() if s["arm"] == "N6"]),
        "Pb": _key(best_pb),
        "Pc": best([k for k in pc if pc_active(summ[k])] or [k for k in pc]),
        "Pd": best([_key(s) for s in pre_specs_stage1() if s["arm"] == "Pd"]),
    }
    import ps_digest as D
    out = {"label": "CPU 재분석·미감사·인용 불가 — tuning windows only", "cond": cond, "windows": wins, "N_star": n_star, "P_star": p_star,
           "digest": D.make()["digest"], "P_star_acts": summ[p_star]["acts"] if p_star else None,
           "P_star_rule": "max tune-pooled TTFT attainment among Pb/Pd and ACTIVE Pc configs whose tune-pooled decode-side cumulative attainment >= N* - 0.03; "
                          "ties -> simpler arm then earlier grid position",
           "components": comp, "summary": summ}
    (OUT / f"TUNED_{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def boot_ci(pw_a, pw_b, which, wins, cls=None):
    """Window-level paired bootstrap of the pooled-attainment difference a - b (percentile 95 %)."""
    def counts(pw, w):
        r = pw[w]
        if cls is None:
            return r[which], r["n"]
        cw = {"ok": "class_ok", "ok_ttft": "class_ok_ttft", "ok_dec": "class_ok_dec"}[which]
        return r[cw][cls], r["class_n"][cls]
    rng = random.Random(BOOT_SEED)
    diffs = []
    for _ in range(N_BOOT):
        s = [rng.choice(wins) for _ in wins]
        oa = sum(counts(pw_a, w)[0] for w in s)
        ob = sum(counts(pw_b, w)[0] for w in s)
        n = sum(counts(pw_a, w)[1] for w in s)
        if n:
            diffs.append((oa - ob) / n)
    diffs.sort()
    return [M.percentile(diffs, 2.5), M.percentile(diffs, 97.5)]


def evaluate(name):
    cond = CONDS[name]
    tuned = json.loads((OUT / f"TUNED_{name}.json").read_text())
    wins = _wins("eval", cond["n_win"])
    keys = {"F0": _key({"arm": "F0"}), "N*": tuned["N_star"]}
    if tuned["P_star"]:
        keys["P*"] = tuned["P_star"]
    for c, k in tuned["components"].items():
        keys["comp_" + c] = k
    keys["O"] = _key({"arm": "O"})
    specs = {json.loads(k)["arm"] if False else k: json.loads(k) for k in set(keys.values())}
    res = R.run_many(list(specs.values()), cond, wins)
    pw = {lab: res[_key(specs[k])] for lab, k in keys.items()}
    summ = {lab: summarize(v) for lab, v in pw.items()}
    f0 = summ["F0"]["ttft"]["attain"]
    out = {"label": "CPU 재분석·미감사·인용 불가", "cond": cond, "windows": wins, "arms": keys, "summary": summ,
           "per_window": {lab: {str(w): {x: v[w][x] for x in ("n", "ok_ttft", "ok_dec", "ok", "disp", "paused_s", "recompute_s", "ttft")} for w in wins} for lab, v in pw.items()}}
    degenerate = not (DEGEN[0] <= f0 <= DEGEN[1])
    out["degenerate_F0_ttft"] = {"F0": f0, "degenerate": degenerate}
    if "P*" not in pw:
        out["label_gate"] = "불통과-가드레일 (튜닝 창에서 decode 가드레일을 지키는 선점 설정 없음)"
        return _write(name, out)
    out.update(judge(pw["P*"], pw["N*"], wins, degenerate))
    comp = {}
    s_ = lambda lab_: summ[lab_]["ttft"]["attain"]  # noqa: E731
    comp["a_reorder(N3-F0)"] = s_("comp_N3") - s_("F0")
    comp["b_prefill_pause(Pb-N3)"] = s_("comp_Pb") - s_("comp_N3")
    comp["c_decode_sacrifice(Pc-Pb)"] = s_("comp_Pc") - s_("comp_Pb")
    comp["d_decode_preempt(Pd-N6)"] = s_("comp_Pd") - s_("comp_N6")
    out["components_ttft"] = comp
    return _write(name, out)


def judge(a, b, wins, degenerate=False):
    """Pure judged rule (PREREG rev1 sec 6.2): a = P* per-window results, b = N* per-window results (same windows)."""
    sa, sb = summarize({w: a[w] for w in wins}), summarize({w: b[w] for w in wins})
    d_tt = sa["ttft"]["attain"] - sb["ttft"]["attain"]
    d_dec = sa["dec"]["attain"] - sb["dec"]["attain"]
    ci = boot_ci(a, b, "ok_ttft", wins)
    per = [(a[w]["ok_ttft"] - b[w]["ok_ttft"]) / a[w]["n"] for w in wins]
    m = sum(per) / len(per)
    sd = math.sqrt(sum((x - m) ** 2 for x in per) / (len(per) - 1)) if len(per) > 1 else 0.0
    t_int = [m - T_975_DF15 * sd / math.sqrt(len(per)), m + T_975_DF15 * sd / math.sqrt(len(per))]     # descriptive (audit r1 MINOR 5; df 15 for 16 windows)
    cls = {}
    for c in M.CLASS_NAMES:
        n = sa["ttft"]["class_n"][c]
        cls[c] = {"n": n, "eligible": n >= MIN_CLASS_N,
                  "d_ttft": (sa["ttft"]["class"][c] or 0) - (sb["ttft"]["class"][c] or 0),
                  "d_dec": (sa["dec"]["class"][c] or 0) - (sb["dec"]["class"][c] or 0),
                  "ci_ttft": boot_ci(a, b, "ok_ttft", wins, c)}
    crit = {"i_ci_lower_gt_0": ci[0] > 0, "ii_delta_ge_3pp": d_tt >= THRESH,
            "iii_no_class_loss": all(v["d_ttft"] >= -THRESH for v in cls.values() if v["eligible"]),
            "iv_decode_guardrail": d_dec >= -THRESH and all(v["d_dec"] >= -THRESH for v in cls.values() if v["eligible"])}
    if degenerate:
        lab = "판정 안 함 (F0 퇴화)"
    elif crit["i_ci_lower_gt_0"] and crit["ii_delta_ge_3pp"] and crit["iii_no_class_loss"] and crit["iv_decode_guardrail"]:
        lab = "통과"
    elif not (crit["i_ci_lower_gt_0"] and crit["ii_delta_ge_3pp"]):
        lab = "불통과-이득 없음"
    elif not crit["iii_no_class_loss"]:
        lab = "불통과-등급 손실"
    else:
        lab = "불통과-가드레일"
    return {"delta_ttft": d_tt, "ci_ttft": ci, "t_interval_ttft_descriptive": t_int, "delta_dec": d_dec, "class": cls, "criteria": crit, "label_gate": lab}


def _git_clean_committed(path: Path) -> bool:
    import subprocess
    rel = str(path)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=HERE, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=HERE).returncode == 0
    return tracked and clean


def guard(mode, name):
    """Seal / order guards (PREREG rev1 sec 10; audit r1 M6, M8).  Returns an error string or None."""
    import ps_digest as D
    if not (HERE / "SEAL_NOTE_PREEMPT_SIM.txt").exists():
        return "no seal (SEAL_NOTE_PREEMPT_SIM.txt)"
    if D.check(HERE / "HARNESS_DIGEST_PREEMPT_SIM.txt") != 0:
        return "harness digest differs from the seal"
    if (mode in ("tune", "eval") and name != "main") or mode == "two":
        if not (OUT / "EVAL_main.json").exists():
            return "order: main tune -> main eval -> other conditions (EVAL_main.json missing)"
    if mode == "eval":
        tf = OUT / f"TUNED_{name}.json"
        if not tf.exists():
            return "tune first"
        if not _git_clean_committed(tf):
            return "TUNED file must be committed and unmodified before evaluation"
        if json.loads(tf.read_text()).get("digest") != D.make()["digest"]:
            return "TUNED digest differs from the current harness"
        if (OUT / f"EVAL_{name}.json").exists():
            return "evaluation already run once (EVAL file exists)"
    return None


def two_instance():
    """2 instances (PREREG 6.6, [유도], not judged): same trace windows at 2x rate (0.8788 req/s, 16 windows), static length router (input >= 16k -> instance 1),
    each instance runs the main-cell tuned arm.  Migration is not implemented in this pass."""
    tuned = json.loads((OUT / "TUNED_main.json").read_text())
    cond = dict(CONDS["main"], n_win=16)
    wins = list(range(16))
    out = {"label": "CPU 재분석·미감사·인용 불가 — 2대, 보정 없는 [유도], 판정 아님", "cond": cond, "router": "static input >= 16384 -> instance 1", "arms": {}}
    keys = {"F0": _key({"arm": "F0"}), "N*": tuned["N_star"]}
    if tuned["P_star"]:
        keys["P*"] = tuned["P_star"]
    for lab, k in keys.items():
        res = R.run_many([json.loads(k)], cond, wins, instances=2)
        out["arms"][lab] = {"spec": k, **summarize(res[k])}
    (OUT / "TWO_INSTANCE_main.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def _write(name, out):
    (OUT / f"EVAL_{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    return out


if __name__ == "__main__":
    mode, name = sys.argv[1], sys.argv[2]
    err = guard(mode, name)
    if err:
        sys.exit("refuse: " + err)
    if mode == "tune":
        t = tune(name)
        print(name, "N*", t["N_star"], "P*", t["P_star"])
        for lab, k in [("N*", t["N_star"]), ("P*", t["P_star"])] + list(t["components"].items()):
            if k:
                s = t["summary"][k]
                print(f"  {lab:4s} ttft {s['ttft']['attain']:.3f} dec {s['dec']['attain']:.3f} joint {s['joint']['attain']:.3f}  {k}")
    elif mode == "two":
        o = two_instance()
        for lab, v in o["arms"].items():
            print(lab, "ttft %.3f dec %.3f joint %.3f" % (v["ttft"]["attain"], v["dec"]["attain"], v["joint"]["attain"]))
    elif mode == "eval":
        e = evaluate(name)
        print(name, e.get("label_gate"), "dTTFT", e.get("delta_ttft"), "CI", e.get("ci_ttft"), "dDec", e.get("delta_dec"))
