#!/usr/bin/env python3
"""Selection, evaluation and reading rules of PREREG_SLO.  CPU 재분석·미감사·인용 불가.

  slo_gate.py accept            tuning windows only: the new runner must reproduce the sealed tuning tables (k = 3, 5, 10) and the 2026-12-15 one-parked tuning table
  slo_gate.py tune <cond|all>   tuning windows only -> out_2026-12-16/TUNED_SLO_<cond>.json     (needs the seal; commit before eval)
  slo_gate.py eval <cond|all>   evaluation windows, once -> out_2026-12-16/EVAL_SLO_<cond>.json
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import subprocess
import sys

import slo_run as S
from slo_run import HERE, K1, M, R, SIM

sys.path.insert(0, str(SIM))
import ps_digest as D  # noqa: E402
import ps_gate as G  # noqa: E402

OUT = HERE / "out_2026-12-16"
SEAL, DIG = HERE / "SEAL_NOTE_PREEMPT_SLO.txt", HERE / "HARNESS_DIGEST_PREEMPT_SLO.txt"
PREREG = HERE / "PREREG_SLO_rev1_2026-12-16.html"
SEALED_DIGEST = "853ae5bfa11b25b626a6aea2711f82359518194100e711512fd147f02e54a156"       # sealed gate harness (HARNESS_DIGEST_PREEMPT_SIM.txt)
SEALED = {"mult_k3": "k3", "mult_k5": "main", "mult_k10": "k10"}
PRIOR = ("F0", "B", "X", "XT", "XS")                                                    # F0 also stands for the Premix-style rule (PREREG_SLO sec 4.3)
PRIOR_SPECS = [{"arm": a, "mixed": m} for a in PRIOR[1:] for m in G.MIXED]
ROOM = 0.90                                                                             # N* at or above this: little room left for a gain
CHUNK_MODES = ("c2048", "c1024")
XQ_SPECS = [{"arm": "XQ", "tau": t, "mixed": m} for t, m in itertools.product(G.TAUS, G.MIXED)]
F0 = {"arm": "F0"}
key = G._key


# ------------------------------------------------------------------ selection (tuning windows)
def select_prior(summ):
    """Best setting per prior-style arm, then the best arm; ties -> order of PRIOR and of the grid (max keeps the first)."""
    d = {"F0": key(F0)} | {a: max((key(s) for s in PRIOR_SPECS if s["arm"] == a), key=lambda k: summ[k]["ttft"]["attain"]) for a in PRIOR[1:]}
    return d, max(d, key=lambda a: summ[d[a]]["ttft"]["attain"])


def k1_select(per):
    """Same selection as posthoc_engine_retune.select (N6 best; P = best Pb/Pd within the decode guardrail of N6)."""
    specs = [key(s) for s in K1.specs()]
    return K1.select({k: {"ttft_attain": v["ttft"]["attain"], "dec_attain": v["dec"]["attain"]} for k, v in per.items()}, specs)


def base_table(cond, mode="full"):
    """The sealed selection procedure (ps_gate.tune) under this threshold formula."""
    specs = G.nonpre_specs() + G.pre_specs_stage1()
    summ = {k: G.summarize(v) for k, v in S.run_many(specs, cond, S.TUNE, mode).items()}
    gi = {key(s): i for i, s in enumerate(specs)}
    pb = G.select_best([key(s) for s in specs if s["arm"] == "Pb"], summ, gi)
    pcs = G.pc_specs(json.loads(pb))
    for i, s in enumerate(pcs):
        gi[key(s)] = len(specs) + i
    summ.update({k: G.summarize(v) for k, v in S.run_many(pcs, cond, S.TUNE, mode).items()})
    n, p = G.select_stars(summ, gi)
    n3 = G.select_best([key(s) for s in specs if s["arm"] == "N3"], summ, gi)
    return summ, n, p, {"N3": n3, "Pb": pb}


def tune(cond):
    if cond in SEALED:                                               # sealed choice; the table itself was reproduced by `accept`
        t = json.loads((SIM / "out_2026-12-14" / f"TUNED_{SEALED[cond]}.json").read_text())
        summ, n, p, comp = {}, t["N_star"], t["P_star"], {c: t["components"][c] for c in ("N3", "Pb")}
    else:
        summ, n, p, comp = base_table(cond)
    px = {k: G.summarize(v) for k, v in S.run_many([F0] + PRIOR_SPECS + XQ_SPECS, cond, S.TUNE).items()}
    prior, best = select_prior(px)
    xq = max((key(s) for s in XQ_SPECS), key=lambda k: px[k]["ttft"]["attain"])
    k1 = {k: G.summarize(v) for k, v in S.run_many(K1.specs(), cond, S.TUNE, "k1").items()}
    chunk = {}
    for m in CHUNK_MODES if cond in SEALED else ():                  # descriptive: every arm is tuned again for the smaller chunk
        cs, cn, cp, cc = base_table(cond, m)
        cx = {k: G.summarize(v) for k, v in S.run_many([F0] + PRIOR_SPECS, cond, S.TUNE, m).items()}
        chunk[m] = {"arms": {"N*": cn, "P*": cp, "Pb": cc["Pb"], **select_prior(cx)[0]}, "summary": cs, "summary_prior": cx}
    out = {"label": "CPU 재분석·미감사·인용 불가 — tuning windows only", "cond": cond, "windows": S.TUNE, "digest": digest()["digest"], "N_star": n, "P_star": p,
           "components": comp, "prior": prior, "prior_best": best, "XQ": xq, "k1": k1_select(k1), "chunk": chunk, "summary": summ, "summary_prior": px, "summary_k1": k1}
    (OUT / f"TUNED_SLO_{cond}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ------------------------------------------------------------------ evaluation
def boot_ci(a, b, which, wins, cls=None, level=95.0):
    """ps_gate.boot_ci (same seed and draws) with a selectable level."""
    if level == 95.0:
        return G.boot_ci(a, b, which, wins, cls)
    assert cls is None
    rng, diffs = random.Random(G.BOOT_SEED), []
    for _ in range(G.N_BOOT):
        s = [rng.choice(wins) for _ in wins]
        diffs.append(sum(a[w][which] - b[w][which] for w in s) / sum(a[w]["n"] for w in s))
    diffs.sort()
    return [M.percentile(diffs, (100 - level) / 2), M.percentile(diffs, 100 - (100 - level) / 2)]


def sign(ci):
    return "+" if ci[0] > 0 else ("-" if ci[1] < 0 else "0")


def compare(a, b, wins):
    j = G.judge(a, b, wins)
    return {"d_ttft": j["delta_ttft"], "ci95": j["ci_ttft"], "ci98_3": boot_ci(a, b, "ok_ttft", wins, level=100 - 5 / 3), "t_interval": j["t_interval_ttft_descriptive"], "sign": sign(j["ci_ttft"]), "d_dec": j["delta_dec"],
            "class": {c: dict(v, sign=sign(v["ci_ttft"])) for c, v in j["class"].items()}, "rev1_criteria": j["criteria"], "rev1_label": j["label_gate"],
            "d_joint": (sum(a[w]["ok"] for w in wins) - sum(b[w]["ok"] for w in wins)) / sum(a[w]["n"] for w in wins)}


def describe(pw):
    v = [x for r in pw.values() for x in r["ttft_vals"]]
    dw = [x for r in pw.values() for x in r["dwell"]]
    add = lambda f: {c: sum(r[f][c] for r in pw.values()) for c in M.CLASS_NAMES}  # noqa: E731
    s = G.summarize(pw)
    return {"ttft": s["ttft"], "dec": s["dec"], "joint": s["joint"], "ttft_and_itl_p95": sum(r["ok_itl"] for r in pw.values()) / len(v), "acts": s["acts"],
            "ttft_s": {f"p{q}": M.percentile(v, q) for q in (50, 95, 99)}, "max_parked": max(r["max_parked"] for r in pw.values()), "paused_req_class": add("paused_req_class"),
            "checks": add("checks"), "holds": add("holds"), "dwell_s": {f"p{q}": M.percentile(dw, q) for q in (50, 90, 99)} | {"max": max(dw)} if dw else None}


def check_sealed(cond, summ):
    """Evaluation must reproduce the sealed F0 / N* / P* counts for the multiplicative formula, else stop."""
    ref = json.loads((SIM / "out_2026-12-14" / f"EVAL_{SEALED[cond]}.json").read_text())["summary"]
    for a in ("F0", "N*", "P*"):
        for m in ("ttft", "dec", "joint"):
            if summ[a][m] != ref[a][m]:
                raise SystemExit(f"STOP: {cond} {a} {m} differs from the sealed evaluation")


def evaluate(cond):
    """Writes a start marker first, so an interrupted or stopped evaluation still counts as the one run (audit r1 M6)."""
    with open(OUT / f"EVAL_SLO_{cond}.started", "x") as fh:
        fh.write(digest()["digest"] + "\n")
    t = json.loads((OUT / f"TUNED_SLO_{cond}.json").read_text())
    arms = {"F0": key(F0), "N*": t["N_star"], "P*": t["P_star"], "N3": t["components"]["N3"], "Pb": t["components"]["Pb"], **{a: t["prior"][a] for a in PRIOR[1:]}, "XQ": t["XQ"]}
    arms = {a: k for a, k in arms.items() if k}
    res = S.run_many([json.loads(k) for k in sorted(set(arms.values()))], cond, S.EVAL)
    pw = {a: res[k] for a, k in arms.items()}
    k1a = {a: k for a, k in t["k1"].items() if k}
    r1 = S.run_many([json.loads(k) for k in sorted(set(k1a.values()))], cond, S.EVAL, "k1")
    p1 = {a: r1[k] for a, k in k1a.items()}
    summ = {a: describe(v) for a, v in pw.items()}
    if cond in SEALED:
        check_sealed(cond, {a: G.summarize(pw[a]) for a in ("F0", "N*", "P*")})
    f0 = summ["F0"]["ttft"]["attain"]
    out = {"label": "CPU 재분석·미감사·인용 불가", "cond": cond, "digest": digest()["digest"], "windows": S.EVAL, "arms": arms, "arms_k1": k1a, "prior_best": t["prior_best"], "summary": summ,
           "summary_k1": {a: describe(v) for a, v in p1.items()}, "degenerate": not (G.DEGEN[0] <= f0 <= G.DEGEN[1]), "cmp": {}, "cmp_k1": {}}
    ev_best = max(PRIOR, key=lambda a: summ[a]["ttft"]["attain"])
    out["prior_best_on_eval"] = ev_best
    pairs = {f"{a}-N*": (a, "N*") for a in PRIOR} | {"Pb-N*": ("Pb", "N*")}
    if "P*" in pw:
        pairs |= {"P*-N*": ("P*", "N*"), "P*-prior_best": ("P*", t["prior_best"]), "P*-eval_best": ("P*", ev_best), "P*-XQ": ("P*", "XQ"), "P*-Pb": ("P*", "Pb")} | {f"P*-{a}": ("P*", a) for a in PRIOR}
    out["cmp"] = {n: compare(pw[a], pw[b], S.EVAL) for n, (a, b) in pairs.items()}
    if "P*" in p1:
        out["cmp_k1"] = {"P*-N6": compare(p1["P*"], p1["N6"], S.EVAL), "P*-X": compare(p1["P*"], pw["X"], S.EVAL)}
    out["summary_chunk"], out["cmp_chunk"] = {}, {}
    for m, c in t["chunk"].items():
        ca = {a: k for a, k in c["arms"].items() if k}
        rc = S.run_many([json.loads(k) for k in sorted(set(ca.values()))], cond, S.EVAL, m)
        pc = {a: rc[k] for a, k in ca.items()}
        out["summary_chunk"][m] = {a: describe(v) for a, v in pc.items()}
        out["cmp_chunk"][m] = {f"P*-{a}": compare(pc["P*"], pc[a], S.EVAL) for a in pc if a != "P*"} if "P*" in pc else {}
        out["cmp_chunk"][m] |= {f"{a}(this chunk)-P*(8192)": compare(pc[a], pw["P*"], S.EVAL) for a in PRIOR if "P*" in pw}
    out["ok_ttft"] = {a: {str(w): [r["ok_ttft"], r["n"]] for w, r in v.items()} for a, v in pw.items()}
    (OUT / f"EVAL_SLO_{cond}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ------------------------------------------------------------------ reading rules (PREREG_SLO sec 5), pure functions
def drop_ci(m, o, hi, lo):
    """95 % window-paired interval of [hi - lo](formula m) - [hi - lo](formula o); m, o = the ok_ttft tables of two EVAL files (same windows, same requests)."""
    ws = sorted(m[hi], key=int)
    d = {w: (m[hi][w][0] - m[lo][w][0]) - (o[hi][w][0] - o[lo][w][0]) for w in ws}
    rng, v = random.Random(G.BOOT_SEED), []
    for _ in range(G.N_BOOT):
        x = [rng.choice(ws) for _ in ws]
        v.append(sum(d[w] for w in x) / sum(m[hi][w][1] for w in x))
    v.sort()
    return [M.percentile(v, 2.5), M.percentile(v, 97.5)]


def read_k(add, lon):
    """One k.  add / lon = {"sign": '+', '-', '0' or 'none', "n_star": attainment of N*, "drop": lower bound of the 95 % interval of gain(multiplicative) - gain(this)}."""
    if add["sign"] == "+":
        return "kept"
    if add["sign"] == "none":
        return "no_candidate"                                        # no preemptive setting inside the decode guardrail: nothing to judge
    if add["sign"] == "0" and add["n_star"] >= ROOM:                 # a measurable loss is never explained away by little room
        return "little_room"
    if lon["sign"] == "+":
        return "lost_but_kept_when_only_long_tightened"
    if (lon["sign"] == "-" or (lon["sign"] == "0" and lon["n_star"] < ROOM)) and add["drop"] > 0 and lon["drop"] > 0:
        return "depends_on_length_proportional_room"
    return "lost_cause_unresolved"


def read_formula(add, lon):
    """Three cells each, in k order.  The headline "kept" needs all three additive cells to be '+'."""
    per = {str(k): read_k(a, b) for k, a, b in zip(S.KS, add, lon)}
    return {"kept_all_k": all(v == "kept" for v in per.values()), "per_k": per, "long_only_not_plus_k": [k for k, b in zip(S.KS, lon) if b["sign"] != "+"]}


def read_prior(signs):
    """signs = {prior-style arm: signs of P* - arm in k order}.  "higher" only when every comparison with every arm is '+'."""
    at = lambda x: {a: [k for k, s in zip(S.KS, v) if s == x] for a, v in signs.items() if x in v}  # noqa: E731
    return {"higher_than_every_prior_arm_all_k": all(s == "+" for v in signs.values() for s in v), "not_distinguished": at("0"), "lower": at("-"), "no_candidate": at("none")}


def facts(c):
    """What every sentence must carry next to the sign (audit r1 M3)."""
    return {"d_ttft": c["d_ttft"], "ci95": c["ci95"], "below_3pp": c["d_ttft"] < G.THRESH, "rev1_label": c["rev1_label"], "negative_classes": [x for x, v in c["class"].items() if v["sign"] == "-"]}


def load_evals():
    ev, want = {c: json.loads((OUT / f"EVAL_SLO_{c}.json").read_text()) for c in S.CONDS}, digest()["digest"]
    if any(e["digest"] != want for e in ev.values()):
        raise SystemExit("an evaluation file comes from another harness")
    if any(e["degenerate"] for e in ev.values()):
        raise SystemExit("a degenerate cell: no reading")
    return ev


def readout():
    ev = load_evals()

    def cell(form, k, hi):
        e = ev[f"{form}_k{k}"]
        n = e["summary"]["N*"]["ttft"]["attain"]
        if f"{hi}-N*" not in e["cmp"]:
            return {"sign": "none", "n_star": n, "drop": None}
        return {"sign": e["cmp"][f"{hi}-N*"]["sign"], "n_star": n, "drop": drop_ci(ev[f"mult_k{k}"]["ok_ttft"], e["ok_ttft"], hi, "N*")[0]}
    row = lambda form, hi: [cell(form, k, hi) for k in S.KS]  # noqa: E731
    sg = lambda f, g, n: [ev[f"{f}_k{k}"][g][n]["sign"] if n in ev[f"{f}_k{k}"][g] else "none" for k in S.KS]  # noqa: E731
    out = {"label": "CPU 재분석·미감사·인용 불가", "digest": digest()["digest"], "formula": {hi: read_formula(row("add", hi), row("long_only", hi)) for hi in ("P*", "Pb")},
           "cells": {f: {hi: row(f, hi) for hi in ("P*", "Pb")} for f in S.FORMS}, "prior": read_prior({a: sg("mult", "cmp", f"P*-{a}") for a in PRIOR}),
           "facts": {c: {n: facts(v) for n, v in e["cmp"].items()} for c, e in ev.items()},
           "pause_for_decode": {c: {a: [e["summary"][a]["acts"]["pause_p_for_decode"], e["summary"][a]["acts"]["pause_p"]] for a in ("P*", "Pb") if a in e["summary"]} for c, e in ev.items()},
           "signs_k1": {f: sg(f, "cmp_k1", "P*-N6") for f in S.FORMS}}
    (OUT / "READOUT_SLO.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ------------------------------------------------------------------ acceptance, seal, guards
def accept():
    """Returns a list of differences (empty = the new runner reproduces the sealed tuning)."""
    bad = []
    for cond, name in SEALED.items():
        ref = json.loads((SIM / "out_2026-12-14" / f"TUNED_{name}.json").read_text())
        summ, n, p, comp = base_table(cond)
        if (n, p, comp["N3"], comp["Pb"]) != (ref["N_star"], ref["P_star"], ref["components"]["N3"], ref["components"]["Pb"]):
            bad.append(f"{cond}: selection")
        if set(summ) != set(ref["summary"]):
            bad.append(f"{cond}: spec set")
        for k, v in ref["summary"].items():
            if any(summ[k][m] != v[m] for m in ("ttft", "dec", "joint")) or any(abs(summ[k]["acts"][a] - v["acts"][a]) > 1e-9 for a in v["acts"]):
                bad.append(f"{cond}: {k}")
        print(cond, len(ref["summary"]), "settings compared, differences so far", len(bad), flush=True)
    ref = json.loads((SIM / "out_2026-12-15" / "RETUNE_engine_main_TUNE.json").read_text())
    k1 = {k: G.summarize(v) for k, v in S.run_many(K1.specs(), "mult_k5", S.TUNE, "k1").items()}
    if k1_select(k1) != ref["stars"]:
        bad.append("k1: selection")
    bad += [f"k1: {k}" for k, v in ref["summary"].items() if (k1[k]["ttft"]["attain"], k1[k]["dec"]["attain"], k1[k]["acts"]["pause_p"]) != (v["ttft_attain"], v["dec_attain"], v["pause_p"])]
    print("k1", len(ref["summary"]), "settings compared")
    return bad


def digest():
    """New files + the sealed inputs they read + the digest of the sealed harness."""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    fs = [HERE / f for f in ("ps_policy_slo.py", "slo_run.py", "slo_gate.py", "out_2026-12-16/S3_coords.json")] + [PREREG, SIM / "posthoc_engine_retune.py"]
    fs += [SIM / "out_2026-12-14" / f"{a}_{c}.json" for a in ("TUNED", "EVAL") for c in SEALED.values()] + [SIM / "out_2026-12-15" / "RETUNE_engine_main_TUNE.json"]
    d = {"files": {str(p.relative_to(HERE.parent)): sha(p) for p in fs}, "sealed_harness": D.make()["digest"]}
    if d["sealed_harness"] != SEALED_DIGEST:
        raise SystemExit("the sealed gate harness changed")
    d["digest"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


def committed(p):
    q = lambda *a: subprocess.run(["git", *a, str(p)], cwd=HERE, capture_output=True).returncode == 0  # noqa: E731
    return q("ls-files", "--error-unmatch") and q("diff", "--quiet", "HEAD", "--")


def guard(mode, cond):
    if not SEAL.exists() or not DIG.exists() or not committed(SEAL) or not committed(DIG):
        return "no committed seal"
    if json.loads(DIG.read_text()) != digest():
        return "digest differs from the seal"
    if f"digest: {digest()['digest']}" not in SEAL.read_text():
        return "digest differs from the one written in the seal note"
    if mode == "eval":
        for c in S.CONDS:                                             # every choice is fixed and committed before any evaluation window is run
            t = OUT / f"TUNED_SLO_{c}.json"
            if not t.exists() or not committed(t) or json.loads(t.read_text())["digest"] != digest()["digest"]:
                return f"TUNED_SLO_{c}.json missing, uncommitted or from another harness"
        if (OUT / f"EVAL_SLO_{cond}.json").exists() or (OUT / f"EVAL_SLO_{cond}.started").exists():
            return "evaluation already run once"
    elif mode == "tune" and (OUT / f"TUNED_SLO_{cond}.json").exists():
        return "already tuned"
    return None


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "accept":
        b = accept()
        print("ACCEPT" if not b else "FAIL", b[:10])
        sys.exit(1 if b else 0)
    if mode == "digest":
        if SEAL.exists():
            sys.exit("refuse: already sealed")
        DIG.write_text(json.dumps(digest(), indent=1, sort_keys=True) + "\n")
        print(digest()["digest"])
        sys.exit(0)
    if mode == "readout":
        if guard("readout", None):
            sys.exit("refuse: " + guard("readout", None))
        print(json.dumps(readout(), indent=1, ensure_ascii=False))
        sys.exit(0)
    for c in (S.CONDS if sys.argv[2] == "all" else [sys.argv[2]]):
        err = guard(mode, c)
        if err:
            sys.exit(f"refuse {c}: {err}")
        r = tune(c) if mode == "tune" else evaluate(c)
        if mode == "tune":
            print(c, "N*", r["N_star"], "P*", r["P_star"], "prior", r["prior_best"], r["prior"], "k1", r["k1"]["P*"], flush=True)
        else:
            print(c, {n: (round(100 * v["d_ttft"], 2), v["sign"]) for n, v in {**r["cmp"], **{"k1 " + a: b for a, b in r["cmp_k1"].items()}}.items()}, flush=True)
