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
B_SPECS = [{"arm": "B", "mixed": m} for m in G.MIXED]
X_SPECS = [{"arm": "X", "mixed": m} for m in G.MIXED]
XQ_SPECS = [{"arm": "XQ", "tau": t, "mixed": m} for t, m in itertools.product(G.TAUS, G.MIXED)]
F0 = {"arm": "F0"}
key = G._key


# ------------------------------------------------------------------ selection (tuning windows)
def select_prior(summ):
    """Best setting per prior-style arm, then the best arm; ties -> F0, B, X and grid order."""
    best = lambda specs: max((key(s) for s in specs), key=lambda k: summ[k]["ttft"]["attain"])  # noqa: E731  (max keeps the first of ties)
    d = {"F0": key(F0), "B": best(B_SPECS), "X": best(X_SPECS)}
    return d, max(d, key=lambda a: summ[d[a]]["ttft"]["attain"])


def k1_select(per):
    """Same selection as posthoc_engine_retune.select (N6 best; P = best Pb/Pd within the decode guardrail of N6)."""
    specs = [key(s) for s in K1.specs()]
    return K1.select({k: {"ttft_attain": v["ttft"]["attain"], "dec_attain": v["dec"]["attain"]} for k, v in per.items()}, specs)


def base_table(cond):
    """The sealed selection procedure (ps_gate.tune) under this threshold formula."""
    specs = G.nonpre_specs() + G.pre_specs_stage1()
    summ = {k: G.summarize(v) for k, v in S.run_many(specs, cond, S.TUNE).items()}
    gi = {key(s): i for i, s in enumerate(specs)}
    pb = G.select_best([key(s) for s in specs if s["arm"] == "Pb"], summ, gi)
    pcs = G.pc_specs(json.loads(pb))
    for i, s in enumerate(pcs):
        gi[key(s)] = len(specs) + i
    summ.update({k: G.summarize(v) for k, v in S.run_many(pcs, cond, S.TUNE).items()})
    n, p = G.select_stars(summ, gi)
    n3 = G.select_best([key(s) for s in specs if s["arm"] == "N3"], summ, gi)
    return summ, n, p, {"N3": n3, "Pb": pb}


def tune(cond):
    if cond in SEALED:                                               # sealed choice; the table itself was reproduced by `accept`
        t = json.loads((SIM / "out_2026-12-14" / f"TUNED_{SEALED[cond]}.json").read_text())
        summ, n, p, comp = {}, t["N_star"], t["P_star"], {c: t["components"][c] for c in ("N3", "Pb")}
    else:
        summ, n, p, comp = base_table(cond)
    px = {k: G.summarize(v) for k, v in S.run_many([F0] + B_SPECS + X_SPECS + XQ_SPECS, cond, S.TUNE).items()}
    prior, best = select_prior(px)
    xq = max((key(s) for s in XQ_SPECS), key=lambda k: px[k]["ttft"]["attain"])
    k1 = {k: G.summarize(v) for k, v in S.run_many(K1.specs(), cond, S.TUNE, "k1").items()}
    out = {"label": "CPU 재분석·미감사·인용 불가 — tuning windows only", "cond": cond, "windows": S.TUNE, "digest": digest()["digest"], "N_star": n, "P_star": p,
           "components": comp, "prior": prior, "prior_best": best, "XQ": xq, "k1": k1_select(k1), "summary": summ, "summary_prior": px, "summary_k1": k1}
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
    arms = {"F0": key(F0), "N*": t["N_star"], "P*": t["P_star"], "N3": t["components"]["N3"], "Pb": t["components"]["Pb"], "B": t["prior"]["B"], "X": t["prior"]["X"], "XQ": t["XQ"]}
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
    ev_best = max(("F0", "B", "X"), key=lambda a: summ[a]["ttft"]["attain"])
    out["prior_best_on_eval"] = ev_best
    pairs = {"X-N*": ("X", "N*"), "B-N*": ("B", "N*"), "Pb-N*": ("Pb", "N*")}
    if "P*" in pw:
        pairs |= {"P*-N*": ("P*", "N*"), "P*-prior_best": ("P*", t["prior_best"]), "P*-eval_best": ("P*", ev_best), "P*-X": ("P*", "X"), "P*-XQ": ("P*", "XQ"), "P*-B": ("P*", "B"), "P*-F0": ("P*", "F0"), "P*-Pb": ("P*", "Pb")}
    out["cmp"] = {n: compare(pw[a], pw[b], S.EVAL) for n, (a, b) in pairs.items()}
    if "P*" in p1:
        out["cmp_k1"] = {"P*-N6": compare(p1["P*"], p1["N6"], S.EVAL), "P*-X": compare(p1["P*"], pw["X"], S.EVAL)}
    (OUT / f"EVAL_SLO_{cond}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ------------------------------------------------------------------ reading rules (PREREG_SLO sec 5), pure functions
def read_formula(add, lon):
    """add / lon: three (sign, ci_upper) in k order; sign in '+', '-', '0', or 'none' (no P* inside the guardrail).  Returns the row of sec 5.1."""
    a = all(s == "+" for s, _ in add)
    b = all(s == "+" for s, _ in lon)
    if a and b:
        return "kept"
    if a:
        return "kept_but_not_long_only"
    if b:
        return "lost_not_attributed"
    if any(s == "-" or (s == "0" and hi < G.THRESH) for s, hi in lon):
        return "depends_on_length_proportional_room"
    return "lost_cause_unresolved"


def read_prior(best_signs, x_signs):
    """Signs in k order (3, 5, 10) of P*-prior_best and P*-MuxWise-style."""
    return {"higher_than_prior_all_k": all(s == "+" for s in best_signs), "not_distinguished_from_muxwise_k": [k for k, s in zip(S.KS, x_signs) if s == "0"],
            "lower_than_prior_k": [k for k, s in zip(S.KS, best_signs) if s == "-"]}


def readout():
    ev = {c: json.loads((OUT / f"EVAL_SLO_{c}.json").read_text()) for c in S.CONDS}
    want = digest()["digest"]
    if any(e["digest"] != want for e in ev.values()):
        raise SystemExit("an evaluation file comes from another harness")
    one = lambda c, f="cmp", n="P*-N*": (ev[c][f][n]["sign"], ev[c][f][n]["ci95"][1]) if n in ev[c][f] else ("none", None)  # noqa: E731
    if any(e["degenerate"] for e in ev.values()):
        raise SystemExit("a degenerate cell: no reading")
    tri = lambda form, f="cmp", n="P*-N*": [one(f"{form}_k{k}", f, n) for k in S.KS]  # noqa: E731
    out = {"label": "CPU 재분석·미감사·인용 불가", "formula": read_formula(tri("add"), tri("long_only")),
           "formula_k1_descriptive": read_formula(tri("add", "cmp_k1", "P*-N6"), tri("long_only", "cmp_k1", "P*-N6")),
           "prior": read_prior([s for s, _ in tri("mult", "cmp", "P*-prior_best")], [s for s, _ in tri("mult", "cmp", "P*-X")]),
           "signs": {f: {n: [s for s, _ in tri(f, g, n)] for g, n in (("cmp", "P*-N*"), ("cmp", "P*-prior_best"), ("cmp", "P*-X"), ("cmp", "P*-XQ"), ("cmp_k1", "P*-N6"))} for f in S.FORMS}}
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
