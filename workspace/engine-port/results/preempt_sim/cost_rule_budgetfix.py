#!/usr/bin/env python3
"""Defect repair: the input-budget stop of the replay simulator is dead code (REPAIR_BUDGET_RULE_2026-12-18.html).

ps_engine.py:192 / posthoc_engine_retune.py:214 read `if batch and extend >= rem_input and extend <= rem_chunk: break`;
rem_input (16384) > rem_chunk (8192) always, so it never fires.  SGLang PrefillAdder stops admission (OTHER) when the batch is
not empty and the input tokens >= the remaining input budget.  This script replaces that one line at run time (sealed files
are not edited) and runs the registered cost-rule pipeline: tune (constant-grid re-pick) then eval (registered labels()).
CPU 재생 · 투자 관문 · 서빙 이득 인용 금지.  Usage: python3 -B cost_rule_budgetfix.py tune|eval
"""
import inspect, json, sys, textwrap
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import ps_engine as E                      # noqa: E402
import posthoc_engine_retune as PR         # noqa: E402

OLD = "if batch and extend >= rem_input and extend <= rem_chunk:"
NEW = "if batch and extend >= rem_input:"


def _patch(cls, mod):
    src = textwrap.dedent(inspect.getsource(cls._form_prefill))
    assert src.count(OLD) == 1, (cls, src.count(OLD))
    ns = {}
    exec(compile(src.replace(OLD, NEW), f"<budgetfix:{cls.__name__}>", "exec"), mod.__dict__, ns)
    cls._form_prefill = ns["_form_prefill"]


_patch(E.Engine, E)
_patch(PR.EngEngine, PR)
import cost_rule_sim as C                  # noqa: E402  (imported after the patch; Eng inherits PR.EngEngine._form_prefill)
import ps_gate as G                        # noqa: E402
import ps_metrics as M                     # noqa: E402

OUT = H / "out_2026-12-18"
RULE = H / "REPAIR_BUDGET_RULE_2026-12-18.html"


def _guard(dst):
    import subprocess
    git = lambda *x: subprocess.run(["git", "-C", str(H), *x], capture_output=True, text=True).stdout.strip()  # noqa: E731
    for f in (RULE, Path(__file__)):
        if not git("log", "-1", "--format=%h", "--", f.name) or git("status", "--porcelain", "--", f.name):
            sys.exit(f"refused: {f.name} must be committed and unmodified")
    if dst.exists():
        sys.exit("refused: result exists (one run)")


def boot(stat, wins, nb=10000, seed=20261214):
    import random
    rng = random.Random(seed); v = []
    for _ in range(nb):
        s = [rng.choice(wins) for _ in wins]; x = stat(s)
        if x is not None: v.append(x)
    v.sort(); return [M.percentile(v, 2.5), M.percentile(v, 97.5)]


def tune():
    dst = OUT / "COST_RULE_budgetfix_tune.json"; _guard(dst)
    arms = [a for a in C.ARMS if a.startswith(("CN@", "CP@")) and " " not in a] + ["N3", "FN", "FP1", "FP4", "FN x0.9", "FN x1.0", "FP1 x0.9", "FP1 x1.0"]
    res = C.run_all("tune", C.EVAL_RATE, arms); S = {a: C.summ(v) for a, v in res.items()}
    def pick(prefix):
        c = sorted(((S[a]["joint"], -float(a.split("@")[1]), a) for a in S if a.startswith(prefix)), reverse=True)
        return c[0][2]
    out = {"label": "CPU 재생·투자 관문·결함 수리(입력 예산 멈춤)·튜닝 창", "arms": S, "pick": {"N": pick("CN@"), "P": pick("CP@")}, "sealed_pick": C.PICK}
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"pick": out["pick"], "sealed": C.PICK, "joint": {a: round(s["joint"], 2) for a, s in S.items()}}, ensure_ascii=False))


def evaluate():
    dst = OUT / "COST_RULE_budgetfix_eval.json"; _guard(dst)
    t = json.loads((OUT / "COST_RULE_budgetfix_tune.json").read_text())
    if t["pick"] != C.PICK:                          # registered selection re-applied on the repaired simulator (rule §3.1)
        C.PICK.clear(); C.PICK.update(t["pick"])
    arms = list(C.ARMS)
    for k in ("N", "P"):                             # make sure the (possibly new) pick has its noise/bias variants
        base = C.ARMS[C.PICK[k]]
        for sd in (0.02, 0.05, 0.10): C.ARMS.setdefault(f"{C.PICK[k]} j3n{sd}", (base[0], base[1], sd, 1.0))
        for b in (1.05, 1.10): C.ARMS.setdefault(f"{C.PICK[k]} bias{b}", (base[0], base[1], 0.0, b))
    arms = list(C.ARMS)
    res = C.run_all("eval", C.EVAL_RATE, arms); S = {a: C.summ(v) for a, v in res.items()}; W = sorted(res["N3"])
    cmp = lambda a, b: {"d_pp": S[a]["joint"] - S[b]["joint"], "ci_pp": [100 * x for x in G.boot_ci(res[a], res[b], "ok", W)]}  # noqa: E731
    P_, N_ = C.PICK["P"], C.PICK["N"]
    pairs = [("FP1", "FN"), ("FP4", "FP1"), ("FP1", "N3"), ("FN", "N3"), ("FP1 j3n0.05", "FN j3n0.05"),
             (f"FP1 j3n0.05", f"{P_} j3n0.05"), (f"FN j3n0.05", f"{N_} j3n0.05"), ("FP1 noPb", "FN"), ("FP1", "FP1 noPb")]
    D = {f"{a}-{b}": cmp(a, b) for a, b in pairs}
    lab = C.labels(S, D)
    p99 = lambda pw, s: M.percentile([x for w in s for x in pw[w]["ttft"]], 99)  # noqa: E731
    att = lambda pw, s, k: 100 * sum(pw[w][k] for w in s) / sum(pw[w]["n"] for w in s)  # noqa: E731
    A = res["FP1"]
    flags_ci = {}
    for nm, ref in (("vs_FN", res["FN"]), ("vs_N3", res["N3"])):
        flags_ci[nm] = {"p99_ratio": [p99(A, W) / p99(ref, W), boot(lambda s: p99(A, s) / p99(ref, s), W), 1.25],
                        "ttft_drop_pp": [att(ref, W, "ok_ttft") - att(A, W, "ok_ttft"), boot(lambda s: att(ref, s, "ok_ttft") - att(A, s, "ok_ttft"), W), 3.0]}
    out = {"label": "CPU 재생·투자 관문·결함 수리(입력 예산 멈춤)·평가 창 1회", "pick_used": dict(C.PICK), "arms": S, "joint_diff": D, "labels": lab, "flags_single_rule": flags_ci}
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"labels": lab, "pick": C.PICK, "diff": {k: [round(v["d_pp"], 2), [round(x, 2) for x in v["ci_pp"]]] for k, v in D.items()},
                      "joint": {a: round(S[a]["joint"], 2) for a in ("N3", "FN", "FP1", "FP4", P_, N_)}, "flags": flags_ci}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    {"tune": tune, "eval": evaluate}[sys.argv[1]]()
