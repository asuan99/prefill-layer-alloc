#!/usr/bin/env python3
"""Prior-technique baselines next to the cost-formula arms, under the engine-semantics replay simulator (kpark_sim.KEngine).
Rules: BASELINE_RULES_2026-12-19.html (registered before any run of the new arms).  CPU 재분석·[유도] · 투자 관문 입력, 서빙 이득 아님.

Arm names follow the prior technique they reproduce (user decision 2026-12-19; old names in brackets):
  FCFS                       [F0]   SGLang default order, prefill first, no mixing
  SEDF                       [N3]   slack-EDF + give-up (FlowPrefill S-EDF / Niyama style)
  SEDF+고정보호               [N6]   constant decode guard theta_g 0.1 s (SCORPIO TPOT-guard simplification)
  SEDF+고정보호+경계선점       [P]    + chunk-boundary slack preemption, theta_p 4, one place (Medha / Niyama style)
  SEDF+기한문                 [FN]   decode-deadline admission gate, theta_g = 1.1 (B + s)   (gate variant of SLOWEAVE / Niyama)
  SEDF+기한문+경계정지1        [FP1]  + chunk-boundary pause for decode, one place (conditional decode-first)
  Sarathi@b / SEDF+Sarathi@b  NEW    decode-first (SGLang enable_mixed_chunk): every prefill iteration carries all running decodes;
                                    token budget b per iteration INCLUDING the decode tokens (Sarathi-Serve stall-free batching);
                                    b picked on the tune windows from GRID (registered rule)
  적응덩어리 / SEDF+적응덩어리  NEW    decode-first + per-iteration chunk sizing (SLOWEAVE / Niyama / Medha style): the largest prefill
                                    chunk c with 1.1 x (cc(o, c) + s) <= the smallest non-negative next-token slack of the running requests
                                    that have not missed a token deadline; s = a0 + a1 b + a2 ctx (the same s as the gate formula);
                                    no such running request -> c = 8192; c = 0 -> decode-only iteration

Mixed-iteration service time (registered, rules sec 3): prefill chunk cost + decode_cost(b, ctx) (= a0 + a1 b + a2 ctx, with the
noise / bias of the condition).  The sealed substrate charged a1 b + a2 ctx only (no a0); that is kept as the descriptive row "noa0".
Not modelled (disclosed): a per-chunk fixed cost for prefill-only iterations (F has no constant term), cudagraph loss of decode in mixed
iterations, whether enable_mixed_chunk runs at all with the Nano hybrid model in SGLang v0.5.10 (unverified).
The multi-request budget of 적응덩어리 is computed for the first request in order (continuing chunk, else the head); several new requests
in one batch cost less than one contiguous chunk of the same size (F is convex), so the estimate is on the safe side.

Sealed files are not edited: kpark_sim.RUN_SRC gets one source substitution (the mixed-iteration decode charge), exec'd like kpark_sim.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import cost_rule_sim as CR  # noqa: E402
import kpark_sim as K  # noqa: E402
import posthoc_engine_retune as PR  # noqa: E402
import ps_engine as E  # noqa: E402
import ps_gate as G  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_run as R  # noqa: E402
import ps_views as V  # noqa: E402

LABEL = "CPU 재분석·[유도]·투자 관문 입력·서빙 이득 아님 · 규칙 BASELINE_RULES_2026-12-19.html"
RULES = H / "BASELINE_RULES_2026-12-19.html"
GRID = (256, 512, 1024, 2048, 4096, 8192)
MARGIN = CR.MARGIN                      # 1.1, the same margin as the gate formula
CMAX = E.CHUNK                           # 8192 = serving boot chunk size
MAX_PREFILL = E.MAX_PREFILL              # 16384
EVAL_RATE = 0.4394
OUT = H / "out_2026-12-19"
PICK_FILE = OUT / "BASELINE_PICK.json"

_MIX_OLD = "dt += self.a1 * len(running) + self.a2 * sum(r.input_len + r.out for r in running)"
_MIX_NEW = "dt += self._mix_charge(len(running), sum(r.input_len + r.out for r in running))"
assert K.RUN_SRC.count(_MIX_OLD) == 1
_ns = dict(E.__dict__)
exec(compile(K.RUN_SRC.replace(_MIX_OLD, _MIX_NEW), "<kpark run + mixed-iteration charge>", "exec"), _ns)
_RUN = _ns["run"]


class MEngine(K.KEngine):
    """KEngine + decode-first (mixed) admission with a per-iteration token budget.
    budget = None -> exactly KEngine (no mixing); ("fixed", b) -> Sarathi; ("adaptive", None) -> chunk sizing."""
    run = _RUN

    def __init__(self, *a, budget=None, mix_a0=True, **kw):
        super().__init__(*a, **kw)                        # KEngine refuses mixed=True at construction; set after
        self.budget, self.mix_a0 = budget, mix_a0
        self.mixed = budget is not None
        self.ac_log = {"iters": 0, "zero": 0, "cap": 0, "sum_c": 0, "viol_pred": 0}
        self._ac_lost = set()

    def _mix_charge(self, b, ctx):
        return self.decode_cost(b, ctx) if self.mix_a0 else self.a1 * b + self.a2 * ctx

    def _kp_avail(self, running, chunked):
        # PrefillAdder.rem_total_token_offset = mixed_with_decode_tokens (schedule_policy.py:407)
        return super()._kp_avail(running, chunked) - (len(running) if self.mixed and running else 0)

    def _ac_chunk(self, running, chunked, waiting, now):
        pol, pc = self.policy, self._pc
        b, ctx = len(running), sum(r.input_len + r.out for r in running)
        s = pc["a0_s"] + pc["a1_s_per_req"] * b + pc["a2_s_per_tok"] * ctx
        sl = []
        for r in running:
            x = pol.slack(self.view_fn(r, now), now)
            if x < 0:
                self._ac_lost.add(r.request_id)
            elif r.request_id not in self._ac_lost:
                sl.append(x)
        self.ac_log["iters"] += 1
        if not sl:
            self.ac_log["cap"] += 1
            return CMAX
        if chunked is not None:
            o = chunked.prefilled
        else:
            cands = waiting
            order = pol.order([self.view_fn(r, now) for r in cands], now)
            by = {r.request_id: r for r in cands}
            o = by[order[0]].prefilled if order else 0
        budget = min(sl) / MARGIN - s
        F = lambda x: pol.b1 * x + pol.b2 * x * x  # noqa: E731  (policy coefficients: job2, or job3 in the error condition)
        lo, hi = 0, CMAX
        while lo < hi:                                     # largest c with cc(o, c) <= budget
            mid = (lo + hi + 1) // 2
            if F(o + mid) - F(o) <= budget:
                lo = mid
            else:
                hi = mid - 1
        if lo == 0:
            self.ac_log["zero"] += 1
        self.ac_log["sum_c"] += lo
        return lo

    def _form_prefill(self, waiting, running, chunked, ratio, now, blocked_in=False, hold_new=False):
        if self.budget is None:
            return super()._form_prefill(waiting, running, chunked, ratio, now, blocked_in, hold_new)
        nb = len(running)
        kind, b = self.budget
        if kind == "fixed":
            rc = b - nb                                    # Sarathi budget counts the decode tokens (SGLang: rem_chunk -= mixed)
        else:
            rc = self._ac_chunk(running, chunked, waiting, now) if nb else CMAX
        if rc <= 0:
            return [], chunked, False                      # decode-only iteration
        self.kp_chunk, self.kp_max_prefill = rc, MAX_PREFILL - nb
        try:
            return super()._form_prefill(waiting, running, chunked, ratio, now, blocked_in, hold_new)
        finally:
            self.kp_chunk, self.kp_max_prefill = CMAX, MAX_PREFILL


def sim(spec, rows, k_park=0, noise=0.0, seed="", bias=1.0, budget=None, mix_a0=True):
    """kpark_sim.sim with MEngine.  spec as in cost_rule_sim ARMS (+ arm 'F0')."""
    tpot = PR.COND["tpot_mult"] * R.idle_step(); k = PR.COND["k"]; fl = R.floor_fn(); tmin = R.CFG["slo"]["t_min_s"]
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, k, fl, tmin)
    pc = CR.COEF_POLICY[spec.get("coef", "job2")]; c = pc["prefill"]
    vf = V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], c["c0_s"])
    if spec["arm"] in ("CG", "CP"):
        pol = (CR.CostGate if spec["arm"] == "CG" else CR.CostPause)(c["b1_s_per_tok"], c["b2_s_per_tok2"], tpot, False, spec["tau"])
        pol.th_log = []; pol.pc = pc["decode"]
    else:
        pol = R.make_policy({kk: v for kk, v in spec.items() if kk != "coef"}, tpot); pol.b1, pol.b2 = c["b1_s_per_tok"], c["b2_s_per_tok2"]
    pol.c0 = c["c0_s"]
    eng = MEngine(R.COEFFS, policy=pol, mixed=False, recompute_mode="on", view_fn=vf, pause_cost=spec.get("pause_cost", PR.PAUSE_COST_S),
                  k_park=k_park, budget=budget, mix_a0=mix_a0)
    eng._pc = pc["decode"]
    eng.noise_sd, eng.rng, eng.bias = noise, random.Random(f"{seed}:{noise}"), bias
    if spec["arm"] in ("CG", "CP"):
        pol.eng = eng; pol.k_park = k_park; pol.err = spec.get("err", 1.0); pol.no_pb = spec.get("no_pb", False)
    eng.run(reqs)
    return eng.outcomes(reqs), eng, pol


# ------------------------------------------------------------------ arms: name -> (spec, k_park, budget, mix_a0)
_F0, _SEDF = {"arm": "F0"}, {"arm": "N3", "tau": 0.0}
BASE = {
    "FCFS": (_F0, 0, None, True),
    "SEDF": (_SEDF, 0, None, True),
    "SEDF+고정보호": ({"arm": "N6", "tau": 0.0, "theta_g": 0.1}, 1, None, True),
    "SEDF+고정보호+경계선점": ({"arm": "Pd", "tau": 0.0, "theta_p": 4.0, "theta_g": 0.1}, 1, None, True),
    "SEDF+기한문": (CR._FN, 1, None, True),
    "SEDF+기한문+경계정지1": (CR._FP, 1, None, True),
    "적응덩어리": (_F0, 0, ("adaptive", None), True),
    "SEDF+적응덩어리": (_SEDF, 0, ("adaptive", None), True),
}
for _b in GRID:
    BASE[f"Sarathi@{_b}"] = (_F0, 0, ("fixed", _b), True)
    BASE[f"SEDF+Sarathi@{_b}"] = (_SEDF, 0, ("fixed", _b), True)
CONDS = {"": ("job2", 0.0), " j3n0.05": ("job3", 0.05)}       # no-error / realistic-error condition (as cost_rule Q1)


def arms_for(split, pick=None):
    """tune: every BASE arm x both conditions.  eval: the registered set with the picked budgets + descriptive noa0 rows."""
    names = list(BASE) if split == "tune" else [a for a in BASE if not a.startswith(("Sarathi@", "SEDF+Sarathi@"))] + \
        [f"Sarathi@{pick['Sarathi']}", f"SEDF+Sarathi@{pick['SEDF+Sarathi']}"]
    out = {}
    for a in names:
        sp, kp, bud, a0 = BASE[a]
        for suf, (coef, sd) in CONDS.items():
            out[a + suf] = (dict(sp, coef=coef), kp, bud, a0, sd)
    if split == "eval":                                             # descriptive: the sealed mixed charge without a0
        for a in ("적응덩어리", "SEDF+적응덩어리", f"Sarathi@{pick['Sarathi']}", f"SEDF+Sarathi@{pick['SEDF+Sarathi']}"):
            sp, kp, bud, _ = BASE[a]
            out[a + " noa0"] = (dict(sp, coef="job2"), kp, bud, False, 0.0)
    return out


def _job(x):
    split, name, spec, w, rate = x
    sp, kp, bud, a0, sd = spec
    rows = R.window(rate, w, 32)
    try:
        outs, e, _ = sim(sp, rows, kp, sd, f"{split}:{w}", 1.0, bud, a0)
    except Exception as ex:  # noqa: BLE001  (reported, not hidden)
        return name, w, {"crash": f"{type(ex).__name__}: {ex}"[:400]}
    r = K._score(outs, e)
    r["stats"] = {k: e.stats.get(k, 0) for k in ("prefill_iters", "decode_iters", "mixed_iters", "pause_p", "cap_stops", "no_token_blocks", "retractions")}
    r["kc"], r["ac"], r["viol"] = dict(e.kc), dict(e.ac_log), len(e.kp_viol)
    r["resv_kv_tok_s"], r["slot_s"] = e.kp_resv_tok_s, sum(q["paused_s"] for q in outs if q["n_pause_p"])
    return name, w, r


def run(split, rate, arms):
    from multiprocessing import Pool
    wins = PR.TUNE if split == "tune" else PR.EVAL
    res = {}
    with Pool(20) as p:
        for name, w, r in p.imap_unordered(_job, [(split, n, s, w, rate) for n, s in arms.items() for w in wins]):
            res.setdefault(name, {})[w] = r
    return res


def pick_budgets(S):
    """Registered: the b in GRID with the highest pooled tune-window joint attainment in the no-error condition; ties -> the larger b."""
    out = {}
    for fam in ("Sarathi", "SEDF+Sarathi"):
        best = max(GRID, key=lambda b: (round(S[f"{fam}@{b}"]["joint"], 9), b))
        out[fam] = best
    return out


def label3(lo, hi):
    """Single-interval three-way rule at c = 0 (RELABEL_RULE_single_interval)."""
    return "A_ABOVE" if lo > 0 else ("A_BELOW" if hi < 0 else "UNRESOLVED")


QUESTIONS = {   # registered pairs (rules sec 5): a - b
    "Q1": ("SEDF+기한문", "SEDF+적응덩어리"),
    "Q2": ("SEDF+기한문+경계정지1", "SEDF+Sarathi@{S}"),
    "Q3": ("SEDF+기한문+경계정지1", "SEDF+적응덩어리"),
}
DESCRIPTIVE = (("Sarathi@{F}", "FCFS"), ("적응덩어리", "FCFS"), ("SEDF+적응덩어리", "SEDF"), ("SEDF+Sarathi@{S}", "SEDF"),
               ("SEDF+기한문", "SEDF"), ("SEDF+기한문+경계정지1", "SEDF+기한문"), ("SEDF+고정보호+경계선점", "SEDF+고정보호"),
               ("SEDF+적응덩어리", "SEDF+Sarathi@{S}"), ("SEDF+적응덩어리", "적응덩어리"))


def eval_guard(rate, dst):
    git = lambda *x: subprocess.run(["git", "-C", str(H), *x], capture_output=True, text=True).stdout.strip()  # noqa: E731
    if abs(rate - EVAL_RATE) > 1e-9:
        return f"eval refused: registered rate is {EVAL_RATE}"
    for f in (RULES, Path(__file__), H / "test_baseline_sim.py", PICK_FILE):
        rel = str(f.relative_to(H))
        if not f.exists() or not git("log", "-1", "--format=%h", "--", rel) or git("status", "--porcelain", "--", rel):
            return f"eval refused: {rel} must be committed and unmodified"
    if dst.exists() or git("log", "-1", "--format=%h", "--", str(dst.relative_to(H))):
        return "eval refused: result exists (one run)"
    return None


def main():
    split = sys.argv[1]
    rate = PR.COND["rate"]
    assert split in ("tune", "eval")
    OUT.mkdir(exist_ok=True)
    dst = OUT / f"BASELINE_{split}_{rate}.json"
    pick = None
    if split == "eval":
        if (why := eval_guard(rate, dst)):
            sys.exit(why)
        pick = json.loads(PICK_FILE.read_text())["pick"]
    arms = arms_for(split, pick)
    res = run(split, rate, arms)
    crashed = {a: [r["crash"] for r in v.values() if "crash" in r] for a, v in res.items() if any("crash" in r for r in v.values())}
    S = {a: K.pooled(v) for a, v in res.items() if a not in crashed}
    for a in S:
        S[a]["ac"] = {k: sum(r["ac"][k] for r in res[a].values()) for k in res[a][next(iter(res[a]))]["ac"]}
    out = {"label": LABEL, "split": split, "rate": rate, "windows": PR.TUNE if split == "tune" else PR.EVAL, "arms": S, "crashed": crashed}
    if split == "tune":
        out["pick"] = pick_budgets(S)
        PICK_FILE.write_text(json.dumps({"label": LABEL, "rule": "max tune joint, no-error condition, ties -> larger b",
                                         "pick": out["pick"], "grid": GRID}, indent=1, ensure_ascii=False))
    else:
        sub = lambda s: s.replace("{S}", str(pick["SEDF+Sarathi"])).replace("{F}", str(pick["Sarathi"]))  # noqa: E731
        W = sorted(PR.EVAL)
        def cmp(a, b):
            d = {}
            for key, metric in (("ok", "joint"), ("ok_ttft", "ttft"), ("ok_dec", "dec")):
                lo, hi = G.boot_ci(res[a], res[b], key, W)
                d[metric] = {"d_pp": S[a][metric] - S[b][metric], "ci_pp": [100 * lo, 100 * hi], "label": label3(lo, hi)}
            return d
        Q = {}
        for q, (a, b) in QUESTIONS.items():
            a, b = sub(a), sub(b)
            per = {suf or "no_error": cmp(a + suf, b + suf) for suf in CONDS}
            comb = {m: (per["no_error"][m]["label"] if per["no_error"][m]["label"] == per[" j3n0.05"][m]["label"] else "UNRESOLVED")
                    for m in ("joint", "ttft")}
            Q[q] = {"a": a, "b": b, "by_condition": per, "label": comb}
        out["questions"] = Q
        out["descriptive"] = {f"{sub(a)} - {sub(b)}": cmp(sub(a), sub(b)) for a, b in DESCRIPTIVE}
        out["descriptive_noa0"] = {f"{a} noa0 - {a}": cmp(a + " noa0", a) for a in ("적응덩어리", "SEDF+적응덩어리",
                                                                                  f"Sarathi@{pick['Sarathi']}", f"SEDF+Sarathi@{pick['SEDF+Sarathi']}")}
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True))
    for a, s in S.items():
        print(f"{a:28s} joint={s['joint']:.2f} ttft={s['ttft']:.2f} dec={s['dec']:.2f} p99={s['ttft_p99']:.1f}")
    if crashed:
        print("CRASHED", crashed)
    print("wrote", dst)


if __name__ == "__main__":
    main()
