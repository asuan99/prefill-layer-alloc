#!/usr/bin/env python3
"""Decode-protection and pause thresholds computed from the service-time formulas instead of tuned constants (draft rules: COST_RULE_RULES_2026-12-17_DRAFT.html).
CPU 재분석·미감사·인용 불가·[유도].  Sealed ps_*.py files are imported, never edited; run() is patched from source as posthoc_engine_retune.py does.

Formula (one prefill iteration holds every running request for its whole length):
  hold prefill  iff  some not-yet-late running request has slack < B + s
    B = service time of the prefill work that cannot be interrupted once started:
        pausing possible: the next batch (at most one 8,192-token chunk); no pausing, or all parking places taken: the whole remaining prompt
    s = next decode step a0 + a1 b + a2 ctx (requests that this batch adds included)
  pause prompt i for waiting request j  iff  0 <= slack_j < B_i + W  and  slack_i > P_hat_j ;  W = s * max(0, B_j + s - min slack) / (TPOT - s)  (time to rebuild decode slack)
"""
import json, random, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import posthoc_engine_retune as PR, ps_engine as E, ps_metrics as M, ps_policy as P, ps_run as R, ps_views as V

_A = "gate = pol.gate_prefill([self.view_fn(r, t) for r in running], t)"
_B = "if pol.preempts_prefill and chunked is not None and (waiting or self.paused_p)"
_src = PR._SRC.replace(PR._OLD, PR._NEW)
assert _src.count(_A) == 1 and _src.count(_B) == 1, "sealed run() changed: re-check the patch points"
_REF = "self._waiting_now, self._running_now, self._chunked_now = waiting, running, chunked\n"
_src = _src.replace(_B, _REF + " " * 12 + _B).replace(_A, _REF + " " * 16 + _A)
_ns = dict(E.__dict__); exec(compile(_src, "<ps_engine.Engine.run + queue refs>", "exec"), _ns)


class Eng(PR.EngEngine):
    """noise_sd > 0: every prefill iteration and decode step takes its formula time x lognormal(0, sd), seeded per (arm, window) -- the policy does not see it."""
    run = _ns["run"]
    noise_sd, rng = 0.0, None

    def chunk_cost(self, o, c):
        x = super().chunk_cost(o, c)
        return x * self.rng.lognormvariate(0, self.noise_sd) if self.noise_sd else x

    def decode_cost(self, b, ctx):
        x = super().decode_cost(b, ctx)
        return x * self.rng.lognormvariate(0, self.noise_sd) if self.noise_sd else x


class _Cost:
    """Uses only what the engine knows: prompt lengths, progress, batch size, context, fitted service times (no output length)."""
    def step(self):
        rn = self.eng._running_now; c = self.pc
        return c["a0_s"] + c["a1_s_per_req"] * len(rn) + c["a2_s_per_tok"] * sum(r.input_len + r.out for r in rn)

    def cc(self, o, n):
        return self.F(o + n) - self.F(o)

    def block(self, now, skip_chunked=False):
        e = self.eng; room = E.CHUNK; tot = 0.0
        ch = None if skip_chunked else e._chunked_now
        can_pause = self.preempts_prefill and len(e.paused_p) < self.k_park; self.joins = self.jctx = 0
        seq = [ch] if ch is not None else []
        c = e._waiting_now + list(e.paused_p); by = {r.request_id: r for r in c}
        seq += [by[i] for i in self.order([e.view_fn(r, now) for r in c], now)]
        for r in seq:
            left = r.input_len - r.prefilled
            if left > room:
                if can_pause or (r in e.paused_p and self.preempts_prefill): return tot + self.cc(r.prefilled, room)
                return tot + self.cc(r.prefilled, left)
            tot += self.cc(r.prefilled, left); room -= left; self.joins += 1; self.jctx += r.input_len
            if room <= 0: break
        return tot

    def gate_prefill(self, running, now):
        b = self.block(now); self.theta_g = self.err * (b + self.step() + self.pc["a1_s_per_req"] * self.joins + self.pc["a2_s_per_tok"] * self.jctx)
        self.th_log.append(self.theta_g)
        return P._decode_urgent(self, running, now)


class CostGate(_Cost, P.DecodeGate):
    pass


class CostPause(_Cost, P.DecodePreempt):
    def preempt_prefill(self, chunked, cands, now):
        e = self.eng; s = self.step(); lost = self.__dict__.setdefault("_lost", set())
        sl = [x for r in e._running_now if r.request_id not in lost for x in [self.slack(e.view_fn(r, now), now)] if x >= 0]
        left = min(E.CHUNK, chunked.input_len - chunked.prefilled)
        w = s * max(0.0, self.block(now, True) + s - min(sl)) / (self.tpot - s) if sl else 0.0
        self.theta_p = self.err * (self.cc(chunked.prefilled, left) + w)
        return super().preempt_prefill(chunked, cands, now)


COEF_POLICY = {"job2": R.COEFFS, "job3": json.loads((H / "out_2026-12-17" / "coeffs_job3_policy.json").read_text())}


def sim(spec, rows, k_park=1, noise=0.0, seed=""):
    """rows = ((id, arrival, input, output), ...).  -> outcomes, engine, policy"""
    tpot = PR.COND["tpot_mult"] * R.idle_step(); k = PR.COND["k"]; fl = R.floor_fn(); tmin = R.CFG["slo"]["t_min_s"]
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
    for r in reqs: r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, k, fl, tmin)
    pc = COEF_POLICY[spec.get("coef", "job2")]; c = pc["prefill"]
    vf = V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], c["c0_s"]); ref = [None]
    if spec["arm"] in ("CG", "CP"):
        pol = (CostGate if spec["arm"] == "CG" else CostPause)(c["b1_s_per_tok"], c["b2_s_per_tok2"], tpot, False, spec["tau"]); pol.th_log = []; pol.pc = pc["decode"]
    else:
        pol = R.make_policy({k: v for k, v in spec.items() if k != "coef"}, tpot); pol.b1, pol.b2 = c["b1_s_per_tok"], c["b2_s_per_tok2"]
    pol.c0 = c["c0_s"]
    wrap = PR.EngPolicy(pol, ref, 0 if spec["arm"] == "N3" else k_park)
    eng = Eng(R.COEFFS, policy=wrap, mixed=False, recompute_mode="on", view_fn=vf); ref[0] = eng
    eng.noise_sd, eng.rng = noise, random.Random(f"{seed}:{noise}")
    if spec["arm"] in ("CG", "CP"): pol.eng = eng; pol.k_park = k_park; pol.err = spec.get('err', 1.0)
    eng.run(reqs)
    return eng.outcomes(reqs), eng, pol


def score(outs):
    tpot = PR.COND["tpot_mult"] * R.idle_step(); fl = R.floor_fn(); tmin = R.CFG["slo"]["t_min_s"]; k = PR.COND["k"]
    ot = [q["first_s"] - q["send_s"] <= M.ttft_deadline(q["input_len"], k, fl, tmin) for q in outs]; od = [M.cumulative_ok(q, tpot) for q in outs]
    return {"n": len(outs), "ok_ttft": sum(ot), "ok_dec": sum(od), "ok": sum(a and b for a, b in zip(ot, od)), "ttft": [M.ttft(q) for q in outs], "maxgap": [max(M.itl_gaps(q) or [0]) for q in outs]}


# ---- runner.  tune = the 16 odd windows (already seen, development); eval = 31 half-shifted windows, refused until the rules file is final and committed
TH = (0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0)
MARGIN = 1.1                                           # registered: thresholds 10 % longer than the formula (chosen on the tune windows: x0.9 collapses, x1.1 costs ~1 %p)
PICK = {"N": "CN@4.0", "P": "CP@4.0"}                  # best tuned constant by tune-window joint attainment (COST_RULE_tune_0.4394.json); fixed before eval
_FN, _FP = {"arm": "CG", "tau": 0.0, "err": MARGIN}, {"arm": "CP", "tau": 0.0, "err": MARGIN}
ARMS = {"N3": ({"arm": "N3", "tau": 0.0}, 1, 0.0), "FN": (_FN, 1, 0.0), "FP1": (_FP, 1, 0.0), "FP4": (_FP, 4, 0.0)}
for x in (0.9, 1.0):                                   # reference: no margin, 10 % too short
    ARMS[f"FN x{x}"] = (dict(_FN, err=x), 1, 0.0)
    ARMS[f"FP1 x{x}"] = (dict(_FP, err=x), 1, 0.0)
for g in TH:
    ARMS[f"CN@{g}"] = ({"arm": "N6", "tau": 0.0, "theta_g": g, "mixed": False}, 1, 0.0)
    ARMS[f"CP@{g}"] = ({"arm": "Pd", "tau": 0.0, "theta_p": 4.0, "theta_g": g, "mixed": False}, 1, 0.0)
# realistic-error condition (Q2 is judged at sd 0.05): policy uses the Job 3 fit, simulator Job 2 + lognormal noise on every iteration
for sd in (0.02, 0.05, 0.10):
    for a in ("N3", "FN", "FP1", PICK["N"], PICK["P"]):
        sp, kp, _ = ARMS[a]
        ARMS[f"{a} j3n{sd}"] = (dict(sp, coef="job3"), kp, sd)
RULES = H / "COST_RULE_RULES_2026-12-17.html"


def rows_of(split, w, rate):
    if split == "tune": return R.window(rate, w, 32)
    import ps_load as LD
    rows, st = LD.trace_rows(); S = LD.PT.S; old = dict(S.WINDOW_START_FRAC)
    try:
        S.WINDOW_START_FRAC[900 + w] = (w + 0.5) / 32
        q = LD.PT.select_window(rows, 900 + w, rate, st)["requests"]
    finally: S.WINDOW_START_FRAC.clear(); S.WINDOW_START_FRAC.update(old)
    return tuple((f"h{w}r{x['row']}", x["arrival_s"], x["input_len"], x["output_len"]) for x in q)


def _job(a):
    split, arm, w, rate = a; sp, kp, sd = ARMS[arm]; outs, e, pol = sim(sp, rows_of(split, w, rate), kp, sd, f"{arm}:{split}:{w}"); r = score(outs)
    tpot = PR.COND["tpot_mult"] * R.idle_step(); fl = R.floor_fn(); k = PR.COND["k"]; tmin = R.CFG["slo"]["t_min_s"]
    r["class_n"], r["class_ok"] = {c: 0 for c in M.CLASS_NAMES}, {c: 0 for c in M.CLASS_NAMES}
    for q in outs:
        c = M.length_class(q["input_len"]); r["class_n"][c] += 1
        r["class_ok"][c] += q["first_s"] - q["send_s"] <= M.ttft_deadline(q["input_len"], k, fl, tmin) and M.cumulative_ok(q, tpot)
    r["ok_goodput"] = round(M.attainment(outs, k, fl, tmin, tpot, "itl")["all"] * len(outs)); r["max_parked"] = e.max_parked_seen
    r["ttft_class"] = {c: [M.ttft(q) for q in outs if M.length_class(q["input_len"]) == c] for c in M.CLASS_NAMES}
    return arm, w, r


def run_all(split, rate, arms):
    from multiprocessing import Pool
    res = {}
    with Pool(20) as p:
        for a, w, r in p.imap_unordered(_job, [(split, a, w, rate) for a in arms for w in (PR.TUNE if split == "tune" else range(31))]): res.setdefault(a, {})[w] = r
    return res


def summ(pw):
    rs = list(pw.values()); n = sum(r["n"] for r in rs); f = lambda k: 100 * sum(r[k] for r in rs) / n; t = [x for r in rs for x in r["ttft"]]; g = [x for r in rs for x in r["maxgap"]]
    return {"n": n, "joint": f("ok"), "ttft": f("ok_ttft"), "dec": f("ok_dec"), "goodput": f("ok_goodput"), "ttft_p50": M.percentile(t, 50), "ttft_p95": M.percentile(t, 95), "ttft_p99": M.percentile(t, 99),
            "max_stall_p95": M.percentile(g, 95), "max_parked": max(r["max_parked"] for r in rs), "class_n": {c: sum(r["class_n"][c] for r in rs) for c in M.CLASS_NAMES},
            "class_joint": {c: 100 * sum(r["class_ok"][c] for r in rs) / max(1, sum(r["class_n"][c] for r in rs)) for c in M.CLASS_NAMES},
            "class_ttft_p95": {c: M.percentile([x for r in rs for x in r["ttft_class"][c]], 95) for c in M.CLASS_NAMES}}


def labels(S, D):
    d, (lo, hi) = D["FP1-FN"]["d_pp"], D["FP1-FN"]["ci_pp"]
    q1 = "GAIN" if d >= 3 and lo > 0 else ("NO_GAIN" if hi < 3 else "UNRESOLVED")
    a, b = S["FP1"], S["FN"]
    flags = [f"class {c} joint -{b['class_joint'][c] - a['class_joint'][c]:.1f} %p" for c in M.CLASS_NAMES if a["class_n"][c] >= 200 and b["class_joint"][c] - a["class_joint"][c] > 3]
    if a["ttft_p99"] > 1.25 * b["ttft_p99"]: flags.append("TTFT p99 > 1.25 x FN")
    if b["ttft"] - a["ttft"] > 3: flags.append("TTFT attainment -3 %p")
    n3 = S["N3"]                                     # flags against queue order only (N3): what the label does not see
    flags_n3 = [f"class {c} joint -{n3['class_joint'][c] - a['class_joint'][c]:.1f} %p vs N3" for c in M.CLASS_NAMES if a["class_n"][c] >= 200 and n3["class_joint"][c] - a["class_joint"][c] > 3]
    if a["ttft_p99"] > 1.25 * n3["ttft_p99"]: flags_n3.append(f"TTFT p99 {a['ttft_p99'] / n3['ttft_p99']:.2f} x N3")
    if n3["ttft"] - a["ttft"] > 3: flags_n3.append(f"TTFT attainment -{n3['ttft'] - a['ttft']:.1f} %p vs N3")
    q2 = {k: ("NOT_WORSE" if D[k]["ci_pp"][0] > -3 else "WORSE_OR_UNRESOLVED") for k in (f"FP1 j3n0.05-{PICK['P']} j3n0.05", f"FN j3n0.05-{PICK['N']} j3n0.05")}
    return {"Q1_preempt": q1, "Q1_flags_vs_FN": flags, "Q1_flags_vs_N3": flags_n3, "Q2_formula_vs_tuned": q2}


def main():
    import json, subprocess
    import ps_gate as G
    split, rate = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else PR.COND["rate"]
    if split == "eval":
        for f in (RULES, Path(__file__)):
            git = lambda *x: subprocess.run(["git", "-C", str(H), *x], capture_output=True, text=True).stdout.strip()
            if f == RULES and f.exists() and "초안" in f.read_text(): sys.exit("eval refused: rules file is still a draft")
            if not f.exists() or not git("log", "-1", "--format=%h", "--", f.name) or git("status", "--porcelain", "--", f.name): sys.exit(f"eval refused: {f.name} must be committed and unmodified")
    res = run_all(split, rate, list(ARMS)); S = {a: summ(v) for a, v in res.items()}; W = sorted(res["N3"])
    cmp = lambda a, b: {"d_pp": S[a]["joint"] - S[b]["joint"], "ci_pp": [100 * x for x in G.boot_ci(res[a], res[b], "ok", W)]}
    out = {"label": "CPU 재분석·미감사·인용 불가·[유도]", "split": split, "rate": rate, "arms": S, "joint_diff": {f"{a}-{b}": cmp(a, b) for a, b in (("FP1", "FN"), ("FP4", "FP1"), ("FP1", "N3"), ("FN", "N3"), (PICK["P"], PICK["N"]),
        *((f"FP1 j3n{sd}", f"FN j3n{sd}") for sd in (0.02, 0.05, 0.10)), *((f"FP1 j3n{sd}", f"{PICK['P']} j3n{sd}") for sd in (0.02, 0.05, 0.10)),
        *((f"FN j3n{sd}", f"{PICK['N']} j3n{sd}") for sd in (0.02, 0.05, 0.10)))}}
    out["labels"] = labels(S, out["joint_diff"])
    dst = H / "out_2026-12-17" / f"COST_RULE_{split}_{rate}.json"
    if split == "eval" and dst.exists(): sys.exit("eval refused: result exists (one run)")
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for a, s in S.items(): print(f"{a:8s}", " ".join(f"{k}={s[k]:.1f}" for k in ("joint", "ttft", "dec", "goodput", "ttft_p50", "ttft_p95", "ttft_p99", "max_stall_p95", "max_parked")), {c: round(x, 1) for c, x in s["class_joint"].items()}, {c: round(x) for c, x in s["class_ttft_p95"].items()})
    print(S["N3"]["class_n"], out["joint_diff"])


if __name__ == "__main__": main()
