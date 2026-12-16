#!/usr/bin/env python3
"""Replay runner with a selectable TTFT threshold formula (PREREG_SLO sec 3-4).  CPU 재분석·미감사·인용 불가.

The sealed ../preempt_sim modules are imported, never edited.  The same T(L) sets the deadline the policy reads and the score.
cond = "<mult|add|long_only|short_only>_k<3|5|10>"; mode = "full" (sealed engine) | "c2048" | "c1024" (same engine, smaller prefill chunk) | "k1" (engine-patch constraints: at most one parked prefill, posthoc_engine_retune.py).
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
SIM = HERE.parent / "preempt_sim"
for p in (str(SIM), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import posthoc_engine_retune as K1  # noqa: E402
import ps_engine as E  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_policy_slo as PX  # noqa: E402
import ps_run as R  # noqa: E402
import ps_views as V  # noqa: E402

RATE, N_WIN, TPOT_MULT, PROCS = 0.4394, 32, 5, 8
KS = (3, 5, 10)
FORMS = ("mult", "add", "long_only", "short_only")
CHUNKS = {"full": 8192, "k1": 8192, "c2048": 2048, "c1024": 1024}
CONDS = [f"{f}_k{k}" for f in FORMS for k in KS]
TMIN = R.CFG["slo"]["t_min_s"]
S_K = {int(k): v for k, v in json.loads((HERE / "out_2026-12-16" / "S3_coords.json").read_text())["s_k_s"].items()}     # frozen seconds
TUNE = [w for w in range(N_WIN) if R.split_of(w) == "tune"]
EVAL = [w for w in range(N_WIN) if R.split_of(w) == "eval"]


def threshold(cond: str, L: int) -> float:
    form, k = cond.rsplit("_k", 1)
    k, f = int(k), R.floor_fn()(L)
    if form == "mult":
        return max(TMIN, k * f)
    if form == "add":
        return max(TMIN, f + S_K[k])
    if form == "long_only":
        return max(TMIN, min(k * f, f + S_K[k]))
    if form == "short_only":
        return max(TMIN, k * f, f + S_K[k])
    raise ValueError(cond)


class Engine(E.Engine):
    """Sealed engine + a counter of concurrently parked prefills (no behaviour change)."""
    max_parked_seen = 0

    def _pause_prefill(self, r, t):
        super()._pause_prefill(r, t)
        self.max_parked_seen = max(self.max_parked_seen, len(self.paused_p))


class Counted:
    """Wraps a Pb-family policy: counts chunk boundaries with an urgent waiting request (checks) and those where the pause condition held (holds)."""

    def __init__(self, pol):
        self.__dict__.update(_p=pol, checks={}, holds={})

    def __getattr__(self, n):
        return getattr(self._p, n)

    def __setattr__(self, n, v):
        setattr(self._p, n, v)

    def preempt_prefill(self, chunked, cands, now):
        d = self._p.preempt_prefill(chunked, cands, now)
        u = self._p._urgent(cands, now, exclude=chunked.request_id)
        if u is not None and u[0] < self._p.theta_p:
            self.checks[chunked.request_id] = self.checks.get(chunked.request_id, 0) + 1
            if d:
                self.holds[chunked.request_id] = self.holds.get(chunked.request_id, 0) + 1
        return d


PRIOR_CLS = {"B": PX.BulletForm, "X": PX.MuxWiseForm, "XT": PX.MuxWiseLateLast, "XS": PX.MuxWiseShort, "XQ": PX.MuxWiseQueue}


def make_policy(spec, tpot):
    arm = spec["arm"]
    p = R.COEFFS["prefill"]
    a = (p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, spec.get("mixed", False))
    if arm in PRIOR_CLS:
        pol = PRIOR_CLS[arm](*a, *([spec["tau"]] if arm == "XQ" else []))
        pol.c0 = p["c0_s"]
        return pol
    pol = R.make_policy(spec, tpot)
    return Counted(pol) if arm in ("Pb", "Pd", "Pc") else pol


def simulate(spec, cond, win, mode="full"):
    E.CHUNK = CHUNKS[mode]                                            # module constant of the sealed engine, read at run time; set on every call
    tpot = TPOT_MULT * R.idle_step()
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in R.window(RATE, win, N_WIN)]
    for r in reqs:
        r.deadline_s = r.send_s + threshold(cond, r.input_len)
    plain = spec["arm"] == "F0" and not spec.get("mixed")
    pol = None if plain else make_policy(spec, tpot)
    vf = V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"])
    if mode == "k1" and not plain:
        ref = [None]
        eng = K1.EngEngine(R.COEFFS, policy=K1.EngPolicy(pol, ref, 0 if spec["arm"] == "N3" else 1), mixed=False, recompute_mode="on", view_fn=vf)
        ref[0] = eng
    else:
        eng = Engine(R.COEFFS, policy=pol, mixed=(pol.mixed if pol else False), recompute_mode="on", view_fn=vf)
    eng.run(reqs)
    outs = eng.outcomes(reqs)
    cls = [M.length_class(q["input_len"]) for q in outs]
    tt = [M.ttft(q) for q in outs]
    ok_t = [q["first_s"] is not None and t <= threshold(cond, q["input_len"]) for q, t in zip(outs, tt)]
    ok_d = [M.cumulative_ok(q, tpot) for q in outs]
    ok_i = [a and (M.itl_p95(q) is None or M.itl_p95(q) <= tpot) for a, q in zip(ok_t, outs)]
    ok = [a and b for a, b in zip(ok_t, ok_d)]
    by = lambda v: {c: sum(x for x, y in zip(v, cls) if y == c) for c in M.CLASS_NAMES}  # noqa: E731
    cl = {q["request_id"]: c for q, c in zip(outs, cls)}
    cnt = lambda d: {c: sum(n for i, n in d.items() if cl[i] == c) for c in M.CLASS_NAMES}  # noqa: E731
    return {"win": win, "n": len(outs), "class_n": by([1] * len(outs)), "ok": sum(ok), "class_ok": by(ok), "ok_ttft": sum(ok_t), "class_ok_ttft": by(ok_t),
            "ok_dec": sum(ok_d), "class_ok_dec": by(ok_d), "ok_itl": sum(ok_i), "ttft_vals": tt,
            "disp": {k: eng.stats.get(k, 0) for k in ("pause_p", "pause_p_for_decode", "pause_yield", "pause_parked", "pause_trivial", "pause_d", "evict", "forced_resume",
                                                      "recompute_iter_s", "stalled_by_recompute_s", "mixed_iters", "gated_iters")},
            "paused_req_class": by([1 if q["n_pause_p"] else 0 for q in outs]), "dwell": [q["paused_s"] for q in outs if q["n_pause_p"]],
            "checks": cnt(getattr(pol, "checks", {})), "holds": cnt(getattr(pol, "holds", {})), "max_parked": eng.max_parked_seen if not plain else 0}


def _job(a):
    spec, cond, win, mode = a
    return json.dumps(spec, sort_keys=True), win, simulate(spec, cond, win, mode)


def run_many(specs, cond, wins, mode="full"):
    out = {}
    with Pool(PROCS) as pool:
        for key, w, r in pool.imap_unordered(_job, [(s, cond, w, mode) for s in specs for w in wins], chunksize=4):
            out.setdefault(key, {})[w] = r
    return out
