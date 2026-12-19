#!/usr/bin/env python3
"""Q10 of PREREG_COSTGATE_GATE rev1.1 (results/preempt_engine/PREREG_COSTGATE_GATE_rev1_DRAFT_2026-12-19.html sec 4 Q10, gate-PREREG audit r1 M-1 prescription).
CPU 재분석 · 투자 관문 · 서빙 이득 인용 금지 · [유도].  DRAFT, UNSEALED; input = rs_distribution.json written by results/preempt_engine/cg_analyze.py.

Registered (copied before any code):
  replay substrate   kpark_sim.KEngine (engine semantics, input-budget defect repaired), arms K1 (SEDF+기한문+경계정지1) vs "FN kpark" (SEDF+기한문), the 16 tune windows
                     (posthoc_engine_retune.TUNE), the error-free condition (noise 0, bias 1, job2 policy coefficients) = kpark_sim.ARMS["K1"] / ARMS["FN kpark"].
  treatment          the cost of a RESUMED chunk (kind parked; PREREG: "RB / RY use the same distribution" -> kind yield too; trivial x 1) is multiplied by a ratio drawn
                     from the measured RS distribution, r_sim = dt / sum(F(o+n) - F(o)) (c0 not subtracted).  One chunk per resume: the resumed request's chunk in
                     the iteration of the resume.  n < 2048 resumes in the replay also draw from the n >= 2048 distribution (disclosed).  Only the formula part
                     F(o+c) - F(o) is multiplied (the pending pause cost of posthoc_engine_retune.EngEngine is added unchanged).
  resampling         per replicate b (1,000, seed 20261218): (i) N_R units (requests) drawn with replacement -> pooled values = the empirical distribution of b,
                     (ii) 16 windows drawn with replacement, (iii) inside the replay the ratios are drawn with random.Random(f"20261218:{b}:{w}").
  statistic          pooled "both" attainment difference (%p) = 100 sum ok(K1) / sum n - 100 sum ok(FN kpark) / sum n over the drawn windows (with multiplicity).
  interval / label   [q(0.025), q(0.975)] of the replicates, q(p) = sorted x [min(n-1, floor(p n))];  3-way at c = 0:
                       N_R < 100 -> INSUFFICIENT (no replay run)  |  lo > 0 -> FP1_ABOVE  |  hi < 0 -> FP1_BELOW  |  otherwise UNRESOLVED.
  meaning            FP1_ABOVE: with the measured resume-chunk time distribution the replay still puts FP1 above FN (not a serving gain).  FP1_BELOW: the resume cost
                     exceeds the parking gain in the replay ("parking hurts in serving" is not written).  UNRESOLVED: not distinguished in the replay ("equal" is not written).
kpark_sim.py is not edited: Q10Engine subclasses kpark_sim.KEngine and is injected as kpark_sim.KEngine only inside run_arm (restored afterwards).
Output carries script_sha256 (this file) and raw_inputs_sha256 (git-ignored Job 3 idle.json files the replay reads, ps_digest.raw_inputs convention); cg_analyze.py merges
the result only for the registered run (registered_reps, seed, 16 TUNE windows, kinds, arms, script sha; analyzer audit r1 M-6 / B-1).

  cg_q10_replay.py --rs DIR/rs_distribution.json --out Q10.json [--reps 1000] [--procs N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

H = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(H))
import cost_rule_sim as CRS  # noqa: E402
import kpark_sim as KP  # noqa: E402
import posthoc_engine_retune as PR  # noqa: E402
import ps_engine as E  # noqa: E402
import ps_load as LD  # noqa: E402
import ps_run as R  # noqa: E402

SEED = 20261218
REPS = 1000
MIN_NR = 100
KINDS = ("parked", "yield")
ARM_P, ARM_N = "K1", "FN kpark"
WINDOWS = tuple(PR.TUNE)
LABEL = "CPU 재분석 · 투자 관문 · 서빙 이득 인용 금지 · [유도] · Q10 (PREREG_COSTGATE_GATE rev1.1 sec 4)"
_ORIG_KENGINE = KP.KEngine


def q(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(math.floor(p * len(s))))] if s else None


def label(lo, hi, n_r):
    if n_r < MIN_NR:
        return "INSUFFICIENT"
    if lo > 0:
        return "FP1_ABOVE"
    if hi < 0:
        return "FP1_BELOW"
    return "UNRESOLVED"


class Q10Engine(_ORIG_KENGINE):
    """KEngine whose resumed chunks (kinds in KINDS, the resume iteration only) cost F-part x a sampled ratio.  sampler = None -> x 1 (identical to KEngine)."""
    q10_sampler = None
    q10_kinds = KINDS

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._q10_res = {}
        self._q10_plan = []
        self.q10_applied = {"parked": 0, "yield": 0, "trivial_unmultiplied": 0}

    def _kp_resumed(self, r, position, forced, now):
        kind = super()._kp_resumed(r, position, forced, now)
        self._q10_res[id(r)] = (self._kp_iter, kind)
        return kind

    def _form_prefill(self, waiting, running, chunked, ratio, now, blocked_in=False, hold_new=False):
        batch, new_chunked, full = super()._form_prefill(waiting, running, chunked, ratio, now, blocked_in, hold_new)
        plan = []
        for r, o, c, last in batch:
            hit = self._q10_res.get(id(r))
            kind = hit[1] if (hit is not None and hit[0] == self._kp_iter) else None
            if kind == "trivial":
                self.q10_applied["trivial_unmultiplied"] += 1
            plan.append((o, c, kind in self.q10_kinds, kind))
        self._q10_plan = plan
        return batch, new_chunked, full

    def chunk_cost(self, o, c):
        x = super().chunk_cost(o, c)
        if not self._q10_plan:
            return x
        po, pc, mult, kind = self._q10_plan.pop(0)
        if (po, pc) != (o, c):
            raise RuntimeError(f"Q10: chunk_cost call ({o}, {c}) does not match the formed batch ({po}, {pc})")
        if mult and self.q10_sampler is not None:
            if self.noise_sd or self.bias != 1.0:
                raise RuntimeError("Q10 is registered for the error-free condition (noise 0, bias 1)")
            m = self.q10_sampler()
            self.q10_applied[kind] += 1
            return x + (m - 1.0) * E.Engine.chunk_cost(self, o, c)
        return x


@contextmanager
def injected():
    KP.KEngine = Q10Engine
    try:
        yield
    finally:
        KP.KEngine = _ORIG_KENGINE


def run_arm(arm, w, sampler=None):
    """One replay of arm on tune window w.  -> {n, ok, resumes, applied}"""
    sp, kp, sd, bias, s7 = KP.ARMS[arm]
    rows = R.window(PR.COND["rate"], w, 32)
    Q10Engine.q10_sampler = staticmethod(sampler) if sampler is not None else None
    try:
        with injected():
            outs, eng, _ = KP.sim(sp, rows, kp, sd, f"tune:{w}", bias, s7=s7, strict=True)
    finally:
        Q10Engine.q10_sampler = None
    r = CRS.score(outs)
    return {"n": r["n"], "ok": r["ok"], "resumes": dict(eng.kc), "applied": dict(getattr(eng, "q10_applied", {}))}


def sampler_from(pool, seed):
    rng = random.Random(seed)
    return lambda: pool[rng.randrange(len(pool))]


_FN_CACHE = {}


def fn_result(w):
    if w not in _FN_CACHE:
        r = run_arm(ARM_N, w)
        if r["resumes"].get("resume_parked", 0) or r["resumes"].get("resume_yield", 0):
            raise RuntimeError(f"FN kpark resumed a chunk on window {w}: its result would depend on the draw (not cacheable)")
        _FN_CACHE[w] = r
    return _FN_CACHE[w]


def replicate(args):
    b, units, windows = args
    rng = random.Random(f"{SEED}:{b}")
    n = len(units)
    draw = [units[rng.randrange(n)] for _ in range(n)]
    pool = [x for u in draw for x in u]
    ws = [windows[rng.randrange(len(windows))] for _ in range(len(windows))]
    res = {}
    for w in sorted(set(ws)):
        res[w] = run_arm(ARM_P, w, sampler_from(pool, f"{SEED}:{b}:{w}"))
    tot = sum(fn_result(w)["n"] for w in ws)
    okp = sum(res[w]["ok"] for w in ws)
    okn = sum(fn_result(w)["ok"] for w in ws)
    return b, 100.0 * okp / tot - 100.0 * okn / tot


def point(units, windows):
    pool = [x for u in units for x in u]
    per = {}
    for w in windows:
        p = run_arm(ARM_P, w, sampler_from(pool, f"{SEED}:point:{w}"))
        n = fn_result(w)
        per[w] = {"n": p["n"], "ok_K1": p["ok"], "ok_FN": n["ok"], "applied": p["applied"]}
    tot = sum(v["n"] for v in per.values())
    return 100.0 * sum(v["ok_K1"] for v in per.values()) / tot - 100.0 * sum(v["ok_FN"] for v in per.values()) / tot, per


def script_sha256():
    return hashlib.sha256(Path(os.path.abspath(__file__)).read_bytes()).hexdigest()


def raw_inputs_sha256():
    out = {}
    for b in LD.JOB3_BOOTS:
        p = LD.boot_dir(LD.JOB3, b) / "idle.json"
        out[f"{LD.JOB3}/{b}/idle.json"] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def run(rs_path, reps=REPS, procs=None, windows=WINDOWS):
    txt = Path(rs_path).read_text()
    sha = hashlib.sha256(txt.encode()).hexdigest()
    rs = json.loads(txt)
    units = [u["r_sim"] for u in rs["units"] if u["r_sim"]]
    out = {"label_note": LABEL, "input_sha256": sha, "N_R": len(units), "reps": reps, "seed": SEED, "windows": list(windows), "arms": [ARM_P, ARM_N], "kinds_multiplied": list(KINDS),
           "script_sha256": script_sha256(), "raw_inputs_sha256": raw_inputs_sha256()}
    if len(units) < MIN_NR:
        out.update(label="INSUFFICIENT", note="N_R < 100: replay not run")
        return out
    est, per = point(units, windows)
    jobs = [(b, units, tuple(windows)) for b in range(reps)]
    if procs and procs > 1:
        from multiprocessing import Pool
        with Pool(procs) as p:
            vals = dict(p.imap_unordered(replicate, jobs, chunksize=4))
    else:
        vals = dict(replicate(j) for j in jobs)
    reps_v = [vals[b] for b in range(reps)]
    lo, hi = q(reps_v, 0.025), q(reps_v, 0.975)
    out.update(estimate_pp=est, ci95=[lo, hi], label=label(lo, hi, len(units)), per_window_point=per,
               replicates_sha256=hashlib.sha256(json.dumps(reps_v).encode()).hexdigest())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args(argv)
    if a.reps != REPS:
        print(f"WARNING: reps {a.reps} != registered {REPS} (test / dry run only; the label of such a run is not the registered Q10)", file=sys.stderr)
    out = run(a.rs, a.reps, a.procs)
    out["registered_reps"] = a.reps == REPS
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(out["label"], out.get("estimate_pp"), out.get("ci95"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
