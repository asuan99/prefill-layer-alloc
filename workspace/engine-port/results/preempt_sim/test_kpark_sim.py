#!/usr/bin/env python3
"""Tests of kpark_sim.py (parking-slot expansion simulator with engine semantics; DESIGN_kpark_engine rev2 sec 4, audit r2 C1-C4).
CPU only.  Nothing here is a performance claim or a GPU gate.

  (i)   DECISION PARITY with the current engine controller.  Engine side = src/multiplex/preempt_pb.py driven through the REAL
        Scheduler._get_new_batch_prefill_raw + PrefillAdder of the local SGLang tree by the fake world of tests/test_preempt_pb.py
        (World, NS_P).  Simulator side = kpark_sim.KEngine with the SAME policy rule (ps_policy Pb / Pd / N6 with the engine
        config's constants; the cost-formula rule exists only in the simulator) on a substrate subclass (WorldSub) that copies
        the fake world's substrate: service time = 1e-3 s/token + 1e-3 s per prefill batch, 0.02 s per decode step, KV of a
        running request = input + out - 1, new_token_ratio fixed 0.5, batch_is_full reset only when a request finishes.
        Unit of comparison = one scheduler iteration: the state snapshot at its start (time, waiting set, running set,
        parked list, chunked request, batch_is_full, KV in use) and its outcome (prefill batch [(rid, tokens)] / decode /
        idle), plus the park / resume / refuse records (iteration, rid, reason | kind, forced, position | why) and the
        counters.  The substrate is aligned so that equal snapshots must be followed by equal decisions; the first
        iteration where either side differs is reported (snapshot first -> substrate, outcome first -> decision logic).
        K in {0, 1} runs now; K in {2, 4} is written and SKIPS while the engine refuses PDMUX_PREEMPT_MAX_PARKED > 1.
  (ii)  S5 available KV: kpark_sim.available_kv against the real PrefillAdder.rem_total_tokens (schedule_policy.py:447-475)
        of the local tree, all three branches (hybrid SWA / hybrid SSM / plain), random inputs, exact equality.
        TODO(sec 6-5): the engine module's twin of this formula does not exist yet; when it does, cross it here too.
  (iii) C1 progress invariant on both sides (fake world K = 1; kpark_sim K = 1, 2, 4) under random stress; the mutation
        "drop the after-loop forced resume" must break it on both sides.
  (iv)  Determinism: same seed -> same result, in-process and across PYTHONHASHSEED.
  plus: kpark_sim imports no engine code (R6), and the run() substitutions are present.
"""
from __future__ import annotations

import ast
import json
import os
import random
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

H = Path(__file__).resolve().parent
ENG = H.parents[1]
sys.path.insert(0, str(H))
import kpark_sim as K  # noqa: E402
import ps_policy as P  # noqa: E402
import ps_run as R  # noqa: E402
import ps_views as V  # noqa: E402
import ps_engine as E  # noqa: E402
import cost_rule_sim as CR  # noqa: E402

sys.path.insert(0, str(ENG / "tests"))
try:
    import test_preempt_pb as T  # noqa: E402  (engine module + fake world + real admission code)
    HAVE = T.HAVE_ENGINE
except Exception as ex:  # noqa: BLE001
    T, HAVE = None, False
    WHY = repr(ex)
else:
    WHY = "no local SGLang tree / torch"

MODES = {"Pb4": dict(pb=True, theta_p=4.0, tau=0.0), "Pb50": dict(pb=True, theta_p=50.0, tau="inf"),
         "Pd": dict(pb=True, gate=True, theta_p=50.0, tau="inf", theta_g=0.5), "N6": dict(pb=False, gate=True, theta_g=0.1)}
VERBOSE = os.environ.get("KPARK_TEST_VERBOSE") == "1"


# ----------------------------------------------------------------------------------------------- shared trace generator
def gen(seed):
    """seeds 0-39: the stress shapes of test_preempt_pb.py (new_token_ratio fixed 0.5 as in that world); seeds 40-79: KV-tight
    (KV of a few chunks) with a moving new_token_ratio on BOTH sides (ratio_next: 0.7 at idle, -0.05 per decode step, floor
    0.1, and back to 1.0 on every 7th decode step as the engine's retraction raises it).  While the ratio does not rise during a park,
    rem_total can never clip a parked request's resume (the D4 reservation covers it), so rule (d) is only exercised when it
    rises."""
    if seed >= 260:                                 # seeds 260-299: input budget (max_prefill) just above the chunk, long prompts:
        rng = random.Random(15000 + seed)           # PrefillAdder's "extend >= rem_input and batch not empty -> OTHER" (rule g)
        p = {"cap": rng.choice([5, 8]), "kv": 20000, "chunk": rng.choice([64, 128]), "max_prefill": rng.choice([160, 200])}
        reqs = [(f"r{i}", rng.uniform(0, 3), rng.choice([10, 40, 150, 300, 900]), rng.choice([1, 3, 10])) for i in range(rng.randrange(8, 25))]
        return p, reqs
    if seed >= 80:                                  # seeds 80-259: one long decode D + one long prompt L + small requests, KV just
        rng = random.Random(11000 + seed - 80)      # above D's need: Pd parks L for D, the ratio rises, L's resume is clipped (d)
        p = {"cap": 8, "kv": rng.randrange(650, 950), "chunk": 64, "ratio_dyn": True}
        reqs = [("D", 0.0, 10, rng.randrange(450, 640)), ("L", rng.uniform(0.03, 0.3), rng.randrange(150, 400), 1)]
        for i in range(rng.randrange(1, 6)):
            reqs.append((f"w{i}", rng.uniform(0.05, 1.5), rng.choice([10, 30, 80]), rng.choice([1, 3, 20])))
        return p, reqs
    rng = random.Random(7000 + seed)
    if seed < 40:
        p = {"cap": rng.choice([3, 5, 8]), "kv": rng.choice([1500, 3000, 20000]), "chunk": rng.choice([32, 64, 128])}
        lens = [4, 20, 60, 150, 500, 900]
    else:
        p = {"cap": rng.choice([3, 5, 8]), "kv": rng.choice([400, 700]), "chunk": rng.choice([128, 256]), "ratio_dyn": True}
        lens = [4, 20, 60, 150, 300]
    outs = [1, 3, 10, 40] if seed < 40 else [1, 3, 10, 40, 300, 600]     # long outputs: the running offset dominates rem_total
    reqs = []
    for i in range(rng.randrange(8, 30)):
        L, m = rng.choice(lens), rng.choice(outs)
        if L + m >= p["kv"] - 8:                     # keep every request admissible on an empty server (else both sides stall)
            m = max(1, p["kv"] - 8 - L - 1)
        reqs.append((f"r{i}", rng.uniform(0, 4), L, m))
    return p, reqs


def gen_s5(seed):
    """two long decodes + two long prompts (Pd parks both prompts at K >= 2) + small requests, rising ratio."""
    rng = random.Random(13000 + seed)
    p = {"cap": 8, "kv": rng.randrange(900, 1600), "chunk": 32, "ratio_dyn": True}
    reqs = [("D", 0.0, 10, rng.randrange(300, 700)), ("E", 0.01, 10, rng.randrange(100, 400))]
    for j in range(2):
        reqs.append((f"L{j}", rng.uniform(0.03, 0.4), rng.randrange(150, 350), 1))
    for i in range(rng.randrange(1, 5)):
        reqs.append((f"w{i}", rng.uniform(0.05, 1.5), rng.choice([10, 30]), rng.choice([1, 3])))
    return p, reqs


def ratio_next(r, n_decode):
    return 1.0 if n_decode % 7 == 0 else max(0.1, r - 0.05)


def _cfg(mode, k=1):
    kw = dict(MODES[mode])
    return T.make_cfg(pb=kw.pop("pb"), gate=kw.pop("gate", False), max_parked=k, **kw)


def sim_policy(cfg):
    if cfg.pb and cfg.gate:
        pol = P.DecodePreempt(cfg.b1, cfg.b2, cfg.tpot, False, cfg.tau, cfg.theta_p, cfg.theta_g)
    elif cfg.pb:
        pol = P.PausePrefill(cfg.b1, cfg.b2, cfg.tpot, False, cfg.tau, cfg.theta_p)
    else:
        pol = P.DecodeGate(cfg.b1, cfg.b2, cfg.tpot, False, cfg.tau, cfg.theta_g)
    pol.c0 = cfg.c0
    return pol


# ----------------------------------------------------------------------------------------------- engine side
def parked_of(ctl):
    if ctl is None or getattr(ctl, "parked", None) is None:
        return []
    p = ctl.parked
    return list(p) if isinstance(p, (list, tuple)) else [p]


if HAVE:
    class KWorld(T.World):
        """test_preempt_pb.World + per-step snapshot / outcome trace + the C1 progress invariant (recorded, then raised)."""

        def __init__(self, *a, ratio_dyn=False, **kw):
            super().__init__(*a, **kw)
            self.trace, self.viol = [], []
            self.ratio_dyn = ratio_dyn
            if ratio_dyn:
                self.s.new_token_ratio = 0.7

        def step(self):
            s = self.s
            ctl = s._pdmux_pb
            p0 = parked_of(ctl)
            run0 = [r for r in s.running_batch.reqs if not r.finished()]
            ch0 = s.chunked_req
            snap = {"t": self.t, "waiting": sorted(r.rid for r in s.waiting_queue), "running": sorted(r.rid for r in run0),
                    "parked": [r.rid for r in p0], "chunked": None if ch0 is None else ch0.rid,
                    "full": bool(s.running_batch.batch_is_full), "kv": self.kv_used, "out": ("idle", [])}
            self.trace.append(snap)
            if ch0 is not None:
                self.stash(ch0)
            b = s._get_new_batch_prefill_raw(None)
            tokens, admitted, pprog = 0, False, 0
            if b is not None:
                snap["out"] = ("prefill", [(r.rid, r.extend_input_len) for r in b.reqs])
                for r in b.reqs:
                    tokens += r.extend_input_len
                    if any(r is q for q in p0):
                        pprog += r.extend_input_len
                    elif r is not ch0:
                        admitted = True
                self.t += self.clock_per_tok * sum(r.extend_input_len for r in b.reqs) + 1e-3
                for r in b.reqs:
                    if r is s.chunked_req:
                        r.is_chunked -= 1
                        continue
                    r.output_ids.append(0)
                    r.time_stats.prefill_finished_time = self.t
                    if r.finished():
                        self.release(r)
                        s.running_batch.batch_is_full = False
                    else:
                        s.running_batch.reqs.append(r)
                res = b
            else:
                live = [r for r in s.running_batch.reqs if not r.finished()]
                if live:
                    snap["out"] = ("decode", sorted(r.rid for r in live))
                    tokens = len(live)
                    self.t += self.decode_s
                    keep = []
                    for r in live:
                        r.output_ids.append(0)
                        self.kv_used += 1
                        r.kv_tokens += 1
                        if r.finished():
                            self.release(r)
                            s.running_batch.batch_is_full = False
                        else:
                            keep.append(r)
                    s.running_batch.reqs = keep
                    res = "decode"
                    if self.ratio_dyn:
                        self.n_dec = getattr(self, "n_dec", 0) + 1
                        s.new_token_ratio = ratio_next(s.new_token_ratio, self.n_dec)
                else:
                    res = None
                    if self.ratio_dyn:
                        s.new_token_ratio = 0.7
            p_end = parked_of(ctl)
            if p0 or p_end:                       # parked at the start or at the end of this iteration
                st = {"iter": len(self.trace), "parked": [r.rid for r in p0 or p_end]}
                if tokens <= 0:
                    self.viol.append({"what": "no progress while parked", **st})
                if p0 and not run0 and ch0 is None and not admitted and pprog <= 0:
                    self.viol.append({"what": "idle admission with parked and nothing running: no parked request progressed", **st})
                if self.viol:
                    raise K.ProgressViolation(str(self.viol[-1]))
            self.check()
            return res


def run_engine(mode, k, p, reqs):
    cfg = _cfg(mode, k)                       # ValueError for k > 1 on the current engine
    ev = []
    ctl = T.pp.PreemptController(cfg, sink=ev.append)
    w = KWorld(T.NS_P, controller=ctl, cap=p["cap"], kv=p["kv"], chunk=p["chunk"], max_prefill=p.get("max_prefill", 4096),
               ratio_dyn=p.get("ratio_dyn", False))
    arr = [(a, w.req(rid, L, max_new=m)) for rid, a, L, m in reqs]
    err = None
    try:
        w.run(arr)
    except AssertionError as ex:
        err = f"{type(ex).__name__}: {ex}"
    evs = [_ev_key(e) for e in ev if e["ev"] in ("park", "resume", "refuse")]
    return {"trace": w.trace, "events": evs, "c": {k_: v for k_, v in ctl.c.items() if k_ != "host_s"}, "err": err}


def _ev_key(e):
    if e["ev"] == "park":
        return ("park", e["iter"], e["rid"], e["reason"])
    if e["ev"] == "resume":
        return ("resume", e["iter"], e["rid"], e["kind"], e["forced"], e["position"])
    return ("refuse", e["iter"], e["rid"], e["why"])


# ----------------------------------------------------------------------------------------------- simulator side (substrate aligned to the fake world)
class WorldSub(K.KEngine):
    def __init__(self, policy, view_fn, k_park, cap, kv, chunk, max_prefill=4096, cpt=1e-3, decode_s=0.02, ratio_dyn=False):
        super().__init__(R.COEFFS, cap=cap, kv_total=kv, policy=policy, mixed=False, recompute_mode="on", view_fn=view_fn,
                         pause_cost=0.0, k_park=k_park, chunk=chunk, max_prefill=max_prefill)
        self.cpt, self.dec_s, self._bc, self.ratio_dyn = cpt, decode_s, None, ratio_dyn
        self.trace = True

    def _live(self, running, chunked, extra=()):
        live = sum(r.input_len + r.out - 1 for r in running)
        if chunked is not None:
            live += chunked.prefilled
        for r in extra:
            live += r.prefilled if r.state == "paused_p" else r.input_len + r.out - 1
        return live

    def _form_prefill(self, *a, **kw):
        b = super()._form_prefill(*a, **kw)
        self._bc = (self.cpt * sum(c for _, _, c, _ in b[0]) + 1e-3) if b[0] else None
        return b

    def chunk_cost(self, o, c):
        x, self._bc = self._bc, 0.0
        return x

    def decode_cost(self, b, ctx):
        return self.dec_s

    def _kp_ratio_reset(self):
        return 0.7 if self.ratio_dyn else 0.5

    def _kp_ratio_decay(self, ratio):
        if not self.ratio_dyn:
            return 0.5
        self.n_dec = getattr(self, "n_dec", 0) + 1
        return ratio_next(ratio, self.n_dec)

    def _kp_post_prefill(self, full, truncated, finished, running_was_empty):
        return False if finished else full                 # the fake world resets batch_is_full only when a request finishes

    def _kp_idle_reset(self, full):
        return full


def run_sim(mode, k, p, reqs, mut=False, sub=WorldSub):
    cfg = _cfg(mode, 1)
    pol = sim_policy(cfg)
    vf = V.make_view_factory(2000, cfg.c0)
    eng = sub(pol, vf, k, p["cap"], p["kv"], p["chunk"], max_prefill=p.get("max_prefill", 4096), ratio_dyn=p.get("ratio_dyn", False))
    eng.mut_no_after_forced = mut
    rs = []
    for rid, a, L, m in reqs:
        r = E.Req(request_id=rid, send_s=a, input_len=L, output_len=m, max_new=m)
        r.deadline_s = a + cfg.ttft_slo(L)
        rs.append(r)
    err = None
    try:
        eng.run(rs)
    except (AssertionError, RuntimeError) as ex:
        err = f"{type(ex).__name__}: {ex}"
    evs = []
    for e in eng.kp_events:
        if e["ev"] == "park":
            evs.append(("park", e["iter"], e["rid"], e["reason"]))
        elif e["ev"] == "resume":
            evs.append(("resume", e["iter"], e["rid"], e["kind"], e["forced"], e["position"]))
        else:
            evs.append(("refuse", e["iter"], e["rid"], e["why"]))
    c = {k_: v for k_, v in eng.kc.items() if k_ != "refuse_infeasible_kv"}
    return {"trace": eng.kp_trace, "events": evs, "c": c, "err": err, "eng": eng}


def first_divergence(a, b):
    """-> None or (where, index, engine, simulator)."""
    ta, tb = a["trace"], b["trace"]
    trailing = 0
    # the fake world takes one more (idle) step after the last request finished (one more hook-1 call -> iters + 1)
    if ta and tb and len(ta) == len(tb) + 1 and ta[-1]["out"] == ("idle", []) and not ta[-1]["running"] and not ta[-1]["waiting"]:
        ta, trailing = ta[:-1], 1
    for i in range(min(len(ta), len(tb))):
        sa = {k: v for k, v in ta[i].items() if k != "out"}
        sb = {k: v for k, v in tb[i].items() if k != "out"}
        if sa != sb:
            return ("snapshot", i, sa, sb)
        if ta[i]["out"] != tb[i]["out"]:
            return ("outcome", i, ta[i], tb[i])
    if len(ta) != len(tb):
        return ("length", min(len(ta), len(tb)), len(ta), len(tb))
    if a["events"] != b["events"]:
        j = next((i for i, (x, y) in enumerate(zip(a["events"], b["events"])) if x != y), min(len(a["events"]), len(b["events"])))
        return ("events", j, a["events"][j:j + 3], b["events"][j:j + 3])
    ca = {k: a["c"][k] for k in b["c"]}
    ca["iters"] -= trailing
    if ca != b["c"]:
        return ("counters", -1, ca, b["c"])
    if (a["err"] is None) != (b["err"] is None):
        return ("error", -1, a["err"], b["err"])
    return None


SEEDS = range(300)


@unittest.skipUnless(HAVE, WHY)
class TestDecisionParity(unittest.TestCase):
    """(i) engine controller (fake world, real PrefillAdder) vs kpark_sim, same snapshots -> same decisions."""

    def _parity(self, k):
        report, n_ev, n_park = [], 0, 0
        for mode in MODES:
            for seed in list(SEEDS) + [("s5", i) for i in range(100)]:
                p, reqs = gen_s5(seed[1]) if isinstance(seed, tuple) else gen(seed)
                a = run_engine(mode, k, p, reqs)
                b = run_sim(mode, k, p, reqs)
                n_ev += len(a["events"])
                n_park += sum(1 for e in a["events"] if e[0] == "park")
                d = first_divergence(a, b)
                if d is not None:
                    report.append((mode, seed, d))
        return report, n_ev, n_park

    def _check(self, k):
        report, n_ev, n_park = self._parity(k)
        if VERBOSE or report:
            for mode, seed, d in report[:6]:
                print(f"\nK={k} {mode} seed {seed}: first divergence at {d[0]} #{d[1]}\n  engine {d[2]}\n  sim    {d[3]}")
        self.assertEqual(report, [], f"K={k}: {len(report)} of {len(MODES) * (len(SEEDS) + 100)} traces diverge")
        if k >= 1:
            self.assertGreater(n_park, 50)                # the comparison is not vacuous
        self.assertGreater(n_ev, 50)

    def test_k1(self):
        self._check(1)

    def test_k0(self):
        self._check(0)

    def _skip_if_engine_refuses(self, k):
        try:
            _cfg("Pb50", k)
        except ValueError as ex:
            self.skipTest(f"engine refuses K={k}: {ex}")

    def test_k2(self):
        self._skip_if_engine_refuses(2)
        self._check(2)

    def test_k4(self):
        self._skip_if_engine_refuses(4)
        self._check(4)


class _OldD1(WorldSub):
    def _kp_d1_refuse(self, full, seats):
        return seats < 2                                   # EngEngine D1: no batch_is_full term (a)


class _OldForce(WorldSub):
    def _kp_force_pre(self, full, waiting):
        return full and self._kp_full_src == "notoken_cand"   # EngEngine: forced continuation only when KV-blocked (b)


class _OldChunk(WorldSub):
    def _kp_chunk_size(self, rem_chunk, rem_total, left):
        return min(left, rem_chunk), left > rem_chunk, False  # EngEngine: rem_total not consulted (d)


class _OldG(WorldSub):
    """the sealed simulator's input-budget rule (never fires): a long prompt is cut into a non-empty batch."""

    def _form_prefill(self, *a, **kw):
        saved = self.kp_max_prefill
        self.kp_max_prefill = 10 ** 9
        try:
            return super()._form_prefill(*a, **kw)
        finally:
            self.kp_max_prefill = saved


class _RealReset(WorldSub):
    def _kp_post_prefill(self, full, truncated, finished, running_was_empty):
        return K.KEngine._kp_post_prefill(self, full, truncated, finished, running_was_empty)


class _NoK(WorldSub):
    def _kp_hook1(self, waiting, running, chunked, full, t, ratio):    # urgent park ignores the parking-place limit
        k, self.k_park = self.k_park, 99
        try:
            return super()._kp_hook1(waiting, running, chunked, full, t, ratio)
        finally:
            self.k_park = k


@unittest.skipUnless(HAVE, WHY)
class TestParitySensitivity(unittest.TestCase):
    """The parity comparison must be able to fail: each simulator mutation (an old EngEngine rule, or the real scheduler's
    batch_is_full reset instead of the fake world's) must make at least one of the same traces diverge."""

    def _n_div(self, sub, modes=("Pb4", "Pb50", "Pd"), k=1):
        n = 0
        for mode in modes:
            for seed in SEEDS:
                p, reqs = gen(seed)
                if first_divergence(run_engine(mode, k, p, reqs), run_sim(mode, k, p, reqs, sub=sub)) is not None:
                    n += 1
        return n

    def test_mutants_diverge(self):
        got = {c.__name__: self._n_div(c) for c in (_OldD1, _OldForce, _OldChunk, _OldG, _RealReset, _NoK)}
        if VERBOSE:
            print("\ndiverging traces per mutant (of 900):", got)
        for name, n in got.items():
            self.assertGreater(n, 0, (name, got))

    def test_coverage(self):
        """the K=1 parity traces exercise the rule branches (counts summed over the parity runs)."""
        kd, kc = {}, {}
        for mode in MODES:
            for seed in SEEDS:
                p, reqs = gen(seed)
                e = run_sim(mode, 1, p, reqs)["eng"]
                for k_, v in e.kd.items():
                    kd[k_] = kd.get(k_, 0) + v
                for k_, v in e.kc.items():
                    kc[k_] = kc.get(k_, 0) + v
        if VERBOSE:
            print("\nK=1 parity-trace counters:", {k_: v for k_, v in kc.items() if v}, {k_: v for k_, v in kd.items() if v})
        for k_ in ("park_urgent", "park_decode", "resume_trivial", "resume_yield", "resume_parked", "resume_forced", "refuse_k",
                   "refuse_infeasible", "gated_iters", "hold_iters"):
            self.assertGreater(kc[k_], 0, k_)
        for k_ in ("a_d1_full", "b_forced_pre", "d_resume_clipped", "e_cap_full", "f_post_add_notoken", "g_rem_input_other", "h_chunk_clipped"):
            self.assertGreater(kd[k_], 0, k_)


# ----------------------------------------------------------------------------------------------- (ii) S5 available KV
@unittest.skipUnless(HAVE, WHY)
class TestAvailableKV(unittest.TestCase):
    def test_against_prefill_adder(self):
        PA = T.NS_P["PrefillAdder"]
        SWA = T.NS_P["SWATokenToKVPoolAllocator"]
        rng = random.Random(11)
        seen = set()
        for _ in range(600):
            branch = rng.choice(["swa", "ssm", "plain"])
            seen.add(branch)
            v = {k: rng.randrange(0, 200000) for k in ("avail", "evict", "full_avail", "full_evict", "swa_avail", "swa_evict")}
            ratio = rng.choice([0.098, 0.25, 0.5, 0.7, 1.0, rng.uniform(0.05, 1.0)])
            mixed = rng.choice([0, 0, 0, rng.randrange(1, 64)])
            run = [(rng.choice([1, 50, 2000, 9000]), rng.randrange(0, 60)) for _ in range(rng.randrange(0, 12))]
            run = [(m, min(o, m)) for m, o in run]
            tree = SimpleNamespace(supports_mamba=lambda b=branch: b == "ssm", supports_swa=lambda: False, is_tree_cache=lambda: True,
                                   evictable_size=lambda: v["evict"], full_evictable_size=lambda: v["full_evict"],
                                   swa_evictable_size=lambda: v["swa_evict"])
            base = SWA if branch == "swa" else object

            class Alloc(base):
                def available_size(self):
                    return v["avail"]

                def full_available_size(self):
                    return v["full_avail"]

                def swa_available_size(self):
                    return v["swa_avail"]

            rb = SimpleNamespace(reqs=[SimpleNamespace(sampling_params=SimpleNamespace(max_new_tokens=m), output_ids=[0] * o) for m, o in run])
            adder = PA(1, tree, Alloc(), rb, ratio, 4096, 64, mixed)
            mine = K.available_kv(available=v["avail"], evictable=v["evict"], full_available=v["full_avail"], full_evictable=v["full_evict"],
                                  swa_available=v["swa_avail"], swa_evictable=v["swa_evict"], is_hybrid_swa=(branch == "swa"),
                                  is_hybrid_ssm=(branch == "ssm"), running=run, new_token_ratio=ratio, mixed=mixed,
                                  clip=T.NS_P["CLIP_MAX_NEW_TOKENS"])
            self.assertEqual(mine, adder.rem_total_tokens, (branch, v, ratio, mixed, run))
        self.assertEqual(seen, {"swa", "ssm", "plain"})

    def test_engine_module_twin_todo(self):
        # TODO(sec 6-5): cross the engine module's own S5 implementation against K.available_kv on the same inputs.
        if hasattr(T.pp, "available_kv"):
            self.fail("engine module now has available_kv: add the cross test here (sec 6-5)")
        self.skipTest("engine module has no S5 twin yet (sec 6-5 not started)")

    def test_s5_used_by_simulator(self):
        """the simulator's S5 decision fires: Pd, K=2, two long prompts parked for two long decodes with a rising ratio.
        (S5 can only refuse after decode growth past the ratio-scaled reservation or a ratio rise since the request was
        admitted; with a non-rising ratio every second park passes, see the hand-off report.)"""
        n, viol = 0, []
        for seed in range(400):
            p, reqs = gen_s5(seed)
            b = run_sim("Pd", 2, p, reqs)
            n += b["eng"].kc["refuse_infeasible_kv"]
            if b["err"]:
                viol.append((seed, b["err"][:80]))
        self.assertGreater(n, 0)
        self.assertEqual(viol, [])


# ----------------------------------------------------------------------------------------------- (iii) C1 progress invariant
class StressSub(K.KEngine):
    """Default kpark substrate (real-scheduler batch_is_full reset, sealed service times) with world-size pools."""

    def __init__(self, policy, view_fn, k_park, cap, kv, chunk, max_prefill=4096, ratio_dyn=False):
        super().__init__(R.COEFFS, cap=cap, kv_total=kv, policy=policy, mixed=False, recompute_mode="on", view_fn=view_fn,
                         pause_cost=0.001, k_park=k_park, chunk=chunk, max_prefill=max_prefill)


@unittest.skipUnless(HAVE, WHY)
class TestProgressInvariant(unittest.TestCase):
    C3 = ({"cap": 8, "kv": 1100, "chunk": 64}, [("long", 0.0, 1000, 2), ("short", 0.05, 60, 40)])

    def _engine(self, mode, mut, seeds=SEEDS, k=1):
        bad = []
        for seed in list(seeds) + ["C3"]:
            p, reqs = self.C3 if seed == "C3" else gen(seed)
            cfg = _cfg(mode, k)
            ctl = T.pp.PreemptController(cfg, sink=None)
            if mut:
                ctl.after_loop = lambda adder, s: None
            w = KWorld(T.NS_P, controller=ctl, cap=p["cap"], kv=p["kv"], chunk=p["chunk"], max_prefill=4096, ratio_dyn=p.get("ratio_dyn", False))
            try:
                w.run([(a, w.req(rid, L, max_new=m)) for rid, a, L, m in reqs])
            except AssertionError as ex:
                bad.append((seed, w.viol[:1] or str(ex)[:100]))
        return bad

    def _sim(self, mode, k, mut, seeds=SEEDS, sub=StressSub):
        bad, kv_over, seat = [], 0, 0
        for seed in list(seeds) + ["C3"]:
            p, reqs = self.C3 if seed == "C3" else gen(seed)
            b = run_sim(mode, k, p, reqs, mut=mut, sub=sub)
            if b["err"] is not None:
                bad.append((seed, b["err"][:120]))
            kv_over += b["eng"].kd["kv_over_prefill"]
        return bad, kv_over

    def test_engine_k1(self):
        for mode in ("Pb4", "Pb50", "Pd"):
            self.assertEqual(self._engine(mode, False), [], mode)

    def test_engine_k24(self):
        """runs once the engine accepts K > 1 (sec 6-5); skips while it refuses."""
        for k in (2, 4):
            try:
                _cfg("Pb50", k)
            except ValueError as ex:
                self.skipTest(f"engine refuses K={k}: {ex}")
            for mode in ("Pb4", "Pb50", "Pd"):
                self.assertEqual(self._engine(mode, False, k=k), [], (k, mode))
            self.assertTrue(any(s == "C3" for s, _ in self._engine("Pb50", True, k=k)), k)

    def test_engine_k1_mutation_breaks_it(self):
        bad = self._engine("Pb50", True)
        self.assertTrue(any(s == "C3" for s, _ in bad), bad)
        self.assertTrue(any(isinstance(v, list) and v for _, v in bad), bad)   # caught by the invariant, not only by World's own checks

    def test_sim_all_k(self):
        for k in (1, 2, 4):
            for mode in ("Pb4", "Pb50", "Pd"):
                for sub in (StressSub, WorldSub):
                    bad, kv_over = self._sim(mode, k, False, sub=sub)
                    self.assertEqual(bad, [], (k, mode, sub.__name__))
                    if k == 1 and sub is WorldSub:
                        self.assertEqual(kv_over, 0, (k, mode))

    def test_sim_mutation_breaks_it(self):
        for k in (1, 2, 4):
            bad, _ = self._sim("Pb50", k, True)
            self.assertTrue(any(s == "C3" for s, _ in bad), (k, bad))
            self.assertTrue(all("ProgressViolation" in e for _, e in bad), (k, bad))


# ----------------------------------------------------------------------------------------------- (iv) determinism + static
_DET = """
import sys, json; sys.path.insert(0, {h!r})
import kpark_sim as K, ps_run as R, cost_rule_sim as CR
o, e, _ = K.sim(dict(CR._FP, coef="job3"), R.window(0.4394, 3, 32), 2, 0.05, "tune:3")
print(json.dumps([CR.score(o)["ok"], CR.score(o)["ok_ttft"], CR.score(o)["ok_dec"], e.kc, e.kd, len(e.kp_events), [q["tok_t"][-1] for q in o]]))
"""


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_result(self):
        outs = []
        for hs in ("0", "1", "12345"):
            r = subprocess.run([sys.executable, "-c", _DET.format(h=str(H))], capture_output=True, text=True,
                               env={**os.environ, "PYTHONHASHSEED": hs}, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            outs.append(r.stdout)
        self.assertEqual(len(set(outs)), 1)
        o1, e1, _ = K.sim(dict(CR._FP, coef="job3"), R.window(0.4394, 3, 32), 2, 0.05, "tune:3")
        o2, e2, _ = K.sim(dict(CR._FP, coef="job3"), R.window(0.4394, 3, 32), 2, 0.05, "tune:3")
        self.assertEqual([q["tok_t"] for q in o1], [q["tok_t"] for q in o2])
        self.assertEqual((e1.kc, e1.kd, e1.kp_events), (e2.kc, e2.kd, e2.kp_events))
        o3, _, _ = K.sim(dict(CR._FP, coef="job3"), R.window(0.4394, 3, 32), 2, 0.05, "tune:5")
        self.assertNotEqual([q["tok_t"] for q in o1], [q["tok_t"] for q in o3])     # the seed matters


class TestStatic(unittest.TestCase):
    def test_no_engine_import(self):
        tree = ast.parse((H / "kpark_sim.py").read_text())
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module or "")
        bad = {m for m in mods if any(x in m for x in ("preempt_pb", "sglang", "multiplex", "torch"))}
        self.assertEqual(bad, set())

    def test_run_substituted(self):
        for s in ("self._kp_hook1(", "self._kp_post_prefill(", "self._kp_stuck(", "if chunked is not None or (waiting and not blocked):"):
            self.assertIn(s, K.RUN_SRC)
        self.assertNotIn("self.paused_p.pop(0)", K.RUN_SRC)          # the FIFO re-entry is gone
        self.assertNotIn("pol.preempt_prefill(self.view_fn(chunked, t), [self.view_fn(r, t) for r in waiting + self.paused_p]", K.RUN_SRC)

    def test_eval_refused(self):
        r = subprocess.run([sys.executable, str(H / "kpark_sim.py"), "eval"], capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("refused", r.stderr + r.stdout)


if __name__ == "__main__":
    unittest.main()
