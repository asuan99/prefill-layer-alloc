#!/usr/bin/env python3
"""Cross tests of the engine's cost-formula output protection against the sealed simulator rule (DESIGN_costgate_engine_2026-12-18.html
rev1 sec 4 (c)(d); audit r1 B-5).  CPU only.  Nothing here is a performance claim or a GPU correctness gate.

  (c-0) the ps_engine.CHUNK swap used below (mock.patch, undone by the context manager) leaves the existing K = 0 / 1 decision
        parity of test_kpark_sim.py intact (constant arms, subset of its traces).
  (c-1) arithmetic pairs: random states; engine pure functions (cost_step / cost_block / cost_theta_g / cost_theta_p) against
        cost_rule_sim._Cost driven through a minimal stand-in engine object.  Same values (exact).
  (c-2) trajectories: the fake world of test_kpark_sim.py (engine module through the REAL Scheduler._get_new_batch_prefill_raw
        + PrefillAdder) against kpark_sim.KEngine (WorldSub substrate) with the sealed policies cost_rule_sim.CostGate (FN) and
        CostPause (FP1): same snapshots -> same decisions, park / resume / refuse records, counters; and the per-iteration
        theta_g (every gate evaluation) and theta_p (every pause evaluation) are EQUAL.  FN at K = 0 and 1, FP1 at K = 1 (the
        engine refuses COST with PB at K != 1).
  (d)   mutations: 10 of the design + 3 glue mutations (B-5) + 1 for B-3; each is applied to a temporary copy of the module and must
        fail at least one of (a) tests/test_preempt_pb_cost.py flag-off / COST_LOG-identity checks + the pin, (b) its unit /
        boot / symmetry checks, (c) the parity here.

Limits (stated, not hidden; caveat C1 of the audit): (c-1) and the (b) units compare two implementations of the same rule
document.  (c-2) is the only non-identity check: the engine reads scheduler state (prefix_indices after the chunk stash,
running_batch after the merge of the last prefill batch) that the fake world sets, while the simulator keeps its own counters.
The fake world's update TIMING (stash before admission, finished prefills appended to running at the end of the step) is
hand-written after scheduler.py get_next_batch_to_run (v0.5.10, stash_chunked_request -> cache_unfinished_req, then
last_batch.filter_batch / merge_batch, both before get_new_batch_prefill) -- it is not executed from the source.  A wrong model
of that timing in BOTH the fake world and the module would pass here; only the GPU gate's independent reconstruction of
n_running / ctx / chunk_left from the client stream and server.log can see it (audit r1 G-2).

The simulator files are imported, never edited, and kpark_sim.py still imports no engine code (R6, tested in test_kpark_sim.py).
"""
from __future__ import annotations

import importlib.util
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

H = Path(__file__).resolve().parent
ENG = H.parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(ENG / "tests"))
import cost_rule_sim as CR  # noqa: E402
import ps_engine as E  # noqa: E402
import ps_views as V  # noqa: E402
import test_kpark_sim as TK  # noqa: E402

HAVE = TK.HAVE
if HAVE:
    import test_preempt_pb as T  # noqa: E402
    import test_preempt_pb_cost as C  # noqa: E402
    import test_preempt_pb_pin as PIN  # noqa: E402
WHY = TK.WHY

# theta_p is compared to 1e-12 relative, theta_g exactly: the simulator stores first token + c0 and subtracts c0 again in the slack
# (ps_views.py:40, ps_policy.py:52), the engine does neither, so the min decode slack inside W differs in the last bits (seen:
# 1e-16 relative).  theta_g has no slack term and is bit-equal.  arithmetic_pairs feeds the simulator's slack and is exact.
TP_REL = 1e-12
COST_MODES = {"FN": dict(gate=True, cost=True), "FNinf": dict(gate=True, cost=True, tau="inf"),
              "FP1": dict(pb=True, gate=True, cost=True, max_parked=1), "FP1inf": dict(pb=True, gate=True, cost=True, max_parked=1, tau="inf")}


# ----------------------------------------------------------------------------------------------- engine / simulator runners
def run_engine_cost(mod, mode, k, p, reqs):
    kw = dict(COST_MODES[mode])
    if not kw.get("pb"):
        kw["max_parked"] = k
    cfg = C.make(mod, path=C.cfg_path(decode=C.DECODE), **kw)
    ev, tg, tp = [], [], {}
    ctl = mod.PreemptController(cfg, sink=ev.append)
    og, op = ctl._cost_gate, ctl._cost_pause

    def g(*a):
        v = og(*a)
        tg.append((ctl._iter, v))
        return v

    def q(*a):
        v = op(*a)
        tp.setdefault(ctl._iter, v)
        return v
    ctl._cost_gate, ctl._cost_pause = g, q
    w = TK.KWorld(T.NS_P, controller=ctl, cap=p["cap"], kv=p["kv"], chunk=p["chunk"], max_prefill=p.get("max_prefill", 4096),
                  ratio_dyn=p.get("ratio_dyn", False))
    w.s.max_total_num_tokens = p["kv"]
    arr = [(a, w.req(rid, L, max_new=m)) for rid, a, L, m in reqs]
    err = None
    try:
        w.run(arr)
    except AssertionError as ex:
        err = f"{type(ex).__name__}: {ex}"
    evs = [TK._ev_key(e) for e in ev if e["ev"] in ("park", "resume", "refuse")]
    return {"trace": w.trace, "events": evs, "c": {k_: v for k_, v in ctl.c.items() if k_ != "host_s"}, "err": err,
            "tg": tg, "tp": tp, "cfg": cfg}


def _logging(cls):
    class L(cls):
        def gate_prefill(self, running, now):
            r = super().gate_prefill(running, now)
            self.tg_iter.append((self.eng._kp_iter, self.theta_g))
            return r

        def preempt_prefill(self, chunked, cands, now):
            r = super().preempt_prefill(chunked, cands, now)
            self.tp_iter.setdefault(self.eng._kp_iter, self.theta_p)
            return r
    L.__name__ = "Log" + cls.__name__
    return L


LogGate, LogPause = _logging(CR.CostGate), _logging(CR.CostPause)


def run_sim_cost(cfg, mode, k, p, reqs):
    pb = COST_MODES[mode].get("pb", False)
    pol = (LogPause if pb else LogGate)(cfg.b1, cfg.b2, cfg.tpot, False, cfg.tau)
    pol.th_log, pol.tg_iter, pol.tp_iter = [], [], {}
    pol.pc = {"a0_s": cfg.a0, "a1_s_per_req": cfg.a1, "a2_s_per_tok": cfg.a2}
    pol.c0 = cfg.c0
    vf = V.make_view_factory(2000, cfg.c0)
    with mock.patch.object(E, "CHUNK", p["chunk"]):
        eng = TK.WorldSub(pol, vf, k, p["cap"], p["kv"], p["chunk"], max_prefill=p.get("max_prefill", 4096), ratio_dyn=p.get("ratio_dyn", False))
        pol.eng, pol.k_park, pol.err, pol.no_pb = eng, k, cfg.cost_margin, False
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
    return {"trace": eng.kp_trace, "events": evs, "c": c, "err": err, "tg": pol.tg_iter, "tp": pol.tp_iter, "eng": eng}


def traces(step=1, s5=100):
    return [(s, TK.gen(s)) for s in list(TK.SEEDS)[::step]] + [(("s5", i), TK.gen_s5(i)) for i in range(0, s5)]


def cost_parity(mod, modes=tuple(COST_MODES), step=1, s5=100):
    """-> (divergences, counts).  A divergence = first trajectory difference, or any theta difference."""
    report, n = [], {"park": 0, "ev": 0, "tg": 0, "tp": 0, "traces": 0}
    for mode in modes:
        ks = (1,) if COST_MODES[mode].get("pb") else (0, 1)
        for k in ks:
            for seed, (p, reqs) in traces(step, s5):
                try:
                    a = run_engine_cost(mod, mode, k, p, reqs)
                except Exception as ex:  # noqa: BLE001  (a crashing mutant is a detected mutant)
                    report.append((mode, k, seed, ("crash", repr(ex)[:160])))
                    continue
                b = run_sim_cost(a["cfg"], mode, k, p, reqs)
                n["traces"] += 1
                n["ev"] += len(a["events"])
                n["park"] += sum(1 for e in a["events"] if e[0] == "park")
                n["tg"] += len(b["tg"])
                n["tp"] += len(b["tp"])
                d = TK.first_divergence(a, b)
                if d is None and a["tg"] != b["tg"]:
                    j = next((i for i, (x, y) in enumerate(zip(a["tg"], b["tg"])) if x != y), min(len(a["tg"]), len(b["tg"])))
                    d = ("theta_g", j, a["tg"][j:j + 2], b["tg"][j:j + 2])
                if d is None and (a["tp"].keys() != b["tp"].keys()
                                  or any(not math.isclose(a["tp"][i], b["tp"][i], rel_tol=TP_REL, abs_tol=1e-15) for i in a["tp"])):
                    d = ("theta_p", -1, sorted(set(a["tp"].items()) ^ set(b["tp"].items()))[:2], None)
                if d is not None:
                    report.append((mode, k, seed, d))
    return report, n


def arithmetic_pairs(mod, n=3000, seed=17):
    """(c-1): engine pure functions vs cost_rule_sim._Cost on the same random state (a stand-in `eng` object)."""
    bad = []
    rng = random.Random(seed)
    cfg0 = C.make(mod, pb=True, gate=True, cost=True, max_parked=1)
    for i in range(n):
        chunk = rng.choice([8192, 2048, 64])
        cfg = cfg0
        now = rng.uniform(50, 100)
        mk = lambda rid, L, pre, out=0, arr=None, ft=None: SimpleNamespace(  # noqa: E731
            request_id=rid, input_len=L, prefilled=pre, out=out, send_s=(now - rng.uniform(0, 20) if arr is None else arr),
            deadline_s=None, first_gpu_s=ft, state="waiting")
        running = [mk(f"r{j}", rng.choice([100, 5000, 40000]), 0, out=rng.randrange(1, 300)) for j in range(rng.randrange(0, 10))]
        for r in running:
            r.first_gpu_s = now - r.out * cfg.tpot + rng.uniform(-0.3, 0.3)
        waiting = [mk(f"w{j}", rng.choice([20, 900, 5000, 9000, 30000]), 0) for j in range(rng.randrange(0, 8))]
        ch = mk("ch", rng.choice([9000, 30000, 70000]), 0) if rng.random() < 0.7 else None
        if ch is not None:
            ch.prefilled = rng.randrange(0, ch.input_len // chunk + 1) * chunk if ch.input_len > chunk else 0
            ch.prefilled = min(ch.prefilled, ch.input_len - 1)
        paused = [mk("pk", 40000, rng.randrange(1, 40000 // chunk) * chunk)] if rng.random() < 0.4 else []
        for r in waiting + paused + ([ch] if ch else []):
            r.deadline_s = r.send_s + cfg.ttft_slo(r.input_len)
        pol = CR.CostPause(cfg.b1, cfg.b2, cfg.tpot, False, cfg.tau)
        pol.c0, pol.th_log, pol.pc, pol.err, pol.k_park, pol.no_pb = cfg.c0, [], {"a0_s": cfg.a0, "a1_s_per_req": cfg.a1, "a2_s_per_tok": cfg.a2}, cfg.cost_margin, 1, False
        vf = V.make_view_factory(2000, cfg.c0)
        pol.eng = SimpleNamespace(_running_now=running, _waiting_now=waiting, _chunked_now=ch, paused_p=paused, view_fn=vf)
        lost = set()
        with mock.patch.object(E, "CHUNK", chunk):
            ref_B = pol.block(now)
            ref_joins, ref_jctx = pol.joins, pol.jctx
            ref_s = pol.step()
            pol.gate_prefill([vf(r, now) for r in running], now)
            ref_tg = pol.theta_g
            lost = set(pol.__dict__.get("_lost", set()))
            ref_tp = None
            if ch is not None:
                pol.preempt_prefill(vf(ch, now), [vf(r, now) for r in waiting], now)
                ref_tp = pol.theta_p
        # engine pure functions on the same state (views through the engine's own slack / order)
        to_v = lambda r: mod.View(rid=r.request_id, arrival=r.send_s, input_len=r.input_len, prefilled=r.prefilled,  # noqa: E731
                                  generated=r.out, deadline=(r.deadline_s if r.deadline_s is not None else math.inf),
                                  first_token=(None if r.first_gpu_s is None else r.first_gpu_s))
        cands = [to_v(r) for r in waiting + paused]
        by = {r.request_id: (r.request_id, r.input_len, r.prefilled) for r in waiting + paused}
        ordered = [by[x] for x in mod.order(cfg, cands, now)]
        chq = None if ch is None else (ch.request_id, ch.input_len, ch.prefilled)
        prid = paused[0].request_id if paused else None
        s = mod.cost_step(cfg, [(r.input_len, r.out) for r in running])
        B, joins, jctx = mod.cost_block(cfg, chq, ordered, prid, cfg.pb and len(paused) < cfg.max_parked, chunk)
        tg = mod.cost_theta_g(cfg, B, s, joins, jctx)
        got = (s, B, joins, jctx, tg)
        want = (ref_s, ref_B, ref_joins, ref_jctx, ref_tg)
        if got != want:
            bad.append(("gate", i, got, want))
            continue
        if ch is not None:
            sl = [x for r in running if r.request_id not in lost for x in [pol.slack(vf(r, now), now)] if x >= 0]
            B_j, _, _ = mod.cost_block(cfg, None, ordered, prid, cfg.pb and len(paused) + 1 < cfg.max_parked, chunk)
            tp, _, _ = mod.cost_theta_p(cfg, ch.input_len, ch.prefilled, chunk, s, B_j, (min(sl) if sl else None))
            if tp != ref_tp:
                bad.append(("pause", i, tp, ref_tp))
    return bad


# ----------------------------------------------------------------------------------------------- (d) mutations
def _swap_gate_and_pause(src):
    a = "        if self.cfg.gate and running:\n"
    b = "        if self.cfg.pb and s.chunked_req is not None and waiting:\n"
    c = "        if self.parked is not None and s.chunked_req is None and (s.running_batch.batch_is_full or not waiting):\n"
    assert src.count(a) == 1 and src.count(b) == 1 and src.count(c) == 1
    i, j, k = src.index(a), src.index(b), src.index(c)
    return src[:i] + src[j:k] + src[i:j] + src[k:]


_RUN1 = "sval, n, ctx = self._cost_running(running)"
MUTATIONS = {  # name -> list of (anchor, replacement, expected count) or a callable on the source
    # design sec 4 (d)
    "margin_ignored": [("cfg.cost_margin * (", "1.0 * (", 2)],
    "one_chunk_without_pause": [("if can_pause or (rid == parked_rid and cfg.pb):", "if True:", 1)],
    "parked_exception_removed": [("if can_pause or (rid == parked_rid and cfg.pb):", "if can_pause:", 1)],
    "join_terms_removed": [("(B + s + cfg.a1 * joins + cfg.a2 * jctx)", "(B + s)", 1)],
    "skip_takes_no_place": [("can_j = cfg.pb and ((1 if p is not None else 0) + 1) < cfg.max_parked",
                             "can_j = cfg.pb and (1 if p is not None else 0) < cfg.max_parked", 1)],
    "ctx_input_only": [("        ctx += L + g\n    return cfg.a0", "        ctx += L\n    return cfg.a0", 1)],
    "W_keeps_lost": [("            if v.rid in self.lost:\n                continue\n            x = slack", "            x = slack", 1)],
    "B_i_whole_remainder": [("    left = min(chunk, input_len - prefilled)\n", "    left = input_len - prefilled\n", 1)],
    "urgent_park_first": _swap_gate_and_pause,
    "new_counters_when_off": [("        if cfg.cost_any:                   # new counters", "        if True:                   # new counters", 1)],
    # glue (audit r1 B-5)
    "prefix_before_update": [("(ch.rid, len(ch.origin_input_ids), self._prefilled(ch))",
                              "(ch.rid, len(ch.origin_input_ids), max(0, self._prefilled(ch) - ch.extend_input_len))", 1),
                             ("cost_theta_p(cfg, len(ch.origin_input_ids), self._prefilled(ch), chunk",
                              "cost_theta_p(cfg, len(ch.origin_input_ids), max(0, self._prefilled(ch) - ch.extend_input_len), chunk", 1)],
    "running_includes_chunked": [(_RUN1, "sval, n, ctx = self._cost_running(list(running) + ([s.chunked_req] if s.chunked_req is not None else []))", 2)],
    "joined_ctx_missing": [(_RUN1, "sval, n, ctx = self._cost_running([r for r in running if len(r.output_ids) > 1])", 2)],
    # B-3
    "first_seen_side_effect": [("            v = self._peek_view(r)\n", "            v = self.view(r)\n", 1),
                               ("            v = self._peek_view(p, self._prefilled(p))\n", "            v = self.view(p, self._prefilled(p))\n", 1)],
}


def mutant_source(name):
    src = T.MOD_PY.read_text()
    m = MUTATIONS[name]
    if callable(m):
        return m(src)
    for a, b, cnt in m:
        assert src.count(a) == cnt, (name, a[:60], src.count(a), cnt)
        src = src.replace(a, b)
    return src


def load_mutant(name):
    d = tempfile.mkdtemp(prefix="cg_mut_")
    p = Path(d) / f"preempt_pb_cgmut_{name}.py"
    p.write_text(mutant_source(name))
    spec = importlib.util.spec_from_file_location(f"preempt_pb_cgmut_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, p


def _n(fn):
    try:
        r = fn()
    except Exception as ex:  # noqa: BLE001
        return f"crash {type(ex).__name__}"
    if isinstance(r, tuple):
        r = r[0]
    if isinstance(r, dict):
        return sum(r.values())
    return len(r)


def mutant_report(name):
    mod, path = load_mutant(name)
    return {
        "a_pin": _n(lambda: PIN.mutant_report(mod)),
        "a_flag_off": _n(lambda: C.flag_off_problems(mod)),
        "a_costlog_identity": _n(lambda: C.costlog_identity_problems(mod, seeds=range(30))),
        "b_units": _n(lambda: C.unit_problems(mod, n=200)),
        "b_boot": _n(lambda: C.boot_problems(mod)),
        "b_symmetry": _n(lambda: C.symmetry_problems(mod, n=150)),
        "b_output_length": _n(lambda: C.output_length_problems(path)),
        "c1_arith": _n(lambda: arithmetic_pairs(mod, n=800)),
        "c2_parity": _n(lambda: cost_parity(mod, step=3, s5=34)),
    }


def caught(rep):
    return {k: v for k, v in rep.items() if v != 0}


# ----------------------------------------------------------------------------------------------- tests
@unittest.skipUnless(HAVE, WHY)
class TestChunkSwapSubstrate(unittest.TestCase):
    """(c-0): constant-arm K = 0 / 1 parity of test_kpark_sim.py still holds while ps_engine.CHUNK is swapped to the world chunk."""

    def test_swap_keeps_parity(self):
        report = []
        for mode in TK.MODES:
            for k in (0, 1):
                for seed, (p, reqs) in traces(step=3, s5=34):
                    a = TK.run_engine(mode, k, p, reqs)
                    with mock.patch.object(E, "CHUNK", p["chunk"]):
                        b = TK.run_sim(mode, k, p, reqs)
                    d = TK.first_divergence(a, b)
                    if d is not None:
                        report.append((mode, k, seed, d[0]))
        self.assertEqual(report, [])
        self.assertEqual(E.CHUNK, 8192)                      # restored


@unittest.skipUnless(HAVE, WHY)
class TestCostParity(unittest.TestCase):
    def test_arithmetic_pairs(self):
        self.assertEqual(arithmetic_pairs(T.pp), [])

    def test_trajectory_parity(self):
        report, n = cost_parity(T.pp)
        if report or TK.VERBOSE:
            for r in report[:6]:
                print("\n", r)
            print("\ncounts", n)
        self.assertEqual(report, [])
        self.assertGreater(n["park"], 50)                    # not vacuous
        self.assertGreater(n["tp"], 200)
        self.assertGreater(n["tg"], 2000)
        self.assertEqual(E.CHUNK, 8192)

    def test_formula_changes_decisions(self):
        """the formula arms are not the constant arms in disguise: FN differs from N6 (theta_g 0.1) on some traces."""
        diff = 0
        for seed, (p, reqs) in traces(step=3, s5=0):
            a = run_engine_cost(T.pp, "FN", 1, p, reqs)
            b = TK.run_engine("N6", 1, p, reqs)
            diff += a["trace"] != b["trace"]
        self.assertGreater(diff, 5)


@unittest.skipUnless(HAVE, WHY)
class TestCostMutations(unittest.TestCase):
    def test_anchors(self):
        for name in MUTATIONS:
            mutant_source(name)                               # asserts every anchor count


def _mk(name):
    def t(self):
        rep = mutant_report(name)
        if TK.VERBOSE:
            print(f"\n{name}: {rep}")
        self.assertTrue(caught(rep), f"mutation {name} not caught: {rep}")
    t.__name__ = f"test_mutation_{name}"
    return t


for _name in MUTATIONS:
    setattr(TestCostMutations, f"test_mutation_{_name}", _mk(_name))


if __name__ == "__main__":
    if "--mutation-table" in sys.argv:
        import json
        print(json.dumps({n: mutant_report(n) for n in MUTATIONS}, indent=1))
    else:
        unittest.main()
