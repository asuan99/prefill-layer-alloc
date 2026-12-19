"""CPU tests of the cost-formula output protection in src/multiplex/preempt_pb.py (PDMUX_PREEMPT_COST / _COST_LOG / _ITER_SYNC;
DESIGN_costgate_engine_2026-12-18.html rev1 sec 4 (a)(b), audit r1 B-1..B-4, confound 15).

CPU only.  Nothing here is a performance claim or a GPU correctness gate.  Passing means the engine functions compute the sealed
rule's formulas (COST_RULE_RULES_2026-12-17.html sec 2) as this file re-derives them (caveat C1: two implementations of one rule
document), and that the flags-off module records exactly what the pre-cost module recorded.

  (a) flags off: the pin-mutation anchors are present once each; counter / echo / event keys are the pre-cost ones;
      COST_LOG=1 leaves the fake-world trajectory (batches, pinned events, counters, dwell) unchanged, also with
      scheduler_recv_time = 0 (B-3: the formula path must not create _first_seen entries or cache deadlines).
  (b) formula units: the four B branches by hand, joins / jctx, skip (parked place), W = 0 / max(0, .), lost and negative
      slack excluded, s_max boot check, boot refusals (B-1 and the design's), echo / counters absent when off, ITER_SYNC,
      lost events, random states against an in-test re-derivation through the controller hook (glue included).
  B-2 symmetry: for one state, N6+COST_LOG and FN record the same formula fields at the same iterations, Pd+COST_LOG and FP1
      the same, N3+COST_LOG records no cost event but counts the same eligible iterations.
  confound 15: the new functions read no output length (AST + a request whose max_new_tokens raises).

Every check is a function of the module object so that results/preempt_sim/test_costgate_parity.py can run it on mutants (d).
"""
from __future__ import annotations

import ast
import dataclasses
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_preempt_pb as T  # noqa: E402

pp = T.pp
DECODE = {"a0_s": 0.02, "a1_s_per_req": 5e-4, "a2_s_per_tok": 1e-6}     # fake-world scale (decode step 0.02 s), s_max < tpot
DECODE_J2 = {"a0_s": 0.012788982303470656, "a1_s_per_req": 0.00032065472445135586, "a2_s_per_tok": 1.1435259811222627e-08}  # job2
MARGIN = 1.1
ORIG_C_KEYS = {"park_urgent", "park_decode", "resume_trivial", "resume_yield", "resume_parked", "resume_forced", "refuse_k",
               "refuse_infeasible", "gated_iters", "hold_iters", "max_parked", "aborted_parked", "iters", "host_s"}
ORIG_ECHO_KEYS = {"mode", "pb", "gate", "theta_p", "tau", "max_parked", "theta_g", "b1", "b2", "c0", "tpot", "slo_k",
                  "slo_t_min", "floor_points", "config_path"}
NEW_EVS = ("cost", "lost", "iter_sync", "iter_comp")


def cfg_path(decode=DECODE_J2, margin=MARGIN, **over):
    d = tempfile.mkdtemp()
    extra = {}
    if decode is not None:
        extra["decode_model"] = dict(decode)
    if margin is not None:
        extra["cost_margin"] = margin
    extra.update(over)
    return T.write_cfg(d, **extra)


def make(mod, pb=False, gate=False, cost=False, cost_log=False, iter_sync=False, path=None, **kw):
    env = {"PDMUX_PREEMPT_CONFIG": path or cfg_path()}
    for name, on in (("PB", pb), ("GATE", gate), ("COST", cost), ("COST_LOG", cost_log), ("ITER_SYNC", iter_sync)):
        if on:
            env["PDMUX_PREEMPT_" + name] = "1"
    for k, v in kw.items():
        env["PDMUX_PREEMPT_" + k.upper()] = str(v)
    return mod.PreemptConfig.from_env(env)


ARMS = {  # name -> make() kwargs.  N3 = order only; N6 / P = constant arms; FN / FP1 = formula arms
    "N3": dict(pb=True, max_parked=0), "N6": dict(gate=True), "P": dict(pb=True, gate=True, max_parked=1),
    "FN": dict(gate=True, cost=True), "FP1": dict(pb=True, gate=True, cost=True, max_parked=1)}


# ----------------------------------------------------------------------------------------------- fake requests / scheduler
def freq(rid, L, out=0, pre=0, recv=1.0, ft=0.0, max_new=100, chunk=None):
    r = SimpleNamespace(rid=rid, origin_input_ids=range(L), output_ids=[0] * out, prefix_indices=range(pre),
                        extend_input_len=(min(chunk, pre) if chunk else 0),
                        time_stats=SimpleNamespace(scheduler_recv_time=recv, prefill_finished_time=ft),
                        sampling_params=SimpleNamespace(max_new_tokens=max_new, custom_params=None), req_pool_idx=None,
                        mamba_pool_idx=None)
    r.finished = lambda: False
    return r


def fsched(running, waiting, chunked, chunk, cap=58, mtt=1_702_371, full=False):
    return SimpleNamespace(running_batch=SimpleNamespace(reqs=list(running), batch_is_full=full), waiting_queue=list(waiting),
                           chunked_req=chunked, chunked_prefill_size=chunk, max_running_requests=cap, max_total_num_tokens=mtt,
                           server_args=SimpleNamespace(enable_pdmux=False, schedule_policy="fcfs"),
                           get_num_allocatable_reqs=lambda n: cap - n)


def rand_state(rng, cfg, now, k_parked=True):
    """running (g >= 1, slack around 0), waiting, optional chunked and parked; chunk sizes as served (8192) or small."""
    chunk = rng.choice([8192, 8192, 2048, 512])
    running = []
    for i in range(rng.randrange(0, 12)):
        g = rng.randrange(1, 400)
        L = rng.choice([200, 1500, 9000, 40000])
        ft = now - g * cfg.tpot + rng.uniform(-0.4, 0.4)
        running.append(freq(f"run{i}", L, out=g, pre=L, recv=ft - 1.0, ft=ft))
    waiting = [freq(f"w{i}", rng.choice([30, 900, 5000, 9000, 20000, 70000]), recv=now - rng.uniform(0, 25))
               for i in range(rng.randrange(0, 9))]
    chunked = None
    if rng.random() < 0.6:
        L = rng.choice([9000, 30000, 70000, 120000])
        pre = rng.randrange(0, L // chunk) * chunk if L > chunk else 0
        chunked = freq("ch", L, pre=pre, recv=now - rng.uniform(0, 10), chunk=chunk)
    parked = None
    if k_parked and rng.random() < 0.35:
        L = rng.choice([20000, 60000])
        parked = freq("pk", L, pre=rng.randrange(1, L // chunk) * chunk, recv=now - rng.uniform(0, 10), chunk=chunk)
    return chunk, running, waiting, chunked, parked


def one_hook(mod, cfg, state, now):
    """A fresh controller, one hook-1 call at `now`.  -> (events, controller, scheduler)."""
    chunk, running, waiting, chunked, parked = state
    ev = []
    ctl = mod.PreemptController(cfg, clock=lambda: now, sink=ev.append, wall=lambda: 0.0)
    ctl.sync = lambda: 123.0
    if parked is not None:
        ctl.parked = parked
    s = fsched(running, waiting, chunked, chunk)
    ctl.before_admission(s)
    return ev, ctl, s


# ----------------------------------------------------------------------------------------------- in-test re-derivation (rule sec 2)
def _view(cfg, r, prefilled=0):
    g = len(r.output_ids)
    ft = r.time_stats.prefill_finished_time
    return pp.View(rid=r.rid, arrival=r.time_stats.scheduler_recv_time, input_len=len(r.origin_input_ids), prefilled=prefilled,
                   generated=g, deadline=r.time_stats.scheduler_recv_time + cfg.ttft_slo(len(r.origin_input_ids)),
                   first_token=(ft if g > 0 and ft > 0 else None))


def ref_B(F, seq, parked_rid, pb, can_pause, chunk):
    """seq = [(rid, L, prefilled)].  Rule sec 2: subtract each remaining prompt from the chunk budget; at the first one that
    does not fit: one chunk if pausing is possible or it is the parked request (PB), else the whole remainder."""
    room, B, joins, jctx = chunk, 0.0, 0, 0
    for rid, L, o in seq:
        left = L - o
        if left > room:
            n = room if (can_pause or (pb and rid == parked_rid)) else left
            return B + F(o + n) - F(o), joins, jctx
        B += F(o + left) - F(o)
        room -= left
        joins += 1
        jctx += L
        if room <= 0:
            break
    return B, joins, jctx


def ref_expect(cfg, state, now):
    chunk, running, waiting, chunked, parked = state
    a0, a1, a2, m = cfg.a0, cfg.a1, cfg.a2, cfg.cost_margin
    s = a0 + a1 * len(running) + a2 * sum(len(r.origin_input_ids) + len(r.output_ids) for r in running)
    cands = [_view(cfg, r) for r in waiting] + ([_view(cfg, parked, len(parked.prefix_indices))] if parked else [])
    by = {v.rid: (v.rid, v.input_len, v.prefilled) for v in cands}
    seq_w = [by[i] for i in pp.order(cfg, cands, now)]
    chq = [(chunked.rid, len(chunked.origin_input_ids), len(chunked.prefix_indices))] if chunked else []
    prid = parked.rid if parked else None
    n_parked = 1 if parked else 0
    can_pause = cfg.pb and n_parked < cfg.max_parked
    B, joins, jctx = ref_B(cfg.F, chq + seq_w, prid, cfg.pb, can_pause, chunk)
    tg = m * (B + s + a1 * joins + a2 * jctx)
    rv = [_view(cfg, r) for r in running]
    lost = {v.rid for v in rv if pp.slack(cfg, v, now) < 0}
    th = tg if cfg.cost else cfg.theta_g
    gate = any(0 <= pp.slack(cfg, v, now) < th and v.rid not in lost for v in rv) if running else None
    good = [pp.slack(cfg, v, now) for v in rv if v.rid not in lost and pp.slack(cfg, v, now) >= 0]
    ms = min(good) if good else None
    out = {"s": s, "B": B, "joins": joins, "jctx": jctx, "theta_g": tg, "gate": gate, "min_slack": ms,
           "n_running": len(running), "ctx": sum(len(r.origin_input_ids) + len(r.output_ids) for r in running)}
    reach_pb = cfg.pb and chunked is not None and waiting and not (cfg.gate and running and gate) and cfg.max_parked >= 1
    if reach_pb:
        B_j, _, _ = ref_B(cfg.F, seq_w, prid, cfg.pb, cfg.pb and n_parked + 1 < cfg.max_parked, chunk)
        Lc, oc = len(chunked.origin_input_ids), len(chunked.prefix_indices)
        B_i = cfg.F(oc + min(chunk, Lc - oc)) - cfg.F(oc)
        W = 0.0 if ms is None else s * max(0.0, B_j + s - ms) / (cfg.tpot - s)
        out["pb"] = {"B_i": B_i, "B_j": B_j, "W": W, "theta_p": m * (B_i + W)}
    return out


def _close(a, b):
    if a is None or b is None or isinstance(a, bool) or isinstance(b, bool):
        return a == b
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)


# ----------------------------------------------------------------------------------------------- checks (module -> problems)
def unit_problems(mod, n=400, seed=5):
    """(b): hand cases + random states through the controller hook against ref_expect."""
    probs = []
    base = make(mod, gate=True, cost=True)
    unit = dataclasses.replace(base, b1=1.0, b2=0.0, a0=0.0, a1=0.0, a2=0.0, cost_margin=1.0)
    F = unit.F
    # four B branches, F(x) = x, chunk 10
    cases = [
        ("all fit", (("c", 10, 7), [("a", 4, 0), ("b", 2, 0)], None, False), (9.0, 3, 16)),
        ("pause possible -> one chunk", (("c", 40, 15), [], None, True), (10.0, 0, 0)),
        ("no pause -> whole remainder", (("c", 40, 15), [], None, False), (25.0, 0, 0)),
        ("parked first overflow -> one chunk", (None, [("p", 50, 20)], "p", False), (10.0, 0, 0)),
        ("join then overflow (no pause)", (("c", 10, 6), [("a", 30, 0)], None, False), (34.0, 1, 10)),
        ("join then overflow (pause)", (("c", 10, 6), [("a", 30, 0)], None, True), (10.0, 1, 10)),
        ("budget exactly used", (None, [("a", 6, 0), ("b", 4, 0), ("z", 99, 0)], None, False), (10.0, 2, 10)),
    ]
    for name, (chq, seq, prid, cp), want in cases:
        cfgp = dataclasses.replace(unit, pb=True) if prid else unit
        got = mod.cost_block(cfgp, chq, seq, prid, cp, 10)
        if tuple(got) != want:
            probs.append(("B case", name, got, want))
        if got != ref_B(F, ([chq] if chq else []) + seq, prid, cfgp.pb, cp, 10):
            probs.append(("B case vs ref", name))
    # parked exception needs PB (rule: "if it is the parked request (resuming frees its place)")
    if mod.cost_block(unit, None, [("p", 50, 20)], "p", False, 10)[0] != 30.0:
        probs.append(("parked exception without PB",))
    # s / theta_g / theta_p by hand
    c2 = dataclasses.replace(base, a0=0.01, a1=0.001, a2=1e-6, cost_margin=1.1)
    if not _close(mod.cost_step(c2, [(100, 5), (200, 0)]), 0.01 + 0.001 * 2 + 1e-6 * 305):
        probs.append(("cost_step",))
    if not _close(mod.cost_theta_g(c2, 0.5, 0.02, 3, 1000), 1.1 * (0.5 + 0.02 + 0.003 + 0.001)):
        probs.append(("theta_g",))
    tp, Bi, W = mod.cost_theta_p(c2, 30000, 8192, 8192, 0.02, 0.3, None)
    if W != 0.0 or not _close(tp, 1.1 * Bi) or not _close(Bi, c2.F(16384) - c2.F(8192)):
        probs.append(("theta_p W=0", tp, Bi, W))
    tp, Bi, W = mod.cost_theta_p(c2, 10000, 8192, 8192, 0.02, 0.3, 0.05)
    if not _close(Bi, c2.F(10000) - c2.F(8192)) or not _close(W, 0.02 * max(0.0, 0.3 + 0.02 - 0.05) / (c2.tpot - 0.02)):
        probs.append(("theta_p W", Bi, W))
    tp, Bi, W = mod.cost_theta_p(c2, 10000, 8192, 8192, 0.02, 0.01, 5.0)
    if W != 0.0:
        probs.append(("W max(0, .)", W))
    try:
        mod.cost_theta_p(dataclasses.replace(c2, a0=1.0), 10000, 0, 8192, c2.tpot + 0.01, 0.1, 0.05)
        probs.append(("tpot - s <= 0 not refused",))
    except RuntimeError:
        pass
    # lost is history: a request once late stays out of the min decode slack even when its slack is positive again
    cfg = make(mod, pb=True, gate=True, cost=True, max_parked=1)
    now = 50.0
    r1 = freq("r1", 100, out=10, pre=100, recv=1.0, ft=now - 10 * cfg.tpot + 0.05)
    r2 = freq("r2", 100, out=10, pre=100, recv=1.0, ft=now - 10 * cfg.tpot + 0.3)
    ev = []
    ctl = mod.PreemptController(cfg, clock=lambda: now, sink=ev.append, wall=lambda: 0.0)
    ctl.lost.add("r1")
    ctl.before_admission(fsched([r1, r2], [freq("w", 900, recv=now - 1)], freq("ch", 9000, pre=512, recv=now - 2, chunk=512), 512))
    rec = [e for e in ev if e["ev"] == "cost"]
    if not rec or "pb" not in rec[0] or not _close(rec[0]["min_slack"], 0.3):
        probs.append(("lost excluded from min slack", rec[0].get("min_slack") if rec else None))
    # random states through the controller (glue: views, order, ctx, can_pause, lost, min slack, record fields)
    rng = random.Random(seed)
    for i in range(n):
        arm = ("FN", "FP1", "N6", "P")[i % 4]
        kw = dict(ARMS[arm])
        if arm in ("N6", "P"):
            kw["cost_log"] = True
        cfg = make(mod, **kw)
        now = rng.uniform(100, 200)
        st = rand_state(rng, cfg, now)
        if not cfg.pb:
            st = st[:4] + (None,)
        ev, ctl, _ = one_hook(mod, cfg, st, now)
        recs = [e for e in ev if e["ev"] == "cost"]
        exp = ref_expect(cfg, st, now)
        chunk, running, waiting, chunked, parked = st
        eligible = bool(waiting) or chunked is not None or parked is not None
        want_rec = eligible and (bool(running) or "pb" in exp)
        if len(recs) != (1 if want_rec else 0):
            probs.append(("record count", arm, i, len(recs), want_rec))
            continue
        if not recs:
            continue
        r = recs[0]
        keys = ("s", "n_running", "ctx") + (("B", "joins", "jctx", "theta_g", "gate", "min_slack") if running else ())
        for k in keys:
            if not _close(r.get(k), exp[k]):
                probs.append(("field", arm, i, k, r.get(k), exp[k]))
        if ("pb" in r) != ("pb" in exp):
            probs.append(("pb presence", arm, i, "pb" in r, "pb" in exp))
        elif "pb" in exp:
            for k in ("B_i", "B_j", "W", "theta_p"):
                if not _close(r["pb"][k], exp["pb"][k]):
                    probs.append(("pb field", arm, i, k, r["pb"][k], exp["pb"][k]))
        if r["chunk_left"] != (None if chunked is None else len(chunked.origin_input_ids) - len(chunked.prefix_indices)):
            probs.append(("chunk_left", arm, i))
    return probs


def boot_problems(mod):
    """B-1 + design refusals + s_max check + echo."""
    probs = []
    p = cfg_path()
    bad_envs = {
        "COST alone": {"PDMUX_PREEMPT_COST": "1"}, "COST_LOG alone": {"PDMUX_PREEMPT_COST_LOG": "1"},
        "ITER_SYNC alone": {"PDMUX_PREEMPT_ITER_SYNC": "1"},
        "COST alone + config": {"PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_CONFIG": p},
        "COST + COST_LOG": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_COST_LOG": "1", "PDMUX_PREEMPT_CONFIG": p},
        "COST + THETA_G": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_THETA_G": "0.1", "PDMUX_PREEMPT_CONFIG": p},
        "COST + THETA_P": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_THETA_P": "4", "PDMUX_PREEMPT_CONFIG": p},
        "COST + PB only": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_CONFIG": p},
        "COST + PB + GATE + K0": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_MAX_PARKED": "0", "PDMUX_PREEMPT_CONFIG": p},
        "COST no decode_model": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_CONFIG": cfg_path(decode=None)},
        "COST_LOG no margin": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST_LOG": "1", "PDMUX_PREEMPT_CONFIG": cfg_path(margin=None)},
        "margin 0": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_CONFIG": cfg_path(margin=0)},
        "COST=yes": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "yes", "PDMUX_PREEMPT_CONFIG": p},
    }
    for name, env in bad_envs.items():
        try:
            mod.PreemptConfig.from_env(env)
            probs.append(("accepted", name))
        except (ValueError, KeyError):
            pass
        except Exception as ex:  # noqa: BLE001
            probs.append(("wrong error", name, repr(ex)))
    try:
        mod.maybe_create_preempt_controller(SimpleNamespace(), env={"PDMUX_PREEMPT_COST": "1"})
        probs.append(("maybe_create accepted COST alone",))
    except ValueError:
        pass
    # legal arms
    for name, kw in ARMS.items():
        try:
            make(mod, **kw)
        except Exception as ex:  # noqa: BLE001
            probs.append(("refused legal arm", name, repr(ex)))
    # s_max >= tpot refused at first use; ok config echoes chunk / tpot / s_max
    cfg = make(mod, gate=True, cost=True, path=cfg_path(decode={"a0_s": 0.02, "a1_s_per_req": 1e-3, "a2_s_per_tok": 1e-7}))
    try:
        mod.PreemptController(cfg, clock=lambda: 0.0).validate(fsched([], [], None, 8192, cap=58, mtt=1_702_371))
        probs.append(("s_max >= tpot accepted",))       # 0.02 + 0.058 + 0.17 > 0.069
    except RuntimeError:
        pass
    ev = []
    cfg = make(mod, gate=True, cost=True)
    mod.PreemptController(cfg, clock=lambda: 0.0, sink=ev.append).validate(fsched([], [], None, 8192, cap=8, mtt=20000))
    c = ev[0]["config"].get("cost", {}) if ev else {}
    want = {"use": "cost", "margin": MARGIN, "chunk": 8192, "tpot": cfg.tpot, "max_running_requests": 8, "max_total_num_tokens": 20000}
    if any(c.get(k) != v for k, v in want.items()) or not _close(c.get("s_max"), cfg.a0 + cfg.a1 * 8 + cfg.a2 * 20000):
        probs.append(("boot echo", c))
    try:
        mod.PreemptController(make(mod, gate=True, cost=True), clock=lambda: 0.0).validate(
            SimpleNamespace(**{**fsched([], [], None, 8192).__dict__, "max_total_num_tokens": None}))
        probs.append(("missing max_total_num_tokens accepted",))
    except RuntimeError:
        pass
    ctl = mod.PreemptController(make(mod, gate=True, iter_sync=True), clock=lambda: 0.0)
    try:
        ctl.validate(fsched([], [], None, 8192))
        probs.append(("ITER_SYNC without sync function accepted",))
    except RuntimeError:
        pass
    return probs


def flag_off_problems(mod):
    """(a) the flags-off controller: counter / echo / event keys as before, no new event, no new attribute in records."""
    probs = []
    for kw in (dict(pb=True), dict(gate=True), dict(pb=True, gate=True), dict(pb=True, max_parked=0)):
        cfg = make(mod, path=cfg_path(), **kw)            # config carries decode_model / cost_margin: must be ignored
        if cfg.cost_any:
            probs.append(("flag on", kw))
        ctl = mod.PreemptController(cfg, clock=lambda: 0.0)
        if set(ctl.c) != ORIG_C_KEYS:
            probs.append(("counter keys", kw, sorted(set(ctl.c) ^ ORIG_C_KEYS)))
        if set(cfg.echo()) != ORIG_ECHO_KEYS:
            probs.append(("echo keys", kw, sorted(set(cfg.echo()) ^ ORIG_ECHO_KEYS)))
        rng = random.Random(9)
        for _ in range(30):
            now = rng.uniform(100, 200)
            ev, _, _ = one_hook(mod, cfg, rand_state(rng, cfg, now), now)
            for e in ev:
                if e["ev"] in NEW_EVS or set(e.get("c", {})) - ORIG_C_KEYS or (e["ev"] == "resume" and "chunk_tokens" in e):
                    probs.append(("new record with flags off", kw, e["ev"]))
                    break
    return probs


def anchor_problems(mod_src):
    import test_preempt_pb_pin as PIN
    return [(n, mod_src.count(a)) for n, (a, _) in PIN.MUTATIONS.items() if mod_src.count(a) != 1]


# ---- world trajectories: flags off vs COST_LOG=1 (and recv_time = 0)
class _ZeroTS:
    """time_stats whose scheduler_recv_time stays 0 (World.run writes it): every arrival goes through _first_seen (B-3)."""

    def __init__(self):
        self.prefill_finished_time = 0.0

    @property
    def scheduler_recv_time(self):
        return 0.0

    @scheduler_recv_time.setter
    def scheduler_recv_time(self, v):
        pass


def gen(seed):
    rng = random.Random(4100 + seed)
    p = {"cap": rng.choice([4, 6, 8]), "kv": rng.choice([1500, 4000, 20000]), "chunk": rng.choice([32, 64, 128])}
    reqs = []
    for i in range(rng.randrange(8, 26)):
        L = rng.choice([4, 20, 60, 150, 400, 900])
        m = rng.choice([1, 3, 10, 40, 120])
        if L + m >= p["kv"] - 8:
            m = max(1, p["kv"] - 9 - L)
        reqs.append((f"r{i}", rng.uniform(0, 3), L, m))
    return p, reqs


def world_run(mod, cfg, p, reqs, zero_recv=False, max_total=None):
    ev = []
    ctl = mod.PreemptController(cfg, sink=ev.append, wall=lambda: 0.0)
    ctl.sync = lambda: 0.0
    w = T.World(T.NS_P, controller=ctl, cap=p["cap"], kv=p["kv"], chunk=p["chunk"], max_prefill=p.get("max_prefill", 4096))
    w.s.max_total_num_tokens = max_total or p["kv"]
    arr = []
    for rid, a, L, m in reqs:
        r = w.req(rid, L, max_new=m)
        if zero_recv:
            r.time_stats = _ZeroTS()
        arr.append((a, r))
    err = None
    try:
        w.run(arr)
    except AssertionError as ex:
        err = str(ex)[:200]
    return w, ctl, ev, err


def _strip(ev):
    out = []
    for e in ev:
        if e["ev"] in NEW_EVS:
            continue
        e = {k: v for k, v in e.items() if k not in ("t", "wall", "chunk_tokens")}
        if e["ev"] == "boot":
            e["config"] = {k: v for k, v in e["config"].items() if k not in ("cost", "iter_sync", "config_path")}
        e["c"] = {k: v for k, v in e.get("c", {}).items() if k in ORIG_C_KEYS and k != "host_s"}
        out.append(e)
    return out


LOG_MODES = {"N6": dict(gate=True), "Pd": dict(pb=True, gate=True), "Pb": dict(pb=True), "N3": dict(pb=True, max_parked=0),
             "Pd0": dict(pb=True, gate=True, max_parked=0)}


def costlog_identity_problems(mod, seeds=range(60), zero_recv=(False, True), modes=LOG_MODES, iter_sync=False):
    """COST_LOG=1 (and optionally ITER_SYNC=1) must not change the trajectory of any constant arm."""
    probs, n_cost, n_park = [], 0, 0
    path = cfg_path(decode=DECODE)
    for name, kw in modes.items():
        for theta in ({}, {"theta_g": 0.5, "theta_p": 50.0, "tau": "inf"}):
            kw2 = dict(kw, **({k: v for k, v in theta.items() if not (k == "theta_g" and not kw.get("gate"))}))
            off = make(mod, path=path, **kw2)
            on = make(mod, path=path, cost_log=True, iter_sync=iter_sync, **kw2)
            for seed in seeds:
                p, reqs = gen(seed)
                for z in zero_recv:
                    a = world_run(mod, off, p, reqs, zero_recv=z)
                    b = world_run(mod, on, p, reqs, zero_recv=z)
                    n_cost += sum(1 for e in b[2] if e["ev"] == "cost")
                    n_park += b[1].c["park_urgent"] + b[1].c["park_decode"]
                    same = (a[0].log == b[0].log and a[0].done == b[0].done and a[3] == b[3]
                            and _strip(a[2]) == _strip(b[2]) and a[1].dwell_s == b[1].dwell_s
                            and {k: v for k, v in a[1].c.items() if k != "host_s"}
                            == {k: v for k, v in b[1].c.items() if k in ORIG_C_KEYS and k != "host_s"})
                    if not same:
                        probs.append((name, theta.get("theta_g"), seed, z))
    return probs, n_cost, n_park


def symmetry_problems(mod, n=300, seed=21):
    """B-2: same state -> constant arm with COST_LOG and formula arm record the same formula values; N3 records none."""
    probs, n_rec, n_pb = [], 0, 0
    rng = random.Random(seed)
    path = cfg_path()
    pairs = (("N6", "FN"), ("P", "FP1"))
    for i in range(n):
        now = rng.uniform(100, 200)
        cfgs = {a: make(mod, path=path, **(dict(ARMS[a], cost_log=True) if a in ("N3", "N6", "P") else ARMS[a])) for a in ARMS}
        st = rand_state(rng, cfgs["P"], now)
        res = {a: one_hook(mod, cfgs[a], st if cfgs[a].max_parked >= 1 and cfgs[a].pb else st[:4] + (None,), now) for a in cfgs}
        rec = {a: [e for e in res[a][0] if e["ev"] == "cost"] for a in res}
        if rec["N3"] or res["N3"][1].c["cost_events"]:
            probs.append(("N3 recorded", i))
        if res["N3"][1].c["cost_eligible"] != res["FN"][1].c["cost_events"]:
            probs.append(("N3 eligible != FN events", i, res["N3"][1].c["cost_eligible"], res["FN"][1].c["cost_events"]))
        for a, b in pairs:
            if len(rec[a]) != len(rec[b]):
                probs.append(("record presence", a, b, i, len(rec[a]), len(rec[b])))
                continue
            for x, y in zip(rec[a], rec[b]):
                n_rec += 1
                if set(x) - {"gate_f", "pb"} != set(y) - {"pb"}:
                    probs.append(("keys", a, b, i, sorted(set(x) ^ set(y))))
                for k in ("B", "s", "join_s", "joins", "jctx", "can_pause", "theta_g", "n_running", "ctx", "chunk_rid",
                          "chunk_left", "parked_rid", "min_slack"):
                    if x.get(k) != y.get(k):
                        probs.append(("value", a, b, i, k, x.get(k), y.get(k)))
                if "theta_g" in x and x.get("gate_f") != y.get("gate"):
                    probs.append(("gate_f != formula gate", a, b, i))
                if "pb" in x and "pb" in y:
                    n_pb += 1
                    for k in ("B_i", "B_j", "W", "theta_p"):
                        if x["pb"][k] != y["pb"][k]:
                            probs.append(("pb value", a, b, i, k))
                    if x["pb"].get("dec_f") != y["pb"]["dec"]:
                        probs.append(("dec_f != formula decision", a, b, i))
                elif ("pb" in x) != ("pb" in y) and x.get("gate") == y.get("gate"):
                    probs.append(("pb presence", a, b, i))
    return probs, n_rec, n_pb


NEW_FUNCS = ("cost_step", "cost_block", "cost_theta_g", "cost_theta_p")
NEW_METHODS = ("_peek_view", "_emit_light", "_cost_begin", "_cost_ordered", "_cost_running", "_cost_gate", "_cost_after_gate",
               "_min_slack", "_cost_pause", "_cost_after_pause", "_cost_flush", "_cost_validate")


def output_length_problems(mod_path):
    """confound 15: the new code never names max_new_tokens; sampling_params only in _slo_T (the SLO override)."""
    tree = ast.parse(Path(mod_path).read_text())
    probs, seen = [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in NEW_FUNCS + NEW_METHODS:
            seen.add(node.name)
            for n in ast.walk(node):
                name = n.attr if isinstance(n, ast.Attribute) else (n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None)
                if name in ("max_new_tokens", "sampling_params", "output_len", "max_new"):
                    probs.append((node.name, name))
    missing = set(NEW_FUNCS + NEW_METHODS) - seen
    if missing:
        probs.append(("functions not found", sorted(missing)))
    return probs


class _Boom:
    custom_params = None

    @property
    def max_new_tokens(self):
        raise AssertionError("output length read")


# ----------------------------------------------------------------------------------------------- tests
class TestCostUnits(unittest.TestCase):
    def test_units(self):
        self.assertEqual(unit_problems(pp), [])

    def test_boot(self):
        self.assertEqual(boot_problems(pp), [])

    def test_output_length_ast(self):
        self.assertEqual(output_length_problems(T.MOD_PY), [])

    def test_output_length_runtime(self):
        rng = random.Random(3)
        n = 0
        for i in range(200):
            cfg = make(pp, **ARMS[("FN", "FP1")[i % 2]])
            now = rng.uniform(100, 200)
            st = rand_state(rng, cfg, now)
            reqs = list(st[1]) + list(st[2]) + [x for x in st[3:] if x is not None]
            vals = []
            for mn in (1, 10 ** 6):
                for r in reqs:
                    r.sampling_params = SimpleNamespace(max_new_tokens=mn, custom_params=None)
                ev, _, _ = one_hook(pp, cfg, st, now)
                vals.append([e for e in ev if e["ev"] == "cost"])
            self.assertEqual(vals[0], vals[1])
            for r in reqs:
                r.sampling_params = _Boom()
            st2 = (st[0],) + st[1:]
            ev, _, _ = one_hook(pp, cfg, st2, now)              # raises if hook 1 reads an output length
            n += sum(1 for e in ev if e["ev"] == "cost")
        self.assertGreater(n, 50)

    def test_iter_sync_and_lost(self):
        cfg = make(pp, gate=True, cost=True, iter_sync=True)
        now = 50.0
        late = freq("late", 100, out=10, pre=100, recv=1.0, ft=now - 10 * cfg.tpot - 0.2)    # slack -0.2 -> lost
        ok = freq("ok", 100, out=10, pre=100, recv=1.0, ft=now - 10 * cfg.tpot + 0.01)
        ev, ctl, _ = one_hook(pp, cfg, (8192, [late, ok], [freq("w", 500, recv=now - 1)], None, None), now)
        kinds = [e["ev"] for e in ev]
        self.assertEqual(kinds.count("iter_sync"), 1)
        self.assertEqual(ctl.c["iter_sync_events"], 1)
        cost = [e for e in ev if e["ev"] == "cost"][0]
        self.assertEqual(cost["t_sync"], 123.0)
        lost = [e for e in ev if e["ev"] == "lost"]
        self.assertEqual([(e["rid"], e["g"]) for e in lost], [("late", 10)])
        self.assertAlmostEqual(lost[0]["slack"], -0.2, places=9)
        self.assertEqual(lost[0]["prev_theta_g"], None)
        self.assertAlmostEqual(cost["min_slack"], 0.01, places=9)
        self.assertNotIn("c", cost)                                         # B-4: compact record
        self.assertNotIn("wall", cost)

    def test_iter_comp_record(self):
        """ITER_SYNC: hook 6 records the batch composition (rid, extend, offset), forward_ct, running count, mixed flag;
        without ITER_SYNC hook 6 records nothing new (gate-PREREG audit r1 M-3)."""
        from types import SimpleNamespace as NS
        mk = lambda rid, ext, pre: NS(rid=rid, extend_input_len=ext, prefix_indices=[0] * pre, finished=lambda: False)  # noqa: E731
        for on in (True, False):
            cfg = make(pp, gate=True, cost=True, iter_sync=on)
            ev = []
            ctl = pp.PreemptController(cfg, clock=lambda: 5.0, sink=ev.append, wall=lambda: 0.0)
            ctl.sync = lambda: 1.0
            adder = NS(can_run_list=[mk("a", 8192, 16384), mk("b", 300, 0)], new_chunked_req=None)
            s = NS(forward_ct=77, running_batch=NS(reqs=[mk("d1", 1, 9), mk("d2", 1, 9)]), is_mixed_chunk=True, chunked_req=None)
            ctl.after_loop(adder, s)
            rec = [e for e in ev if e["ev"] == "iter_comp"]
            if not on:
                self.assertEqual(rec, [])
                self.assertEqual(ctl.c.get("iter_comp_events", 0), 0)
                continue
            self.assertEqual(len(rec), 1)
            r = rec[0]
            self.assertEqual(r["comp"], [["a", 8192, 16384], ["b", 300, 0]])
            self.assertEqual((r["forward_ct"], r["n_running"], r["mixed_chunk"], r["new_chunked_rid"]), (77, 2, True, None))
            self.assertEqual(ctl.c["iter_comp_events"], 1)

    def test_iter_comp_sees_d2_forced_resume(self):
        """re-audit r2 B-1: the composition record is written after hook 6's D2 forced resume, so the resumed request is in comp."""
        from types import SimpleNamespace as NS
        cfg = make(pp, pb=True, gate=True, cost=True, iter_sync=True, max_parked=1)
        ev = []
        ctl = pp.PreemptController(cfg, clock=lambda: 5.0, sink=ev.append, wall=lambda: 0.0)
        ctl.sync = lambda: 1.0
        parked = NS(rid="p", extend_input_len=None, prefix_indices=[0] * 8192, finished=lambda: False)
        ctl.parked = parked
        adder = NS(can_run_list=[], new_chunked_req=None)
        s = NS(forward_ct=3, running_batch=NS(reqs=[]), is_mixed_chunk=False, chunked_req=None)

        def fake_add(a, sch, forced):
            parked.extend_input_len = 4096
            a.can_run_list.append(parked)
            ctl.parked = None
            return "done"
        ctl._add_parked = fake_add
        ctl._unreserve = lambda a: None
        ctl.after_loop(adder, s)
        rec = [e for e in ev if e["ev"] == "iter_comp"]
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["comp"], [["p", 4096, 8192]])

    def test_validate_mixed_chunk_only_order_only(self):
        """harness audit r1 B-1 (no engine needed): validate() accepts --enable-mixed-chunk only for PB=1, MAX_PARKED=0, no GATE/COST/COST_LOG."""
        from types import SimpleNamespace as NS
        def sched():
            return NS(server_args=NS(enable_pdmux=False, schedule_policy="fcfs", mamba_scheduler_strategy="no_buffer"), tp_size=1, dp_size=1,
                      pp_size=1, enable_overlap=False, is_mixed_chunk=True, enable_dynamic_chunking=False, spec_algorithm=None,
                      enable_hierarchical_cache=False, enable_lora=False, enable_priority_scheduling=False, enable_priority_preemption=False,
                      dllm_config=None, enable_hisparse=False, disaggregation_mode=None, chunked_prefill_size=8192, _pdmux_test_retract=False,
                      max_running_requests=58, max_total_num_tokens=1702371)
        ok = pp.PreemptController(make(pp, pb=True, max_parked=0, iter_sync=True), clock=lambda: 0.0, sink=None)
        ok.sync = lambda: 0.0
        ok.validate(sched())
        self.assertTrue(ok._validated)
        for kw in (dict(pb=True, max_parked=1), dict(pb=True, gate=True), dict(gate=True), dict(pb=True, gate=True, max_parked=0),
                   dict(gate=True, cost=True), dict(pb=True, gate=True, cost=True, max_parked=1), dict(pb=True, max_parked=0, cost_log=True, gate=True),
                   dict(pb=True, max_parked=0, cost_log=True)):
            ctl = pp.PreemptController(make(pp, **kw), clock=lambda: 0.0, sink=None)
            ctl.sync = lambda: 0.0
            with self.assertRaises(RuntimeError, msg=str(kw)):
                ctl.validate(sched())
            s = sched(); s.is_mixed_chunk = False
            ctl2 = pp.PreemptController(make(pp, **kw), clock=lambda: 0.0, sink=None)
            ctl2.sync = lambda: 0.0
            ctl2.validate(s)                                              # the same mode without mixed chunk passes

    def test_quiet_counter(self):
        cfg = make(pp, gate=True, cost=True)
        now = 50.0
        run = freq("r", 100, out=10, pre=100, recv=1.0, ft=now - 10 * cfg.tpot + 1.0)
        ev, ctl, _ = one_hook(pp, cfg, (8192, [run], [], None, None), now)
        self.assertEqual([e["ev"] for e in ev if e["ev"] == "cost"], [])
        self.assertEqual((ctl.c["cost_evals"], ctl.c["cost_quiet"], ctl.c["cost_events"], ctl.c["cost_eligible"]), (1, 1, 0, 0))


class TestFlagsOff(unittest.TestCase):
    def test_anchors_present_once(self):
        self.assertEqual(anchor_problems(T.MOD_PY.read_text()), [])

    def test_keys(self):
        self.assertEqual(flag_off_problems(pp), [])


@unittest.skipUnless(T.HAVE_ENGINE, "no local SGLang tree / torch")
class TestCostLogTrajectory(unittest.TestCase):
    def test_costlog_same_trajectory(self):
        probs, n_cost, n_park = costlog_identity_problems(pp)
        self.assertEqual(probs, [])
        self.assertGreater(n_cost, 500)          # not vacuous: the log path ran
        self.assertGreater(n_park, 50)

    def test_iter_sync_same_trajectory(self):
        probs, _, _ = costlog_identity_problems(pp, seeds=range(20), zero_recv=(False,), iter_sync=True)
        self.assertEqual(probs, [])

    def test_symmetry(self):
        probs, n_rec, n_pb = symmetry_problems(pp)
        self.assertEqual(probs, [])
        self.assertGreater(n_rec, 200)
        self.assertGreater(n_pb, 20)

    def test_resume_chunk_tokens(self):
        cfg = make(pp, pb=True, cost_log=True, theta_p=50.0, tau="inf", path=cfg_path(decode=DECODE))
        n = 0
        for seed in range(40):
            p, reqs = gen(seed)
            _, _, ev, err = world_run(pp, cfg, p, reqs)
            self.assertIsNone(err)
            for e in ev:
                if e["ev"] == "resume":
                    self.assertIn("chunk_tokens", e)
                    if e["chunk_tokens"] is not None:
                        n += 1
                        self.assertGreater(e["chunk_tokens"], 0)
                        self.assertLessEqual(e["chunk_tokens"], p["chunk"])
        self.assertGreater(n, 10)


if __name__ == "__main__":
    unittest.main()
