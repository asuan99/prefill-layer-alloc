"""Behaviour pin of the Pb/N6 preemption engine module BEFORE the parking-slot expansion (K > 1) work.

CPU only.  Pins what src/multiplex/preempt_pb.py + src/patches/preempt_pb_scheduler.patch do TODAY, so that the K > 1 rewrite
can be checked to leave K = 1 and K = 0 unchanged (DESIGN_kpark_engine_2026-12-18.html sec 3 R1, R2, R5; prerequisite 3 of
CONTAM_CHECK_kpark_2026-12-18.md).  Nothing here is a performance claim, and nothing here is a GPU correctness gate.

  A. K = 1 pin       deterministic scenarios (park -> yield, trivial resume, parked resume, forced resume D2/D5, max_parked
                     refusal, seat refusal D1, KV reservation D4, N6 hold/gate, Pd decode park, abort of a parked request,
                     seat cap, random stress in Pb/N6/Pd) are replayed through the REAL scheduler admission code (the
                     test_preempt_pb.py world) and compared with fixtures/preempt_pb_pin_k1.json: every step's batch
                     composition and waiting order, completion order, counters, summary, dwell list, final KV / slot
                     state and the event records.  Time fields t / wall and the host-time counter host_s are not compared; the scheduler clock
                     of this world is deterministic, so slack and dwell values are compared exactly.
  B. K = 0 pin       PDMUX_PREEMPT_MAX_PARKED=0 with Pb / Pd: no park ever, and the refusal trajectory equals
                     fixtures/preempt_pb_pin_k0.json.
  C. Schema          event keys of park / resume / refuse / gate / abort_parked / boot and the counter keys are frozen; a key
                     may be ADDED (extra keys are ignored by A and B), not removed or renamed.  Value meanings (why, kind,
                     forced, position, park reason default "urgent", c.max_parked = largest number parked at once, 0 / 1 here)
                     are checked against the event stream itself.  Events with a new `ev` name are ignored by A / B.
  D. Mutations       each of the 9 mutations of the 2026-12-18 contamination check (scratch contam/mutate.py; 6 of them passed
                     all 33 tests of test_preempt_pb.py) is applied to a temporary COPY of the module and must make A / B / C
                     report a problem -- except held_always, which is EQUIVALENT at K <= 1 in the pre-K module (see
                     EQUIVALENT_AT_K_LE_1); for it the equivalence premise is tested instead.  The mutation anchors are
                     strings of the pre-K module; when the module is rewritten a missing anchor SKIPS that mutation (it does
                     not fail) -- the K > 1 work then needs its own mutations.

Fixtures were generated from preempt_pb.py sha256 7e864a26... (tag preemptsim-pre-kpark-head, b0a74faa); the generator source and
the SGLang files the world executes are recorded inside the fixture, but the test deliberately does NOT check those hashes: the
same test must pass after the engine is modified.  Regenerate ONLY on the pre-K source:
    python workspace/engine-port/tests/test_preempt_pb_pin.py --write-fixtures
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_preempt_pb as T  # noqa: E402  (fake engine world, config fixture, patched scheduler extraction)

FIX_DIR = HERE / "fixtures"
FIX_K1 = FIX_DIR / "preempt_pb_pin_k1.json"
FIX_K0 = FIX_DIR / "preempt_pb_pin_k0.json"
FIX_SCHEMA = 1

PINNED_EVS = ("boot", "park", "resume", "refuse", "gate", "abort_parked")
TIME_KEYS = ("t", "wall")
EVENT_KEYS = {
    "boot": {"ev", "t", "wall", "iter", "mode", "c", "config"},
    "park": {"ev", "t", "wall", "iter", "mode", "c", "rid", "reason", "slack_i", "slack_j", "urgent_rid", "prefilled",
             "input_len", "req_pool_idx", "mamba_pool_idx"},
    "resume": {"ev", "t", "wall", "iter", "mode", "c", "rid", "kind", "forced", "position", "dwell_s", "dwell_iters",
               "park_reason", "prefilled"},
    "refuse": {"ev", "t", "wall", "iter", "mode", "c", "rid", "why", "slack_i", "slack_j", "urgent_rid"},
    "gate": {"ev", "t", "wall", "iter", "mode", "c", "on", "n_running"},
    "abort_parked": {"ev", "t", "wall", "iter", "mode", "c", "rid"},
}
COUNTER_KEYS = {"park_urgent", "park_decode", "resume_trivial", "resume_yield", "resume_parked", "resume_forced", "refuse_k",
                "refuse_infeasible", "gated_iters", "hold_iters", "max_parked", "aborted_parked", "iters", "host_s"}
CONFIG_ECHO_KEYS = {"mode", "pb", "gate", "theta_p", "tau", "max_parked", "theta_g", "b1", "b2", "c0", "tpot", "slo_k",
                    "slo_t_min", "floor_points", "config_path"}
VOLATILE_COUNTERS = ("host_s",)

HAVE = T.HAVE_ENGINE


# ----------------------------------------------------------------------------------------------- world
def parked_reqs(ctl):
    """The parked request(s) of a controller, whatever the representation (None / one request / list)."""
    if ctl is None:
        return []
    p = getattr(ctl, "parked", None)
    if p is None:
        return []
    if isinstance(p, (list, tuple)):
        return list(p)
    return [p]


class PinWorld(T.World):
    """test_preempt_pb.World with (i) the waiting order recorded after every step and (ii) every `.parked` read routed
    through parked_reqs(), so the pin does not depend on how the controller stores the parked request(s)."""

    def step(self):
        s = self.s
        if s.chunked_req is not None:
            self.stash(s.chunked_req)
        b = s._get_new_batch_prefill_raw(None)
        if b is not None:
            self.log.append(("prefill", [r.rid for r in b.reqs], [r.rid for r in s.waiting_queue]))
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
            self.check()
            return b
        live = [r for r in s.running_batch.reqs if not r.finished()]
        if live:
            self.log.append(("decode", [r.rid for r in live], [r.rid for r in s.waiting_queue]))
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
            self.check()
            return "decode"
        self.log.append(("idle", [], [r.rid for r in s.waiting_queue]))
        assert not parked_reqs(s._pdmux_pb), "empty step while a request is parked (idle leak check would fire)"
        self.check()
        return None

    def check(self):
        s = self.s
        parked = parked_reqs(s._pdmux_pb)
        places = {}
        for where, reqs in (("waiting", s.waiting_queue), ("running", s.running_batch.reqs),
                            ("chunked", [s.chunked_req] if s.chunked_req else []), ("parked", parked)):
            for r in reqs:
                assert r.rid not in places, f"{r.rid} in {places[r.rid]} and {where}"
                places[r.rid] = where
        live = list(s.running_batch.reqs) + ([s.chunked_req] if s.chunked_req else []) + parked
        assert len(live) <= self.cap, f"seats {len(live)} > cap {self.cap}"
        assert len(self.free_slots) + len(live) == self.cap, "req slot leak / double use"
        ms = [r.mamba_pool_idx for r in live]
        assert None not in ms and len(set(ms)) == len(ms), "mamba slot double use"
        assert not (set(self.mamba_free) & set(ms)), "mamba slot both free and held"
        for r in live:
            assert r.last_node.lock == 1, f"{r.rid} lock {r.last_node.lock}"
        for r in s.waiting_queue:
            assert r.last_node.lock == 0, f"waiting {r.rid} lock {r.last_node.lock}"
        for rid, n in self.computed.items():
            assert n <= self._len[rid], f"{rid} computed {n} > input"

    def drain(self, max_steps=5000):
        """Step until nothing runs (manual scenarios that injected state by hand)."""
        for _ in range(max_steps):
            if self.step() is None:
                return self
        raise AssertionError("step limit")


def make_controller(mod, pb=True, gate=False, **kw):
    d = tempfile.mkdtemp(prefix="pin_cfg_")
    env = {"PDMUX_PREEMPT_CONFIG": T.write_cfg(d)}
    if pb:
        env["PDMUX_PREEMPT_PB"] = "1"
    if gate:
        env["PDMUX_PREEMPT_GATE"] = "1"
    for k, v in kw.items():
        env["PDMUX_PREEMPT_" + k.upper()] = str(v)
    cfg = mod.PreemptConfig.from_env(env)
    events = []
    ctl = mod.PreemptController(cfg, sink=events.append, wall=lambda: 0.0)
    return ctl, events


class _FakeAbortModule:
    """on_abort imports sglang.srt.managers.schedule_batch.FINISH_ABORT; give it a stand-in for the duration."""
    NAMES = ("sglang", "sglang.srt", "sglang.srt.managers", "sglang.srt.managers.schedule_batch")

    def __enter__(self):
        self.saved = {k: sys.modules.get(k) for k in self.NAMES}
        for k in self.NAMES[:-1]:
            sys.modules.setdefault(k, types.ModuleType(k))
        fake = types.ModuleType(self.NAMES[-1])
        fake.FINISH_ABORT = lambda: "ABORT"
        sys.modules[self.NAMES[-1]] = fake
        return self

    def __exit__(self, *a):
        for k, v in self.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        return False


# ----------------------------------------------------------------------------------------------- record
def _clean_event(rec):
    out = {k: v for k, v in rec.items() if k not in TIME_KEYS}
    if isinstance(out.get("c"), dict):
        out["c"] = {k: v for k, v in out["c"].items() if k not in VOLATILE_COUNTERS}
    if out.get("ev") == "boot" and isinstance(out.get("config"), dict):
        out["config"] = {k: v for k, v in out["config"].items() if k != "config_path"}
    return out


def _jsonable(x):
    return json.loads(json.dumps(x))


def record(w, ctl, events, error=None):
    summ = ctl.summary() if hasattr(ctl, "summary") else {}
    return _jsonable({
        "log": [list(x) for x in w.log],
        "done": list(w.done),
        "c": {k: v for k, v in ctl.c.items() if k not in VOLATILE_COUNTERS},
        "summary": {k: v for k, v in summ.items() if k not in VOLATILE_COUNTERS},
        "dwell_s": list(getattr(ctl, "dwell_s", [])),
        "events_raw_keys": [sorted(e.keys()) for e in events],
        "events": [_clean_event(e) for e in events],
        "final": {"kv_used": w.kv_used, "free_slots": len(w.free_slots), "t": w.t},
        "error": error,
    })


# ----------------------------------------------------------------------------------------------- scenarios
_INSTRUMENT = []      # callables(ctl) applied to every controller a scenario builds (equivalence probes of section D)


def _run(mod, flags, wkw, arrivals_fn, manual=None):
    ctl, ev = make_controller(mod, **flags)
    for f in _INSTRUMENT:
        f(ctl)
    w = PinWorld(T.NS_P, controller=ctl, **wkw)
    err = None
    try:
        if manual is not None:
            manual(w, ctl)
        else:
            w.run(arrivals_fn(w))
    except AssertionError as e:          # recorded, not raised: a mutant may break an invariant; the pin then differs
        err = "AssertionError: " + str(e)[:200]
    return record(w, ctl, ev, err)


def sc_long_short(short=20, long=1000, chunk=64, kv=4000, max_new_long=2, max_new_short=2, t_short=0.05):
    def arr(w):
        return [(0.0, w.req("long", long, max_new=max_new_long)), (t_short, w.req("short", short, max_new=max_new_short))]
    return dict(wkw=dict(chunk=chunk, kv=kv), arrivals_fn=arr)


def sc_refuse_k():
    def arr(w):
        return [(0.0, w.req("A", 1500, max_new=2)), (0.05, w.req("B", 900, max_new=2)), (0.15, w.req("C", 10, max_new=2)),
                (0.25, w.req("D", 10, max_new=2))]
    return dict(wkw=dict(chunk=64), arrivals_fn=arr)


def sc_seat_infeasible():
    def arr(w):
        return [(0.0, w.req("d1", 5, max_new=400)), (0.0, w.req("d2", 5, max_new=400)), (0.01, w.req("long", 1000, max_new=2)),
                (0.3, w.req("short", 10, max_new=2))]
    return dict(wkw=dict(cap=3, chunk=64), arrivals_fn=arr)


def sc_cap_world(n_urgent=4, cap=3, max_new=200):
    def arr(w):
        L = w.req("long", 2000, max_new=2, arrival=0.0)
        L._pdmux_pb_deadline = 1e9
        return [(0.0, L)] + [(0.05 + 0.03 * i, w.req(f"u{i}", 20, max_new=max_new)) for i in range(n_urgent)]
    return dict(wkw=dict(cap=cap, chunk=64, kv=100000), arrivals_fn=arr)


def sc_reserve():
    # D4: the parked request's need = unprefilled prompt + min(max_new - out, clip) is reserved; a third request that fits
    # only when the output part is NOT reserved waits behind it.
    def arr(w):
        L = w.req("long", 1000, max_new=600, arrival=0.0)
        L._pdmux_pb_deadline = 1e9
        return [(0.0, L), (0.05, w.req("short", 20, max_new=2)), (0.06, w.req("mid", 40, max_new=400))]
    return dict(wkw=dict(chunk=64, kv=2300), arrivals_fn=arr)


def sc_reserve_out():
    # D4 output part: `mid` (40 + 1000 output) does not fit next to the reserved 936 + min(600, clip) of the parked request,
    # it would fit if only the 936 prompt tokens were reserved.
    def arr(w):
        L = w.req("long", 1000, max_new=600, arrival=0.0)
        L._pdmux_pb_deadline = 1e9
        return [(0.0, L), (0.05, w.req("short", 20, max_new=2)), (0.06, w.req("mid", 40, max_new=1000))]
    return dict(wkw=dict(chunk=64, kv=2300), arrivals_fn=arr)


def sc_held_seat(cap=4):
    # the parked request finishes its prompt in the batch that resumes it; two more requests compete for the last seats
    def arr(w):
        L = w.req("long", 100, max_new=2, arrival=0.0)
        L._pdmux_pb_deadline = 50.0
        W1, W2 = w.req("w1", 8, max_new=2), w.req("w2", 8, max_new=2)
        W1._pdmux_pb_deadline = W2._pdmux_pb_deadline = 1e9
        return [(0.0, L), (0.05, w.req("short", 10, max_new=2)), (0.05, W1), (0.05, W2)]
    return dict(wkw=dict(cap=cap, chunk=64, kv=100000), arrivals_fn=arr)


def sc_gate_hold():
    def arr(w):
        return [(0.0, w.req("d", 5, max_new=30)), (0.01, w.req("x", 300, max_new=2)), (0.02, w.req("y", 10, max_new=2))]
    return dict(wkw=dict(chunk=64), arrivals_fn=arr)


def _inject_decoding(w, rid, n, max_new):
    d = w.req(rid, n, max_new=max_new)
    d.output_ids.append(0)
    d.time_stats.prefill_finished_time = w.t
    d.req_pool_idx, d.mamba_pool_idx = w.free_slots.pop(0), w.mamba_free.pop(0)
    w.tree.inc_lock_ref(d.last_node)
    w.kv_used += n + 1
    d.kv_tokens = n + 1
    w._len[rid] = n
    w.computed[rid] = n
    w.s.running_batch.reqs.append(d)
    return d


def manual_chunk_then_decoder(max_new_d=30, extra=("z", 10)):
    """x starts chunking, then a decoding request d (slack in [0, theta_g)) and a waiting z appear."""
    def manual(w, ctl):
        x = w.req("x", 300, max_new=2)
        w.add(x)
        w.step()
        _inject_decoding(w, "d", 5, max_new_d)
        if extra:
            w.add(w.req(extra[0], extra[1], max_new=2))
        w.drain()
    return dict(wkw=dict(chunk=64), manual=manual)


def manual_abort_parked():
    def manual(w, ctl):
        L, S = w.req("long", 1000, max_new=50), w.req("short", 150, max_new=2)
        L._pdmux_pb_deadline = 100.0
        w.add(L)
        w.step()
        w.t = 0.05
        w.add(S)
        w.step()
        with _FakeAbortModule():
            ctl.on_abort(SimpleNamespace(rid="lo", abort_all=False))      # prefix match
            ctl.on_abort(SimpleNamespace(rid="zz", abort_all=False))      # no match: nothing
        w.drain()
    return dict(wkw=dict(chunk=64), manual=manual)


def manual_abort_all():
    def manual(w, ctl):
        L, S = w.req("long", 1000, max_new=50), w.req("short", 150, max_new=2)
        L._pdmux_pb_deadline = 100.0
        w.add(L)
        w.step()
        w.t = 0.05
        w.add(S)
        w.step()
        with _FakeAbortModule():
            ctl.on_abort(SimpleNamespace(rid="", abort_all=True))
        w.drain()
    return dict(wkw=dict(chunk=64), manual=manual)


def sc_stress(seed):
    def arr_world():
        rng = random.Random(1000 + seed)
        wkw = dict(cap=rng.choice([3, 5, 8]), kv=rng.choice([1500, 3000, 20000]), chunk=rng.choice([32, 64, 128]))

        def arr(w):
            return [(rng.uniform(0, 4), w.req(f"r{i}", rng.choice([4, 20, 60, 150, 500, 900]), max_new=rng.choice([1, 3, 10, 40])))
                    for i in range(rng.randrange(8, 30))]
        return wkw, arr
    return arr_world


STRESS_SEEDS = range(8)
STRESS_MODES = {
    "pb_t4": dict(pb=True, theta_p=4.0, tau=0.0),
    "pb_t50": dict(pb=True, theta_p=50.0, tau="inf"),
    "n6": dict(pb=False, gate=True, theta_g=0.1),
    "pd": dict(pb=True, gate=True, theta_p=50.0, tau="inf", theta_g=0.5),
}

PB = dict(pb=True, theta_p=4.0, tau="inf")
K1_SCENARIOS = {
    # name: (flags, scenario-builder)
    "yield": (PB, lambda: sc_long_short()),
    "parked_resume": (PB, lambda: sc_long_short(short=150)),
    "forced_d2_d5": (PB, lambda: sc_long_short(short=60, kv=1100, max_new_short=40)),
    "refuse_max_parked": (dict(pb=True, theta_p=50.0, tau="inf"), sc_refuse_k),
    "seat_refuse_d1": (PB, sc_seat_infeasible),
    "seat_cap": (dict(pb=True, theta_p=50.0, tau="inf"), lambda: sc_cap_world()),
    "seat_cap_short_decode": (dict(pb=True, theta_p=50.0, tau="inf"), lambda: sc_cap_world(n_urgent=5, cap=4, max_new=3)),
    "reserve_d4": (dict(pb=True, theta_p=50.0, tau="inf"), sc_reserve),
    "reserve_d4_out": (dict(pb=True, theta_p=50.0, tau="inf"), sc_reserve_out),
    "held_seat_resumed": (dict(pb=True, theta_p=50.0, tau="inf"), lambda: sc_held_seat(4)),
    "n6_gate_hold": (dict(pb=False, gate=True, theta_g=10.0), sc_gate_hold),
    "n6_chunk_continues": (dict(pb=False, gate=True, theta_g=10.0), lambda: manual_chunk_then_decoder()),
    "pd_decode_park": (dict(pb=True, gate=True, theta_p=4.0, tau="inf", theta_g=10.0), lambda: manual_chunk_then_decoder()),
    "pd_gate_hold": (dict(pb=True, gate=True, theta_p=50.0, tau="inf", theta_g=10.0), sc_gate_hold),
    "abort_parked": (PB, manual_abort_parked),
    "abort_all_parked": (PB, manual_abort_all),
}
K0_SCENARIOS = {
    "yield": (dict(PB, max_parked=0), lambda: sc_long_short()),
    "parked_resume": (dict(PB, max_parked=0), lambda: sc_long_short(short=150)),
    "refuse_max_parked": (dict(pb=True, theta_p=50.0, tau="inf", max_parked=0), sc_refuse_k),
    "seat_cap": (dict(pb=True, theta_p=50.0, tau="inf", max_parked=0), lambda: sc_cap_world()),
    "reserve_d4": (dict(pb=True, theta_p=50.0, tau="inf", max_parked=0), sc_reserve),
    "pd_decode_park": (dict(pb=True, gate=True, theta_p=4.0, tau="inf", theta_g=10.0, max_parked=0),
                       lambda: manual_chunk_then_decoder()),
}


def _run_named(mod, flags, builder):
    b = builder()
    return _run(mod, flags, b["wkw"], b.get("arrivals_fn"), b.get("manual"))


def _run_stress(mod, flags, seed):
    wkw, arr = sc_stress(seed)()
    return _run(mod, flags, wkw, arr)


def collect_k1(mod):
    out = {name: _run_named(mod, flags, b) for name, (flags, b) in K1_SCENARIOS.items()}
    for m, flags in STRESS_MODES.items():
        for seed in STRESS_SEEDS:
            out[f"stress_{m}_{seed}"] = _run_stress(mod, flags, seed)
    return out


def collect_k0(mod):
    out = {name: _run_named(mod, flags, b) for name, (flags, b) in K0_SCENARIOS.items()}
    for m in ("pb_t4", "pb_t50", "pd"):
        for seed in STRESS_SEEDS:
            out[f"stress_{m}_{seed}"] = _run_stress(mod, dict(STRESS_MODES[m], max_parked=0), seed)
    return out


# ----------------------------------------------------------------------------------------------- comparison
def _pinned(evs):
    return [e for e in evs if e.get("ev") in PINNED_EVS]


def _sub_eq(want, got, path, out):
    """`got` must contain every key of `want` with an equal value (dicts recursively); extra keys in `got` are allowed."""
    if isinstance(want, dict):
        if not isinstance(got, dict):
            out.append(f"{path}: want dict, got {type(got).__name__}")
            return
        for k, v in want.items():
            if k not in got:
                out.append(f"{path}.{k}: missing")
            else:
                _sub_eq(v, got[k], f"{path}.{k}", out)
    elif want != got:
        out.append(f"{path}: want {json.dumps(want)[:120]} got {json.dumps(got)[:120]}")


def compare_record(want, got, name):
    """Problems (list of str) between a pinned record and a fresh one.  Empty list = identical on every pinned field."""
    out = []
    for k in ("error", "log", "done", "dwell_s", "final"):
        if want.get(k) != got.get(k):
            if k == "log":
                wl, gl = want["log"], got["log"]
                i = next((i for i, (a, b) in enumerate(zip(wl, gl)) if a != b), min(len(wl), len(gl)))
                out.append(f"{name}.log: first difference at step {i} of {len(wl)}/{len(gl)}: "
                           f"want {wl[i] if i < len(wl) else None} got {gl[i] if i < len(gl) else None}")
            else:
                out.append(f"{name}.{k}: want {json.dumps(want.get(k))[:160]} got {json.dumps(got.get(k))[:160]}")
    _sub_eq(want["c"], got["c"], f"{name}.c", out)
    _sub_eq(want["summary"], got["summary"], f"{name}.summary", out)
    we, ge = _pinned(want["events"]), _pinned(got["events"])
    if [e["ev"] for e in we] != [e["ev"] for e in ge]:
        out.append(f"{name}.events: sequence want {[e['ev'] for e in we][:20]} got {[e['ev'] for e in ge][:20]} "
                   f"(n {len(we)}/{len(ge)})")
    else:
        for i, (a, b) in enumerate(zip(we, ge)):
            _sub_eq(a, b, f"{name}.events[{i}:{a['ev']}]", out)
    return out


def compare_all(want_all, got_all):
    out = []
    for name in want_all:
        if name not in got_all:
            out.append(f"{name}: not run")
            continue
        out += compare_record(want_all[name], got_all[name], name)
    return out


# ----------------------------------------------------------------------------------------------- schema / semantics
def schema_problems(records, k):
    """Event-key and value-meaning checks on fresh records (no fixture involved).  k = configured max parked (0 or 1)."""
    out = []
    for name, rec in records.items():
        evs, raw_keys = rec["events"], rec["events_raw_keys"]
        if rec.get("error"):
            out.append(f"{name}: invariant error {rec['error']}")
        n_parked, peak, last_park = 0, 0, {}
        cnt = {"park_urgent": 0, "park_decode": 0, "resume_trivial": 0, "resume_yield": 0, "resume_parked": 0,
               "resume_forced": 0, "refuse_max_parked": 0, "refuse_infeasible": 0, "aborted_parked": 0}
        prev_c = None
        for i, (e, keys) in enumerate(zip(evs, raw_keys)):
            ev = e.get("ev")
            where = f"{name}.ev[{i}:{ev}]"
            if ev not in EVENT_KEYS:
                continue
            miss = EVENT_KEYS[ev] - set(keys)
            if miss:
                out.append(f"{where}: keys removed/renamed {sorted(miss)}")
            c = e.get("c", {})
            missc = (COUNTER_KEYS - set(VOLATILE_COUNTERS)) - set(c)
            if missc:
                out.append(f"{where}: counter keys removed/renamed {sorted(missc)}")
            if prev_c is not None:
                dec = [kk for kk in prev_c if kk in c and isinstance(c[kk], (int, float)) and c[kk] < prev_c[kk]]
                if dec:
                    out.append(f"{where}: counters decreased {dec}")
            prev_c = c
            if e.get("mode") not in ("Pb", "N6", "Pd"):
                out.append(f"{where}: mode {e.get('mode')!r}")
            if ev == "boot":
                missk = (CONFIG_ECHO_KEYS - {"config_path"}) - set(e.get("config", {}))
                if missk:
                    out.append(f"{where}: config echo keys removed/renamed {sorted(missk)}")
                if e.get("config", {}).get("max_parked") != k:
                    out.append(f"{where}: echo max_parked {e.get('config', {}).get('max_parked')} != {k}")
            elif ev == "park":
                if e.get("reason") not in ("urgent", "decode"):
                    out.append(f"{where}: reason {e.get('reason')!r}")
                if e.get("reason") == "urgent" and (e.get("slack_i") is None or e.get("urgent_rid") is None):
                    out.append(f"{where}: urgent park without slack_i / urgent_rid")
                if not isinstance(e.get("req_pool_idx"), int) or not isinstance(e.get("mamba_pool_idx"), int):
                    out.append(f"{where}: pool indices {e.get('req_pool_idx')!r} {e.get('mamba_pool_idx')!r}")
                cnt["park_" + str(e.get("reason"))] = cnt.get("park_" + str(e.get("reason")), 0) + 1
                n_parked += 1
                peak = max(peak, n_parked)
                last_park[e.get("rid")] = e
                if c.get("max_parked") != peak:
                    out.append(f"{where}: c.max_parked {c.get('max_parked')} != largest number parked at once {peak}")
            elif ev == "resume":
                kind, pos, forced = e.get("kind"), e.get("position"), e.get("forced")
                if kind not in ("trivial", "yield", "parked"):
                    out.append(f"{where}: kind {kind!r}")
                if not isinstance(forced, bool):
                    out.append(f"{where}: forced {forced!r}")
                if not isinstance(pos, int) or pos < 0:
                    out.append(f"{where}: position {pos!r}")
                if forced and pos != 0:
                    out.append(f"{where}: forced resume at position {pos} (a forced resume is the first of its batch)")
                di = e.get("dwell_iters")
                if kind == "trivial" and (pos != 0 or di != 0):
                    out.append(f"{where}: trivial needs position 0, dwell_iters 0 (got {pos}, {di})")
                if kind == "yield" and (not isinstance(pos, int) or pos <= 0 or di != 0):
                    out.append(f"{where}: yield needs position > 0, dwell_iters 0 (got {pos}, {di})")
                if kind == "parked" and not (isinstance(di, int) and di > 0):
                    out.append(f"{where}: parked needs dwell_iters > 0 (got {di})")
                pk = last_park.pop(e.get("rid"), None)
                if pk is None:
                    out.append(f"{where}: resume of {e.get('rid')} without a park")
                elif e.get("park_reason") != pk.get("reason"):
                    out.append(f"{where}: park_reason {e.get('park_reason')!r} != park reason {pk.get('reason')!r}")
                cnt["resume_" + str(kind)] = cnt.get("resume_" + str(kind), 0) + 1
                cnt["resume_forced"] += bool(forced)
                n_parked -= 1
            elif ev == "refuse":
                why = e.get("why")
                if why not in ("max_parked", "infeasible"):
                    out.append(f"{where}: why {why!r}")
                cnt["refuse_" + str(why)] = cnt.get("refuse_" + str(why), 0) + 1
            elif ev == "gate":
                if not isinstance(e.get("on"), bool):
                    out.append(f"{where}: on {e.get('on')!r}")
            elif ev == "abort_parked":
                if e.get("rid") not in last_park:
                    out.append(f"{where}: abort of a request that is not parked")
                cnt["aborted_parked"] += 1
        c = rec["c"]
        if n_parked != 0:
            out.append(f"{name}: {n_parked} park(s) never resumed at the end")
        for kk in ("park_urgent", "park_decode", "resume_trivial", "resume_yield", "resume_parked", "resume_forced",
                   "refuse_infeasible", "aborted_parked"):
            if c.get(kk) != cnt.get(kk, 0):
                out.append(f"{name}: c.{kk}={c.get(kk)} but {cnt.get(kk, 0)} matching events")
        if c.get("refuse_k", 0) < cnt["refuse_max_parked"]:
            out.append(f"{name}: c.refuse_k={c.get('refuse_k')} < {cnt['refuse_max_parked']} max_parked refusals")
        if c.get("max_parked") != peak or c.get("max_parked") not in ((0,) if k == 0 else (0, 1)):
            out.append(f"{name}: c.max_parked={c.get('max_parked')} (peak {peak}, k {k})")
        if k == 0 and (c.get("park_urgent") or c.get("park_decode") or any(e.get("ev") == "park" for e in evs)):
            out.append(f"{name}: a park with max_parked = 0")
    return out


# ----------------------------------------------------------------------------------------------- fixtures
def _sha(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def provenance():
    return {"preempt_pb_py_sha256": _sha(T.MOD_PY), "scheduler_patch_sha256": _sha(T.PATCH),
            "sglang_scheduler_py_sha256": _sha(T.SCHED_PY_DEFAULT), "sglang_schedule_policy_py_sha256": _sha(T.POLICY_PY),
            "test_preempt_pb_py_sha256": _sha(HERE / "test_preempt_pb.py"), "this_test_sha256": _sha(Path(__file__)),
            "patched_scheduler_source": T.PATCHED_SRC}


def write_fixtures():
    meta = {"schema": FIX_SCHEMA, "generated": "2026-12-18", "tag": "preemptsim-pre-kpark-head (b0a74faa)",
            "note": ("Generated from the PRE-K engine module; the test does not check these hashes (it must pass after the "
                     "K > 1 rewrite).  Time fields t / wall and counter host_s are excluded."), **provenance()}
    FIX_DIR.mkdir(exist_ok=True)
    for path, recs in ((FIX_K1, collect_k1(T.pp)), (FIX_K0, collect_k0(T.pp))):
        bad = [n for n, r in recs.items() if r.get("error")]
        if bad:
            raise SystemExit(f"refusing to pin: invariant errors on the current code in {bad}")
        for r in recs.values():                       # per-event raw key lists -> one key list per event type (size)
            kinds = {}
            for e, keys in zip(r["events"], r.pop("events_raw_keys")):
                if kinds.setdefault(e["ev"], keys) != keys:
                    raise SystemExit(f"event {e['ev']} written with two key sets: {kinds[e['ev']]} / {keys}")
            r["event_keys"] = kinds
        path.write_text(json.dumps({"meta": meta, "records": recs}, indent=0, sort_keys=True, separators=(",", ":")) + "\n")
        print(path, len(recs), "records", path.stat().st_size, "bytes")


def _load_fix(path):
    return json.loads(path.read_text())["records"]


# ----------------------------------------------------------------------------------------------- tests
_CACHE = {}


def fresh(kind, mod=None):
    mod = mod or T.pp
    key = (kind, id(mod))
    if key not in _CACHE:
        _CACHE[key] = collect_k1(mod) if kind == "k1" else collect_k0(mod)
    return _CACHE[key]


@unittest.skipUnless(HAVE, "no local SGLang tree / torch")
class TestPinK1(unittest.TestCase):
    """A. K = 1 (PDMUX_PREEMPT_MAX_PARKED unset) behaviour equals the pre-K fixture."""

    @classmethod
    def setUpClass(cls):
        cls.want = _load_fix(FIX_K1)
        cls.got = fresh("k1")

    def _cmp(self, names):
        probs = []
        for n in names:
            probs += compare_record(self.want[n], self.got[n], n)
        self.assertEqual(probs, [], "\n".join(probs[:30]))

    def test_fixture_covers_every_path(self):
        tot = {}
        for r in self.want.values():
            for k, v in r["c"].items():
                tot[k] = tot.get(k, 0) + (v if isinstance(v, (int, float)) else 0)
        for k in ("park_urgent", "park_decode", "resume_trivial", "resume_yield", "resume_parked", "resume_forced",
                  "refuse_k", "refuse_infeasible", "gated_iters", "hold_iters", "aborted_parked"):
            self.assertGreater(tot.get(k, 0), 0, (k, tot))
        evs = {e["ev"] for r in self.want.values() for e in r["events"]}
        self.assertTrue(set(PINNED_EVS) <= evs, evs)
        self.assertTrue(all(r["error"] is None for r in self.want.values()))
        self.assertEqual(set(self.want), set(self.got))

    def test_scenario_yield(self):
        self._cmp(["yield"])

    def test_scenario_parked_resume(self):
        self._cmp(["parked_resume"])

    def test_scenario_forced_resume(self):
        self._cmp(["forced_d2_d5"])

    def test_scenario_refuse_max_parked(self):
        self._cmp(["refuse_max_parked"])

    def test_scenario_seat_refuse_d1(self):
        self._cmp(["seat_refuse_d1"])

    def test_scenario_seat_cap(self):
        self._cmp(["seat_cap", "seat_cap_short_decode"])

    def test_scenario_reserve_d4(self):
        self._cmp(["reserve_d4", "reserve_d4_out"])

    def test_scenario_held_seat(self):
        self._cmp(["held_seat_resumed"])

    def test_scenario_n6(self):
        self._cmp(["n6_gate_hold", "n6_chunk_continues"])

    def test_scenario_pd(self):
        self._cmp(["pd_decode_park", "pd_gate_hold"])

    def test_scenario_abort(self):
        self._cmp(["abort_parked", "abort_all_parked"])

    def test_stress_pb(self):
        self._cmp([n for n in self.want if n.startswith("stress_pb_")])

    def test_stress_n6_pd(self):
        self._cmp([n for n in self.want if n.startswith("stress_n6_") or n.startswith("stress_pd_")])

    def test_unset_default_is_one(self):
        ctl, _ = make_controller(T.pp, pb=True)
        self.assertEqual(ctl.cfg.max_parked, 1)
        self.assertEqual(ctl.cfg.echo()["max_parked"], 1)
        self.assertTrue(COUNTER_KEYS <= set(ctl.c), COUNTER_KEYS - set(ctl.c))
        self.assertEqual({k: v for k, v in ctl.c.items() if k in COUNTER_KEYS and k != "host_s"},
                         {k: 0 for k in COUNTER_KEYS if k != "host_s"})


@unittest.skipUnless(HAVE, "no local SGLang tree / torch")
class TestPinK0(unittest.TestCase):
    """B. K = 0: Pb / Pd never park; the refusal trajectory equals the pre-K fixture."""

    @classmethod
    def setUpClass(cls):
        cls.want = _load_fix(FIX_K0)
        cls.got = fresh("k0")

    def test_no_park_ever(self):
        for n, r in self.got.items():
            self.assertEqual(r["c"]["park_urgent"] + r["c"]["park_decode"], 0, n)
            self.assertEqual(r["c"]["max_parked"], 0, n)
            self.assertFalse(any(e["ev"] in ("park", "resume") for e in r["events"]), n)

    def test_fixture_not_vacuous(self):
        ref = sum(1 for r in self.want.values() for e in r["events"] if e["ev"] == "refuse" and e.get("why") == "max_parked")
        self.assertGreater(ref, 10)
        self.assertGreater(sum(r["c"]["refuse_k"] for r in self.want.values()), ref - 1)

    def test_refuse_count_and_trajectory(self):
        probs = compare_all(self.want, self.got)
        self.assertEqual(probs, [], "\n".join(probs[:30]))

    def test_k0_echo(self):
        ctl, _ = make_controller(T.pp, pb=True, max_parked=0)
        self.assertEqual((ctl.cfg.max_parked, ctl.cfg.echo()["max_parked"], ctl.can_park()), (0, 0, False))


@unittest.skipUnless(HAVE, "no local SGLang tree / torch")
class TestPinSchema(unittest.TestCase):
    """C. Event keys / counter keys frozen (additions allowed), value meanings checked on fresh event streams."""

    def test_k1_schema(self):
        probs = schema_problems(fresh("k1"), 1)
        self.assertEqual(probs, [], "\n".join(probs[:30]))

    def test_k0_schema(self):
        probs = schema_problems(fresh("k0"), 0)
        self.assertEqual(probs, [], "\n".join(probs[:30]))

    def test_fixture_keys_are_the_frozen_keys(self):
        # the frozen key lists above are exactly what the pre-K code wrote (so they are not a weaker invented list)
        seen = {}
        for path in (FIX_K1, FIX_K0):
            for r in _load_fix(path).values():
                for ev, keys in r["event_keys"].items():
                    seen.setdefault(ev, set(keys))
                    self.assertEqual(set(keys), seen[ev], ev)
        self.assertEqual(seen, EVENT_KEYS)

    def test_analyzer_reads_still_valid(self):
        # the sealed analyzers read: refuse.why == "max_parked", resume.kind / forced, park.reason (default "urgent"),
        # c.max_parked <= 1 (pg_analyze `mp <= 1`).  The pre-K Pb park reason is "urgent"; Pd adds "decode".
        recs = fresh("k1")
        reasons = {e.get("reason") for r in recs.values() for e in r["events"] if e["ev"] == "park"}
        self.assertEqual(reasons, {"urgent", "decode"})
        pb_reasons = {e.get("reason") for n, r in recs.items() for e in r["events"] if e["ev"] == "park" and e["mode"] == "Pb"}
        self.assertEqual(pb_reasons, {"urgent"})
        self.assertLessEqual(max(r["c"]["max_parked"] for r in recs.values()), 1)
        whys = {e.get("why") for r in recs.values() for e in r["events"] if e["ev"] == "refuse"}
        self.assertEqual(whys, {"max_parked", "infeasible"})


# ----------------------------------------------------------------------------------------------- D. mutations
MUTATIONS = {
    # name: (anchor in the pre-K module, replacement).  Copied from scratch contam/mutate.py (2026-12-18).
    "resume_front": ("        ids = order(self.cfg, views, now)\n",
                     "        ids = order(self.cfg, views, now)\n        if p is not None:\n            ids = [p.rid] + [i for i in ids if i != p.rid]\n"),
    "reserve_no_out": ("self._reserved = max(remaining, 0) + min(out_left, self.clip)", "self._reserved = max(remaining, 0)"),
    "held_always": ("return 1 if (p is not None and p not in adder.can_run_list) else 0", "return 1 if p is not None else 0"),
    "forced_only_full": ("(s.running_batch.batch_is_full or not waiting)", "(not waiting)"),
    "park_event_schema": ("mamba_pool_idx=_intish(getattr(req, \"mamba_pool_idx\", None)))", "mamba_pool_idx=None, slot=0)"),
    "maxparked_counter": ('self.c["max_parked"] = max(self.c["max_parked"], 1)', 'self.c["max_parked"] = self.c["max_parked"] + 1'),
    "seat_need_3": ("s.get_num_allocatable_reqs(len(s.running_batch.reqs)) < 2", "s.get_num_allocatable_reqs(len(s.running_batch.reqs)) < 3"),
    "abort_prefix_eq": ("p.rid.startswith(recv_req.rid)", "p.rid == recv_req.rid"),
    "k0_allows_park": ("self.cfg.max_parked >= 1 and self.parked is None", "self.parked is None"),
}


def load_mutant(name):
    """A fresh module object from a mutated copy of the CURRENT module source, or None when the anchor is gone."""
    src = T.MOD_PY.read_text()
    a, b = MUTATIONS[name]
    if src.count(a) != 1:
        return None
    d = tempfile.mkdtemp(prefix="pin_mut_")
    p = Path(d) / f"preempt_pb_mut_{name}.py"
    p.write_text(src.replace(a, b))
    spec = importlib.util.spec_from_file_location(f"preempt_pb_mut_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def mutant_report(mod):
    """Which pin checks report problems for a module (dict check -> number of problems)."""
    k1, k0 = collect_k1(mod), collect_k0(mod)
    w1, w0 = _load_fix(FIX_K1), _load_fix(FIX_K0)
    return {"k1_pin": len(compare_all(w1, k1)), "k0_pin": len(compare_all(w0, k0)),
            "k1_schema": len(schema_problems(k1, 1)), "k0_schema": len(schema_problems(k0, 0))}


# Mutations that cannot change K <= 1 behaviour.  held_always: in the pre-K module the parked request leaves `parked` in the
# same call that puts it into can_run_list (_add_parked -> _resumed), so `p is not None and p in adder.can_run_list` never
# holds and `return 1 if p is not None` is the same function at K <= 1 (it differs only once several requests can be parked
# and one of them is resumed).  For such a mutation the test checks the equivalence premise instead of a pin difference:
# over every K = 1 and K = 0 scenario, held_slots is never called while a parked request is already in can_run_list.  If a
# rewrite makes that state reachable at K = 1, this test fails and the mutation needs a real pin scenario.
EQUIVALENT_AT_K_LE_1 = {"held_always"}


def held_slots_premise_hits(mod):
    hits, calls = [], [0]

    def wrap(ctl):
        orig = ctl.held_slots

        def held_slots(adder):
            calls[0] += 1
            if any(p in adder.can_run_list for p in parked_reqs(ctl)):
                hits.append(len(adder.can_run_list))
            return orig(adder)
        ctl.held_slots = held_slots
    _INSTRUMENT.append(wrap)
    try:
        collect_k1(mod)
        collect_k0(mod)
    finally:
        _INSTRUMENT.remove(wrap)
    return hits, calls[0]


@unittest.skipUnless(HAVE, "no local SGLang tree / torch")
class TestPinMutations(unittest.TestCase):
    """D. Every mutation must be reported by the pin (lesson 53: a pin built from the code it tests is otherwise an identity)."""

    def test_unmutated_reports_nothing(self):
        self.assertEqual(mutant_report(T.pp), {"k1_pin": 0, "k0_pin": 0, "k1_schema": 0, "k0_schema": 0})


def _mk_mut_test(name):
    def t(self):
        mod = load_mutant(name)
        if mod is None:
            self.skipTest(f"anchor of mutation {name} not in the current module (module rewritten; add K > 1 mutations)")
        if name in EQUIVALENT_AT_K_LE_1:
            hits, calls = held_slots_premise_hits(T.pp)
            self.assertGreater(calls, 100)                    # the probe ran on the admission path
            self.assertEqual(hits, [], "held_slots saw a parked request inside can_run_list at K <= 1: pin it")
            self.assertEqual(mutant_report(mod), {"k1_pin": 0, "k0_pin": 0, "k1_schema": 0, "k0_schema": 0})
            return
        rep = mutant_report(mod)
        self.assertGreater(sum(rep.values()), 0, f"mutation {name} not caught: {rep}")
    t.__name__ = f"test_mutation_{name}"
    return t


for _n in MUTATIONS:
    setattr(TestPinMutations, f"test_mutation_{_n}", _mk_mut_test(_n))


if __name__ == "__main__":
    if "--write-fixtures" in sys.argv:
        write_fixtures()
    elif "--mutation-table" in sys.argv:
        print(json.dumps({n: (mutant_report(m) if (m := load_mutant(n)) is not None else "anchor missing") for n in MUTATIONS}, indent=1))
    else:
        unittest.main()
