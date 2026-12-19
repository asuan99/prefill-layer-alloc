"""CPU gate for the Pb-type preemption engine patch (src/multiplex/preempt_pb.py + src/patches/preempt_pb_scheduler.patch).

NO GPU.  Nothing here says the patch is numerically neutral or that it helps; those are GPU gates
(results/preempt_engine/DESIGN_preempt_pb_engine_2026-12-14.html sec 6).  What is pinned:

  A. Decision parity with the SEALED replay simulator's policy code (results/preempt_sim/ps_policy.py): slack, slack
     order with tau give-up, the Pb pause rule, the N6 decode gate -- on random views, value for value.
  B. Configuration: runtime flags off -> no controller; bad values raise; K > 1 refused.
  C. The engine's own Scheduler._get_new_batch_prefill_raw / get_num_allocatable_reqs / is_fully_idle (AST-cut from
     scheduler.py with the tracked patch applied) and the real PrefillAdder (schedule_policy.py), driven by a small
     fake world (req slots, Mamba slots, KV token pool, radix lock counts, chunk stash as cache_unfinished_req does it):
       C0  runtime OFF on the patched scheduler == the UNPATCHED scheduler, batch by batch (same compositions).
       C1  park -> yield in the same iteration; C2 park -> later resume; C3 deadlock guard (urgent request KV-blocked by
           the parked request's own KV); C4 K = 1 refusal; C5 seat infeasible refusal; C6 N6 hold / gate; C7 abort of
           a parked request; C8 is_fully_idle; C9 random stress in Pb / N6 / Pd: every request finishes, and after
           every step: one lock per admitted request, seats <= cap, unique Mamba slots, prompt tokens computed
           exactly once, no request in two places, a parked request never coexists with an empty step.
  D. Mutations (lesson 53): each must FAIL a check the unmutated code passes.
  E. Build wiring: PDMUX_PREEMPT_ENGINE unset/0/1/other through sync_engine_tree.sh on a scratch copy of a tree
     (skipped without a local engine tree).
"""
from __future__ import annotations

import ast
import enum as _enum
import json
import logging as _logging
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import textwrap as _textwrap
import unittest
from contextlib import contextmanager as _contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import List as _List, Optional as _Optional

ENG = Path(__file__).resolve().parents[1]
MOD_PY = ENG / "src" / "multiplex" / "preempt_pb.py"
PATCH = ENG / "src" / "patches" / "preempt_pb_scheduler.patch"
SIM_DIR = ENG / "results" / "preempt_sim"
SYNC = ENG / "scripts" / "bootstrap" / "sync_engine_tree.sh"
RUNTIME = Path(os.environ.get("SGLANG_ENGINE_DEV") or os.path.join(
    os.environ.get("PDMUX_ROOT", str(Path(__file__).resolve().parents[4])), "sglang_engine_dev", "python"))


def _load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pp = _load("preempt_pb_under_test", MOD_PY)

# ----------------------------------------------------------------------------------------------- config fixture
SM = {"b1_s_per_tok": 0.00010977364660000498, "b2_s_per_tok2": 2.648550236685485e-10, "c0_s": 0.010524542766635584}
FLOOR = [[1024, 0.125862812], [4096, 0.46168249], [16384, 1.880862572], [32768, 3.917420125], [65536, 8.3489024205],
         [126976, 17.918052476]]
SLO = {"k": 5, "t_min_s": 0.5, "tpot_s": 0.0690275, "floor_points": FLOOR}


def write_cfg(d, **over):
    js = {"service_model": dict(SM), "slo": dict(SLO), "theta_p_s": 4.0, "tau_s": 0.0, "theta_g_s": 0.1}
    js.update(over)
    p = Path(d) / "cfg.json"
    p.write_text(json.dumps(js))
    return str(p)


def make_cfg(pb=True, gate=False, **kw):
    d = tempfile.mkdtemp()
    env = {"PDMUX_PREEMPT_CONFIG": write_cfg(d)}
    if pb:
        env["PDMUX_PREEMPT_PB"] = "1"
    if gate:
        env["PDMUX_PREEMPT_GATE"] = "1"
    for k, v in kw.items():
        env["PDMUX_PREEMPT_" + k.upper()] = str(v)
    return pp.PreemptConfig.from_env(env)


# ----------------------------------------------------------------------------------------------- A. parity with the sim
def _sim():
    if not (SIM_DIR / "ps_policy.py").exists():
        return None
    sys.path.insert(0, str(SIM_DIR))
    try:
        import ps_policy  # noqa
        import ps_views  # noqa
        return ps_policy, ps_views
    finally:
        sys.path.remove(str(SIM_DIR))


SIM = _sim()


def _rand_views(rng, n, now, cfg, allow_first=True):
    out = []
    for i in range(n):
        L = rng.choice([300, 1000, 3000, 9000, 20000, 60000, 120000])
        arr = now - rng.uniform(0, 30)
        pre = 0 if rng.random() < 0.6 else rng.randrange(0, L)
        gen = 0 if (not allow_first or rng.random() < 0.6) else rng.randrange(1, 300)
        ft = (arr + rng.uniform(0.1, 20)) if gen else None
        dl = arr + cfg.ttft_slo(L)
        out.append(pp.View(rid=f"q{i}", arrival=arr, input_len=L, prefilled=pre, generated=gen, deadline=dl, first_token=ft))
    return out


def _to_sim(v, c0):
    P, V = SIM
    return V.RequestView(request_id=v.rid, arrival_s=v.arrival, input_len=v.input_len, prefilled=v.prefilled,
                         generated=v.generated, max_tokens=2000, state="waiting", ttft_deadline_s=v.deadline,
                         first_token_s=(None if v.first_token is None else v.first_token + c0))


@unittest.skipIf(SIM is None, "sealed simulator not in this checkout")
class TestParityWithSimulator(unittest.TestCase):
    def _pol(self, cls, cfg, **kw):
        P, _ = SIM
        pol = cls(cfg.b1, cfg.b2, cfg.tpot, False, **kw)
        pol.c0 = cfg.c0
        return pol

    def test_slack_and_order(self):
        P, _ = SIM
        rng = random.Random(1)
        for tau in (0.0, 1.5, math.inf):
            cfg = make_cfg(pb=True, tau=tau)
            pol = self._pol(P.SlackSort, cfg, tau=tau)
            for _ in range(200):
                now = rng.uniform(100, 200)
                vs = _rand_views(rng, rng.randrange(1, 12), now, cfg)
                for v in vs:
                    self.assertAlmostEqual(pp.slack(cfg, v, now), pol.slack(_to_sim(v, cfg.c0), now), places=9)
                self.assertEqual(pp.order(cfg, vs, now), pol.order([_to_sim(v, cfg.c0) for v in vs], now))

    def test_pause_rule(self):
        P, _ = SIM
        rng = random.Random(2)
        n_true = 0
        for theta_p, tau in ((4.0, 0.0), (1.0, math.inf), (8.0, 2.0)):
            cfg = make_cfg(pb=True, theta_p=theta_p, tau=tau)
            pol = self._pol(P.PausePrefill, cfg, tau=tau, theta_p=theta_p)
            for _ in range(400):
                now = rng.uniform(100, 200)
                vs = _rand_views(rng, rng.randrange(2, 10), now, cfg)
                ch = pp.View(**{**vs[0].__dict__, "generated": 0, "first_token": None,
                                "prefilled": rng.randrange(0, vs[0].input_len)})
                cands = vs[1:]
                mine = pp.should_park(cfg, ch, cands, now)[0]
                ref = pol.preempt_prefill(_to_sim(ch, cfg.c0), [_to_sim(v, cfg.c0) for v in cands], now)
                self.assertEqual(mine, ref)
                n_true += mine
        self.assertGreater(n_true, 20)   # the comparison is not vacuous

    def test_decode_gate(self):
        P, _ = SIM
        rng = random.Random(3)
        cfg = make_cfg(pb=False, gate=True, theta_g=0.1)
        pol = self._pol(P.DecodeGate, cfg, tau=0.0, theta_g=0.1)
        lost = set()
        hits = 0
        for _ in range(400):
            now = rng.uniform(100, 200)
            vs = []
            for i in range(rng.randrange(1, 8)):
                g = rng.randrange(1, 200)
                ft = now - g * cfg.tpot + rng.uniform(-0.3, 0.3)
                vs.append(pp.View(rid=f"r{rng.randrange(0, 2000)}", arrival=ft - 1, input_len=1000, prefilled=1000,
                                  generated=g, deadline=ft, first_token=ft))
            mine = pp.decode_urgent(cfg, vs, now, lost)
            ref = pol.gate_prefill([_to_sim(v, cfg.c0) for v in vs], now)
            self.assertEqual(mine, ref)
            self.assertEqual(lost, pol._lost)
            hits += mine
        self.assertGreater(hits, 10)


# ----------------------------------------------------------------------------------------------- B. config
class TestConfig(unittest.TestCase):
    def test_off_means_none(self):
        self.assertIsNone(pp.PreemptConfig.from_env({}))
        self.assertIsNone(pp.PreemptConfig.from_env({"PDMUX_PREEMPT_PB": "0", "PDMUX_PREEMPT_GATE": ""}))
        self.assertIsNone(pp.maybe_create_preempt_controller(SimpleNamespace(), env={}))

    def test_bad_values(self):
        d = tempfile.mkdtemp()
        c = write_cfg(d)
        for env in ({"PDMUX_PREEMPT_PB": "yes", "PDMUX_PREEMPT_CONFIG": c},
                    {"PDMUX_PREEMPT_PB": "1"},
                    {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_CONFIG": c, "PDMUX_PREEMPT_MAX_PARKED": "2"},
                    {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_CONFIG": c, "PDMUX_PREEMPT_TAU": "-1"},
                    {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_CONFIG": c, "PDMUX_PREEMPT_THETA_P": "nan"}):
            with self.assertRaises((ValueError, FileNotFoundError, KeyError)):
                pp.PreemptConfig.from_env(env)

    def test_shipped_config_loads(self):
        p = ENG / "results" / "preempt_engine" / "preempt_config_nano_main_2026-12-14.json"
        cfg = pp.PreemptConfig.from_env({"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_CONFIG": str(p)})
        self.assertEqual((cfg.theta_p, cfg.tau, cfg.max_parked, cfg.slo_k), (4.0, 0.0, 1, 5.0))
        self.assertAlmostEqual(cfg.tpot, 5 * 0.0138055, places=6)

    def test_values_and_modes(self):
        cfg = make_cfg(pb=True, theta_p="inf", tau="inf", max_parked=0)
        self.assertEqual((cfg.mode, cfg.theta_p, cfg.tau, cfg.max_parked), ("Pb", math.inf, math.inf, 0))
        self.assertEqual(make_cfg(pb=False, gate=True).mode, "N6")
        self.assertEqual(make_cfg(pb=True, gate=True).mode, "Pd")
        self.assertAlmostEqual(cfg.ttft_slo(100), 0.5)                      # t_min
        self.assertAlmostEqual(cfg.ttft_slo(16384), 5 * 1.880862572)


# ----------------------------------------------------------------------------------------------- C. engine harness
POLICY_PY = RUNTIME / "sglang/srt/managers/schedule_policy.py"
SCHED_PY_DEFAULT = RUNTIME / "sglang/srt/managers/scheduler.py"
SCHED_METHODS = ("get_new_batch_prefill", "_get_new_batch_prefill_raw", "get_num_allocatable_reqs", "is_fully_idle")


def _node_lines(lines, node):
    first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return "\n".join(lines[first - 1: node.end_lineno]) + "\n"


def extract_top(text, names):
    lines = text.splitlines()
    out = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            out[node.name] = _node_lines(lines, node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    out[t.id] = _node_lines(lines, node)
    return out


def extract_methods(text, cls, names):
    lines = text.splitlines()
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {f.name: _textwrap.dedent(_node_lines(lines, f)) for f in node.body
                    if isinstance(f, ast.FunctionDef) and f.name in names}
    raise LookupError(cls)


def patched_scheduler_text():
    """scheduler.py with the tracked patch: the installed tree if it already carries it, else patch a temp copy."""
    text = SCHED_PY_DEFAULT.read_text()
    if "maybe_create_preempt_controller" in text:
        return text, "installed"
    d = tempfile.mkdtemp()
    tgt = Path(d) / "sglang/srt/managers/scheduler.py"
    tgt.parent.mkdir(parents=True)
    tgt.write_text(text)
    r = subprocess.run(["patch", "--forward", "--batch", "-p1", "-d", d], input=PATCH.read_bytes(), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("patch failed: " + r.stdout.decode() + r.stderr.decode())
    return tgt.read_text(), "patched-copy"


class _GlobalArgs(SimpleNamespace):
    pass


GLOBAL_ARGS = _GlobalArgs(enable_prefill_context_parallel=False, prefill_cp_mode="none",
                          enable_nsa_prefill_context_parallel=False, nsa_prefill_cp_mode="none", pp_max_micro_batch_size=8)


class DisaggregationMode(_enum.Enum):
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"


class _Stub:
    def __init__(self, *a, **k):
        pass


def build_ns(sched_text):
    import torch  # noqa: F401  (PrefillAdder names torch only on the host-hit path)
    ns = {
        "__name__": "engine_under_test", "Enum": _enum.Enum, "auto": _enum.auto, "contextmanager": _contextmanager,
        "Optional": _Optional, "List": _List, "os": os, "torch": sys.modules["torch"],
        "logger": _logging.getLogger("engine_under_test"),
        "SWATokenToKVPoolAllocator": type("SWATokenToKVPoolAllocator", (), {}),
        "is_nsa_prefill_cp_in_seq_split": lambda: False, "is_prefill_context_parallel_enabled": lambda: False,
        "DecLockRefParams": _Stub, "InitLoadBackParams": _Stub, "get_global_server_args": lambda: GLOBAL_ARGS,
        "TEST_RETRACT": False, "TEST_RETRACT_INTERVAL": 3, "TEST_RETRACT_NO_PREFILL_BS": 2,
        "DisaggregationMode": DisaggregationMode, "PrefillStats": SimpleNamespace(from_adder=lambda *a, **k: None),
        "set_time_batch": lambda *a, **k: None, "AbortReq": _Stub,
    }
    pol_text = POLICY_PY.read_text()
    pol = extract_top(pol_text, ("CLIP_MAX_NEW_TOKENS", "IGNORE_EOS_RESERVE_TOKENS", "AddReqResult", "PrefillAdder"))
    exec(compile("from __future__ import annotations\n" + "".join(
        pol[k] for k in ("CLIP_MAX_NEW_TOKENS", "IGNORE_EOS_RESERVE_TOKENS", "AddReqResult", "PrefillAdder")),
        str(POLICY_PY), "exec"), ns)
    meth = extract_methods(sched_text, "Scheduler", SCHED_METHODS)
    body = "".join(_textwrap.indent(m, "    ") for m in meth.values())
    exec(compile("from __future__ import annotations\nclass EngineScheduler:\n" + body, "<scheduler.py extracted>", "exec"), ns)
    return ns


HAVE_ENGINE = POLICY_PY.exists() and SCHED_PY_DEFAULT.exists()
if HAVE_ENGINE:
    try:
        import torch  # noqa: F401
    except Exception:
        HAVE_ENGINE = False
if HAVE_ENGINE:
    PATCHED_TEXT, PATCHED_SRC = patched_scheduler_text()
    NS_P = build_ns(PATCHED_TEXT)
    NS_U = build_ns(SCHED_PY_DEFAULT.read_text()) if "maybe_create_preempt_controller" not in SCHED_PY_DEFAULT.read_text() else None


class FakeReq:
    """Hashable (identity) request stand-in; attributes are set by World.req."""


class Node:
    __slots__ = ("lock", "name")

    def __init__(self, name):
        self.lock, self.name = 0, name


class World:
    """Fake engine state around the real admission code.  Mirrors, per step, what the engine does around
    _get_new_batch_prefill_raw: stash of the chunked request (cache_unfinished_req: lock moves to a new node, prefix =
    computed tokens), slot allocation in ScheduleBatch.init_new (reuse when req_pool_idx is set, with the engine's
    reuse assertion), KV allocation in prepare_for_extend, first token on the last chunk, decode steps, release."""

    def __init__(self, ns, *, cap=8, kv=4000, chunk=64, max_prefill=4096, clock_per_tok=1e-3, decode_s=0.02,
                 controller=None, mamba=None):
        self.ns = ns
        self.t = 0.0
        self.cap, self.kv_total = cap, kv
        self.kv_used = 0
        self.free_slots = list(range(cap))
        self.mamba_free = list(range(mamba if mamba is not None else cap))
        self.clock_per_tok, self.decode_s = clock_per_tok, decode_s
        self.log = []          # (kind, [rids]) per step
        self.done = []
        self.computed = {}     # rid -> prompt tokens computed
        self._len = {}
        GLOBAL_ARGS.pp_max_micro_batch_size = cap
        world = self

        class Tree:
            disable = False

            def supports_mamba(self):
                return True

            def supports_swa(self):
                return False

            def is_tree_cache(self):
                return True

            def evictable_size(self):
                return 0

            def full_evictable_size(self):
                return 0

            def inc_lock_ref(self, node):
                node.lock += 1
                return SimpleNamespace(swa_uuid_for_lock=None)

            def dec_lock_ref(self, node, params=None):
                node.lock -= 1
                assert node.lock >= 0, node.name

        class Alloc:
            def available_size(self):
                return world.kv_total - world.kv_used

        class Batch:
            def __init__(self, reqs):
                self.reqs = reqs
                self.input_embeds = None
                self.return_logprob = False

            @classmethod
            def init_new(cls, reqs, *a, chunked_req=None, **k):
                reusing = [r for r in reqs if r.req_pool_idx is not None]
                assert all(r.is_chunked > 0 or r.kv_committed_len > 0 for r in reusing), "reuse assertion"
                need = len(reqs) - len(reusing)
                assert need <= len(world.free_slots), "req_to_token_pool.alloc would return None"
                for r in reqs:
                    if r.req_pool_idx is None:
                        r.req_pool_idx = world.free_slots.pop(0)
                    if r.mamba_pool_idx is None:
                        assert world.mamba_free, "mamba alloc assert"
                        r.mamba_pool_idx = world.mamba_free.pop(0)
                b = cls(list(reqs))
                b.chunked_req = chunked_req
                return b

            def prepare_for_extend(self):
                for r in self.reqs:
                    world.kv_used += r.extend_input_len
                    assert world.kv_used <= world.kv_total, "KV over-commit"
                    r.kv_tokens += r.extend_input_len
                    r.kv_committed_len = len(r.prefix_indices) + r.extend_input_len
                    world.computed[r.rid] = world.computed.get(r.rid, 0) + r.extend_input_len

        ns["ScheduleBatch"] = Batch
        tree = Tree()

        class Sched(ns["EngineScheduler"]):
            pass

        s = Sched()
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_hierarchical_cache = False
        s.enable_priority_preemption = False
        s.enable_priority_scheduling = False
        s.running_batch = SimpleNamespace(reqs=[], batch_is_full=False, is_empty=lambda: not s.running_batch.reqs)
        s.waiting_queue = []
        s.chunked_req = None
        s.pp_size = 1
        s.policy = SimpleNamespace(calc_priority=lambda q, rb: None)
        s.chunked_prefill_size = chunk
        s.enable_dynamic_chunking = False
        s.page_size = 1
        s.tree_cache = tree
        s.token_to_kv_pool_allocator = Alloc()
        s.new_token_ratio = 0.5
        s.max_prefill_tokens = max_prefill
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = cap
        s.server_args = SimpleNamespace(prefill_max_requests=None, enable_pdmux=False, schedule_policy="fcfs")
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = DisaggregationMode.NULL
        s.enable_hicache_storage = False
        s.truncation_align_size = None
        s.req_to_token_pool = SimpleNamespace(size=cap)
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.prefill_delayer = None
        s.enable_hisparse = False
        s.dllm_manager = SimpleNamespace(any_staging_reqs=lambda: False)
        s.last_batch = None
        s.cur_batch = None
        s.result_queue = []
        s.grammar_manager.grammar_queue = []
        s.tp_size = s.dp_size = 1
        s._pdmux_test_retract = False
        if controller is not None:
            controller.clock = lambda: world.t
        s._pdmux_pb = controller
        self.s = s
        self.tree = tree

    # ---- requests
    def req(self, rid, n, max_new=4, arrival=None):
        r = FakeReq()
        r.rid = rid
        r.origin_input_ids = list(range(n))
        r.output_ids = []
        r.fill_ids = list(r.origin_input_ids)
        r.prefix_indices = []
        r.extend_input_len = n
        r.host_hit_length = 0
        r.last_node = Node(f"{rid}:match")
        r.sampling_params = SimpleNamespace(ignore_eos=False, max_new_tokens=max_new, custom_params=None)
        r.is_chunked = 0
        r.kv_committed_len = 0
        r.kv_tokens = 0
        r.mamba_pool_idx = None
        r.req_pool_idx = None
        r.lora_id = None
        r.to_finish = None
        r.time_stats = SimpleNamespace(scheduler_recv_time=(self.t if arrival is None else arrival), prefill_finished_time=0.0)
        r.finished = lambda r=r: r.to_finish is not None and len(r.output_ids) > 0 or len(r.output_ids) >= r.sampling_params.max_new_tokens

        def set_ext(k, r=r):
            r.extend_input_len = k
        r.set_extend_input_len = set_ext

        def init_next(tree_cache=None, r=r):
            r.fill_ids = list(r.origin_input_ids) + list(r.output_ids)
            r.set_extend_input_len(len(r.fill_ids) - len(r.prefix_indices))
        r.init_next_round_input = init_next
        self._len[rid] = n
        return r

    def add(self, r):
        self.s.waiting_queue.append(r)

    # ---- engine step (event_loop_normal + get_next_batch_to_run, condensed)
    def stash(self, r):
        new = Node(f"{r.rid}:{len(r.fill_ids)}")
        self.tree.dec_lock_ref(r.last_node)
        self.tree.inc_lock_ref(new)
        r.last_node = new
        r.prefix_indices = list(r.fill_ids)

    def release(self, r):
        self.tree.dec_lock_ref(r.last_node)
        self.free_slots.append(r.req_pool_idx)
        self.mamba_free.append(r.mamba_pool_idx)
        r.req_pool_idx = r.mamba_pool_idx = None
        self.kv_used -= r.kv_tokens
        r.kv_tokens = 0
        self.done.append(r.rid)

    def step(self):
        s = self.s
        if s.chunked_req is not None:
            self.stash(s.chunked_req)
        b = s._get_new_batch_prefill_raw(None)
        if b is not None:
            self.log.append(("prefill", [r.rid for r in b.reqs]))
            self.t += self.clock_per_tok * sum(r.extend_input_len for r in b.reqs) + 1e-3
            for r in b.reqs:
                if r is s.chunked_req:
                    r.is_chunked -= 1
                    continue
                r.output_ids.append(0)
                r.time_stats.prefill_finished_time = self.t
                if r.finished():
                    self.release(r)
                    s.running_batch.batch_is_full = False      # last_batch.filter_batch shrank (scheduler.py)
                else:
                    s.running_batch.reqs.append(r)
            self.check()
            return b
        live = [r for r in s.running_batch.reqs if not r.finished()]
        if live:
            self.log.append(("decode", [r.rid for r in live]))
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
        self.log.append(("idle", []))
        pb = s._pdmux_pb
        assert pb is None or pb.parked is None, "empty step while a request is parked (idle leak check would fire)"
        self.check()
        return None

    def check(self):
        s = self.s
        pb = s._pdmux_pb
        parked = pb.parked if pb is not None else None
        places = {}
        for where, reqs in (("waiting", s.waiting_queue), ("running", s.running_batch.reqs),
                            ("chunked", [s.chunked_req] if s.chunked_req else []), ("parked", [parked] if parked else [])):
            for r in reqs:
                assert r.rid not in places, f"{r.rid} in {places[r.rid]} and {where}"
                places[r.rid] = where
        live = [r for r in s.running_batch.reqs] + ([s.chunked_req] if s.chunked_req else []) + ([parked] if parked else [])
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

    def run(self, arrivals, max_steps=20000):
        """arrivals: list of (t, req).  Runs until every request is done."""
        pend = sorted(arrivals, key=lambda x: x[0])
        i = 0
        for _ in range(max_steps):
            while i < len(pend) and pend[i][0] <= self.t:
                r = pend[i][1]
                r.time_stats.scheduler_recv_time = pend[i][0]
                self.add(r)
                i += 1
            res = self.step()
            if res is None:
                if i < len(pend):
                    self.t = max(self.t, pend[i][0])
                elif len(self.done) == len(pend):
                    break
                else:
                    raise AssertionError("stuck: nothing runs but requests remain")
        else:
            raise AssertionError("step limit")
        for rid, n in self.computed.items():
            assert n == self._len[rid], f"{rid} computed {n} != {self._len[rid]}"
        assert self.kv_used == 0 and len(self.free_slots) == self.cap
        return self


def controller(pb=True, gate=False, **kw):
    return pp.PreemptController(make_cfg(pb=pb, gate=gate, **kw), sink=None)


@unittest.skipUnless(HAVE_ENGINE, "no local SGLang tree / torch")
class TestEngineScenarios(unittest.TestCase):
    def mk(self, ctl=None, ns=None, **kw):
        return World(ns or NS_P, controller=ctl, **kw)

    def test_C0_off_equals_unpatched(self):
        if NS_U is None:
            self.skipTest("installed tree already patched: no unpatched reference here")
        for seed in range(25):
            logs = []
            for ns in (NS_P, NS_U):
                rng = random.Random(seed)
                w = self.mk(ns=ns, cap=6, kv=3000, chunk=48)
                arr = [(rng.uniform(0, 3), w.req(f"r{i}", rng.choice([5, 30, 70, 200, 400]), max_new=rng.randrange(1, 6)))
                       for i in range(rng.randrange(5, 25))]
                w.run(arr)
                logs.append(w.log)
            self.assertEqual(logs[0], logs[1], f"seed {seed}")

    def _long_then_short(self, ctl, chunk=64, short=20, long=1000, t_short=0.05, **kw):
        w = self.mk(ctl, chunk=chunk, **kw)
        L = w.req("long", long, max_new=2)
        S = w.req("short", short, max_new=2)
        w.run([(0.0, L), (t_short, S)])
        return w

    def test_C1_park_then_yield_same_iteration(self):
        # tight SLO for the short request: t_min 0.5 s, its slack < theta_p; the long one has room (k * floor(1000)).
        ctl = controller(theta_p=4.0, tau="inf")
        w = self._long_then_short(ctl)
        c = ctl.c
        self.assertGreaterEqual(c["park_urgent"], 1, c)
        self.assertGreaterEqual(c["resume_yield"], 1, c)
        # the step right after the park carries [short, long] in that order (yield path)
        self.assertTrue(any(k == "prefill" and rids[:2] == ["short", "long"] for k, rids in w.log), w.log[:12])
        off = self._long_then_short(None)
        pos_on = next(i for i, (k, r) in enumerate(w.log) if "short" in r)
        pos_off = next(i for i, (k, r) in enumerate(off.log) if "short" in r)
        self.assertLess(pos_on, pos_off)

    def test_C2_park_then_later_resume(self):
        # short request bigger than the remaining chunk budget -> it becomes the chunked request; long stays parked
        ctl = controller(theta_p=4.0, tau="inf")
        w = self._long_then_short(ctl, chunk=64, short=150, long=1000)
        c = ctl.c
        self.assertGreaterEqual(c["park_urgent"], 1, c)
        self.assertGreaterEqual(c["resume_parked"], 1, c)
        self.assertTrue(all(d > 0 for d in ctl.dwell_s))

    def test_C3_no_deadlock_on_own_kv(self):
        # KV so small that the urgent request is NO_TOKEN-blocked while the parked request holds its KV
        ctl = controller(theta_p=4.0, tau="inf")
        w = self.mk(ctl, chunk=64, kv=1100)
        L = w.req("long", 1000, max_new=2)
        S = w.req("short", 60, max_new=40)
        w.run([(0.0, L), (0.05, S)])
        self.assertGreaterEqual(ctl.c["park_urgent"], 1, ctl.c)
        self.assertGreaterEqual(ctl.c["resume_forced"], 1, ctl.c)

    def test_C4_max_parked_one(self):
        ctl = controller(theta_p=50.0, tau="inf")
        w = self.mk(ctl, chunk=64)
        arr = [(0.0, w.req("A", 1500, max_new=2)), (0.05, w.req("B", 900, max_new=2)), (0.15, w.req("C", 10, max_new=2)),
               (0.25, w.req("D", 10, max_new=2))]
        w.run(arr)
        self.assertLessEqual(ctl.c["max_parked"], 1)
        self.assertGreaterEqual(ctl.c["refuse_k"], 1, ctl.c)

    def test_C5_seat_infeasible(self):
        ctl = controller(theta_p=4.0, tau="inf")
        w = self.mk(ctl, cap=3, chunk=64)
        arr = [(0.0, w.req("d1", 5, max_new=400)), (0.0, w.req("d2", 5, max_new=400)), (0.01, w.req("long", 1000, max_new=2)),
               (0.3, w.req("short", 10, max_new=2))]
        w.run(arr)
        self.assertGreaterEqual(ctl.c["refuse_infeasible"], 1, ctl.c)

    def test_C6_gate_holds_new_admission(self):
        ctl = controller(pb=False, gate=True, theta_g=10.0)    # slack of "d" stays in [0, 10) s while it decodes
        w = self.mk(ctl, chunk=64)
        arr = [(0.0, w.req("d", 5, max_new=30)), (0.01, w.req("x", 300, max_new=2)), (0.02, w.req("y", 10, max_new=2))]
        w.run(arr)
        self.assertGreater(ctl.c["gated_iters"], 0, ctl.c)
        first_x = next(i for i, (k, r) in enumerate(w.log) if k == "prefill" and "x" in r)
        last_d = max(i for i, (k, r) in enumerate(w.log) if "d" in r)
        self.assertLess(last_d, first_x, w.log[:40])               # no new prefill while "d" is protected
        self.assertEqual(ctl.c["park_urgent"] + ctl.c["park_decode"], 0)

    def test_C6b_gate_lets_in_progress_chunk_continue(self):
        ctl = controller(pb=False, gate=True, theta_g=10.0)
        w = self.mk(ctl, chunk=64)
        arr = [(0.0, w.req("x", 300, max_new=2)), (0.001, w.req("d", 5, max_new=30))]
        w.add(arr[0][1])
        w.step()                                                   # x: first chunk, becomes chunked
        self.assertIs(w.s.chunked_req, arr[0][1])
        d = arr[1][1]
        d.output_ids.append(0)                                     # pretend d is already decoding
        d.time_stats.prefill_finished_time = w.t
        d.req_pool_idx, d.mamba_pool_idx = w.free_slots.pop(0), w.mamba_free.pop(0)
        w.tree.inc_lock_ref(d.last_node)
        w.s.running_batch.reqs.append(d)
        z = w.req("z", 10, max_new=2)
        w.add(z)
        b = w.step()
        self.assertEqual([r.rid for r in b.reqs], ["x"])          # chunk continues alone, z held
        self.assertGreaterEqual(ctl.c["hold_iters"], 1)

    def test_C7_abort_parked(self):
        ctl = controller(theta_p=4.0, tau="inf")
        w = self.mk(ctl, chunk=64)
        L, S = w.req("long", 1000, max_new=50), w.req("short", 150, max_new=2)
        L._pdmux_pb_deadline = 100.0                             # roomy SLO: S is the urgent one
        w.add(L)
        w.step()
        w.t = 0.05
        w.add(S)
        w.step()
        self.assertIs(ctl.parked, L)
        import types
        fake = types.ModuleType("sglang.srt.managers.schedule_batch")
        fake.FINISH_ABORT = lambda: "ABORT"
        saved = {k: sys.modules.get(k) for k in ("sglang", "sglang.srt", "sglang.srt.managers", "sglang.srt.managers.schedule_batch")}
        try:
            for k in ("sglang", "sglang.srt", "sglang.srt.managers"):
                sys.modules.setdefault(k, types.ModuleType(k))
            sys.modules["sglang.srt.managers.schedule_batch"] = fake
            ctl.on_abort(SimpleNamespace(rid="lo", abort_all=False))
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        self.assertEqual(L.to_finish, "ABORT")
        self.assertEqual(ctl.c["aborted_parked"], 1)
        # drives to completion: the aborted request finishes right after its last chunk
        for _ in range(500):
            if w.step() is None:
                break
        self.assertIn("long", w.done)
        self.assertEqual(len(L.output_ids), 1)

    def cap_world(self, ns=None):
        ctl = controller(theta_p=50.0, tau="inf")
        w = self.mk(ctl, ns=ns, cap=3, chunk=64, kv=100000)
        L = w.req("long", 2000, max_new=2, arrival=0.0)
        L.time_stats.scheduler_recv_time = 0.0
        L._pdmux_pb_deadline = 1e9                              # never urgent itself
        arr = [(0.0, L)] + [(0.05 + 0.03 * i, w.req(f"u{i}", 20, max_new=200)) for i in range(4)]
        return w, ctl, arr

    def test_C10_parked_seat_counts_under_cap(self):
        w, ctl, arr = self.cap_world()
        w.run(arr)
        self.assertGreaterEqual(ctl.c["park_urgent"], 1, ctl.c)
        self.assertGreaterEqual(ctl.c["resume_parked"], 1, ctl.c)

    def test_C11b_mixed_chunk_only_in_order_only_mode(self):
        """harness audit r1 B-1: --enable-mixed-chunk passes validate() only for PB=1, MAX_PARKED=0 without GATE/COST/COST_LOG."""
        ok = controller(pb=True, max_parked=0)
        w = self.mk(ok)
        w.s.is_mixed_chunk = True
        w.add(w.req("a", 10))
        w.s._get_new_batch_prefill_raw(None)                     # no raise
        self.assertTrue(ok._validated)
        for kw in (dict(pb=True), dict(pb=True, gate=True), dict(pb=False, gate=True), dict(pb=True, gate=True, max_parked=0)):
            ctl = controller(**kw)
            w = self.mk(ctl)
            w.s.is_mixed_chunk = True
            w.add(w.req("a", 10))
            with self.assertRaises(RuntimeError, msg=str(kw)):
                w.s._get_new_batch_prefill_raw(None)

    def test_C11_validation_fails_fast(self):
        for attr, val in (("enable_overlap", True), ("is_mixed_chunk", True), ("tp_size", 2), ("pp_size", 2),
                          ("enable_lora", True), ("_pdmux_test_retract", True)):
            ctl = controller()
            w = self.mk(ctl)
            setattr(w.s, attr, val)
            w.add(w.req("a", 10))
            with self.assertRaises(RuntimeError, msg=attr):
                w.s._get_new_batch_prefill_raw(None)
        for sa_attr, val in (("enable_pdmux", True), ("schedule_policy", "lpm"), ("mamba_scheduler_strategy", "extra_buffer")):
            ctl = controller()
            w = self.mk(ctl)
            setattr(w.s.server_args, sa_attr, val)
            w.add(w.req("a", 10))
            with self.assertRaises(RuntimeError, msg=sa_attr):
                w.s._get_new_batch_prefill_raw(None)
        ctl = controller()
        w = self.mk(ctl)
        w.s.server_args.mamba_scheduler_strategy = "no_buffer"
        w.add(w.req("a", 10))
        self.assertIsNotNone(w.s._get_new_batch_prefill_raw(None))

    def test_C8_is_fully_idle_sees_parked(self):
        ctl = controller()
        w = self.mk(ctl)
        self.assertTrue(w.s.is_fully_idle())
        ctl.parked = w.req("p", 10)
        self.assertFalse(w.s.is_fully_idle())
        ctl.parked = None

    def stress(self, mode_kw, seeds=range(40), mut=None):
        fails = []
        for seed in seeds:
            rng = random.Random(1000 + seed)
            ctl = controller(**mode_kw)
            if mut:
                mut(ctl)
            w = self.mk(ctl, cap=rng.choice([3, 5, 8]), kv=rng.choice([1500, 3000, 20000]), chunk=rng.choice([32, 64, 128]),
                        mamba=None)
            arr = []
            for i in range(rng.randrange(8, 30)):
                n = rng.choice([4, 20, 60, 150, 500, 900])
                arr.append((rng.uniform(0, 4), w.req(f"r{i}", n, max_new=rng.choice([1, 3, 10, 40]))))
            try:
                w.run(arr)
            except AssertionError as e:
                fails.append((seed, str(e)[:120]))
        return fails

    def test_C9_stress_pb(self):
        self.assertEqual(self.stress(dict(pb=True, theta_p=4.0, tau=0.0)), [])
        self.assertEqual(self.stress(dict(pb=True, theta_p=50.0, tau="inf")), [])

    def test_C9_stress_n6_pd(self):
        self.assertEqual(self.stress(dict(pb=False, gate=True, theta_g=0.1)), [])
        self.assertEqual(self.stress(dict(pb=True, gate=True, theta_p=50.0, tau="inf", theta_g=0.5)), [])

    def test_C9_stress_is_not_vacuous(self):
        tot = {"park_urgent": 0, "resume_yield": 0, "resume_parked": 0, "resume_trivial": 0, "refuse_k": 0}
        for seed in range(40):
            rng = random.Random(1000 + seed)
            ctl = controller(theta_p=50.0, tau="inf")
            w = self.mk(ctl, cap=rng.choice([3, 5, 8]), kv=rng.choice([1500, 3000, 20000]), chunk=rng.choice([32, 64, 128]))
            arr = [(rng.uniform(0, 4), w.req(f"r{i}", rng.choice([4, 20, 60, 150, 500, 900]), max_new=rng.choice([1, 3, 10, 40])))
                   for i in range(rng.randrange(8, 30))]
            w.run(arr)
            for k in tot:
                tot[k] += ctl.c[k]
        for k, v in tot.items():
            self.assertGreater(v, 0, (k, tot))


# ----------------------------------------------------------------------------------------------- D. mutations
@unittest.skipUnless(HAVE_ENGINE, "no local SGLang tree / torch")
class TestMutations(unittest.TestCase):
    """Each mutant must make a scenario fail that the unmutated code passes."""

    def _stress(self, kw, mut=None, seeds=range(40)):
        return TestEngineScenarios("test_C8_is_fully_idle_sees_parked").stress(kw, seeds=seeds, mut=mut)

    def test_held_slot_dropped(self):
        w, ctl, arr = TestEngineScenarios("test_C8_is_fully_idle_sees_parked").cap_world()
        ctl.held_slots = lambda adder: 0
        with self.assertRaises(AssertionError):
            w.run(arr)

    def test_reservation_dropped(self):
        def mut(c):
            c.reserve = lambda adder: None
        self.assertEqual(self._stress(dict(theta_p=4.0, tau=0.0)), [])
        self.assertNotEqual(self._stress(dict(theta_p=4.0, tau=0.0), mut), [])

    def test_forced_resume_dropped(self):
        ctl = controller(theta_p=4.0, tau="inf")
        ctl.after_loop = lambda adder, s: None
        w = World(NS_P, controller=ctl, chunk=64, kv=1100)
        with self.assertRaises(AssertionError):
            w.run([(0.0, w.req("long", 1000, max_new=2)), (0.05, w.req("short", 60, max_new=40))])

    def test_parked_through_add_one_req(self):
        # resuming the parked request as a NEW request (add_one_req) takes a second radix lock
        def mut(c):
            orig = c._add_parked

            def add_parked(adder, s, forced):
                req = c.parked
                adder._req_inc_lock_ref(req)
                return orig(adder, s, forced)
            c._add_parked = add_parked
        self.assertNotEqual(self._stress(dict(theta_p=50.0, tau="inf"), mut), [])

    def test_infeasible_guard_dropped(self):
        def mut(c):
            orig = c.before_admission

            def ba(s):
                real = s.get_num_allocatable_reqs
                s.get_num_allocatable_reqs = lambda bs: 99
                try:
                    return orig(s)
                finally:
                    del s.get_num_allocatable_reqs
            c.before_admission = ba
        ctl = controller(theta_p=4.0, tau="inf")
        mut(ctl)
        w = World(NS_P, controller=ctl, cap=3, chunk=64)
        arr = [(0.0, w.req("d1", 5, max_new=400)), (0.0, w.req("d2", 5, max_new=400)), (0.01, w.req("long", 1000, max_new=2)),
               (0.3, w.req("short", 10, max_new=2))]
        w.run(arr)
        self.assertEqual(ctl.c["refuse_infeasible"], 0)
        self.assertGreaterEqual(ctl.c["resume_trivial"] + ctl.c["resume_forced"], 1)   # the futile park shows up

    @unittest.skipIf(SIM is None, "sealed simulator not in this checkout")
    def test_urgent_counts_decoding_requests(self):
        P, _ = SIM
        orig = pp.urgent

        def bad(cfg, cands, now, exclude=None):
            best = None
            for v in cands:
                if v.rid == exclude:
                    continue
                s = pp.slack(cfg, v, now)
                if s < -cfg.tau:
                    continue
                if best is None or s < best[0]:
                    best = (s, v)
            return best
        pp.urgent = bad
        try:
            with self.assertRaises(AssertionError):
                TestParityWithSimulator("test_pause_rule").test_pause_rule()
        finally:
            pp.urgent = orig

    def test_patch_cap_term_removed(self):
        text = PATCHED_TEXT.replace(
            "self.get_num_allocatable_reqs(running_bs) - (\n                0 if _pdmux_pb is None else _pdmux_pb.held_slots(adder)\n            ):",
            "self.get_num_allocatable_reqs(running_bs) - (\n                0\n            ):")
        self.assertNotEqual(text, PATCHED_TEXT)
        ns = build_ns(text)
        w, ctl, arr = TestEngineScenarios("test_C8_is_fully_idle_sees_parked").cap_world(ns=ns)
        with self.assertRaises(AssertionError):
            w.run(arr)


# ----------------------------------------------------------------------------------------------- E. build wiring
class TestStaticWiring(unittest.TestCase):
    def test_sync_block(self):
        t = SYNC.read_text()
        self.assertIn('preempt_engine="${PDMUX_PREEMPT_ENGINE:-0}"', t)
        arm1 = t.split('case "${preempt_engine}" in', 1)[1].split("esac", 1)[0]
        one, rest = arm1.split("  0)", 1)
        self.assertIn("preempt_pb_scheduler.patch", t)
        self.assertIn('patch --forward --batch -p1 -d "${runtime_python}" < "${preempt_patch}"', one)
        self.assertNotIn("patch --forward", rest)
        self.assertIn("exit 5", rest)
        # the module is not in the default install loop nor in the 30-entry manifest
        loop = t.split('for source in', 1)[1].split("done", 1)[0]
        self.assertNotIn("preempt_pb", loop)
        block = t.split("sha256sum \\\n", 1)[1].split('> "${manifest_tmp}"', 1)[0]
        self.assertNotIn("preempt_pb", block)
        self.assertNotIn("PDMUX_PREEMPT_ENGINE", (ENG / "scripts/vessl/install_runtime.sh").read_text())

    def test_patch_hunks_guarded(self):
        body = PATCH.read_text().split("--- a/", 1)[1]
        added = [l[1:] for l in body.splitlines() if l.startswith("+") and not l.startswith("+++")]
        removed = [l[1:] for l in body.splitlines() if l.startswith("-") and not l.startswith("---")]
        self.assertEqual(len(removed), 2)              # the loop header and the cap line, both replaced
        self.assertIn("        for req in self.waiting_queue:", removed)
        code = [l for l in added if l.strip() and not l.strip().startswith("#")]
        self.assertTrue(any("maybe_create_preempt_controller" in l for l in code))


def _git_tree():
    return RUNTIME if (RUNTIME / "sglang/srt/managers/scheduler.py").exists() else None


@unittest.skipUnless(_git_tree() is not None and shutil.which("patch"), "no local engine tree")
class TestBuildOptIn(unittest.TestCase):
    """sync_engine_tree.sh on a scratch copy of the managers/ + multiplex/ files it touches."""

    def _tree(self, src):
        d = Path(tempfile.mkdtemp())
        shutil.copytree(src, d / "python", symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        return d

    def _sync(self, tree, val):
        env = {k: v for k, v in os.environ.items() if not k.startswith("PDMUX_")}
        env.update(SGLANG_ENGINE_DEV=str(tree / "python"), PDMUX_SYNC_LOCK=str(tree / "lock"))
        if val is not None:
            env["PDMUX_PREEMPT_ENGINE"] = val
        return subprocess.run(["bash", str(SYNC), str(tree / "m.sha256")], env=env, capture_output=True, text=True)

    @classmethod
    def setUpClass(cls):
        if "maybe_create_preempt_controller" in SCHED_PY_DEFAULT.read_text():
            raise unittest.SkipTest("installed tree is the opt-in build")

    def test_default_unset_and_zero_change_nothing(self):
        for val in (None, "0"):
            t = self._tree(RUNTIME)
            before = (t / "python/sglang/srt/managers/scheduler.py").read_bytes()
            r = self._sync(t, val)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((t / "python/sglang/srt/managers/scheduler.py").read_bytes(), before)
            self.assertFalse((t / "python/sglang/srt/multiplex/preempt_pb.py").exists())
            self.assertFalse((t / "m.sha256.preempt_engine").exists())
            shutil.rmtree(t)

    def test_opt_in_then_refusal(self):
        t = self._tree(RUNTIME)
        r = self._sync(t, "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("maybe_create_preempt_controller", (t / "python/sglang/srt/managers/scheduler.py").read_text())
        self.assertEqual((t / "python/sglang/srt/multiplex/preempt_pb.py").read_bytes(), MOD_PY.read_bytes())
        lab = (t / "m.sha256.preempt_engine").read_text()
        self.assertIn("preempt_engine=1", lab)
        r2 = self._sync(t, "1")                        # idempotent
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertEqual(self._sync(t, None).returncode, 5)
        self.assertEqual(self._sync(t, "0").returncode, 5)
        self.assertEqual(self._sync(t, "2").returncode, 2)
        # patch reverses exactly
        rr = subprocess.run(["patch", "--reverse", "--batch", "-p1", "-d", str(t / "python")], input=PATCH.read_bytes(),
                            capture_output=True)
        self.assertEqual(rr.returncode, 0)
        self.assertEqual((t / "python/sglang/srt/managers/scheduler.py").read_bytes(), SCHED_PY_DEFAULT.read_bytes())
        shutil.rmtree(t)


if __name__ == "__main__":
    unittest.main()
