"""CPU gate for the layerchunk engine (src/multiplex/layerchunk.py + src/patches/layerchunk_{scheduler,tp_worker}.patch).

NO GPU.  Nothing here says the grid is numerically neutral or that it helps (design sec 6 = GPU gate, NOT RUN).  What is pinned:

  A. Configuration: runtime off -> no controller; every knob without PDMUX_LAYERCHUNK=1 raises; plan / force / lead parsing;
     E3 refused; mutation switches refused without the gate env; E2 + preempt_pb policy flags refused.
  B. Boot refusals (validate) and per-batch refusals.
  C. The engine's own Scheduler.get_next_batch_to_run / run_batch / process_batch_result / abort_request / pause_generation
     (AST-cut from scheduler.py with the tracked patch applied) and the real TpModelWorker.forward_batch_split_prefill
     (AST-cut from tp_worker.py with its patch), driven by a fake world that runs the event_loop_normal body:
       C0  I1: controller None on the patched tree == the UNPATCHED tree, event for event.
       C1  plan 56 (control arm) = the stock schedule, every chunk through the split path as ONE cell.
       C2  plan 14,28,42: four cells per chunk back to back; between cells no stash / filter / merge / admission (I2, I6);
           one sample and one process_batch_result_prefill per chunk (I5).
       C3  E2 forced interleave: D decode iterations at the stop, resumed cell reinit=True, the next one False (I3);
           metadata owner check of the fake attention backend is clean.
       C4  abort of an in-flight request while cur_batch is the interleaved decode batch (I4); pause refusal.
       C5  retract in an interleaved decode never sees the in-flight request (I6).
       C6  lead limit with a fake event backend; per-cell records.
  D. Mutations (lesson 53): each must FAIL a check the unmutated code passes (no reinit -> stale metadata; stash-skip off ->
     stash between cells; head hook removed -> admission between cells; I5 hook removed -> prefill result per cell).
"""
from __future__ import annotations

import ast
import enum as _enum
import importlib.util
import logging as _logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap as _textwrap
import time as _time
import unittest
from contextlib import contextmanager as _contextmanager
from pathlib import Path
from types import SimpleNamespace

ENG = Path(__file__).resolve().parents[1]
MOD_PY = ENG / "src" / "multiplex" / "layerchunk.py"
PB_PY = ENG / "src" / "multiplex" / "preempt_pb.py"
SCHED_PATCH = ENG / "src" / "patches" / "layerchunk_scheduler.patch"
TPW_PATCH = ENG / "src" / "patches" / "layerchunk_tp_worker.patch"
RUNTIME = Path(os.environ.get("SGLANG_ENGINE_DEV") or os.path.join(
    os.environ.get("PDMUX_ROOT", str(Path(__file__).resolve().parents[4])), "sglang_engine_dev", "python"))
SRT = RUNTIME / "sglang" / "srt"
SCHED_PY = SRT / "managers" / "scheduler.py"
TPW_PY = SRT / "managers" / "tp_worker.py"
FBI_PY = SRT / "model_executor" / "forward_batch_info.py"
MARK = "maybe_create_layerchunk_controller"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load("layerchunk_under_test", MOD_PY)


def on_env(**kw):
    env = {"PDMUX_LAYERCHUNK": "1"}
    for k, v in kw.items():
        env["PDMUX_LAYERCHUNK_" + k.upper()] = str(v)
    return env


# ============================================================================================ A. configuration
class TestConfig(unittest.TestCase):
    def test_off_means_none(self):
        self.assertIsNone(lc.LayerChunkConfig.from_env({}))
        self.assertIsNone(lc.LayerChunkConfig.from_env({"PDMUX_LAYERCHUNK": "0"}))
        # the BUILD flag shares the prefix and is not a runtime knob
        self.assertIsNone(lc.LayerChunkConfig.from_env({"PDMUX_LAYERCHUNK_ENGINE": "1"}))
        self.assertIsNone(maybe_create(None, {}))

    def test_knob_without_runtime_flag_raises(self):
        for k in ("PLAN", "LEAD", "FORCE", "LOG", "MUT_NO_REINIT", "MUTATION_GATE", "DECODE_GATE"):
            with self.assertRaises(ValueError, msg=k):
                lc.LayerChunkConfig.from_env({"PDMUX_LAYERCHUNK_" + k: "1"})

    def test_bad_values(self):
        bad = [{"PDMUX_LAYERCHUNK": "2"}, on_env(plan="28,14"), on_env(plan="0,28"), on_env(plan="a,b"),
               on_env(plan="every:0"), on_env(lead="-1"), on_env(force="last:28"), on_env(force="x:28:1"),
               on_env(force="last:28:0"), on_env(log_gpu="1"), on_env(typo="1"), on_env(decode_gate="1")]
        for env in bad:
            with self.assertRaises(ValueError, msg=str(env)):
                lc.LayerChunkConfig.from_env(env)

    def test_plan_cells(self):
        P = lc.LayerPlan.parse
        self.assertEqual(P("56").cells(56), ((0, 56),))
        self.assertEqual(P("full").cells(56), ((0, 56),))
        self.assertEqual(P("").cells(56), ((0, 56),))
        self.assertEqual(P("14,28,42").cells(56), ((0, 14), (14, 28), (28, 42), (42, 56)))
        self.assertEqual(P("every:20").cells(56), ((0, 20), (20, 40), (40, 56)))
        self.assertEqual(len(P("every:1").cells(56)), 56)
        with self.assertRaises(ValueError):
            P("57").cells(56)

    def test_mutations_need_gate_env(self):
        with self.assertRaises(ValueError):
            lc.LayerChunkConfig.from_env(on_env(plan="28", force="all:28:1", mut_no_reinit="1"))
        with self.assertRaises(ValueError):
            lc.LayerChunkConfig.from_env(on_env(plan="28", mut_no_stash_skip="1"))
        with self.assertRaises(ValueError):                                   # gate without a mutation
            lc.LayerChunkConfig.from_env(on_env(plan="28", mutation_gate="1"))
        with self.assertRaises(ValueError):                                   # no-reinit without an interleave
            lc.LayerChunkConfig.from_env(on_env(plan="28", mut_no_reinit="1", mutation_gate="1"))
        c = lc.LayerChunkConfig.from_env(on_env(plan="28", force="all:28:1", mut_no_reinit="1", mutation_gate="1"))
        self.assertTrue(c.mut_no_reinit)
        c = lc.LayerChunkConfig.from_env(on_env(plan="28", mut_no_stash_skip="1", mutation_gate="1"))
        self.assertTrue(c.mut_no_stash_skip)
        with self.assertRaises(ValueError):                                   # stash mutation on a one-cell plan
            lc.LayerChunkController(lc.LayerChunkConfig.from_env(
                on_env(plan="56", mut_no_stash_skip="1", mutation_gate="1")), 56)

    def test_e2_refused_with_preempt_policy_flags(self):
        for pe in ("PDMUX_PREEMPT_PB", "PDMUX_PREEMPT_GATE"):
            env = on_env(plan="28", force="last:28:1")
            env[pe] = "1"
            with self.assertRaises(ValueError, msg=pe):
                lc.LayerChunkConfig.from_env(env)
            env2 = on_env(plan="28")               # E1 with preempt is allowed (chunk axis = preempt_pb)
            env2[pe] = "1"
            self.assertIsNotNone(lc.LayerChunkConfig.from_env(env2))

    def test_preempt_env_names_pinned(self):
        pb = _load("preempt_pb_for_layerchunk_test", PB_PY)
        self.assertEqual(lc.PREEMPT_POLICY_ENVS, (pb.ENV_PB, pb.ENV_GATE))
        self.assertTrue(callable(pb.decode_urgent))      # the E3 import target exists (E3 itself is not in this build)

    def test_force_layer_must_be_interior_cut(self):
        for force in ("all:20:1", "all:56:1"):
            with self.assertRaises(ValueError):
                lc.LayerChunkController(lc.LayerChunkConfig.from_env(on_env(plan="14,28,42", force=force)), 56)
        lc.LayerChunkController(lc.LayerChunkConfig.from_env(on_env(plan="14,28,42", force="all:28:1")), 56)

    def test_lead_needs_events(self):
        with self.assertRaises(ValueError):
            lc.LayerChunkController(lc.LayerChunkConfig.from_env(on_env(plan="28", lead="1")), 56)

    def test_env_names_in_one_block(self):
        src = MOD_PY.read_text()
        names = sorted(set(re.findall(r'"(PDMUX_LAYERCHUNK[A-Z_]*)"', src)))
        block = src.split("# ------------------------------------------------------------------ configuration", 1)[0]
        self.assertGreaterEqual(len(names), 11)
        for n in names:
            self.assertIn(f'"{n}"', block, n)


# ============================================================================================ B. refusals
def server(**over):
    sa = SimpleNamespace(enable_pdmux=False, schedule_policy="fcfs", mamba_scheduler_strategy="no_buffer",
                         enable_dp_attention=False)
    model = SimpleNamespace(forward_split_prefill=lambda *a, **k: None)
    s = SimpleNamespace(server_args=sa, tp_size=1, dp_size=1, pp_size=1, attn_cp_size=1, enable_overlap=False,
                        is_mixed_chunk=False, enable_dynamic_chunking=False, spec_algorithm=SimpleNamespace(is_none=lambda: True),
                        enable_hierarchical_cache=False, enable_lora=False, enable_priority_scheduling=False,
                        enable_priority_preemption=False, dllm_config=None, enable_hisparse=False,
                        disaggregation_mode=SimpleNamespace(name="NULL"), use_ngram_embedding=False, is_generation=True,
                        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)), _pdmux_pb=None,
                        model_config=SimpleNamespace(num_hidden_layers=56), tp_rank=0)
    for k, v in over.items():
        if k.startswith("sa_"):
            setattr(sa, k[3:], v)
        else:
            setattr(s, k, v)
    return s


def maybe_create(s, env):
    cfg = lc.LayerChunkConfig.from_env(env)
    if cfg is None:
        return None
    ctl = lc.LayerChunkController(cfg, s.model_config.num_hidden_layers)
    ctl.validate(s)
    return ctl


class TestRefusals(unittest.TestCase):
    def test_validate(self):
        env = on_env(plan="28")
        maybe_create(server(), env)
        cases = dict(tp_size=2, dp_size=2, pp_size=2, attn_cp_size=2, enable_overlap=True, is_mixed_chunk=True,
                     enable_dynamic_chunking=True, spec_algorithm=SimpleNamespace(is_none=lambda: False),
                     enable_hierarchical_cache=True, enable_lora=True, enable_priority_scheduling=True,
                     enable_priority_preemption=True, dllm_config=object(), enable_hisparse=True,
                     disaggregation_mode=SimpleNamespace(name="PREFILL"), use_ngram_embedding=True, is_generation=False,
                     sa_enable_pdmux=True, sa_schedule_policy="lpm", sa_mamba_scheduler_strategy="extra_buffer",
                     sa_enable_dp_attention=True,
                     tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace())))
        for k, v in cases.items():
            with self.assertRaises(RuntimeError, msg=k):
                maybe_create(server(**{k: v}), env)

    def test_e2_refused_with_live_preempt_controller(self):
        with self.assertRaises(RuntimeError):
            maybe_create(server(_pdmux_pb=object()), on_env(plan="28", force="all:28:1"))
        maybe_create(server(_pdmux_pb=object()), on_env(plan="28"))

    def test_env_refusals_read_by_validate(self):
        for var in ("SGLANG_TEST_RETRACT", "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY"):
            old = os.environ.get(var)
            os.environ[var] = "1"
            try:
                with self.assertRaises(RuntimeError, msg=var):
                    maybe_create(server(), on_env(plan="28"))
            finally:
                if old is None:
                    os.environ.pop(var)
                else:
                    os.environ[var] = old

    def test_batch_refusals(self):
        ctl = maybe_create(server(), on_env(plan="28"))
        FM = _fm()
        for k, v in (("return_logprob", True), ("is_prefill_only", True), ("has_grammar", True),
                     ("return_hidden_states", True), ("input_embeds", object()), ("multimodal_inputs", [object()])):
            b = SimpleNamespace(forward_mode=FM.EXTEND, chunked_req=None, return_logprob=False, is_prefill_only=False,
                                has_grammar=False, return_hidden_states=False, input_embeds=None, multimodal_inputs=[None])
            setattr(b, k, v)
            with self.assertRaises(RuntimeError, msg=k):
                ctl.on_batch_formed(None, b)
            self.assertIsNone(ctl.active)
        with self.assertRaises(RuntimeError):
            ctl.on_batch_formed(None, SimpleNamespace(forward_mode=FM.MIXED))
        d = SimpleNamespace(forward_mode=FM.DECODE)
        self.assertIs(ctl.on_batch_formed(None, d), d)
        self.assertIsNone(ctl.active)


# ============================================================================================ C. engine code on a fake world
def _node_lines(lines, node):
    first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return "\n".join(lines[first - 1: node.end_lineno]) + "\n"


def extract_methods(text, cls, names):
    lines = text.splitlines()
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            got = {f.name: _textwrap.dedent(_node_lines(lines, f)) for f in node.body
                   if isinstance(f, ast.FunctionDef) and f.name in names}
            missing = set(names) - set(got)
            if missing:
                raise LookupError(missing)
            return got
    raise LookupError(cls)


def extract_class(text, name):
    lines = text.splitlines()
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return _node_lines(lines, node)
    raise LookupError(name)


def _apply(text, rel, patch):
    d = tempfile.mkdtemp()
    tgt = Path(d) / rel
    tgt.parent.mkdir(parents=True)
    tgt.write_text(text)
    r = subprocess.run(["patch", "--forward", "--batch", "--fuzz=0", "-p1", "-d", d], input=patch.read_bytes(),
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("patch failed: " + r.stdout.decode() + r.stderr.decode())
    out = tgt.read_text()
    shutil.rmtree(d)
    return out


HAVE_ENGINE = SCHED_PY.exists() and TPW_PY.exists() and FBI_PY.exists() and shutil.which("patch") is not None
if HAVE_ENGINE:
    _S = SCHED_PY.read_text()
    _T = TPW_PY.read_text()
    if MARK in _S:
        SCHED_P, SCHED_U = _S, None
        TPW_P = _T
    else:
        SCHED_U = _S
        SCHED_P = _apply(_S, "sglang/srt/managers/scheduler.py", SCHED_PATCH)
        TPW_P = _apply(_T, "sglang/srt/managers/tp_worker.py", TPW_PATCH)

_FM = None


def _fm():
    """The engine's ForwardMode (AST-cut from forward_batch_info.py), or a minimal stand-in without a local tree."""
    global _FM
    if _FM is None:
        if FBI_PY.exists():
            ns = {"IntEnum": _enum.IntEnum, "auto": _enum.auto}
            exec(compile("from __future__ import annotations\n" + extract_class(FBI_PY.read_text(), "ForwardMode"),
                         str(FBI_PY), "exec"), ns)
            _FM = ns["ForwardMode"]
        else:
            _FM = _enum.IntEnum("ForwardMode", "EXTEND DECODE MIXED IDLE SPLIT_PREFILL")
    return _FM


SCHED_METHODS = ("get_next_batch_to_run", "run_batch", "process_batch_result", "abort_request", "pause_generation")


class DisaggregationMode(_enum.Enum):
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"


class FINISH_ABORT:
    def __init__(self, *a, **k):
        self.args = a


def build_sched_cls(text):
    FM = _fm()
    ns = {"__name__": "engine_under_test", "ForwardMode": FM, "DisaggregationMode": DisaggregationMode,
          "FINISH_ABORT": FINISH_ABORT, "logger": _logging.getLogger("engine_under_test"), "time": _time,
          "set_schedule_time_batch": lambda b: None, "set_time_batch": lambda reqs, f: None,
          "AbortReq": lambda **k: SimpleNamespace(**k), "TEST_RETRACT": False}
    meth = extract_methods(text, "Scheduler", SCHED_METHODS)
    body = "".join(_textwrap.indent(m, "    ") for m in meth.values())
    exec(compile("from __future__ import annotations\nclass EngineScheduler:\n" + body, "<scheduler.py extracted>", "exec"), ns)
    return ns["EngineScheduler"]


def build_tpw_cls(text, log):
    class ForwardBatch:
        @staticmethod
        def init_new(mwb, mr):
            log.append(("fb_init", tuple(r.rid for r in mwb.batch.reqs)))
            return SimpleNamespace(split_index=0, hidden_states=FakeTensor(mwb.batch.tokens * 4096),
                                   residual=FakeTensor(mwb.batch.tokens * 4096), batch=mwb.batch)

    class GenerationBatchResult:
        def __init__(self, logits_output=None, can_run_cuda_graph=False, expert_distribution_metrics=None, **k):
            self.logits_output = logits_output
            self.can_run_cuda_graph = can_run_cuda_graph
            self.next_token_ids = None
            self.copy_done = None

    ns = {"__name__": "tpw_under_test", "ForwardBatch": ForwardBatch, "GenerationBatchResult": GenerationBatchResult}
    meth = extract_methods(text, "TpModelWorker", ("forward_batch_split_prefill",))
    exec(compile("from __future__ import annotations\nclass EngineTpWorker:\n" + _textwrap.indent(
        meth["forward_batch_split_prefill"], "    "), "<tp_worker.py extracted>", "exec"), ns)
    return ns["EngineTpWorker"], GenerationBatchResult


class FakeTensor:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n

    def element_size(self):
        return 2


class FakeReq:
    def __init__(self, rid, L, max_new):
        self.rid, self.L, self.max_new = rid, L, max_new
        self.prefilled = 0
        self.extend = 0
        self.output_ids = []
        self.to_finish = None
        self._finished = False
        self.mamba_pool_idx = None

    def finished(self):
        return self._finished


class FakeBatch:
    def __init__(self, reqs, mode, chunked_req=None):
        self.reqs = list(reqs)
        self.forward_mode = mode
        self.chunked_req = chunked_req
        self.split_index = 0
        self.split_prefill_finished = False
        self.split_forward_count = 1
        self.split_forward_batch = None
        self.seq_lens_cpu_cache = None
        self.return_logprob = False
        self.is_prefill_only = False
        self.has_grammar = False
        self.return_hidden_states = False
        self.input_embeds = None
        self.multimodal_inputs = [None] * len(self.reqs)
        self.batch_is_full = False
        self.output_ids = None
        self.seq_lens_cpu = "cpu"
        self.tokens = sum(r.extend for r in self.reqs)

    def is_empty(self):
        return not self.reqs

    def batch_size(self):
        return len(self.reqs)

    def filter_batch(self, chunked_req_to_exclude=None, v1_spec_info_filtered=False):
        ex = set(map(id, chunked_req_to_exclude or []))
        self.reqs = [r for r in self.reqs if not r.finished() and id(r) not in ex]

    def merge_batch(self, other):
        self.reqs += other.reqs

    def get_model_worker_batch(self, seq_lens_cpu_cache=None):
        return SimpleNamespace(batch=self, forward_mode=self.forward_mode, seq_lens_cpu=seq_lens_cpu_cache or self.seq_lens_cpu)

    def is_dllm(self):
        return False


class FakeEvents:
    def __init__(self, log):
        self.log, self.n = log, 0

    def record(self, timing=False):
        self.n += 1
        e = SimpleNamespace(id=self.n, timing=timing)
        self.log.append(("ev_record", e.id))
        return e

    def wait(self, e):
        self.log.append(("ev_wait", e.id))

    def done(self, e):
        return True

    def elapsed_ms(self, a, b):
        return 1.0


class World:
    """event_loop_normal body around the extracted engine methods.  Chunked prefill: one request per prefill batch, C tokens
    per chunk (the admission itself is faked; it is not what is tested here).  The fake attention backend has ONE metadata
    owner, overwritten by every decode forward and by every metadata init (design sec 1: one backend shared with the decode
    graph runner)."""

    L = 56

    def __init__(self, patched=True, env=None, chunk=100, events=False, sink=None):
        FM = self.FM = _fm()
        self.log = []
        cls = build_sched_cls(SCHED_P if patched else SCHED_U)
        TpW, GBR = build_tpw_cls(TPW_P, self.log)
        world = self

        class Sched(cls):
            def _abort_on_waiting_timeout(self):
                pass

            def _abort_on_running_timeout(self):
                pass

            def stash_chunked_request(self, req):
                world.log.append(("stash", req.rid, world.inflight_cells()))

            def get_new_batch_prefill(self):
                if self.chunked_req is not None:
                    req = self.chunked_req
                elif self.waiting_queue:
                    req = self.waiting_queue.pop(0)
                else:
                    return None
                req.extend = min(world.chunk, req.L - req.prefilled)
                more = req.prefilled + req.extend < req.L
                self.chunked_req = req if more else None
                world.log.append(("admit", req.rid, req.prefilled, req.extend, world.inflight_cells()))
                return FakeBatch([req], FM.EXTEND, chunked_req=self.chunked_req)

            def update_running_batch(self, batch):
                batch.filter_batch()
                if world.retract_next and batch.reqs:
                    r = batch.reqs.pop()
                    world.log.append(("retract", r.rid))
                    self.waiting_queue.append(r)
                    world.retract_next = False
                world.log.append(("decode_prep", tuple(r.rid for r in batch.reqs)))
                batch.forward_mode = FM.DECODE
                return batch

            def maybe_prepare_mlp_sync_batch(self, b, need_sync=False):
                return b

            def _maybe_prepare_ngram_embedding(self, b):
                return b

            def _profile_batch_predicate(self, b):
                pass

            @_contextmanager
            def record_forward_metrics(self, b):
                yield

            def update_cache_from_scheduler(self, b, r):
                pass

            def process_batch_result_prefill(self, batch, result):
                world.log.append(("prefill_result", tuple(r.rid for r in batch.reqs), batch.forward_mode.name))
                for r in batch.reqs:
                    r.prefilled += r.extend
                    if r.prefilled == r.L:
                        r.output_ids.append(len(r.output_ids))
                        if r.to_finish is not None or len(r.output_ids) >= r.max_new:
                            r._finished = True
                            world.done.append(r.rid)

            def process_batch_result_decode(self, batch, result):
                world.log.append(("decode_result", tuple(r.rid for r in batch.reqs)))
                for r in batch.reqs:
                    if r.finished():
                        continue
                    r.output_ids.append(len(r.output_ids))
                    if r.to_finish is not None or len(r.output_ids) >= r.max_new:
                        r._finished = True
                        world.done.append(r.rid)

            def log_batch_result_stats(self, b, r):
                pass

            def _maybe_clear_mm_inputs(self, b):
                pass

            def maybe_send_health_check_signal(self):
                pass

        class ModelRunner:
            def forward(self, fb, reinit_attn_backend=False, split_forward_count=1, **k):
                if fb.split_index == 0 or reinit_attn_backend:
                    world.meta_owner = id(fb)
                if world.meta_owner != id(fb):
                    world.log.append(("STALE_METADATA", fb.split_index))
                nxt = min(fb.split_index + split_forward_count, World.L)
                world.log.append(("layers", tuple(r.rid for r in fb.batch.reqs), fb.split_index, nxt,
                                  bool(reinit_attn_backend)))
                fb.split_index = nxt
                return SimpleNamespace(logits_output=("logits" if nxt == World.L else None), can_run_graph=False,
                                       expert_distribution_metrics=None)

            def sample(self, logits, mwb):
                world.log.append(("sample", tuple(r.rid for r in mwb.batch.reqs)))
                return [0] * len(mwb.batch.reqs)

        class ModelWorker:
            def forward_batch_generation(self, wb, **k):
                b = wb.batch
                world.meta_owner = ("decode" if b.forward_mode.name == "DECODE" else "extend", id(b))
                world.log.append(("forward_" + b.forward_mode.name.lower(), tuple(r.rid for r in b.reqs)))
                res = GBR()
                res.next_token_ids = [0] * len(b.reqs)
                return res

        self.chunk = chunk
        self.done = []
        self.meta_owner = None
        self.retract_next = False
        s = self.s = Sched()
        tpw = TpW()
        tpw.model_runner = ModelRunner()
        s.tp_worker = tpw
        s.model_worker = ModelWorker()
        s.running_batch = FakeBatch([], FM.DECODE)
        s.waiting_queue = []
        s.chunked_req = None
        s.last_batch = None
        s.cur_batch = None
        s.dllm_config = None
        s.enable_hisparse = False
        s.require_mlp_sync = False
        s.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        s.forward_ct = 0
        s.forward_sleep_time = None
        s.is_generation = True
        s.enable_overlap = False
        s.enable_pdmux = False
        s.holb_probe = None
        s.server_args = SimpleNamespace(enable_dp_attention=False, elastic_ep_backend=None)
        s.disaggregation_mode = DisaggregationMode.NULL
        s.enable_hicache_storage = False
        s.send_to_tokenizer = SimpleNamespace(send_output=lambda *a, **k: world.log.append(("send", a[0].rid)))
        s.grammar_manager = SimpleNamespace(abort_requests=lambda r: None)
        s._engine_paused = False
        if patched:
            self.ctl = None
            if env is not None:
                cfg = lc.LayerChunkConfig.from_env(env)
                self.ctl = lc.LayerChunkController(cfg, World.L, clock=self._clock,
                                                   events=(FakeEvents(self.log) if events else None), sink=sink)
            s._pdmux_lc = self.ctl
        self._t = 0.0

    def _clock(self):
        self._t += 1.0
        return self._t

    def inflight_cells(self):
        a = getattr(self, "ctl", None) and self.ctl.active
        return None if not a else a.idx

    def add(self, rid, L, max_new):
        r = FakeReq(rid, L, max_new)
        self.s.waiting_queue.append(r)
        return r

    def step(self):
        s = self.s
        batch = s.get_next_batch_to_run()
        s.cur_batch = batch
        if batch:
            result = s.run_batch(batch)
            s.process_batch_result(batch, result)
        else:
            self.log.append(("idle",))
        s.last_batch = batch
        return batch

    def run(self, n=400):
        for _ in range(n):
            if self.step() is None and not self.s.waiting_queue and self.s.running_batch.is_empty():
                break
        return self

    def kinds(self, *names):
        return [e for e in self.log if e[0] in names]


def scenario(w):
    w.add("a", 250, 6)
    w.add("b", 120, 3)
    w.add("c", 60, 9)
    return w.run()


def normalized(log):
    """Drop the forward itself (stock extend forward vs one split cell [0, L)); everything the scheduler decides stays."""
    out = []
    for e in log:
        if e[0] in ("forward_extend", "fb_init", "sample", "ev_record", "ev_wait"):
            continue
        if e[0] == "layers" and (e[2], e[3]) == (0, World.L):
            continue
        out.append(e)
    return out


def violations_i2(w):
    """stash / admission while a chunk is in flight (the World logs the in-flight cell index with both)."""
    return [e for e in w.log if e[0] in ("stash", "admit") and e[-1] is not None]


def decode_then_long(env, n_decode_tokens=50, **kw):
    w = World(env=env, **kw)
    w.add("d", 40, n_decode_tokens)
    for _ in range(50):
        w.step()
        if w.s.running_batch.reqs and w.ctl.active is None and w.s.running_batch.reqs[0].output_ids:
            break
    assert [r.rid for r in w.s.running_batch.reqs] == ["d"], w.log
    w.add("p", 250, 2)
    return w


@unittest.skipUnless(HAVE_ENGINE, "no local engine tree")
class TestEngineScenarios(unittest.TestCase):
    @unittest.skipIf(not HAVE_ENGINE or SCHED_U is None, "installed tree is the opt-in build")
    def test_C0_off_equals_unpatched(self):
        u = scenario(World(patched=False))
        p = scenario(World(patched=True, env=None))
        self.assertEqual(p.log, u.log)
        self.assertEqual(sorted(p.done), ["a", "b", "c"])
        self.assertFalse(any(e[0] == "layers" for e in p.log))

    def test_C1_plan56_is_the_stock_schedule_through_the_split_path(self):
        ref = scenario(World(patched=True, env=None))
        w = scenario(World(env=on_env(plan="56")))
        self.assertEqual(normalized(w.log), normalized(ref.log))
        cells = w.kinds("layers")
        self.assertTrue(cells and all((e[2], e[3], e[4]) == (0, 56, False) for e in cells))
        self.assertEqual(len(w.kinds("sample")), len(cells))
        self.assertEqual(w.ctl.c["chunks"], len(w.kinds("admit")))

    def test_C2_four_cells_back_to_back(self):
        w = scenario(World(env=on_env(plan="14,28,42")))
        self.assertEqual(sorted(w.done), ["a", "b", "c"])
        n_chunks = len(w.kinds("admit"))
        self.assertEqual(n_chunks, 3 + 2 + 1)
        self.assertEqual(len(w.kinds("layers")), 4 * n_chunks)
        self.assertEqual(len(w.kinds("sample")), n_chunks)                       # I5
        self.assertEqual(len(w.kinds("prefill_result")), n_chunks)               # I5
        self.assertFalse(w.kinds("STALE_METADATA"))
        self.assertTrue(all(e[2] == "EXTEND" for e in w.kinds("prefill_result")))  # handed back as EXTEND
        self.assertEqual(violations_i2(w), [])
        # I2 / I6: between the first and the last cell of a chunk only cells happen
        inside = False
        for e in w.log:
            if e[0] == "layers":
                inside = e[3] != World.L
            elif inside:
                self.fail(f"{e} between two cells of one chunk")
        # the first cell inits, the others continue (no reinit without another forward)
        self.assertTrue(all(not e[4] for e in w.kinds("layers")))
        self.assertEqual([e[2:4] for e in w.kinds("layers")[:4]], [(0, 14), (14, 28), (28, 42), (42, 56)])
        # output equality with the stock run: same tokens, same completion order
        ref = scenario(World(patched=True, env=None))
        self.assertEqual(w.done, ref.done)

    def test_C3_forced_interleave_reinit(self):
        w = decode_then_long(on_env(plan="14,28,42", force="all:28:2")).run()
        self.assertEqual(sorted(w.done), ["d", "p"])
        self.assertFalse(w.kinds("STALE_METADATA"))
        p_cells = [e for e in w.log if e[0] == "layers" and e[1] == ("p",)]
        self.assertEqual(len(p_cells), 12)
        for i, e in enumerate(p_cells):
            self.assertEqual(e[4], (e[2] == 28), e)                              # I3: reinit exactly on the resumed cell
        # two decode forwards right after each [14, 28) cell of p, nothing else
        idx = [i for i, e in enumerate(w.log) if e[0] == "layers" and e[1] == ("p",) and e[3] == 28]
        for i in idx:
            seg = [e[0] for e in w.log[i + 1:]]
            nxt = seg.index("layers")
            self.assertEqual([k for k in seg[:nxt] if k not in ("decode_prep",)],
                             ["forward_decode", "decode_result", "forward_decode", "decode_result"])
        self.assertEqual(w.ctl.c["interleaves"], 6)
        self.assertEqual(w.ctl.c["reinits"], 3)

    def test_C3b_last_selector_and_no_decode(self):
        w = decode_then_long(on_env(plan="14,28,42", force="last:28:1")).run()
        reinit = [e for e in w.log if e[0] == "layers" and e[1] == ("p",) and e[4]]
        self.assertEqual(len(reinit), 1)                                         # only p's last chunk stops
        w2 = World(env=on_env(plan="14,28,42", force="all:28:3"))
        w2.add("p", 250, 2)
        w2.run()
        self.assertFalse([e for e in w2.log if e[0] == "layers" and e[4]])      # nothing ran -> no reinit
        self.assertEqual(w2.ctl.c["interleave_skipped_empty"], 3)

    def test_C4_abort_during_interleave(self):
        w = decode_then_long(on_env(plan="14,28,42", force="all:28:2"))
        p = w.s.waiting_queue[-1]
        while not (w.ctl.active is not None and w.s.cur_batch is w.s.running_batch):
            w.step()
        self.assertIsNot(w.s.cur_batch, w.ctl.active.batch)
        w.s.abort_request(SimpleNamespace(rid="p", abort_all=False))
        self.assertIsInstance(p.to_finish, FINISH_ABORT)                        # stock method 3 alone would miss it
        self.assertEqual(w.ctl.c["aborted_inflight"], 1)
        w.run()
        self.assertTrue(p.finished())
        self.assertFalse(w.kinds("STALE_METADATA"))

    @unittest.skipIf(not HAVE_ENGINE or SCHED_U is None, "installed tree is the opt-in build")
    def test_C4b_stock_abort_misses_inflight_without_hook(self):
        # the hook is needed: drop it (mutant) -> the in-flight request is not aborted
        text = SCHED_P.replace("            self._pdmux_lc.on_abort(recv_req, FINISH_ABORT)\n", "            pass\n")
        self.assertNotEqual(text, SCHED_P)
        w = decode_then_long(on_env(plan="14,28,42", force="all:28:2"))
        w.s.__class__ = type("M", (build_sched_cls(text),), dict(
            (k, v) for k, v in vars(type(w.s)).items() if not k.startswith("__")))
        p = w.s.waiting_queue[-1]
        while not (w.ctl.active is not None and w.s.cur_batch is w.s.running_batch):
            w.step()
        w.s.abort_request(SimpleNamespace(rid="p", abort_all=False))
        self.assertIsNone(p.to_finish)

    def test_C4c_pause(self):
        w = World(env=on_env(plan="14,28,42"))
        w.add("p", 250, 2)
        w.step()
        self.assertIsNotNone(w.ctl.active)
        w.s.pause_generation(SimpleNamespace(mode="in_place"))
        self.assertTrue(w.s._engine_paused)
        for mode in ("retract", "abort"):
            with self.assertRaises(RuntimeError):
                w.s.pause_generation(SimpleNamespace(mode=mode))

    def test_C5_retract_never_sees_inflight(self):
        w = decode_then_long(on_env(plan="14,28,42", force="all:28:1"))
        while w.ctl.active is None:
            w.step()
        w.retract_next = True
        w.run()
        self.assertEqual(w.kinds("retract"), [("retract", "d")])
        p_inflight_preps = []
        active = False
        for e in w.log:
            if e[0] == "layers" and e[1] == ("p",):
                active = e[3] != World.L
            if e[0] == "decode_prep" and active:
                p_inflight_preps.append(e)
        self.assertTrue(all("p" not in e[1] for e in p_inflight_preps))
        self.assertEqual(sorted(w.done), ["d", "p"])

    def test_C6_lead_limit_and_records(self):
        recs = []
        w = World(env=on_env(plan="every:1", lead="2", log="/dev/null"), events=True, sink=recs.append)
        w.add("p", 80, 1)
        w.run()
        rec = [e for e in w.log if e[0] in ("ev_record", "ev_wait")]
        # one event per non-final cell (55); wait on the event 2 cells back after each record once 3 are pending
        self.assertEqual(sum(1 for e in rec if e[0] == "ev_record"), 55)
        waits = [e[1] for e in rec if e[0] == "ev_wait"]
        self.assertEqual(waits, list(range(1, 54)))
        order = [e for e in rec]
        self.assertEqual(order[:4], [("ev_record", 1), ("ev_record", 2), ("ev_record", 3), ("ev_wait", 1)])
        cells = [r for r in recs if r["ev"] == "cell"]
        self.assertEqual(len(cells), 56)
        self.assertEqual([(c["a"], c["b"]) for c in cells[:2]], [(0, 1), (1, 2)])
        self.assertTrue(all(c["held_bytes"] == 80 * 4096 * 2 * 2 for c in cells[:-1]))
        self.assertTrue(cells[-1]["final"] and "held_bytes" not in cells[-1])
        for k in ("ord", "t0", "t1", "wait_s", "reinit", "interleaved_before", "ev_id"):
            self.assertIn(k, cells[0])
        self.assertEqual([r["ev"] for r in recs][-1], "chunk_end")

    def test_C6b_log_gpu_pairs(self):
        recs = []
        w = World(env=on_env(plan="28", log="/dev/null", log_gpu="1"), events=True, sink=recs.append)
        w.add("p", 80, 1)
        w.add("q", 80, 1)
        w.run()
        ids = [c["ev_id"] for c in recs if c["ev"] == "cell"]
        self.assertEqual(ids, [1, 2, 3, 4])
        gpu = [r["ev_id"] for r in recs if r["ev"] == "cell_gpu"]
        self.assertEqual(gpu, [1, 2, 3])           # polled at later hooks; the last pair is still pending at the end


# ============================================================================================ D. mutations
@unittest.skipUnless(HAVE_ENGINE, "no local engine tree")
class TestMutations(unittest.TestCase):
    def _gate_env(self, **kw):
        return on_env(mutation_gate="1", **kw)

    def test_no_reinit_gives_stale_metadata(self):
        w = decode_then_long(self._gate_env(plan="14,28,42", force="all:28:2",
                                                                        mut_no_reinit="1")).run()
        self.assertTrue(w.kinds("STALE_METADATA"))
        self.assertGreater(w.ctl.c["mut_reinit_skipped"], 0)

    def test_no_stash_skip_stashes_between_cells(self):
        w = World(env=self._gate_env(plan="14,28,42", mut_no_stash_skip="1"))
        w.add("p", 250, 2)
        w.run()
        self.assertTrue(violations_i2(w))
        self.assertGreater(w.ctl.c["mut_stash"], 0)
        ok = World(env=on_env(plan="14,28,42"))
        ok.add("p", 250, 2)
        ok.run()
        self.assertEqual(violations_i2(ok), [])

    def _mutant(self, old, new):
        global SCHED_P
        text = SCHED_P.replace(old, new)
        self.assertNotEqual(text, SCHED_P)
        keep = SCHED_P
        SCHED_P = text
        try:
            w = World(env=on_env(plan="14,28,42"))
            w.add("p", 250, 2)
            w.add("q", 50, 2)
            try:
                w.run()
            except Exception as e:     # a mutant may also crash
                return w, e
            return w, None
        finally:
            SCHED_P = keep

    def test_head_hook_removed_breaks_i2(self):
        w, err = self._mutant("        if self._pdmux_lc is not None and self._pdmux_lc.active is not None:\n",
                              "        if False:\n")
        self.assertTrue(err is not None or violations_i2(w))

    def test_result_hook_removed_breaks_i5(self):
        w, err = self._mutant("        if self._pdmux_lc is not None and self._pdmux_lc.after_forward(self, batch, result):\n",
                              "        if False:\n")
        self.assertTrue(err is not None or len(w.kinds("prefill_result")) != len(w.kinds("admit")))


# ============================================================================================ static checks on the patches
class TestPatchShape(unittest.TestCase):
    def _body(self, p):
        return p.read_text().split("\n--- a/", 1)[1]

    def test_scheduler_patch_is_insert_only_and_guarded(self):
        body = self._body(SCHED_PATCH)
        added = [l[1:] for l in body.splitlines() if l.startswith("+") and not l.startswith("+++")]
        removed = [l for l in body.splitlines() if l.startswith("-") and not l.startswith("---")]
        self.assertEqual(removed, [])
        code = [l.strip() for l in added if l.strip() and not l.strip().startswith("#")]
        refs = [l for l in code if "_pdmux_lc" in l]
        allowed_heads = ("if self._pdmux_lc is not None", "elif self._pdmux_lc is not None", "self._pdmux_lc = ",
                         "ret = self._pdmux_lc.", "self._pdmux_lc.on_abort(", "self._pdmux_lc.on_pause(",
                         "batch_result = self._pdmux_lc.run_cell(")
        for l in refs:
            self.assertTrue(l.startswith(allowed_heads), l)
        # every use is inside an `is not None` guard: count guards vs. call sites
        self.assertEqual(sum(1 for l in code if l.startswith(("if self._pdmux_lc is not None",
                                                               "elif self._pdmux_lc is not None"))), 6)
        self.assertNotIn("preempt", "\n".join(code))
        self.assertNotIn("stash_chunked_request", "\n".join(code))

    def test_tp_worker_patch_defaults_false(self):
        body = self._body(TPW_PATCH)
        self.assertIn("+        reinit_attn_backend: bool = False,", body)
        self.assertIn("+            reinit_attn_backend=reinit_attn_backend,", body)

    def test_scheduler_patch_avoids_preempt_regions(self):
        heads = [l for l in self._body(SCHED_PATCH).splitlines() if l.startswith("@@")]
        self.assertEqual(len(heads), 6)             # 7 hook sites; abort_request end + pause_generation head share one hunk
        pre = (ENG / "src/patches/preempt_pb_scheduler.patch").read_text()
        for h in ("_get_new_batch_prefill_raw", "init_chunked_prefill", "is_fully_idle"):
            self.assertNotIn(h, SCHED_PATCH.read_text().split("\n--- a/", 1)[1])
        self.assertIn("_get_new_batch_prefill_raw", pre)


if __name__ == "__main__":
    unittest.main()
