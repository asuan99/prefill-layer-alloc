"""CPU gate for the layerchunk engine (src/multiplex/layerchunk.py + src/patches/layerchunk_{scheduler,tp_worker}.patch).

NO GPU.  Nothing here says the grid is numerically neutral or that it helps (design sec 6 = GPU gate, NOT RUN).  What is pinned:

  A. Configuration: runtime off -> no controller; every knob without PDMUX_LAYERCHUNK=1 raises; plan / force / lead parsing;
     mutation switches refused without the gate env; preempt_pb runtime flags only as DESIGN_E3a sec 4 allows (review r1
     m5, lifted 2026-12-21; E3 itself and the combined sequences: tests/test_layerchunk_e3.py).
  B. Boot refusals (validate, incl. piecewise CUDA graph and non-flashinfer backends, review r1 m1); per-request refusal at
     entry through the REAL Req.set_finish_with_abort (review r1 M1 / m2); per-batch backstop = stock fallback, no raise.
  C. The engine's own Scheduler.get_next_batch_to_run / run_batch / process_batch_result / abort_request / pause_generation
     (AST-cut from scheduler.py with the tracked patch applied) and the real TpModelWorker.forward_batch_split_prefill
     (AST-cut from tp_worker.py with its patch) and the real ModelRunner.forward_split_prefill (AST-cut from model_runner.py:
     the `split_index == 0 or reinit_attn_backend` metadata decision is the engine's own line, review r1 m6), driven by a fake
     world that runs the event_loop_normal body.  FAKE-BOUND parts: ModelRunner.forward -> _forward_raw dispatch (pinned by a
     source-text test), the attention backend (one metadata owner), the model layers, sampling, admission:
       C0  I1: controller None on the patched tree == the UNPATCHED tree, event for event.
       C1  plan 56 (control arm) = the stock schedule, every chunk through the split path as ONE cell.
       C2  plan 14,28,42: four cells per chunk back to back; between cells no stash / filter / merge / admission (I2, I6);
           one sample and one process_batch_result_prefill per chunk (I5); completion ORDER equals the stock run (a
           scheduling-order check only: token values are fake counters, numeric equality is the GPU gate).
       C2b output-token logprob request through the split path: no fallback, return_logprob reaches sample on the final cell
           only, extend_input_len_per_req filled by the real run_batch tail (review r1 M1).
       C3  E2 forced interleave: D decode iterations at the stop, resumed cell reinit=True, the next one False (I3);
           metadata owner check of the fake attention backend is clean.
       C4  abort of an in-flight request while cur_batch is the interleaved decode batch (I4); a non-in_place pause mid-chunk is
           done as in_place (no raise, no merge of the half-run batch; the mutant without the hook merges it).
       C7  real handle_generate_request (patched): an input-logprob / grammar / ... request becomes the stock 400 abort before
           it is queued; output-logprob request passes; real process_input_requests: weight / LoRA update mid-chunk gets a
           failure response, not dispatched; real flush_cache: False mid-chunk even when is_fully_idle says idle (mutants).
       C5  retract in an interleaved decode never sees the in-flight request (I6).
       C6  lead limit with a fake event backend; per-cell records.
  D. Mutations (lesson 53): each must FAIL a check the unmutated code passes (no reinit -> stale metadata; stash-skip off ->
     stash between cells; head hook removed -> admission between cells; I5 hook removed -> prefill result per cell).
"""
from __future__ import annotations

import ast
import json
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
MR_PY = SRT / "model_executor" / "model_runner.py"
SA_PY = SRT / "server_args.py"
SB_PY = SRT / "managers" / "schedule_batch.py"
IO_PY = SRT / "managers" / "io_struct.py"
LP_PY = SRT / "layers" / "logits_processor.py"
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

    def test_any_preempt_runtime_flag_refused(self):
        # review r1 m5, lifted 2026-12-21 ONLY as DESIGN_E3a sec 4 proves (tests/test_layerchunk_e3.py has the combined
        # sequences): PB / GATE (constant theta) combine with E1 (and E3); COST / COST_LOG / ITER_SYNC never; any preempt
        # flag with E2 FORCE never
        for pe in lc.PREEMPT_RUNTIME_ENVS:
            combinable = pe in lc.PREEMPT_COMBINABLE_ENVS
            for extra in ({}, {"force": "last:28:1"}):
                env = on_env(plan="28", **extra)
                env[pe] = "1"
                if combinable and not extra:
                    self.assertEqual(lc.LayerChunkConfig.from_env(env).preempt_envs, (pe,))
                    continue
                with self.assertRaises(ValueError, msg=(pe, extra)):
                    lc.LayerChunkConfig.from_env(env)
            for off in ("0", ""):                  # off / empty is not "on"
                env = on_env(plan="28")
                env[pe] = off
                self.assertIsNotNone(lc.LayerChunkConfig.from_env(env), (pe, off))
        # without PDMUX_LAYERCHUNK=1 the preempt flags are none of this module's business
        self.assertIsNone(lc.LayerChunkConfig.from_env({"PDMUX_PREEMPT_PB": "1"}))

    def test_preempt_env_names_pinned(self):
        pb = _load("preempt_pb_for_layerchunk_test", PB_PY)
        self.assertEqual(lc.PREEMPT_RUNTIME_ENVS, (pb.ENV_PB, pb.ENV_GATE, pb.ENV_COST, pb.ENV_COST_LOG, pb.ENV_ITER_SYNC))
        # every PDMUX_PREEMPT_* switch preempt_pb reads as an on/off flag is covered (the others are its own parameters)
        flags = set(re.findall(r"_flag\(env, (ENV_[A-Z_]+)\)", PB_PY.read_text()))
        self.assertEqual({getattr(pb, n) for n in flags}, set(lc.PREEMPT_RUNTIME_ENVS))
        self.assertTrue(callable(pb.decode_urgent))      # the E3 import target (tests/test_layerchunk_e3.py)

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
                         enable_dp_attention=False, disable_piecewise_cuda_graph=True, attention_backend="flashinfer",
                         prefill_attention_backend=None, decode_attention_backend=None)
    model = SimpleNamespace(forward_split_prefill=lambda *a, **k: None)
    s = SimpleNamespace(server_args=sa, tp_size=1, dp_size=1, pp_size=1, attn_cp_size=1, enable_overlap=False,
                        is_mixed_chunk=False, enable_dynamic_chunking=False, spec_algorithm=SimpleNamespace(is_none=lambda: True),
                        enable_hierarchical_cache=False, enable_lora=False, enable_priority_scheduling=False,
                        enable_priority_preemption=False, dllm_config=None, enable_hisparse=False,
                        disaggregation_mode=SimpleNamespace(name="NULL"), use_ngram_embedding=False, is_generation=True,
                        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(
                            model=model, prefill_attention_backend_str="flashinfer", decode_attention_backend_str="flashinfer")),
                        _pdmux_pb=None,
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
                     sa_enable_dp_attention=True, sa_disable_piecewise_cuda_graph=False,
                     tp_worker=SimpleNamespace(model_runner=SimpleNamespace(
                         model=SimpleNamespace(), prefill_attention_backend_str="flashinfer",
                         decode_attention_backend_str="flashinfer")))
        for k, v in cases.items():
            with self.assertRaises(RuntimeError, msg=k):
                maybe_create(server(**{k: v}), env)

    def test_piecewise_and_backend_refused_at_boot(self):
        # review r1 m1.  The default ServerArgs value disable_piecewise_cuda_graph=False (piecewise ON) is refused.
        env = on_env(plan="28")
        with self.assertRaises(RuntimeError):
            maybe_create(server(sa_disable_piecewise_cuda_graph=False), env)
        s = server()
        del s.server_args.disable_piecewise_cuda_graph          # missing attribute = not known to be off -> refused
        with self.assertRaises(RuntimeError):
            maybe_create(s, env)

        def mr(p, d):
            return SimpleNamespace(model_runner=SimpleNamespace(model=server().tp_worker.model_runner.model,
                                                                prefill_attention_backend_str=p,
                                                                decode_attention_backend_str=d))
        for p, d in (("triton", "triton"), ("flashinfer", "triton"), ("fa3", "flashinfer"), ("triton", "flashinfer")):
            with self.assertRaises(RuntimeError, msg=(p, d)):
                maybe_create(server(tp_worker=mr(p, d)), env)
        maybe_create(server(tp_worker=mr("flashinfer", "flashinfer")), env)
        # without realized strings on the model runner: ServerArgs resolution (prefill/decode override attention_backend)
        for over, ok in (({}, True), ({"sa_attention_backend": "triton"}, False),
                         ({"sa_decode_attention_backend": "triton"}, False),
                         ({"sa_attention_backend": "triton", "sa_prefill_attention_backend": "flashinfer",
                           "sa_decode_attention_backend": "flashinfer"}, True)):
            s = server(**over)
            s.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=server().tp_worker.model_runner.model))
            if ok:
                maybe_create(s, env)
            else:
                with self.assertRaises(RuntimeError, msg=over):
                    maybe_create(s, env)
        # the attribute names are the engine's own (server_args.py / model_runner.py)
        if SA_PY.exists():
            sa_src = SA_PY.read_text()
            self.assertIn("    disable_piecewise_cuda_graph: bool = False\n", sa_src)
            self.assertIn("    def get_attention_backends(self):", sa_src)
        if MR_PY.exists():
            self.assertIn("            self.prefill_attention_backend_str,\n            self.decode_attention_backend_str,\n"
                          "        ) = self.server_args.get_attention_backends()", MR_PY.read_text())

    def test_live_preempt_controller_refused(self):
        # a live preempt controller whose runtime flag layerchunk cannot see (or with FORCE) is refused (DESIGN_E3a sec 4)
        for env in (on_env(plan="28", force="all:28:1"), on_env(plan="28")):
            with self.assertRaises(RuntimeError):
                maybe_create(server(_pdmux_pb=object()), env)
        maybe_create(server(_pdmux_pb=None), on_env(plan="28"))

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

    def test_batch_backstop_is_stock_fallback_not_raise(self):
        # review r1 m2: an unsupported batch runs as a STOCK extend batch (counter + record), never raises in the loop;
        # review r1 M1: return_logprob alone is served by the split path
        recs = []
        ctl = maybe_create(server(), on_env(plan="28"))
        ctl.sink = recs.append
        FM = _fm()

        def mk(**kw):
            b = SimpleNamespace(forward_mode=FM.EXTEND, chunked_req=None, return_logprob=False, is_prefill_only=False,
                                has_grammar=False, return_hidden_states=False, input_embeds=None, multimodal_inputs=[None],
                                reqs=[SimpleNamespace(rid="r")])
            for k, v in kw.items():
                setattr(b, k, v)
            return b
        n = 0
        for k, v in (("is_prefill_only", True), ("has_grammar", True), ("return_hidden_states", True),
                     ("input_embeds", object()), ("multimodal_inputs", [object()])):
            b = mk(**{k: v})
            self.assertIs(ctl.on_batch_formed(None, b), b, k)
            self.assertEqual(b.forward_mode, FM.EXTEND, k)
            self.assertIsNone(ctl.active)
            n += 1
            self.assertEqual(ctl.c["stock_fallback"], n)
        self.assertEqual([r["ev"] for r in recs], ["stock_fallback"] * n)
        self.assertTrue(all(r["rids"] == ["r"] and r["why"] and isinstance(r["wall"], float) for r in recs))
        with self.assertRaises(RuntimeError):
            ctl.on_batch_formed(None, SimpleNamespace(forward_mode=FM.MIXED))
        d = SimpleNamespace(forward_mode=FM.DECODE)
        self.assertIs(ctl.on_batch_formed(None, d), d)
        self.assertIsNone(ctl.active)
        b = mk(return_logprob=True)
        self.assertIs(ctl.on_batch_formed(None, b), b)
        self.assertEqual(b.forward_mode, FM.SPLIT_PREFILL)
        self.assertIsNotNone(ctl.active)
        self.assertEqual(ctl.c["stock_fallback"], n)


def real_req_cls():
    """A minimal Req whose set_finish_with_abort is the ENGINE's own method (AST-cut from schedule_batch.py)."""
    from http import HTTPStatus
    ns = {"get_tensor_model_parallel_rank": lambda: 1, "logger": _logging.getLogger("req_under_test"),
          "FINISH_ABORT": FINISH_ABORT, "HTTPStatus": HTTPStatus}
    meth = extract_methods(SB_PY.read_text(), "Req", ("set_finish_with_abort",))["set_finish_with_abort"]
    exec(compile("from __future__ import annotations\nclass RealAbortReq:\n" + _textwrap.indent(meth, "    "),
                 str(SB_PY), "exec"), ns)

    class Req(ns["RealAbortReq"]):
        def __init__(self, rid, input_ids, sampling_params, return_logprob=False, input_embeds=None,
                     return_hidden_states=False, **kw):
            self.rid, self.origin_input_ids, self.sampling_params = rid, list(input_ids), sampling_params
            self.return_logprob, self.input_embeds, self.return_hidden_states = return_logprob, input_embeds, return_hidden_states
            self.top_logprobs_num = kw.get("top_logprobs_num", 0)
            self.token_ids_logprob = kw.get("token_ids_logprob")
            self.multimodal_inputs, self.grammar, self.to_finish, self.logprob_start_len = None, None, None, 0

        @property
        def is_prefill_only(self):
            return self.sampling_params.max_new_tokens == 0
    return Req


def sp(**kw):
    d = dict(max_new_tokens=8, json_schema=None, regex=None, ebnf=None, structural_tag=None)
    d.update(kw)
    return SimpleNamespace(**d)


class TestBootRecord(unittest.TestCase):
    """PREREG audit r1 (2), (1): one INFO line + one JSONL boot record with the plan when on; nothing when off; the
    counters summary is registered with atexit."""

    def test_boot_line_record_and_atexit(self):
        import atexit
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        path = os.path.join(d, "lc.jsonl")
        reg = []
        orig = atexit.register
        atexit.register = lambda f, *a: reg.append((f, a))
        try:
            with self.assertLogs(lc.logger, "INFO") as cm:
                ctl = lc.maybe_create_layerchunk_controller(server(), on_env(plan="14,28,42", log=path))
        finally:
            atexit.register = orig
        self.assertEqual(len(cm.records), 1)
        self.assertTrue(cm.records[0].getMessage().startswith("PDMUX layerchunk ON plan=14,28,42 cells="))
        recs = [json.loads(l) for l in Path(path).read_text().splitlines()]
        self.assertEqual([r["ev"] for r in recs], ["boot"])
        self.assertEqual(recs[0]["plan"], "14,28,42")
        self.assertEqual(recs[0]["cells"], [[0, 14], [14, 28], [28, 42], [42, 56]])
        self.assertIn("wall", recs[0])
        self.addCleanup(ctl.sink.fh.close)
        self.assertEqual(len(reg), 1)
        f, a = reg[0]
        f(*a)                                        # nothing happened since boot -> no summary
        ctl._emit("cell", x=1)
        f(*a)
        f(*a)                                        # once per change
        recs = [json.loads(l) for l in Path(path).read_text().splitlines()]
        self.assertEqual([r["ev"] for r in recs], ["boot", "cell", "summary"])
        self.assertEqual(recs[-1]["why"], "exit")
        self.assertEqual(set(recs[-1]["c"]), set(ctl.c))

    def test_off_is_silent(self):
        with self.assertNoLogs(lc.logger, "DEBUG"):
            self.assertIsNone(lc.maybe_create_layerchunk_controller(server(), {}))


@unittest.skipUnless(SB_PY.exists(), "no local engine tree")
class TestRequestRefusal(unittest.TestCase):
    def test_per_request_refusal_uses_the_stock_abort(self):
        Req = real_req_cls()
        ctl = maybe_create(server(), on_env(plan="28"))
        # output-token logprobs (the stock normalization yields -1 or len(prompt)) are served
        for start in (-1, 10, 12):
            r = Req("o%d" % start, list(range(10)), sp(), return_logprob=True, top_logprobs_num=5)
            r.logprob_start_len = start
            self.assertFalse(ctl.refuse_request(r), start)
            self.assertIsNone(r.to_finish)
            self.assertTrue(r.return_logprob)
        cases = []
        for start in (0, 3, 9):                                  # input-token logprobs
            r = Req("i%d" % start, list(range(10)), sp(), return_logprob=True)
            r.logprob_start_len = start
            cases.append(r)
        cases.append(Req("pf", list(range(10)), sp(max_new_tokens=0)))
        for k in ("json_schema", "regex", "ebnf", "structural_tag"):
            cases.append(Req("g_" + k, list(range(10)), sp(**{k: "x"})))
        cases.append(Req("hs", list(range(10)), sp(), return_hidden_states=True))
        cases.append(Req("ie", list(range(10)), sp(), input_embeds=[[0.0]] * 10))
        mm = Req("mm", list(range(10)), sp())
        mm.multimodal_inputs = object()
        cases.append(mm)
        for r in cases:
            self.assertTrue(ctl.refuse_request(r), r.rid)
            self.assertIsInstance(r.to_finish, FINISH_ABORT, r.rid)       # the stock invalid-request abort ...
            self.assertEqual(r.to_finish.args[1:], (400, "BadRequestError"), r.rid)
            self.assertIn("PDMUX layerchunk", r.to_finish.args[0])
            self.assertEqual(r.origin_input_ids, [0])                       # ... a one-token prefill
            self.assertFalse(r.return_logprob or r.return_hidden_states)
            self.assertIsNone(r.input_embeds)
            self.assertIsNone(r.multimodal_inputs)
            self.assertIsNone(r.grammar)                         # never compiled: refused before the grammar manager
        self.assertEqual(ctl.c["rejected_requests"], len(cases))
        # what the one-token abort prefill keeps: prefill-only stays prefill-only (a batch of only such aborts is a stock
        # fallback, the backstop) and sampling_params keep their grammar keys (no grammar object: has_grammar stays False)
        left = {r.rid: ctl.request_refusal(r) for r in cases}
        self.assertEqual(left["pf"], ["prefill-only request (max_new_tokens=0)"])
        self.assertTrue(all(v == [] for k, v in left.items() if k != "pf" and not k.startswith("g_")))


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


HAVE_ENGINE = (SCHED_PY.exists() and TPW_PY.exists() and FBI_PY.exists() and MR_PY.exists()
               and shutil.which("patch") is not None)
if HAVE_ENGINE:
    MR_T = MR_PY.read_text()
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
SPLIT_LINE = "        if forward_batch.split_index == 0 or reinit_attn_backend:\n"


def build_split_cls(text):
    """The engine's ModelRunner.forward_split_prefill (AST-cut from model_runner.py), as a mixin."""
    meth = extract_methods(text, "ModelRunner", ("forward_split_prefill",))["forward_split_prefill"]
    ns = {"__name__": "model_runner_under_test"}
    exec(compile("from __future__ import annotations\nclass RealSplitPrefill:\n" + _textwrap.indent(meth, "    "),
                 "<model_runner.py extracted>", "exec"), ns)
    return ns["RealSplitPrefill"]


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
                                   residual=FakeTensor(mwb.batch.tokens * 4096), batch=mwb.batch, input_ids=None,
                                   positions=None)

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
    def __init__(self, rid, L, max_new, return_logprob=False):
        self.rid, self.L, self.max_new = rid, L, max_new
        self.return_logprob = return_logprob
        self.prefilled = 0
        self.extend = 0
        self.output_ids = []
        self.to_finish = None
        self._finished = False
        self.mamba_pool_idx = None

    def finished(self):
        return self._finished

    @property
    def extend_input_len(self):
        return self.extend

    @property
    def extend_logprob_start_len(self):          # output-token logprobs only: no input-token logprob in this chunk
        return self.extend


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
        self.return_logprob = any(r.return_logprob for r in self.reqs)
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
        return SimpleNamespace(batch=self, forward_mode=self.forward_mode, seq_lens_cpu=seq_lens_cpu_cache or self.seq_lens_cpu,
                               return_logprob=self.return_logprob)

    def retract_all(self, server_args):
        out, self.reqs = self.reqs, []
        return out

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

    def __init__(self, patched=True, env=None, chunk=100, events=False, sink=None, mr_text=None, sched_text=None):
        FM = self.FM = _fm()
        self.log = []
        cls = build_sched_cls(sched_text if sched_text is not None else (SCHED_P if patched else SCHED_U))
        TpW, GBR = build_tpw_cls(TPW_P, self.log)
        RealSplit = build_split_cls(MR_T if mr_text is None else mr_text)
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
                if batch.return_logprob:
                    world.log.append(("logprob_lens", result.extend_input_len_per_req,
                                      result.extend_logprob_start_len_per_req))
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

        class AttnBackend:              # FAKE: one metadata owner (decode forwards and metadata inits overwrite it)
            def init_forward_metadata(self, fb):
                world.meta_owner = id(fb)

        class Model:                    # FAKE layers: checks the metadata owner, logs the cell
            def forward_split_prefill(self, input_ids, positions, fb, interval):
                lo, hi = interval
                if world.meta_owner != id(fb):
                    world.log.append(("STALE_METADATA", lo))
                world.log.append(("layers", tuple(r.rid for r in fb.batch.reqs), lo, hi, world.cur_reinit))
                return "logits" if hi == World.L else None

        class ModelRunner(RealSplit):   # REAL forward_split_prefill (metadata decision + split_index advance)
            model_config = SimpleNamespace(num_hidden_layers=World.L)

            def __init__(self):
                self.attn_backend, self.model = AttnBackend(), Model()

            def forward(self, fb, reinit_attn_backend=False, split_forward_count=1, **k):
                # FAKE-BOUND dispatch: ModelRunner.forward -> _forward_raw -> forward_split_prefill keyword mapping is
                # pinned against model_runner.py by TestRealSourceBinding.test_model_runner_dispatch_text
                world.cur_reinit = bool(reinit_attn_backend)
                ret = self.forward_split_prefill(fb, reinit_attn_backend=reinit_attn_backend,
                                                 forward_count=split_forward_count)
                return SimpleNamespace(logits_output=ret, can_run_graph=False, expert_distribution_metrics=None)

            def sample(self, logits, mwb):
                world.log.append(("sample", tuple(r.rid for r in mwb.batch.reqs), mwb.return_logprob))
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
        self.cur_reinit = False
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

    def add(self, rid, L, max_new, return_logprob=False):
        r = FakeReq(rid, L, max_new, return_logprob)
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

    def test_C2_four_cells_back_to_back_scheduling_order(self):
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
        # scheduling-ORDER check against the stock run: same completion order.  NOT output equality: token values here are
        # fake counters (FakeReq.output_ids), so numeric / logprob equality is the GPU gate's job (review r1 m6).
        ref = scenario(World(patched=True, env=None))
        self.assertEqual(w.done, ref.done)

    def test_C2b_output_logprob_request_through_split_path(self):
        # review r1 M1: an output-token logprob request is served by the split path (no fallback, no raise)
        w = World(env=on_env(plan="14,28,42"))
        w.add("a", 250, 3, return_logprob=True)
        w.add("b", 60, 2)
        w.run()
        self.assertEqual(sorted(w.done), ["a", "b"])
        self.assertEqual(w.ctl.c["stock_fallback"], 0)
        self.assertEqual(len(w.kinds("layers")), 4 * len(w.kinds("admit")))
        # sample runs once per chunk (final cell) and sees the batch's return_logprob through the ModelWorkerBatch
        self.assertEqual([e[1:] for e in w.kinds("sample")], [(("a",), True)] * 3 + [(("b",), False)])
        # the REAL run_batch tail fills extend_input_len_per_req / extend_logprob_start_len_per_req for the split branch
        self.assertEqual([e[1:] for e in w.kinds("logprob_lens")], [([100], [100]), ([100], [100]), ([50], [50])])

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

    def _paused_mid_chunk(self, mode, sched_text=None):
        w = World(env=on_env(plan="14,28,42"), sched_text=sched_text)
        w.add("d", 40, 30)
        while not (w.s.running_batch.reqs and w.s.running_batch.reqs[0].output_ids):
            w.step()
        w.add("p", 250, 2)
        while w.ctl.active is None:
            w.step()
        self.assertIs(w.s.last_batch, w.ctl.active.batch)          # the half-run chunk is last_batch here
        w.s.pause_generation(SimpleNamespace(mode=mode))
        return w

    def test_C4c_pause_mid_chunk_downgraded_not_raised(self):
        # review r1 m2: no exception in the event loop; a non-in_place pause is done as in_place, the chunk stays intact
        for mode in ("in_place", "retract", "abort"):
            w = self._paused_mid_chunk(mode)
            self.assertTrue(w.s._engine_paused)
            self.assertEqual([r.rid for r in w.s.running_batch.reqs], ["d"], mode)     # no merge of the half-run batch
            self.assertIsNotNone(w.ctl.active)
            self.assertEqual(w.ctl.c["pause_downgraded"], 0 if mode == "in_place" else 1)
            w.s._engine_paused = False                                            # continue_generation
            w.run()
            self.assertEqual(sorted(w.done), ["d", "p"], mode)
            self.assertFalse(w.kinds("STALE_METADATA"))
        # with the chunk idle (no chunk in flight) the stock pause runs unchanged
        w = World(env=on_env(plan="14,28,42"))
        w.s.pause_generation(SimpleNamespace(mode="retract"))
        self.assertEqual(w.ctl.c["pause_downgraded"], 0)

    def test_C4d_pause_hook_removed_merges_half_run_batch(self):
        # mutant: without the hook's early return the stock body merges the in-flight chunk into running_batch
        text = SCHED_P.replace("        if self._pdmux_lc is not None and self._pdmux_lc.on_pause(recv_req):\n",
                               "        if False:\n")
        self.assertNotEqual(text, SCHED_P)
        w = self._paused_mid_chunk("abort", sched_text=text)
        self.assertIn("p", [r.rid for r in w.s.running_batch.reqs])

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
        evs = [r["ev"] for r in recs]
        self.assertEqual([e for e in evs if e != "summary"][-1], "chunk_end")
        # every record has the wall clock; every cell record carries the running counters (PREREG audit r1 (1), (4))
        self.assertTrue(all(isinstance(r["wall"], float) for r in recs))
        self.assertTrue(all("c" in c and c["c"]["cells"] == i + 1 for i, c in enumerate(cells)))
        self.assertEqual(cells[-1]["c"]["chunks"], 1)
        summ = [r for r in recs if r["ev"] == "summary"]
        self.assertEqual(len(summ), 1)                                   # idle after the chunk; nothing new afterwards
        self.assertEqual(summ[0]["c"]["cells"], 56)
        self.assertEqual(summ[0]["why"], "idle")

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


# ============================================================================================ C7. real hook sites outside the World
class _AnyAttr:
    """recv_req stand-in: named attributes, None for every other field handle_generate_request reads."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, k):
        return None


def _io_fake():
    """Output dataclasses named as in io_struct.py (names + fields pinned against the real source by a test)."""
    class Out:
        def __init__(self, success, message=None, error_message=None):
            self.success, self.message, self.error_message = success, message, error_message
    return SimpleNamespace(**{o: type(o, (Out,), {}) for o, _ in lc.INFLIGHT_REFUSED_REQS.values()})


def _inflight_ctl():
    ctl = maybe_create(server(), on_env(plan="14,28,42"))
    FM = _fm()
    b = SimpleNamespace(forward_mode=FM.EXTEND, chunked_req=None, return_logprob=False, is_prefill_only=False,
                        has_grammar=False, return_hidden_states=False, input_embeds=None, multimodal_inputs=[None],
                        reqs=[SimpleNamespace(rid="p")])
    ctl.on_batch_formed(None, b)
    assert ctl.active is not None
    ctl.io = _io_fake()
    return ctl


@unittest.skipUnless(HAVE_ENGINE and SB_PY.exists(), "no local engine tree")
class TestRealHooks(unittest.TestCase):
    # ---- handle_generate_request (review r1 M1 / m2)
    def _hgr(self, text, ctl, **recv):
        Req = real_req_cls()

        class R(Req):
            def __init__(self, rid, input_text, input_ids, sampling_params, **kw):
                super().__init__(rid, input_ids, sampling_params, **{k: kw.get(k) for k in (
                    "return_logprob", "input_embeds", "return_hidden_states", "top_logprobs_num", "token_ids_logprob")
                    if kw.get(k) is not None})
        ns = {"Req": R, "DisaggregationMode": DisaggregationMode, "validate_input_length": lambda r, a, b: None,
              "logger": _logging.getLogger("hgr_under_test")}
        meth = extract_methods(text, "Scheduler", ("handle_generate_request", "init_req_max_new_tokens"))
        exec(compile("from __future__ import annotations\nclass H:\n" + "".join(
            _textwrap.indent(m, "    ") for m in meth.values()), "<scheduler.py extracted>", "exec"), ns)
        queued, grammar = [], []
        h = ns["H"]()
        h.server_args = SimpleNamespace(disaggregation_bootstrap_port=0, allow_auto_truncate=False)
        h.model_config = SimpleNamespace(hf_eos_token_id=None, vocab_size=100)
        h.disaggregation_mode, h.enable_metrics, h.metrics_collector = DisaggregationMode.NULL, False, None
        h.dllm_config, h.tokenizer, h.max_req_input_len, h.max_req_len = None, None, 10 ** 6, 10 ** 6
        h._add_request_to_queue = queued.append
        h.grammar_manager = SimpleNamespace(process_req_with_grammar=lambda r: grammar.append(r) or False)
        h._pdmux_lc = ctl
        base = dict(rid="r", input_ids=list(range(10)), sampling_params=sp(), return_logprob=False, logprob_start_len=-1,
                    token_ids_logprob=None, session_params=None, mm_inputs=None, input_embeds=None)
        base.update(recv)
        h.handle_generate_request(_AnyAttr(**base))
        self.assertEqual(len(queued), 1)
        return queued[0], grammar

    def test_C7a_entry_refusal_in_real_handle_generate_request(self):
        ctl = maybe_create(server(), on_env(plan="28"))
        # output-token logprobs: logprob_start_len=-1 -> stock normalization -> len(prompt) -> served
        r, g = self._hgr(SCHED_P, ctl, return_logprob=True, logprob_start_len=-1, top_logprobs_num=3)
        self.assertIsNone(r.to_finish)
        self.assertEqual(r.logprob_start_len, 10)
        self.assertEqual(g, [r])                                  # went on to the grammar manager as stock
        # return_logprob + token_ids_logprob + start -1 -> normalized to -1 -> served (output side only)
        r, _ = self._hgr(SCHED_P, ctl, return_logprob=True, logprob_start_len=-1, token_ids_logprob=[1, 2])
        self.assertIsNone(r.to_finish)
        self.assertEqual(r.logprob_start_len, -1)
        # input-token logprobs / grammar / hidden states: the stock 400 abort, queued, never reaches the grammar manager
        for kw in (dict(return_logprob=True, logprob_start_len=0), dict(return_logprob=True, logprob_start_len=4),
                   dict(sampling_params=sp(regex="a+")), dict(return_hidden_states=True),
                   dict(input_embeds=[[0.0]] * 10), dict(sampling_params=sp(max_new_tokens=0))):
            r, g = self._hgr(SCHED_P, ctl, **kw)
            self.assertIsInstance(r.to_finish, FINISH_ABORT, kw)
            self.assertEqual(r.origin_input_ids, [0], kw)
            self.assertEqual(g, [], kw)
        self.assertEqual(ctl.c["rejected_requests"], 6)
        # runtime off on the patched tree: stock behaviour
        r, g = self._hgr(SCHED_P, None, return_logprob=True, logprob_start_len=0)
        self.assertIsNone(r.to_finish)
        self.assertEqual(g, [r])

    def test_C7b_entry_hook_removed_lets_input_logprobs_in(self):
        text = SCHED_P.replace("        if self._pdmux_lc is not None and self._pdmux_lc.refuse_request(req):\n",
                               "        if False:\n")
        self.assertNotEqual(text, SCHED_P)
        ctl = maybe_create(server(), on_env(plan="28"))
        r, g = self._hgr(text, ctl, return_logprob=True, logprob_start_len=0)
        self.assertIsNone(r.to_finish)                            # the mutant does not refuse
        self.assertEqual(ctl.c["rejected_requests"], 0)

    def test_C7c_entry_hook_position(self):
        body = extract_methods(SCHED_P, "Scheduler", ("handle_generate_request",))["handle_generate_request"]
        i_norm = body.index("if req.logprob_start_len > len(req.origin_input_ids):")
        i_hook = body.index("self._pdmux_lc.refuse_request(req)")
        i_gram = body.index("added_to_grammar_queue = self.grammar_manager.process_req_with_grammar(req)")
        self.assertLess(i_norm, i_hook)                           # after the stock logprob_start_len normalization
        self.assertLess(i_hook, i_gram)                           # before the request can be queued

    # ---- process_input_requests (review r1 N3)
    def _pir(self, text, ctl, reqs):
        ns = {"time": _time, "is_health_check_generate_req": lambda r: False, "RpcReqOutput": type("RpcReqOutput", (), {})}
        meth = extract_methods(text, "Scheduler", ("process_input_requests",))["process_input_requests"]
        exec(compile("from __future__ import annotations\nclass P:\n" + _textwrap.indent(meth, "    "),
                     "<scheduler.py extracted>", "exec"), ns)
        sent, dispatched = [], []
        p = ns["P"]()
        p.session_controller = SimpleNamespace(maybe_reap=lambda now: None)
        p._request_dispatcher = lambda r: dispatched.append(type(r).__name__) or None
        p.send_to_tokenizer = SimpleNamespace(send_output=lambda out, r: sent.append((type(out).__name__, out)))
        p._check_pending_flush = lambda: None
        p.recv_from_rpc = None
        p._pdmux_lc = ctl
        p.process_input_requests(reqs)
        return sent, dispatched

    def _reqs(self):
        mk = lambda n: type(n, (), {})()
        return [mk(n) for n in lc.INFLIGHT_REFUSED_REQS] + [mk("TokenizedGenerateReqInput"), mk("AbortReq"),
                                                            mk("GetWeightsByNameReqInput")]

    def test_C7d_weight_update_mid_chunk_gets_failure_response(self):
        ctl = _inflight_ctl()
        sent, dispatched = self._pir(SCHED_P, ctl, self._reqs())
        self.assertEqual(dispatched, ["TokenizedGenerateReqInput", "AbortReq", "GetWeightsByNameReqInput"])
        self.assertEqual([n for n, _ in sent], [o for o, _ in lc.INFLIGHT_REFUSED_REQS.values()])
        for (_, out), (_, kw) in zip(sent, lc.INFLIGHT_REFUSED_REQS.values()):
            self.assertFalse(out.success)
            self.assertIn("in flight", getattr(out, kw))
        self.assertEqual(ctl.c["refused_inflight"], len(lc.INFLIGHT_REFUSED_REQS))
        # no chunk in flight: everything is dispatched as stock
        idle = maybe_create(server(), on_env(plan="14,28,42"))
        sent, dispatched = self._pir(SCHED_P, idle, self._reqs())
        self.assertEqual(sent, [])
        self.assertEqual(len(dispatched), len(self._reqs()))

    def test_C7e_admin_hook_removed_dispatches_mid_chunk(self):
        text = SCHED_P.replace("            if self._pdmux_lc is not None and self._pdmux_lc.active is not None:\n"
                               "                output = self._pdmux_lc.refuse_inflight(recv_req)\n",
                               "            if False:\n                output = None\n")
        self.assertNotEqual(text, SCHED_P)
        sent, dispatched = self._pir(text, _inflight_ctl(), self._reqs())
        self.assertIn("UpdateWeightFromDiskReqInput", dispatched)

    def test_C7f_refused_types_and_outputs_are_the_engines(self):
        io_src = IO_PY.read_text()
        sched_src = SCHED_PY.read_text()
        tree = ast.parse(io_src)
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        aliases = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in ast.walk(n) if isinstance(t, ast.Name)}
        for inp, (out, kw) in lc.INFLIGHT_REFUSED_REQS.items():
            self.assertIn(inp, classes)
            self.assertIn(f"({inp}, self.", re.sub(r"\s+", " ", sched_src).replace("( ", "("))   # dispatched by the scheduler
            fields = {a.target.id for a in classes[out].body if isinstance(a, ast.AnnAssign)}
            self.assertTrue({"success", kw} <= fields, (out, fields))
        self.assertIn("LoRAUpdateOutput", aliases)

    # ---- flush_cache (review r1 N1)
    def _flush(self, text, ctl, idle=True):
        calls = []
        ns = {"torch": SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)), "logger": _logging.getLogger("f"),
              "logging": _logging}
        meth = extract_methods(text, "Scheduler", ("flush_cache",))["flush_cache"]
        exec(compile("from __future__ import annotations\nclass F:\n" + _textwrap.indent(meth, "    "),
                     "<scheduler.py extracted>", "exec"), ns)
        f = ns["F"]()
        f.is_fully_idle = lambda: idle
        rec = lambda name: SimpleNamespace(reset=lambda: calls.append(name), clear=lambda: calls.append(name))
        f.tree_cache, f.req_to_token_pool, f.token_to_kv_pool_allocator, f.grammar_manager = (
            rec("tree"), rec("req"), rec("kv"), rec("grammar"))
        f.reset_metrics = lambda: calls.append("metrics")
        f.draft_worker = None
        f.waiting_queue, f.running_batch = [], SimpleNamespace(reqs=[])
        f._pdmux_lc = ctl
        return f.flush_cache(), calls

    def test_C7g_flush_refused_mid_chunk_even_if_idle(self):
        ctl = _inflight_ctl()
        ok, calls = self._flush(SCHED_P, ctl, idle=True)        # is_fully_idle says idle: the explicit check decides
        self.assertFalse(ok)
        self.assertEqual(calls, [])
        self.assertEqual(ctl.c["refused_flush"], 1)
        ok, calls = self._flush(SCHED_P, maybe_create(server(), on_env(plan="28")), idle=True)
        self.assertTrue(ok)
        self.assertIn("tree", calls)
        text = SCHED_P.replace("            return self._pdmux_lc.refuse_flush()\n", "            pass\n")
        self.assertNotEqual(text, SCHED_P)
        ok, calls = self._flush(text, _inflight_ctl(), idle=True)   # mutant: flushes under the in-flight chunk
        self.assertTrue(ok)
        self.assertIn("tree", calls)


@unittest.skipUnless(HAVE_ENGINE and LP_PY.exists() and SB_PY.exists(), "no local engine tree")
class TestRealSourceBinding(unittest.TestCase):
    """Source-text pins for the parts the World fakes (review r1 m6) and for the M1 logprob reading."""

    def test_model_runner_dispatch_text(self):
        # extracted methods are dedented by 4 (class body indent)
        fwd = {k: _textwrap.indent(v, "    ") for k, v in
               extract_methods(MR_T, "ModelRunner", ("forward", "_forward_raw", "forward_split_prefill")).items()}
        self.assertIn(SPLIT_LINE, fwd["forward_split_prefill"])
        self.assertIn("            self.attn_backend.init_forward_metadata(forward_batch)\n", fwd["forward_split_prefill"])
        self.assertIn("        reinit_attn_backend: bool = False,\n        split_forward_count: int = 1,\n", fwd["forward"])
        self.assertIn("                reinit_attn_backend,\n                split_forward_count,\n", fwd["forward"])
        self.assertIn("        elif forward_batch.forward_mode.is_split_prefill():\n"
                      "            ret = self.forward_split_prefill(\n"
                      "                forward_batch,\n"
                      "                reinit_attn_backend=reinit_attn_backend,\n"
                      "                forward_count=split_forward_count,\n"
                      "            )\n", fwd["_forward_raw"])
        # split prefill is not a cuda-graph mode: _forward_raw never replays a graph for it
        FM = _fm()
        self.assertFalse(FM.SPLIT_PREFILL.is_cuda_graph())

    def test_logprob_fields_reach_the_final_cell(self):
        FM = _fm()
        self.assertTrue(FM.SPLIT_PREFILL.is_extend())             # LogitsMetadata / LogitsProcessor take the extend branch
        lp = LP_PY.read_text()
        self.assertNotIn("ForwardMode.EXTEND", lp)                 # no EXTEND-only test anywhere in the logits processor
        self.assertIn("            forward_batch.forward_mode.is_extend()\n            and forward_batch.return_logprob\n", lp)
        # the split sample call hands a ModelWorkerBatch to ModelRunner.sample, which reads these fields
        tpw = extract_methods(TPW_P, "TpModelWorker", ("forward_batch_split_prefill",))["forward_batch_split_prefill"]
        self.assertIn("next_token_ids = self.model_runner.sample(logits_output, model_worker_batch)", tpw)
        smp = extract_methods(MR_T, "ModelRunner", ("sample",))["sample"]
        used = set(re.findall(r"forward_batch\.([a-z_]+)", smp))
        self.assertEqual(used, {"sampling_info", "return_logprob", "top_logprobs_nums", "token_ids_logprobs",
                                "positions", "forward_mode", "seq_lens"})
        tree = ast.parse(SB_PY.read_text())
        mwb = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelWorkerBatch")
        fields = {a.target.id for a in mwb.body if isinstance(a, ast.AnnAssign)}
        self.assertTrue(used - {"positions"} <= fields, used - fields)   # positions: decode only (prefill uses seq_lens-1)
        self.assertIn("forward_batch.positions\n            if forward_batch.forward_mode.is_decode()", smp)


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

    def test_real_split_line_without_reinit_gives_stale_metadata(self):
        # binds the stale-metadata check to the ENGINE's line: drop `or reinit_attn_backend` from the real
        # forward_split_prefill -> the unmutated controller (reinit=True on resume) still resumes on stale metadata
        self.assertIn(SPLIT_LINE, MR_T)
        text = MR_T.replace(SPLIT_LINE, "        if forward_batch.split_index == 0:\n")
        w = decode_then_long(on_env(plan="14,28,42", force="all:28:2"), mr_text=text).run()
        self.assertTrue(w.kinds("STALE_METADATA"))
        ok = decode_then_long(on_env(plan="14,28,42", force="all:28:2")).run()
        self.assertFalse(ok.kinds("STALE_METADATA"))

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
                         "ret = self._pdmux_lc.", "self._pdmux_lc.on_abort(", "batch_result = self._pdmux_lc.run_cell(",
                         "output = self._pdmux_lc.refuse_inflight(", "return self._pdmux_lc.refuse_flush(",
                         "_pdmux_lc = None")
        for l in refs:
            self.assertTrue(l.startswith(allowed_heads), l)
        # every use is inside an `is not None` guard: count guards vs. call sites
        self.assertEqual(sum(1 for l in code if l.startswith(("if self._pdmux_lc is not None",
                                                               "elif self._pdmux_lc is not None"))), 9)
        self.assertIn("_pdmux_lc = None", code)                      # review r1 m4: class-level default
        self.assertNotIn("preempt", "\n".join(code))
        self.assertNotIn("stash_chunked_request", "\n".join(code))

    def test_tp_worker_patch_defaults_false(self):
        body = self._body(TPW_PATCH)
        self.assertIn("+        reinit_attn_backend: bool = False,", body)
        self.assertIn("+            reinit_attn_backend=reinit_attn_backend,", body)

    @staticmethod
    def _hunk_spans(patch_text):
        """Old-file line spans [start, end] of each hunk (context included)."""
        out = []
        for m in re.finditer(r"^@@ -(\d+),(\d+) ", patch_text, re.M):
            a, n = int(m.group(1)), int(m.group(2))
            out.append((a, a + n - 1))
        return out

    def test_scheduler_patch_avoids_preempt_regions(self):
        spans = self._hunk_spans(self._body(SCHED_PATCH))
        # 11 hook sites; abort_request end + pause_generation head share one hunk
        self.assertEqual(len(spans), 10)
        pre = (ENG / "src/patches/preempt_pb_scheduler.patch").read_text()
        self.assertIn("_get_new_batch_prefill_raw", pre)
        pre_spans = self._hunk_spans(pre)
        for a, b in spans:                                   # no shared (or adjacent) line with any preempt hunk
            for c, d in pre_spans:
                self.assertTrue(b + 1 < c or d + 1 < a, ((a, b), (c, d)))
        if SCHED_U is not None:                              # and no hunk inside the preempt-owned methods
            tree = ast.parse(SCHED_U)
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
            owned = [(f.lineno, f.end_lineno) for f in cls.body if isinstance(f, ast.FunctionDef)
                     and f.name in ("_get_new_batch_prefill_raw", "init_chunked_prefill", "is_fully_idle")]
            self.assertEqual(len(owned), 3)
            for a, b in spans:
                for c, d in owned:
                    self.assertTrue(b < c or d < a, ((a, b), (c, d)))


if __name__ == "__main__":
    unittest.main()
