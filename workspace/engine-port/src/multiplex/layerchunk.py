"""Chunk x layer grid prefill ("layerchunk") for the SGLang v0.5.10 standard scheduler loop -- stages E0-E2.

Design: reports/layerchunk/DESIGN_layerchunk_engine_2026-12-20.html rev0 (sections 2-6).  2026-12-20, engine-porter, CPU only.
Nothing here is a performance claim.  The GPU correctness gate (design sec 6) has NOT been run.

OPT-IN, TWO LEVELS (same convention as preempt_pb.py)
  build    sync_engine_tree.sh installs this file and applies src/patches/layerchunk_scheduler.patch +
           src/patches/layerchunk_tp_worker.patch ONLY when PDMUX_LAYERCHUNK_ENGINE=1 (after the preempt block).
           Unset/0 = the pre-existing tree, ENGINE_DIGEST unchanged.
  runtime  on a patched tree nothing changes unless PDMUX_LAYERCHUNK=1: maybe_create_layerchunk_controller returns None
           and every scheduler hook is one `is None` test (invariant I1).

WHAT IT DOES
  Each prefill extend batch the stock loop forms (event_loop_normal, chunked prefill unchanged) is executed as CELLS =
  (chunk n, layer range [a, b)) through the existing split-prefill path (ForwardMode.SPLIT_PREFILL ->
  TpModelWorker.forward_batch_split_prefill -> ModelRunner.forward_split_prefill -> model.forward_split_prefill), one cell
  per scheduler iteration.  Between two cells of the same chunk the stock iteration body is NOT run (I2): no stash of the
  chunked request, no last_batch filter / merge, no admission, no preempt_pb hook.  The only thing that may run between
  cells is a decode iteration of the running batch (E2 forced interleave here; E3 policy later, hook = `_interleave_wanted`).
  E1  fixed plan (PDMUX_LAYERCHUNK_PLAN) for every chunk, cells back to back.  Control arm = plan "56" (or "full"): ONE
      cell [0, L) through the same split path (no piecewise prefill graph on either arm).
      PDMUX_LAYERCHUNK_LEAD=k: a CUDA event is recorded after each non-final cell and the host waits on the event k cells
      back before returning (k = 0: wait on the cell just issued).  Unset = no event, no wait.
  E2  PDMUX_LAYERCHUNK_FORCE=SEL:LAYER:D  (measurement only, fixed order): on a selected chunk (SEL = all | last |
      <ordinal>), after the cell ending at LAYER, run up to D decode iterations of the running batch (fewer if it empties;
      none if nothing is running), then resume; the resumed cell gets reinit_attn_backend=True iff another forward ran (I3).
      `last` = a batch that continues no chunked request (batch.chunked_req is None).  <ordinal> counts split batches since
      boot from 0, GLOBALLY (not per request): the server's warmup request is the first split batch and consumes ordinal 0
      (and more if its prompt is chunked), so a harness must count warmup batches before choosing an ordinal.

RECORDS (PDMUX_LAYERCHUNK_LOG, JSONL; nothing is written without it)
  every record: ev, t (perf_counter), wall (time.time(), to join with server.log).
  boot      once at construction when the runtime flag is on: config echo incl. the registered plan, n_layers, cells.  A
            single INFO log line "PDMUX layerchunk ON plan=<spec> cells=<...> config=<json>" is written with or without LOG.
  cell      per cell; per-stop fields (stop = forced decode count) on the cell that ends at the stop layer; every cell record
            carries the running counters ("c": chunks, cells, interleaves, interleave_skipped_empty, stops, reinits,
            stock_fallback, mut_stash, mut_reinit_skipped, ...).
  chunk_end per chunk, with the counters.
  summary   the counters, when the scheduler goes idle (tail hook sees no batch) after something changed, at most once per
            SUMMARY_MIN_S seconds; and once at interpreter exit (atexit) if anything changed since the last one.
  stock_fallback / reject_request / refuse_inflight / refuse_flush / pause_downgraded / abort_inflight: per event, with
            reason and rids.
  preempt_pb  ANY preempt_pb runtime flag (PDMUX_PREEMPT_PB / _GATE / _COST / _COST_LOG / _ITER_SYNC) together with
      PDMUX_LAYERCHUNK=1 is refused at boot until E3 (review r1 m5: the combination is untested), also a live controller.

INVARIANTS (design sec 3) and where they hold
  I1  runtime off: maybe_create_layerchunk_controller -> None; hooks are `self._pdmux_lc is not None and ...`.
  I2  get_next_batch_to_run returns from its head hook while a chunk is in flight (between_cells): the stock body is skipped.
  I3  `dirty` is set whenever a batch other than the in-flight chunk is returned or processed; run_cell passes
      reinit_attn_backend=dirty to the tp worker.
  I4  in-flight requests are in neither running_batch nor waiting_queue, so retract / running-timeout / waiting-timeout never
      see them; abort_request marks them to_finish (finish after the last cell, exactly like an in-flight chunked request,
      also when cur_batch is an interleaved decode batch); pause_generation other than in_place is DOWNGRADED to in_place
      mid-chunk (the in-flight chunk is left intact; a warning + record; review r1 m2: no exception in the event loop).
  I7  while a chunk is in flight: flush_cache returns False (explicit, review r1 N1) and weight / LoRA updates get a failure
      response before dispatch (review r1 N3), so no cell runs with other weights than the cells before it.
  I5  after_forward makes process_batch_result return before any processing for non-final cells; sampling happens in the tp
      worker only when the final cell returns logits (asserted).
  I6  no admission while a chunk is in flight (same early return as I2); the decode iteration is update_running_batch on
      running_batch only.

MUTATION SWITCHES (GPU gate only, default off; refused unless PDMUX_LAYERCHUNK_MUTATION_GATE=1)
  PDMUX_LAYERCHUNK_MUT_NO_REINIT=1      resume WITHOUT reinit after an interleave (breaks I3; needs FORCE).
  PDMUX_LAYERCHUNK_MUT_NO_STASH_SKIP=1  between cells, run stash_chunked_request(chunked_req) as the stock loop would
                                        (breaks I2; needs a plan with >= 2 cells; only bites on non-final chunks).

UNSUPPORTED
  boot (fail fast in validate / from_env): preempt_pb's list (tp/dp/pp > 1, overlap schedule, mixed chunk, dynamic chunking,
    speculative decoding, hierarchical cache, LoRA, priority scheduling / preemption, dLLM, HiSparse, PD disaggregation,
    --enable-pdmux, schedule policy other than fcfs, mamba extra_buffer, SGLANG_TEST_RETRACT) plus attention CP / DP attention,
    ngram embedding, non-generation models, a model without forward_split_prefill, SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY,
    piecewise CUDA graph enabled (pass --disable-piecewise-cuda-graph on EVERY arm), a prefill or decode attention backend
    other than flashinfer (reinit sufficiency was read for flashinfer + Mamba2 only), any preempt_pb runtime flag,
    PDMUX_LAYERCHUNK_DECODE_GATE (E3, not in this build).
  per request (handle_generate_request, BEFORE the request can join a chunk; the stock invalid-request path:
    req.set_finish_with_abort(msg) -> 400 BadRequestError to that client, the server keeps running): input-token logprobs
    (return_logprob with 0 <= logprob_start_len < prompt length), prefill-only (max_new_tokens = 0), grammar (json_schema /
    regex / ebnf / structural_tag), return_hidden_states, input_embeds, multimodal inputs.
  SUPPORTED since review r1 M1: output-token logprobs (return_logprob with logprob_start_len = -1, incl. top_logprobs_num and
    token_ids_logprob on the output token).  Code reading [derived, GPU gate NOT run]: ForwardMode.SPLIT_PREFILL.is_extend() is
    True, so LogitsMetadata.from_forward_batch / LogitsProcessor take the stock extend branch on the final cell; the split
    sample call passes a ModelWorkerBatch that carries return_logprob / top_logprobs_nums / token_ids_logprobs / sampling_info /
    seq_lens to ModelRunner.sample exactly as the stock ForwardBatch; run_batch's tail fills extend_input_len_per_req for every
    branch.  Input-token logprobs take the same LogitsProcessor code by reading, but stay refused: outside the GPU gate's scope.
    NOTE a retracted request that asked for output logprobs re-prefills with input-logprob machinery over its own earlier
    output (stock behaviour; extend_logprob_start_len < extend_input_len) -- that path is not refusable per request and runs
    through the split path.
  per batch (backstop; unreachable for requests that passed the entry check): a batch the split path does not serve runs as a
    STOCK extend batch (counter stock_fallback, a warning and a record) instead of raising inside the event loop.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ env names (provisional, design sec 5: rename HERE only)
ENV_BUILD = "PDMUX_LAYERCHUNK_ENGINE"            # build flag (sync_engine_tree.sh); never read at runtime
ENV_ON = "PDMUX_LAYERCHUNK"                      # runtime opt-in
ENV_PLAN = "PDMUX_LAYERCHUNK_PLAN"               # "full" | "56" | "14,28,42" | "every:K"
ENV_LEAD = "PDMUX_LAYERCHUNK_LEAD"               # issue-lead limit in cells (int >= 0), unset = none
ENV_FORCE = "PDMUX_LAYERCHUNK_FORCE"             # E2: SEL:LAYER:D
ENV_DECODE_GATE = "PDMUX_LAYERCHUNK_DECODE_GATE"  # E3: refused in this build
ENV_LOG = "PDMUX_LAYERCHUNK_LOG"                 # JSONL path (per-cell records only when set)
ENV_LOG_GPU = "PDMUX_LAYERCHUNK_LOG_GPU"         # 1 = timed CUDA event pair per cell (needs LOG)
ENV_MUT_NO_REINIT = "PDMUX_LAYERCHUNK_MUT_NO_REINIT"
ENV_MUT_NO_STASH_SKIP = "PDMUX_LAYERCHUNK_MUT_NO_STASH_SKIP"
ENV_MUT_GATE = "PDMUX_LAYERCHUNK_MUTATION_GATE"
ENV_PREFIX = "PDMUX_LAYERCHUNK_"
SUMMARY_MIN_S = 1.0                              # rate limit of the idle summary record (seconds, perf_counter)
RUNTIME_ENVS = (ENV_PLAN, ENV_LEAD, ENV_FORCE, ENV_DECODE_GATE, ENV_LOG, ENV_LOG_GPU, ENV_MUT_NO_REINIT,
                ENV_MUT_NO_STASH_SKIP, ENV_MUT_GATE)
# == preempt_pb.ENV_PB / ENV_GATE / ENV_COST / ENV_COST_LOG / ENV_ITER_SYNC (pinned by a test).  Any of them on + PDMUX_LAYERCHUNK=1
# is refused until E3 (review r1 m5).
PREEMPT_RUNTIME_ENVS = ("PDMUX_PREEMPT_PB", "PDMUX_PREEMPT_GATE", "PDMUX_PREEMPT_COST", "PDMUX_PREEMPT_COST_LOG",
                        "PDMUX_PREEMPT_ITER_SYNC")
# Scheduler request types refused with a failure response while a chunk is in flight (review r1 N3): input class name ->
# (output class name in sglang.srt.managers.io_struct, keyword for the message).
INFLIGHT_REFUSED_REQS = {
    "UpdateWeightFromDiskReqInput": ("UpdateWeightFromDiskReqOutput", "message"),
    "UpdateWeightsFromDistributedReqInput": ("UpdateWeightsFromDistributedReqOutput", "message"),
    "UpdateWeightsFromTensorReqInput": ("UpdateWeightsFromTensorReqOutput", "message"),
    "UpdateWeightsFromIPCReqInput": ("UpdateWeightsFromIPCReqOutput", "message"),
    "InitWeightsUpdateGroupReqInput": ("InitWeightsUpdateGroupReqOutput", "message"),
    "LoadLoRAAdapterReqInput": ("LoRAUpdateOutput", "error_message"),
    "LoadLoRAAdapterFromTensorsReqInput": ("LoRAUpdateOutput", "error_message"),
    "UnloadLoRAAdapterReqInput": ("LoRAUpdateOutput", "error_message"),
}


# ------------------------------------------------------------------ configuration
def _flag(env: Dict[str, str], name: str) -> bool:
    v = env.get(name, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{name} must be 0, 1 or unset (got {v!r})")


@dataclass(frozen=True)
class LayerPlan:
    """Interior cut points of a chunk's layer range.  kind full = one cell [0, L)."""
    spec: str
    kind: str                       # "full" | "list" | "every"
    cuts: Tuple[int, ...] = ()
    every: int = 0

    @classmethod
    def parse(cls, spec: Optional[str]) -> "LayerPlan":
        s = (spec or "").strip()
        if s.lower() in ("", "full", "none"):
            return cls(spec=s or "full", kind="full")
        if s.lower().startswith("every:"):
            k = int(s.split(":", 1)[1])
            if k < 1:
                raise ValueError(f"{ENV_PLAN}: every:K needs K >= 1 (got {k})")
            return cls(spec=s, kind="every", every=k)
        try:
            cuts = tuple(int(x) for x in s.split(","))
        except ValueError:
            raise ValueError(f"{ENV_PLAN}: expected 'full', 'every:K' or a comma list of layer indices (got {s!r})")
        if any(b <= a for a, b in zip(cuts, cuts[1:])) or any(c <= 0 for c in cuts):
            raise ValueError(f"{ENV_PLAN}: cut points must be positive and strictly increasing (got {s!r})")
        return cls(spec=s, kind="list", cuts=cuts)

    def cells(self, n_layers: int) -> Tuple[Tuple[int, int], ...]:
        L = int(n_layers)
        if L < 1:
            raise ValueError("model has no layers")
        if self.kind == "full":
            cuts: List[int] = []
        elif self.kind == "every":
            cuts = list(range(self.every, L, self.every))
        else:
            if self.cuts and self.cuts[-1] > L:
                raise ValueError(f"{ENV_PLAN}={self.spec!r}: cut {self.cuts[-1]} > num_hidden_layers {L}")
            cuts = [c for c in self.cuts if c < L]        # "56" on a 56-layer model = no cut
        edges = [0] + cuts + [L]
        return tuple(zip(edges[:-1], edges[1:]))


@dataclass(frozen=True)
class ForceSpec:
    sel: str            # "all" | "last" | "<int>"
    layer: int
    n_decode: int

    @classmethod
    def parse(cls, spec: str) -> "ForceSpec":
        parts = spec.strip().split(":")
        if len(parts) != 3:
            raise ValueError(f"{ENV_FORCE} must be SEL:LAYER:D (got {spec!r})")
        sel = parts[0].strip().lower()
        if sel not in ("all", "last"):
            if not sel.isdigit():
                raise ValueError(f"{ENV_FORCE}: SEL must be all, last or a chunk ordinal >= 0 (got {parts[0]!r})")
        layer, n = int(parts[1]), int(parts[2])
        if layer < 1 or n < 1:
            raise ValueError(f"{ENV_FORCE}: LAYER >= 1 and D >= 1 required (got {spec!r})")
        return cls(sel=sel, layer=layer, n_decode=n)

    def selects(self, ordinal: int, batch: Any) -> bool:
        if self.sel == "all":
            return True
        if self.sel == "last":
            return getattr(batch, "chunked_req", None) is None
        return ordinal == int(self.sel)


@dataclass
class LayerChunkConfig:
    plan: LayerPlan
    lead: Optional[int] = None
    force: Optional[ForceSpec] = None
    log_path: Optional[str] = None
    log_gpu: bool = False
    mut_no_reinit: bool = False
    mut_no_stash_skip: bool = False

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> Optional["LayerChunkConfig"]:
        env = dict(os.environ if env is None else env)
        on = _flag(env, ENV_ON)
        set_names = sorted(k for k, v in env.items()
                           if k.startswith(ENV_PREFIX) and k != ENV_BUILD and str(v).strip() != "")
        if not on:
            if set_names:           # never a silent stock run with grid knobs set
                raise ValueError(f"{', '.join(set_names)} set but {ENV_ON} is not 1")
            return None
        unknown = [k for k in set_names if k not in RUNTIME_ENVS]
        if unknown:
            raise ValueError(f"unknown {ENV_PREFIX}* variable(s): {', '.join(unknown)}")
        if env.get(ENV_DECODE_GATE, "").strip():
            raise ValueError(f"{ENV_DECODE_GATE} (E3 decode-urgent layer stop) is not in this build")
        plan = LayerPlan.parse(env.get(ENV_PLAN))
        lead_s = env.get(ENV_LEAD, "").strip()
        lead = None
        if lead_s:
            lead = int(lead_s)
            if lead < 0:
                raise ValueError(f"{ENV_LEAD} must be >= 0 (got {lead})")
        force_s = env.get(ENV_FORCE, "").strip()
        force = ForceSpec.parse(force_s) if force_s else None
        log_path = env.get(ENV_LOG, "").strip() or None
        log_gpu = _flag(env, ENV_LOG_GPU)
        if log_gpu and not log_path:
            raise ValueError(f"{ENV_LOG_GPU}=1 needs {ENV_LOG}")
        mnr, mns = _flag(env, ENV_MUT_NO_REINIT), _flag(env, ENV_MUT_NO_STASH_SKIP)
        gate = _flag(env, ENV_MUT_GATE)
        if (mnr or mns) and not gate:
            raise ValueError(f"mutation switch set ({ENV_MUT_NO_REINIT}/{ENV_MUT_NO_STASH_SKIP}) without "
                             f"{ENV_MUT_GATE}=1: mutations exist for the GPU correctness gate only")
        if gate and not (mnr or mns):
            raise ValueError(f"{ENV_MUT_GATE}=1 without a mutation switch")
        if mnr and force is None:
            raise ValueError(f"{ENV_MUT_NO_REINIT}=1 needs {ENV_FORCE} (no interleave = nothing to mutate)")
        pe = [n for n in PREEMPT_RUNTIME_ENVS if env.get(n, "").strip() not in ("", "0")]
        if pe:
            raise ValueError(f"{ENV_ON}=1 together with preempt_pb runtime flag(s) {', '.join(pe)}: the combination is "
                             "refused until E3 (untested; review r1 m5)")
        return cls(plan=plan, lead=lead, force=force, log_path=log_path, log_gpu=log_gpu, mut_no_reinit=mnr,
                   mut_no_stash_skip=mns)

    def echo(self) -> Dict[str, Any]:
        return {"plan": self.plan.spec, "lead": self.lead,
                "force": (None if self.force is None else f"{self.force.sel}:{self.force.layer}:{self.force.n_decode}"),
                "log_gpu": self.log_gpu, "mut_no_reinit": self.mut_no_reinit, "mut_no_stash_skip": self.mut_no_stash_skip}


# ------------------------------------------------------------------ CUDA events behind a tiny interface (CPU tests inject a fake)
class CudaEvents:
    """Events are recorded on the CURRENT stream: in event_loop_normal that is the schedule stream, on which the
    non-overlap forward is issued."""

    def __init__(self):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"{ENV_LEAD}/{ENV_LOG_GPU} need CUDA")
        self._torch = torch

    def record(self, timing: bool = False):
        e = self._torch.cuda.Event(enable_timing=timing)
        e.record()
        return e

    def wait(self, e) -> None:
        e.synchronize()

    def done(self, e) -> bool:
        return bool(e.query())

    def elapsed_ms(self, a, b) -> float:
        return float(a.elapsed_time(b))


class JsonlSink:
    def __init__(self, path: str):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.fh = open(path, "a", buffering=1)

    def __call__(self, rec: Dict[str, Any]) -> None:
        self.fh.write(json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n")


# ------------------------------------------------------------------ in-flight chunk ("P" in the design)
@dataclass
class Active:
    batch: Any
    cells: Tuple[Tuple[int, int], ...]
    ordinal: int
    t_formed: float
    stop_after: Optional[int]               # E2: forced stop after the cell ending at this layer
    idx: int = 0                            # next cell to run
    pending: int = 0                        # decode iterations still to interleave at the current stop
    dirty: bool = False                     # another forward ran since this chunk's last cell (I3)
    interleaved_since: int = 0              # interleaves since the last cell (record)
    interleaved: int = 0
    reinits: int = 0
    lead_q: Deque[Any] = field(default_factory=deque)
    cell: Optional[Dict[str, Any]] = None


def _nbytes(t) -> int:
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


class LayerChunkController:
    """All engine access is duck-typed so CPU tests can drive it with a fake scheduler / tp worker."""

    def __init__(self, cfg: LayerChunkConfig, n_layers: int, clock: Callable[[], float] = time.perf_counter,
                 events: Any = None, sink: Optional[Callable[[Dict[str, Any]], None]] = None,
                 set_time: Optional[Callable[[Any, str], None]] = None, wall: Callable[[], float] = time.time):
        self.cfg = cfg
        self.L = int(n_layers)
        self.cells = cfg.plan.cells(self.L)
        self.clock, self.events, self.sink, self.wall = clock, events, sink, wall
        self.io = None                      # io_struct override (CPU tests); None = import sglang.srt.managers.io_struct
        self._summary_dirty = False
        self._summary_t: Optional[float] = None
        self._set_time = set_time
        self.active: Optional[Active] = None
        self._ordinal = 0
        self._ev_id = 0
        self._gpu_pending: Deque[Tuple[int, Any, Any]] = deque()
        self.c = {"chunks": 0, "cells": 0, "interleaves": 0, "interleave_skipped_empty": 0, "stops": 0, "reinits": 0,
                  "lead_waits": 0, "lead_wait_s": 0.0, "aborted_inflight": 0, "mut_stash": 0, "mut_reinit_skipped": 0,
                  "rejected_requests": 0, "stock_fallback": 0, "refused_inflight": 0, "refused_flush": 0,
                  "pause_downgraded": 0}
        f = cfg.force
        if f is not None and f.layer not in {b for _, b in self.cells[:-1]}:
            raise ValueError(f"{ENV_FORCE}: layer {f.layer} is not an interior cut of plan {cfg.plan.spec!r} "
                             f"(cells {list(self.cells)})")
        if cfg.mut_no_stash_skip and len(self.cells) < 2:
            raise ValueError(f"{ENV_MUT_NO_STASH_SKIP}=1 needs a plan with >= 2 cells (got {cfg.plan.spec!r})")
        if (cfg.lead is not None or cfg.log_gpu) and self.events is None:
            raise ValueError("lead limit / GPU log need an event backend")

    # ---- validation (construction: every attribute exists after Scheduler.__init__ reached the hook)
    def validate(self, s) -> None:
        sa = s.server_args
        bad: List[str] = []

        def chk(cond, what):
            if cond:
                bad.append(what)

        chk(int(getattr(s, "tp_size", 1) or 1) > 1, "tp_size > 1")
        chk(int(getattr(s, "dp_size", 1) or 1) > 1, "dp_size > 1")
        chk(int(getattr(s, "pp_size", 1) or 1) > 1, "pp_size > 1")
        chk(int(getattr(s, "attn_cp_size", 1) or 1) > 1, "attention context parallel")
        chk(bool(getattr(sa, "enable_dp_attention", False)), "DP attention")
        chk(bool(getattr(s, "enable_overlap", False)), "overlap schedule (use --disable-overlap-schedule)")
        chk(bool(getattr(s, "is_mixed_chunk", False)), "--enable-mixed-chunk (a partial chunk cannot share a forward)")
        chk(bool(getattr(s, "enable_dynamic_chunking", False)), "dynamic chunking")
        sp = getattr(s, "spec_algorithm", None)
        chk(sp is not None and hasattr(sp, "is_none") and not sp.is_none(), "speculative decoding")
        chk(bool(getattr(s, "enable_hierarchical_cache", False)), "hierarchical cache")
        chk(bool(getattr(s, "enable_lora", False)), "LoRA")
        chk(bool(getattr(s, "enable_priority_scheduling", False)), "priority scheduling")
        chk(bool(getattr(s, "enable_priority_preemption", False)), "priority preemption")
        chk(getattr(s, "dllm_config", None) is not None, "dLLM")
        chk(bool(getattr(s, "enable_hisparse", False)), "HiSparse")
        dm = getattr(s, "disaggregation_mode", None)
        chk(dm is not None and getattr(dm, "name", str(dm)).upper() != "NULL", "PD disaggregation")
        chk(bool(getattr(sa, "enable_pdmux", False)) or bool(getattr(s, "enable_pdmux", False)),
            "--enable-pdmux (green-context loop)")
        chk(str(getattr(sa, "schedule_policy", "fcfs")) != "fcfs", "--schedule-policy other than fcfs")
        chk(str(getattr(sa, "mamba_scheduler_strategy", "no_buffer")) not in ("no_buffer", "auto"),
            "--mamba-scheduler-strategy extra_buffer")
        chk(bool(getattr(s, "use_ngram_embedding", False)), "ngram embedding")
        chk(not bool(getattr(s, "is_generation", True)), "non-generation (embedding / reward) model")
        chk(_test_retract(), "SGLANG_TEST_RETRACT")
        chk(_strict_busy_check(), "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY")
        model = getattr(getattr(getattr(s, "tp_worker", None), "model_runner", None), "model", None)
        chk(model is None or not callable(getattr(model, "forward_split_prefill", None)),
            "model without forward_split_prefill")
        chk(not bool(getattr(sa, "disable_piecewise_cuda_graph", False)),
            "piecewise CUDA graph (pass --disable-piecewise-cuda-graph on every arm)")
        backends = _attention_backends(s)
        chk(any(b != "flashinfer" for b in backends),
            f"attention backend(s) {backends} (prefill, decode): only flashinfer (reinit read for flashinfer + Mamba2)")
        chk(getattr(s, "_pdmux_pb", None) is not None, "an active preempt_pb controller (refused until E3)")
        if bad:
            raise RuntimeError("PDMUX layerchunk unsupported with: " + ", ".join(bad))
        self._emit("boot", plan=self.cfg.plan.spec, config=self.cfg.echo(), n_layers=self.L,
                   cells=[list(c) for c in self.cells])

    # ---- records
    def _emit(self, ev: str, **kw) -> None:
        if ev not in ("boot", "summary"):
            self._summary_dirty = True
        if self.sink is not None:
            self.sink({"ev": ev, "t": self.clock(), "wall": self.wall(), **kw})

    def emit_summary(self, why: str) -> None:
        """Counters record; only if something happened since the last one."""
        if not self._summary_dirty:
            return
        self._summary_dirty = False
        self._summary_t = self.clock()
        self._emit("summary", why=why, c=self.summary())

    def _maybe_idle_summary(self) -> None:
        if not self._summary_dirty or self.sink is None:
            return
        if self._summary_t is not None and self.clock() - self._summary_t < SUMMARY_MIN_S:
            return
        self.emit_summary("idle")

    def _poll_gpu(self) -> None:
        q = self._gpu_pending
        while q and self.events.done(q[0][2]):
            ev_id, e0, e1 = q.popleft()
            self._emit("cell_gpu", ev_id=ev_id, gpu_ms=self.events.elapsed_ms(e0, e1))

    # ---- hook A: tail of get_next_batch_to_run (a batch formed by the stock path)
    def on_batch_formed(self, s, batch):
        if batch is None:               # the scheduler is idle this iteration: rate-limited counters record
            self._maybe_idle_summary()
            return batch
        if self.active is not None:     # unreachable: the head hook returns first while a chunk is in flight
            raise RuntimeError("PDMUX layerchunk: the stock path formed a batch while a chunk is in flight (I2)")
        mode = batch.forward_mode
        name = getattr(mode, "name", "")
        if name != "EXTEND":
            if name in ("MIXED", "SPLIT_PREFILL"):
                raise RuntimeError(f"PDMUX layerchunk: unexpected {name} batch from the stock path")
            return batch
        bad = self._check_batch(batch)
        if bad:     # backstop: the entry check (refuse_request) makes this unreachable for requests it saw
            self.c["stock_fallback"] += 1
            logger.warning("PDMUX layerchunk: prefill batch runs as a STOCK extend batch (unsupported: %s)", ", ".join(bad))
            self._emit("stock_fallback", why=bad, rids=[r.rid for r in batch.reqs])
            return batch
        if self.cfg.log_gpu:
            self._poll_gpu()
        batch.forward_mode = type(mode).SPLIT_PREFILL
        batch.split_index = 0
        batch.split_prefill_finished = False
        batch.split_forward_batch = None
        batch.seq_lens_cpu_cache = None
        ordinal = self._ordinal
        self._ordinal += 1
        f = self.cfg.force
        stop = f.layer if (f is not None and f.selects(ordinal, batch)) else None
        self.active = Active(batch=batch, cells=self.cells, ordinal=ordinal, t_formed=self.clock(), stop_after=stop)
        batch.split_forward_count = self.cells[0][1] - self.cells[0][0]
        self.c["chunks"] += 1
        return batch

    def _check_batch(self, batch) -> List[str]:
        """Batch-level features the split path does not serve.  return_logprob is NOT here (review r1 M1): output-token
        logprobs are served; input-token logprob requests are refused per request at entry (refuse_request)."""
        bad = []
        if getattr(batch, "is_prefill_only", False):
            bad.append("prefill-only request")
        if getattr(batch, "has_grammar", False):
            bad.append("grammar")
        if getattr(batch, "return_hidden_states", False):
            bad.append("return_hidden_states")
        if getattr(batch, "input_embeds", None) is not None:
            bad.append("input_embeds")
        mm = getattr(batch, "multimodal_inputs", None)
        if mm and any(x is not None for x in mm):
            bad.append("multimodal inputs")
        return bad

    # ---- hook G: handle_generate_request tail, BEFORE the grammar queue / waiting queue (review r1 M1 / m2)
    @staticmethod
    def request_refusal(req) -> List[str]:
        bad = []
        if getattr(req, "return_logprob", False):
            start = getattr(req, "logprob_start_len", -1)
            n = len(getattr(req, "origin_input_ids", None) or ())
            if start is not None and 0 <= int(start) < n:
                bad.append(f"input-token logprobs (logprob_start_len={start} < prompt length {n}; output-token logprobs "
                           "are supported with logprob_start_len=-1)")
        if getattr(req, "is_prefill_only", False):
            bad.append("prefill-only request (max_new_tokens=0)")
        sp = getattr(req, "sampling_params", None)
        if sp is not None and any(getattr(sp, k, None) is not None for k in ("json_schema", "regex", "ebnf", "structural_tag")):
            bad.append("grammar (json_schema / regex / ebnf / structural_tag)")
        if getattr(req, "return_hidden_states", False):
            bad.append("return_hidden_states")
        if getattr(req, "input_embeds", None) is not None:
            bad.append("input_embeds")
        if getattr(req, "multimodal_inputs", None) is not None:
            bad.append("multimodal inputs")
        return bad

    def refuse_request(self, req) -> bool:
        """True = the request was turned into the stock invalid-request abort (set_finish_with_abort: a one-token prefill that
        finishes with a 400 BadRequestError to that client); the caller queues it exactly as the stock invalid-request path."""
        bad = self.request_refusal(req)
        if not bad:
            return False
        req.set_finish_with_abort("PDMUX layerchunk (PDMUX_LAYERCHUNK=1): request unsupported with: " + "; ".join(bad))
        # set_finish_with_abort clears grammar / multimodal / logprob; also clear what the split path cannot serve, so the
        # one-token abort prefill does not drag its batch into the stock fallback
        req.input_embeds = None
        req.return_hidden_states = False
        self.c["rejected_requests"] += 1
        self._emit("reject_request", rid=req.rid, why=bad)
        return True

    # ---- hook H: process_input_requests, before dispatch, ONLY while a chunk is in flight (review r1 N3)
    def refuse_inflight(self, recv_req, io: Any = None):
        """A failure response for a weight / LoRA update that arrives between two cells; None = dispatch as stock."""
        spec = INFLIGHT_REFUSED_REQS.get(type(recv_req).__name__)
        if spec is None or self.active is None:
            return None
        if io is None:
            io = self.io
        if io is None:
            from sglang.srt.managers import io_struct as io
        out_cls, msg_kw = spec
        msg = (f"PDMUX layerchunk: {type(recv_req).__name__} refused while a prefill chunk is in flight "
               f"(cell {self.active.idx}/{len(self.active.cells)}); retry")
        self.c["refused_inflight"] += 1
        self._emit("refuse_inflight", req=type(recv_req).__name__, ord=self.active.ordinal, next_cell=self.active.idx)
        logger.warning(msg)
        return getattr(io, out_cls)(success=False, **{msg_kw: msg})

    # ---- hook I: flush_cache head, ONLY while a chunk is in flight (review r1 N1)
    def refuse_flush(self) -> bool:
        self.c["refused_flush"] += 1
        self._emit("refuse_flush", ord=self.active.ordinal if self.active else None)
        logger.warning("PDMUX layerchunk: cache not flushed because a prefill chunk is in flight")
        return False

    # ---- hook B: head of get_next_batch_to_run while a chunk is in flight (I2, I6)
    def between_cells(self, s):
        a = self.active
        if self.cfg.log_gpu:
            self._poll_gpu()
        if self.cfg.mut_no_stash_skip and s.chunked_req is not None:     # MUTATION: breaks I2
            s.stash_chunked_request(s.chunked_req)
            self.c["mut_stash"] += 1
        if self._interleave_wanted(s, a) > 0:
            rb = s.running_batch
            if not rb.is_empty() and not rb.is_prefill_only:
                s.running_batch = s.update_running_batch(rb)
                if not s.running_batch.is_empty():
                    a.pending -= 1
                    a.dirty = True
                    a.interleaved_since += 1
                    a.interleaved += 1
                    self.c["interleaves"] += 1
                    return s.running_batch
            a.pending = 0
            self.c["interleave_skipped_empty"] += 1
        return a.batch

    def _interleave_wanted(self, s, a: Active) -> int:
        """Decode iterations wanted before the next cell.  E2: the forced count set at the stop.  E3 hook point (not in
        this build): a policy would decide here, at a cell boundary, e.g. with preempt_pb.decode_urgent."""
        return a.pending

    # ---- hook C: run_batch for a SPLIT_PREFILL batch (one cell)
    def run_cell(self, s, batch):
        a = self.active
        if a is None or batch is not a.batch:
            raise RuntimeError("PDMUX layerchunk: SPLIT_PREFILL batch outside an in-flight chunk")
        lo, hi = a.cells[a.idx]
        if batch.split_index != lo or batch.split_forward_count != hi - lo:
            raise RuntimeError(f"PDMUX layerchunk: cell [{lo},{hi}) but batch at split_index={batch.split_index} "
                               f"count={batch.split_forward_count}")
        final = hi == self.L
        reinit = a.dirty and not self.cfg.mut_no_reinit
        if a.dirty and self.cfg.mut_no_reinit:
            self.c["mut_reinit_skipped"] += 1
        if a.idx == 0 and self._set_time is not None:
            self._set_time(batch.reqs, "set_prefill_run_batch_start_time")
        ev_id, e0 = None, None
        if self.cfg.log_gpu:
            self._ev_id += 1
            ev_id = self._ev_id
            e0 = self.events.record(timing=True)
        t0 = self.clock()
        res = s.tp_worker.forward_batch_split_prefill(batch, reinit_attn_backend=reinit)
        t1 = self.clock()
        if final and self._set_time is not None:
            self._set_time(batch.reqs, "set_prefill_run_batch_end_time")
        e1 = None
        if self.cfg.log_gpu or (self.cfg.lead is not None and not final):
            e1 = self.events.record(timing=self.cfg.log_gpu)
        if self.cfg.log_gpu:
            self._gpu_pending.append((ev_id, e0, e1))
        wait_s = 0.0
        if self.cfg.lead is not None:
            if final:
                a.lead_q.clear()        # the final cell's result is synchronized by process_batch_result_prefill
            else:
                a.lead_q.append(e1)
                while len(a.lead_q) > self.cfg.lead:
                    tw = self.clock()
                    self.events.wait(a.lead_q.popleft())
                    wait_s += self.clock() - tw
                    self.c["lead_waits"] += 1
                self.c["lead_wait_s"] += wait_s
        if reinit:
            a.reinits += 1
            self.c["reinits"] += 1
        a.cell = {"ord": a.ordinal, "a": lo, "b": hi, "i": a.idx, "n_cells": len(a.cells), "final": final,
                  "t0": t0, "t1": t1, "wait_s": wait_s, "reinit": reinit, "interleaved_before": a.interleaved_since,
                  "ev_id": ev_id}
        a.dirty = False
        a.interleaved_since = 0
        self.c["cells"] += 1
        return res

    # ---- hook D: head of process_batch_result.  True = skip the stock processing (I5)
    def after_forward(self, s, batch, result) -> bool:
        a = self.active
        if a is None:
            return False
        if batch is not a.batch:
            a.dirty = True              # any other forward between two cells (I3)
            return False
        lo, hi = a.cells[a.idx]
        final = hi == self.L
        nxt = getattr(result, "next_token_ids", None)
        if final == (nxt is None):
            raise RuntimeError(f"PDMUX layerchunk: cell [{lo},{hi}) of {self.L} returned next_token_ids={nxt is not None}")
        fb = batch.split_forward_batch
        if fb is not None and getattr(fb, "split_index", hi) != hi:
            raise RuntimeError(f"PDMUX layerchunk: forward batch at layer {fb.split_index}, expected {hi}")
        rec = a.cell or {}
        if not final:
            rec["held_bytes"] = _nbytes(getattr(fb, "hidden_states", None)) + _nbytes(getattr(fb, "residual", None))
        batch.split_index = hi
        a.idx += 1
        if not final:
            if a.stop_after is not None and hi == a.stop_after:
                a.pending = self.cfg.force.n_decode
                self.c["stops"] += 1
                rec["stop"] = a.pending
            nlo, nhi = a.cells[a.idx]
            batch.split_forward_count = nhi - nlo
            self._emit("cell", c=self.summary(), **rec)
            return True
        # final cell: hand the batch back to the stock path exactly as an EXTEND batch it formed itself
        batch.split_prefill_finished = True
        batch.forward_mode = type(batch.forward_mode).EXTEND
        batch.split_forward_batch = None
        batch.seq_lens_cpu_cache = None
        batch.split_index = 0
        batch.split_forward_count = 1
        self.active = None
        self._emit("cell", c=self.summary(), **rec)
        self._emit("chunk_end", ord=a.ordinal, n_cells=len(a.cells), interleaved=a.interleaved, reinits=a.reinits,
                   t_formed=a.t_formed, rids=[r.rid for r in batch.reqs], c=self.summary())
        return False

    # ---- hook E: abort_request (I4).  finish_abort = the scheduler module's FINISH_ABORT class
    def on_abort(self, recv_req, finish_abort) -> None:
        a = self.active
        if a is None:
            return
        for req in a.batch.reqs:
            if req.finished() or req.to_finish is not None:
                continue
            if getattr(recv_req, "abort_all", False) or req.rid.startswith(recv_req.rid):
                req.to_finish = finish_abort()      # finishes after its last cell, like an in-flight chunked request
                self.c["aborted_inflight"] += 1
                self._emit("abort_inflight", rid=req.rid, ord=a.ordinal, next_cell=a.idx)

    # ---- hook F: pause_generation (I4): only in_place leaves an in-flight chunk intact.  True = handled here: the caller
    # sets _engine_paused and returns before the stock last_batch merge / retract (review r1 m2: no exception in the loop).
    def on_pause(self, recv_req) -> bool:
        mode = getattr(recv_req, "mode", None)
        if self.active is None or mode == "in_place":
            return False
        self.c["pause_downgraded"] += 1
        self._emit("pause_downgraded", mode=mode, ord=self.active.ordinal, next_cell=self.active.idx)
        logger.warning("PDMUX layerchunk: pause_generation(mode=%r) with a chunk in flight (cell %d/%d) is done as in_place: "
                       "a %s pause would merge a half-run batch", mode, self.active.idx, len(self.active.cells), mode)
        return True

    def summary(self) -> Dict[str, Any]:
        return dict(self.c)


def _attention_backends(s) -> Tuple[Optional[str], Optional[str]]:
    """(prefill, decode) backend strings as the model runner realized them, else as ServerArgs.get_attention_backends
    resolves them."""
    mr = getattr(getattr(s, "tp_worker", None), "model_runner", None)
    p, d = getattr(mr, "prefill_attention_backend_str", None), getattr(mr, "decode_attention_backend_str", None)
    if p is not None and d is not None:
        return p, d
    sa = s.server_args
    base = getattr(sa, "attention_backend", None)
    return (getattr(sa, "prefill_attention_backend", None) or base, getattr(sa, "decode_attention_backend", None) or base)


def _test_retract() -> bool:
    try:
        from sglang.srt.environ import envs

        return bool(envs.SGLANG_TEST_RETRACT.get())
    except Exception:
        return os.environ.get("SGLANG_TEST_RETRACT", "").strip() not in ("", "0", "false", "False")


def _strict_busy_check() -> bool:
    try:
        from sglang.srt.environ import envs

        return bool(envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get())
    except Exception:
        return os.environ.get("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", "").strip() not in ("", "0")


def _engine_set_time():
    try:
        from sglang.srt.observability.req_time_stats import set_time_batch

        return set_time_batch
    except Exception:
        return None


def maybe_create_layerchunk_controller(scheduler: Any, env: Optional[Dict[str, str]] = None) -> Optional[LayerChunkController]:
    """None unless PDMUX_LAYERCHUNK=1 (runtime opt-in).  Bad values / unsupported servers raise at boot."""
    cfg = LayerChunkConfig.from_env(env)
    if cfg is None:
        return None
    n_layers = int(scheduler.model_config.num_hidden_layers)
    events = CudaEvents() if (cfg.lead is not None or cfg.log_gpu) else None
    sink = None
    if cfg.log_path:
        path = cfg.log_path
        tp_rank = int(getattr(scheduler, "tp_rank", 0) or 0)
        if tp_rank:
            path = f"{path}.tp{tp_rank}"
        sink = JsonlSink(path)
    ctl = LayerChunkController(cfg, n_layers, events=events, sink=sink, set_time=_engine_set_time())
    ctl.validate(scheduler)
    logger.info("PDMUX layerchunk ON plan=%s cells=%s config=%s", cfg.plan.spec, list(ctl.cells),
                json.dumps(cfg.echo(), sort_keys=True))
    if sink is not None:
        import atexit

        atexit.register(ctl.emit_summary, "exit")
    return ctl
