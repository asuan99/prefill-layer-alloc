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
      boot from 0.  Refused together with preempt_pb policy flags (PDMUX_PREEMPT_PB / _GATE).

INVARIANTS (design sec 3) and where they hold
  I1  runtime off: maybe_create_layerchunk_controller -> None; hooks are `self._pdmux_lc is not None and ...`.
  I2  get_next_batch_to_run returns from its head hook while a chunk is in flight (between_cells): the stock body is skipped.
  I3  `dirty` is set whenever a batch other than the in-flight chunk is returned or processed; run_cell passes
      reinit_attn_backend=dirty to the tp worker.
  I4  in-flight requests are in neither running_batch nor waiting_queue, so retract / running-timeout / waiting-timeout never
      see them; abort_request marks them to_finish (finish after the last cell, exactly like an in-flight chunked request,
      also when cur_batch is an interleaved decode batch); pause_generation other than in_place is refused mid-chunk.
  I5  after_forward makes process_batch_result return before any processing for non-final cells; sampling happens in the tp
      worker only when the final cell returns logits (asserted).
  I6  no admission while a chunk is in flight (same early return as I2); the decode iteration is update_running_batch on
      running_batch only.

MUTATION SWITCHES (GPU gate only, default off; refused unless PDMUX_LAYERCHUNK_MUTATION_GATE=1)
  PDMUX_LAYERCHUNK_MUT_NO_REINIT=1      resume WITHOUT reinit after an interleave (breaks I3; needs FORCE).
  PDMUX_LAYERCHUNK_MUT_NO_STASH_SKIP=1  between cells, run stash_chunked_request(chunked_req) as the stock loop would
                                        (breaks I2; needs a plan with >= 2 cells; only bites on non-final chunks).

UNSUPPORTED (fail fast at construction, or at the first offending batch): preempt_pb's list (tp/dp/pp > 1, overlap schedule,
mixed chunk, dynamic chunking, speculative decoding, hierarchical cache, LoRA, priority scheduling / preemption, dLLM,
HiSparse, PD disaggregation, --enable-pdmux, schedule policy other than fcfs, mamba extra_buffer, SGLANG_TEST_RETRACT) plus
attention CP / DP attention, ngram embedding, non-generation models, a model without forward_split_prefill,
SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY, PDMUX_LAYERCHUNK_DECODE_GATE (E3, not in this build); per batch:
return_logprob, prefill-only, grammar, return_hidden_states, input_embeds, multimodal inputs.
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
RUNTIME_ENVS = (ENV_PLAN, ENV_LEAD, ENV_FORCE, ENV_DECODE_GATE, ENV_LOG, ENV_LOG_GPU, ENV_MUT_NO_REINIT,
                ENV_MUT_NO_STASH_SKIP, ENV_MUT_GATE)
PREEMPT_POLICY_ENVS = ("PDMUX_PREEMPT_PB", "PDMUX_PREEMPT_GATE")   # == preempt_pb.ENV_PB / ENV_GATE (pinned by a test)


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
    preempt_env: bool = False          # a preempt_pb policy flag is set in the env (E2 refusal input)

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
        preempt_env = any(_flag(env, n) for n in PREEMPT_POLICY_ENVS)
        if force is not None and preempt_env:
            raise ValueError(f"{ENV_FORCE} (E2 forced interleave, measurement) together with a preempt_pb policy flag "
                             f"({'/'.join(PREEMPT_POLICY_ENVS)}): the measurement would be contaminated")
        return cls(plan=plan, lead=lead, force=force, log_path=log_path, log_gpu=log_gpu, mut_no_reinit=mnr,
                   mut_no_stash_skip=mns, preempt_env=preempt_env)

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
                 set_time: Optional[Callable[[Any, str], None]] = None):
        self.cfg = cfg
        self.L = int(n_layers)
        self.cells = cfg.plan.cells(self.L)
        self.clock, self.events, self.sink = clock, events, sink
        self._set_time = set_time
        self.active: Optional[Active] = None
        self._ordinal = 0
        self._ev_id = 0
        self._gpu_pending: Deque[Tuple[int, Any, Any]] = deque()
        self.c = {"chunks": 0, "cells": 0, "interleaves": 0, "interleave_skipped_empty": 0, "stops": 0, "reinits": 0,
                  "lead_waits": 0, "lead_wait_s": 0.0, "aborted_inflight": 0, "mut_stash": 0, "mut_reinit_skipped": 0}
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
        chk(self.cfg.force is not None and getattr(s, "_pdmux_pb", None) is not None,
            "E2 forced interleave together with an active preempt_pb controller")
        if bad:
            raise RuntimeError("PDMUX layerchunk unsupported with: " + ", ".join(bad))
        self._emit("boot", config=self.cfg.echo(), n_layers=self.L, cells=[list(c) for c in self.cells])

    # ---- records
    def _emit(self, ev: str, **kw) -> None:
        if self.sink is not None:
            self.sink({"ev": ev, "t": self.clock(), **kw})

    def _poll_gpu(self) -> None:
        q = self._gpu_pending
        while q and self.events.done(q[0][2]):
            ev_id, e0, e1 = q.popleft()
            self._emit("cell_gpu", ev_id=ev_id, gpu_ms=self.events.elapsed_ms(e0, e1))

    # ---- hook A: tail of get_next_batch_to_run (a batch formed by the stock path)
    def on_batch_formed(self, s, batch):
        if batch is None:
            return batch
        if self.active is not None:     # unreachable: the head hook returns first while a chunk is in flight
            raise RuntimeError("PDMUX layerchunk: the stock path formed a batch while a chunk is in flight (I2)")
        mode = batch.forward_mode
        name = getattr(mode, "name", "")
        if name != "EXTEND":
            if name in ("MIXED", "SPLIT_PREFILL"):
                raise RuntimeError(f"PDMUX layerchunk: unexpected {name} batch from the stock path")
            return batch
        self._check_batch(batch)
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

    def _check_batch(self, batch) -> None:
        bad = []
        if getattr(batch, "return_logprob", False):
            bad.append("return_logprob")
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
        if bad:
            raise RuntimeError("PDMUX layerchunk: prefill batch unsupported with: " + ", ".join(bad))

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
            self._emit("cell", **rec)
            return True
        # final cell: hand the batch back to the stock path exactly as an EXTEND batch it formed itself
        batch.split_prefill_finished = True
        batch.forward_mode = type(batch.forward_mode).EXTEND
        batch.split_forward_batch = None
        batch.seq_lens_cpu_cache = None
        batch.split_index = 0
        batch.split_forward_count = 1
        self.active = None
        self._emit("cell", **rec)
        self._emit("chunk_end", ord=a.ordinal, n_cells=len(a.cells), interleaved=a.interleaved, reinits=a.reinits,
                   t_formed=a.t_formed, rids=[r.rid for r in batch.reqs])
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

    # ---- hook F: pause_generation (I4): only in_place leaves an in-flight chunk intact
    def on_pause(self, recv_req) -> None:
        if self.active is not None and getattr(recv_req, "mode", None) != "in_place":
            raise RuntimeError(f"PDMUX layerchunk: pause_generation(mode={getattr(recv_req, 'mode', None)!r}) with a chunk "
                               f"in flight (cell {self.active.idx}/{len(self.active.cells)}) would merge a half-run batch")

    def summary(self) -> Dict[str, Any]:
        return dict(self.c)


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
    logger.info("PDMUX layerchunk ON: %s cells=%s", json.dumps(cfg.echo(), sort_keys=True), list(ctl.cells))
    return ctl
