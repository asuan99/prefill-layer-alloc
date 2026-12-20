# SGLang v0.5.10 dev-tree edits for Zamba2 (re-apply if `sglang_engine_dev` rebuilt)

Dev tree: `/scratch/$USER/whlee/sglang_engine_dev/python/sglang/srt/`. New files are
copied under `workspace/engine-port/src/`; the edits to *existing* sglang files:

1. **NEW** `configs/zamba2.py`  ← copy from `src/configs/zamba2.py`.
   `Zamba2Config(HFZamba2Config)` + props: `mamba2_cache_params`, `mamba_layer_ids`
   (=all layers), `full_attention_layer_ids` (=hybrid_layer_ids), `mamba_chunk_size`
   (=chunk_size), `layers_block_type_list`.

2. **NEW** `models/zamba2.py`  ← copy from `src/models/zamba2.py`. `EntryClass=[Zamba2ForCausalLM]`.

3. `utils/hf_transformers_utils.py` — after the `AutoConfig.register` loop, add:
   ```python
   from sglang.srt.configs.zamba2 import Zamba2Config as _SGLZamba2Config
   with contextlib.suppress(ValueError):
       AutoConfig.register("zamba2", _SGLZamba2Config, exist_ok=True)
   ```
   (HF already registers "zamba2"; the suppress-only loop won't override → need exist_ok.)

4. `configs/__init__.py` — `from sglang.srt.configs.zamba2 import Zamba2Config` + add
   `"Zamba2Config"` to `__all__`.

5. `model_executor/model_runner.py` —
   (a) add `Zamba2Config` to the `from sglang.srt.configs import (...)` block;
   (b) in the `mamba2_config` property, add `| Zamba2Config` to the isinstance gate
       (so Zamba2 uses `HybridLinearAttnBackend`);
   (c) `maybe_update_ngram_token_table`: `ngram_embedding_info =
       getattr(forward_batch, "ngram_embedding_info", None)` (pdmux-path fix, P1.0).

Boot: `--dtype bfloat16` required (mamba conv-dtype default bf16 vs model fp16).

## P1.3 (NemotronH pdmux) — additional dev-tree edit
6. `models/nemotron_h.py` — add `forward_split_prefill` to `NemotronHForCausalLM`
   (enables pdmux on hybrid models). Full method: `src/patches/nemotron_h_forward_split_prefill.patch`.
   Boot NemotronH needs `--disable-piecewise-cuda-graph` on py3.14 (inductor/Union).

## P1.4+ (Zamba2 fast attn) — additional dev-tree edit
7. `layers/attention/triton_backend.py` — v_head_dim init: broaden the hybrid
   condition from `hybrid_gdn_config` to `mambaish_config` (covers mamba2 hybrids
   NemotronH/Zamba2), so triton doesn't query layer-0 KV on models where layer 0
   isn't attention. Enables `--attention-backend triton` for Zamba2 (fast, correct;
   flashinfer NaNs on head_dim=160). Patch: `src/patches/triton_backend_mambaish_vheaddim.patch`.

## P1.5 (Zamba2 pdmux port) — all inside `models/zamba2.py` (item 2 covers re-apply)
Verified: plain + layer_aware pdmux boot OK ("Paris" correct, NO_CRASH under
concurrent long-ctx load; jobs 831123/831135). Additions to `Zamba2ForCausalLM` /
`Zamba2Model`:
- `Zamba2ForCausalLM.forward_split_prefill(input_ids, positions, forward_batch,
  split_interval, input_embeds=None)` — enables pdmux SPLIT_PREFILL on the hybrid.
  Threads `forward_batch.hidden_states` (+ `forward_batch.zamba_original` = cloned
  embeddings) across split windows; forward_batch persists across split calls.
- `Zamba2Model.forward` decode loop rewritten race-safe (per-layer target stream +
  `wait_stream` at each switch = data-dep + safety vs default stream). Modes read from
  `PDMUX_FIXED_DECODE_SM_FILE`: numeric `<sm>@<ctx>` → pin all decode layers to N SM
  (sweep); `layer_aware` → Zamba2HybridLayer (9, no-GQA attn, SM-sensitive) stay on
  base/reserved, ~45 pure-mamba layers drop to `PDMUX_LA_FLOOR_SM` (default 16).
- Fix: `_fixed` parse guards `_sm_part.isdigit()` (else `int("layer_aware")` crashes).
Serving env for layer_aware: `PDMUX_FIXED_DECODE_SM_FILE=<file with "layer_aware">` +
`PDMUX_LA_FLOOR_SM=16` (no `PDMUX_LA_RESERVE` — Zamba2 reserve is by layer type, not
data-driven like NemotronH). Boot: `--attention-backend triton` (head_dim 160).

## P1.6 (agnostic_v2 policy) — inside `models/{nemotron_h,zamba2}.py` (items 2/6 cover re-apply)
New mode `agnostic_v2`: uniform decode-SM reservation **sized to the (cheap, SM-
insensitive) attention layer** = pin ALL decode layers to a low floor
`PDMUX_AGN2_SM` (default 16), maximizing prefill reclaim but NOT protecting the
SM-sensitive layers. Contrast:
- **agnostic (v1)** = reserve for the SM-hungry layer (mamba) → high uniform N, protective.
- **agnostic_v2** = reserve for the attention layer → low uniform N, max reclaim, unprotected.
- **layer_aware** = per-layer: reclaim on insensitive, protect on sensitive.
Both models parse `_sm_part == "agnostic_v2"` → `_fixed = PDMUX_AGN2_SM` (reuses the
fixed-N `_tgt` path; add `"agnostic_v2"` to NemotronH's non-numeric exclusion list —
Zamba2's `.isdigit()` guard already excludes it). Serving env: mode file
`agnostic_v2` + `PDMUX_AGN2_SM=16`. Harness: `p1_4_serving.sbatch`/`p1_4_zb_serving.sbatch`
now run 4 policies; boot check `p1_4_zb_pdmux_check.sbatch agnostic_v2` /
`p1_4_la_check.sbatch agnostic_v2`.

## P1.7 (additional hybrids) — edits to existing sglang model files (mirror in src/models/)
8. `models/falcon_h1.py` — add `FalconH1ForCausalLM.forward_split_prefill` (enables
   pdmux on the SPATIAL hybrid; threads (hidden, residual) + embedding_multiplier +
   final_layernorm). Boot flashinfer (head_dim 128); `--disable-piecewise-cuda-graph`.
   Copy: `src/models/falcon_h1.py`.
9. `models/granitemoehybrid.py` — add `GraniteMoeHybridModel._get_gctx_decode_stream`
   + green-ctx decode-SM pin & per-layer-type CUDA-event timing in `.forward` (env-gated
   `SGLANG_GRANITE_TIMING`/`PDMUX_FIXED_DECODE_SM_FILE`, dormant by default; emits `GMHLT`
   log). For measuring Granite Mamba2-SSD decode SM-sensitivity. Boot flashinfer + bf16 +
   `--disable-piecewise-cuda-graph`. Copy: `src/models/granitemoehybrid.py`.

Cached weights used (P1.7): tiiuae/Falcon-H1-3B-Base, Zyphra/Zamba2-{1.2B,7B-Instruct};
downloaded ibm-granite/granite-4.0-h-micro-base (login-node internet). Harness:
`p1_7_zb_smsens.sbatch <model>`, `p1_7_granite_smsens.sbatch`, `p1_7_bench_one.sbatch
<policy> <model> <backend>`, `p1_7_fh1_check.sbatch <plain|pdmux> [model]`.

## R0b (graduated per-type layer-aware) — inside `models/zamba2.py` (item 2 covers re-apply)
10. `models/zamba2.py` `Zamba2Model.forward` `_tgt`: env `PDMUX_LA_SM_MAP="mamba:54,attn:96"`
    pins each layer TYPE to its own decode-SM green-ctx (`_get_gctx_decode_stream(N)`),
    generalizing the 2-level binary la (full/`PDMUX_LA_FLOOR_SM`) into graduated per-type
    allocation. Backward-compatible: unset → legacy binary behavior. Added to test whether
    per-type allocation beats uniform agnostic (it does not — see `results/r0b/`). Copy:
    `src/models/zamba2.py`. Harness `results/r0b/r0b_graduated_bench.sbatch <agn|la_bin|g_<mamba>_<attn>> <rep>`.

## R1 observer와 R2 true dual-worker

R1은 독립 queue/thread가 아니라 observer였으므로 architecture result로 사용하지
않는다. R2는 `src/multiplex/{profile,controller,telemetry}.py`, 두 host-thread
runtime, `src/patches/pdmux_thread_local_role.patch`를 추가한다. 수동 복사 대신
`scripts/bootstrap/sync_engine_tree.sh`를 사용하며 source hash를 run manifest에
보존한다. `PDMUX_TRUE_DUAL_WORKER=1`은 thread-local role capability가 없으면
시작을 거부한다.

11. **NEW** `multiplex/dual_worker.py` — copied from
`src/multiplex/dual_worker.py`. Defines `PrefillWorker`,
`DecodeWorker`, `SharedGpuArbiter`, `PhaseCoordinator`, and their composed
`DualWorkerState`. It has no CUDA/model imports and is safe to unit-test on a
CPU-only node.

12. `multiplex/multiplexing_mixin.py` — imports the dual-worker state and
connects it to `init_pdmux`, `update_split_prefill_batch`, and the ordinary
`event_loop_pdmux` path. Enable with `PDMUX_DUAL_WORKER=1`; unset or `0` keeps
the established baseline behavior. `event_loop_pdmux_coord` and all
per-layer switching paths are intentionally unchanged.

The external dev tree used for runtime validation is
`/scratch/ehmoon/whlee/sglang_engine_dev/python`. The tracked copies under
`workspace/engine-port/src/` are the re-application source of truth. The
corresponding design and experiment boundary are documented in
`reports/dual_worker_design.md`. Submit the current R1 launcher from
`scripts/r1_dual_worker/`; job reports and raw artifacts belong under
`reports/r1_dual_worker/` and `results/r1_dual_worker/`, respectively.

## Stage 0 negative-control — pure Mamba2 (state-spaces/mamba2-2.7b), 2026-07-25

Goal: boot a PURE-SSM model (no attention/MLP) under the pdmux green-ctx
cudagraph path as the decode SM-insensitivity lower-bound anchor. Native
mamba_ssm checkpoint (single `pytorch_model.bin`, `backbone.*` keys, NO
`architectures`/`model_type`/tokenizer in config.json).

13. **NEW** `configs/mamba2.py` ← `src/configs/mamba2.py`. `Mamba2Config`
    **subclasses NemotronHConfig** (so `model_runner.mamba2_config` /
    `mambaish_config` isinstance gates engage with ZERO model_runner change),
    `model_type="mamba2_ssm"` (NOT "mamba2" — transformers v5 ships a built-in
    incompatible "mamba2" config; a distinct type avoids the suppress(ValueError)
    registration collision). Forces `layers_block_type=["mamba"]*n_layer` and
    sets `self.n_groups` (NemotronH.mamba2_cache_params reads it; real NemotronH
    JSON carries it, pure-mamba wrapper does not).

14. **NEW** `models/mamba2.py` ← `src/models/mamba2.py`. `Mamba2ForCausalLM`
    **subclasses NemotronHForCausalLM**; reuses forward / forward_split_prefill /
    cuda-graph mamba hooks. Overrides only `load_weights` for native keys:
    `backbone.`→`model.`, `.embedding.`→`.embed_tokens.`, `mixer.A_log`→`mixer.A`
    (a_weight_loader computes A=-exp(A_log)); `lm_head.weight` skipped (tied).
    `EntryClass=[Mamba2ForCausalLM]`. Key-map verified vs real 2.7b .bin
    (579 keys, 0 unmapped, 0 uncovered).

15. Tracked patch `src/patches/mamba2_pure_ssm_arch.patch` (4 existing files):
    (a) `configs/__init__.py` — import + `__all__` add `Mamba2Config`.
    (b) `utils/hf_transformers_utils.py` — add `Mamba2Config` to the
        `from sglang.srt.configs import (...)` block AND to `_CONFIG_REGISTRY`
        list (so AutoConfig routes model_type "mamba2_ssm" → Mamba2Config).
    (c) `server_args.py` — new `elif model_arch in ["Mamba2ForCausalLM"]` branch
        calling `_handle_mamba_radix_cache(support_mamba_cache=True,
        support_mamba_cache_extra_buffer=False, sm100_default_attention_backend=
        "triton")`. Unlike NemotronH it does NOT forbid the triton attn backend
        (there are zero attention layers; the full-attn sub-backend is created
        but never dispatched to).
    (d) `model_executor/model_runner_kv_cache_mixin.py` — **cell_size==0 guard**
        in `profile_max_num_token`: pure-SSM has 0 attention layers ⇒
        num_layers=0 ⇒ cell_size=0 ⇒ ZeroDivisionError at
        `int(rest_memory*(1<<30)) // cell_size`. Guard sizes the token pool by
        `max_mamba_cache_size * context_len` instead (per-request cost is the
        fixed mamba state, not per-token KV).

`sync_engine_tree.sh` installs files 13–14 and applies patch 15 (grep-guarded on
the server_args branch); all four runtime files added to the SHA-256 manifest.

**Converter** `scripts/models/convert_mamba2_native.py`: writes an HF-format
wrapper dir (config.json model_type=mamba2_ssm + arch=Mamba2ForCausalLM, dims
read from the actual .bin shapes) + symlinks `pytorch_model.bin` (NO rewrite) +
copies the GPT-NeoX-20B tokenizer if resolvable. Built wrapper:
`hf_cache/mamba2-2.7b-sglang/`.

**Boot smoke (drop-in to stage0_smoke.sbatch):**
`MODEL=/scratch/ehmoon/whlee/prefill-layer-alloc/hf_cache/mamba2-2.7b-sglang`
plus `--tokenizer-path EleutherAI/gpt-neox-20b` (native repo ships no tokenizer;
NOT in offline cache — must be provided). `--dtype float16` (checkpoint is fp16).

**UNVERIFIED (GPU-only, experiment-runner):** actual boot + green-ctx cudagraph
capture + decode replay with ZERO attention layers is not yet validated. Known
risks beyond the cell_size guard: the full-attn sub-backend init + whole-decode
cudagraph capture path have never run with an empty attention-layer set. If boot
fails, fallback = NemotronH mamba-dominant config (mostly-M hybrid_override).

## Stage 0 negative-control — pure Mamba2 zero-attention crash #2 (2026-07-25)

Second zero-attention boot crash (after cell_size==0). `TritonAttnBackend.__init__`
(triton_backend.py:103) probes `token_to_kv_pool.get_v_head_dim()` unconditionally
for mambaish models; for pure-Mamba2 the `HybridLinearKVPool.full_kv_pool` has an
empty `v_buffer` (0 full-attention layers) => `get_value_buffer(0)` IndexErrors in
`init_attention_backend()`, before green-ctx/cudagraph capture.

16. `mem_cache/memory_pool.py` — `HybridLinearKVPool.get_v_head_dim` (memory_pool.py
    :1412) guarded: `if self.full_layer_nums == 0: return self.head_dim`. The
    attention backend is still fully constructed (and the pdmux
    `decode_attn_backend_group` too) but never dispatched to (zero RadixAttention
    layers); the returned head_dim only sizes unused decode scratch buffers
    (self.v_head_dim at triton_backend.py:290/450). NemotronH/Zamba2
    (full_layer_nums>=1) take the unchanged branch => no hybrid regression. Only
    other `get_v_head_dim` caller is aiter_backend.py (AMD, unused on A100).
    Appended to `src/patches/mamba2_pure_ssm_arch.patch`; memory_pool.py added to
    the sync SHA-256 manifest.

## P5 instrumentation rework — Zamba2 per-layer-type timing (2026-08-04)

Audit of job 858811 (`results/r0c/decode_knee_vs_ctx.*`) confirmed three
**instrumentation** defects. **Model numerics unchanged** — this edit touches
measurement only.

17. `models/zamba2.py` — instrumentation rewritten (item 2 still covers re-apply,
    and the file is now **installed by `sync_engine_tree.sh` and in the SHA-256
    manifest**, so it is no longer a manual copy):
    - **Buckets symmetrised.** `_ZT_BUCKETS = ("attn","mlp","other","mamba")`,
      disjoint and covering the layer loop. `attn` = the WHOLE
      `Zamba2Attention.forward` (qkv_proj + adapters + core + o_proj), wrapped
      from `Zamba2AttentionDecoderLayer.forward`; `mlp` = the whole
      `Zamba2MLP.forward`; `other` = layernorms, the concat, the hybrid
      `.linear`, the residual adds and the output alloc; `mamba` = the whole
      `MambaMixer2` call (**definition unchanged** => mamba numbers stay
      comparable with 858811). Pre-fix, `attn` covered only the RadixAttention
      core and everything else was unbucketed.
    - **`_ZT_DIAG = ("attn_core",)`** reproduces the pre-fix `attn` definition,
      NESTED inside `attn` and EXCLUDED from the closure sum, so old and new runs
      can be compared directly.
    - **Closure gate.** A separate event pair times the whole layer loop;
      `closure = sum(_ZT_BUCKETS)/loop` is emitted per block and per mode, and a
      `ZBLT_CLOSURE_FAIL` warning fires below `SGLANG_ZAMBA_CLOSURE_MIN`
      (default 0.95). Deliberately NOT a timeline partition (that would be an
      identity, cf. methodology gate on identity-valued gates).
    - **Block accumulator.** `self._zt_blk` is reset at EVERY emit; the legacy
      running mean (`self._zt_acc`, reset only on mode change) is KEPT and
      emitted alongside, so pre-fix reports stay reproducible.
    - **Shape guard.** `(bs, ntok)` is read every timed forward; a block whose
      shape changes is emitted with `dirty=1`.
    - **`SGLANG_ZAMBA_TIMING_EVERY`** overrides the emit period (legacy default
      30 decode / 4 prefill forwards).
    - **Emit tag is now `ZBLT2` / `ZBPT2`.** The `attn` bucket means something
      different, so a pre-2026-08-04 `grep "ZBLT mode="` must MISS rather than
      silently read a redefined quantity. Consequence: these existing harnesses
      produce EMPTY result lines if rerun and need their grep updated first —
      `results/r0c/decode_knee_vs_ctx.sbatch` (superseded, banner added),
      `results/r0c/r0c_knee_isolate.sbatch`, `triage/p1_4_zamba2_ctxsens.sbatch`,
      `triage/p1_7_zb_smsens.sbatch`, `results/prefill_knee/prefill_knee.sbatch`,
      `results/prefill_knee/knee2d.sbatch`, `results/prefill_knee/knee2d_wide.sbatch`
      (+ `analyze_knee2d_wide.py`).
    - Instrumentation-OFF path short-circuits on a single `_ZT["on"]` dict read
      per layer (no lambda allocation, statement sequence unchanged); CUDA events
      are pooled/recycled; the layer loop is wrapped in `try/finally` so a raising
      layer cannot leave the global timing flag set.

    Harness: `results/r0c/decode_knee_vs_ctx_v2.sbatch` (randomised SM-arm order
    from a recorded seed, one discarded warm-up round per arm, all block emits
    kept, per-cell closure + O(1)-in-ctx negative-control record, 4 ctx x 5 SM x
    n=3). Analyzer `results/r0c/analyze_decode_knee_vs_ctx_v2.py` refuses to print
    a knee unless both gates pass. GPU correctness gate (prepared, unsubmitted):
    `results/r0c/zamba2_timing_smoke.sbatch`. CPU regression:
    `tests/test_zamba2_instrumentation.py`.

## Gate 2 direct head-of-line-blocking probe (2026-08-06)

18. **NEW** `multiplex/holb_probe.py` ← `src/multiplex/holb_probe.py`, installed by
    `sync_engine_tree.sh` and hashed in the manifest.
19. Tracked patch `src/patches/holb_probe_scheduler_hooks.patch` (1 existing file,
    `managers/scheduler.py`; grep-guarded on `maybe_create_holb_probe`, idempotent):
    - import `maybe_create_holb_probe`;
    - class-level `Scheduler.holb_probe = None` (so `run_batch` can read the
      attribute unconditionally);
    - `self.holb_probe = maybe_create_holb_probe(self)` at the end of `__init__`;
    - three `begin/end` brackets inside `run_batch`, one per forward-dispatch
      branch: overlap generation, pdmux `forward_batch_split_prefill`, non-overlap
      generation. All three use the ambient `torch.cuda.current_stream()`, so the
      hook has **no arm-specific branch** -- it is the same code for
      `event_loop_overlap`, `event_loop_normal` and `event_loop_pdmux`.
    - **DEFAULT OFF.** Without `PDMUX_HOLB_PATH` the three sites are two
      `is not None` checks per forward and no probe object exists.
    - `managers/scheduler.py` enters the SHA-256 manifest for the first time with
      this change: manifests written before 2026-08-06 simply lack that line, so
      line-for-line comparison of the pre-existing entries (e.g. against jobs
      873944/873945) is unaffected.
    Design + arm-symmetry argument + known biases:
    `results/p1_gates/gate2/DIRECT_BLOCKING_DESIGN.md`.
    CPU regression: `tests/test_holb_probe.py`.

## CP-0 prerequisite P1: chunked-prefill instrumentation (2026-08-28)

20. **NEW** `multiplex/chunk_probe.py` <- `src/multiplex/chunk_probe.py`, installed
    by `sync_engine_tree.sh` and hashed in the manifest. Produces the two counters
    `PREREG_CP0_2026-08-28.md` section 2.1 registers (`n_requests_chunked`,
    `n_chunk_events`) plus per-forward extend tokens, for **every** arm. Before
    this the tree had no chunked-prefill observation outside the pdmux mixin
    (`grep -rn "num_chunked|chunk_count|chunked_prefill_count" sglang/srt/` -> 0).
21. Tracked patch `src/patches/chunk_probe_scheduler_hook.patch` (1 existing file,
    `managers/scheduler.py`; grep-guarded on `maybe_install_chunk_probe`,
    idempotent). **ONE hunk, two statements**, anchored on
    `self.init_deterministic_inference_config()`:
    - a function-local `from sglang.srt.multiplex.chunk_probe import
      maybe_install_chunk_probe`;
    - `self.chunk_probe = maybe_install_chunk_probe(self)`.
    - **DEFAULT OFF, and stronger than the holb precedent**: without
      `PDMUX_CHUNK_PROBE_PATH` the function returns `None` *before installing
      anything*, so `PrefillAdder.add_one_req` / `add_one_req_ignore_eos` /
      `add_chunked_req` and `Scheduler.run_batch` remain the pristine engine
      functions -- there is not even an `is not None` test on the admission path.
      When ON, the instrumentation is five method wrappers installed at scheduler
      construction; `uninstall_wrappers` restores the originals (used by the CPU
      tests, not by the engine).
    - **WHY THIS ANCHOR.** The first draft inserted next to the holb hook and
      thereby broke `test_holb_probe.py::TestSchedulerHooksInstalled::
      test_patch_reapplies_the_hooks_and_nothing_else`: an insertion inside a
      mirrored patch's context window costs that patch its reversibility. The
      existing test caught it; the anchor is now outside both holb windows and
      `tests/test_chunk_probe.py::TestSchedulerHookInstalled` pins the separation
      and re-applies both patches together.
    - **WHY THE SCHEDULER LAYER.** `server_args.py:1254-1259` derives
      `piecewise_cuda_graph_max_tokens` from `chunked_prefill_size`, `:1397-1415`
      keeps only capture sizes `<= max_tokens` (empty list for cps -1), and
      `model_runner.py:2486-2490` then disables piecewise CUDA graph. The negative
      control (`--chunked-prefill-size -1`) is therefore the one arm whose prefill
      runs eager, so a counter inside a graph-captured prefill path would let it
      pass for the wrong reason (acceptance test P1-g).
    Mechanism list, detection argument and the counted/not-counted enumeration:
    the module docstring of `src/multiplex/chunk_probe.py`.
    CPU regression: `tests/test_chunk_probe.py` (drives the **real**
    `PrefillAdder` with stub caches), `tests/test_cp0_p1_tools.py`.
    Offline tools + acceptance harness: `results/cp_baseline/`
    (`analyze_chunk_probe.py`, `check_p1_acceptance.py`, `p1_accept_workload.py`,
    `p1e_expectations.json`, `p1_accept.sbatch` -- **written, not submitted**).

## R2 admission-limit latch fix (2026-09-11)

22. `multiplex/multiplexing_mixin.py` <- `src/multiplex/multiplexing_mixin.py`
    (installed by `sync_engine_tree.sh`; manifest hash `25d170e0...` ->
    `fdea4c32...`). Fixes the stale-True `r2_admission_limited` latch
    (`reports/r2_decoupling_review_2026-07-24.md` item 4), whose fix had been on
    hold until the 2026-09-11 return to the R2 track.
    - **Defect.** The latch is written only by `_r2_decide_idx`, which runs only
      while a split prefill batch is in flight, and read only by
      `update_split_prefill_batch`, which reaches the check only when no split
      prefill batch is in flight. Once the last in-span decision said "limited",
      admission stopped for the rest of the run.
    - **Change.** Two same-line edits plus two helpers appended at the end of the
      class (no earlier line moves, so `scripts/discipline/line_citations.json`
      stays valid: `--check --all` 50 compared, 0 violations):
      the R2 gate in `event_loop_pdmux` also fires on decode-only iterations
      while the latch is set (`_r2_admission_recheck`), and
      `update_split_prefill_batch` releases the latch when the running batch is
      empty (`_r2_admission_holds`). New telemetry events, emitted only when the
      latch is set: `r2_admission_recheck`, `r2_admission_released`.
    - **Scope.** `FixedPolicy` never sets `admission_limited`, so
      `PDMUX_R2_POLICY` unset/fixed runs are unchanged (latch stays False, no
      new events). Only generic/hybrid (`CoarseGrainedController`) are affected.
      cudagraph: no new stream group, capture shape or eager path. For
      generic/hybrid a decode-only R2 decision may now switch the partition
      (drain + index change, the same code as an in-span switch); decode then
      replays the graph captured for that stream index (`cuda_graph_runner`
      key `f"{stream_idx}_{bs}"`).
    - **Rejected alternative.** Clear-on-drain: every read happens after a drain,
      so it would make the latch False at every read, i.e. delete the admission
      limit.
    CPU regression: `tests/test_r2_admission_latch.py` (drives the real
    `event_loop_pdmux` on CPU; `PDMUX_MIXIN_UNDER_TEST=<file>` runs it against a
    variant file without touching this tree).
    GPU correctness harness (legacy vs `PDMUX_TRUE_DUAL_WORKER=1`, fixed D44,
    cudagraph ON): `results/r2_correctness/` -- **written, not submitted**.

## True-dual split-prefill ownership fix (2026-09-11, GPU job 907032)

23. `multiplex/multiplexing_mixin.py` <- `src/multiplex/multiplexing_mixin.py`
    (manifest hash `fdea4c32...` -> `0b88c07c...`). Fixes the crash that killed
    both `PDMUX_TRUE_DUAL_WORKER=1` boots of `results/r2_correctness/job_907032`
    on their first split prefill (the server's own warm-up request):
    `AttributeError: 'NoneType' object has no attribute 'forward_mode'`.
    - **Defect.** `event_loop_pdmux` submitted the prefill chunk to the prefill
      worker thread and then, without waiting, advanced the same ScheduleBatch
      (`split_prefill_finished`, `split_index = next_split_index`). The worker's
      `run_batch` -> `tp_worker.forward_batch_split_prefill` builds
      `split_forward_batch` only when it reads `split_index == 0`; the scheduler
      thread's stores won the race, so the first chunk read a non-zero index and
      passed `split_forward_batch=None` to the model forward. The legacy loop
      never raced (synchronous `run_batch`: read, then advance). Present since
      the R2 true-dual wiring; independent of item 22 (reproduced on CPU on both
      `25d170e0` and `fdea4c32`).
    - **Change.** The advance is applied only after `prefill_future.result()` on
      the true-dual path; the legacy statements and their order are unchanged
      (they now sit under `if prefill_future is None`). No GPU-side change, no
      new stream group, capture shape or eager path.
    CPU regression: `tests/test_true_dual_prefill_ownership.py` (deterministic
    eager/deferred task interleavings + real worker threads + legacy
    bookkeeping equivalence); loop fakes shared with `test_r2_admission_latch.py`
    via `tests/pdmux_loop_fakes.py`.

## Hybrid model files brought under sync + manifest (2026-09-13, GPU 0)

24. `models/{nemotron_h,falcon_h1,granitemoehybrid}.py` — items 6, 8, 9 above
    were **manual copies** and were **absent from the hash manifest**, so any
    campaign served by NemotronH / Falcon-H1 / Granite-4 recorded no provenance
    for the model implementation it ran — including the `forward_split_prefill`
    methods that are the reason PD-mux SPLIT_PREFILL works on those models at
    all. `scripts/bootstrap/sync_engine_tree.sh` now installs all three from
    `src/models/` and hashes them.
    - Verified **byte-identical** before the change
      (`sha256 src/models/X.py == sha256 <dev tree>/sglang/srt/models/X.py` for
      all three: nemotron_h `713333e8…`, falcon_h1 `3fb851ad…`,
      granitemoehybrid `b97f8312…`), so the install is a no-op on the current
      tree and a repair on any rebuilt one. No dev-tree bytes changed.
    - Also added as **hash-only** (pristine upstream, NOT installed):
      `configs/{nemotron_h,falcon_h1,granitemoehybrid}.py` and
      `configs/mamba_utils.py`. These decide the served geometry —
      `configs/nemotron_h.py` maps `hybrid_override_pattern` to
      `layers_block_type` (which layer index is attention vs mamba) and
      `mamba_utils.Mamba2StateShape` turns that into `mamba_cache_per_req`, i.e.
      how much state one in-flight request holds, which is what a capacity
      (lambda*) label rests on.
    - **Manifest: 17 -> 24 entries, appended at the end.** The first 17 lines and
      their order are unchanged, so `sha256sum -c` on a pre-2026-09-13 manifest
      (e.g. `results/r2_correctness/job_907100/runtime_source_manifest.sha256`)
      checks exactly the same 17 files as before. Cross-job comparisons must now
      read as "the original 17 still agree **and** 7 new entries exist", not
      "17/17 identical".

## E-1 per-iteration phase events, `PDMUX_PHASE_EVENTS` (2026-10-04, GPU 0, uncommitted draft)

25. `multiplex/multiplexing_mixin.py` <- `src/multiplex/multiplexing_mixin.py`
    (installed by `sync_engine_tree.sh`; file sha256 `e2a97b42...` -> `ba5835aa...`).
    Default-OFF observation events for the E-1 cap campaign
    (`results/e1_cap_vessl/PREREG_E1_CAP_VESSL_2026-10-04.md` sec 5):
    `prefill_span_start` / `prefill_span_end` / `decode_iteration` on the existing
    async telemetry writer, emitted only where work happens (never on idle loop spins).
    - **Line-neutral.** Five same-line edits (`; hook(...)`): the `init_pdmux`
      `dual_worker_trace_error_logged` line, `_dual_worker_start_prefill`,
      `_dual_worker_prefill_ready`, the legacy loop's `decode_done = True` line and its
      decode `synchronize()` line; everything else appended at the end of the class and
      file. `check_line_citations.py --check --all` = 201 compared, 0 violations against
      a dev tree synced to this file (an UNSYNCED sibling dev tree reports 43 "ambiguous
      across 2 DIFFERENT contents" -- that is the stale tree, not a moved line).
    - **Default OFF.** Unset/"0" -> every hook returns after one attribute test; "1"
      requires `PDMUX_TELEMETRY_PATH` and is refused under `PDMUX_LA_COORD`; any other
      value is refused. Observation only: no scheduling/admission/partition input.
      cudagraph: host-side Python only; no new stream group, capture shape or eager path.
    - **Cross-track effect.** This changes one of the 25 entries the lambda0 VESSL runner
      compares to job 908623 (`ABORT_ENGINE_TREE_DRIFT`): a lambda0 Job submitted at a
      commit containing this change aborts by design.
    CPU regression: `tests/test_phase_events.py` (real `event_loop_pdmux` on CPU fakes;
    6 mutants via `PDMUX_MIXIN_UNDER_TEST`, unmutated control). GPU output-equivalence
    gate (CG2, greedy 16 prompts ON vs OFF) runs at the start of every E-1 Job --
    **written, not submitted**.

## Multi-GPU M2: TP fail-fast, per-rank outputs, device assert (2026-10-12, GPU 0, uncommitted draft, branch `multigpu-scaling`)

Design `reports/multigpu_scaling_design_2026-10-12.md` sec 2-1/2-5/4-1, audit R-3/R-4.
All installed by `sync_engine_tree.sh`; reproduced on `sglang_engine_dev_multigpu`
(manifest 27 entries, second sync byte-identical = idempotent).

26. **NEW** `multiplex/multigpu_guard.py` <- `src/multiplex/multigpu_guard.py` (stdlib only).
    `tp_pdmux_violations(tp_size, env)`: for tp_size > 1 allowed = legacy loop AND
    `PDMUX_R2_POLICY` unset/fixed AND `PDMUX_SLO_SCHED`/`PDMUX_LA_COORD`/
    `PDMUX_TRUE_DUAL_WORKER` unset (literal: absent or ""); dp_size > 1 not refused
    (independent replicas, reasoning in the module docstring). `rank_suffixed_path` /
    `rank_fields`: `.dp{d}` then `.tp{t}` before the last suffix; at tp=dp=1 the path
    string is returned untouched and the field dict is empty.
27. `multiplex/multiplexing_mixin.py` (sha `ba5835aa...` -> `c2483a14...`). **Line-neutral**:
    four same-line edits (`init_pdmux` first statement = `_pdmux_multigpu_init(self)`, before
    `initialize_stream_groups`; trace path suffix; `static_fields=` on the telemetry writer;
    green read-out path suffix + rank fields) and helpers appended at the module end.
    `check_line_citations.py --check --all` = 201 compared, 0 violations (run through a
    symlinked workspace whose `sglang_engine_dev` -> the M2-synced tree).
28. `multiplex/telemetry.py`: optional `static_fields` merged into every record by
    `setdefault` (explicit emit fields win). Default empty -> byte-identical records
    (golden line pinned in `tests/test_multigpu_guard.py`, verified against the pre-change file).
29. `multiplex/holb_probe.py`, `multiplex/chunk_probe.py`: path naming gains `.dp{rank}` when
    dp_size > 1 (before: every DP replica appended to one file); `.tp{rank}` naming and the
    tp=dp=1 path unchanged; `dp_rank` tag only when dp_size > 1. Line-neutral same-line edits.
30. Tracked patch `src/patches/pdmux_context_device_assert.patch` -> `multiplex/pdmux_context.py`
    (previously pristine and unhashed; now manifest entry 26, `multigpu_guard.py` = entry 27,
    both APPENDED). One `assert device == gpu_id` inside the `divide_sm` (auto-grid) branch,
    the only reader of `current_device()`; manual_divisions configs never execute it.
    Line-neutral (`pdmux_context.py:124-138` citation intact). Under TP/DP > 1 on the stock
    launcher it fires for every gpu_id != 0 (init_pdmux precedes ModelRunner.set_device) --
    by design; workaround = manual_divisions or `SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1`.
- **Cross-track effect.** Changes 4 of the 25 registered entries and adds 2. Every sealed
  registration that compares the full entry set (N2 `n2_plan.engine_check`, N3, E2 VESSL
  `ENGINE_ALLOWED_DIFF`) refuses a tree built from this change -- intended fail-closed;
  those campaigns must run from a pre-M2 commit. `tests/test_e2_vessl.py`
  `test_head_mixin_is_src_mirror` fails on this branch for exactly that reason.
- **cudagraph.** Init-time Python and file naming only: no new stream group, capture shape,
  switch point or eager path. TP>1 PD-mux correctness itself is **unverified** (M2g, not run).
CPU regression: `tests/test_multigpu_guard.py` (31 tests: hand-written predicate table,
9 mutants killed + unmutated control, init_pdmux wiring AST + mutant, golden telemetry
line, device-assert behaviour on fake torch incl. pristine negative control) and
`tests/test_m2g_skeleton.py` (M2g comparator skeleton; superseded 2026-10-12 by `tests/test_m2g_gate.py`, skeleton file removed).

## Decision 15: I-5 admission probe sync + Triton causal_conv1d int64 offsets (2026-10-20, GPU 0, uncommitted draft, branch `engine-sync-i5-int64`)

ONE ENGINE_DIGEST change for both (decision 15, `results/anchor_audit/DECISION_headline_G_shapeC_2026-10-19.md`).
31. **NEW** `multiplex/admission_probe.py` <- `src/multiplex/admission_probe.py` (I-5, commit 85283a06),
    added to the sync install loop; manifest entry **28** (APPENDED).
32. Tracked patch `src/patches/admission_probe_scheduler_hook.patch` -> `managers/scheduler.py`
    (entry 10 changes). Applied by sync after holb + chunk (grep guard `maybe_install_admission_probe`).
    One hunk in `run_scheduler_process`, after the Scheduler class: no class line moves. On a pristine
    tree (VESSL order: sync -> manual edits) it applies at offset -3, no fuzz; the result is
    byte-identical to applying it on the live manual-edited tree (scratch check 2026-10-20).
33. Tracked patch `src/patches/triton_causal_conv1d_int64.patch` ->
    `layers/attention/mamba/causal_conv1d_triton.py` (previously pristine upstream and unhashed; now
    manifest entry **29**, APPENDED). Two same-line casts in `_causal_conv1d_fwd_kernel`:
    `chunk_offset = tl.program_id(1).to(tl.int64)` (:69) and `sequence_start_index = ....to(tl.int64)`
    (:77). Line-neutral (:83/:267/:304 audit citations intact). Both casts are needed: with the
    chunk_offset cast alone the chunk-0 conv_state tail read `(start + idx_tokens_last) * stride_x_token`
    stays i32 and wraps at seqlen >= 94,788 (CPU TTIR, sm_80, triton 3.5.0: 4/6 stride multiplies i32).
    `_causal_conv1d_update_kernel` NOT changed (idx_seq * stride terms need batch > ~94k to wrap).
- `scripts/bootstrap/engine_digest.py` EXPECTED_ENTRIES 27 -> 29 (pathless-v1 definition unchanged).
- Predicted ENGINE_DIGEST (pathless-v1, 29 entries) = `2b1ab05434d722347a367590b976cfb2ac13476220e51f4b7429ad055a58699a`
  for the branch bytes as of this entry -- reproduced twice on CPU: sync on a scratch copy of the live
  tree, and `install_runtime.sh` on a `git archive` of the pristine dev-tree HEAD. Same tree with the
  int64 patch reversed (falsification arm) = `206e95ec63a2ac95b1c506dc34dc0e883ec2b4f5579e1488dc54cc658bfaae24`.
  Any byte change to the 29 files before commit changes it; re-derive with
  `engine_digest.py digest --runtime <synced tree>`.
- **Cross-track effect (fail-closed, intended).** Every plan sealed on the 27-entry digest `82a5fc5b...`
  refuses a tree built from this change: M3 rev12 (`results/multigpu/ENGINE_DIGEST.txt`,
  `mg_job_common.sh` ABORT_ENGINE_DIGEST, `mg_plan.preflight_gate` PREFLIGHT_PASS
  `merge_tree_engine_digest`), G5(a) sealed-tree records, preflight_cl3 PASS records, and anything
  comparing the full entry set (N2/N3/E2, already pinned pre-M2). The 27-entry engine_digest.py
  cannot read a 29-entry manifest (rc 2), and vice versa.
- **cudagraph.** admission hook = init-time, default OFF. int64 casts = prefill (extend) kernel only;
  decode capture unaffected; no eager forcing.
CPU regression: `tests/test_conv1d_int64_patch.py` (14 tests: forward/reverse identity, line-neutral,
5 mutants killed + pristine negative control, sync wiring/order, TTIR i32/i64 count incl. the
chunk_offset-only mutant, TRITON_INTERPRET self-test of the GPU unit harness `scripts/vessl/conv1d_int64_unit.py` incl. 2 harness mutants); `tests/test_engine_digest.py` / `tests/test_mg_agnostic_manual_equiv.py`
entry counts 27 -> 29. GPU correctness gate: NOT RUN.

## Decision 16 O-2: I-4 decode forward GPU time + I-6 cudagraph padding, same digest change (2026-10-20, GPU 0, uncommitted draft, branch `engine-sync-i5-int64`)

Same ENGINE_DIGEST change as items 31-33 (the 29-entry `2b1ab054...` was never deployed or sealed; it is
superseded, not a separate step). Spec: SPEC_common_measurement_v0 sec 9 I-4/I-6; arm symmetry: PREREG
cost-model rev1 audit MAJOR 7 (decode_iteration exists only in the PD-mux mixin).
34. **NEW** `multiplex/decode_probe.py` <- `src/multiplex/decode_probe.py`, added to the sync install loop;
    manifest entry **30** (APPENDED). Tracked patch `src/patches/decode_probe_scheduler_hook.patch` ->
    `managers/scheduler.py` (entry 10 changes again): one hunk in `run_scheduler_process` right after the I-5
    admission hook (its context), applied by sync after the admission patch (grep guard
    `maybe_install_decode_probe`); on the VESSL order (sync -> manual edits) offset -3, no fuzz; no Scheduler
    class line moves. Default OFF: without `PDMUX_DECODE_PROBE_PATH` nothing is installed.
    - What: per DECODE (and, labelled, MIXED) forward of the scheduler's target ModelRunner, `decode_fwd_gpu_ms`
      (I-4, two CUDA timing events), `decode_fwd_host_ms` (same bracket, host clock; kept so gate (c) can
      evaluate the host-time mutant on the same data), `bs_real`/`bs_padded`/`graph` hit|eager/`bs_pad_expected`/
      `pad_check`/`eager_reason` (I-6), `pdmux_stream_idx`, `forward_pass_id`. Schema `pdmux.decode_probe/v1`,
      async writer, 1 s window summaries (pending / dropped / skipped-capturing counters).
    - **Arm symmetry.** Instance-level wrapper on `scheduler.tp_worker.model_runner.forward`; event_loop_normal,
      event_loop_overlap and event_loop_pdmux (decode via `run_batch(self.running_batch)`) all reach it through
      `TpModelWorker.forward_batch_generation`. Vanilla fused (Nano, Llama) and PD-mux are recorded by the same
      code. The PD-mux `decode_iteration` fields `t_launch`/`t_sync` are untouched (I-4 is a separate field).
    - **Lockstep neutrality (query/sync placement).** Events are recorded with `record()` on the CURRENT stream at
      call time = the stream the forward's kernels go to (PD-mux: green-ctx decode stream; fused: forward stream);
      no `wait_event`/`wait_stream`, so the stream DAG and the loop's `decode_stream.synchronize()` /
      `prefill_exe_done.query()` points are unchanged. Completion is polled only with `Event.query()` at the next
      recorded forward's entry, at window flushes and at close; `elapsed_time` only after `query()` is True; no
      `synchronize` anywhere (AST-checked in the test, scanner itself mutation-tested). Pending pairs are bounded
      (4096) and overflow is counted, never waited for.
    - **cudagraph.** Installed after `Scheduler.__init__` (capture and warm-up done); capture calls
      `patch_model(model_runner.model)` -> `model.forward`, never `ModelRunner.forward` (pinned in the test);
      `torch.cuda.is_current_stream_capturing()` guard anyway. The probe reads `can_run_graph`, it does not decide
      it: no capture shape, capture list or eager decision changes, no eager forcing.
    - Threads: true-dual decode tasks call it from a worker thread; state under one lock.
    - Definitional limit (disclosed): for an eager forward the event interval includes host launch gaps on that
      stream; `graph` separates the two cases.
35. `scripts/bootstrap/engine_digest.py` EXPECTED_ENTRIES 29 -> 30 (pathless-v1 definition unchanged).
    - Predicted ENGINE_DIGEST (pathless-v1, **30 entries**) = `99bbef91fe680b4d4b8a8fd0a08b8cc65426518c99baca0b3e18e4fa627f4325`
      for the branch bytes of this commit -- reproduced on CPU by (i) `install_runtime.sh` on a `git archive` of
      the pristine dev-tree HEAD (`1519acf`), run twice (idempotent, same digest), and (ii) `--runtime` on that
      tree = `--manifest` of it, and (iii) `sync_engine_tree.sh` on a scratch copy of the local live tree
      (`~/Experiments/KISTI/sglang_engine_dev/python`). Same tree with ONLY the int64 patch reversed (G-alpha/G-beta falsification arm;
      conv file bytes then equal pristine upstream) = `9af2f2eff337514e0a7c27ad3f83a6a75a699df6850014875f3d27ece11a6bb5`.
      Before this item (b0f6cfeb, 29 entries) the same method gave `2b1ab054...` (re-checked today).
    - Gate scorer registration `scripts/vessl/engine_gate_checks.py` REG sha256 =
      `f3310545f1164ceb921573eb93c19b5c1590c331830207a0be37ec77b6469003` (`--print-reg`).
      **Superseded 2026-10-20 (gate design audit r1, harness repair):** REG gained the TOST alpha split, invalid-pair asymmetry, fused I-4 window and I-5/I-6 constants -> `1c20b953d57313d9451bd75351f410a2f22d90fcb765be88372f90d091edef26`. `engine_gate_checks.py` is not a sync manifest entry; ENGINE_DIGEST unchanged.
36. **Fail-closed (intended) on a tree built from this commit.**
    - Sealed on the 27-entry digest `82a5fc5b...`: M3 rev12 (`results/multigpu/ENGINE_DIGEST.txt`,
      `results/multigpu/PREFLIGHT_PASS.json`, `mg_job_common.sh` ABORT_ENGINE_DIGEST, `mg_plan.preflight_gate`
      `merge_tree_engine_digest`), preflight_cl3 PASS records (`results/preflight_cl3/pdmux-preflight-cl3-
      {68f386b,9c3ea47,2aaf2aa}-*/PREFLIGHT_PASS.json`), G5(a) sealed-tree records (`g5a_selector_equiv.py
      --expect-digest*`), and every plan comparing the full entry set (N2 `n2_plan.engine_check`, N3, E2
      `ENGINE_ALLOWED_DIFF`; already pinned pre-M2).
    - Predicted-only 29-entry digest `2b1ab054...`: never sealed; quoted in this file (item 33), in
      `sync_engine_tree.sh` comments and in main `tracks/main.md` -> obsolete (main-session promote should
      replace the pointer). PREREG cost-model rev2 kept its digest field blank on purpose.
    - Tools: the 30-entry `engine_digest.py` refuses 27/29-entry manifests (rc 2) and an older engine_digest.py
      refuses this 30-entry manifest; `preflight_judge.py`/`preflight_cl3.sh`/`g5a_selector_equiv.py` compute the
      30-entry digest on a new tree.
CPU regression: `tests/test_decode_probe.py` (31 tests: hand tables for padding/graph fields, fake-GPU scenario
table incl. non-blocking FIFO resolution, overflow, capture guard, mode filter; 7 source-level mutants killed --
host-time I-4, start-after-forward, blocking resolution, bs_padded := bs_real, hit from bs <= max_bs, mixed
dropped, eager padded -- with the unmutated control; static neutrality scan + scanner mutant; default OFF;
schema; async writer; upstream contract pinned against the installed tree; hook patch identity/order/placement;
sync wiring + entry 30), `tests/test_engine_gate_checks.py` (21 tests: gate scorers incl. host/pad mutants and
UNRESOLVED on non-discriminating data); entry counts 29 -> 30 in `test_engine_digest.py`,
`test_mg_agnostic_manual_equiv.py`, `test_conv1d_int64_patch.py`. Split GPU gate design:
`results/engine_gate/GATE_SPLIT_DESIGN_2026-10-20.md`. GPU correctness gate: NOT RUN.

## Decision 40: diag-Job instrumentation `PDMUX_PHASE_DIAG` (2026-10-28, GPU 0)

37. `multiplex/multiplexing_mixin.py` <- `src/multiplex/multiplexing_mixin.py` (installed by `sync_engine_tree.sh`;
    file sha256 `c2483a14...` -> `dcfe3442...`, manifest entry 3 only; entry count stays 30).
    **ENGINE_DIGEST `99bbef91...` -> `3ab5295e28087e81534bd1f4bea6f9038f1df6d7e55dc31e42f2cb6cabc03c6a`** (pathless-v1,
    scratch tree = copy of the local dev tree -> `install_runtime.sh` from this commit; the HEAD-before install of the
    same copy reproduces `99bbef91...`).
    Requirement: `results/lockstep_diag/DIAG_lockstep_stall_share_2026-10-27.md` sec 5 (i)-(v),
    `PREREG_DIAG_stall_drain_rev0_2026-10-28.md` P-1/P-2/P-3.
    - **Events** (same async writer, schema tag `pdmux.phase_diag/v1`): `prefill_chunk` (legacy issue line only:
      `chunk_seq, span_seq, split_index, forward_count, num_layers, extend_tokens, n_reqs, stream_idx, prefill_sms,
      decode_sms, decode_iter_seq, decode_launched, t_issue_start, t_issue_end, issue_host_ms, chunk_gpu_ms,
      t_resolved_host`; GPU ms = CUDA event pair on `prefill_stream`, resolved by `query()` only, reusing
      `decode_probe.PendingForward`/`drain_ready`, bounded 4096, overflow counted), `drain` (`reason`
      `slo_switch|adjust`, `controller`, `t_drain_start, t_prefill_sync_end, t_drain_end, prefill_sync_ms,
      decode_sync_ms`, from/to partition + SM, and at drain start `span_seq, split_present, split_index, num_layers,
      prefill_kernel_done_wait, prefill_chunks_unresolved, running_bs, queue_len, decode_iter_seq`),
      `prefill_span_start.rids`, `phase_diag_boot` / `phase_diag_close` (perf_counter + CLOCK_MONOTONIC + wall clock,
      counters).
    - **Flag.** `PDMUX_PHASE_DIAG`: unset/"0" OFF; "1" requires `PDMUX_PHASE_EVENTS=1`; refused with
      `PDMUX_TRUE_DUAL_WORKER`; other values refused. OFF: one attribute set, every hook returns after one attribute
      test, `_phase_diag_span_fields` returns its dict unchanged, no event recorded. I-4 stays the decode probe
      (`PDMUX_DECODE_PROBE_PATH`), independent and usable in the same boot.
    - **Line-neutral above the block** (same-line edits; the hook block is inserted after `resolve_phase_events` and
      BEFORE the M2 multi-GPU block, which moves down uncited -- `test_multigpu_guard` execs the file tail from the M2
      marker, so M2 must stay last; methods attached to the class): `_close_pdmux_runtime`,
      both drain branches of `event_loop_pdmux` (6 lines), the legacy prefill `run_batch` line, `_init_phase_events`,
      `_phase_events_disable`, the two span emit lines. The edited drain lines lie inside the cited ranges
      `:1341-1357`, `:1358-1368`, `:1368` (`results/hybrid_sched_s0/engine_porter_review_2026-09-30.md`,
      `audit_a4_split_2026-10-01/VERDICT.md`): citations re-verified by hand (still the drain / adjust call) and their
      three fingerprints re-baselined in `line_citations.json` (sha/anchor only, `target` kept). `check_line_citations
      --check --all` against a dev tree synced to this commit: 201 compared, 0 violations from this change (the
      unsynced local `sglang_engine_dev` reports "ambiguous across 2 DIFFERENT contents" until it is synced).
    - Client (item v): NEW `benchmarks/pdmux_eval/abs_mono_loadgen.py` wraps the unchanged `trace_loadgen.replay`
      (byte-identical; its sha256 is pinned by `results/multigpu/REGISTRATION_rev12_SEAL.txt`) and adds
      `t_sent_mono, t_finished_mono, token_t_mono` = the same perf_counter stamps anchored on replay's own first read
      (`benchmark_started`) + one CLOCK_MONOTONIC offset; summary `benchmark_started_mono`, `abs_mono_offset_s`.
    - Fail-closed on a tree from this commit: every check pinned to `99bbef91...` (costterms harness
      `results/cap_char/costterms_harness/ENGINE_DIGEST.txt`, engine_gate driver `DIGEST_BASE`, policy PREREG Q-7 draft).
CPU regression: `tests/test_phase_diag.py` (resolve/OFF/ON content/drain/rids/no-blocking/isolation; lagging fake CUDA
events that raise on synchronize/wait; 9 mixin mutants killed with the unmutated control), `tests/test_engine_gate_diag.py`
(gate scorers on real fake-loop records + 11 single-defect corruptions), `tests/test_loadgen_abs_mono.py` (wrapper exactness vs StreamState stamps, source pin, early-anchor mutant).
GPU gate prepared, NOT RUN / NOT SUBMITTED: `scripts/vessl/engine_gate_diag.{sh,py}` (D0-D6).

## Diag audit r1 repairs (2026-10-28, GPU 0) — `results/lockstep_diag/AUDIT_harness_diag_r1_2026-10-28.md`

38. `multiplex/multiplexing_mixin.py` (diag block only, no line above it moves) + `multiplex/decode_probe.py`
    (manifest entries 3 and 30). **ENGINE_DIGEST `3ab5295e...` -> `65cbb49d5caa630bf418520a8c09c664ab304cfbda4ce5350c56f6ae82e6b777`**
    (same scratch-install method; reproduced by `tests/run_diag_tests_with_stub.sh`).
    - K1: `prefill_chunk.start_done_at_issue_start` (`pair[0].query()` right after the start record) and
      `end_done_at_issue_end` (`pair[1].query()` right after `t_issue_end`); non-blocking. R = `decode_iteration.t_sync`
      - `t_issue_end` joins on `decode_iter_seq == iter_seq` (both fields existed already).
    - M4: decode probe `decode_forward.decode_iter_seq` (PD-mux: `scheduler._r2_decode_iterations`, incremented right
      before the decode `run_batch`; None on fused arms).
    - M7a: `PDMUX_PHASE_DIAG_SYNC_AUDIT=1` (GPU-gate only, requires DIAG ON): wraps Stream/Event/cuda synchronize and
      Tensor.item process-wide, counts calls with a diag hook on the stack, emits `phase_diag_sync_audit` (<= 1/s).
      Not for measurement boots (stack walk per wrapped call).
    - Gate `scripts/vessl/engine_gate_diag.py`: D7 sync audit, D8 PHASE-only boot, D9 static NON-sticky boot (decision
      49), split roll-ups `verdict_for_D1` / `verdict_for_D3`, first-token lag after span end reported (M3), hard cap 120 min.
    - Tests: 3 new mixin mutants (pool return before resolve, overflow drop uncounted, end flag from start event) killed;
      fake events refuse re-record while pending; `tests/run_diag_tests_with_stub.sh` + `tests/cpu_stub/` reproduce the
      CPU suites without sgl_kernel.

## Decision 62 item 4: decode probe EXTEND forward GPU time, default OFF (2026-11-01, GPU 0)

39. `multiplex/decode_probe.py` <- `src/multiplex/decode_probe.py` (manifest entry 30 only; no new entry, no patch,
    `devtree_manual_edits.patch` and `src/patches/decode_probe_scheduler_hook.patch` unchanged, scheduler.py bytes
    unchanged). File sha256 `092e5a10...` -> `5e866e36...`. **ENGINE_DIGEST `65cbb49d...` ->
    `2836112bd710a712a26a31fb516a685a25c6d893308b2058bb7b5590deda5ed7`** (scratch install by
    `tests/run_diag_tests_with_stub.sh`; equals the `policy_tune` Job manifest
    `pdmux-policy-tune-074ffc3-20261029140207` with entry 30 substituted -- the other 29 entries are byte-identical).
    - `PDMUX_PROBE_EXTEND_TIME=1` (strict unset|0|1; needs `PDMUX_DECODE_PROBE_PATH` and GPU events, else ValueError
      at install): plain `ForwardMode.EXTEND` forwards (by name; not `is_extend()`, which includes MIXED/SPLIT_PREFILL)
      get the same CUDA-event pair -> `extend_forward` records (`extend_gpu_ms`, `extend_host_ms`, `extend_tokens`,
      `n_reqs`, `extend_len_max`, `extend_prefix_tokens`, `stream_key`, shared `seq`, `decode_iter_seq`); own pending
      deque. ON only: decode/mixed records add `stream_key`, MIXED adds `extend_tokens`/`n_reqs`/`mixed_decode_bs_est`.
    - `pacing_ratios(records)`: r_ser / r_mix per PLAN_stock_baseline_metrics sec 0-1 (median T_dec of pure DECODE
      gaps per bs, MIN_BS 5 fallback; same-stream EXTEND sum; seq holes excluded); equals `r_ser_holb.seg_stats`.
    - OFF byte-identical to the pre-flag probe: `tests/decode_probe_off_golden_2026-11-01.json` (generated from sha
      `092e5a10...`). Observer cost unmeasured: instrumentation boot only, never a measurement arm.
    - Fail-closed (intended): every plan sealed on `65cbb49d...` (policy_* `policy_harness/ENGINE_DIGEST.txt`,
      cap_char HD, lockstep_diag) ABORTs on a tree built from this change; those campaigns run from their own commits.

## Motivation observation records, four default-OFF flags (2026-11-10, GPU 0, user approved CPU-only)

40. `multiplex/{decode_probe,admission_probe,multiplexing_mixin}.py` <- `src/multiplex/` (manifest entries 30, 28, 3; entry
    count stays 30; no new file, no patch, `devtree_manual_edits.patch` and scheduler.py bytes unchanged). File sha256:
    decode_probe `5e866e36...` -> `c4532328...`, admission_probe -> `4401d3dd...`, mixin -> `b49a51e8...`.
    **ENGINE_DIGEST `2836112b...` -> `8d8f67201199bd181f64aae043b6a8ec5c6772799dbf964081584684e9e9c858`** (scratch install by
    `tests/run_diag_tests_with_stub.sh`; the same script on the commit before this change reproduced `2836112b...`).
    - `PDMUX_PROBE_FORWARD_INTERIOR=1` (needs `PDMUX_DECODE_PROBE_PATH`): `forward_interior` record per DECODE / MIXED / plain
      EXTEND forward, host-clock stamps at forward entry and return, around `init_forward_metadata` (and the replay variant),
      around the hybrid backend's `linear_attn_backend.init_forward_metadata` (holds `prepare_mixed` and its `.item()`), and at
      the model call; joined by `seq`. Instance-level shadows on the backends, `runner.model.forward` and
      `graph_runner.replay_prepare`, installed only when ON; piecewise and eager paths reach the same objects.
    - `PDMUX_ADMISSION_REQ_RECORDS=1` (needs `PDMUX_ADMISSION_PATH`): `admission_request` per add and per blocked queue head
      (rid, t_mono, stop reason kv / cap / other; no slot reason, see `cap_slot_relation`; rem_total, required tokens + basis).
    - `PDMUX_ADMISSION_MIXED_RATIO=1`: `mixed_opportunity` per decision that produced a batch;
      `admission_probe.mixed_forward_ratio(records, t_window)` = MIXED among those with running_bs >= 1.
    - `PDMUX_PHASE_DECODE_SHARE=1` (needs `PDMUX_PHASE_EVENTS=1`): `t_issue_start` on `decode_iteration` via an instance-level
      `run_batch` shadow installed only when ON; `decode_probe.decode_sm_time_share(records, t_window)`. Two same-line mixin
      edits outside every cited range; the hook block sits before the M2 block, which must stay last (`test_multigpu_guard`).
    - cudagraph: host-side Python outside capture (capture is skipped); no new stream group, capture shape, sync or eager path.
      Observer cost unmeasured: instrumentation boots only, never a measurement arm.
    - Fail-closed (intended): every plan sealed on `2836112b...` ABORTs on a tree built from this change.
CPU regression: `tests/test_forward_admission_records.py` (hand tables on fake runners with the real call structure, OFF parity
incl. the frozen decode-probe golden, probe failure isolation, upstream call structure, 18 source-level mutants killed).
GPU correctness gate: NOT RUN.

## PD decode-server retraction for hybrid Mamba models (2026-12-02, GPU 0, user approved "진행")

41. **NEW tracked patch** `src/patches/pd_decode_retract_hybrid_state.patch`, applied by `sync_engine_tree.sh` after the
    device-assert patch (grep guard `_pdmux_settle_pd_decode_inflight`).  Cause: `results/preempt/probe_2026-12-02` A1/A2
    (decode scheduler dies at the first real retraction, `KVCache.get_cpu_copy` NotImplementedError on HybridLinearKVPool).
    Record: `results/preempt/engine_fix_2026-12-02/NOTE.txt`.
    - `mem_cache/memory_pool.py` (manifest entry 17): `MambaPool.get_cpu_copy/load_cpu_copy` (verbatim backport of upstream
      #22493, merged 2026-04-22, v0.5.11+); `HybridLinearKVPool.get_cpu_copy/load_cpu_copy` delegate to `full_kv_pool`.
    - `managers/schedule_batch.py` (NOT a manifest entry): `Req.offload_kv_cache` also saves the request's Mamba slot to
      `Req.mamba_state_cpu` (before `release_kv_cache` frees it); `Req.load_kv_cache` restores it into the slot `_pre_alloc`
      just allocated.  Callers: `release_req` under `disaggregation_mode == "decode"`, `resume_retracted_reqs` only.
    - `managers/scheduler.py` (manifest entry 10): same-line edit of `# Check if decode out of memory` in
      `update_running_batch` + module-level `_pdmux_settle_pd_decode_inflight` appended at EOF (adapted from OPEN upstream
      #39743/#47482): under the overlap disagg-decode loop, process the queued decode result before retracting, clear
      `last_batch`, filter finished requests.  Gated on decode mode + overlap + pp_size 1 + Mamba pool + queued result +
      (KV short or SGLANG_TEST_RETRACT tick); otherwise returns False with no side effect.  No Scheduler line moves, so no
      `line_citations.json` scheduler.py range moves (test `test_no_pre_eof_scheduler_line_moves`).
    - Manifest entry COUNT unchanged (30); entries 10 and 17 change.  **ENGINE_DIGEST `8d8f6720...` ->
      `40a4efda8e976a6db17e398d43ecd195b0f3e56013bf5b7b9cf974d2adf5fc80`** (identical from a fresh pristine v0.5.10 tree
      [codeload tarball, 2256/2257 files match `env/sglang_v0.5.10_python_tree.sha256`, the missing one is `.clang-format`]
      and from the local tree already at `8d8f6720`; the other 28 entries byte-identical; re-running install is idempotent).
    - Gap (user decision): `schedule_batch.py` is not hashed; appending it as entry 31 would change `EXPECTED_ENTRIES` and
      the tests that pin entry 30 as last.  Today its bytes are covered only indirectly (same atomic patch, guard on
      scheduler.py).
    - Fail-closed (intended): every Job pinned to `8d8f6720...` (results/motivation `mo_*_job.sh`, `mo_shortcheck*`,
      stock_baseline / costterms digests) ABORTs in preflight on a tree built from this commit; those campaigns run from
      their own commits.  Patch litter: on a tree that already carries the manual edits the EOF hunk applies with offset 3,
      so GNU patch leaves `scheduler.py.orig` (not hashed; a fresh VESSL install applies it exactly).
CPU regression: `tests/test_pd_decode_retract_patch.py` (static wiring/line-neutrality, apply/reverse identity, real CPU pools:
Mamba+KV survive offload -> release -> slot reuse -> re-alloc -> load, a31 0-Mamba-layer case, settle gates/drain order, real
`Scheduler.update_running_batch` order process -> retract); functional cases need `tests/run_pd_retract_tests_with_stub.sh`.
10/10 source mutants killed with the unmutated control passing.  `tests/test_admission_probe.py` now also extracts the
module-level helper (its harness execs extracted Scheduler methods; without it 4 tests NameError).
GPU correctness gate: NOT RUN (2026-12-02); run 2026-12-03, see the opt-in paragraph below.

**Opt-in since 2026-12-03 (user decision 2026-12-03 "게이트 통과 뒤 환경변수 선택 적용"; supersedes "applied by
`sync_engine_tree.sh`" and the fail-closed bullet above).**  `sync_engine_tree.sh` applies the patch ONLY when
**`PDMUX_PD_DECODE_RETRACT_FIX=1`**; unset or `0` leaves the three files untouched; any other value exits 2; off on a tree
that already carries any hunk of it (marker `_pdmux_settle_pd_decode_inflight` or `PD decode retraction` in scheduler.py,
schedule_batch.py or memory_pool.py) exits 5 instead of reusing it.  `install_runtime.sh` is unchanged (its bytes are sealed
by `results/stock_baseline/HARNESS_DIGEST.txt`); the variable reaches sync through the inherited environment.
- Fingerprints, recomputed 2026-12-03 from `git archive v0.5.10 python` (engine_tree preserve status=OK) through
  `install_runtime.sh`: **unset / `0` -> ENGINE_DIGEST `8d8f67201199bd181f64aae043b6a8ec5c6772799dbf964081584684e9e9c858`**
  (whole installed tree byte-identical to an install from main `36c827c2`; `engine_digest.py check --sealed 8d8f6720...` rc 0,
  i.e. the motivation `mo_*_job.sh` / `mo_shortcheck` preflight passes unchanged); **`=1` -> ENGINE_DIGEST
  `40a4efda8e976a6db17e398d43ecd195b0f3e56013bf5b7b9cf974d2adf5fc80`** (all 30 manifest hashes equal to the gate's
  `results/preempt/engine_fix_gate_2026-12-03/gate/install/sync_manifest.sha256`; schedule_batch.py sha256 `a8ca96b4...` =
  the gate's `gate/fingerprint.txt`).
- Label: with `=1` sync also writes `<manifest>.pd_decode_retract_fix` (`pd_decode_retract_fix=1`, patch sha256,
  schedule_batch.py sha256 -- the one touched file no manifest entry hashes); without it the file is removed, so a default
  build leaves exactly the pre-opt-in files.  ENGINE_DIGEST stays the binding fingerprint.
- GPU gate 2026-12-03 (`results/preempt/engine_fix_gate_2026-12-03/NOTE.txt`, Workspace probe, tree 40a4efda): G1-G3 met
  (decode-server cells A1 overlap ON and A1n overlap OFF: no exception, 8/8 x 64 tokens, the retracted request identical to
  A0 over 64 tokens; n = 1 retracted request per cell); G4 (unified B1 vs B0) not decided -- retracted 1/4 differ vs baseline
  1/16.  That the unified path is untouched rests on the CPU tests (mode gate, `test_update_running_batch_settles_before_retract`
  NULL case); the GPU did not establish it.
- Scope: disaggregated (`--disaggregation-mode decode`) servers only.  Any result produced with `=1` must state the patched
  engine (ENGINE_DIGEST 40a4efda) -- it is not stock SGLang v0.5.10.
- Tests: `tests/test_pd_decode_retract_patch.py` `OptInStatic` (apply line only in the `1)` arm, install_runtime.sh free of
  the variable) and `OptInRealTree` (needs the local SGLang checkout with tag v0.5.10; both known-answer digests, `0` =
  unset, refusal rc 5, bad value rc 2, and the reverted variant [unconditional apply] fails the default-path check).
  `run_pd_retract_tests_with_stub.sh` installs with `=1` (the functional cases need the patched tree).

## Pb-type chunk-boundary prefill preemption + N6 decode gate, OPT-IN (2026-12-14, GPU 0, user decision preempt_sim DECISION_2026-12-14_engine_start.md item 2)

42. **NEW tracked source + patch, opt-in build** `src/multiplex/preempt_pb.py` (installed as `sglang/srt/multiplex/preempt_pb.py`)
    and `src/patches/preempt_pb_scheduler.patch` (scheduler.py only: `init_chunked_prefill`, `_get_new_batch_prefill_raw`,
    `is_fully_idle`, `abort_request`; 2 lines replaced, the rest inserted), applied by `sync_engine_tree.sh` ONLY when
    **`PDMUX_PREEMPT_ENGINE=1`**, after every other scheduler.py patch (offsets only, no shared context).  Unset/`0` leaves the
    tree untouched; off on a tree that already carries the module or the marker `maybe_create_preempt_controller` exits 5; any
    other value exits 2.  `install_runtime.sh` unchanged (the variable reaches sync through the environment).
- Runtime is a second opt-in: on a patched tree nothing changes unless `PDMUX_PREEMPT_PB=1` (Pb) and/or `PDMUX_PREEMPT_GATE=1`
  (N6; both = Pd) is set with `PDMUX_PREEMPT_CONFIG=<json>`; params `PDMUX_PREEMPT_{THETA_P,TAU,THETA_G,MAX_PARKED}` (K in {0,1}),
  event log `PDMUX_PREEMPT_LOG`.  Fail-fast (RuntimeError at the first prefill formation) on tp/dp/pp > 1, overlap, mixed chunk,
  dynamic chunking, spec, hicache, LoRA, priority scheduling, dLLM, HiSparse, PD disaggregation, --enable-pdmux, non-fcfs,
  mamba extra_buffer, SGLANG_TEST_RETRACT.
- Manifest stays 30 entries (engine_digest.py K = 30).  Fingerprints from the local dev tree copy through `install_runtime.sh`
  (2026-12-14): unset/`0` -> ENGINE_DIGEST `8d8f6720...` (installed tree byte-identical to the pre-change install);
  `=1` -> `8a1443fc0fd70f5f201fc9f92f5d1175b7582b5ca70918fc956fdb0c11993e06`; `=1` with `PDMUX_PD_DECODE_RETRACT_FIX=1` ->
  `0031a8ada1cfca871527c93d8ce922bd8d3ac17eec9751e7a7117ba9a51ed270`.  Label `<manifest>.preempt_engine` (written only with `=1`):
  patch sha256 + preempt_pb.py sha256 (the module is in no manifest entry; a module-only change moves the label, not the digest).
- Line citations: every scheduler.py line after 922 moves on a PATCHED tree only; the local live dev tree is left at the default
  build, so `check_line_citations.py` is unaffected.
- CPU regression: `tests/test_preempt_pb.py` (sim-parity, config, real admission code on a fake world incl. OFF == unpatched,
  stress invariants, mutants, build wiring).  Design / risks / GPU gate plan:
  `results/preempt_engine/DESIGN_preempt_pb_engine_2026-12-14.html`.  GPU correctness gate: NOT RUN.

## Cost-formula output protection in the K=1 preemption module, OPT-IN at runtime (2026-12-18, GPU 0, user approval 2026-12-18 "진행", design audit r1 GO-with-caveats)

43. **MODIFIED tracked source** `src/multiplex/preempt_pb.py` sha256 `7e864a2673d5afc4dcb090b3611cf149822c3911a13fc0a87eb3ecda6d8055ee`
    -> `d5ea455370f2f34e3c3b35f52c08326a0634bd086e01ea5e964a26b8f1a962ba` (installed as `sglang/srt/multiplex/preempt_pb.py` only
    with `PDMUX_PREEMPT_ENGINE=1`, item 42).  `src/patches/preempt_pb_scheduler.patch` unchanged (`f963279e...`); sync / digest /
    install scripts unchanged (R10).
- New runtime flags (all need `PDMUX_PREEMPT_PB=1` or `PDMUX_PREEMPT_GATE=1`, else `from_env` raises before the early return --
  audit r1 B-1): `PDMUX_PREEMPT_COST=1` (theta_g, and with PB theta_p, from the sealed rule's service-time formulas; FN = GATE+COST,
  FP1 = PB+GATE+COST with MAX_PARKED=1; PB+COST without GATE and COST with K=0 refused; COST with THETA_G/THETA_P env refused),
  `PDMUX_PREEMPT_COST_LOG=1` (same values logged, decisions keep the constant theta; exclusive with COST; an arm with neither a
  gate nor a K>=1 pause decision -- N3 -- gets counters only, B-2), `PDMUX_PREEMPT_ITER_SYNC=1` (measurement only:
  `torch.cuda.synchronize()` at hook 1 + an `iter_sync` record; refuses to start without CUDA).  COST/COST_LOG need config keys
  `decode_model {a0_s,a1_s_per_req,a2_s_per_tok}` + `cost_margin`, and at the first prefill formation refuse a server whose
  largest decode step `a0 + a1*max_running_requests + a2*max_total_num_tokens >= tpot`.  New config:
  `results/preempt_engine/preempt_config_nano_costgate_2026-12-18.json` (main config copied + job2 decode + margin 1.1).
- Flags unset: no new counter, echo key, event or event key (pin `tests/test_preempt_pb_pin.py` + `tests/test_preempt_pb.py`
  pass unmodified; the 9 pin-mutation anchors present once each).  New records only with a flag on: `cost` (gate or pause
  evaluated AND something waits / is parked / is chunked, compact, no counter dict), `lost`, `iter_sync`, `resume.chunk_tokens`,
  boot `config.cost`.
- Fingerprints: ENGINE_DIGEST is UNCHANGED by this edit (`8a1443fc...` with `PDMUX_PREEMPT_ENGINE=1`, `8d8f6720...` unset; re-derived
  on a scratch copy, 2026-12-18) because the module is in no manifest entry; only the sidecar label
  `<manifest>.preempt_engine` moves (`preempt_pb_sha256=d5ea4553...`).  An analyzer must therefore read that label to tell the
  two engines apart (CONTAM_CHECK_kpark hole 1, R4).  SV / PG / PGU harness seals now FAIL at HEAD by design (fail-closed); the
  old results re-verify at their Job commits.
- CPU tests: `tests/test_preempt_pb_cost.py` (units, boot refusals, flags-off keys, COST_LOG trajectory identity incl.
  recv_time 0, B-2 symmetry, output-length AST), `results/preempt_sim/test_costgate_parity.py` (CHUNK-swap substrate check,
  arithmetic pairs vs cost_rule_sim._Cost, fake-world trajectory + theta parity vs kpark_sim with CostGate / CostPause, 14
  mutations).  Design: `results/preempt_engine/DESIGN_costgate_engine_2026-12-18.html` rev1.  GPU correctness gate: NOT RUN.

## Iteration-composition record for the gate Job, ITER_SYNC only (2026-12-19, GPU 0, user approval 2026-12-19 "권고대로 진행", gate PREREG audit r1 M-3)

44. **MODIFIED tracked source** `src/multiplex/preempt_pb.py` sha256 `d5ea455370f2f34e3c3b35f52c08326a0634bd086e01ea5e964a26b8f1a962ba`
    -> `e94cb136462991426c5676827d1e42295a2d19dbd085504ae70238b62d97da5a`.  Patch `f963279e...` and all scripts unchanged; ENGINE_DIGEST
    unchanged (module is in no manifest entry; only the sidecar label moves).
- With `PDMUX_PREEMPT_ITER_SYNC=1` only: hook 6 (`after_loop`) emits `iter_comp` = {forward_ct, comp [[rid, extend tokens, offset =
  prefix length]...] from `adder.can_run_list`, new_chunked_rid, n_running, mixed_chunk (`s.is_mixed_chunk`)}; `iter_sync` gains
  `forward_ct`; counter `iter_comp_events` (in the opt-in counter set).  Purpose: match each timed iteration to its chunks and to
  the decode tokens mixed into it (mixed-iteration time cell of the gate Job), without the 40-iteration server log.
- Flags unset or ITER_SYNC unset: no change (pin + pb + cost tests 79 OK; COST_LOG / ITER_SYNC trajectory identity holds with the new
  event listed as opt-in; parity 19 OK).  New test `test_iter_comp_record`.
- 2026-12-19 follow-up (gate PREREG re-audit r2 B-1): `iter_comp` moved to the end of `after_loop` (finally, every return path) so a
  hook-6 D2 forced resume is in `comp`; module sha256 `e94cb136...` -> `eb99bbfcb0eec1464a2f86a4fe733c0579bafb9a4f77add0631deccd37f4cb8b`.
  New test `test_iter_comp_sees_d2_forced_resume` (fails on a scratch copy with the old order); pin + pb + cost 80 OK.
- 2026-12-19 follow-up (gate harness audit r1 B-1): `validate()` now refuses `--enable-mixed-chunk` only outside the order-only
  measurement mode (PB=1, MAX_PARKED=0, no GATE / COST / COST_LOG) -- the M1 boot of the gate Job.  Every other mode still refuses it.
  Module sha256 `eb99bbfc...` -> `90d06dadc503dd35c92c7369d1b1019858c331b2063a27974e79fbc4777793ac`.  Tests: engine-free
  `test_validate_mixed_chunk_only_order_only` (fails on a scratch copy whose allowance is widened to PB without the K=0/no-gate
  condition) and World-based `test_C11b_...` (skips without a local engine tree); pin + pb + cost 81 OK.

## Chunk x layer grid prefill "layerchunk" E0-E2, OPT-IN (2026-12-20, GPU 0, user decision 2026-12-20 in `tracks/layerchunk.md`)

45. **NEW tracked source + 2 patches, opt-in build** `src/multiplex/layerchunk.py` (installed as `sglang/srt/multiplex/layerchunk.py`),
    `src/patches/layerchunk_scheduler.patch` (scheduler.py, insert-only: `__init__` after the holb probe, `get_next_batch_to_run` head
    + tail, `run_batch` SPLIT_PREFILL dispatch without `--enable-pdmux`, `process_batch_result` head, `abort_request` end,
    `pause_generation` head; review r1 repair below adds the class-level default, `process_input_requests`,
  `handle_generate_request` and `flush_cache`) and `src/patches/layerchunk_tp_worker.patch` (`TpModelWorker.forward_batch_split_prefill` gains
    `reinit_attn_backend=False`, passed to `ModelRunner.forward`), applied by `sync_engine_tree.sh` ONLY when
    **`PDMUX_LAYERCHUNK_ENGINE=1`**, after the preempt block.  Unset/`0` leaves the tree untouched; off on a tree that carries any
    of the three pieces (module, marker `maybe_create_layerchunk_controller`, tp_worker marker `PDMUX layerchunk`) exits 5; any
    other value exits 2.  `install_runtime.sh` unchanged.  `preempt_pb.py` / `preempt_pb_scheduler.patch` unchanged (G6 bytes).
- The scheduler patch shares no context with `preempt_pb_scheduler.patch`; both orders apply with `--fuzz=0` and give the same
  bytes (`tests/test_layerchunk_build.py::test_both_opt_ins_commute`); also applies on top of `pd_decode_retract_hybrid_state.patch`.
- Runtime is a second opt-in: nothing changes unless `PDMUX_LAYERCHUNK=1`.  Knobs (provisional names, one constants block in the
  module): `PDMUX_LAYERCHUNK_PLAN` (`full`/`56` = one cell, `14,28,42`, `every:K`), `_LEAD` (issue-lead limit in cells, CUDA event
  per non-final cell), `_FORCE=SEL:LAYER:D` (E2 forced decode interleave; SEL `all`/`last`/ordinal), `_LOG` (JSONL per cell),
  `_LOG_GPU` (timed event pair per cell).  Any knob without `PDMUX_LAYERCHUNK=1` raises (no silent stock run); `_DECODE_GATE` (E3)
  refused in this build; `_FORCE` with `PDMUX_PREEMPT_PB`/`_GATE` refused (superseded by the review r1 repair: any preempt_pb
  runtime flag with `PDMUX_LAYERCHUNK=1` is refused).  Mutation switches for the GPU gate
  `_MUT_NO_REINIT` (needs FORCE) and `_MUT_NO_STASH_SKIP` (needs >= 2 cells) refused unless `PDMUX_LAYERCHUNK_MUTATION_GATE=1`.
  Fail-fast list: preempt_pb's UNSUPPORTED + attention CP, DP attention, ngram embedding, non-generation model, model without
  `forward_split_prefill`, `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY`; per batch return_logprob / prefill-only / grammar /
  return_hidden_states / input_embeds / multimodal.
- With the runtime flag on, EVERY prefill extend batch runs eager through the split path (also plan `56`): the piecewise prefill
  CUDA graph is never used for prefill.  Decode CUDA graph unchanged.
- Manifest stays 30 entries.  ENGINE_DIGEST (sync on a scratch copy of the local dev tree, 2026-12-20): unset/`0` -> `8d8f6720...`
  (unchanged; also equal to the parent commit's sync script output, test `test_off_digest_equals_parent_script`);
  `=1` -> `5811ad1170a4146240d41df323c2244ee232c9c031017e589d176be6e6b9873b`; `=1` with `PDMUX_PREEMPT_ENGINE=1` ->
  `2030d8c4b3db8002ffdc275ddaee61f1e415d184cb3060a3e92c4b6fb40985d8` (`PDMUX_PREEMPT_ENGINE=1` alone stays `8a1443fc...`).
  Label `<manifest>.layerchunk_engine` (only with `=1`): both patch sha256s + installed `layerchunk.py` + installed `tp_worker.py`
  (no manifest entry hashes either file; a module-only change moves the label, not the digest).  A harness that sets
  `PDMUX_LAYERCHUNK=1` must require the label (on a default tree the runtime flag is read by nothing).
- Line citations: every scheduler.py line after 457 and tp_worker.py after 536 moves on a PATCHED tree only; the local live dev
  tree stays at the default build.
- CPU regression: `tests/test_layerchunk.py` (config, refusals, the patched engine methods on a fake world incl. OFF == unpatched,
  plan 56 == stock schedule, I2-I6 call order, abort / pause / retract, lead events, records, 4 mutants) and
  `tests/test_layerchunk_build.py` (opt-in matrix, rc 5 per piece, commutation, reverse, label, digest).  GPU correctness gate
  (design sec 6): NOT RUN.
- **Review r1 repair (2026-12-20, engine-porter, CPU only; review `reports/layerchunk/REVIEW_impl_r1_2026-12-20.html`, plus gate
  PREREG design audit r1 record items).**  `layerchunk.py`, `layerchunk_scheduler.patch` (10 hunks, 9 guards, still insert-only;
  tp_worker patch unchanged), sync block (`--fuzz=0` on the two layerchunk `patch` lines only), tests.
  M1/m2: output-token logprobs (`logprob_start_len=-1` after the stock normalization, incl. top-k / token_ids on the output token)
  run through the split path; per-request refusals (input-token logprobs `0 <= logprob_start_len < prompt`, prefill-only,
  grammar, return_hidden_states, input_embeds, multimodal) happen in `handle_generate_request` before the grammar / waiting queue
  through the stock invalid-request path (`req.set_finish_with_abort` -> 400 to that client); the per-batch check is a
  backstop that runs the batch as STOCK extend (counter `stock_fallback`, record with reason + rids), never a raise; a
  non-in_place `pause_generation` mid-chunk is done as in_place (record `pause_downgraded`).  m1: validate refuses piecewise
  CUDA graph on (`disable_piecewise_cuda_graph` False, the ServerArgs default -> every arm must pass
  `--disable-piecewise-cuda-graph`) and any prefill/decode attention backend other than flashinfer.  m4: class-level
  `_pdmux_lc = None`.  m5: any of `PDMUX_PREEMPT_PB/_GATE/_COST/_COST_LOG/_ITER_SYNC` on + `PDMUX_LAYERCHUNK=1` refused at boot
  (and a live `_pdmux_pb`).  N1: `flush_cache` returns False while a chunk is in flight (explicit).  N3: weight updates
  (disk / distributed / tensor / IPC / init group) and LoRA load / unload between two cells get a failure response before
  dispatch.  Records: every record carries `wall` (time.time()); cell / chunk_end records carry the running counters; a
  `summary` record at idle (rate-limited 1 s) and at exit (atexit); boot = one INFO line `PDMUX layerchunk ON plan=...` + a
  JSONL boot record with the plan.  FORCE ordinal stays the global split-batch ordinal since boot (warmup consumes ordinal 0).
  Not repaired: `release_memory_occupation` mid-chunk still hits the stock `assert self.is_fully_idle()` (same as stock with
  any running batch; its output type has no failure field); RPC (`handle_rpc_request`) not filtered.
  ENGINE_DIGEST after the repair: unset/`0` `8d8f6720...` and `PDMUX_PREEMPT_ENGINE=1` alone `8a1443fc...` (both unchanged);
  `PDMUX_LAYERCHUNK_ENGINE=1` -> `8102d7cb22a947b68c97f121a6cfb1a8532968fa2dc37be7cf5ce64b89424bfb`; `=1` with
  `PDMUX_PREEMPT_ENGINE=1` -> `16496f15b7e0b155ed0add19a3cb4cb243e1b8eadd96e33ebe78d283f71c1038` (the two flag-on values
  above in this item are superseded).  GPU correctness gate: NOT RUN.

## layerchunk E3 option (A): layer-boundary decode gate, OPT-IN at runtime (2026-12-21, GPU 0, user decision 2026-12-21 in `tracks/layerchunk.md` "4차")

46. **MODIFIED tracked source** `src/multiplex/layerchunk.py` sha256 `8202f2b0179182a08be4b81dcd80bcf1750bf62421563a5ea654d81c39a7ebe5`
  (branch `layerchunk-e3`, parent `bcbb2721`; design `reports/layerchunk/DESIGN_E3a_2026-12-21.html`).  No dev-tree edit, no
  patch change (`layerchunk_scheduler.patch`, `layerchunk_tp_worker.patch`, `preempt_pb.py`, `preempt_pb_scheduler.patch`
  byte-identical), no sync change.  New runtime knobs `PDMUX_LAYERCHUNK_DECODE_GATE=1` + `PDMUX_LAYERCHUNK_E3_CONFIG=<json>`
  (schema `layerchunk_e3_config/v1`, every key required, `_status` prior | measured; placeholder file
  `results/layerchunk_e3/layerchunk_e3_config_nano_prior_2026-12-21.json` from `scripts/layerchunk/make_e3_prior_config.py`,
  [derived] FLOP prior, eta = omega = rho = 0).  E3 decides only at interior layer boundaries with the pure
  `decide_layer_boundary` (imports `preempt_pb.decode_urgent` / `cost_step` / `cost_theta_g` unchanged); needs LEAD 0 or 1;
  exclusive with FORCE and the mutation switches; needs `preempt_pb.py` in the tree (build with both opt-ins).  Review r1 m5
  lifted ONLY for PB / GATE (constant theta) with E1 or E3; COST / COST_LOG / ITER_SYNC with layerchunk and any preempt flag
  with FORCE stay refused; a preempt flag without a controller (tree without the preempt opt-in) is refused.  With GATE on, E3
  updates the gate's `lost` set through `decode_urgent` (shared); with PB alone it keeps its own.
  ENGINE_DIGEST unchanged for all four builds: off `8d8f6720...`, preempt `8a1443fc...`, layerchunk `8102d7cb...`,
  layerchunk + preempt `16496f15...` (manifest has no layerchunk.py entry) -> E2 bytes (`4f94a494`) and E3 bytes differ ONLY in the
  sidecar label `layerchunk_sha256` (`8202f2b0...` here); a harness must pin that value, not only the label's presence.
  CPU regression: `tests/test_layerchunk_e3.py` (25 tests incl. a mutant table; combined world = test_preempt_pb's real
  admission + preempt patch + the real controller).  GPU correctness gate: NOT RUN.
