#!/bin/bash
# Job target of the cost-formula-protection GPU gate (collection side), PREREG_COSTGATE_GATE rev1.1.  Sealed 2026-12-19 by CG_HARNESS_SHA256 (written by cg_mkseal.sh from cg_spec.CG_SEAL_FILES + the
# sealed PREREG; a sealed run checks it with sha256sum -c).  Submitting needs the user's approval of each Job.  One Job = 23 boots (closed cells C1-C4, M1, M0, L, R x 14 windows, A/B 'off' x 2), each boot a fresh server.
#
#   PDMUX_VESSL_ENV=workspace/engine-port/scripts/vessl/vessl.sg312.env launch.sh --campaign preempt_engine \
#     --target workspace/engine-port/results/preempt_engine/cg_job.sh --env PDMUX_PREEMPT_ENGINE=1 --env PDMUX_CG_SEALED=1
#
# Optional env: PDMUX_CG_RESUME_FROM=<raw dir of an earlier Job>  (cells with a verified DONE are carried over, only the rest is run; no automatic retry),
#               PDMUX_CG_BOOTS=ID,ID,..  (RE-RUN ONLY: run just these boots of an existing plan; cg_runner.py refuses it unless the raw dir already has a PLAN.json or PDMUX_CG_RESUME_FROM is set --
#                                         a partial FIRST run could leave a boot out of the Job.  Recorded in RUN_DONE.json).
# A resume checks the origin's plan_sha, harness seal digest (harness_seal_sha256.txt) and engine module sha (preempt_pb_sha256.txt) against this Job's and carries every origin boot dir / failed cell dir /
# RUN_DONE with it (origin_jobs/<job>/); Q9 / Q12 FAIL are counted over all boot runs of all Jobs, a re-run never erases a FAIL.
# rc: 0 ok, 2 setup, 13 harness digest / image / model / trace / preflight, 16 config / unsealed / substrate / placeholders open / test-mode run with a GPU visible, 17 a boot failed or was not what it claims, 18 raw verification,
#     19 runner abort (a cell did not finish), 20 engine digest, 143 terminated from outside.
# No Job time limit: the runtime in the PREREG is a prediction only.  Every wait inside the runner is bounded per step.  Nothing here prints the environment.
# Paths are lexical (results/ is a symlink to the volume in the Job).  No analysis here (cg_analyze is written after the seal).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(dirname "$(dirname "${here}")")"
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
py="${PDMUX_CG_PY:-/opt/sg312-venv/bin/python}"
summary="${PDMUX_CG_SUMMARY:-${here}/cg_runs/${name}}"
raw="${summary}/raw"
cache="${PDMUX_CG_CACHE:-${data}/runs/${name}/cg_cache}"
runtime="${SGLANG_ENGINE_DEV:-${PDMUX_ROOT:-/opt/pdmux}/sglang_engine_dev/python}"
trace="${PDMUX_CG_TRACE:-${HF_HOME:-${data}/hf}/raw/mooncake/conversation_trace.jsonl}"
resume_from="${PDMUX_CG_RESUME_FROM:-}"
boots_sel="${PDMUX_CG_BOOTS:-}"
EXPECT_PREEMPT="8a1443fc0fd70f5f201fc9f92f5d1175b7582b5ca70918fc956fdb0c11993e06"   # patched tree digest (PREREG sec 2; scheduler patch sha f963279e unchanged)
# The expected sha256 of preempt_pb.py is NOT written here: its only source is cg_spec.EXPECT_PB_SHA256 (read below through `cg_runner.py pb-sha`).
sidecar="${PDMUX_CG_SIDECAR:-${data}/runs/${name}/meta/runtime_source_manifest.sha256.preempt_engine}"   # written by sync_engine_tree.sh when PDMUX_PREEMPT_ENGINE=1: preempt_pb_sha256=<hex>

if [[ "${PDMUX_CG_SEALED:-}" != 1 && "${PDMUX_CG_TEST_MODE:-}" != 1 ]]; then echo "ABORT_UNSEALED: cost-gate harness not sealed" >&2; exit 16; fi
if [[ "${PDMUX_CG_SEALED:-}" == 1 && "${PDMUX_CG_TEST_MODE:-}" == 1 ]]; then echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16; fi
mkdir -p "${raw}" "${cache}" || { echo "ERROR: cannot create ${raw} / ${cache}" >&2; exit 2; }
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(dirname "${py}"):${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ "${PDMUX_CG_SEALED:-}" == 1 ]]; then
  (cd "${eng}" && sha256sum --quiet -c results/preempt_engine/CG_HARNESS_SHA256) > "${summary}/harness_check.txt" 2>&1 \
    || { echo "ABORT_HARNESS_DIGEST: sealed cost-gate harness bytes differ or CG_HARNESS_SHA256 missing (harness_check.txt)" >&2; exit 13; }
  python3 "${here}/cg_runner.py" seal-check > "${summary}/seal_check.json" 2>&1 \
    || { echo "ABORT_PLACEHOLDERS: open placeholders in cg_spec.py (seal_check.json)" >&2; exit 16; }
  sha256sum "${eng}/results/preempt_engine/CG_HARNESS_SHA256" | cut -d' ' -f1 > "${raw}/harness_seal_sha256.txt"   # a resume compares it with the origin's (the list itself passed `sha256sum -c` above)
fi

clk_pid=""
stop_clk() { [[ -n "${clk_pid}" ]] && kill "${clk_pid}" 2>/dev/null; clk_pid=""; }
trap stop_clk EXIT

run_runner() {   # one place for the real and the CPU-test path: the runner's return code is the Job's return code
  local args=(run --out "${raw}" --py "${py}" --cache-root "${cache}/servers" --trace "${trace}")
  [[ -n "${resume_from}" ]] && args+=(--resume-from "${resume_from}")
  [[ -n "${boots_sel}" ]] && args+=(--boots "${boots_sel}")
  python3 "${here}/cg_runner.py" "${args[@]}"
  rc=$?
}
rc=0
if [[ "${PDMUX_CG_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  # substrate: GPU identity / driver / host, power + clock + throttle state (VESSL cannot lock clocks: recorded, never set), 1 s clock / throttle trace for the whole Job
  nvidia-smi -L > "${raw}/substrate_gpu_list.txt" 2>&1 || true
  nvidia-smi --query-gpu=uuid,name,driver_version,power.limit,power.max_limit,clocks.max.sm --format=csv > "${raw}/substrate_gpu.csv" 2>&1 || true
  hostname > "${raw}/substrate_host.txt" 2>&1 || true
  nvidia-smi -q -d POWER,CLOCK,PERFORMANCE > "${summary}/nvidia_smi_q.txt" 2>&1 || true
  [[ "${ngpu}" == 1 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the gate Job needs exactly 1" >&2; exit 16; }
  "${py}" -c "import sglang, prometheus_client" > "${summary}/image_preflight.txt" 2>&1 || { echo "ABORT_IMAGE: sglang / prometheus_client not importable" >&2; exit 13; }
  snap="${HF_HOME:-${data}/hf}/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/dc0661c829b14e5b9246c05cfa89094a0875e052"
  [[ -f "${snap}/config.json" ]] || { echo "ABORT_MODEL: Nano snapshot ${snap} missing" >&2; exit 13; }
  python3 -I "${eng}/scripts/bootstrap/engine_digest.py" check --runtime "${runtime}" --sealed "${EXPECT_PREEMPT}" --out "${raw}/ENGINE_DIGEST_CHECK_patched.json" \
    > "${raw}/engine_digest_patched.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: patched tree != ${EXPECT_PREEMPT:0:8}..." >&2; exit 20; }
  cmp -s "${eng}/src/multiplex/preempt_pb.py" "${runtime}/sglang/srt/multiplex/preempt_pb.py" || { echo "ABORT_ENGINE_DIGEST: installed preempt_pb.py differs from the commit's" >&2; exit 20; }
  EXPECT_PB_SHA256="$(python3 "${here}/cg_runner.py" pb-sha)"
  [[ "${EXPECT_PB_SHA256}" =~ ^[0-9a-f]{64}$ ]] || { echo "ABORT_PLACEHOLDERS: cg_spec.EXPECT_PB_SHA256 is not a sha256" >&2; exit 16; }
  [[ "$(sha256sum "${runtime}/sglang/srt/multiplex/preempt_pb.py" | cut -d' ' -f1)" == "${EXPECT_PB_SHA256}" ]] || { echo "ABORT_ENGINE_DIGEST: preempt_pb.py sha256 != ${EXPECT_PB_SHA256:0:8}..." >&2; exit 20; }
  python3 "${here}/cg_runner.py" check-sidecar "${sidecar}" > "${raw}/sidecar_check.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: install sidecar ${sidecar##*/}: $(head -c 200 "${raw}/sidecar_check.txt")" >&2; exit 20; }
  sha256sum "${runtime}/sglang/srt/multiplex/preempt_pb.py" > "${raw}/preempt_pb_sha256.txt" 2>&1 || true
  python3 "${here}/cg_runner.py" preflight --trace "${trace}" > "${summary}/preflight_check.json" 2>&1 \
    || { echo "ABORT_PREFLIGHT: config / trace / window hash (preflight_check.json)" >&2; exit 13; }
  nvidia-smi --query-gpu=timestamp,uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active,utilization.gpu --format=csv,noheader -l 1 > "${raw}/clk.csv" 2>/dev/null &
  clk_pid=$!
  run_runner
  stop_clk
else
  if [[ "${PDMUX_CG_TEST_RUN:-}" == 1 && "$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')" -gt 0 ]]; then echo "ABORT_TEST_GPU: TEST_MODE + TEST_RUN with a GPU visible (a CPU test must not touch a measurement GPU)" >&2; exit 16; fi
  if [[ "${PDMUX_CG_TEST_SKIP_RUN:-}" == 1 ]]; then rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"
  elif [[ "${PDMUX_CG_TEST_RUN:-}" == 1 ]]; then   # CPU test of the return-code handling with a stub runner next to this script
    run_runner
  fi
fi
mkdir -p "${raw}/summary"   # the Job's own summary files (harness_check, seal_check, preflight*, nvidia_smi_q, image_preflight) are part of the raw tree, hence of SHA256SUMS
for f in "${summary}"/*; do [[ -f "${f}" ]] && cp "${f}" "${raw}/summary/"; done
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) \
  && (cd "${raw}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT_RAW_VERIFY: sha256 of ${raw} failed" >&2; [[ "${rc}" -eq 0 ]] && rc=18; }
echo "costgate ${name}: rc=${rc} raw=${raw}"
exit "${rc}"
