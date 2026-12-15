#!/bin/bash
# Job target of the serving comparison P vs N6 (+ F0, N3), PREREG_SERVE_pb_vs_n6 rev0.1 DRAFT.  UNSEALED HARNESS: do not submit before the user approves rev1, the harness audit is done and
# sv_mkseal.sh has written SV_HARNESS_SHA256 (this script refuses a sealed run on a differing byte).  One Job = two rounds (windows) x four arms, each arm on a fresh boot.
#
#   PDMUX_VESSL_ENV=workspace/engine-port/scripts/vessl/vessl.sg312.env launch.sh --campaign preempt_serve \
#     --target workspace/engine-port/results/preempt_engine/sv_job.sh --env PDMUX_PREEMPT_ENGINE=1 --env PDMUX_SV_PART=A|B --env PDMUX_SV_SEALED=1
#
# PDMUX_SV_PART = A (windows k = 0, 8) or B (k = 16, 24).  The patched tree is installed in place by install_runtime.sh (PDMUX_PREEMPT_ENGINE=1); every arm uses it, env only differs.
# rc: 0 ok, 2 setup, 13 harness digest / image / model / trace, 16 config / unsealed / substrate, 17 boot failed, 19 runner abort, 20 engine digest, 124/137 hard cap.
# Nothing here prints the environment.  Paths are lexical (results/ is a symlink to the volume in the Job).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(dirname "$(dirname "${here}")")"
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
py="${PDMUX_SV_PY:-/opt/sg312-venv/bin/python}"
part="${PDMUX_SV_PART:-}"
summary="${PDMUX_SV_SUMMARY:-${here}/sv_runs/${name}}"
raw="${summary}/raw"
cache="${PDMUX_SV_CACHE:-${data}/runs/${name}/sv_cache}"
runtime="${SGLANG_ENGINE_DEV:-${PDMUX_ROOT:-/opt/pdmux}/sglang_engine_dev/python}"
trace="${PDMUX_SV_TRACE:-${HF_HOME:-${data}/hf}/raw/mooncake/conversation_trace.jsonl}"
hardcap_min="${PDMUX_SV_HARDCAP_MIN:-190}"
EXPECT_PREEMPT="8a1443fc0fd70f5f201fc9f92f5d1175b7582b5ca70918fc956fdb0c11993e06"

if [[ "${PDMUX_SV_SEALED:-}" != 1 && "${PDMUX_SV_TEST_MODE:-}" != 1 ]]; then echo "ABORT_UNSEALED: serving harness not sealed" >&2; exit 16; fi
if [[ "${PDMUX_SV_SEALED:-}" == 1 && "${PDMUX_SV_TEST_MODE:-}" == 1 ]]; then echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16; fi
[[ "${part}" == A || "${part}" == B ]] || { echo "ABORT_CONFIG: PDMUX_SV_PART must be A or B (got '${part}')" >&2; exit 16; }
mkdir -p "${raw}" "${cache}" || { echo "ERROR: cannot create ${raw} / ${cache}" >&2; exit 2; }
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(dirname "${py}"):${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ "${PDMUX_SV_SEALED:-}" == 1 ]]; then
  (cd "${eng}" && sha256sum --quiet -c results/preempt_engine/SV_HARNESS_SHA256) > "${summary}/harness_check.txt" 2>&1 \
    || { echo "ABORT_HARNESS_DIGEST: sealed serving harness bytes differ (harness_check.txt)" >&2; exit 13; }
fi

run_runner() {   # one place for the real and the CPU-test path: the runner's return code is the Job's return code
  timeout -k 60 "$(( hardcap_min * 60 ))" python3 "${here}/sv_runner.py" run --out "${raw}" --job "${part}" --py "${py}" --cache-root "${cache}/servers" --trace "${trace}"
  rc=$?
}
rc=0
if [[ "${PDMUX_SV_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  nvidia-smi -L > "${raw}/substrate_gpu_list.txt" 2>&1 || true
  nvidia-smi --query-gpu=uuid,name,driver_version,power.limit,power.max_limit,clocks.max.sm --format=csv > "${raw}/substrate_gpu.csv" 2>&1 || true
  hostname > "${raw}/substrate_host.txt" 2>&1 || true
  nvidia-smi -q -d POWER,CLOCK,PERFORMANCE > "${summary}/nvidia_smi_q.txt" 2>&1 || true
  [[ "${ngpu}" == 1 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the serving Job needs exactly 1" >&2; exit 16; }
  "${py}" -c "import sglang, prometheus_client" > "${summary}/image_preflight.txt" 2>&1 || { echo "ABORT_IMAGE: sglang / prometheus_client not importable" >&2; exit 13; }
  snap="${HF_HOME:-${data}/hf}/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/dc0661c829b14e5b9246c05cfa89094a0875e052"
  [[ -f "${snap}/config.json" ]] || { echo "ABORT_MODEL: Nano snapshot ${snap} missing" >&2; exit 13; }
  python3 -I "${eng}/scripts/bootstrap/engine_digest.py" check --runtime "${runtime}" --sealed "${EXPECT_PREEMPT}" --out "${raw}/ENGINE_DIGEST_CHECK_patched.json" \
    > "${raw}/engine_digest_patched.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: patched tree != ${EXPECT_PREEMPT:0:8}..." >&2; exit 20; }
  cmp -s "${eng}/src/multiplex/preempt_pb.py" "${runtime}/sglang/srt/multiplex/preempt_pb.py" || { echo "ABORT_ENGINE_DIGEST: installed preempt_pb.py differs from the commit's" >&2; exit 20; }
  python3 "${here}/sv_runner.py" preflight --trace "${trace}" --job "${part}" > "${summary}/preflight_check.json" 2>&1 \
    || { echo "ABORT_PREFLIGHT: config / trace / window hash (preflight_check.json)" >&2; exit 13; }
  run_runner
else
  if [[ "${PDMUX_SV_TEST_SKIP_RUN:-}" == 1 ]]; then rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"
  elif [[ "${PDMUX_SV_TEST_RUN:-}" == 1 ]]; then   # CPU test of the return-code / hard-cap handling with a stub runner next to this script
    run_runner
  fi
fi
[[ ${rc} -eq 124 || ${rc} -eq 137 ]] && echo "{\"verdict\": \"HARDCAP_KILLED\", \"rc\": ${rc}, \"cap_min\": ${hardcap_min}}" > "${summary}/HARDCAP_KILLED.json"
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) \
  && (cd "${raw}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT_RAW_VERIFY: sha256 of ${raw} failed" >&2; [[ "${rc}" -eq 0 ]] && rc=18; }
# validity + counters of THIS Job only (never attainment, never an arm comparison): the verdict needs both Jobs and runs locally (sv_analyze.py compare)
if [[ -f "${raw}/RUN_DONE.json" ]]; then
  timeout -k 30 900 python3 "${here}/sv_analyze.py" check --raw "${raw}" --job "${part}" --out "${summary}/JOB_CHECK.json" > "${summary}/JOB_CHECK_LABELS.txt" 2>&1 || true
fi
echo "serve ${name} part ${part}: rc=${rc} raw=${raw}"
exit "${rc}"
