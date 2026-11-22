#!/bin/bash
# Job target of PREREG_XFER_TIME (rev0): KV 전달 시간 on 2 x A100, one Job.  NOT SEALED: refuses unless PDMUX_XFER_SEALED=1 (after the
# seal) or PDMUX_XFER_TEST_MODE=1 (CPU tests).
#
#   PDMUX_VESSL_ENV=workspace/engine-port/scripts/vessl/vessl.xfer.env \
#   launch.sh --campaign xfer_time --target workspace/engine-port/results/xfer_time/xt_job.sh --env PDMUX_XFER_SEALED=1
#
# rc: 0 ok, 2 setup, 13 ABORT_HARNESS_DIGEST / ABORT_IMAGE (transfer stack missing) / ABORT_MODEL, 16 config / unsealed / substrate
#     (GPU count != 2), 17 a boot did not finish after its retry, 18 raw verification, 124/137 hard cap.
# Nothing here prints the environment.  Imports go through the path AS INVOKED (results/ is a symlink in the Job; no `cd` before python).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
py="${PDMUX_XFER_PY:-/opt/sg312-venv/bin/python}"
summary="${PDMUX_XFER_SUMMARY:-${here}/../xfer_time_runs/${name}}"
raw="${summary}/raw"
cache="${PDMUX_XFER_CACHE:-${data}/runs/${name}/xfer_cache}"        # server caches + the a31 variant dir: persistent volume, not exported
cap_min=113                                                          # xt_spec.HARD_CAP_MIN (tested equal): runner estimate x 1.5

if [[ "${PDMUX_XFER_SEALED:-}" != 1 && "${PDMUX_XFER_TEST_MODE:-}" != 1 ]]; then
  echo "ABORT_UNSEALED: xfer-time harness not sealed (PREREG_XFER_TIME rev0)" >&2; exit 16
fi
if [[ "${PDMUX_XFER_SEALED:-}" == 1 && "${PDMUX_XFER_TEST_MODE:-}" == 1 ]]; then
  echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16
fi
mkdir -p "${raw}" "${cache}" || { echo "ERROR: cannot create ${raw} / ${cache}" >&2; exit 2; }
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(dirname "${py}"):${PATH}"                             # ninja etc. (ssh/Job shells do not inherit the image ENV: bring-up)
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

if [[ "${PDMUX_XFER_SEALED:-}" == 1 ]]; then
  python3 "${here}/xt_digest.py" check --file "${here}/HARNESS_DIGEST.txt" \
    || { echo "ABORT_HARNESS_DIGEST: sealed xfer-time harness bytes differ" >&2; exit 13; }
fi
problems="$(python3 "${here}/xt_runner.py" plan)" || { echo "ABORT_CONFIG: plan failed" >&2; exit 16; }
echo "${problems}" > "${summary}/plan_summary.json"
python3 -c 'import json,sys; sys.exit(1 if json.loads(sys.argv[1])["problems"] else 0)' "${problems}" \
  || { echo "ABORT_CONFIG: plan problems (see plan_summary.json)" >&2; exit 16; }
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import xt_spec; sys.exit(0 if xt_spec.HARD_CAP_MIN == int(sys.argv[2]) else 1)' "${here}" "${cap_min}" \
  || { echo "ABORT_CONFIG: cap_min in xt_job.sh != xt_spec.HARD_CAP_MIN" >&2; exit 16; }

rc=0
if [[ "${PDMUX_XFER_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  [[ "${ngpu}" == 2 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the xfer-time Job needs exactly 2" >&2; exit 16; }
  nvidia-smi topo -m > "${summary}/topo_m.txt" 2>&1 || true
  # image preflight: the transfer stack must be importable (the base py312 image lacks it)
  "${py}" -c "import mooncake.engine, sglang_router, msgpack" > "${summary}/image_preflight.txt" 2>&1 \
    || { echo "ABORT_IMAGE: mooncake / sglang_router not importable in ${py} (wrong image? see image_preflight.txt)" >&2; exit 13; }
  snap="${HF_HOME:-${data}/hf}/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/dc0661c829b14e5b9246c05cfa89094a0875e052"
  [[ -f "${snap}/config.json" ]] || { echo "ABORT_MODEL: Nano snapshot ${snap} missing (stage_data.sh)" >&2; exit 13; }
  # lexical parent, not "${here}/../..": results/ is a symlink in the Job, so ".." would leave the checkout (Job job-80w849wer3o3, rc 13)
  python3 "$(dirname "$(dirname "${here}")")/scripts/compo/make_variant.py" --src "${snap}" --out "${cache}/variants/a31" --n-attn 31 \
    > "${summary}/make_variant_a31.txt" 2>&1 || { echo "ABORT_MODEL: make_variant a31 failed (make_variant_a31.txt)" >&2; exit 13; }
  cp "${cache}/variants/a31/variant.json" "${summary}/variant_a31.json" 2>/dev/null || true
  timeout -k 60 "$(( cap_min * 60 ))" python3 "${here}/xt_runner.py" run --out "${raw}" --py "${py}" \
    --variant-dir "${cache}/variants/a31" --cache-root "${cache}/servers"
  rc=$?
else
  if [[ "${PDMUX_XFER_TEST_SKIP_RUN:-}" == 1 ]]; then
    rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"
  else
    timeout -k 60 "$(( cap_min * 60 ))" python3 "${here}/xt_runner.py" run --out "${raw}" --py "${py}" \
      --variant-dir "${PDMUX_XFER_TEST_VARIANT:-/nonexistent}" --cache-root "${cache}/servers" --no-engine-tree
    rc=$?
  fi
fi
[[ ${rc} -eq 124 || ${rc} -eq 137 ]] && echo "{\"verdict\": \"HARDCAP_KILLED\", \"rc\": ${rc}}" > "${summary}/HARDCAP_KILLED.json"
cp "${raw}/RUN_DONE.json" "${raw}/gate.json" "${raw}/env.json" "${summary}/" 2>/dev/null || true
if [[ -f "${raw}/plan.json" ]]; then
  python3 "${here}/xt_analyze.py" "${raw}" --out "${summary}/ANALYSIS_PRELIM.json" > "${summary}/ANALYSIS_PRELIM.txt" 2>&1 || true   # descriptive preview only
fi
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) \
  && (cd "${raw}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT_RAW_VERIFY: sha256 of ${raw} failed" >&2; [[ "${rc}" -eq 0 ]] && rc=18; }
echo "xfer ${name}: rc=${rc} raw=${raw}"
exit "${rc}"
