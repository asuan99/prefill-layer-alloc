#!/bin/bash
# Job target of PREREG_XFER_GRID (rev0 DRAFT): output-mismatch (unified vs disaggregated) + background-count x graph-size grid, 2 x A100, one Job.  NOT SEALED: refuses unless
# PDMUX_XGRID_SEALED=1 (after the seal) or PDMUX_XGRID_TEST_MODE=1 (CPU tests).
#
#   PDMUX_VESSL_ENV=workspace/engine-port/scripts/vessl/vessl.xfer.env \
#   launch.sh --campaign xfer_grid --target workspace/engine-port/results/xfer_grid/xg_job.sh --env PDMUX_XGRID_SEALED=1
#
# rc: 0 ok, 2 setup, 13 ABORT_HARNESS_DIGEST / ABORT_IMAGE / ABORT_MODEL, 16 config / unsealed / substrate (GPU count != 2), 17 a boot did not finish
#     after its retry, 18 raw verification, 124/137 hard cap.
# Paths: results/ is a symlink to the volume in the Job (job_entry.sh), so every path to the checkout is built LEXICALLY from `here` (as invoked):
#   eng = dirname(dirname(here)) = <checkout>/workspace/engine-port.  Never "${here}/../.." (it leaves the checkout: Job job-80w849wer3o3 failed 55 s in).
# Nothing here prints the environment.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(dirname "$(dirname "${here}")")"                               # lexical parent of results/ = engine-port (checkout side)
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
py="${PDMUX_XFER_PY:-/opt/sg312-venv/bin/python}"
summary="${PDMUX_XGRID_SUMMARY:-${here}/../xfer_grid_runs/${name}}"   # one ".." under results/ -> the volume's results/ (exported)
raw="${summary}/raw"
cache="${PDMUX_XFER_CACHE:-${data}/runs/${name}/xgrid_cache}"
cap_min=229                                                           # xg_spec.HARD_CAP_MIN (tested equal): runner estimate 175.6 min x 1.3 (2 a31 grid boots x 10 events per length, a background epoch per 2 events)

if [[ "${PDMUX_XGRID_SEALED:-}" != 1 && "${PDMUX_XGRID_TEST_MODE:-}" != 1 ]]; then
  echo "ABORT_UNSEALED: xfer-grid harness not sealed (PREREG_XFER_GRID rev0)" >&2; exit 16
fi
if [[ "${PDMUX_XGRID_SEALED:-}" == 1 && "${PDMUX_XGRID_TEST_MODE:-}" == 1 ]]; then
  echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16
fi
mkdir -p "${raw}" "${cache}" || { echo "ERROR: cannot create ${raw} / ${cache}" >&2; exit 2; }
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(dirname "${py}"):${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# the files this script needs outside results/ must be reachable from the checkout side (imported harnesses are siblings under results/: xfer_load, xfer_time)
printf 'here=%s\neng=%s\nxl_spec=%s\nxt_spec=%s\nmake_variant=%s\nanalytic_terms=%s\n' "${here}" "${eng}" \
  "$([[ -f "${here}/../xfer_load/xl_spec.py" ]] && echo found || echo MISSING)" "$([[ -f "${here}/../xfer_time/xt_spec.py" ]] && echo found || echo MISSING)" \
  "$([[ -f "${eng}/scripts/compo/make_variant.py" ]] && echo found || echo MISSING)" \
  "$([[ -f "${eng}/scripts/costmodel/analytic_terms.py" ]] && echo found || echo MISSING)" > "${summary}/roots.txt"
grep -q MISSING "${summary}/roots.txt" && { echo "ABORT_CONFIG: engine root ${eng} lacks scripts/ (see roots.txt)" >&2; exit 16; }

if [[ "${PDMUX_XGRID_SEALED:-}" == 1 ]]; then
  python3 "${here}/xg_digest.py" check --file "${here}/HARNESS_DIGEST.txt" \
    || { echo "ABORT_HARNESS_DIGEST: sealed xfer-grid harness bytes differ" >&2; exit 13; }
fi
problems="$(python3 "${here}/xg_runner.py" plan)" || { echo "ABORT_CONFIG: plan failed" >&2; exit 16; }
echo "${problems}" > "${summary}/plan_summary.json"
python3 -c 'import json,sys; sys.exit(1 if json.loads(sys.argv[1])["problems"] else 0)' "${problems}" \
  || { echo "ABORT_CONFIG: plan problems (see plan_summary.json)" >&2; exit 16; }
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import xg_spec; sys.exit(0 if xg_spec.HARD_CAP_MIN == int(sys.argv[2]) else 1)' "${here}" "${cap_min}" \
  || { echo "ABORT_CONFIG: cap_min in xg_job.sh != xg_spec.HARD_CAP_MIN" >&2; exit 16; }

rc=0
cp /sys/fs/cgroup/cpu.stat "${summary}/cgroup_cpu_start.txt" 2>/dev/null || true
if [[ "${PDMUX_XGRID_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  [[ "${ngpu}" == 2 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the xfer-grid Job needs exactly 2" >&2; exit 16; }
  nvidia-smi topo -m > "${summary}/topo_m.txt" 2>&1 || true
  "${py}" -c "import mooncake.engine, sglang_router, msgpack" > "${summary}/image_preflight.txt" 2>&1 \
    || { echo "ABORT_IMAGE: mooncake / sglang_router not importable in ${py} (wrong image? see image_preflight.txt)" >&2; exit 13; }
  snap="${HF_HOME:-${data}/hf}/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/dc0661c829b14e5b9246c05cfa89094a0875e052"
  [[ -f "${snap}/config.json" ]] || { echo "ABORT_MODEL: Nano snapshot ${snap} missing (stage_data.sh)" >&2; exit 13; }
  python3 "${eng}/scripts/compo/make_variant.py" --src "${snap}" --out "${cache}/variants/a31" --n-attn 31 \
    > "${summary}/make_variant_a31.txt" 2>&1 || { echo "ABORT_MODEL: make_variant a31 failed (make_variant_a31.txt)" >&2; exit 13; }
  cp "${cache}/variants/a31/variant.json" "${summary}/variant_a31.json" 2>/dev/null || true
  timeout -k 60 "$(( cap_min * 60 ))" python3 "${here}/xg_runner.py" run --out "${raw}" --py "${py}" \
    --variant-dir "${cache}/variants/a31" --cache-root "${cache}/servers"
  rc=$?
else
  if [[ "${PDMUX_XGRID_TEST_SKIP_RUN:-}" == 1 ]]; then
    rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"
  else
    timeout -k 60 "$(( cap_min * 60 ))" python3 "${here}/xg_runner.py" run --out "${raw}" --py "${py}" \
      --variant-dir "${PDMUX_XGRID_TEST_VARIANT:-/nonexistent}" --cache-root "${cache}/servers" --no-engine-tree
    rc=$?
  fi
fi
cp /sys/fs/cgroup/cpu.stat "${summary}/cgroup_cpu_end.txt" 2>/dev/null || true
[[ ${rc} -eq 124 || ${rc} -eq 137 ]] && echo "{\"verdict\": \"HARDCAP_KILLED\", \"rc\": ${rc}}" > "${summary}/HARDCAP_KILLED.json"
cp "${raw}/RUN_DONE.json" "${raw}/gate.json" "${raw}/env.json" "${summary}/" 2>/dev/null || true
if [[ -f "${raw}/plan.json" ]]; then
  timeout -k 30 900 python3 "${here}/xg_analyze.py" "${raw}" --out "${summary}/ANALYSIS_PRELIM.json" > "${summary}/ANALYSIS_PRELIM.txt" 2>&1 || true   # descriptive preview only
fi
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) \
  && (cd "${raw}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT_RAW_VERIFY: sha256 of ${raw} failed" >&2; [[ "${rc}" -eq 0 ]] && rc=18; }
echo "xfer_grid ${name}: rc=${rc} raw=${raw}"
exit "${rc}"
