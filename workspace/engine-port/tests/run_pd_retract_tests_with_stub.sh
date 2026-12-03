#!/bin/bash
# Run tests/test_pd_decode_retract_patch.py WITH its functional cases on a machine without a usable
# sgl_kernel (e.g. the local sm_120 PC).
#   bash workspace/engine-port/tests/run_pd_retract_tests_with_stub.sh [SOURCE_ENGINE_PYTHON] [WORKDIR]
# Same recipe as run_diag_tests_with_stub.sh: copy SOURCE_ENGINE_PYTHON (default <work root>/sglang_engine_dev/python,
# never modified) to WORKDIR/tree/python, install THIS checkout into the copy exactly as a VESSL Job does
# (scripts/vessl/install_runtime.sh) with PDMUX_PD_DECODE_RETRACT_FIX=1, print the pathless ENGINE_DIGEST, then run the suite with tests/cpu_stub
# (fake sgl_kernel) + the copy first on PYTHONPATH and CUDA hidden.  Nothing outside WORKDIR is written.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(cd "${here}/.." && pwd)"
project="$(cd "${eng}/../.." && pwd)"
src="${1:-$(cd "${project}/.." && pwd)/sglang_engine_dev/python}"
work="${2:-$(mktemp -d "${TMPDIR:-/tmp}/pdmux_pd_retract_tests.XXXXXX")}"
[[ -f "${src}/sglang/srt/distributed/parallel_state.py" ]] || { echo "ERROR: no SGLang tree at ${src}" >&2; exit 2; }
mkdir -p "${work}/tree"
rm -rf "${work}/tree/python"
cp -a "${src}" "${work}/tree/python"
# PDMUX_PD_DECODE_RETRACT_FIX=1: the patch is opt-in since 2026-12-03 and the functional cases need the
# patched tree (they skip on a default build).  The OptIn* cases cover the default (unset) build themselves.
PDMUX_PD_DECODE_RETRACT_FIX=1 PDMUX_PROJECT_ROOT="${project}" SGLANG_ENGINE_DEV="${work}/tree/python" \
  PDMUX_SYNC_LOCK="${work}/sync.lock" bash "${eng}/scripts/vessl/install_runtime.sh" "${work}/manifest.sha256" > "${work}/install.log" 2>&1
echo "ENGINE_DIGEST $(python3 "${eng}/scripts/bootstrap/engine_digest.py" digest --manifest "${work}/manifest.sha256")"
echo "workdir ${work}"
cd "${here}"
env -u PDMUX_PD_DECODE_RETRACT_FIX CUDA_VISIBLE_DEVICES="" SGLANG_ENGINE_DEV="${work}/tree/python" PYTHONPATH="${here}/cpu_stub:${work}/tree/python" \
  python3 -m unittest -v test_pd_decode_retract_patch 2>&1 | tee "${work}/tests.log" \
  | grep -E "^(Ran|OK|FAILED)|\.\.\. (FAIL|ERROR|skipped)"
