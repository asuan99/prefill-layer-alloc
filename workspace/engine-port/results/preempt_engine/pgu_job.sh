#!/bin/bash
# Job target of the UNFORCED-resume follow-up cell of the Pb-engine gate, 1 x A100 (one Pb boot, ~15-20 min).
# Rules: PG_RULES_unforced_2026-12-15.txt (registered BEFORE the submission).  Harness bytes: PGU_HARNESS_SHA256 (checked when PDMUX_PGU_SEALED=1).
#
#   PDMUX_VESSL_ENV=workspace/engine-port/scripts/vessl/vessl.sg312.env \
#   launch.sh --campaign preempt_engine --target workspace/engine-port/results/preempt_engine/pgu_job.sh \
#     --env PDMUX_PREEMPT_ENGINE=1 --env PDMUX_PGU_SEALED=1 --env PDMUX_REQUIRE_PRISTINE=1
#
# PDMUX_PREEMPT_ENGINE=1 makes install_runtime.sh (job_entry step 2) build the PATCHED tree in place (ENGINE_DIGEST 8a1443fc...).  The DEFAULT tree (8d8f6720...) is rebuilt
# here from the preserved pristine copy into ${cache}/tree_default and selected per boot with PYTHONPATH (runner: server_env).
# rc: 0 ok, 2 setup, 13 harness digest / image / model, 15 pristine tree, 16 config / unsealed / substrate, 17 a boot failed, 18 raw verification, 19 runner abort,
#     20 engine digest of a tree differs from the registered one, 124/137 hard cap.   Nothing here prints the environment.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(dirname "$(dirname "${here}")")"
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
py="${PDMUX_PGU_PY:-/opt/sg312-venv/bin/python}"
summary="${PDMUX_PGU_SUMMARY:-${here}/pgu_runs/${name}}"
raw="${summary}/raw"
cache="${PDMUX_PGU_CACHE:-${data}/runs/${name}/pg_cache}"
runtime="${SGLANG_ENGINE_DEV:-${PDMUX_ROOT:-/opt/pdmux}/sglang_engine_dev/python}"
hardcap_min="${PDMUX_PGU_HARDCAP_MIN:-40}"
EXPECT_PREEMPT="8a1443fc0fd70f5f201fc9f92f5d1175b7582b5ca70918fc956fdb0c11993e06"

if [[ "${PDMUX_PGU_SEALED:-}" != 1 && "${PDMUX_PGU_TEST_MODE:-}" != 1 ]]; then
  echo "ABORT_UNSEALED: pg harness not sealed (PG_RULES_unforced_2026-12-15.txt)" >&2; exit 16
fi
if [[ "${PDMUX_PGU_SEALED:-}" == 1 && "${PDMUX_PGU_TEST_MODE:-}" == 1 ]]; then
  echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16
fi
mkdir -p "${raw}" "${cache}" || { echo "ERROR: cannot create ${raw} / ${cache}" >&2; exit 2; }
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(dirname "${py}"):${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ "${PDMUX_PGU_SEALED:-}" == 1 ]]; then
  (cd "${eng}" && sha256sum --quiet -c results/preempt_engine/PGU_HARNESS_SHA256) > "${summary}/harness_check.txt" 2>&1 \
    || { echo "ABORT_HARNESS_DIGEST: sealed pg harness bytes differ (harness_check.txt)" >&2; exit 13; }
fi

rc=0
if [[ "${PDMUX_PGU_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  [[ "${ngpu}" == 1 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the gate needs exactly 1" >&2; exit 16; }
  pst="$(dirname "$(dirname "${runtime}")")/sglang_pristine/PRESERVE_STATUS"
  cp "${pst}" "${summary}/PRESERVE_STATUS" 2>/dev/null || true
  grep -qx 'status=OK' "${pst}" 2>/dev/null || { echo "ABORT_PRISTINE: ${pst} missing or not OK" >&2; exit 15; }
  "${py}" -c "import sglang, prometheus_client" > "${summary}/image_preflight.txt" 2>&1 \
    || { echo "ABORT_IMAGE: sglang / prometheus_client not importable in ${py}" >&2; exit 13; }
  snap="${HF_HOME:-${data}/hf}/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/dc0661c829b14e5b9246c05cfa89094a0875e052"
  [[ -f "${snap}/config.json" ]] || { echo "ABORT_MODEL: Nano snapshot ${snap} missing (stage_data.sh)" >&2; exit 13; }
  # patched tree (installed in place by install_runtime.sh with PDMUX_PREEMPT_ENGINE=1)
  python3 -I "${eng}/scripts/bootstrap/engine_digest.py" check --runtime "${runtime}" --sealed "${EXPECT_PREEMPT}" --out "${summary}/ENGINE_DIGEST_CHECK_patched.json" \
    > "${summary}/engine_digest_patched.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: patched tree != ${EXPECT_PREEMPT:0:8}... (engine_digest_patched.txt)" >&2; exit 20; }
  cmp -s "${eng}/src/multiplex/preempt_pb.py" "${runtime}/sglang/srt/multiplex/preempt_pb.py" \
    || { echo "ABORT_ENGINE_DIGEST: installed preempt_pb.py differs from the commit's" >&2; exit 20; }
  nvidia-smi -q -d POWER,CLOCK,PERFORMANCE > "${summary}/nvidia_smi_q.txt" 2>&1 || true
  timeout -k 60 "$(( hardcap_min * 60 ))" python3 "${here}/pgu_runner.py" --out "${raw}" --py "${py}" --cache-root "${cache}/servers"
  rc=$?
else
  if [[ "${PDMUX_PGU_TEST_SKIP_RUN:-}" == 1 ]]; then rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"
  else
    timeout -k 60 "$(( hardcap_min * 60 ))" echo "{}" > "${raw}/plan_summary.json"; rc=$?
  fi
fi
[[ ${rc} -eq 124 || ${rc} -eq 137 ]] && echo "{\"verdict\": \"HARDCAP_KILLED\", \"rc\": ${rc}, \"cap_min\": ${hardcap_min}}" > "${summary}/HARDCAP_KILLED.json"
if [[ -d "${raw}/boots" ]]; then
  timeout -k 30 1800 python3 "${here}/pgu_analyze.py" "${raw}" --out "${summary}/ANALYSIS_UNFORCED.json" > "${summary}/ANALYSIS_UNFORCED_LABELS.txt" 2>&1 || true
fi
cp "${raw}/RUN_DONE.json" "${raw}/PROGRESS.json" "${summary}/" 2>/dev/null || true
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) \
  && (cd "${raw}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT_RAW_VERIFY: sha256 of ${raw} failed" >&2; [[ "${rc}" -eq 0 ]] && rc=18; }
echo "pg ${name}: rc=${rc} raw=${raw}"
exit "${rc}"
