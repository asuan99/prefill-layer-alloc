#!/bin/bash
# Job target of PREREG_PREEMPT_FREQ (rev1 sealed 2026-12-03, audits r1+r2 applied): preemption frequency (prior ladder + 3 configs x 3 rates x 2 seeds x 2 boots) and forced-retraction cost, 1 x A100.
# + PREREG_PREEMPT_CAPSEP rev0 (2026-12-04): stage capsep (radix OFF, running-request cap 174 vs 58), two Jobs (parts A, B).
# SEALED 2026-12-03 (PREREG_PREEMPT_FREQ_rev1_2026-12-03.html, HARNESS_DIGEST.txt): still refuses unless PDMUX_PREEMPT_SEALED=1 or PDMUX_PREEMPT_TEST_MODE=1 (CPU tests).
#
#   PDMUX_VESSL_ENV=workspace/engine-port/scripts/vessl/vessl.sg312.env \
#   launch.sh --campaign preempt --target workspace/engine-port/results/preempt/pf_job.sh \
#     --env PDMUX_PREEMPT_SEALED=1 --env PDMUX_PREEMPT_STAGES=retract [--env PDMUX_PREEMPT_CONFIGS=n_on,n_off] [--env PDMUX_PREEMPT_LADDER_FROM=<Job 2 name>]
#
# STAGE SELECTION (one Job <= 360 min principle; the whole plan is ~12 h expected, so it is split):
#   PDMUX_PREEMPT_STAGES   comma list of retract | ladder | freq (default: retract,ladder,freq = everything; refused when over 360 min unless PDMUX_PREEMPT_ALLOW_LONG=1)
#   PDMUX_PREEMPT_CONFIGS  comma list of n_on | n_off | a31_on (default all).  stage ladder needs n_on; stage retract has no a31_on boots.
#   PDMUX_PREEMPT_PART     capsep only (PREREG_PREEMPT_CAPSEP rev0, 2026-12-04): A or B.  Stage capsep runs alone with PDMUX_PREEMPT_CONFIGS=n_off_c174,n_off_c58 and one part;
#                          each part = one boot of each arm (radix OFF, Mamba slots 174, cap 174 vs 58), counterbalanced order; it needs PDMUX_PREEMPT_LADDER_FROM like freq.
#   PDMUX_PREEMPT_LADDER_FROM  NAME of the earlier ladder Job (Job 2); REQUIRED when stage freq runs without stage ladder, refused otherwise.  The Job reads
#                          ${PDMUX_IO:-/io}/results/<NAME>/ (override: PDMUX_PREEMPT_LADDER_DIR) through pf_lambda.py: DONE exit_code=0, SHA256SUMS match, LADDER_RESULT.json
#                          status OK + job_name + lambda_sat an element of the registered ladder.  There is no free-number input (audit r1 M2; a set
#                          PDMUX_PREEMPT_LAMBDA_SAT is refused).  Provenance -> ${summary}/LAMBDA_PROVENANCE.json and raw/LAMBDA_SAT_GIVEN.json.
#   PDMUX_PREEMPT_TRACE    path of conversation_trace.jsonl (default ${HF_HOME:-/data/hf}/raw/mooncake/conversation_trace.jsonl); sha256 b8cbb061... is checked
# The hard cap is computed from the time model of the SELECTED boots (pf_spec.py cap <stages> <configs>), never typed here.
#
# rc: 0 ok, 2 setup, 13 ABORT_HARNESS_DIGEST / ABORT_IMAGE / ABORT_MODEL / ABORT_TRACE, 15 pristine tree, 16 config / unsealed / substrate / selection / over-360,
#     17 a boot did not finish, 18 raw verification, 19 runner abort, 124/137 hard cap.
# Paths: results/ is a symlink to the volume in the Job (job_entry.sh), so every path to the checkout is built LEXICALLY from `here` (never "${here}/../..").
# Nothing here prints the environment.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(dirname "$(dirname "${here}")")"
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
py="${PDMUX_PREEMPT_PY:-/opt/sg312-venv/bin/python}"
summary="${PDMUX_PREEMPT_SUMMARY:-${here}/../preempt_runs/${name}}"
raw="${summary}/raw"
cache="${PDMUX_PREEMPT_CACHE:-${data}/runs/${name}/preempt_cache}"
stages="${PDMUX_PREEMPT_STAGES:-retract,ladder,freq}"
configs="${PDMUX_PREEMPT_CONFIGS:-n_on,n_off,a31_on}"
part="${PDMUX_PREEMPT_PART:-}"
lam=""
from_job="${PDMUX_PREEMPT_LADDER_FROM:-}"
io="${PDMUX_IO:-/io}"
trace="${PDMUX_PREEMPT_TRACE:-${HF_HOME:-${data}/hf}/raw/mooncake/conversation_trace.jsonl}"

if [[ "${PDMUX_PREEMPT_SEALED:-}" != 1 && "${PDMUX_PREEMPT_TEST_MODE:-}" != 1 ]]; then
  echo "ABORT_UNSEALED: preempt harness not sealed (PREREG_PREEMPT_FREQ rev1)" >&2; exit 16
fi
if [[ "${PDMUX_PREEMPT_SEALED:-}" == 1 && "${PDMUX_PREEMPT_TEST_MODE:-}" == 1 ]]; then
  echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16
fi
mkdir -p "${raw}" "${cache}" || { echo "ERROR: cannot create ${raw} / ${cache}" >&2; exit 2; }
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(dirname "${py}"):${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
printf 'here=%s\neng=%s\nxt_spec=%s\nmake_variant=%s\nanalytic_terms=%s\nengine_tree=%s\n' "${here}" "${eng}" \
  "$([[ -f "${here}/../xfer_time/xt_spec.py" ]] && echo found || echo MISSING)" \
  "$([[ -f "${eng}/scripts/compo/make_variant.py" ]] && echo found || echo MISSING)" \
  "$([[ -f "${eng}/scripts/costmodel/analytic_terms.py" ]] && echo found || echo MISSING)" \
  "$([[ -f "${eng}/scripts/vessl/engine_tree.py" ]] && echo found || echo MISSING)" > "${summary}/roots.txt"
grep -q MISSING "${summary}/roots.txt" && { echo "ABORT_CONFIG: engine root ${eng} lacks scripts/ (see roots.txt)" >&2; exit 16; }

if [[ "${PDMUX_PREEMPT_SEALED:-}" == 1 ]]; then
  python3 "${here}/pf_digest.py" check --file "${here}/HARNESS_DIGEST.txt" \
    || { echo "ABORT_HARNESS_DIGEST: sealed preempt harness bytes differ" >&2; exit 13; }
fi

cap_min="$(python3 "${here}/pf_spec.py" cap "${stages}" "${configs}" "${part}" 2> "${summary}/selection_error.txt")" \
  || { echo "ABORT_CONFIG: selection refused: $(cat "${summary}/selection_error.txt")" >&2; exit 16; }
if [[ "${cap_min}" -gt 360 && "${PDMUX_PREEMPT_ALLOW_LONG:-}" != 1 ]]; then
  echo "ABORT_OVER_360: selected stages/configs need a ${cap_min}-min cap (> 360); split the Job (PDMUX_PREEMPT_STAGES / _CONFIGS) or set PDMUX_PREEMPT_ALLOW_LONG=1" >&2; exit 16
fi
if [[ -n "${PDMUX_PREEMPT_LAMBDA_SAT:-}" ]]; then
  echo "ABORT_CONFIG: PDMUX_PREEMPT_LAMBDA_SAT is not accepted (audit r1 M2): name the ladder Job with PDMUX_PREEMPT_LADDER_FROM" >&2; exit 16
fi
case ",${stages}," in
  *,freq,*|*,capsep,*) case ",${stages}," in
      *,ladder,*) [[ -z "${from_job}" ]] || { echo "ABORT_CONFIG: PDMUX_PREEMPT_LADDER_FROM with a ladder stage in the same Job" >&2; exit 16; } ;;
      *) [[ -n "${from_job}" ]] || { echo "ABORT_CONFIG: stage freq / capsep without stage ladder needs PDMUX_PREEMPT_LADDER_FROM=<Job 2 name>" >&2; exit 16; }
         lam="$(python3 "${here}/pf_lambda.py" resolve --job "${from_job}" --dir "${PDMUX_PREEMPT_LADDER_DIR:-${io}/results/${from_job}}" \
                  --out "${summary}/LAMBDA_PROVENANCE.json" 2> "${summary}/lambda_error.txt")" \
           || { echo "ABORT_LAMBDA: $(cat "${summary}/lambda_error.txt")" >&2; exit 16; } ;;
    esac ;;
  *) [[ -z "${from_job}" ]] || { echo "ABORT_CONFIG: PDMUX_PREEMPT_LADDER_FROM without stage freq / capsep" >&2; exit 16; } ;;
esac
echo "stages=${stages} configs=${configs} part=${part:-none} cap_min=${cap_min} lambda_sat=${lam:-none}" > "${summary}/selection.txt"
problems="$(python3 "${here}/pf_runner.py" plan --stages "${stages}" --configs "${configs}" --parts "${part}")" || { echo "ABORT_CONFIG: plan failed" >&2; exit 16; }
echo "${problems}" > "${summary}/plan_summary.json"
python3 -c 'import json,sys; sys.exit(1 if json.loads(sys.argv[1])["problems"] else 0)' "${problems}" \
  || { echo "ABORT_CONFIG: plan problems (see plan_summary.json)" >&2; exit 16; }

rc=0
cp /sys/fs/cgroup/cpu.stat "${summary}/cgroup_cpu_start.txt" 2>/dev/null || true
extra=()
[[ -n "${lam}" ]] && extra+=(--lambda-sat "${lam}" --lambda-provenance "${summary}/LAMBDA_PROVENANCE.json")
if [[ "${PDMUX_PREEMPT_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  [[ "${ngpu}" == 1 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the preempt Job needs exactly 1" >&2; exit 16; }
  pst="$(dirname "$(dirname "${SGLANG_ENGINE_DEV:-${PDMUX_ROOT:-/opt/pdmux}/sglang_engine_dev/python}")")/sglang_pristine/PRESERVE_STATUS"
  cp "${pst}" "${summary}/PRESERVE_STATUS" 2>/dev/null || true
  grep -qx 'status=OK' "${pst}" 2>/dev/null || { echo "ABORT_PRISTINE: ${pst} missing or not OK" >&2; exit 15; }
  "${py}" -c "import sglang, prometheus_client" > "${summary}/image_preflight.txt" 2>&1 \
    || { echo "ABORT_IMAGE: sglang / prometheus_client not importable in ${py} (see image_preflight.txt)" >&2; exit 13; }
  python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import pf_trace as T; sys.exit(0 if T.file_sha256(sys.argv[2]) == T.S.TRACE_SHA256 else 1)' "${here}" "${trace}" \
    || { echo "ABORT_TRACE: ${trace} missing or sha256 != b8cbb061... (stage the Mooncake trace on the volume by hand)" >&2; exit 13; }
  snap="${HF_HOME:-${data}/hf}/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/dc0661c829b14e5b9246c05cfa89094a0875e052"
  [[ -f "${snap}/config.json" ]] || { echo "ABORT_MODEL: Nano snapshot ${snap} missing (stage_data.sh)" >&2; exit 13; }
  case ",${configs}," in
    *,a31_on,*) python3 "${eng}/scripts/compo/make_variant.py" --src "${snap}" --out "${cache}/variants/a31" --n-attn 31 \
        > "${summary}/make_variant_a31.txt" 2>&1 || { echo "ABORT_MODEL: make_variant a31 failed (make_variant_a31.txt)" >&2; exit 13; }
      cp "${cache}/variants/a31/variant.json" "${summary}/variant_a31.json" 2>/dev/null || true ;;
  esac
  timeout -k 60 "$(( cap_min * 60 ))" python3 "${here}/pf_runner.py" run --out "${raw}" --py "${py}" --variant-dir "${cache}/variants/a31" \
    --cache-root "${cache}/servers" --trace "${trace}" --stages "${stages}" --configs "${configs}" --parts "${part}" "${extra[@]}"
  rc=$?
else
  if [[ "${PDMUX_PREEMPT_TEST_SKIP_RUN:-}" == 1 ]]; then
    rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"
  else
    timeout -k 60 "$(( cap_min * 60 ))" python3 "${here}/pf_runner.py" run --out "${raw}" --py "${py}" --variant-dir "${PDMUX_PREEMPT_TEST_VARIANT:-/nonexistent}" \
      --cache-root "${cache}/servers" --trace "${trace}" --stages "${stages}" --configs "${configs}" --parts "${part}" --no-engine-tree "${extra[@]}"
    rc=$?
  fi
fi
cp /sys/fs/cgroup/cpu.stat "${summary}/cgroup_cpu_end.txt" 2>/dev/null || true
[[ ${rc} -eq 124 || ${rc} -eq 137 ]] && echo "{\"verdict\": \"HARDCAP_KILLED\", \"rc\": ${rc}, \"cap_min\": ${cap_min}}" > "${summary}/HARDCAP_KILLED.json"
cp "${raw}/RUN_DONE.json" "${raw}/env.json" "${raw}/LADDER_RESULT.json" "${raw}/nvidia_smi_q.txt" "${summary}/" 2>/dev/null || true
if [[ -f "${raw}/plan.json" ]]; then
  timeout -k 30 900 python3 "${here}/pf_analyze.py" "${raw}" --out "${summary}/ANALYSIS_PRELIM.json" > "${summary}/ANALYSIS_PRELIM.txt" 2>&1 || true   # descriptive preview only
fi
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) \
  && (cd "${raw}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT_RAW_VERIFY: sha256 of ${raw} failed" >&2; [[ "${rc}" -eq 0 ]] && rc=18; }
echo "preempt ${name}: rc=${rc} raw=${raw}"
exit "${rc}"
