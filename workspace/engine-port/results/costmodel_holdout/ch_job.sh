#!/bin/bash
# Job target of PREREG_DSTAR_R1_HOLDOUT (rev1): W1 constant-rate ladder on 5 static splits, one Job.  NOT SEALED: refuses
# unless PDMUX_HOLDOUT_SEALED=1 (after the seal) or PDMUX_HOLDOUT_TEST_MODE=1 (CPU tests).
#
#   launch.sh --campaign costmodel_holdout --target workspace/engine-port/results/costmodel_holdout/ch_job.sh \
#             --env PDMUX_HOLDOUT_SEALED=1
# PDMUX_HOLDOUT_RESUME is a CPU-test switch only: a new Job has a new raw path, and results of two Jobs are never pooled
# (audit M13), so a sealed Job refuses it.
#
# The commit must carry the engine tree of digest 65cbb49d (policy_harness/ENGINE_DIGEST.txt): the Job refuses otherwise.
# rc: 0 ok, 2 setup, 13 ABORT_ENGINE_DIGEST / ABORT_HARNESS_DIGEST / ABORT_DATASET, 16 config / unsealed / substrate,
#     17 a boot did not finish its cells, 18 raw export, 124/137 hard cap.  Nothing here prints the environment.
# Imports go through the path AS INVOKED: no `cd` before python (results/ is a symlink in the Job; rc 16 incident 2026-11-16).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(cd "${here}/../.." && pwd)"
ph="${here}/../cap_char/policy_harness"
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
raw="${PDMUX_HOLDOUT_OUT:-${data}/runs/${name}/raw}"
summary="${PDMUX_HOLDOUT_SUMMARY:-${here}/../costmodel_holdout_runs/${name}}"
cap_min=660                                   # ch_spec.HARD_CAP_MIN (tested equal)

if [[ "${PDMUX_HOLDOUT_SEALED:-}" != 1 && "${PDMUX_HOLDOUT_TEST_MODE:-}" != 1 ]]; then
  echo "ABORT_UNSEALED: hold-out harness not sealed (PREREG_DSTAR_R1_HOLDOUT rev1)" >&2; exit 16
fi
if [[ "${PDMUX_HOLDOUT_SEALED:-}" == 1 && "${PDMUX_HOLDOUT_RESUME:-}" == 1 ]]; then
  echo "ABORT_CONFIG: RESUME is not used in a sealed Job (no pooling across Jobs)" >&2; exit 16
fi
if [[ "${PDMUX_HOLDOUT_SEALED:-}" == 1 && "${PDMUX_HOLDOUT_TEST_MODE:-}" == 1 ]]; then
  echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16
fi
mkdir -p "${raw}" "${summary}" || { echo "ERROR: cannot create ${raw} / ${summary}" >&2; exit 2; }

if [[ "${PDMUX_HOLDOUT_SEALED:-}" == 1 ]]; then
  python3 "${here}/ch_digest.py" check --file "${here}/HARNESS_DIGEST.txt" \
    || { echo "ABORT_HARNESS_DIGEST: sealed hold-out harness bytes differ" >&2; exit 13; }
  python3 "${ph}/ph_digest.py" check --file "${ph}/HARNESS_DIGEST.txt" \
    || { echo "ABORT_HARNESS_DIGEST: sealed policy harness bytes differ (boot / loadgen / verdict code)" >&2; exit 13; }
fi
problems="$(python3 "${here}/ch_runner.py" plan)" || { echo "ABORT_CONFIG: plan failed" >&2; exit 16; }
echo "${problems}" > "${summary}/plan_summary.json"
python3 -c 'import json,sys; sys.exit(1 if json.loads(sys.argv[1])["problems"] else 0)' "${problems}" \
  || { echo "ABORT_CONFIG: plan problems (see plan_summary.json)" >&2; exit 16; }

if [[ "${PDMUX_HOLDOUT_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  [[ "${ngpu}" == 1 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the hold-out Job needs exactly 1" >&2; exit 16; }
  manifest="${data}/runs/${name}/meta/runtime_source_manifest.sha256"
  python3 "${eng}/scripts/bootstrap/engine_digest.py" check --manifest "${manifest}" --sealed-file "${ph}/ENGINE_DIGEST.txt" \
    --out "${summary}/ENGINE_DIGEST_CHECK.json" > "${summary}/ENGINE_DIGEST_CHECK.txt" 2>&1 \
    || { echo "ABORT_ENGINE_DIGEST (see ENGINE_DIGEST_CHECK.txt): this commit's engine tree is not the cost-term / CAP engine" >&2; exit 13; }
  sg="${HF_HOME:-${data}/hf}/raw/ShareGPT_V3_unfiltered_cleaned_split.json"
  [[ -f "${sg}" ]] || { echo "ABORT_DATASET: ${sg} missing (stage_data.sh)" >&2; exit 13; }
  tok="${HF_HOME:-${data}/hf}/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/dc0661c829b14e5b9246c05cfa89094a0875e052/tokenizer.json"
  sha256sum "${sg}" > "${summary}/sharegpt.sha256"
  python3 "${ph}/ph_trace.py" build-w1 --sharegpt "${sg}" --tokenizer "${tok}" --out "${raw}/w1_lengths.json" \
    > "${summary}/w1_lengths.txt" || { echo "ABORT_DATASET: W1 length build failed" >&2; exit 13; }
else
  [[ -f "${PDMUX_HOLDOUT_W1_LENGTHS:-}" ]] && cp "${PDMUX_HOLDOUT_W1_LENGTHS}" "${raw}/w1_lengths.json"
fi

args=(run --out "${raw}" --w1-lengths "${raw}/w1_lengths.json")
[[ "${PDMUX_HOLDOUT_RESUME:-}" == 1 ]] && args+=(--resume)
if [[ "${PDMUX_HOLDOUT_TEST_MODE:-}" == 1 && "${PDMUX_HOLDOUT_TEST_SKIP_RUN:-}" == 1 ]]; then
  rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"   # everything up to the runner, no server
else
  timeout -k 60 "$(( cap_min * 60 ))" python3 "${here}/ch_runner.py" "${args[@]}"
  rc=$?
fi
[[ ${rc} -eq 124 || ${rc} -eq 137 ]] && echo "{\"verdict\": \"HARDCAP_KILLED\", \"rc\": ${rc}}" > "${summary}/HARDCAP_KILLED.json"
[[ -f "${data}/runs/${name}/meta/clk.csv" ]] && { mkdir -p "${raw}/clk"; cp "${data}/runs/${name}/meta/clk.csv" "${raw}/clk/${name}.csv" 2>/dev/null || true; }
cp "${raw}/RUN_DONE.json" "${raw}/plan.json" "${summary}/" 2>/dev/null || true
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) && cp "${raw}/SHA256SUMS" "${summary}/RAW_SHA256SUMS"
# raw export: job_entry exports only ${RUN}/results; ${raw} is on the cluster volume, which vesslctl cannot download.
if [[ "${raw}" != "${summary}"/* && "${raw}" != "${summary}" ]]; then
  if mkdir -p "${summary}/raw" && cp -a "${raw}/." "${summary}/raw/" && (cd "${summary}/raw" && sha256sum --quiet -c SHA256SUMS) \
     && [[ "$(find "${raw}" -type f | wc -l)" == "$(find "${summary}/raw" -type f | wc -l)" ]]; then
    echo "raw exported to ${summary}/raw ($(find "${summary}/raw" -type f | wc -l) files, sha256 verified)" > "${summary}/RAW_EXPORT_OK"
  else
    echo "ABORT_RAW_EXPORT: could not export/verify ${raw} -> ${summary}/raw" >&2
    [[ "${rc}" -eq 0 ]] && rc=18
  fi
fi
echo "holdout ${name}: rc=${rc} raw=${raw}"
exit "${rc}"
