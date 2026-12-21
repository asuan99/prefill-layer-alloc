#!/bin/bash
# Job target of the layerchunk correctness GPU gate (collection side), PREREG_LCGATE rev1.3.  NOT SEALED YET: LCG_HARNESS_SHA256 is written by lcg_mkseal.sh once lcg_spec.seal_problems() is empty
# (a non-DRAFT PREREG, unchanged engine bytes).  Submitting needs the user's approval of each Job (launch.sh dry-run -> approval -> --submit); nothing here submits.
# One Job = 19 registered boots (rev1.2: no AR boot) + boot-level candidate retries, each boot a fresh server of tree U (unpatched) or tree A (layerchunk build), same node:
#
#   launch.sh --campaign layerchunk_gate --target workspace/engine-port/results/layerchunk_gate/lcg_job.sh --env PDMUX_LCG_SEALED=1
#
# G7a addendum Job (re-run of boots U1 + A1 only, PREREG_LCGATE_G7a_addendum_rev1_2026-12-21):  ... --env PDMUX_LCG_SEALED=1 --env PDMUX_LCG_PLAN=g7a   (PDMUX_LCG_PLAN absent = the 19-boot plan above; any other value = rc 16).
# Do NOT pass PDMUX_LAYERCHUNK_ENGINE / PDMUX_PREEMPT_ENGINE to the Job: tree U is the in-place tree job_entry.sh installs (ENGINE_DIGEST 8d8f6720...); tree A is built HERE into its own directory from the
# preserved pristine tree with install_runtime.sh + PDMUX_LAYERCHUNK_ENGINE=1 (ENGINE_DIGEST 8102d7cb..., sidecar .layerchunk_engine).  Both digests are read from lcg_spec (through lcg_runner.py get).
# Optional env (TEST_MODE / CPU only; REFUSED when sealed, rev1.3 R-4): PDMUX_LCG_RESUME_FROM=<raw dir of an earlier Job>  (boots with a verified DONE are carried over, only the rest is run; no automatic retry; FAIL evidence is never erased),
#               PDMUX_LCG_BOOTS=ID,ID,..  (RE-RUN ONLY, needs an existing PLAN.json or RESUME_FROM; a partial FIRST run could leave a boot out of the Job).
# rc: 0 ok, 2 setup, 13 harness digest / image / model / preflight, 16 config / unsealed / substrate / placeholders open / registered-value mismatch / test-mode run with a GPU visible,
#     17 a boot failed / was invalid / died, 18 raw verification, 19 runner abort (a scene errored), 20 engine digest / tree / sidecar, 143 terminated from outside.
# No Job time limit (the PREREG time is a prediction).  Nothing here prints the environment.  Paths are lexical (results/ is a symlink to the volume in the Job).  No analysis here.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
eng="$(dirname "$(dirname "${here}")")"
project="$(dirname "$(dirname "${eng}")")"
name="${PDMUX_JOB_NAME:-local-$(date -u +%Y%m%d%H%M%S)}"
data="${PDMUX_DATA:-/data}"
py="${PDMUX_LCG_PY:-/opt/sg312-venv/bin/python}"
summary="${PDMUX_LCG_SUMMARY:-${here}/lcg_runs/${name}}"
raw="${summary}/raw"
cache="${PDMUX_LCG_CACHE:-${data}/runs/${name}/lcg_cache}"
trees="${PDMUX_LCG_TREES:-${data}/runs/${name}/lcg_trees}"
runtime="${SGLANG_ENGINE_DEV:-${PDMUX_ROOT:-/opt/pdmux}/sglang_engine_dev/python}"     # tree U (job_entry.sh install_runtime.sh, no layerchunk build)
tree_a="${trees}/A/python"
sidecar_u="${data}/runs/${name}/meta/runtime_source_manifest.sha256.layerchunk_engine"   # must NOT exist
sidecar_a="${trees}/A/meta/runtime_source_manifest.sha256.layerchunk_engine"
plan_variant="${PDMUX_LCG_PLAN:-}"   # G7a addendum: unset / empty = the original 19-boot plan, g7a = boots U1 + A1 only (PREREG_LCGATE_G7a_addendum_rev1)
resume_from="${PDMUX_LCG_RESUME_FROM:-}"
boots_sel="${PDMUX_LCG_BOOTS:-}"

if [[ "${PDMUX_LCG_SEALED:-}" != 1 && "${PDMUX_LCG_TEST_MODE:-}" != 1 ]]; then echo "ABORT_UNSEALED: layerchunk gate harness not sealed" >&2; exit 16; fi
if [[ "${PDMUX_LCG_SEALED:-}" == 1 && "${PDMUX_LCG_TEST_MODE:-}" == 1 ]]; then echo "ABORT_CONFIG: SEALED and TEST_MODE are exclusive" >&2; exit 16; fi
# rev1.3 R-4 (F4, disclosure #18): the gate labels come from the boots of ONE Job on ONE node; a sealed Job takes no carried-over boots and no boot subset.
if [[ "${PDMUX_LCG_SEALED:-}" == 1 && ( -n "${resume_from}" || -n "${boots_sel}" ) ]]; then echo "ABORT_CONFIG: PDMUX_LCG_RESUME_FROM / PDMUX_LCG_BOOTS are refused in a sealed Job (rev1.3 disclosure #18)" >&2; exit 16; fi
if [[ -n "${plan_variant}" && "${plan_variant}" != "g7a" ]]; then echo "ABORT_CONFIG: PDMUX_LCG_PLAN=${plan_variant} is not a registered plan variant (empty or g7a)" >&2; exit 16; fi
mkdir -p "${raw}" "${cache}" || { echo "ERROR: cannot create ${raw} / ${cache}" >&2; exit 2; }
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="$(dirname "${py}"):${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ "${PDMUX_LCG_SEALED:-}" == 1 ]]; then
  (cd "${eng}" && sha256sum --quiet -c results/layerchunk_gate/LCG_HARNESS_SHA256) > "${summary}/harness_check.txt" 2>&1 \
    || { echo "ABORT_HARNESS_DIGEST: sealed layerchunk gate harness bytes differ or LCG_HARNESS_SHA256 missing (harness_check.txt)" >&2; exit 13; }
  python3 "${here}/lcg_runner.py" seal-check --plan-variant "${plan_variant}" > "${summary}/seal_check.json" 2>&1 \
    || { echo "ABORT_PLACEHOLDERS: open placeholders in lcg_spec.py (seal_check.json)" >&2; exit 16; }
  sha256sum "${eng}/results/layerchunk_gate/LCG_HARNESS_SHA256" | cut -d' ' -f1 > "${raw}/harness_seal_sha256.txt"   # a resume compares it with the origin's
fi

clk_pid=""
stop_clk() { [[ -n "${clk_pid}" ]] && kill "${clk_pid}" 2>/dev/null; clk_pid=""; }
trap stop_clk EXIT

run_runner() {   # one place for the real and the CPU-test path: the runner's return code is the Job's return code
  local args=(run --plan-variant "${plan_variant}" --out "${raw}" --py "${py}" --cache-root "${cache}/servers" --tree-u "${runtime}" --tree-a "${tree_a}" --snapshot "${snap}")
  [[ -n "${resume_from}" ]] && args+=(--resume-from "${resume_from}")
  [[ -n "${boots_sel}" ]] && args+=(--boots "${boots_sel}")
  python3 "${here}/lcg_runner.py" "${args[@]}"
  rc=$?
}
rc=0
snap="$(python3 "${here}/lcg_runner.py" get snapshot --hf-home "${HF_HOME:-${data}/hf}" 2>/dev/null || true)"
if [[ "${PDMUX_LCG_TEST_MODE:-}" != 1 ]]; then
  ngpu="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
  echo "gpu_count=${ngpu}" > "${summary}/preflight.txt"
  # substrate: GPU identity / driver / host, power + clock + throttle state (VESSL cannot lock clocks: recorded, never set), 1 s clock / throttle trace for the whole Job
  nvidia-smi -L > "${raw}/substrate_gpu_list.txt" 2>&1 || true
  nvidia-smi --query-gpu=uuid,name,driver_version,power.limit,power.max_limit,clocks.max.sm --format=csv > "${raw}/substrate_gpu.csv" 2>&1 || true
  hostname > "${raw}/substrate_host.txt" 2>&1 || true
  nvidia-smi -q -d POWER,CLOCK,PERFORMANCE > "${summary}/nvidia_smi_q.txt" 2>&1 || true
  [[ "${ngpu}" == 1 ]] || { echo "ABORT_SUBSTRATE: ${ngpu} GPUs visible, the gate Job needs exactly 1" >&2; exit 16; }
  "${py}" -c "import sglang, sgl_kernel" > "${summary}/image_preflight.txt" 2>&1 || { echo "ABORT_IMAGE: sglang / sgl_kernel not importable" >&2; exit 13; }
  [[ -f "${snap}/config.json" ]] || { echo "ABORT_MODEL: Nano snapshot ${snap} missing" >&2; exit 13; }
  python3 "${here}/lcg_runner.py" preflight --snapshot "${snap}" --plan-variant "${plan_variant}" > "${summary}/preflight_check.json" 2>&1 \
    || { echo "ABORT_PREFLIGHT: model pattern / tokenizer special ids / prompt registry (preflight_check.json)" >&2; exit 13; }
  pst="$(dirname "$(dirname "${runtime}")")/sglang_pristine"
  grep -qx 'status=OK' "${pst}/PRESERVE_STATUS" 2>/dev/null || { echo "ABORT_PRISTINE: ${pst}/PRESERVE_STATUS missing or not OK (tree A is built from the preserved pristine tree)" >&2; exit 13; }
  digest_u="$(python3 "${here}/lcg_runner.py" get digest_u)"; digest_a="$(python3 "${here}/lcg_runner.py" get digest_a)"
  [[ "${digest_u}" =~ ^[0-9a-f]{64}$ && "${digest_a}" =~ ^[0-9a-f]{64}$ ]] || { echo "ABORT_PLACEHOLDERS: lcg_spec digests are not sha256" >&2; exit 16; }
  # ---- tree U: the in-place tree, NO layerchunk (digest + no sidecar + no module)
  python3 -I "${eng}/scripts/bootstrap/engine_digest.py" check --runtime "${runtime}" --sealed "${digest_u}" --out "${raw}/ENGINE_DIGEST_CHECK_U.json" \
    > "${raw}/engine_digest_U.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: tree U ${runtime} != ${digest_u:0:8}... (was PDMUX_LAYERCHUNK_ENGINE passed to the Job?)" >&2; exit 20; }
  python3 "${here}/lcg_runner.py" check-sidecar U "${sidecar_u}" > "${raw}/sidecar_check_U.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: tree U carries a layerchunk sidecar: $(head -c 200 "${raw}/sidecar_check_U.txt")" >&2; exit 20; }
  # ---- tree A: copy of the preserved pristine tree + install_runtime.sh with PDMUX_LAYERCHUNK_ENGINE=1 (no preempt build)
  mkdir -p "${trees}/A/meta" || exit 2
  rm -rf "${tree_a}"
  cp -a "${pst}/python" "${tree_a}" || { echo "ABORT_TREE_BUILD: cannot copy the pristine tree" >&2; exit 20; }
  env -u PDMUX_PREEMPT_ENGINE SGLANG_ENGINE_DEV="${tree_a}" PDMUX_LAYERCHUNK_ENGINE=1 PDMUX_PROJECT_ROOT="${project}" PDMUX_SYNC_LOCK="${trees}/A/.pdmux_sync.lock" \
    bash "${eng}/scripts/vessl/install_runtime.sh" "${trees}/A/meta/runtime_source_manifest.sha256" > "${raw}/install_tree_A.log" 2>&1 \
    || { echo "ABORT_TREE_BUILD: install_runtime.sh for tree A failed: $(tail -3 "${raw}/install_tree_A.log" | head -c 300)" >&2; exit 20; }
  python3 -I "${eng}/scripts/bootstrap/engine_digest.py" check --runtime "${tree_a}" --sealed "${digest_a}" --out "${raw}/ENGINE_DIGEST_CHECK_A.json" \
    > "${raw}/engine_digest_A.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: tree A != ${digest_a:0:8}..." >&2; exit 20; }
  python3 "${here}/lcg_runner.py" check-sidecar A "${sidecar_a}" > "${raw}/sidecar_check_A.txt" 2>&1 || { echo "ABORT_ENGINE_DIGEST: tree A sidecar: $(head -c 200 "${raw}/sidecar_check_A.txt")" >&2; exit 20; }
  cmp -s "${eng}/src/multiplex/layerchunk.py" "${tree_a}/sglang/srt/multiplex/layerchunk.py" || { echo "ABORT_ENGINE_DIGEST: installed layerchunk.py differs from the commit's" >&2; exit 20; }
  python3 "${here}/lcg_runner.py" tree-check --py "${py}" --tree-u "${runtime}" --tree-a "${tree_a}" > "${raw}/tree_check.json" 2>&1 \
    || { echo "ABORT_ENGINE_DIGEST: import resolution / layerchunk module presence (tree_check.json)" >&2; exit 20; }
  printf '{"U": "%s", "A": "%s"}\n' "${digest_u}" "${digest_a}" > "${raw}/tree_digests.json"
  cp "${sidecar_a}" "${raw}/sidecar_A.txt" 2>/dev/null || true
  nvidia-smi --query-gpu=timestamp,uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active,utilization.gpu --format=csv,noheader -l 1 > "${raw}/clk.csv" 2>/dev/null &
  clk_pid=$!
  run_runner
  stop_clk
else
  if [[ "${PDMUX_LCG_TEST_RUN:-}" == 1 && "$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')" -gt 0 ]]; then echo "ABORT_TEST_GPU: TEST_MODE + TEST_RUN with a GPU visible (a CPU test must not touch a measurement GPU)" >&2; exit 16; fi
  if [[ "${PDMUX_LCG_TEST_SKIP_RUN:-}" == 1 ]]; then rc=0; echo "runner skipped (layout test)" > "${raw}/RUN_SKIPPED_TEST"
  elif [[ "${PDMUX_LCG_TEST_RUN:-}" == 1 ]]; then   # CPU test of the return-code handling with a stub runner next to this script
    run_runner
  fi
fi
mkdir -p "${raw}/summary"   # the Job's own summary files (harness_check, seal_check, preflight*, nvidia_smi_q, image_preflight) are part of the raw tree, hence of SHA256SUMS
for f in "${summary}"/*; do [[ -f "${f}" ]] && cp "${f}" "${raw}/summary/"; done
(cd "${raw}" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS) \
  && (cd "${raw}" && sha256sum --quiet -c SHA256SUMS) || { echo "ABORT_RAW_VERIFY: sha256 of ${raw} failed" >&2; [[ "${rc}" -eq 0 ]] && rc=18; }
echo "layerchunk_gate ${name}: rc=${rc} raw=${raw}"
exit "${rc}"
