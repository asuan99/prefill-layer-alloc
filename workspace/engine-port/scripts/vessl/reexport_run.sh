#!/bin/bash
# reexport_run.sh -- re-export an EARLIER Job's run directory from the cluster volume to the object volume (2026-11-17).
#
# WHY: pdmux-motivation-cap-de09fbe-20261117103455 finished rc 0 but its object-volume export lacked 19 files: the outer
# SHA256SUMS plus 18 others (1 measurement file, raw/boots/capfb-r2_r2_nano_cap256/cells.jsonl; DONE was there), so fetch.sh refused it.  The originals live in ${DATA}/runs/<job> on the cluster volume, which
# cannot be listed from outside.  This target repeats job_entry.sh's export step for that run: same file selection (meta, logs,
# result files newer than start.marker, no .triton_cache), copies what is missing or differs, and writes SHA256SUMS computed
# from the SOURCE (cluster volume) bytes.  It measures nothing and needs no GPU:
#   launch.sh --spec resourcespec-a100cpu --campaign reexport --target workspace/engine-port/scripts/vessl/reexport_run.sh \
#             --env PDMUX_REEXPORT_JOB=<earlier job name>
# The earlier Job's DONE is kept as is (written only if absent, from meta/exit_code).  Exit: 0 ok, 2 usage, 3 source run
# directory missing, 5 read-back from the object volume still differs after the copy.
set -uo pipefail
old="${PDMUX_REEXPORT_JOB:?name of the Job to re-export}"
DATA="${PDMUX_DATA:-/data}"; IO="${PDMUX_IO:-/io}"
src="${DATA}/runs/${old}"; dst="${IO}/results/${old}"
rep="${PDMUX_PROJECT_ROOT:?run through job_entry.sh}/workspace/engine-port/results/reexport/${PDMUX_JOB_NAME:?}"
mkdir -p "${rep}"
[[ "${old}" != "${PDMUX_JOB_NAME}" ]] || { echo "ERROR: PDMUX_REEXPORT_JOB is this Job" >&2; exit 2; }
[[ -d "${src}/meta" && -f "${src}/meta/start.marker" ]] || { echo "SOURCE_MISSING: ${src}" | tee "${rep}/report.txt" >&2; exit 3; }

stage="$(mktemp -d)"; trap 'rm -rf "${stage}"' EXIT
# file list in the export layout (relative to ${dst}) -> source path, same selection as job_entry.sh finish()
list="${stage}/list.tsv"; : > "${list}"
for d in meta logs; do
  [[ -d "${src}/${d}" ]] && (cd "${src}/${d}" && find . -type f -print0) | while IFS= read -r -d '' f; do
    printf '%s\t%s\n' "${d}/${f#./}" "${src}/${d}/${f#./}" >> "${list}"; done
done
if [[ -d "${src}/results" ]]; then
  (cd "${src}/results" && find . -type f -newer "${src}/meta/start.marker" ! -path '*/.triton_cache/*' -print0) \
    | while IFS= read -r -d '' f; do printf '%s\t%s\n' "results/${f#./}" "${src}/results/${f#./}" >> "${list}"; done
fi
sort -o "${list}" "${list}"

n=0 missing=0 differ=0 copied_fail=0
: > "${rep}/copied.txt"; : > "${stage}/SHA256SUMS"
while IFS=$'\t' read -r rel s; do
  n=$((n + 1))
  h="$(sha256sum "${s}" | cut -d' ' -f1)"
  printf '%s  ./%s\n' "${h}" "${rel}" >> "${stage}/SHA256SUMS"
  t="${dst}/${rel}"
  if [[ ! -f "${t}" ]]; then missing=$((missing + 1)); why=MISSING
  elif [[ "$(sha256sum "${t}" | cut -d' ' -f1)" != "${h}" ]]; then differ=$((differ + 1)); why=DIFFER
  else continue; fi
  mkdir -p "$(dirname "${t}")"
  ok=0
  for _ in 1 2 3; do cp -p "${s}" "${t}" && [[ "$(sha256sum "${t}" | cut -d' ' -f1)" == "${h}" ]] && { ok=1; break; }; sleep 2; done
  [[ "${ok}" == 1 ]] || copied_fail=$((copied_fail + 1))
  printf '%s\t%s\tok=%s\n' "${why}" "${rel}" "${ok}" >> "${rep}/copied.txt"
done < "${list}"

LC_ALL=C sort -k2 -o "${stage}/SHA256SUMS" "${stage}/SHA256SUMS"
cp "${stage}/SHA256SUMS" "${dst}/SHA256SUMS"
[[ -f "${dst}/DONE" ]] || echo "exit_code=$(cat "${src}/meta/exit_code" 2>/dev/null || echo unknown) reexport $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${dst}/DONE"
sync; sleep 5
(cd "${dst}" && sha256sum --quiet -c SHA256SUMS) > "${rep}/readback.txt" 2>&1; rb=$?
{ echo "job=${old}"; echo "source=${src}"; echo "dest=${dst}"
  echo "files=${n} missing_before=${missing} differ_before=${differ} copy_failed=${copied_fail} readback_rc=${rb}"
  echo "done=$(cat "${dst}/DONE")"; echo "sha256sums_sha256=$(sha256sum "${dst}/SHA256SUMS" | cut -d' ' -f1)"; } | tee "${rep}/report.txt"
cat "${rep}/copied.txt"
[[ "${rb}" == 0 && "${copied_fail}" == 0 ]] || exit 5
exit 0
