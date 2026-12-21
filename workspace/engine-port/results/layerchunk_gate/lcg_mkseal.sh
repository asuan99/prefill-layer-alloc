#!/bin/bash
# Writes LCG_HARNESS_SHA256 (the sealed byte list of the layerchunk correctness GPU gate Job, PREREG_LCGATE rev1.3).
# List = lcg_spec.LCG_SEAL_FILES + the one PREREG matching lcg_spec.LCG_SEAL_PREREG_GLOB + the one G7a addendum PREREG matching lcg_spec.LCG_SEAL_PREREG_GLOB_G7A, paths relative to workspace/engine-port (the sha256sum -c directory of lcg_job.sh).
# Excluded: LCG_HARNESS_SHA256 itself, this script, lcg_analyze.py (written after the seal; sealed separately), lcg_runs/.
# Refuses while lcg_spec.seal_problems() is non-empty (PREREG still a DRAFT or not unique, drifted engine files).  Commit the result BEFORE submitting; any later byte change of a listed file needs a new seal.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
PYTHONDONTWRITEBYTECODE=1 python3 -I - <<'PY' || exit 2
import sys, glob
sys.path.insert(0, "results/layerchunk_gate")
import lcg_spec as S
p = S.seal_problems() + S.seal_problems("g7a")
if p:
    sys.exit("ERROR: open placeholders: %s" % p)
import os
pres = []
for g in (S.LCG_SEAL_PREREG_GLOB, S.LCG_SEAL_PREREG_GLOB_G7A):
    pre = sorted(glob.glob(g))
    if len(pre) != 1:
        sys.exit("ERROR: %d files match %s (need exactly one)" % (len(pre), g))
    pres.append(os.path.relpath(pre[0]))
open("results/layerchunk_gate/.lcg_seal_list", "w").write("\n".join(list(S.LCG_SEAL_FILES) + pres) + "\n")
PY
xargs -a results/layerchunk_gate/.lcg_seal_list -d '\n' sha256sum > results/layerchunk_gate/LCG_HARNESS_SHA256 || { rm -f results/layerchunk_gate/.lcg_seal_list; exit 2; }
rm -f results/layerchunk_gate/.lcg_seal_list
sha256sum --quiet -c results/layerchunk_gate/LCG_HARNESS_SHA256 && wc -l < results/layerchunk_gate/LCG_HARNESS_SHA256
