#!/bin/bash
# Writes LCG_HARNESS_SHA256 (the sealed byte list of the layerchunk correctness GPU gate Job, PREREG_LCGATE rev1.1).
# List = lcg_spec.LCG_SEAL_FILES + the one PREREG matching lcg_spec.LCG_SEAL_PREREG_GLOB, paths relative to workspace/engine-port (the sha256sum -c directory of lcg_job.sh).
# Excluded: LCG_HARNESS_SHA256 itself, this script, lcg_analyze.py (written after the seal; sealed separately), lcg_runs/.
# Refuses while lcg_spec.seal_problems() is non-empty (open G8 decision, PREREG still a DRAFT, drifted engine files).  Commit the result BEFORE submitting; any later byte change of a listed file needs a new seal.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
PYTHONDONTWRITEBYTECODE=1 python3 -I - <<'PY' || exit 2
import sys, glob
sys.path.insert(0, "results/layerchunk_gate")
import lcg_spec as S
p = S.seal_problems()
if p:
    sys.exit("ERROR: open placeholders: %s" % p)
pre = sorted(glob.glob(S.LCG_SEAL_PREREG_GLOB))
if len(pre) != 1:
    sys.exit("ERROR: %d files match %s (need exactly one)" % (len(pre), S.LCG_SEAL_PREREG_GLOB))
import os
open("results/layerchunk_gate/.lcg_seal_list", "w").write("\n".join(list(S.LCG_SEAL_FILES) + [os.path.relpath(pre[0])]) + "\n")
PY
xargs -a results/layerchunk_gate/.lcg_seal_list -d '\n' sha256sum > results/layerchunk_gate/LCG_HARNESS_SHA256 || { rm -f results/layerchunk_gate/.lcg_seal_list; exit 2; }
rm -f results/layerchunk_gate/.lcg_seal_list
sha256sum --quiet -c results/layerchunk_gate/LCG_HARNESS_SHA256 && wc -l < results/layerchunk_gate/LCG_HARNESS_SHA256
