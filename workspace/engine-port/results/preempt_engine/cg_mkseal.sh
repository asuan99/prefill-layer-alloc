#!/bin/bash
# Writes CG_HARNESS_SHA256 (the sealed byte list of the cost-formula-protection GPU gate Job, PREREG_COSTGATE_GATE rev1.1).
# List = cg_spec.CG_SEAL_FILES + the one PREREG matching cg_spec.CG_SEAL_PREREG_GLOB, paths relative to workspace/engine-port (the sha256sum -c directory of cg_job.sh).
# Excluded: CG_HARNESS_SHA256 itself, this script, the git-ignored Job-3 idle.json inputs (their sha256 goes into the Q10 output), the trace (checked by TRACE_SHA256).
# Refuses while cg_spec.seal_problems() is non-empty.  Commit the result BEFORE submitting; any later byte change of a listed file needs a new seal.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
PYTHONDONTWRITEBYTECODE=1 python3 -I - <<'PY' || exit 2
import sys, glob
sys.path.insert(0, "results/preempt_engine")
import cg_spec as S
p = S.seal_problems()
if p:
    sys.exit("ERROR: open placeholders: %s" % p)
pre = sorted(glob.glob(S.CG_SEAL_PREREG_GLOB))
if len(pre) != 1:
    sys.exit("ERROR: %d files match %s (need exactly one)" % (len(pre), S.CG_SEAL_PREREG_GLOB))
open("results/preempt_engine/.cg_seal_list", "w").write("\n".join(list(S.CG_SEAL_FILES) + pre) + "\n")
PY
xargs -a results/preempt_engine/.cg_seal_list -d '\n' sha256sum > results/preempt_engine/CG_HARNESS_SHA256 || { rm -f results/preempt_engine/.cg_seal_list; exit 2; }
rm -f results/preempt_engine/.cg_seal_list
sha256sum --quiet -c results/preempt_engine/CG_HARNESS_SHA256 && wc -l < results/preempt_engine/CG_HARNESS_SHA256
