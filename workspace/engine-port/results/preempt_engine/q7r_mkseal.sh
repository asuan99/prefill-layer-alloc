#!/bin/bash
# Writes Q7R_HARNESS_SHA256 (the sealed byte list of the Q7 redesign Job, PREREG_Q7_REDESIGN).  NOT run before the user's seal go-ahead.
# List = q7r_spec.Q7R_SEAL_FILES + the one PREREG matching q7r_spec.Q7R_SEAL_PREREG_GLOB, paths relative to workspace/engine-port (the sha256sum -c directory of q7r_job.sh).
# Excluded: Q7R_HARNESS_SHA256 itself, this script.  Refuses while q7r_spec.seal_problems() is non-empty.  Commit the result BEFORE submitting; any later byte change of a listed file needs a new seal.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
PYTHONDONTWRITEBYTECODE=1 python3 -I - <<'PY' || exit 2
import sys, glob
sys.path.insert(0, "results/preempt_engine")
import q7r_spec as Q
p = Q.seal_problems()
if p:
    sys.exit("ERROR: open placeholders: %s" % p)
pre = sorted(glob.glob(Q.Q7R_SEAL_PREREG_GLOB))
if len(pre) != 1:
    sys.exit("ERROR: %d files match %s (need exactly one)" % (len(pre), Q.Q7R_SEAL_PREREG_GLOB))
open("results/preempt_engine/.q7r_seal_list", "w").write("\n".join(list(Q.Q7R_SEAL_FILES) + pre) + "\n")
PY
xargs -a results/preempt_engine/.q7r_seal_list -d '\n' sha256sum > results/preempt_engine/Q7R_HARNESS_SHA256 || { rm -f results/preempt_engine/.q7r_seal_list; exit 2; }
rm -f results/preempt_engine/.q7r_seal_list
sha256sum --quiet -c results/preempt_engine/Q7R_HARNESS_SHA256 && wc -l < results/preempt_engine/Q7R_HARNESS_SHA256
