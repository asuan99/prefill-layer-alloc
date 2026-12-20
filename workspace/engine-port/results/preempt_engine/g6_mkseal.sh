#!/bin/bash
# Writes G6_HARNESS_SHA256 (the sealed byte list of the G6 serving comparison Jobs (all 8 share it), PREREG_G6_SERVE).  NOT run before the user's seal go-ahead.
# List = g6_spec.G6_SEAL_FILES + the one PREREG matching g6_spec.G6_SEAL_PREREG_GLOB, paths relative to workspace/engine-port (the sha256sum -c directory of g6_job.sh).
# Excluded: G6_HARNESS_SHA256 itself, this script.  Refuses while g6_spec.seal_problems() is non-empty.  Commit the result BEFORE submitting; any later byte change of a listed file needs a new seal.
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2
PYTHONDONTWRITEBYTECODE=1 python3 -I - <<'PY' || exit 2
import sys, glob
sys.path.insert(0, "results/preempt_engine")
import g6_spec as Q
p = Q.seal_problems()
if p:
    sys.exit("ERROR: open placeholders: %s" % p)
pre = sorted(glob.glob(Q.G6_SEAL_PREREG_GLOB))
if len(pre) != 1:
    sys.exit("ERROR: %d files match %s (need exactly one)" % (len(pre), Q.G6_SEAL_PREREG_GLOB))
open("results/preempt_engine/.g6_seal_list", "w").write("\n".join(list(Q.G6_SEAL_FILES) + pre) + "\n")
PY
xargs -a results/preempt_engine/.g6_seal_list -d '\n' sha256sum > results/preempt_engine/G6_HARNESS_SHA256 || { rm -f results/preempt_engine/.g6_seal_list; exit 2; }
rm -f results/preempt_engine/.g6_seal_list
sha256sum --quiet -c results/preempt_engine/G6_HARNESS_SHA256 && wc -l < results/preempt_engine/G6_HARNESS_SHA256
