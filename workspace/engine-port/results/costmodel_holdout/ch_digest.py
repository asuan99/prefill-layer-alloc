#!/usr/bin/env python3
"""Harness digest of the D* r1 hold-out Job.  `make` runs once at the seal; `check` runs in ch_job.sh when
PDMUX_HOLDOUT_SEALED=1 and refuses (rc 13) on any differing byte.  Covered: this directory's ch_*.py and ch_job.sh, the
plan sha, and the sealed policy-harness digest FILE (whose own `check` ch_job.sh also runs, so the imported boot / loadgen /
verdict code is pinned by the policy harness's digest, not re-listed here)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
ENG = HERE.parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def covered():
    return sorted(HERE.glob("ch_*.py")) + [HERE / "ch_job.sh", HERE.parent / "cap_char" / "policy_harness" / "HARNESS_DIGEST.txt",
                                           HERE.parent / "cap_char" / "policy_harness" / "ENGINE_DIGEST.txt"]


def make():
    import ch_spec as C
    d = {"files": {str(p.relative_to(ENG)): sha(p) for p in covered()}, "plan_sha": C.P.sha(C.make_plan()),
         "predictions_sha256": C.PREDICTIONS_SHA256, "w1_lengths_sha256": C.W1_LENGTHS_SHA256}
    d["digest"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


def check(path):
    p = Path(path)
    if not p.exists():
        print("ABSENT digest file", file=sys.stderr)
        return 13
    want, got = json.loads(p.read_text()), make()
    bad = [k for k in sorted(set(want["files"]) | set(got["files"])) if want["files"].get(k) != got["files"].get(k)]
    bad += [k for k in ("plan_sha", "predictions_sha256", "w1_lengths_sha256") if want.get(k) != got[k]]
    for b in bad:
        print(f"DIFF {b}", file=sys.stderr)
    return 13 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "check"])
    ap.add_argument("--out")
    ap.add_argument("--file", default=str(HERE / "HARNESS_DIGEST.txt"))
    a = ap.parse_args()
    if a.cmd == "make":
        d = make()
        (Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n") if a.out else print(json.dumps(d, indent=1)))
    else:
        sys.exit(check(a.file))
