#!/usr/bin/env python3
"""Harness digest of the preemption Job.  `make` runs once at the seal; `check` runs in pf_job.sh when PDMUX_PREEMPT_SEALED=1 and refuses (rc 13) on any differing byte.
Covered: this directory's pf_*.py and pf_job.sh, the imported xfer_time harness (xt_*.py; byte-identical to its own seal), the plan sha, analytic_terms.py, engine_tree.py,
make_variant.py, the image recipe of the py3.12 runtime image and vessl.sg312.env."""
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
    xt = HERE.parent / "xfer_time"
    return (sorted(HERE.glob("pf_*.py")) + [HERE / "pf_job.sh"] + sorted(xt.glob("xt_*.py")) +
            [ENG / "scripts" / "costmodel" / "analytic_terms.py", ENG / "scripts" / "vessl" / "engine_tree.py", ENG / "scripts" / "compo" / "make_variant.py",
             ENG / "env" / "docker" / "Dockerfile.sglang-py312-runtime", ENG / "scripts" / "vessl" / "vessl.sg312.env"])


def make():
    import pf_spec as S
    d = {"files": {str(p.relative_to(ENG)): sha(p) for p in covered()}, "plan_sha": S.sha(S.make_plan())}
    d["digest"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


def check(path):
    p = Path(path)
    if not p.exists():
        print("ABSENT digest file", file=sys.stderr)
        return 13
    want, got = json.loads(p.read_text()), make()
    bad = [k for k in sorted(set(want["files"]) | set(got["files"])) if want["files"].get(k) != got["files"].get(k)]
    bad += [k for k in ("plan_sha",) if want.get(k) != got[k]]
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
