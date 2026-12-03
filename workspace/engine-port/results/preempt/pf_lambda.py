#!/usr/bin/env python3
"""lambda_sat hand-over from the ladder Job (Job 2) to the frequency Job (Job 3)  (PREREG rev1 sec 6; audit r1 M2, 2026-12-03).  CPU only.

  pf_lambda.py resolve --job <job-2-name> --dir <Job 2 export dir> --out PROVENANCE.json   -> prints lambda_sat (req/s) on stdout

There is NO free-number surface: Job 3 names the Job 2 (PDMUX_PREEMPT_LADDER_FROM=<name>) and reads that Job's exported directory on the object volume
(`${PDMUX_IO:-/io}/results/<name>/`, the layout job_entry.sh writes: DONE, SHA256SUMS, results/preempt_runs/<name>/raw/LADDER_RESULT.json).  The value is accepted only when
  * DONE exists and says exit_code=0,
  * SHA256SUMS lists the LADDER_RESULT.json and its sha256 matches the bytes read,
  * the file says status OK, its job_name equals the named Job, `grid` equals the registered ladder, lambda_sat is an element of pf_spec.ladder_rates(),
  * the rung of lambda_sat is the first saturated rung (every rung before it unsaturated).
The provenance (job name, sha256, value, the Job 2 no-load TTFT table) is written to --out and embedded into LAMBDA_SAT_GIVEN.json by the runner.
Any failure -> rc 2 and a reason on stderr; the Job refuses (ABORT_LAMBDA, rc 16).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import pf_spec as S  # noqa: E402
import pf_rules as R  # noqa: E402


class LambdaRefused(RuntimeError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sums(d: Path) -> dict:
    f = d / "SHA256SUMS"
    if not f.exists():
        raise LambdaRefused(f"{f} absent (the Job 2 export is not complete)")
    out = {}
    for ln in f.read_text().splitlines():
        if ln.strip():
            h, _, rel = ln.strip().partition("  ")
            out[rel[2:] if rel.startswith("./") else rel] = h
    return out


def resolve(job: str, d) -> dict:
    d = Path(d)
    done = d / "DONE"
    if not done.exists():
        raise LambdaRefused(f"{done} absent (Job {job} has not finished or was not exported)")
    if not done.read_text().startswith("exit_code=0"):
        raise LambdaRefused(f"{done} says {done.read_text().strip()!r}, not exit_code=0")
    rel = f"results/preempt_runs/{job}/raw/LADDER_RESULT.json"
    f = d / rel
    if not f.is_file():
        raise LambdaRefused(f"{f} absent")
    sums = _sums(d)
    h = _sha(f)
    if sums.get(rel) != h:
        raise LambdaRefused(f"sha256 of {rel} ({h}) is not the one SHA256SUMS lists ({sums.get(rel)})")
    lr = json.loads(f.read_text())
    if lr.get("status") != "OK":
        raise LambdaRefused(f"LADDER_RESULT status {lr.get('status')!r} != OK")
    if lr.get("job_name") != job:
        raise LambdaRefused(f"LADDER_RESULT job_name {lr.get('job_name')!r} != {job!r}")
    if [round(x, 4) for x in lr.get("grid", [])] != [round(x, 4) for x in S.ladder_rates()]:
        raise LambdaRefused("LADDER_RESULT grid differs from the registered ladder")
    lam = lr.get("lambda_sat")
    if not S.lambda_in_grid(lam):
        raise LambdaRefused(f"lambda_sat {lam!r} is not an element of the registered ladder")
    rungs = lr.get("rungs") or []
    k = lr.get("rung")
    if k is None or k < 1 or k >= len(rungs) or abs(rungs[k]["rate"] - lam) > 1e-9 or not rungs[k]["saturation"]["saturated"] \
            or any(r["saturation"]["saturated"] or r["saturation"]["status"] != "OK" for r in rungs[:k]):
        raise LambdaRefused("the rung of lambda_sat is not the first saturated rung of an unsaturated, fully observed ladder")
    idle = {}
    for ip in sorted((d / f"results/preempt_runs/{job}/raw/boots").glob("PF_ladder.attempt*/idle.json")):
        try:
            for L, v in json.loads(ip.read_text()).items():
                if v.get("ttft_s"):
                    idle[str(L)] = R.median(v["ttft_s"])
        except (OSError, ValueError):
            pass
    return {"status": "OK", "job_name": job, "lambda_sat": float(lam), "sha256": h, "ladder_result": rel, "done": done.read_text().strip(), "idle_ttft_s": idle}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("resolve")
    p.add_argument("--job", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        d = resolve(a.job, a.dir)
    except (LambdaRefused, OSError, ValueError, KeyError) as e:
        print(f"ABORT_LAMBDA: {e}", file=sys.stderr)
        return 2
    d["ladder_dir"] = a.dir                                                   # audit r2 MINOR: provenance of the directory actually read
    d["ladder_dir_override"] = os.environ.get("PDMUX_PREEMPT_LADDER_DIR")
    Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(repr(d["lambda_sat"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
