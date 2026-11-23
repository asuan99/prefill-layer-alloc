#!/usr/bin/env python3
"""Probe 3 driver (2026-11-23) -- REFERENCE ONLY, NOT A MEASUREMENT.  Runs on the pdmux-disagg Workspace (A100 x2), PREREG rev1 sec 16 plan, v7 harness code as it is.
One Nano boot through xl_runner.run_boot_attempt (the harness's own boot/step/emit path) with a program written here:
  conn_warm x N_CONN_WARM, bg_warm, len_warm 4k/32k, shape_warm, S_cell (4096, n=16, reps=2), R_phase b in {8,16} (order random, seeded by the argv tag), blocks L in {4k,32k} x K=5 (order random).
usage: probe3_driver.py <path nvlink|tcp> <tag> <outdir> [--seed N]
"""
import argparse, json, random, sys, time
from pathlib import Path
sys.path.insert(0, "/root/eng/engine-port/results/xfer_load")
import xl_spec as L          # noqa: E402
import xl_runner as R        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("tag"); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = random.Random(f"probe3:{a.seed}")
prog = [{"kind": "conn_warm", "k": i} for i in range(L.N_CONN_WARM)] + [{"kind": "bg_warm"}]
prog += [{"kind": "len_warm", "L": x} for x in L.WARM_LENGTHS] + [{"kind": "shape_warm", "L": L.SHAPE_WARM[0], "n": L.SHAPE_WARM[1]}]
prog.append({"kind": "S_cell", "L": 4096, "n": 1, "reps": 3})   # NOT in sec 16: 3 solo requests so the same-boot P1 (denominator of the ratio) exists; ~3 s
prog.append({"kind": "S_cell", "L": 4096, "n": 16, "reps": 2})
for b in rng.sample([8, 16], 2):
    prog.append({"kind": "R_phase", "b": b, "blocks": [{"L": x, "K": L.K_EVENTS} for x in rng.sample(list(L.R_LENGTHS), 2)]})
boot = {"boot_id": f"PROBE3_{a.tag}", "block": 0, "model": "nano", "path": a.path, "mode": "disagg", "section_first": "S", "program": prog}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "program.json").write_text(json.dumps({"program": prog, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
ctx = R.make_ctx("/opt/sg312-venv/bin/python", "", f"/root/cache/{a.tag}", engine_tree=False)
r = R.run_boot_attempt(ctx, boot, out / "boot", 0)
print("RESULT", json.dumps({k: r[k] for k in ("status", "reason", "n_done", "void_steps")}, default=str))
