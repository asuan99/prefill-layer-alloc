#!/usr/bin/env python3
"""Cut the CPU-test fixture tests/fixtures/xfer_load_probe/a31nv1 from probe-2 raw data (REFERENCE DATA, not a measurement): 3 n=1 reps + 1 4k x 16 rep (S_rep, phase meas),
their prefill / decode Req Time Stats lines (by bootstrap_room), the boot-facts line (max_prefill_tokens).  usage: make_fixture_a31nv.py RAWBOOT OUTDIR"""
import json, re, sys
from pathlib import Path
raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ev = [json.loads(x) for x in (raw / "events.jsonl").read_text().splitlines()]
s = [e for e in ev if e.get("kind") == "S_rep" and e.get("phase") == "meas" and e["L"] == 4096]
pick = [e for e in s if e["n"] == 1][:3] + [e for e in s if e["n"] == 16][:1]
rooms = {str(q["room"]) for e in pick for q in e["requests"]}
keep = []
for e in pick:
    e = dict(e)
    e["requests"] = [{k: v for k, v in q.items() if k in ("i", "room", "seq", "prefill_resp_s", "t_send_ns", "error")} for q in e["requests"]]
    keep.append(e)
(out / "events.jsonl").write_text("".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in keep))
for name in ("prefill", "decode"):
    lines = (raw / f"{name}.log").read_text(errors="replace").splitlines()
    sel = [l for l in lines if name == "prefill" and "max_prefill_tokens=" in l and "max_total_num_tokens" in l]
    sel += [l for l in lines if "Req Time Stats(" in l and re.search(r"bootstrap_room=(\d+)", l) and re.search(r"bootstrap_room=(\d+)", l).group(1) in rooms]
    (out / f"{name}.log").write_text("\n".join(sel) + "\n")
print(len(keep), len(rooms))
