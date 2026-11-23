#!/usr/bin/env python3
"""Probe raw data (REFERENCE ONLY, NOT A MEASUREMENT, NOT CITABLE) under the rev1 draft v3 definitions.  usage: probe_newdef.py OUT.json RAWBOOTDIR...
Sending side: X / P1 (xl_analyze.s_summaries) next to the engine metric as it stands.  Receiving side: join_diff_check on the probe's R events (needs bg/ curves).
A probe boot directory is one boot attempt (events.jsonl, prefill.log, decode.log, bg/); the model/path come from the directory name."""
import json, os, sys
from pathlib import Path
HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
import xl_analyze as A   # noqa: E402

META = {"a31nv1": ("a31", "nvlink"), "nv1": ("nano", "nvlink"), "tcp1": ("nano", "tcp"), "a31tcp": ("a31", "tcp"), "a31tcp_rev1": ("a31", "tcp")}
out = {"S": {}, "JOIN_CHECK": {}, "facts": {}}
for d in sys.argv[2:]:
    p = Path(d)
    model, path = META[p.name]
    lb = A.load_boot(p, {"model": model, "path": path, "boot_id": p.name})
    out["facts"][p.name] = lb["facts"] | {"n_prefill_lines": lb["n_log_lines"], "n_decode_lines": lb["n_decode_lines"]}
    for k, v in A.s_summaries({p.name: lb}).items():
        out["S"][f"{p.name}|{k}"] = v
    rb = A.r_boot(lb["events"], A.read_bg(p), lb["rts"])
    cells = {}
    for r in rb:
        cells.setdefault((r["b"], r["L"]), []).append(r)
    for b in sorted({k[0] for k in cells if k[0] > 0}):
        if (b, 4096) in cells and (b, 32768) in cells:
            out["JOIN_CHECK"][f"{p.name}|b{b}"] = A.join_diff_check(model, b, {p.name: cells[(b, 32768)]}, {p.name: cells[(b, 4096)]})
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=str))
