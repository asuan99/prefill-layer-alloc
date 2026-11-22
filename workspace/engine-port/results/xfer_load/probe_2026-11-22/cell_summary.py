#!/usr/bin/env python3
"""Run the harness's own r_cell_summary on a probe boot (single boot -> bootstrap over ~6 events; REFERENCE ONLY)."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(os.path.abspath(__file__)).parent.parent))
import xl_analyze as A
out = {}
for raw in sys.argv[2:]:
    raw = Path(raw)
    ev = A.read_events(raw); rts = A.parse_req_time_stats((raw / "prefill.log").read_text(errors="replace")); bg = A.read_bg(raw)
    rb = A.r_boot(ev, bg, rts)
    cells = {}
    for r in rb: cells.setdefault((r["b"], r["L"]), []).append(r)
    for (b, L_), recs in sorted(cells.items()):
        s = A.r_cell_summary({raw.name: recs}, {})
        s.pop("xfer", None)
        s["n_events_with_transfer_value"] = sum(1 for r in recs if r.get("transfer") is not None)
        s["w_transfer_ms_median"] = sorted(r.get("w_transfer", 0) for r in recs)[len(recs) // 2] * 1e3 if recs else None
        s["w_join_ms_median"] = sorted(r.get("w_join", 0) for r in recs)[len(recs) // 2] * 1e3 if recs else None
        out[f"{raw.name}|b{b}|L{L_}"] = s
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
for k, s in out.items():
    t, j = s["transfer_window_rel_increase"], s["join_window_rel_increase"]
    f = lambda x: None if x is None else round(x, 4)
    print(k, "transfer", f(t["point"]), (f(t["lo"]), f(t["hi"])), "n", t["n_events"], "plc_n", s["placebo_n"], "plc_sd", f(s["placebo_sd"]), "mde", f(s["mde_transfer"]),
          "| join", f(j["point"]), "plj_sd", f(s["placebo_join_sd"]), "mde_j", f(s["mde_join"]), "| w_ms", round(s["w_transfer_ms_median"]), round(s["w_join_ms_median"]))
