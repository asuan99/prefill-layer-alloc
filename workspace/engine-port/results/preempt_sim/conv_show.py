import json, sys
from pathlib import Path
for l in ("0.60", "0.75", "0.90"):
    f = Path(__file__).parent / "out_2026-12-16" / f"CONV_{l}.json"
    if not f.exists(): continue
    o = json.loads(f.read_text()); print("=====", l)
    for g, a in o["arms"].items():
        print(f"{g:12s} ttft {a['ttft']*100:.1f} dec {a['dec']*100:.1f} good {a['goodput']*100:.1f} reuse {a['reuse']*100:.1f} p50/95 {a['p50']:.2f}/{a['p95']:.1f} n {a['n']}", {c: round(v*100, 1) for c, v in a["class_ttft"].items()}, json.loads(o["best"][g])[1:3])
    for q, c in o["questions"].items():
        print(f"{q:40s} {c['d_ttft']*100:+.2f} [{c['ci_ttft'][0]*100:+.1f},{c['ci_ttft'][1]*100:+.1f}] dec {c['d_dec']*100:+.1f} good {c['d_goodput']*100:+.1f} {o['labels'][q]}")
    for g in ("F0", "N6", "P", "N6+end", "N6+copy"):
        print(g, {r: (round(o["by_router"][f"{g}|{r}"]["ttft"]*100, 1), round(o["by_router"][f"{g}|{r}"]["reuse"]*100, 1)) for r in ("S8192", "S16384", "S32768", "RR", "LW", "PW", "HOME")})
