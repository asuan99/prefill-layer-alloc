import sys, json, statistics as st
H="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load"
sys.path.insert(0,H)
import xl_analyze as A, xl_spec as L
from pathlib import Path
RAW=Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw")
plan=json.loads((RAW/"plan.json").read_text())["plan"]
boots={}
for b in plan["boots"]:
    p=A.last_ok_attempt(RAW/"boots",b["boot_id"]); boots[b["boot_id"]]=A.load_boot(p,b)
tc=A.token_cross_check(boots)
for bid,lb in boots.items():
    if "gate" in bid: continue
    recs=A.r_boot(lb["events"],A.read_bg(lb["dir"]),lb["rts"],tc["excluded"],bid)
    for b in (8,16):
        g={Lx:[r["join_extra_ms"] for r in recs if r["b"]==b and r["L"]==Lx and r.get("join_extra_ms") is not None] for Lx in (4096,32768)}
        if g[4096] and g[32768]:
            print(bid,"b",b,"4k",round(st.median(g[4096]),3),"32k",round(st.median(g[32768]),3),"diff(mean)",round(st.mean(g[32768])-st.mean(g[4096]),3),"n",len(g[4096]),len(g[32768]), "vals32k",[round(x,2) for x in g[32768]])
print("pred", L.join_extra_ms_pred("nano",32768)-L.join_extra_ms_pred("nano",4096), L.join_extra_ms_pred("a31",32768)-L.join_extra_ms_pred("a31",4096))
