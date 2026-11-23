import sys, json, statistics as st
H="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load"
sys.path.insert(0,H)
import xl_analyze as A
from pathlib import Path
RAW=Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw")
plan=json.loads((RAW/"plan.json").read_text())["plan"]
for b in plan["boots"]:
    if "gate" in b["boot_id"]: continue
    p=A.last_ok_attempt(RAW/"boots",b["boot_id"]); lb=A.load_boot(p,b)
    for (bb,L) in ((16,32768),(0,32768)):
        ps=[];xs=[];lat=[]
        for e in lb["events"]:
            if e.get("kind")=="R_event" and e["b"]==bb and e["L"]==L and not e.get("error"):
                rt=lb["rts"].get(e["room"]); dt=lb["dts"].get(e["room"])
                c=A.confirm_row(rt,dt)
                if c: ps.append(c["p_s"]*1e3); xs.append(c["x_point_s"]*1e3); lat.append(c["lat_s"]*1e3)
        if ps: print(b["boot_id"],"b",bb,"L",L,"n",len(ps),"lat med %.1f"%st.median(lat),"X(decode-seen) med %.1f"%st.median(xs),"P med %.1f"%st.median(ps), "P list",[round(x,1) for x in ps])
