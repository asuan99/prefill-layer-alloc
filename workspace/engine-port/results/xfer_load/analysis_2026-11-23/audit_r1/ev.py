import sys, json, statistics as st
H="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load"
sys.path.insert(0,H)
import xl_analyze as A
from pathlib import Path
RAW=Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw")
plan=json.loads((RAW/"plan.json").read_text())["plan"]
boots={}
for b in plan["boots"]:
    p=A.last_ok_attempt(RAW/"boots",b["boot_id"]); boots[b["boot_id"]]=A.load_boot(p,b)
tc=A.token_cross_check(boots)
for bid,lb in boots.items():
    if "nvlink" not in bid: continue
    bg=A.read_bg(lb["dir"])
    recs=A.r_boot(lb["events"],bg,lb["rts"],tc["excluded"],bid)
    for r in recs:
        if r["b"]==16 and r["L"]==32768:
            f=lambda k: r.get(k)
            print(bid, "ep",r["epoch"],"k",r["k"],"xfer %.1f"%(f("transfer_ms_window") or -1),"loss %.3f"%(f("transfer_loss_ms") or 0),
                  "frac %.3f"%((f("transfer_loss_ms") or 0)/(f("transfer_ms_window") or 1)),"tc %.3f"%((f("transfer_loss_ms_tc") or 0)/(f("transfer_ms_window") or 1)),
                  "past %.1f"%(f("window_past_tc_ms") or 0),"w %.1f"%(1e3*(f("w_transfer") or 0)),"base %.2f"%(f("base_step_ms") or 0),"drift %.2f"%(f("base_drift_pct_per_1000_tokens") or 0),
                  "plc",[round(x,3) for x in f("placebo_loss_ms") or []], "src",f("window_source"))
    # small all-stream gaps in b16 epochs
    for (bb,ep),rs in sorted(bg.items()):
        if bb!=16: continue
        curves=[A.curve(x["chunks"]) for x in rs]; curves=[c for c in curves if len(c[0])>1]
        # all-stream silence > 60 ms
        gs=[[(x,y) for x,y in zip(c[0],c[0][1:]) if y-x>0.06] for c in curves]
        com=gs[0]
        for g in gs[1:]:
            com=[(max(a0,c0),min(a1,c1)) for a0,a1 in com for c0,c1 in g if min(a1,c1)-max(a0,c0)>0.06]
        evs=[e for e in lb["events"] if e.get("kind")=="R_event" and e["b"]==16 and e.get("epoch")==ep]
        for lo,hi in com:
            # nearest event send
            near=min(evs,key=lambda e: abs(e["t_send_ns"]/1e9-lo)) if evs else None
            rel=(lo-near["t_send_ns"]/1e9) if near else None
            w=A.r_event_windows(near,lb["rts"].get(near["room"])) if near else None
            inx = w and w["t_q"] and (lo < w["t_c"]+0.05 and hi > w["t_q"]-0.05)
            print("   gap",bid,"ep",ep,"%.0f ms"%((hi-lo)*1e3),"near L",near["L"],"k",near["k"],"t-send %.3f"%rel, "near_xfer" if inx else "")
