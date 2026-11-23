import sys, json, pickle, statistics as st, math, time
H="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load"
sys.path.insert(0,H)
import xl_analyze as A
RAW="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw"
t=time.time()
r=A.analyze(RAW)
print("t",time.time()-t)
print(json.dumps(r["labels"],indent=1))
for pth in ("nvlink","tcp"):
    for m in ("nano","a31"):
        c=r["R"][f"{m}|{pth}|b16|L32768"]
        print(pth,m,c["transfer_loss_fraction"],c["mde_loss_fraction"],c["loss_fraction_by_boot"])
ref=json.load(open(H+"/analysis_2026-11-23/ANALYSIS_REGISTERED_LOCAL.json"))
print("same labels", ref["labels"]==r["labels"])
