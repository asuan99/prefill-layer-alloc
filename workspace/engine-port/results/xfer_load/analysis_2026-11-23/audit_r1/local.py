import sys, json
H="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load"
sys.path.insert(0,H)
import xl_analyze as A
RAW="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw"
orig=A.event_baseline
for (g0,g1) in ((0.5,0.05),(1.0,0.05),(0.3,0.02)):
    def eb(curves,quiet,own,base_all,g0=g0,g1=g1):
        if base_all is None: return None
        def f(lo,hi):
            s=A.window_step(curves,lo-g0,lo-g1)
            return s if s else base_all(lo,hi)
        f.slope_s_per_token=0.0; f.pooled=base_all.pooled
        return f
    A.event_baseline=eb
    r=A.analyze(RAW)
    print("local",g0,g1,r["labels"]["R|nvlink"])
    for m in ("nano","a31"):
        c=r["R"][f"{m}|nvlink|b16|L32768"]; f=c["transfer_loss_fraction"]
        print("  ",m, round(100*f["point"],2),round(100*f["lo"],2),round(100*f["hi"],2),"mde",round(100*c["mde_loss_fraction"],2),{k[6:]:round(100*v["loss_fraction_mean"],2) for k,v in c["loss_fraction_by_boot"].items()})
A.event_baseline=orig
