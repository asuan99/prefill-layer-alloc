import sys, json, statistics as st, math, copy
H="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load"
sys.path.insert(0,H)
import xl_analyze as A
RAW="/home/wonho/Experiments/KISTI/prefill-layer-alloc-xferload/workspace/engine-port/results/xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw"
orig_qf=A.quiet_fit; orig_eb=A.event_baseline; orig_pw=A.pad_window.__defaults__; orig_qfd=A.quiet_fit.__defaults__
def run(tag):
    r=A.analyze(RAW)
    out=[tag, r["labels"]["R|nvlink"][:12], r["labels"]["R|tcp"][:12]]
    for pth in ("nvlink","tcp"):
        for m in ("nano","a31"):
            c=r["R"][f"{m}|{pth}|b16|L32768"]; f=c["transfer_loss_fraction"]
            bb=[v["loss_fraction_mean"] for v in c["loss_fraction_by_boot"].values() if v["loss_fraction_mean"] is not None]
            out.append(f"{pth[:2]}-{m}: {100*f['point']:.2f}[{100*f['lo']:.2f},{100*f['hi']:.2f}] mde {100*c['mde_loss_fraction']:.2f} boots {[round(100*x,2) for x in bb]}")
    jc=r["JOIN_CHECK"]
    out.append("join "+" ".join(f"{k}:{v['measured_diff_ms']['point']:.3f}" for k,v in jc.items()))
    print(" | ".join(out))
    return r
r0=run("registered")
# constant baseline
def qf_const(curves, quiet, wlen=0.25, min_pts=6):
    pooled=A.epoch_quiet_base(curves, quiet)
    if pooled is None: return None
    f=lambda lo,hi: pooled; f.slope_s_per_token=0.0; f.pooled=pooled; return f
A.quiet_fit=qf_const; run("const_baseline"); A.quiet_fit=orig_qf
A.event_baseline=lambda curves,quiet,own,base_all: base_all; run("no_LOO"); A.event_baseline=orig_eb
for k in (1,2,4,5):
    A.pad_window.__defaults__=(k,); run(f"pad{k}"); 
A.pad_window.__defaults__=orig_pw
for wl in (0.1,0.5,1.0):
    A.quiet_fit.__defaults__=(wl,6); run(f"wlen{wl}")
A.quiet_fit.__defaults__=orig_qfd
for ql in (0.1,1.0):
    A.L.QUIET_LEAD_S=ql; run(f"lead{ql}")
A.L.QUIET_LEAD_S=0.4
json.dump({k:r0[k] for k in ("R","JOIN_CHECK","labels","token_check")}, open("r0.json","w"), default=str)
