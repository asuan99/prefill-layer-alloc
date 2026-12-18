import sys, pickle, gzip, json, math, bisect
SIM = "/home/wonho/Experiments/KISTI/prefill-layer-alloc-preemptsim/workspace/engine-port/results/preempt_sim"
sys.path.insert(0, SIM)
import ps_metrics as M, ps_run as R
TPOT = 5 * R.idle_step(); FL = R.floor_fn(); TMIN = R.CFG["slo"]["t_min_s"]; K = 5
pct = M.percentile
_dl = {}
def T(L, k=K):
    key = (L, k)
    if key not in _dl: _dl[key] = M.ttft_deadline(L, k, FL, TMIN)
    return _dl[key]
def load(p="/tmp/claude-1000/s/950727573325/scratchpad/metrics/runs/all.pkl.gz"):
    return pickle.load(gzip.open(p))
def req_feats(q, tpot=TPOT):
    rid, L, s, f, tok, npp = q
    tt = (f - s) if f is not None else None
    gaps = [b - a for a, b in zip(tok, tok[1:])]
    late = [ti - (tok[0] + i * tpot) for i, ti in enumerate(tok)] if tok else []
    nlate = sum(1 for x in late if x > 1e-9)
    return dict(id=rid, L=L, cls=M.length_class(L), ttft=tt, T=T(L), n_out=len(tok), gaps=gaps,
                maxgap=max(gaps) if gaps else 0.0, maxlate=max(late) if late else 0.0, nlate=nlate,
                p95=pct(gaps, 95) if gaps else None, tok=tok)
def ttft_ok(r, kmul=1.0):
    return r["ttft"] is not None and r["ttft"] <= T(r["L"], K * kmul) if kmul != 1.0 else (r["ttft"] is not None and r["ttft"] <= r["T"])
def cum_ok(r, tpot=TPOT, allow=0, frac=None, slack=0.0):
    tok = r["tok"]
    if not tok: return False
    if tpot == TPOT and slack == 0.0:
        n = r["nlate"]
    else:
        f = tok[0]; n = sum(1 for i, ti in enumerate(tok) if ti > f + i * tpot + slack + 1e-9)
    lim = allow if frac is None else math.floor(frac * max(0, len(tok) - 1))
    return n <= lim
def goodput_ok(r, tpot=TPOT):
    return ttft_ok(r) and (r["p95"] is None or r["p95"] <= tpot)
