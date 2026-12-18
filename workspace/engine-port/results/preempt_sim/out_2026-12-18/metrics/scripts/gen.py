"""Scratch re-run (deterministic, noise 0 except j3n0.05) to capture per-request token times. Writes ONLY to scratchpad."""
import sys, os, json, pickle, gzip, time
SIM = "/home/wonho/Experiments/KISTI/prefill-layer-alloc-preemptsim/workspace/engine-port/results/preempt_sim"
sys.path.insert(0, SIM)
import cost_rule_sim as C, posthoc_engine_retune as PR, ps_engine as E, ps_metrics as M, ps_run as R, ps_views as V
OUT = "/tmp/claude-1000/s/950727573325/scratchpad/metrics/runs"
os.makedirs(OUT, exist_ok=True)
EVAL = PR.EVAL

def compact(outs):
    return [(q["request_id"], q["input_len"], q["send_s"], q["first_s"], q["tok_t"], q.get("n_pause_p", 0)) for q in outs]

def job(a):
    fam, arm, w = a
    if fam == "C":
        sp, kp, sd, bias = C.ARMS[arm]
        outs, e, pol = C.sim(sp, R.window(PR.COND["rate"], w, 32), kp, sd, f"eval:{w}", bias)
    elif fam == "S":   # sealed 12-14 engine (ps_run.simulate path)
        spec = json.loads(arm)
        tpot = 5 * R.idle_step(); fl = R.floor_fn(); tmin = R.CFG["slo"]["t_min_s"]
        rows = R.window(0.4394, w, 32)
        reqs = [E.Req(request_id=i, send_s=s, input_len=L, output_len=o, max_new=o) for i, s, L, o in rows]
        for r in reqs: r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, 5, fl, tmin)
        pol = None if spec["arm"] == "F0" and not spec.get("mixed") else R.make_policy(spec, tpot)
        vf = V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"], oracle=(spec["arm"] == "O"))
        eng = E.Engine(R.COEFFS, policy=pol, mixed=(pol.mixed if pol else False), recompute_mode="on", view_fn=vf)
        eng.run(reqs); outs = eng.outcomes(reqs)
    elif fam == "P":   # engine-constrained retune (serving sim refs)
        spec = json.loads(arm); cap = []; orig = E.Engine.outcomes
        def hook(self, reqs, *x, **kw):
            o = orig(self, reqs, *x, **kw); cap.append(o); return o
        E.Engine.outcomes = hook
        try: PR.sim(spec, w)
        finally: E.Engine.outcomes = orig
        outs = cap[-1]
    return fam, arm, w, compact(outs)

if __name__ == "__main__":
    from multiprocessing import Pool
    famC = ["N3", "FN", "FP1", "FP4", "FP1 noPb", "FN x1.0", "FP1 x1.0", "FN x0.9", "FP1 x0.9", "FP1 j3n0.05", "FN j3n0.05"] + [f"CN@{g}" for g in C.TH] + [f"CP@{g}" for g in C.TH]
    ev = json.load(open(SIM + "/out_2026-12-14/EVAL_main.json"))["arms"]
    famS = {n: ev[n] for n in ("F0", "N*", "P*", "comp_N3")}
    ret = json.load(open(SIM + "/out_2026-12-15/RETUNE_engine_main.json"))["stars"]
    famP = {"F0": ret["F0"], "N3": ret["N3"], "N6": ret["N6"], "P": ret["P*"]}
    only = sys.argv[1:] 
    jobs = [("C", a, w) for a in famC for w in EVAL] + [("S", s, w) for s in famS.values() for w in EVAL] + [("P", s, w) for s in famP.values() for w in EVAL]
    if only == ["test"]: jobs = jobs[:1]
    names = {("S", v): k for k, v in famS.items()} | {("P", v): k for k, v in famP.items()}
    res = {}
    t0 = time.time()
    with Pool(26) as p:
        for fam, arm, w, o in p.imap_unordered(job, jobs, chunksize=1):
            res.setdefault((fam, names.get((fam, arm), arm)), {})[w] = o
    print("elapsed", time.time() - t0, len(jobs))
    with gzip.open(OUT + ("/test.pkl.gz" if only == ["test"] else "/all.pkl.gz"), "wb") as f: pickle.dump(res, f)
    json.dump({"famS": famS, "famP": famP}, open(OUT + "/specs.json", "w"))
