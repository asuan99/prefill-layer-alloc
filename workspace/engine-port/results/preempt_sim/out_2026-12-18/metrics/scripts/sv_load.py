import sys, pickle, gzip
sys.path.insert(0, "/home/wonho/Experiments/KISTI/prefill-layer-alloc-preemptsim/workspace/engine-port/results/preempt_engine")
import sv_analyze as A, sv_spec as V
from pathlib import Path
H = Path(A.__file__).resolve().parent
JOBS = {"A": "pdmux-preempt-serve-ee88f67-20261216000711", "B": "pdmux-preempt-serve-7b62f98-20261216061536"}
sp = A.slo_params()
rounds = [r for p, j in JOBS.items() for r in A.build_rounds(A.load_job(H / "sv_runs" / j / "raw", p), sp)]
out = {}
for R in rounds:
    for a in V.ARMS:
        out.setdefault(a, {})[R["k"]] = [(q["request_id"].split(".", 1)[-1], q["input_len"], q["send_s"], q["first_s"], q["tok_t"], 0, A.is_complete(q)) for q in R["reqs"][a]]
print(sp["tpot"], sp["k"], sp["t_min"], [R["k"] for R in rounds], {a: {k: len(v) for k, v in d.items()} for a, d in out.items()})
print(rounds[0]["reqs"]["P"][0]["request_id"])
pickle.dump(out, gzip.open("/tmp/claude-1000/s/950727573325/scratchpad/metrics/runs/sv.pkl.gz", "wb"))
