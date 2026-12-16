"""Post-hoc: was there a shortage to fix in the evaluation seeds, and what does eviction do in the seeds where the shortage was seen?  Same picked settings.  [유도], 인용 불가."""
import json
from multiprocessing import Pool
import evict_sim as X, twogpu_sim as T
D = json.loads((X.PR.HERE / "out_2026-12-16" / "EVICT.json").read_text())["cells"]
ARMS = ("base", "skip", "evict+recompute", "evict+host")
jobs, seeds = [], list(range(6)) + X.EVAL
for c in D:
    cell = tuple(c["cell"])
    specs = {g: c["arms"][g]["spec"] for g in ARMS} | {"no limit": {"cap": "none", "skip": False, "theta_g": 0.1, "ev": None}}
    jobs += [(json.dumps(s, sort_keys=True), cell, k) for s in specs.values() for k in seeds]
with Pool(26) as p:
    r = dict(p.imap_unordered(X._job, sorted(set(jobs), key=str), chunksize=1))
out = []
for c in D:
    cell = tuple(c["cell"]); row = {"cell": cell}
    specs = {g: c["arms"][g]["spec"] for g in ARMS} | {"no limit": {"cap": "none", "skip": False, "theta_g": 0.1, "ev": None}}
    for lab, ss in (("seeds 0-5", list(range(6))), ("seeds 20-27", X.EVAL)):
        pw = {g: {k: r[(json.dumps(s, sort_keys=True), cell, k)] for k in ss} for g, s in specs.items()}
        row[lab] = {g: {"ttft": T.att(v), "dec": T.att(v, "ok_dec"), "per_seed": [x["ok_ttft"] / x["n"] for x in v.values()]} for g, v in pw.items()}
        row[lab]["evict+host - skip"] = {k: v for k, v in T.cmp(pw["evict+host"], pw["skip"], ss).items() if k in ("d_ttft", "ci_ttft", "d_dec")}
        row[lab]["evict+recompute - skip"] = {k: v for k, v in T.cmp(pw["evict+recompute"], pw["skip"], ss).items() if k in ("d_ttft", "ci_ttft", "d_dec")}
        print(cell, lab, {g: (round(100 * row[lab][g]["ttft"], 1), round(100 * row[lab][g]["dec"], 1)) for g in specs})
        for g in ("base", "skip", "evict+host", "no limit"): print("    ", g, [round(100 * x) for x in row[lab][g]["per_seed"]])
        for g in ("evict+host - skip", "evict+recompute - skip"): print("    ", g, {k: ([round(100 * x, 1) for x in v] if isinstance(v, list) else round(100 * v, 1)) for k, v in row[lab][g].items()})
    out.append(row)
(X.PR.HERE / "out_2026-12-16" / "EVICT_POSTHOC.json").write_text(json.dumps(out, indent=1))
