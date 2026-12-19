"""Seal mutation ledger (one pass on the final bytes): every earlier mutation set of the cost-gate harness / analyzer,
applied one at a time to a fresh mirror of the worktree's workspace/engine-port; the registered tests must fail."""
import ast, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

OLD = Path("/tmp/claude-1000/s/950727573325/scratchpad")
SRC = Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc-preemptsim/workspace/engine-port")
HERE = Path(__file__).resolve().parent
MIR = HERE / "mirror" / "prefill-layer-alloc-preemptsim" / "workspace" / "engine-port"
TRACE = "/home/wonho/Experiments/KISTI/data_staging/mooncake/conversation_trace.jsonl"
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PDMUX_CG_TEST_TRACE=TRACE, PDMUX_ROOT="/home/wonho/Experiments/KISTI")
for k in ("CG_ANALYZE_DIR", "CG_Q10_DIR"):
    ENV.pop(k, None)


def list_literal(path, var):
    """The literal list assigned to `var` in a driver script (ast.literal_eval of that assignment, names resolved from simple str assignments)."""
    tree = ast.parse(Path(path).read_text())
    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                try:
                    consts[t.id] = eval(compile(ast.Expression(node.value), str(path), "eval"), {"__builtins__": {}}, dict(consts))
                except Exception:
                    pass
            elif isinstance(t, ast.Tuple):
                try:
                    vals = eval(compile(ast.Expression(node.value), str(path), "eval"), {"__builtins__": {}}, dict(consts))
                    for n, v in zip(t.elts, vals):
                        consts[n.id] = v
                except Exception:
                    pass
    return consts[var]


def rel(p):
    p = str(p)
    for pre in (str(SRC) + "/", "/tmp/claude-1000/s/950727573325/scratchpad/r2/ws/workspace/engine-port/"):
        if p.startswith(pre):
            return p[len(pre):]
    return p


SETS = []
# A  harness audit r1 repairs (scratch mut.py): (name, file, old, new, tests)
for n, f, o, nw, t in list_literal(OLD / "mut.py", "M"):
    SETS.append(("A_harness_r1", n, rel(f), o, nw, t))
# B  harness audit r2 auditor mutants (tools/m1.json 22 + m2.json 4): (name, file, old, new); tests = whole modules
for js in ("m1.json", "m2.json"):
    for n, f, o, nw in json.load(open(OLD / "tools" / js)):
        SETS.append(("B_harness_r2_" + js[:2], n, rel(f), o, nw, ["tests.test_cg_harness", "tests.test_preempt_pb", "tests.test_preempt_pb_cost"]))
# C  analyzer first 59 (mut/run_mut.py): (name, abs target, old, new, short test names)
for n, f, o, nw, t in list_literal(OLD / "mut" / "run_mut.py", "M"):
    SETS.append(("C_analyzer_59", n, rel(f), o, nw, ["tests.test_cg_analyze." + x for x in t]))
# D  analyzer audit r1 repairs 56 (mut2/run_mut2.py): (name, rel, old, new, tests)
for n, f, o, nw, t in list_literal(OLD / "mut2" / "run_mut2.py", "M"):
    SETS.append(("D_analyzer_r1_56", n, f, o, nw, t))
# E  analyzer audit r2 auditor mutants (r2mut/mut.py, 15): (name, old, new) on cg_analyze, test module
for n, o, nw in list_literal(OLD / "r2mut" / "mut.py", "M"):
    SETS.append(("E_analyzer_r2_auditor", n, "results/preempt_engine/cg_analyze.py", o, nw, ["tests.test_cg_analyze"]))
# F  analyzer audit r2 repairs (r2fix_mut.py, 17): (name, rel, old, new, tests); PREREG renamed at the seal
for n, f, o, nw, t in list_literal(OLD / "r2fix_mut.py", "MUTS"):
    f = f.replace("PREREG_COSTGATE_GATE_rev1_DRAFT_2026-12-19.html", "PREREG_COSTGATE_GATE_rev1_2026-12-19.html")
    SETS.append(("F_analyzer_r2_fix_17", n, f, o, nw, t))


def fresh_mirror():
    if MIR.exists():
        shutil.rmtree(MIR.parents[2])
    shutil.copytree(SRC, MIR, ignore=shutil.ignore_patterns("__pycache__"), symlinks=True)


REMOVED = set()


def exists(t):
    """A dotted test id names an existing test in the mirror (a test removed by a later registered decision is reported, not run)."""
    parts = t.split(".")
    if len(parts) <= 2:
        return True
    r = subprocess.run([sys.executable, "-c", "import sys, importlib; sys.path.insert(0, 'tests'); m = importlib.import_module(%r); c = getattr(m, %r); n = %r; n and getattr(c, n)" % (parts[1], parts[2], parts[3] if len(parts) > 3 else "")],
                       cwd=MIR, env=ENV, capture_output=True, text=True)
    return r.returncode == 0


def run(tests):
    p = subprocess.run([sys.executable, "-m", "unittest"] + tests, cwd=MIR, env=ENV, capture_output=True, text=True, timeout=3600)
    tail = (p.stderr.strip().splitlines() or [""])[-1]
    return p.returncode, tail


def main():
    only = sys.argv[1:]
    fresh_mirror()
    allt = sorted({t for s in SETS for t in s[5]})
    REMOVED.update(t for t in allt if not exists(t))
    allt = [t for t in allt if t not in REMOVED]
    print("REMOVED TESTS", sorted(REMOVED), flush=True)
    rc, tail = run(allt)
    out = {"baseline": {"rc": rc, "tail": tail, "tests": allt, "removed_tests": sorted(REMOVED)}, "rows": []}
    print("BASELINE", rc, tail, flush=True)
    if rc != 0:
        json.dump(out, open(HERE / "ledger.json", "w"), indent=1); sys.exit(1)
    for st, n, f, o, nw, t in SETS:
        if only and not any(x in st for x in only):
            continue
        p = MIR / f
        if not p.exists():
            out["rows"].append({"set": st, "name": n, "file": f, "result": "FILE_MISSING"}); print("FILE_MISSING", st, n, flush=True); continue
        t = [x for x in t if x not in REMOVED]
        if not t:
            out["rows"].append({"set": st, "name": n, "file": f, "result": "TESTS_REMOVED"}); print("TESTS_REMOVED", st, n, flush=True); continue
        src = p.read_text()
        c = src.count(o)
        if c != 1:
            out["rows"].append({"set": st, "name": n, "file": f, "result": f"ANCHOR x{c}"}); print(f"ANCHOR x{c}", st, n, flush=True); continue
        p.write_text(src.replace(o, nw))
        t0 = time.time()
        try:
            rc, tail = run(t)
        finally:
            p.write_text(src)
            for d in MIR.rglob("__pycache__"):
                shutil.rmtree(d, ignore_errors=True)
        r = "CAUGHT" if rc else "SURVIVED"
        out["rows"].append({"set": st, "name": n, "file": f, "tests": t, "result": r, "tail": tail, "s": round(time.time() - t0, 1)})
        print(r, st, n, "|", tail, flush=True)
        json.dump(out, open(HERE / "ledger.json", "w"), indent=1, ensure_ascii=False)
    json.dump(out, open(HERE / "ledger.json", "w"), indent=1, ensure_ascii=False)
    from collections import Counter
    print(json.dumps({s: dict(Counter(r["result"] for r in out["rows"] if r["set"] == s)) for s in sorted({r["set"] for r in out["rows"]})}, ensure_ascii=False))


if __name__ == "__main__":
    main()
