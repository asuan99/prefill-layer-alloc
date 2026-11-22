#!/usr/bin/env python3
"""Probe 2 driver (2026-11-22, v4 -> v5 check) -- REFERENCE ONLY, NOT A MEASUREMENT.  Runs on the pdmux-disagg Workspace (A100 x2).
Uses the xfer_load harness code as it is (xl_runner.make_ctx / Bg / run_burst / _run_step / _run_R_phase; xl_spec.server_argv) with reduced arguments.
usage: probe2_driver.py <model> <path> <tag> <outdir> [--variant DIR] [--k 6] [--p3-s 60] [--bs 16,8] [--s-reps 5] [--s32-reps 2] [--no-r]
Layout of <outdir> is one boot attempt directory (events.jsonl, prefill.log, decode.log, bg/ ...), readable by xl_analyze.load_boot / r_boot.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/root/eng/engine-port/results/xfer_load")
import xl_spec as L          # noqa: E402
import xl_runner as R        # noqa: E402
import xt_runner as XR       # noqa: E402
import xt_spec as XS         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("path"); ap.add_argument("tag"); ap.add_argument("out")
ap.add_argument("--variant", default="")
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--p3-s", type=float, default=60.0)
ap.add_argument("--bs", default="16,8")
ap.add_argument("--s-reps", type=int, default=5)       # 4k x 16 bursts
ap.add_argument("--s32-reps", type=int, default=2)     # 32k x 8 bursts
ap.add_argument("--s-cells-only", action="store_true")
ap.add_argument("--no-r", action="store_true")
ap.add_argument("--no-p3", action="store_true")
a = ap.parse_args()
bs = [int(x) for x in a.bs.split(",")]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
PY = "/opt/sg312-venv/bin/python"
boot = {"boot_id": f"PROBE2_{a.tag}", "model": a.model, "path": a.path, "mode": "disagg"}
ctx = R.make_ctx(PY, a.variant, f"/root/cache/{a.tag}", engine_tree=False)
evf = open(out / "events.jsonl", "w")
marks = open(out / "probe_marks.jsonl", "w")


def mk(name, **kw):
    r = {"name": name, "t_ns": time.perf_counter_ns(), "utc": time.strftime("%H:%M:%SZ", time.gmtime()), **kw}
    marks.write(json.dumps(r, default=str) + "\n"); marks.flush(); print("MARK", name, kw, flush=True)


def emit(rec):
    evf.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), default=str) + "\n"); evf.flush()


def void(step, why):
    emit({"kind": "VOID", "step": step, "reason": str(why)[:300], "t_ns": time.perf_counter_ns()}); print("VOID", step, why, flush=True)


def mark(name, **kw):
    emit({"kind": "MARK", "name": name, "t_ns": time.perf_counter_ns(), "cgroup": R.cgroup_cpu(ctx), **kw})


servers = []
t_boot = time.time()
for r in ("prefill", "decode"):
    env = L.server_env(ctx.base_env, a.path, f"/root/cache/{a.tag}/{r}")
    servers.append(ctx.spawn(r, L.server_argv(r, a.model, a.variant), env, out / f"{r}.log", out / f"engine_tree_{r}.json"))
    if r == "prefill":
        ctx.sleep(3.0)
why = XR.wait_ready(ctx, servers)
mk("ready", why=why or "READY", boot_s=round(time.time() - t_boot, 1))
if why:
    for s in servers: s.stop()
    sys.exit(2)
facts = {r: XR.parse_boot_log((out / f"{r}.log").read_text(errors="replace")) for r in ("prefill", "decode")}
(out / "boot_facts.json").write_text(json.dumps(facts, indent=1))
(out / "smi_start.json").write_text(json.dumps(XR.smi_snapshot(ctx), default=str))
pool = min(f.get("max_total_num_tokens", 0) for f in facts.values())
seq = R.Seq(boot["boot_id"], 0)
res = {"n_done": 0}


def step(st):
    R._run_step(ctx, boot, 0, seq, st, out, emit, void, mark, pool, res)


try:
    mk("warm_start")
    for i in range(L.N_CONN_WARM):
        step({"kind": "conn_warm", "k": i})
    step({"kind": "bg_warm"})
    for L_ in L.WARM_LENGTHS:
        step({"kind": "len_warm", "L": L_})
    step({"kind": "shape_warm", "L": L.SHAPE_WARM[0], "n": L.SHAPE_WARM[1]})
    mk("warm_end")

    mk("S_start")
    step({"kind": "S_cell", "L": 4096, "n": 1, "reps": 5})
    step({"kind": "S_cell", "L": 4096, "n": 16, "reps": a.s_reps})
    step({"kind": "S_cell", "L": 32768, "n": 1, "reps": 3})
    step({"kind": "S_cell", "L": 32768, "n": 8, "reps": a.s32_reps})
    mk("S_end")
    if a.s_cells_only:
        sys.exit(0)

    if not a.no_p3:
        for b in bs:                                           # steady background, no long request: token-spacing noise (P3)
            mk("P3_start", b=b)
            bg = R.Bg(ctx, boot, 0, seq, b, 90 + b, out / "bg_p3")
            ok = bg.wait_settled()
            emit({"kind": "P3_SETTLED", "b": b, "ok": ok, "t_ns": time.perf_counter_ns()})
            ctx.sleep(a.p3_s)
            emit({"kind": "P3_END_WAIT", "b": b, "t_ns": time.perf_counter_ns(), "alive": bg.live(), "n1": bg.counts()})
            info = bg.stop()
            emit({"kind": "P3_ABORT", "b": b, "info": info, "dump": bg.dump()})
            mk("P3_end", b=b); ctx.sleep(1.0)

    if not a.no_r:
        for i, b in enumerate(bs):
            order = [32768, 4096] if i % 2 == 0 else [4096, 32768]
            mk("R_start", b=b)
            R._run_R_phase(ctx, boot, 0, seq, {"b": b, "blocks": [{"L": L_, "K": a.k} for L_ in order]}, out, emit, void, mark, pool)
            mk("R_end", b=b)
finally:
    (out / "smi_end.json").write_text(json.dumps(XR.smi_snapshot(ctx), default=str))
    mk("end", alive=[s.alive() for s in servers])
    for s in servers:
        s.stop()
    evf.close(); marks.close()
