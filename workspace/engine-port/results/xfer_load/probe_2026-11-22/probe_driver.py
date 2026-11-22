#!/usr/bin/env python3
"""Probe driver (2026-11-22) -- REFERENCE ONLY, NOT A MEASUREMENT.  Runs on the pdmux-disagg Workspace (A100 x2).
Uses the xfer_load harness code as is (xl_runner.Bg / run_event / run_burst / _run_R_phase / _run_step / transfer_thread_arithmetic) with reduced
arguments.  usage: probe_driver.py <tcp|nvlink> <tag> <outdir> [--k4 N --k32 N --p3-s SEC --bs 8,16 --abort-test --no-py-spy]
"""
import argparse, json, os, subprocess, sys, threading, time, gzip
from pathlib import Path

sys.path.insert(0, "/root/eng/engine-port/results/xfer_load")
import xl_spec as L          # noqa: E402
import xl_runner as R        # noqa: E402
import xt_runner as XR       # noqa: E402
import xt_spec as XS         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("tag"); ap.add_argument("out")
ap.add_argument("--k4", type=int, default=6); ap.add_argument("--k32", type=int, default=6)
ap.add_argument("--p3-s", type=float, default=45.0); ap.add_argument("--bs", default="8,16")
ap.add_argument("--abort-test", action="store_true"); ap.add_argument("--arrival", action="store_true"); ap.add_argument("--model", default="nano"); ap.add_argument("--variant", default=""); ap.add_argument("--no-p3", action="store_true"); ap.add_argument("--p4-bs", default="")
a = ap.parse_args()
bs = [int(x) for x in a.bs.split(",")]
p4_bs = [int(x) for x in (a.p4_bs or a.bs).split(",")]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
PY = "/opt/sg312-venv/bin/python"
boot = {"boot_id": f"PROBE_{a.tag}", "model": a.model, "path": a.path, "mode": "disagg"}
ctx = R.make_ctx(PY, "", f"/root/cache/{a.tag}", engine_tree=False)
evf = open(out / "events.jsonl", "w")
marks = open(out / "probe_marks.jsonl", "w")
state = {"dead": False}


def mk(name, **kw):
    r = {"name": name, "t_ns": time.perf_counter_ns(), "utc": time.strftime("%H:%M:%SZ", time.gmtime()), **kw}
    marks.write(json.dumps(r) + "\n"); marks.flush(); print("MARK", name, kw, flush=True)


def emit(rec):
    evf.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), default=str) + "\n"); evf.flush()


def void(step, why):
    emit({"kind": "VOID", "step": step, "reason": str(why)[:300], "t_ns": time.perf_counter_ns()}); print("VOID", step, why, flush=True)


def mark(name, **kw):
    emit({"kind": "MARK", "name": name, "t_ns": time.perf_counter_ns(), "cgroup": R.cgroup_cpu(ctx), **kw})


def ps_tree():
    r = subprocess.run(["ps", "-eLo", "pid,ppid,lwp,comm,args", "--no-headers"], capture_output=True, text=True).stdout.splitlines()
    return r


def thread_snapshot(tagname):
    rows = subprocess.run(["ps", "-eo", "pid,ppid,nlwp,args", "--no-headers"], capture_output=True, text=True).stdout.splitlines()
    procs = []
    for ln in rows:
        p = ln.split(None, 3)
        if len(p) == 4 and ("sglang" in p[3] or "python" in p[3]) and "probe_driver" not in p[3] and "ps -eo" not in p[3]:
            procs.append({"pid": int(p[0]), "ppid": int(p[1]), "nlwp": int(p[2]), "args": p[3][:140]})
    # thread comm names per process
    for pr in procs:
        names = {}
        try:
            for t in os.listdir(f"/proc/{pr['pid']}/task"):
                c = open(f"/proc/{pr['pid']}/task/{t}/comm").read().strip()
                names[c] = names.get(c, 0) + 1
        except OSError:
            pass
        pr["comm_counts"] = names
    (out / f"threads_{tagname}.json").write_text(json.dumps({"os_cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)),
                                                            "arith": R.transfer_thread_arithmetic(), "procs": procs}, indent=1))
    return procs


def pyspy(tagname):
    try:
        procs = subprocess.run(["ps", "-eo", "pid,args", "--no-headers"], capture_output=True, text=True).stdout.splitlines()
        res = {}
        for ln in procs:
            if "sglang::scheduler" in ln or "sglang::prefill" in ln or "sglang::decode" in ln or "sglang::" in ln and "scheduler" in ln:
                pid = ln.split()[0]
                r = subprocess.run(["/opt/sg312-venv/bin/py-spy", "dump", "--pid", pid], capture_output=True, text=True, timeout=60)
                res[pid + " " + ln.split(None, 1)[1][:60]] = (r.stdout + r.stderr)[:20000]
        (out / f"pyspy_{tagname}.json").write_text(json.dumps(res, indent=1))
    except Exception as e:  # noqa: BLE001
        (out / f"pyspy_{tagname}.json").write_text(json.dumps({"error": repr(e)}))


# ---------------------------------------------------------------- boot
bdir = out
cache = f"/root/cache/{a.tag}"
servers = []
t_boot = time.time()
for r in ("prefill", "decode"):
    env = L.server_env(ctx.base_env, a.path, f"{cache}/{r}")
    servers.append(ctx.spawn(r, L.server_argv(r, a.model, a.variant), env, bdir / f"{r}.log", bdir / f"engine_tree_{r}.json"))
    if r == "prefill":
        ctx.sleep(3.0)
why = XR.wait_ready(ctx, servers)
mk("ready", why=why or "READY", boot_s=round(time.time() - t_boot, 1))
if why:
    sys.exit(2)
facts = {r: XR.parse_boot_log((bdir / f"{r}.log").read_text(errors="replace")) for r in ("prefill", "decode")}
(out / "boot_facts.json").write_text(json.dumps(facts, indent=1))
pool = min(f.get("max_total_num_tokens", 0) for f in facts.values())
thread_snapshot("after_ready")
seq = R.Seq(boot["boot_id"], 0)
res = {"n_done": 0}
st_args = (ctx, boot, 0, seq)


def step(st):
    R._run_step(ctx, boot, 0, seq, st, bdir, emit, void, mark, pool, res)


try:
    # ---------------- warm-ups (harness steps, as in make_program)
    mk("warm_start")
    for i in range(L.N_CONN_WARM):
        step({"kind": "conn_warm", "k": i})
    step({"kind": "bg_warm"})
    for L_ in L.WARM_LENGTHS:
        step({"kind": "len_warm", "L": L_})
    step({"kind": "shape_warm", "L": 4096, "n": 4})
    mk("warm_end")
    thread_snapshot("after_warm")
    try:
        pyspy("after_warm")
    except Exception:  # noqa: BLE001
        pass

    # ---------------- P1 / S single requests (log lines, skew)
    mk("S_start")
    step({"kind": "S_cell", "L": 4096, "n": 1, "reps": 3})
    step({"kind": "S_cell", "L": 32768, "n": 1, "reps": 3})
    mk("S_end")

    # ---------------- P3: steady background, no transfer, then abort (P2 test 1)
    for b in ([] if a.no_p3 else bs):
        mk("P3_start", b=b)
        bgd = bdir / "bg_p3"
        bg = R.Bg(ctx, boot, 0, seq, b, 90 + b, bgd)
        ok = bg.wait_settled()
        t_set = time.perf_counter_ns()
        emit({"kind": "P3_SETTLED", "b": b, "ok": ok, "t_ns": t_set})
        n0 = bg.counts()
        # server-side load endpoints (P2 evidence): record before abort
        for port, nm in ((XS.DECODE_PORT, "decode"), (XS.PREFILL_PORT, "prefill")):
            for pth in ("/get_load", "/get_server_info"):
                try:
                    txt = ctx.client.get(port, pth, timeout=10)
                    (out / f"{nm}{pth.replace('/', '_')}_b{b}_before_abort.json").write_text(txt[:20000])
                except Exception as e:  # noqa: BLE001
                    (out / f"{nm}{pth.replace('/', '_')}_b{b}_before_abort.json").write_text(json.dumps({"error": repr(e)}))
        ctx.sleep(a.p3_s)
        n1 = bg.counts()
        emit({"kind": "P3_END_WAIT", "b": b, "n0": n0, "n1": n1, "t_ns": time.perf_counter_ns(), "alive": bg.live()})
        info = bg.stop()
        emit({"kind": "P3_ABORT", "b": b, "info": info, "t_ns": time.perf_counter_ns(), "dump": bg.dump(),
              "final_counts": bg.counts(), "recs": [r["rec"] and {k: v for k, v in r["rec"].items() if k in ("finish", "dec_error", "pf_error", "out_tokens")} for r in bg.recs]})
        mk("P3_end", b=b, abort=info)
        ctx.sleep(1.0)
        for port, nm in ((XS.DECODE_PORT, "decode"),):
            for pth in ("/get_load",):
                try:
                    (out / f"{nm}{pth.replace('/', '_')}_b{b}_after_abort.json").write_text(ctx.client.get(port, pth, timeout=10)[:5000])
                except Exception as e:  # noqa: BLE001
                    (out / f"{nm}{pth.replace('/', '_')}_b{b}_after_abort.json").write_text(repr(e))
    thread_snapshot("after_p3")

    # ---------------- ARRIVAL test: long request to the decode server ONLY (no prefill POST), sent from a separate process, b=8 bg streams
    # running in this process; aborted by rid afterwards.  Isolates the decode-side arrival cost from the bg client's GIL and from the KV transfer.
    if a.arrival:
        mk("ARRIVAL_start")
        bg, ep = None, 70
        order = [32768, 4096] * 6
        for i, L_ in enumerate(order):
            if bg is None or max(bg.counts(), default=0) > L.N_BG - L.NEED_TOK:
                if bg is not None:
                    bg.stop(); emit({"kind": "ARR_BG_END", "epoch": ep, "dump": bg.dump()}); ctx.sleep(1.0)
                ep += 1
                bg = R.Bg(ctx, boot, 0, seq, 8, ep, bdir / "bg_arrival")
                ok = bg.wait_settled()
                emit({"kind": "ARR_BG_START", "epoch": ep, "ok": ok, "t_ns": time.perf_counter_ns()})
            rid = f"arr-{i}"
            pr = subprocess.Popen([PY, "/root/eng/arrival_client.py", str(L_), "arr", str(i), "2.0", rid], stdout=subprocess.PIPE, text=True)
            t_s = int(pr.stdout.readline().strip())
            pr.wait(timeout=30)
            try:
                st_ = ctx.client.post_path(XS.DECODE_PORT, "/abort_request", {"rid": rid})[0]
            except Exception as e:  # noqa: BLE001
                st_ = repr(e)[:80]
            emit({"kind": "ARR_EVENT", "i": i, "epoch": ep, "L": L_, "t_send_ns": t_s, "t_abort_ns": time.perf_counter_ns(), "abort_status": st_, "bg_alive": bg.live()})
            ctx.sleep(3.5)
        bg.stop(); emit({"kind": "ARR_BG_END", "epoch": ep, "dump": bg.dump()})
        mk("ARRIVAL_end")

    # ---------------- P4: real R events through the harness's own R-phase code (renews epochs with abort)
    for b in p4_bs:
        mk("P4_start", b=b)
        R._run_R_phase(ctx, boot, 0, seq, {"b": b, "blocks": [{"L": 32768, "K": a.k32}, {"L": 4096, "K": a.k4}]}, bdir, emit, void, mark, pool)
        mk("P4_end", b=b)
    thread_snapshot("after_p4")

    # ---------------- P2 extra: pool recovery after many epochs -> burst of 16 x 4k with all slots needed (n=16)
    mk("P2_pool_burst_start")
    step({"kind": "S_cell", "L": 4096, "n": 16, "reps": 1})
    mk("P2_pool_burst_end")

    # ---------------- P2 extra: abort during an in-flight long request (prefill running), both servers, then a normal request
    if a.abort_test:
        mk("P2_abort_inflight_start")
        s_, room = seq.next()
        ids = XS.make_prompt(32768, "abortprobe", 0)
        box = {}
        th = threading.Thread(target=lambda: box.setdefault("r", R.dual_send(ctx, ids, 128, room, keep_last=False)), daemon=True)
        t_a = time.perf_counter_ns(); th.start(); ctx.sleep(1.2)
        r1 = {}
        for port, nm in ((XS.DECODE_PORT, "decode"), (XS.PREFILL_PORT, "prefill")):
            try:
                r1[nm] = ctx.client.post_path(port, "/abort_request", {"abort_all": True})[0]
            except Exception as e:  # noqa: BLE001
                r1[nm] = repr(e)[:100]
        th.join(timeout=120)
        rr = box.get("r")
        emit({"kind": "P2_ABORT_INFLIGHT", "abort_status": r1, "t_send_ns": t_a, "ended_after_s": (time.perf_counter_ns() - t_a) / 1e9,
              "thread_alive": th.is_alive(), "res": rr and {k: v for k, v in rr.items() if k != "chunks"}, "n_chunks": rr and len(rr["chunks"])})
        ctx.sleep(3.0)
        step({"kind": "S_cell", "L": 4096, "n": 4, "reps": 1})
        step({"kind": "S_cell", "L": 32768, "n": 1, "reps": 1})
        mk("P2_abort_inflight_end", status=r1)
        emit({"kind": "P2_AFTER", "n_done": res})
finally:
    clk = XR.smi_snapshot(ctx)
    (out / "smi_end.json").write_text(json.dumps(clk))
    thread_snapshot("end")
    alive = [s.alive() for s in servers]
    mk("end", alive=alive)
    for s in servers:
        s.stop()
    evf.close(); marks.close()
