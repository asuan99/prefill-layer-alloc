#!/usr/bin/env python3
"""Arrival-stall cause probe (REFERENCE ONLY, NOT A MEASUREMENT), VESSL Workspace pdmux-disagg, 2026-11-22.
Boots (a) disagg prefill+decode or (b) one unified server, all through sgl_wrap.py (timers + event-loop lag monitor, no engine edit), keeps b=8
background decode streams (input 128, output 4000) and fires single long requests from a separate process at the decode (or unified) server.
usage: stall_driver.py MODE(disagg|unified|disagg_tw2) TAG OUTDIR PHASES   PHASES = csv of: len,text,prof,health_prefill
"""
import argparse, gzip, json, os, random, signal, subprocess, sys, threading, time
from pathlib import Path
sys.path.insert(0, "/root/eng/results/xfer_load"); sys.path.insert(0, "/root/eng/results/xfer_time")
import xl_spec as L, xl_runner as R, xt_runner as XR, xt_spec as XS   # noqa: E401

ap = argparse.ArgumentParser()
ap.add_argument("mode"); ap.add_argument("tag"); ap.add_argument("out"); ap.add_argument("phases")
ap.add_argument("--reps", type=int, default=6); ap.add_argument("--chunk", type=int, default=0)
ap.add_argument("--spacing", type=float, default=3.5); ap.add_argument("--prof-s", type=float, default=12.0)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
PY = "/opt/sg312-venv/bin/python"; WRAP = "/root/stall/sgl_wrap.py"; SD = "/root/stall"
unified = a.mode == "unified"
ctx = R.make_ctx(PY, "", f"/root/cache/{a.tag}", engine_tree=False)
boot = {"boot_id": f"STALL_{a.tag}", "model": "nano", "path": "tcp", "mode": "disagg"}
seq = R.Seq(boot["boot_id"], 0)
marks = open(out / "marks.jsonl", "w")
arr_f = open(out / "arrivals.jsonl", "w")


def mk(name, **kw):
    r = {"name": name, "t_ns": time.perf_counter_ns(), **kw}
    marks.write(json.dumps(r) + "\n"); marks.flush(); print("MARK", name, kw, flush=True)


def spawn(role):
    argv = L.server_argv(role, "nano", "")
    assert argv[:2] == ["-m", "sglang.launch_server"]
    argv = [WRAP] + argv[2:]
    if role == "unified" and a.chunk:
        i = argv.index("--chunked-prefill-size"); argv[i + 1] = str(a.chunk)
    if role == "decode" and a.mode == "disagg_tw2":
        argv += ["--tokenizer-worker-num", "2"]
    env = L.server_env(ctx.base_env, "tcp", f"/root/cache/{a.tag}/{role}")
    env["STALL_INSTR_OUT"] = str(out / f"instr_{role}.jsonl")
    env["PATH"] = "/opt/sg312-venv/bin:" + env.get("PATH", "")
    return ctx.spawn(role, argv, env, out / f"{role}.log", out / f"stamp_{role}.json")


roles = ["unified"] if unified else ["prefill", "decode"]
servers = []
for r in roles:
    servers.append(spawn(r))
    if r == "prefill":
        time.sleep(3)
why = XR.wait_ready(ctx, servers)
mk("ready", why=why or "READY")
if why:
    sys.exit(2)
dport = XS.UNIFIED_PORT if unified else XS.DECODE_PORT


def children(pid):
    rows = subprocess.run(["ps", "-eo", "pid,ppid,args", "--no-headers"], capture_output=True, text=True).stdout.splitlines()
    return [(int(r.split(None, 2)[0]), r.split(None, 2)[2][:80]) for r in rows if int(r.split(None, 2)[1]) == pid]


class BgUni:
    """unified-server background streams with the same interface as R.Bg (what the arrival loop uses)."""
    def __init__(self, b, epoch, outdir):
        self.b, self.epoch, self.outdir = b, epoch, Path(outdir)
        self.recs = [dict(i=i, epoch=epoch, chunks=[], done=False, rec=None) for i in range(b)]
        self.threads = []
        for i in range(b):
            th = threading.Thread(target=self._run, args=(i,), daemon=True); th.start(); self.threads.append(th); time.sleep(0.15)

    def _run(self, i):
        body = {"input_ids": XS.make_prompt(L.BG_LEN, f"ubg{self.epoch}", i), "sampling_params": {"temperature": 0, "max_new_tokens": L.N_BG, "ignore_eos": True}}
        d = ctx.client.stream_ts(dport, body, keep_last=False, sink=self.recs[i]["chunks"])
        self.recs[i]["rec"] = {"finish": d["finish"], "error": d["error"]}; self.recs[i]["done"] = True

    counts = R.Bg.counts; live = R.Bg.live

    def wait_settled(self, timeout=120.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if any(r["done"] for r in self.recs): return False
            if all(r["chunks"] for r in self.recs):
                time.sleep(L.SETTLE_S); return not any(r["done"] for r in self.recs)
            time.sleep(0.2)
        return False

    def stop(self):
        try: ctx.client.post_path(dport, "/abort_request", {"abort_all": True})
        except Exception: pass  # noqa: BLE001
        for th in self.threads: th.join(timeout=30)
        return {}

    dump = R.Bg.dump


def new_bg(ep, d):
    if unified:
        bg = BgUni(8, ep, d)
    else:
        bg = R.Bg(ctx, boot, 0, seq, 8, ep, d)
    ok = bg.wait_settled()
    mk("bg_start", epoch=ep, ok=ok)
    return bg


def start_poll(port, name):
    return subprocess.Popen([PY, f"{SD}/health_poll.py", str(port), str(out / f"health_{name}.jsonl")])


def arrivals(plan, name, hold=2.0):
    """plan: list of dicts {L, mode(ids|text), tag}.  One request at a time, a.spacing s apart; bg epoch renewed when needed."""
    bgdir = out / f"bg_{name}"
    bg, ep = None, abs(hash(name)) % 1000 * 10
    for i, p in enumerate(plan):
        if bg is None or max(bg.counts(), default=0) > L.N_BG - L.NEED_TOK:
            if bg is not None:
                bg.stop(); bg.dump(); time.sleep(1.0)
            ep += 1
            bg = new_bg(ep, bgdir)
        rid = f"{name}-{i}"
        pr = subprocess.Popen([PY, f"{SD}/arr_send.py", str(dport), str(p["L"]), p.get("mode", "ids"), rid, str(hold), "0" if unified else "1", name, str(i)],
                              stdout=subprocess.PIPE, text=True)
        t_s, nbytes = (int(x) for x in pr.stdout.readline().split())
        pr.wait(timeout=60)
        try: st = ctx.client.post_path(dport, "/abort_request", {"rid": rid})[0]
        except Exception as e: st = repr(e)[:60]  # noqa: BLE001
        rec = {"phase": name, "i": i, "epoch": ep, **p, "rid": rid, "t_send_ns": t_s, "bytes": nbytes, "abort": st, "bg_alive": bg.live()}
        arr_f.write(json.dumps(rec) + "\n"); arr_f.flush()
        time.sleep(a.spacing)
    if bg is not None:
        bg.stop(); bg.dump()


def pyspy_run(pids, name, secs, gil=False):
    ps = []
    for tag, pid in pids.items():
        cmd = ["/opt/sg312-venv/bin/py-spy", "record", "-p", str(pid), "-r", "400", "--nonblocking", "-f", "raw", "-d", str(int(secs)),
               "-o", str(out / f"pyspy_{name}_{tag}.raw")] + (["--gil"] if gil else [])
        ps.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(out / f"pyspy_{name}_{tag}.err", "w")))
    return ps


try:
    # warm-ups (the harness' own: conn warm, bg-length shape, two long shapes) -- the unified server needs the shapes too
    mk("warm_start")
    if unified:
        for Lw in (1024, 128, 4096, 32768):
            ctx.client.stream_ts(dport, {"input_ids": XS.make_prompt(Lw, "w", 0), "sampling_params": {"temperature": 0, "max_new_tokens": 16, "ignore_eos": True}})
    else:
        def step(st): R._run_step(ctx, boot, 0, seq, st, out, lambda r: None, lambda s, w: print("VOID", s, w), lambda *x, **k: None, 10**9, {"n_done": 0})
        for i in range(L.N_CONN_WARM): step({"kind": "conn_warm", "k": i})
        step({"kind": "bg_warm"})
        for Lw in L.WARM_LENGTHS: step({"kind": "len_warm", "L": Lw})
    mk("warm_end")
    main_pid = servers[-1].proc.pid
    procs = {"main": main_pid}
    for pid, args in children(main_pid):
        if "scheduler" in args: procs["sched"] = pid
        elif "detokenizer" in args: procs["detok"] = pid
    (out / "pids.json").write_text(json.dumps({"decode_or_unified": procs, "children": children(main_pid)}))
    rng = random.Random("stall-probe-1")
    for ph in a.phases.split(","):
        if ph == "len":
            plan = [{"L": Lx, "mode": "ids", "kind": "accepted"} for Lx in (1024, 4096, 8192, 16384, 32768, 65536) for _ in range(a.reps)]
            plan += [{"L": Lx, "mode": "ids", "kind": "rejected_overlen"} for Lx in (70000, 100000, 200000) for _ in range(5)]
            rng.shuffle(plan)
            hp = start_poll(dport, "len"); mk("len_start"); arrivals(plan, "len"); mk("len_end"); hp.terminate()
        elif ph == "short":
            plan = [{"L": Lx, "mode": "ids", "kind": "accepted"} for Lx in (4096, 32768, 65536) for _ in range(4)] + \
                   [{"L": 100000, "mode": "ids", "kind": "rejected_overlen"} for _ in range(4)]
            rng.shuffle(plan)
            hp = start_poll(dport, "short"); mk("short_start"); arrivals(plan, "short"); mk("short_end"); hp.terminate()
        elif ph == "text":
            plan = [{"L": Lx, "mode": "text", "kind": "accepted_text"} for Lx in (4096, 32768) for _ in range(5)] + \
                   [{"L": Lx, "mode": "ids", "kind": "accepted"} for Lx in (4096, 32768) for _ in range(5)]
            rng.shuffle(plan)
            hp = start_poll(dport, "text"); mk("text_start"); arrivals(plan, "text"); mk("text_end"); hp.terminate()
        elif ph == "prof":
            # baseline recording (bg only) then arrival recording (32k accepted-no-KV x5), then rejected 100k x5; py-spy on main/sched/detok
            for nm, plan in (("base", []), ("a32k", [{"L": 32768, "mode": "ids", "kind": "accepted"}] * 5),
                             ("r100k", [{"L": 100000, "mode": "ids", "kind": "rejected_overlen"}] * 5)):
                bg = new_bg(900 + len(nm) + int(time.time()) % 50, out / f"bg_prof_{nm}")
                mk("prof_start", nm=nm)
                ps = pyspy_run(procs, nm, a.prof_s)
                time.sleep(2.5)
                t_prof0 = time.perf_counter_ns()
                if plan:
                    old = a.spacing; a.spacing = 1.2
                    # inline arrivals on the live bg (no epoch change in <15 s)
                    for i, p in enumerate(plan):
                        rid = f"prof{nm}-{i}"
                        pr = subprocess.Popen([PY, f"{SD}/arr_send.py", str(dport), str(p["L"]), "ids", rid, "0.8", "0" if unified else "1", "prof" + nm, str(i)], stdout=subprocess.PIPE, text=True)
                        t_s, nb = (int(x) for x in pr.stdout.readline().split()); pr.wait(timeout=60)
                        try: st = ctx.client.post_path(dport, "/abort_request", {"rid": rid})[0]
                        except Exception as e: st = repr(e)[:60]  # noqa: BLE001
                        arr_f.write(json.dumps({"phase": "prof_" + nm, "i": i, **p, "rid": rid, "t_send_ns": t_s, "bytes": nb, "abort": st}) + "\n"); arr_f.flush()
                        time.sleep(a.spacing)
                    a.spacing = old
                for p_ in ps: p_.wait(timeout=60)
                bg.stop(); bg.dump(); mk("prof_end", nm=nm); time.sleep(2)
        elif ph == "health_prefill":
            # prefill server: the same 32k/100k arrivals with only /health polled (no streaming client exists on a prefill server)
            hp = start_poll(XS.PREFILL_PORT, "prefill"); mk("hp_start"); time.sleep(3)
            for i, (Lx, pb) in enumerate([(32768, "ids")] * 4 + [(100000, "ids")] * 4):
                rid = f"pfh-{i}"
                pr = subprocess.Popen([PY, f"{SD}/arr_send.py", str(XS.PREFILL_PORT), str(Lx), pb, rid, "0.5", "1", "pfh", str(i)], stdout=subprocess.PIPE, text=True)
                t_s, nb = (int(x) for x in pr.stdout.readline().split()); pr.wait(timeout=60)
                try: st = ctx.client.post_path(XS.PREFILL_PORT, "/abort_request", {"rid": rid})[0]
                except Exception as e: st = repr(e)[:60]  # noqa: BLE001
                arr_f.write(json.dumps({"phase": "health_prefill", "i": i, "L": Lx, "kind": "accepted" if Lx < 66000 else "rejected_overlen", "rid": rid, "t_send_ns": t_s, "bytes": nb, "abort": st}) + "\n"); arr_f.flush()
                time.sleep(8.0 if Lx < 66000 else 3.0)
            hp.terminate(); mk("hp_end")
finally:
    for s in servers:
        s.stop()
    marks.close(); arr_f.close()
