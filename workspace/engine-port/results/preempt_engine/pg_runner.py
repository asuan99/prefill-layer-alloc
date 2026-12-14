#!/usr/bin/env python3
"""Runner of the Pb-engine correctness gate G0-G6 + pause/resume cost Job (rules: PG_RULES_2026-12-14.txt; pg_job.sh gates it).

  pg_runner.py plan
  pg_runner.py run --out RAW --py PYTHON --default-tree DIR --cache-root DIR [--boots B1,B3,...] [--budget-min X]

One SGLang server per boot (pg_spec.make_plan), serial requests / closed-batch scenarios, every scenario = one `trial`:
  flush_cache -> (decoders started and confirmed running in the server log) -> t0 -> requests at their delays -> join -> settle.
Per trial the runner stores the client records (token ids + logprobs, wall times), the slice of the server log between t0 and the end (ms stamps, forward_ct
indices), the slice of the preempt event JSONL, /metrics before/after.  Iteration times are NOT measured here: pg_analyze.py derives them from the log slice.
Nothing here prints the environment.  Every I/O object is injectable (tests).
"""
from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import pg_spec as S  # noqa: E402

_SECRET = re.compile(r"(TOKEN|SECRET|PASSWORD|CREDENTIAL|API_?KEY|^VESSL|^HF_TOKEN|^HUGGING)", re.I)
_DEC = re.compile(r"Decode batch.*?#running-req: (\d+)")
_LEAK = re.compile(S.LEAK_RX)
EXIT_OK, EXIT_SETUP, EXIT_BOOT, EXIT_ABORT = 0, 2, 17, 19


def dump(obj, path, indent=1):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=indent, sort_keys=True, default=str) + "\n")


# ------------------------------------------------------------------ server / client -------------------------------------------------
class ProcessServer:
    def __init__(self, name, cmd, env, log_path):
        self.name, self.cmd, self.log_path = name, list(cmd), Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)

    def alive(self):
        return self.proc.poll() is None

    def returncode(self):
        return self.proc.poll()

    def stop(self, grace=S.STOP_GRACE_S):
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=grace)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
        self._log.close()


class Client:
    def __init__(self, host=S.HOST, port=S.PORT):
        self.host, self.port = host, port

    def post(self, path, body, timeout=60.0):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def get(self, path, timeout=30.0):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()


class Ctx:
    def __init__(self, py, default_tree, cache_root, base_env=None, client=None, spawn=None, run_cmd=None, sleep=time.sleep, wall=time.time):
        self.py, self.default_tree, self.cache_root = py, default_tree, cache_root
        self.base_env = dict(os.environ if base_env is None else base_env)
        self.client = client or Client()
        self.spawn = spawn or (lambda name, cmd, env, log: ProcessServer(name, cmd, env, log))
        self.run_cmd = run_cmd or self._run_cmd
        self.sleep, self.wall = sleep, wall
        self.strict_tree = False          # main() sets True: a boot whose sglang import resolves to the wrong tree is BOOT_FAIL

    @staticmethod
    def _run_cmd(argv, timeout=60, env=None):
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
            return r.returncode, r.stdout + r.stderr
        except Exception as e:  # noqa: BLE001
            return 127, repr(e)


def server_env(ctx, boot, events_path, cache_dir) -> dict:
    """Job env minus secrets and every PDMUX_* knob, plus log stamps, per-boot caches, the tree selection and ONLY the boot's own PDMUX_PREEMPT_* env."""
    env = {k: v for k, v in ctx.base_env.items() if not _SECRET.search(k) and not k.startswith("PDMUX_")}
    env.update({"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "LANG": "C.UTF-8",
                "TRITON_CACHE_DIR": f"{cache_dir}/triton", "XDG_CACHE_HOME": f"{cache_dir}/xdg", "FLASHINFER_WORKSPACE_BASE": f"{cache_dir}/fi",
                "HF_MODULES_CACHE": f"{cache_dir}/hfm"})
    env.update(S.LOG_ENV)
    if boot["tree"] == "default":
        env["PYTHONPATH"] = ctx.default_tree + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    pe = boot["env"]
    if pe == "pb":
        env.update(S.pb_env(events_path))
    elif pe == "gate":
        env.update({"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_CONFIG": str(S.CONFIG_JSON), "PDMUX_PREEMPT_LOG": events_path,
                    "PDMUX_PREEMPT_THETA_G": str(S.GATE_THETA_G_S)})
    return env


# ------------------------------------------------------------------ helpers ----------------------------------------------------------
def parse_series(text: str, name: str):
    tot, seen = 0.0, False
    for ln in text.splitlines():
        if ln.startswith(name):
            try:
                tot += float(ln.rsplit(" ", 1)[1])
                seen = True
            except ValueError:
                pass
    return tot if seen else None


METRIC_NAMES = ("sglang:num_running_reqs", "sglang:num_queue_reqs", "sglang:num_used_tokens", "sglang:mamba_usage", "sglang:token_usage")


def metrics_snapshot(ctx) -> dict:
    try:
        st, body = ctx.client.get("/metrics")
        text = body.decode("utf-8", "replace")
        return {"wall": ctx.wall(), **{n: parse_series(text, n) for n in METRIC_NAMES}}
    except Exception as e:  # noqa: BLE001
        return {"wall": ctx.wall(), "error": f"{type(e).__name__}: {str(e)[:120]}"}


def request_body(spec: dict, tid: str) -> dict:
    tag = spec["tag"].replace("{tid}", tid)
    sp = {"temperature": 0, "max_new_tokens": spec["out"], "ignore_eos": True}
    if spec.get("slo") is not None:
        sp["custom_params"] = {"pdmux_ttft_slo_s": float(spec["slo"])}
    b = {"input_ids": S.prompt_ids(tag, spec["n"]), "sampling_params": sp, "rid": f"{tid}.{spec['name']}"}
    if spec.get("logprob"):
        b["return_logprob"] = True
    return b


def do_generate(ctx, spec: dict, tid: str) -> dict:
    rec = {"name": spec["name"], "rid": f"{tid}.{spec['name']}", "n": spec["n"], "out": spec["out"], "t_send": None, "t_end": None, "status": None, "error": None,
           "finish": None, "ids": None, "lp": None, "n_out": None}
    try:
        body = request_body(spec, tid)
        rec["t_send"] = ctx.wall()
        st, raw = ctx.client.post("/generate", body, timeout=S.REQUEST_TIMEOUT_S)
        rec["t_end"] = ctx.wall()
        rec["status"] = st
        if st != 200:
            rec["error"] = raw[:200].decode("utf-8", "replace")
            return rec
        obj = json.loads(raw)
        if isinstance(obj, list):
            obj = obj[0]
        mi = obj.get("meta_info") or {}
        fr = mi.get("finish_reason")
        rec["finish"] = (fr or {}).get("type") if isinstance(fr, dict) else fr
        rec["n_out"] = mi.get("completion_tokens")
        olp = mi.get("output_token_logprobs")
        if olp is not None:
            rec["lp"] = [x[0] for x in olp]
            rec["ids"] = [x[1] for x in olp]
        elif obj.get("output_ids") is not None:
            rec["ids"] = list(obj["output_ids"])
    except Exception as e:  # noqa: BLE001
        rec["t_end"] = rec["t_end"] or ctx.wall()
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return rec


def flush_cache(ctx, tries=15, wait=2.0) -> dict:
    res = {"ok": False, "tries": 0, "status": None}
    for k in range(tries):
        res["tries"] = k + 1
        try:
            st, _ = ctx.client.post("/flush_cache", {}, timeout=60.0)
            res["status"], res["ok"] = st, st == 200
        except Exception as e:  # noqa: BLE001
            res.update(status=None, ok=False, error=f"{type(e).__name__}: {str(e)[:100]}")
        if res["ok"]:
            break
        ctx.sleep(wait)
    return res


# ------------------------------------------------------------------ boot -------------------------------------------------------------
class Boot:
    def __init__(self, ctx, spec: dict, out: Path):
        self.ctx, self.spec, self.out = ctx, spec, Path(out)
        self.dir = self.out / "boots" / spec["id"]
        self.log_path = self.dir / "server.log"
        self.events_path = self.dir / "preempt_events.jsonl"
        self.srv = None
        self.facts = {}
        self.trials = []
        self.dead = False

    # -- log / event slices
    def log_size(self) -> int:
        try:
            return self.log_path.stat().st_size
        except OSError:
            return 0

    def log_text(self, a=0, b=None) -> str:
        with open(self.log_path, "rb") as fh:
            fh.seek(a)
            data = fh.read() if b is None else fh.read(max(0, b - a))
        return data.decode("utf-8", "replace")

    def events_between(self, t0, t1) -> list:
        rows = []
        try:
            for ln in self.events_path.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if t0 <= r.get("wall", 0) <= t1:
                    rows.append(r)
        except OSError:
            pass
        return rows

    def start(self) -> dict:
        ctx = self.ctx
        self.dir.mkdir(parents=True, exist_ok=True)
        cache = f"{ctx.cache_root}/{self.spec['id']}"
        env = server_env(ctx, self.spec, str(self.events_path), cache)
        argv = [ctx.py] + S.server_argv(self.spec["extra"])
        # tree check: which sglang does THIS env import?
        rc, out = ctx.run_cmd([ctx.py, "-c", "import sglang,sys;print(sglang.__file__)"], timeout=120, env=env)
        self.facts["sglang_file"] = out.strip().splitlines()[-1] if out.strip() else ""
        self.facts["sglang_import_rc"] = rc
        rc2, smi = ctx.run_cmd(["nvidia-smi", "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active",
                                "--format=csv,noheader"], timeout=30)
        self.facts["smi_start"] = smi.strip()
        want_default = self.spec["tree"] == "default"
        got_default = "tree_default" in self.facts["sglang_file"]
        self.facts["tree_ok"] = (want_default == got_default) and rc == 0
        if ctx.strict_tree and not self.facts["tree_ok"]:
            self.facts.update(ready=False, ready_reason=f"TREE_MISMATCH want={self.spec['tree']} got={self.facts['sglang_file']}", boot_s=0.0)
            dump({"spec": self.spec, "facts": self.facts}, self.dir / "boot.json")
            return self.facts
        self.srv = ctx.spawn(self.spec["id"], argv, env, str(self.log_path))
        t_start = ctx.wall()
        why = ""
        while True:
            txt = self.log_text() if self.log_path.exists() else ""
            if S.READY_MARK in txt:
                break
            if not self.srv.alive():
                why = f"DIED rc={self.srv.returncode()}"
                break
            if ctx.wall() - t_start > S.BOOT_TIMEOUT_S:
                why = "TIMEOUT"
                break
            ctx.sleep(2.0)
        txt = self.log_text() if self.log_path.exists() else ""
        f = self.facts
        f.update({"ready": not why, "ready_reason": why or "READY", "boot_s": ctx.wall() - t_start})
        for k, rx in (("max_total_num_tokens", r"max_total_num_tokens=(\d+)"), ("chunked_prefill_size", r"chunked_prefill_size=(-?\d+)"),
                      ("max_prefill_tokens", r"max_prefill_tokens=(\d+)"), ("context_len", r"context_len=(\d+)"),
                      ("max_running_requests", r"max_running_requests=(\d+)")):
            m = re.findall(rx, txt)
            f[k] = int(m[-1]) if m else None
        f["cuda_graph_captured"] = "Capture cuda graph end" in txt
        m = re.search(r"server_args=(.*)", txt)
        f["server_args_line"] = m.group(1)[:3000] if m else None
        f["disable_overlap_in_args"] = bool(m and "disable_overlap_schedule=True" in m.group(1))
        f["boot_has_preempt_event"] = self.events_path.exists()
        dump({"spec": self.spec, "facts": f}, self.dir / "boot.json")
        return f

    def alive(self) -> bool:
        return self.srv is not None and self.srv.alive()

    def stop(self):
        if self.srv is None:
            return
        try:
            rc, smi = self.ctx.run_cmd(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader"], timeout=30)
            self.facts["smi_end"] = smi.strip()
        except Exception:  # noqa: BLE001
            pass
        if self.srv is not None:
            self.srv.stop()
        dump({"spec": self.spec, "facts": self.facts, "n_trials": len(self.trials)}, self.dir / "boot.json")

    # -- one trial
    def wait_decoders(self, off, n, timeout=90.0) -> bool:
        t0 = self.ctx.wall()
        while self.ctx.wall() - t0 < timeout:
            txt = self.log_text(off)
            runs = [int(x) for x in _DEC.findall(txt)]
            if len(runs) >= 3 and max(runs[-3:]) >= n:
                return True
            if not self.alive():
                return False
            self.ctx.sleep(0.1)
        return False

    def settle(self, timeout=120.0) -> dict:
        """Idle = /flush_cache answers 200 (SGLang answers 400 while any request is pending).  The metrics snapshot is taken BEFORE the flush (flush resets the pools)."""
        ctx = self.ctx
        snap = metrics_snapshot(ctx)
        ctx.sleep(0.3)
        t0 = ctx.wall()
        aborted = False
        while ctx.wall() - t0 < timeout:
            try:
                st, _ = ctx.client.post("/flush_cache", {}, timeout=60.0)
                if st == 200:
                    return {"ok": True, "aborted_all": aborted, "snap": snap}
            except Exception:  # noqa: BLE001
                pass
            if ctx.wall() - t0 > timeout / 3 and not aborted:
                try:
                    ctx.client.post("/abort_request", {"rid": "", "abort_all": True}, timeout=30.0)
                except Exception:  # noqa: BLE001
                    pass
                aborted = True
            ctx.sleep(0.5)
        return {"ok": False, "aborted_all": aborted, "snap": snap}

    def run_trial(self, tid: str, cell: dict, reqs: list, decoders: dict | None = None, abort_at: dict | None = None) -> dict:
        """reqs: [{name, tag, n, out, delay, slo?, logprob?}], decoders: {n, out}; abort_at: {name: seconds after t0} (client-side /abort_request by rid)."""
        ctx = self.ctx
        tr = {"tid": tid, "boot": self.spec["id"], "cell": cell, "reqs": [], "decoders_n": (decoders or {}).get("n", 0), "valid_run": True, "problems": []}
        if not self.alive():
            tr.update(valid_run=False, problems=["server not alive before the trial"])
            self.trials.append(tr)
            return tr
        tr["flush"] = flush_cache(ctx)
        if not tr["flush"]["ok"]:
            tr["problems"].append("flush_cache failed")
        dthreads, drecs = [], []
        dec_off = self.log_size()
        if decoders and decoders["n"] > 0:
            for i in range(decoders["n"]):
                spec = {"name": f"D{i}", "tag": f"dec-{i}", "n": S.D_PROMPT, "out": decoders["out"]}
                th = threading.Thread(target=lambda sp=spec: drecs.append(do_generate(ctx, sp, tid)), daemon=True)
                th.start()
                dthreads.append(th)
            if not self.wait_decoders(dec_off, decoders["n"]):
                tr["problems"].append("decoders not confirmed running")
        rc, smi = ctx.run_cmd(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader"], timeout=20)
        tr["smi"] = smi.strip()
        tr["metrics_before"] = metrics_snapshot(ctx)
        off0 = self.log_size()
        t0 = ctx.wall()
        threads, recs = [], {}

        def go(spec):
            if spec.get("delay", 0) > 0:
                ctx.sleep(max(0.0, t0 + spec["delay"] - ctx.wall()))
            recs[spec["name"]] = do_generate(ctx, spec, tid)

        for spec in reqs:
            th = threading.Thread(target=go, args=(spec,), daemon=True)
            th.start()
            threads.append(th)
        for name, dt in (abort_at or {}).items():
            def ab(name=name, dt=dt):
                ctx.sleep(max(0.0, t0 + dt - ctx.wall()))
                try:
                    st, _ = ctx.client.post("/abort_request", {"rid": f"{tid}.{name}"}, timeout=30.0)
                    tr.setdefault("aborts", []).append({"name": name, "t": ctx.wall(), "status": st})
                except Exception as e:  # noqa: BLE001
                    tr.setdefault("aborts", []).append({"name": name, "error": str(e)[:100]})
            th = threading.Thread(target=ab, daemon=True)
            th.start()
            threads.append(th)
        deadline = ctx.wall() + 900
        for th in threads:
            th.join(timeout=max(0.0, deadline - ctx.wall()))
        t_reqs_done = ctx.wall()
        if decoders and decoders["n"] > 0:
            try:
                ctx.client.post("/abort_request", {"rid": "", "abort_all": True}, timeout=30.0)
            except Exception:  # noqa: BLE001
                pass
            for th in dthreads:
                th.join(timeout=60.0)
        tr["settle"] = self.settle()
        tr["metrics_after"] = tr["settle"]["snap"]
        t1 = ctx.wall()
        ctx.sleep(0.3)
        off1 = self.log_size()
        tr["t0"], tr["t_reqs_done"], tr["t1"] = t0, t_reqs_done, t1
        tr["reqs"] = [recs.get(s["name"]) or {"name": s["name"], "error": "no record"} for s in reqs]
        tr["decoder_recs"] = [{k: r.get(k) for k in ("status", "error", "finish", "n_out")} for r in drecs]
        tr["events"] = self.events_between(t0 - 0.5, t1 + 1.0)
        text = self.log_text(off0, off1)
        tr["log_lines"] = text.count("\n")
        tr["leak_hits"] = len(_LEAK.findall(text))
        tr["alive_after"] = self.alive()
        if not tr["alive_after"]:
            tr["problems"].append("server died during the trial")
            self.dead = True
        for r in tr["reqs"]:
            if r.get("error") or r.get("status") != 200:
                tr["problems"].append(f"request {r.get('name')}: {r.get('error') or r.get('status')}")
        tdir = self.dir / "trials"
        tdir.mkdir(parents=True, exist_ok=True)
        with gzip.open(tdir / f"{tid}.log.gz", "wt") as fh:
            fh.write(text)
        dump(tr, tdir / f"{tid}.json", indent=None)
        self.trials.append(tr)
        return tr


# ------------------------------------------------------------------ programs ---------------------------------------------------------
def L_spec(n, out=S.L_OUT_G, logprob=False, slo=None, tag=None):
    return {"name": "L", "tag": tag or f"L-{n}", "n": n, "out": out, "delay": 0.0, "logprob": logprob, "slo": slo}


def S_spec(cfg, n, name="S", delay=S.S_DELAY_S, out=1, logprob=False, unique=False):
    return {"name": name, "tag": f"S-{n}" + ("-{tid}" if unique else ""), "n": n, "out": out, "delay": delay, "slo": S.s_slo(cfg, n), "logprob": logprob}


def run_warm(b, cfg, park: bool):
    """Warm-up (discarded: phase 'warm' never enters a label): single requests of every length the boot will see, then the park scenarios and a 16-decoder trial."""
    small = "--max-total-tokens" in b.spec["extra"]
    lens = (1024, 8192, 32768) if small else S.G0_LENGTHS
    for n in lens:
        if b.dead:
            return
        b.run_trial(f"warm-n{n}", {"phase": "warm", "n": n}, [{"name": "X", "tag": f"g0-{n}", "n": n, "out": S.G0_OUT, "delay": 0.0, "logprob": True}])
    if park and not small:
        for i in range(2):
            b.run_trial(f"warm-park{i}", {"phase": "warm"}, [L_spec(S.L_LEN_G, logprob=True), S_spec(cfg, S.S_PARK_LEN, logprob=True)])
        b.run_trial("warm-dec16", {"phase": "warm"}, [L_spec(16384), S_spec(cfg, S.S_YIELD_LEN, unique=True)], decoders={"n": 16, "out": S.D_OUT_COST})
    if park and small:
        b.run_trial("warm-park0", {"phase": "warm"}, [L_spec(S.L_LEN_G, logprob=True), S_spec(cfg, S.S_PARK_LEN, logprob=True)])


def run_g0(b, prefix):
    for p in range(1, S.G0_PASSES + 1):
        for n in S.G0_LENGTHS:
            if b.dead:
                return
            b.run_trial(f"{prefix}-n{n}-p{p}", {"phase": prefix, "n": n, "pass": p}, [{"name": "X", "tag": f"g0-{n}", "n": n, "out": S.G0_OUT, "delay": 0.0, "logprob": True}])


def run_g2(b, cfg, rng):
    items = [("ref", i) for i in range(S.REPS_G)] + [("test", i) for i in range(S.REPS_G)] + [("sref", i) for i in range(S.REPS_G)]
    rng.shuffle(items)
    for kind, i in items:
        if b.dead:
            return
        if kind == "ref":
            b.run_trial(f"g2-ref{i}", {"phase": "g2", "kind": "ref"}, [L_spec(S.L_LEN_G, logprob=True)])
        elif kind == "sref":
            b.run_trial(f"g2-sref{i}", {"phase": "g2", "kind": "sref"}, [S_spec(cfg, S.S_PARK_LEN, delay=0.0, logprob=True)])
        else:
            b.run_trial(f"g2-test{i}", {"phase": "g2", "kind": "test"}, [L_spec(S.L_LEN_G, logprob=True), S_spec(cfg, S.S_PARK_LEN, logprob=True)])


def run_g3(b, cfg, rng):
    items = [("ref", i) for i in range(S.REPS_G)] + [("test", i) for i in range(S.REPS_G)]
    rng.shuffle(items)
    dec = {"n": S.G3_DECODERS, "out": S.D_OUT_G3}
    for kind, i in items:
        if b.dead:
            return
        reqs = [L_spec(S.L_LEN_G, logprob=True)] + ([S_spec(cfg, S.S_PARK_LEN, logprob=True)] if kind == "test" else [])
        b.run_trial(f"g3-{kind}{i}", {"phase": "g3", "kind": kind}, reqs, decoders=dec)


def run_g4(b, cfg):
    for i in range(S.REPS_G):
        if b.dead:
            return
        b.run_trial(f"g4-yield{i}", {"phase": "g4", "kind": "yield"}, [L_spec(S.L_LEN_G, logprob=True), S_spec(cfg, S.S_YIELD_LEN, logprob=True)])


def run_k1(b, cfg):
    for i in range(S.REPS_G):
        if b.dead:
            return
        b.run_trial(f"k1-{i}", {"phase": "k1"}, [L_spec(S.L_LEN_G), S_spec(cfg, S.S_LONG_LEN, name="S1", delay=0.4),
                                                S_spec(cfg, S.S_PARK_LEN, name="S2", delay=1.5)])


def run_abort(b, cfg):
    for i in range(2):
        if b.dead:
            return
        b.run_trial(f"abort-{i}", {"phase": "abort"}, [L_spec(S.L_LEN_G), S_spec(cfg, S.S_LONG_LEN, delay=0.4)], abort_at={"L": 2.0})
        try:
            st, body = b.ctx.client.get("/get_server_info")
            dump({"status": st, "body": json.loads(body)}, b.dir / "trials" / f"abort-{i}.server_info.json")
        except Exception:  # noqa: BLE001
            pass


def run_g5a(b, cfg, rng):
    items = [("ref", 0), ("test", 0), ("test", 1), ("test", 2)]
    for kind, i in items:
        if b.dead:
            return
        reqs = [L_spec(S.L_LEN_G, logprob=True)] + ([S_spec(cfg, S.S_PARK_LEN, logprob=True)] if kind == "test" else [])
        b.run_trial(f"g5a-{kind}{i}", {"phase": "g5a", "kind": kind}, reqs)


def run_g6(b):
    for i in range(S.REPS_G):
        if b.dead:
            return
        flood = [{"name": f"F{j}", "tag": f"flood-{j}", "n": S.GATE_FLOOD_LEN, "out": 1, "delay": 0.3} for j in range(S.GATE_FLOOD_N)]
        b.run_trial(f"g6-{i}", {"phase": "g6"}, flood, decoders={"n": S.G3_DECODERS, "out": 300})


def cost_trial(b, cfg, cell, rep, tag):
    L, dw, D = cell["L"], cell["dwell"], cell["D"]
    reqs = [L_spec(L, logprob=False, slo=S.L_SLO_S)]
    if dw != "ctrl":
        reqs.append(S_spec(cfg, S.COST_DWELL[dw], unique=True))
    return b.run_trial(f"{tag}-L{L}-{dw}-D{D}-r{rep}", {"phase": tag, "L": L, "dwell": dw, "D": D, "rep": rep}, reqs,
                       decoders={"n": D, "out": S.D_OUT_COST} if D else None)


def run_cost(b, cfg, rounds, tag, elapsed_min, budget_min):
    done = []
    for r, cells in enumerate(rounds, 1):
        if elapsed_min() > budget_min:
            done.append({"round": r, "skipped": "BUDGET"})
            continue
        for cell in cells:
            if b.dead:
                done.append({"round": r, "skipped": "SERVER_DEAD"})
                return done
            cost_trial(b, cfg, cell, r, tag)
        done.append({"round": r, "ran": len(cells)})
    return done


def run_boot(ctx, spec, out, plan, cfg, t_job, budget_min, rng) -> dict:
    b = Boot(ctx, spec, out)
    res = {"id": spec["id"], "status": "OK", "notes": []}
    elapsed = lambda: (ctx.wall() - t_job) / 60.0  # noqa: E731
    for attempt in (1, 2):
        f = b.start()
        if f["ready"]:
            break
        res["notes"].append(f"boot attempt {attempt}: {f['ready_reason']}")
        b.stop()
        b = Boot(ctx, spec, out)
    else:
        res["status"] = "BOOT_FAIL"
        return res
    try:
        run_warm(b, cfg, park=spec["env"] == "pb")
        for step in spec["program"]:
            if b.dead:
                res["notes"].append(f"server died before step {step}")
                res["status"] = "INCOMPLETE"
                break
            if step == "g0":
                run_g0(b, "g0")
            elif step == "g1":
                run_g0(b, "g1")
            elif step == "g2":
                run_g2(b, cfg, rng)
            elif step == "g3":
                run_g3(b, cfg, rng)
            elif step == "g4":
                run_g4(b, cfg)
            elif step == "k1":
                run_k1(b, cfg)
            elif step == "abort":
                run_abort(b, cfg)
            elif step == "g5a":
                run_g5a(b, cfg, rng)
            elif step == "g6":
                run_g6(b)
            elif step in ("cost_A", "cost_B", "off_ctrl"):
                res[step] = run_cost(b, cfg, plan["rounds"][step], step, elapsed, budget_min)
        if b.dead:
            res["status"] = "INCOMPLETE"
    finally:
        ctx.sleep(3.0)                                  # let the strict idle memory check run before the server is stopped
        b.stop()
    res["n_trials"] = len(b.trials)
    return res


def run_job(ctx, out: Path, boots=None, budget_min=S.BUDGET_MIN) -> int:
    plan = S.make_plan()
    cfg = S.load_config()
    out = Path(out)
    dump(plan, out / "PLAN.json")
    rng = random.Random(f"{S.SEED}:run")
    t_job = ctx.wall()
    results = []
    for spec in plan["boots"]:
        if boots and spec["id"] not in boots:
            continue
        results.append(run_boot(ctx, spec, out, plan, cfg, t_job, budget_min, rng))
        dump({"boots": results, "elapsed_min": (ctx.wall() - t_job) / 60.0}, out / "PROGRESS.json")
    dump({"boots": results, "elapsed_min": (ctx.wall() - t_job) / 60.0, "plan_sha": S.sha(plan)}, out / "RUN_DONE.json")
    return EXIT_OK if all(r["status"] in ("OK",) for r in results) else EXIT_BOOT if any(r["status"] == "BOOT_FAIL" for r in results) else EXIT_ABORT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--py", required=True)
    r.add_argument("--default-tree", required=True)
    r.add_argument("--cache-root", required=True)
    r.add_argument("--boots", default="")
    r.add_argument("--budget-min", type=float, default=S.BUDGET_MIN)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        p = S.make_plan()
        print(json.dumps({"boots": [{"id": b["id"], "tree": b["tree"], "program": b["program"]} for b in p["boots"]],
                          "rounds": {k: [len(r) for r in v] for k, v in p["rounds"].items()}, "sha": S.sha(p)}))
        return 0
    ctx = Ctx(a.py, a.default_tree, a.cache_root)
    ctx.strict_tree = True
    return run_job(ctx, Path(a.out), [x for x in a.boots.split(",") if x] or None, a.budget_min)


if __name__ == "__main__":
    sys.exit(main())
