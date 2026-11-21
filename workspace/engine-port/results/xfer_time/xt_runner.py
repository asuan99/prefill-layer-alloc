#!/usr/bin/env python3
"""Runner of the KV 전달 시간 Job (PREREG_XFER_TIME rev0, NOT SEALED; xt_job.sh gates it).

  xt_runner.py plan
  xt_runner.py run --out RAW_DIR --py PYTHON --variant-dir DIR --cache-root DIR

Per boot: start prefill (GPU 0) + decode (GPU 1) through `engine_tree.py boot` (pristine SGLang tree, no PDMUX_* knob) -> wait for
the ready line in both logs -> boot facts -> the boot's request list, one request at a time (closed loop, concurrency 1):
  scrape prefill /metrics, POST the same prompt to prefill (non-stream) and decode (stream) with one bootstrap room, scrape again.
Every request: liveness of both server processes is checked; a dead process / error / timeout ends the attempt as INVALID and the
boot restarts once (BOOT_ATTEMPTS).  Attempt directories are kept: raw/boots/<boot_id>.attempt<k>/.
A gate (Nano: unified server vs disaggregated greedy tokens, per path) runs first; a path that fails it is marked INVALID in
gate.json (the analysis honours it); the Job continues.
Nothing here prints the environment.  All I/O objects are injectable (tests/test_xfer_time_runner.py).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import xt_spec as S  # noqa: E402

ENG = S.ENG


# ------------------------------------------------------------------ prometheus text -----------------------------------------
_LAB = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_prom(text: str) -> list:
    """[(name, {label: value}, float)] for every sample line (comments skipped, unparsable lines ignored)."""
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        head, _, val = ln.rpartition(" ")
        if not head:
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        if "{" in head:
            name, _, rest = head.partition("{")
            labels = dict(_LAB.findall(rest))
        else:
            name, labels = head, {}
        out.append((name, labels, v))
    return out


def hist_totals(samples: list, base: str, by: str = "") -> dict:
    """{label value of `by` ('' when by is empty): [sum, count]} of histogram `base`, summed over every other label."""
    tot = {}
    for name, lab, v in samples:
        if name not in (base + "_sum", base + "_count"):
            continue
        k = lab.get(by, "") if by else ""
        e = tot.setdefault(k, [0.0, 0.0])
        e[0 if name.endswith("_sum") else 1] += v
    return tot


def snapshot_from_text(text: str) -> dict:
    s = parse_prom(text)
    x = hist_totals(s, S.XFER_METRIC).get("", [0.0, 0.0])
    return {"xfer": list(x), "stages": hist_totals(s, S.STAGE_METRIC, by="stage")}


def snapshot_delta(a: dict, b: dict) -> dict:
    """After minus before.  xfer = [d_sum_ms, d_count]; stages = {stage: [d_sum_s, d_count]} for stages whose count moved."""
    st = {}
    for k, (s1, c1) in b["stages"].items():
        s0, c0 = a["stages"].get(k, (0.0, 0.0))
        if c1 - c0 != 0 or s1 - s0 != 0:
            st[k] = [s1 - s0, c1 - c0]
    return {"xfer": [b["xfer"][0] - a["xfer"][0], b["xfer"][1] - a["xfer"][1]], "stages": st}


# ------------------------------------------------------------------ http ------------------------------------------------------
class HttpClient:
    def __init__(self, host=S.HOST):
        self.host = host

    def get(self, port, path, timeout=30.0) -> str:
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("GET", path)
            r = c.getresponse()
            body = r.read().decode("utf-8", "replace")
            if r.status != 200:
                raise RuntimeError(f"GET {path} -> {r.status}")
            return body
        finally:
            c.close()

    def post(self, port, body: dict, timeout=S.REQUEST_TIMEOUT_S) -> tuple:
        """Non-stream /generate -> (seconds, parsed json)."""
        t0 = time.perf_counter()
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("POST", "/generate", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            raw = r.read()
            if r.status != 200:
                raise RuntimeError(f"POST /generate -> {r.status}: {raw[:200]!r}")
            return time.perf_counter() - t0, json.loads(raw)
        finally:
            c.close()

    def stream(self, port, body: dict, timeout=S.REQUEST_TIMEOUT_S) -> tuple:
        """Stream /generate -> (ttft_s, e2e_s, last json).  SGLang's stream chunks carry cumulative output_ids."""
        b = dict(body)
        b["stream"] = True
        t0 = time.perf_counter()
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("POST", "/generate", json.dumps(b), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"POST /generate(stream) -> {r.status}: {r.read()[:200]!r}")
            ttft, last = None, None
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                obj = json.loads(payload)
                if "error" in obj:
                    raise RuntimeError(f"stream error: {str(obj['error'])[:200]}")
                if ttft is None:
                    ttft = time.perf_counter() - t0
                last = obj
            if last is None:
                raise RuntimeError("empty stream")
            return ttft, time.perf_counter() - t0, last
        finally:
            c.close()


# ------------------------------------------------------------------ processes ----------------------------------------------------
class ProcessServer:
    def __init__(self, name, cmd, env, log_path):
        self.name, self.cmd, self.log_path = name, list(cmd), Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)

    def alive(self) -> bool:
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

    def log_tail(self, n=25) -> list:
        try:
            return self.log_path.read_text(errors="replace").splitlines()[-n:]
        except OSError:
            return []


class Ctx:
    """Everything the runner touches outside itself; tests replace the members."""

    def __init__(self, py, variant_dir, cache_root, base_env=None, client=None, spawn=None, run_cmd=None,
                 sleep=time.sleep, now=time.monotonic, engine_tree=True, project_root=None):
        self.py, self.variant_dir, self.cache_root = py, variant_dir, cache_root
        self.base_env = dict(os.environ if base_env is None else base_env)
        self.client = client or HttpClient()
        self.spawn = spawn or self._spawn
        self.run_cmd = run_cmd or self._run_cmd
        self.sleep, self.now = sleep, now
        self.engine_tree = engine_tree
        self.project_root = project_root or str(ENG.parent.parent)

    @staticmethod
    def _run_cmd(argv, timeout=60):
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
            return r.returncode, r.stdout
        except Exception as e:  # noqa: BLE001
            return 127, repr(e)

    def _spawn(self, name, argv, env, log_path, stamp_path):
        """Server process = engine_tree.py boot (pristine tree) exec'ing `python -m sglang.launch_server ...`."""
        cmd = [self.py] + argv
        if self.engine_tree:
            env = dict(env)
            env.update({"PDMUX_ENGINE_TREE": os.environ.get("PDMUX_XFER_ENGINE_TREE", "pristine"),
                        "PDMUX_PROJECT_ROOT": self.project_root,
                        "PDMUX_ROOT": self.base_env.get("PDMUX_OPT", "/opt/pdmux")})
            cmd = ["python3", "-I", "-S", str(ENG / "scripts" / "vessl" / "engine_tree.py"), "boot", "--stamp", str(stamp_path), "--"] + cmd
        return ProcessServer(name, cmd, env, log_path)


# ------------------------------------------------------------------ boot facts ------------------------------------------------------
_FACTS = {"max_total_num_tokens": re.compile(r"max_total_num_tokens=(\d+)"),
          "max_running_requests": re.compile(r"max_running_requests=(\d+)"),
          "context_len": re.compile(r"context_len=(\d+)"),
          "max_mamba_cache_size": re.compile(r"max_mamba_cache_size: (\d+)"),
          "available_gpu_mem_gb": re.compile(r"available_gpu_mem=([\d.]+) GB"),
          "load_weight_s": re.compile(r"Load weight end\. elapsed=([\d.]+) s"),
          "cuda_graph_s": re.compile(r"Capture cuda graph end\. Time elapsed: ([\d.]+) s")}


def parse_boot_log(text: str) -> dict:
    out = {}
    for k, rx in _FACTS.items():
        m = rx.findall(text)
        if m:
            out[k] = float(m[-1]) if "." in m[-1] else int(m[-1])
    out["ready"] = S.READY_MARK in text
    return out


def smi_snapshot(ctx) -> dict:
    rc, out = ctx.run_cmd(["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active",
                           "--format=csv,noheader"])
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rc": rc, "rows": out.strip().splitlines()}


def wait_ready(ctx, servers, timeout=S.BOOT_TIMEOUT_S) -> str:
    """'' when every server's log has the ready line; else a reason (DIED:<name>:<rc> / TIMEOUT)."""
    t0 = ctx.now()
    while True:
        if all(S.READY_MARK in s.log_path.read_text(errors="replace") for s in servers):
            return ""
        for s in servers:
            if not s.alive():
                return f"DIED:{s.name}:{s.returncode()}"
        if ctx.now() - t0 > timeout:
            return "TIMEOUT"
        ctx.sleep(2.0)


# ------------------------------------------------------------------ one request ----------------------------------------------------
def room_of(boot_id: str, attempt: int, seq: int) -> int:
    return int(hashlib.sha256(f"{boot_id}:{attempt}:{seq}".encode()).hexdigest()[:15], 16)


def do_request(ctx, boot, attempt, seq, req) -> dict:
    ids = S.make_prompt(req["L"], req["tag"], req["k"])
    sp = {"temperature": 0, "max_new_tokens": req["out_tokens"], "ignore_eos": True}
    rec = {"boot_id": boot["boot_id"], "attempt": attempt, "seq": seq, "phase": req["phase"], "L": req["L"], "k": req["k"],
           "tag": req["tag"], "in_tokens": len(ids), "out_requested": req["out_tokens"], "t_send_utc": time.time()}
    if boot["mode"] == "unified":
        ttft, e2e, last = ctx.client.stream(S.UNIFIED_PORT, {"input_ids": ids, "sampling_params": sp})
        rec.update({"decode_ttft_s": ttft, "decode_e2e_s": e2e, "prefill_resp_s": None})
        out = last.get("output_ids", [])
    else:
        m0 = snapshot_from_text(ctx.client.get(S.PREFILL_PORT, "/metrics"))
        body = {"input_ids": ids, "sampling_params": sp, "bootstrap_host": S.HOST, "bootstrap_port": S.BOOTSTRAP_PORT,
                "bootstrap_room": room_of(boot["boot_id"], attempt, seq)}
        with cf.ThreadPoolExecutor(2) as ex:
            fp = ex.submit(ctx.client.post, S.PREFILL_PORT, body)
            fd = ex.submit(ctx.client.stream, S.DECODE_PORT, body)
            tp, _ = fp.result()
            ttft, e2e, last = fd.result()
        m1 = snapshot_from_text(ctx.client.get(S.PREFILL_PORT, "/metrics"))
        d = snapshot_delta(m0, m1)
        rec.update({"decode_ttft_s": ttft, "decode_e2e_s": e2e, "prefill_resp_s": tp,
                    "kv_xfer_ms": d["xfer"][0], "kv_xfer_count": d["xfer"][1], "stages": d["stages"]})
        out = last.get("output_ids", [])
    rec["out_tokens"] = len(out)
    rec["out_ids"] = out if req["phase"] == "gate" else None
    rec["out_sha"] = S.ids_sha(out)
    return rec


# ------------------------------------------------------------------ one boot attempt -----------------------------------------------
def run_boot_attempt(ctx, boot, bdir: Path, attempt: int) -> dict:
    bdir = Path(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    roles = ["unified"] if boot["mode"] == "unified" else ["prefill", "decode"]
    env_base = S.server_env(ctx.base_env, boot["path"], "")
    servers, result = [], {"boot_id": boot["boot_id"], "attempt": attempt, "status": "OK", "reason": "", "n_total": len(boot["requests"]), "n_done": 0}
    clk = []
    try:
        for r in roles:
            root = f"{ctx.cache_root}/{boot['boot_id']}.a{attempt}/{r}"
            env = S.server_env(ctx.base_env, boot["path"], root)
            servers.append(ctx.spawn(r, S.server_argv(r, boot["model"], ctx.variant_dir), env, bdir / f"{r}.log", bdir / f"engine_tree_{r}.json"))
            if r == "prefill":
                ctx.sleep(3.0)
        clk.append({"at": "boot_start", **smi_snapshot(ctx)})
        why = wait_ready(ctx, servers)
        facts = {r: parse_boot_log((bdir / f"{r}.log").read_text(errors="replace")) for r in roles}
        (bdir / "boot.json").write_text(json.dumps({"boot_id": boot["boot_id"], "attempt": attempt, "model": boot["model"], "path": boot["path"],
                                                    "mode": boot["mode"], "facts": facts, "env_path_names": {k: env_base.get(k) for k in S.PATH_ENV_NAMES if k in env_base},
                                                    "ready_reason": why or "READY"}, indent=1, sort_keys=True) + "\n")
        if why:
            result.update(status="BOOT_FAIL", reason=why)
            return result
        if boot["mode"] == "disagg":                                  # audit M2: the decode pool must hold >= 64 Mamba slots
            mm = facts["decode"].get("max_mamba_cache_size")
            if mm is None or mm < S.MIN_DECODE_MAMBA:
                result.update(status="BOOT_INVALID", reason=f"decode max_mamba_cache_size={mm} < {S.MIN_DECODE_MAMBA}")
                return result
        clk.append({"at": "ready", **smi_snapshot(ctx)})
        prev_L, bad_L = None, []
        with open(bdir / "requests.jsonl", "w") as fh:
            for seq, req in enumerate(boot["requests"]):
                if req["L"] in bad_L:                                 # audit M3: a length with an error is void; the next length goes on
                    continue
                if prev_L is not None and req["L"] != prev_L and req["phase"] == "len_warm":
                    clk.append({"at": f"after_L{prev_L}", **smi_snapshot(ctx)})
                if req["phase"] in ("len_warm", "meas"):
                    prev_L = req["L"]
                try:
                    rec = do_request(ctx, boot, attempt, seq, req)
                    rec["error"] = None
                except Exception as e:  # noqa: BLE001
                    rec = {"boot_id": boot["boot_id"], "attempt": attempt, "seq": seq, "phase": req["phase"], "L": req["L"], "k": req["k"],
                           "tag": req["tag"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
                dead = [s.name for s in servers if not s.alive()]
                rec["alive_prefill"] = all(s.alive() for s in servers if s.name in ("prefill", "unified"))
                rec["alive_decode"] = all(s.alive() for s in servers if s.name == "decode") if boot["mode"] == "disagg" else None
                if not rec["error"] and rec.get("out_tokens") != req["out_tokens"]:
                    rec["error"] = f"OUT_TOKENS {rec.get('out_tokens')} != {req['out_tokens']}"
                fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
                fh.flush()
                if dead:
                    result.update(status="DEAD", reason=f"process dead: {dead}", at_seq=seq, at_L=req["L"],
                                  log_tail={s.name: s.log_tail() for s in servers})
                    return result
                if rec["error"]:
                    if req["phase"] in ("len_warm", "meas"):          # servers alive: only this length is void
                        bad_L.append(req["L"])
                        result.setdefault("invalid_lengths", []).append({"L": req["L"], "seq": seq, "reason": rec["error"]})
                        continue
                    result.update(status="ERROR", reason=rec["error"], at_seq=seq, at_L=req["L"], log_tail={s.name: s.log_tail() for s in servers})
                    return result
                result["n_done"] = seq + 1
        clk.append({"at": "end", **smi_snapshot(ctx)})
        return result
    finally:
        for s in servers:
            s.stop()
        (bdir / "clk_snapshots.json").write_text(json.dumps(clk, indent=1) + "\n")
        (bdir / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n")


def run_boot(ctx, boot, out: Path, attempts=S.BOOT_ATTEMPTS) -> dict:
    log = []
    for k in range(attempts):
        r = run_boot_attempt(ctx, boot, Path(out) / "boots" / f"{boot['boot_id']}.attempt{k}", k)
        log.append({"attempt": k, "status": r["status"], "reason": r["reason"], "n_done": r["n_done"],
                    "invalid_lengths": [x["L"] for x in r.get("invalid_lengths", [])]})
        if r["status"] == "OK":
            return {"boot_id": boot["boot_id"], "status": "done", "attempts": log}
    return {"boot_id": boot["boot_id"], "status": "INCOMPLETE", "attempts": log}


# ------------------------------------------------------------------ gate ------------------------------------------------------------
def _gate_out(out: Path, boot_id: str, attempt: int) -> dict:
    p = Path(out) / "boots" / f"{boot_id}.attempt{attempt}" / "requests.jsonl"
    d = {}
    if p.exists():
        for ln in p.read_text().splitlines():
            r = json.loads(ln)
            if r.get("phase") == "gate" and not r.get("error"):
                d[f"{r['L']}:{r['k']}"] = r.get("out_ids")
    return d


def compare_gate(ref: dict, got: dict, want_keys) -> dict:
    miss = [k for k in want_keys if k not in ref or k not in got]
    bad = [k for k in want_keys if k in ref and k in got and ref[k] != got[k]]
    n_ok = sum(1 for k in want_keys if k in ref and k in got and ref[k] == got[k])
    status = "PASS" if (not miss and not bad) else ("FAIL" if bad else "ERROR")
    return {"status": status, "n": len(want_keys), "n_equal": n_ok, "mismatch": bad, "missing": miss}


def run_gate(ctx, plan, out: Path) -> dict:
    want = S.gate_keys()
    res, ref = {}, None
    done = {}
    for b in plan["gate"]:
        done[b["boot_id"]] = run_boot(ctx, b, out)
    ok_att = lambda bid: next((a["attempt"] for a in reversed(done[bid]["attempts"]) if a["status"] == "OK"), None)  # noqa: E731
    uni = f"{S.JOB}_gate_unified"
    a = ok_att(uni)
    ref = _gate_out(out, uni, a) if a is not None else None
    for p in S.PATHS:
        bid = f"{S.JOB}_gate_{p}"
        a = ok_att(bid)
        if ref is None:
            res[p] = {"status": "ERROR", "reason": "unified reference boot did not complete", "n": len(want)}
        elif a is None:
            res[p] = {"status": "ERROR", "reason": "disaggregated gate boot did not complete", "attempts": done[bid]["attempts"], "n": len(want)}
        else:
            res[p] = compare_gate(ref, _gate_out(out, bid, a), want)
    g = {"reference_boot": uni, "unified_attempts": done[uni]["attempts"], "paths": res,
         "invalid_paths": sorted(p for p, v in res.items() if v["status"] != "PASS")}
    (Path(out) / "gate.json").write_text(json.dumps(g, indent=1, sort_keys=True) + "\n")
    return g


# ------------------------------------------------------------------ job -------------------------------------------------------------
def collect_env(ctx) -> dict:
    code = ("import importlib.metadata as m,json,sys,platform;"
            "n=['torch','sglang','sglang-kernel','flashinfer-python','mooncake-transfer-engine-cuda13','sglang-router','msgpack','transformers'];"
            "o={}\nfor x in n:\n  try: o[x]=m.version(x)\n  except Exception as e: o[x]=None\n"
            "print(json.dumps({'python':sys.version.split()[0],'packages':o}))")
    rc, o = ctx.run_cmd([ctx.py, "-c", code])
    pk = {}
    try:
        pk = json.loads(o.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        pk = {"error": o[-200:]}
    _, smi = ctx.run_cmd(["nvidia-smi", "-L"])
    return {"packages": pk, "nvidia_smi_L": smi.strip().splitlines(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def run_job(ctx, plan, out, with_gate=True) -> list:
    problems = S.plan_problems(plan)
    if problems:
        raise RuntimeError(f"ABORT_PLAN: {problems}")
    out = Path(out)
    if (out / "boots").exists() and any((out / "boots").iterdir()):
        raise RuntimeError("ABORT_RAW_NOT_EMPTY: raw directory already has boots (a Job never resumes or pools)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"plan_sha": S.sha(plan), "plan": plan}, sort_keys=True) + "\n")
    (out / "env.json").write_text(json.dumps(collect_env(ctx), indent=1, sort_keys=True) + "\n")
    gate = run_gate(ctx, plan, out) if with_gate else {"skipped": True, "invalid_paths": []}
    res, aborted = [], ""
    for i, b in enumerate(plan["boots"]):
        if aborted:
            res.append({"boot_id": b["boot_id"], "status": "NOT_RUN", "attempts": []})
            continue
        res.append(run_boot(ctx, b, out))
        if i + 1 == S.EARLY_ABORT_BOOTS and all(decode_death(r) for r in res):
            aborted = "EARLY_ABORT_DECODE_DEATH"
    (out / "RUN_DONE.json").write_text(json.dumps({"job": plan["job"], "plan_sha": S.sha(plan), "gate_invalid_paths": gate.get("invalid_paths"),
                                                   "aborted": aborted, "boots": res}, indent=1, sort_keys=True) + "\n")
    return res


def decode_death(r: dict) -> bool:
    """A boot that ended INCOMPLETE with its last attempt killed by a decode-process death (audit M2 early-abort rule)."""
    return r["status"] == "INCOMPLETE" and bool(r["attempts"]) and r["attempts"][-1]["status"] == "DEAD" and "decode" in r["attempts"][-1]["reason"]


def exit_code(res) -> int:
    return 17 if any(b["status"] != "done" for b in res) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--py", default="/opt/sg312-venv/bin/python")
    r.add_argument("--variant-dir", required=True)
    r.add_argument("--cache-root", required=True)
    r.add_argument("--no-engine-tree", action="store_true")
    a = ap.parse_args(argv)
    plan = S.make_plan()
    if a.cmd == "plan":
        print(json.dumps({"plan_sha": S.sha(plan), "problems": S.plan_problems(plan), "boots": len(plan["boots"]),
                          "gate_boots": len(plan["gate"]), "time_model": S.time_model()}))
        return 0
    ctx = Ctx(a.py, a.variant_dir, a.cache_root, engine_tree=not a.no_engine_tree)
    res = run_job(ctx, plan, a.out)
    rc = exit_code(res)
    if rc:
        print("BOOT_FAILURES: " + ",".join(f"{b['boot_id']}={[x['status'] for x in b['attempts']]}" for b in res if b["status"] != "done"), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
