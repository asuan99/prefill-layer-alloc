#!/usr/bin/env python3
"""Runner of the output-mismatch + background-count x graph-size grid Job (PREREG_XFER_GRID rev0 DRAFT, NOT SEALED; xg_job.sh gates it).

  xg_runner.py plan
  xg_runner.py run --out RAW_DIR --py PYTHON --variant-dir DIR --cache-root DIR

Reuses xfer_load/xl_runner.py (client with chunk stamps, background streams, one long request, scrapes) and xfer_time/xt_runner.py (process control, boot facts,
single-request gate client) unchanged.  New here:
  * MM section: bursts of 16 x 4k prompts to a unified or a disaggregated pair, repetitions 1, 2 plain, 3 with logprob, then one request at a time.
    Disaggregated logprob bodies differ in exactly one value: prefill top_logprobs_num 0, decode 2 (top-2 on the prefill side kills its tokenizer manager;
    probe_2026-11-23 NOTE).  Every request keeps its whole output, logprobs and top-2 (dummy values are filtered in the analysis, not here).
  * transfer-session death is never OK: log patterns (decode + prefill, incremental reads) and a prefill HTTP probe after every burst / event; a boot attempt that
    saw one ends SESSION_DEAD and is rebooted (MAX_ATTEMPTS per boot, MAX_REBOOTS_TOTAL per Job).
  * every event carries a (perf_counter_ns, wall clock) pair so the decode-server log (wall-clock stamps) can be mapped onto the client clock.
All clocks of the client are time.perf_counter_ns.  Nothing here prints the environment.  All I/O objects are injectable (tests/test_xfer_grid_runner.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import xg_spec as G  # noqa: E402  (also puts xfer_load/ and xfer_time/ on sys.path)
import xl_runner as XLR  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_runner as XR  # noqa: E402
import xt_spec as XS  # noqa: E402

SESSION_DEAD_PATTERNS = (rb"Losing connection with prefill instance", rb"KVTransferError", rb"Decode transfer failed", rb"TokenizerManager hit an exception",
                         rb"Traceback \(most recent call last\)", rb"Scheduler hit an exception")
_GRAPH_LINE = re.compile(r"Capture cuda graph bs \[([\d, ]+)\]")


def parse_graph_bs(text: str):
    m = _GRAPH_LINE.findall(text)
    return [int(x) for x in m[-1].replace(" ", "").split(",") if x] if m else None


class LogWatch:
    """Incremental scan of a growing log for the session-death patterns (the decode log at --decode-log-interval 1 is tens of MB: never re-read it whole)."""

    def __init__(self, path, patterns=SESSION_DEAD_PATTERNS):
        self.path, self.pats, self.off, self.hits = Path(path), [re.compile(p) for p in patterns], 0, []

    def poll(self) -> list:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.off)
                data = fh.read()
        except OSError:
            return []
        if not data:
            return []
        cut = data.rfind(b"\n") + 1                      # only whole lines (a half-written pattern is read next time)
        data, self.off = data[:cut], self.off + cut
        new = []
        for ln in data.split(b"\n"):
            for p in self.pats:
                if p.search(ln):
                    new.append({"pattern": p.pattern.decode(), "line": ln[:200].decode("utf-8", "replace"), "log": self.path.name})
                    break
        self.hits += new
        return new


_DEC_TS = re.compile(rb"\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)(\.\d+)?\] Decode batch \[")
CLOCK_TOL_S = 20.0


def clock_pair_offset(log_path, wall_now: float):
    """wall_now - (stamp of the LAST 'Decode batch' line of the log, read as UTC) in seconds; None when the log has no such line.  A server that stamps local time (not UTC) is hours off."""
    import calendar
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            tail = fh.read()
    except OSError:
        return None
    last = None
    for m in _DEC_TS.finditer(tail):
        last = m
    if last is None:
        return None
    y, mo, d, h, mi, se = (int(last.group(i)) for i in range(1, 7))
    return wall_now - (calendar.timegm((y, mo, d, h, mi, se, 0, 0, 0)) + (float(last.group(7)) if last.group(7) else 0.0))


class _Dead(Exception):
    pass


class _SessionDead(Exception):
    pass


class _AttemptFail(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status, self.reason = status, reason


def wall_ref(ctx) -> dict:
    return {"perf_ns": ctx.now_ns(), "wall_s": ctx.wall()}


# ------------------------------------------------------------------ MM requests -----------------------------------------------------------
def extract_lp(last) -> dict:
    """Logprob payload of a stream's final chunk (meta_info is cumulative): token logprobs [[lp, id], ...] and top-k [[[lp, id], ...], ...], text field dropped."""
    meta = (last or {}).get("meta_info") or {}
    tok = meta.get("output_token_logprobs")
    top = meta.get("output_top_logprobs")
    return {"lp_tok": [[e[0], e[1]] for e in tok] if tok else None,
            "lp_top": [[[e[0], e[1]] for e in pos] if pos else None for pos in top] if top else None}


def mm_bodies(boot, ids, out_tokens, room, rid, lp: bool):
    sp = {"temperature": 0, "max_new_tokens": out_tokens, "ignore_eos": True}
    if boot["mode"] == "unified":
        b = {"input_ids": ids, "sampling_params": sp, "rid": rid}
        if lp:
            b.update({"return_logprob": True, "top_logprobs_num": G.LP_TOP_UNIFIED})
        return b, None
    base = {"input_ids": ids, "sampling_params": sp, "bootstrap_host": XS.HOST, "bootstrap_port": XS.BOOTSTRAP_PORT, "bootstrap_room": room}
    pf, dec = dict(base), dict(base)
    if lp:
        pf.update({"return_logprob": True, "top_logprobs_num": G.LP_TOP_PREFILL})       # 0: top-2 here kills the prefill tokenizer manager
        dec.update({"return_logprob": True, "top_logprobs_num": G.LP_TOP_DECODE})
    return dec, pf


def mm_request(ctx, boot, attempt, seq, ids, lp: bool, out_tokens=None) -> dict:
    out_tokens = G.MM_OUT if out_tokens is None else out_tokens
    s, room = seq.next()
    rid = f"{boot['boot_id']}.a{attempt}.{s}"
    dec_body, pf_body = mm_bodies(boot, ids, out_tokens, room, rid, lp)
    rec = {"seq": s, "lp": lp, "t_send_ns": ctx.now_ns(), "pf_error": None}
    if boot["mode"] == "unified":
        rec["rid"] = rid
        d = ctx.client.stream_ts(XS.UNIFIED_PORT, dec_body, keep_last=True)
    else:
        rec["room"] = room
        box = {}

        def pf():
            try:
                tp, _ = ctx.client.post(XS.PREFILL_PORT, pf_body)
                box["pf"] = (tp, None)
            except Exception as e:  # noqa: BLE001
                box["pf"] = (None, f"{type(e).__name__}: {str(e)[:200]}")
        th = threading.Thread(target=pf, daemon=True)
        th.start()
        d = ctx.client.stream_ts(XS.DECODE_PORT, dec_body, keep_last=True)
        th.join(timeout=XS.REQUEST_TIMEOUT_S)
        rec["prefill_resp_s"], rec["pf_error"] = box.get("pf", (None, "prefill POST did not return"))
    last = d["last"]
    ids_out = list((last or {}).get("output_ids") or [])
    rec.update({"t_first_ns": d["first_ns"], "t_end_ns": d["end_ns"], "dec_error": d["error"], "finish": d["finish"], "out_ids": ids_out, "out_tokens": len(ids_out)})
    if lp:
        rec.update(extract_lp(last))
    rec["error"] = rec["pf_error"] or rec["dec_error"] or (None if len(ids_out) == out_tokens else f"OUT_TOKENS {len(ids_out)} != {out_tokens}")
    return rec


def mm_burst(ctx, boot, attempt, seq, rep, bundle: int, lp: bool) -> dict:
    """The 16 prompts of one bundle sent at once (barrier), each a dual-send (disaggregated) or a stream to the unified server."""
    n = G.MM_N
    ids = [G.mm_prompt(bundle, i) for i in range(n)]
    barrier = threading.Barrier(n)
    outs = [None] * n

    def go(j):
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            pass
        outs[j] = mm_request(ctx, boot, attempt, seq, ids[j], lp)
    ths = [threading.Thread(target=go, args=(j,), daemon=True) for j in range(n)]
    wr = wall_ref(ctx)
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=XS.REQUEST_TIMEOUT_S * 2)
    reqs = []
    for j, o in enumerate(outs):
        o = o or {"error": "no result", "seq": -1}
        o["i"] = j
        reqs.append(o)
    return {"kind": "MM_BURST", "rep": rep, "bundle": bundle, "lp": lp, "serial": False, "wall_ref": wr, "requests": reqs,
            "error": next((r["error"] for r in reqs if r.get("error")), None)}


def mm_serial_bundle(ctx, boot, attempt, seq, bundle: int) -> dict:
    wr = wall_ref(ctx)
    reqs = []
    for i in range(G.MM_N):
        o = mm_request(ctx, boot, attempt, seq, G.mm_prompt(bundle, i), False)
        o["i"] = i
        reqs.append(o)
        if o["error"]:
            break
    return {"kind": "MM_BURST", "rep": "serial", "bundle": bundle, "lp": False, "serial": True, "wall_ref": wr, "requests": reqs,
            "error": next((r["error"] for r in reqs if r.get("error")), None)}


# ------------------------------------------------------------------ health ------------------------------------------------------------------
def health(ctx, boot, servers, watches) -> dict:
    """Session-death evidence: pattern hits in the logs, a failed prefill HTTP probe (disaggregated), a dead process.  Never raises."""
    hits = []
    for w in watches:
        hits += w.poll()
    http_ok, err = True, None
    if boot["mode"] == "disagg":
        try:
            ctx.client.get(XS.PREFILL_PORT, "/metrics", timeout=5.0)
        except Exception as e:  # noqa: BLE001
            http_ok, err = False, f"{type(e).__name__}: {str(e)[:120]}"
    return {"session_hits": hits, "prefill_http_ok": http_ok, "prefill_http_error": err, "dead_procs": [s.name for s in servers if not s.alive()]}


def health_bad(h: dict) -> bool:
    return bool(h["session_hits"]) or not h["prefill_http_ok"]


# ------------------------------------------------------------------ one boot attempt --------------------------------------------------------
def run_boot_attempt(ctx, boot, bdir: Path, attempt: int) -> dict:
    bdir = Path(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    roles = ["unified"] if boot["mode"] == "unified" else ["prefill", "decode"]
    servers, clk, watches = [], [], []
    result = {"boot_id": boot["boot_id"], "attempt": attempt, "status": "OK", "reason": "", "n_done": 0, "void_steps": [], "health_log": []}
    seq = XLR.Seq(boot["boot_id"], attempt)
    try:
        for r in roles:
            root = f"{ctx.cache_root}/{boot['boot_id']}.a{attempt}/{r}"
            env = G.server_env(ctx.base_env, boot["path"], root)
            servers.append(ctx.spawn(r, G.server_argv(r, boot["model"], ctx.variant_dir), env, bdir / f"{r}.log", bdir / f"engine_tree_{r}.json"))
            if r == "prefill":
                ctx.sleep(3.0)
        clk.append({"at": "boot_start", **XR.smi_snapshot(ctx)})
        why = XR.wait_ready(ctx, servers)
        texts = {r: (bdir / f"{r}.log").read_text(errors="replace") for r in roles}
        facts = {r: XR.parse_boot_log(texts[r]) for r in roles}
        gbs = parse_graph_bs(texts["unified" if boot["mode"] == "unified" else "decode"])
        env_names = {k: v for k, v in G.server_env(ctx.base_env, boot["path"], "").items() if k in XS.PATH_ENV_NAMES or k in G.LOG_ENV}
        (bdir / "boot.json").write_text(json.dumps({
            "boot_id": boot["boot_id"], "attempt": attempt, "kind": boot.get("kind", "gate"), "model": boot["model"], "path": boot["path"], "mode": boot["mode"], "facts": facts,
            "captured_cuda_graph_bs": gbs, "env_names": env_names, "ready_reason": why or "READY", "transfer_threads": XLR.transfer_thread_arithmetic(),
            "argv": {r: G.server_argv(r, boot["model"], ctx.variant_dir) for r in roles}}, indent=1, sort_keys=True) + "\n")
        if why:
            result.update(status="BOOT_FAIL", reason=why)
            return result
        if boot["mode"] == "disagg":
            mm = facts["decode"].get("max_mamba_cache_size")
            if mm is None or mm < XS.MIN_DECODE_MAMBA:
                result.update(status="BOOT_INVALID", reason=f"decode max_mamba_cache_size={mm} < {XS.MIN_DECODE_MAMBA}")
                return result
        if not G.graph_list_ok(gbs):
            result.update(status="BOOT_INVALID", reason=f"captured cuda graph list {gbs}: the sizes between 9 and 24 must be exactly 12/16/24")
            return result
        watches = [LogWatch(bdir / f"{r}.log") for r in roles]
        for w in watches:
            w.poll()                                                           # boot-time lines are not session evidence: start the incremental scan at the end of the boot log
        clk.append({"at": "ready", **XR.smi_snapshot(ctx)})
        pool = min(f.get("max_total_num_tokens", 0) for f in facts.values()) if facts else 0
        with open(bdir / "events.jsonl", "w") as ev:
            def emit(rec):
                rec["alive_prefill"] = all(s.alive() for s in servers if s.name in ("prefill", "unified"))
                rec["alive_decode"] = all(s.alive() for s in servers if s.name == "decode") if boot["mode"] == "disagg" else None
                ev.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), default=str) + "\n")
                ev.flush()
                dead = [s.name for s in servers if not s.alive()]
                if dead:
                    raise _Dead(dead)

            def void(step, why_):
                result["void_steps"].append({"step": step, "reason": str(why_)[:300]})
                emit({"kind": "VOID", "step": step, "reason": str(why_)[:300], "t_ns": ctx.now_ns()})

            def mark(name, **kw):
                emit({"kind": "MARK", "name": name, "t_ns": ctx.now_ns(), "wall_ref": wall_ref(ctx), "cgroup": XLR.cgroup_cpu(ctx), **kw})

            def check_health(where):
                h = health(ctx, boot, servers, watches)
                result["health_log"].append({"where": where, **{k: v for k, v in h.items() if k != "session_hits"}, "n_session_hits": len(h["session_hits"])})
                emit({"kind": "HEALTH", "where": where, "t_ns": ctx.now_ns(), **h})
                if health_bad(h):
                    raise _SessionDead(f"{where}: " + (h["session_hits"][0]["line"][:150] if h["session_hits"] else f"prefill http probe failed: {h['prefill_http_error']}"))
            try:
                if "program" not in boot:                                    # gate boots: plain request list (xt format)
                    for i, req in enumerate(boot["requests"]):
                        s, _ = seq.next()
                        try:
                            rec = XR.do_request(ctx, boot, attempt, s, req)
                            rec["error"] = None
                        except Exception as e:  # noqa: BLE001
                            rec = {"boot_id": boot["boot_id"], "attempt": attempt, "seq": s, "phase": req["phase"], "L": req["L"], "k": req["k"],
                                   "tag": req["tag"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
                        rec["kind"] = "REQ"
                        emit(rec)
                        if rec["error"]:
                            result.update(status="ERROR", reason=rec["error"], at_seq=s)
                            return result
                        result["n_done"] = i + 1
                    check_health("gate_end")
                else:
                    for i_st, st in enumerate(boot["program"]):
                        _run_step(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool, result, check_health)
                        if i_st == 0:                                              # clock pair of the log stamps (audit r1 m4): a non-UTC server would put every window hours off
                            off = clock_pair_offset(bdir / f"{'unified' if boot['mode'] == 'unified' else 'decode'}.log", ctx.wall())
                            emit({"kind": "CLOCK_CHECK", "offset_s": off, "t_ns": ctx.now_ns()})
                            if off is None:                                            # audit r2 (E): no 'Decode batch' line after the first request = no clock evidence = no silent pass
                                raise _AttemptFail("BOOT_INVALID", "no 'Decode batch' line in the decode log after the first warm-up: the log clock pair cannot be checked")
                            if abs(off) > CLOCK_TOL_S:
                                raise _AttemptFail("BOOT_INVALID", f"decode-log clock offset {off:.1f} s at the first warm-up (server not on UTC?)")
                    check_health("boot_end")
            except _Dead as d:
                result.update(status="DEAD", reason=f"process dead: {d.args[0]}", log_tail={s.name: s.log_tail() for s in servers})
                return result
            except _SessionDead as d:
                result.update(status="SESSION_DEAD", reason=str(d)[:300], log_tail={s.name: s.log_tail() for s in servers})
                return result
            except _AttemptFail as d:
                result.update(status=d.status, reason=d.reason[:300])
                return result
        clk.append({"at": "end", **XR.smi_snapshot(ctx)})
        return result
    finally:
        for s in servers:
            s.stop()
        (bdir / "clk_snapshots.json").write_text(json.dumps(clk, indent=1) + "\n")
        (bdir / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n")


def _run_step(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool, result, check_health):
    kind = st["kind"]
    try:
        if kind == "conn_warm":
            rec = XLR.step_warm(ctx, boot, attempt, seq, "conn_warm", XS.CONN_WARM_LEN, st["k"], XS.OUT_TOKENS)
            rec["kind"] = "WARM"
            emit(rec)
        elif kind == "bg_warm":
            rec = XLR.step_warm(ctx, boot, attempt, seq, "bg_warm", L.BG_WARM_LEN, 0, XS.OUT_TOKENS)
            rec["kind"] = "WARM"
            emit(rec)
        elif kind == "len_warm":
            rec = XLR.step_warm(ctx, boot, attempt, seq, "len_warm", st["L"], 0, XS.OUT_TOKENS)
            rec["kind"] = "WARM"
            emit(rec)
        elif kind == "shape_warm":
            rec = _shape_warm(ctx, boot, attempt, seq, st["L"], st["n"])
            emit(rec)
            ctx.sleep(G.MM_GAP_S)
        elif kind == "MM_rep":
            mark("MM_rep_start", rep=st["rep"])
            for bundle in range(G.MM_BUNDLES):
                rec = mm_burst(ctx, boot, attempt, seq, st["rep"], bundle, st["lp"])
                emit(rec)
                if rec["error"]:
                    raise _AttemptFail("MM_ERROR", f"rep {st['rep']} bundle {bundle}: {rec['error']}")
                ctx.sleep(G.MM_GAP_S)
            check_health(f"MM_rep{st['rep']}_end")
            mark("MM_rep_end", rep=st["rep"])
        elif kind == "MM_serial":
            mark("MM_serial_start")
            for bundle in range(G.MM_BUNDLES):
                rec = mm_serial_bundle(ctx, boot, attempt, seq, bundle)
                emit(rec)
                if rec["error"]:
                    raise _AttemptFail("MM_ERROR", f"serial bundle {bundle}: {rec['error']}")
            check_health("MM_serial_end")
            mark("MM_serial_end")
        elif kind == "R_phase":
            _run_R_phase(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool, check_health)
        else:
            raise ValueError(kind)
        result["n_done"] = result.get("n_done", 0) + 1
    except (_Dead, _SessionDead, _AttemptFail):
        raise
    except Exception as e:  # noqa: BLE001
        void(f"{kind} {st.get('L', '')} {st.get('rep', st.get('b', ''))}", f"{type(e).__name__}: {str(e)[:250]}")


def _shape_warm(ctx, boot, attempt, seq, L_, n):
    """One discard burst of n prompts of L_ tokens (tag s<n>r0, the same warm-up as the earlier Job) -- through the same client path as the MM section."""
    ids = [XS.make_prompt(L_, f"s{n}r0", i) for i in range(n)]
    barrier = threading.Barrier(n)
    outs = [None] * n

    def go(j):
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            pass
        outs[j] = mm_request(ctx, boot, attempt, seq, ids[j], False)
    ths = [threading.Thread(target=go, args=(j,), daemon=True) for j in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=XS.REQUEST_TIMEOUT_S * 2)
    return {"kind": "WARM", "phase": "shape_warm", "L": L_, "n": n, "error": next((o["error"] for o in outs if o and o.get("error")), None) if all(outs) else "no result"}


class BgGrid(XLR.Bg):
    """xl_runner.Bg with this Job's background length: `G.N_BG` output tokens (xl_spec.N_BG is the earlier Job's constant and is not read here)."""

    def _run(self, i, ids, room):
        r = XLR.dual_send(self.ctx, ids, G.N_BG, room, keep_last=False, sink=self.recs[i]["chunks"])
        self.recs[i]["rec"] = {k: v for k, v in r.items() if k != "chunks"}
        self.recs[i]["done"] = True


def _run_R_phase(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool, check_health):
    """One grid phase (one b).  Audit r2 (A): the background is renewed after EVERY G.EPOCH_EVENTS (= 2) events -- one 4k and one 32k, the order flipping every epoch -- so the
    epoch composition (and each event's position 0 / 1 inside its epoch) is fixed by the plan and does not depend on how long the events really take.  Per event: (perf, wall) clock
    pair, `epoch` (1-based within the phase) and `epoch_pos` (0 / 1); per phase: GPU snapshot at start and end; after every event: health check.  A background that died inside an
    epoch is NOT replaced mid-epoch (the event records bg_alive_after False and the analysis drops it)."""
    b = st["b"]
    bg, epoch, n_ev = None, 0, 0
    mark("R_phase_start", b=b, smi=XR.smi_snapshot(ctx))
    seq_L = [blk["L"] for blk in st["blocks"] for _ in range(blk["K"])]

    def renew(L_next):
        nonlocal bg, epoch
        if bg is not None:
            info = bg.stop()
            d = bg.dump()
            emit({"kind": "BG_EPOCH_END", "b": b, "epoch": bg.epoch, "stop": info, "dump": d, "t_ns": ctx.now_ns()})
            ctx.sleep(1.0)
            bg = None
        epoch += 1
        bg = BgGrid(ctx, boot, attempt, seq, b, epoch, bdir / "bg")
        ok = bg.wait_settled()
        emit({"kind": "BG_EPOCH_START", "b": b, "epoch": epoch, "settled": ok, "tokens_parsed": all(x["chunks"] and x["chunks"][0][1] >= 0 for x in bg.recs),
              "t_ns": ctx.now_ns(), "t_ramp_start_ns": bg.t_ramp_start_ns, "wall_ref": wall_ref(ctx)})
        if not ok:
            raise XLR.StepVoid("background streams did not settle")
        ctx.sleep(L.quiet_s(boot["model"], boot["path"], L_next, b))

    try:
        for i, L_ in enumerate(seq_L):
            if i % G.EPOCH_EVENTS == 0:
                renew(L_)
            wr = wall_ref(ctx)
            rec = XLR.run_event(ctx, boot, attempt, seq, L_, b, i, bg)
            rec["epoch"] = bg.epoch
            rec["epoch_pos"] = i % G.EPOCH_EVENTS
            rec["wall_ref"] = wr
            emit(rec)
            if rec["error"]:
                void(f"R b={b} L={L_} i={i}", rec["error"])
            n_ev += 1
            check_health(f"R b={b} L={L_} i={i}")
            ctx.sleep(L.quiet_s(boot["model"], boot["path"], seq_L[min(n_ev, len(seq_L) - 1)], b))
    except XLR.StepVoid as e:
        void(f"R b={b}", str(e))
    finally:
        if bg is not None:
            info = bg.stop()
            d = bg.dump()
            emit({"kind": "BG_EPOCH_END", "b": b, "epoch": bg.epoch, "stop": info, "dump": d, "t_ns": ctx.now_ns()})
            ctx.sleep(1.0)
    mark("R_phase_end", b=b, n_events=n_ev, smi=XR.smi_snapshot(ctx))


# ------------------------------------------------------------------ boots, gate, job ----------------------------------------------------------
def run_boot(ctx, boot, out: Path, state: dict) -> dict:
    """Up to MAX_ATTEMPTS attempts; an attempt is OK only if it finished without session death / MM error / process death.  state['reboots'] is the Job-wide count."""
    log = []
    for k in range(G.MAX_ATTEMPTS):
        if k > 0:
            if state["reboots"] >= G.MAX_REBOOTS_TOTAL:
                log.append({"attempt": k, "status": "NOT_RETRIED_REBOOT_CAP", "reason": f"{state['reboots']} reboots already used", "n_done": 0, "void_steps": []})
                break
            state["reboots"] += 1
        r = run_boot_attempt(ctx, boot, Path(out) / "boots" / f"{boot['boot_id']}.attempt{k}", k)
        log.append({"attempt": k, "status": r["status"], "reason": r["reason"], "n_done": r["n_done"], "void_steps": r.get("void_steps", [])})
        if r["status"] == "OK":
            return {"boot_id": boot["boot_id"], "status": "done", "attempts": log}
    return {"boot_id": boot["boot_id"], "status": "INCOMPLETE", "attempts": log}


def run_gate(ctx, plan, out: Path, state: dict) -> dict:
    want = XS.gate_keys()
    done = {b["boot_id"]: run_boot(ctx, b, out, state) for b in plan["gate"]}
    ok_att = lambda bid: next((a["attempt"] for a in reversed(done[bid]["attempts"]) if a["status"] == "OK"), None)  # noqa: E731

    def gate_out(bid, att):
        d = {}
        p = Path(out) / "boots" / f"{bid}.attempt{att}" / "events.jsonl"
        if p.exists():
            for ln in p.read_text().splitlines():
                r = json.loads(ln)
                if r.get("phase") == "gate" and not r.get("error"):
                    d[f"{r['L']}:{r['k']}"] = r.get("out_ids")
        return d
    uni, dis = f"{G.JOB}_gate_unified", f"{G.JOB}_gate_{G.PATH}"
    a, b = ok_att(uni), ok_att(dis)
    if a is None:
        res = {"status": "ERROR", "reason": "unified reference boot did not complete", "n": len(want)}
    elif b is None:
        res = {"status": "ERROR", "reason": "disaggregated gate boot did not complete", "attempts": done[dis]["attempts"], "n": len(want)}
    else:
        res = XR.compare_gate(gate_out(uni, a), gate_out(dis, b), want)
    g = {"reference_boot": uni, "unified_attempts": done[uni]["attempts"], "paths": {G.PATH: res}, "invalid_paths": [] if res["status"] == "PASS" else [G.PATH]}
    (Path(out) / "gate.json").write_text(json.dumps(g, indent=1, sort_keys=True) + "\n")
    return g


def make_ctx(py, variant_dir, cache_root, engine_tree=True, client=None, now_ns=None, wall=None, **kw) -> "XR.Ctx":
    ctx = XR.Ctx(py, variant_dir, cache_root, engine_tree=engine_tree, client=client or XLR.XLClient(), **kw)
    ctx.now_ns = now_ns or time.perf_counter_ns
    ctx.wall = wall or time.time
    return ctx


def run_job(ctx, plan, out, with_gate=True) -> list:
    problems = G.plan_problems(plan)
    if problems:
        raise RuntimeError(f"ABORT_PLAN: {problems}")
    out = Path(out)
    if (out / "boots").exists() and any((out / "boots").iterdir()):
        raise RuntimeError("ABORT_RAW_NOT_EMPTY: raw directory already has boots (a Job never resumes or pools)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"plan_sha": G.sha(plan), "plan": plan}, sort_keys=True) + "\n")
    env = XR.collect_env(ctx)
    env["transfer_threads"] = XLR.transfer_thread_arithmetic()
    env["cgroup_cpu_at_start"] = XLR.cgroup_cpu(ctx)
    (out / "env.json").write_text(json.dumps(env, indent=1, sort_keys=True) + "\n")
    state = {"reboots": 0}
    gate = run_gate(ctx, plan, out, state) if with_gate else {"skipped": True, "invalid_paths": []}
    res, aborted = [], ""
    for i, b in enumerate(plan["boots"]):
        if aborted:
            res.append({"boot_id": b["boot_id"], "status": "NOT_RUN", "attempts": []})
            continue
        res.append(run_boot(ctx, b, out, state))
        if len([r for r in res if r["status"] != "NOT_RUN"]) == XS.EARLY_ABORT_BOOTS and all(XR.decode_death(r) for r in res):
            aborted = "EARLY_ABORT_DECODE_DEATH"
    (out / "RUN_DONE.json").write_text(json.dumps({"job": plan["job"], "plan_sha": G.sha(plan), "gate_invalid_paths": gate.get("invalid_paths"), "aborted": aborted,
                                                   "reboots_used": state["reboots"], "boots": res}, indent=1, sort_keys=True) + "\n")
    return res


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
    plan = G.make_plan()
    if a.cmd == "plan":
        print(json.dumps({"plan_sha": G.sha(plan), "problems": G.plan_problems(plan), "boots": len(plan["boots"]),
                          "gate_boots": len(plan["gate"]), "time_model": G.time_model(plan)}))
        return 0
    ctx = make_ctx(a.py, a.variant_dir, a.cache_root, engine_tree=not a.no_engine_tree)
    res = run_job(ctx, plan, a.out)
    rc = XR.exit_code(res)
    if rc:
        print("BOOT_FAILURES: " + ",".join(f"{b['boot_id']}={[x['status'] for x in b['attempts']]}" for b in res if b["status"] != "done"), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
