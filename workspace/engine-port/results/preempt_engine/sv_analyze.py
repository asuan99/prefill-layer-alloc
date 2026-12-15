#!/usr/bin/env python3
"""Analyzer of the serving comparison P vs N6 (+ F0, N3): PREREG_SERVE_pb_vs_n6 rev0.1 DRAFT, section 7 as written.  UNSEALED.

  sv_analyze.py check   --raw DIR [--job A|B]                    in-Job: validity + counters of ONE Job; NO attainment, NO arm comparison
  sv_analyze.py compare --job-a DIR --job-b DIR [--out JSON]      the verdict; refuses (label NO_COMPARISON) unless BOTH Jobs are present and valid

Class, SLO, TTFT / cumulative-deadline / goodput metrics: results/preempt_sim/ps_metrics.py by import (Floor, attainment, cumulative_ok, length_class, pctl, ttft, percentile);
the floor points, k, t_min and TPOT come from the registered config file (the same numbers the simulator used).  No ps_* file is edited.
Scoring of unfinished requests (a rule the PREREG leaves open, see the harness note): TTFT = the request counts if its first token arrived by T_i (a request without a first token fails);
decode guardrail (primary) = complete AND cumulative deadlines met (an unfinished request fails); the ps_metrics reading (cumulative_ok on the tokens that exist) is reported next to it.
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "preempt_sim"))
import sv_spec as V  # noqa: E402
import ps_metrics as M  # noqa: E402
import pg_analyze as PGA  # noqa: E402  (log-line parser, ms stamps)

_LEAK = re.compile(V.LEAK_RX)
_RETRACT = re.compile(r"Retract requests")
EVENT_TOL_S = 0.005
FAULT_PREFIXES = ("boot", "mode", "server", "leak", "fault")


# ------------------------------------------------------------------ small stats --------------------------------------------------------
def pp(x):
    return None if x is None else 100.0 * x


def mean_sd(v):
    v = list(v)
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, sd


def t_interval_df3(deltas: list) -> dict:
    m, sd = mean_sd(deltas)
    half = V.T975_DF3 * sd / math.sqrt(len(deltas))
    return {"mean": m, "sd": sd, "lo": m - half, "hi": m + half, "df": len(deltas) - 1}


def frac(ok: int, n: int):
    return (ok / n) if n else None


# ------------------------------------------------------------------ loading ------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_sums(raw: Path) -> list:
    """Problems of raw/SHA256SUMS (missing file, missing entry, mismatch)."""
    sums = raw / "SHA256SUMS"
    if not sums.exists():
        return ["SHA256SUMS missing"]
    bad = []
    listed = set()
    for ln in sums.read_text().splitlines():
        if not ln.strip():
            continue
        h, _, rel = ln.partition("  ")
        rel = rel[2:] if rel.startswith("./") else rel
        listed.add(rel)
        p = raw / rel
        if not p.exists():
            bad.append(f"listed file missing: {rel}")
        elif sha256_file(p) != h:
            bad.append(f"sha256 mismatch: {rel}")
    for p in raw.rglob("*"):
        if p.is_file() and p.name != "SHA256SUMS" and str(p.relative_to(raw)) not in listed:
            bad.append(f"file not in SHA256SUMS: {p.relative_to(raw)}")
    return bad[:20]


def load_requests(cd: Path, meta: dict) -> list:
    """Same conversion as ps_load.load_cell: seconds relative to the cell clock (wall_ref.perf_ns), token times from chunks_ms."""
    ref = meta["wall_ref"]["perf_ns"]
    out = []
    with gzip.open(cd / "requests.jsonl.gz", "rt") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            chunks = r.get("chunks_ms") or []
            ts = r.get("t_send_ns")
            out.append({"request_id": r["request_id"], "rid": r.get("rid"), "arrival_s": r["arrival_s"],
                        "send_s": None if ts is None else (ts - ref) / 1e9,
                        "first_s": None if r.get("t_first_ns") is None else (r["t_first_ns"] - ref) / 1e9,
                        "end_s": None if r.get("t_end_ns") is None else (r["t_end_ns"] - ref) / 1e9,
                        "input_len": r["input_len"], "output_len": r["output_len"], "n_tokens": r.get("n_tokens") or 0, "finish": r.get("finish"), "error": r.get("error"),
                        "aborted_at_drain": bool(r.get("aborted_at_drain")), "total_retractions": r.get("total_retractions"),
                        "tok_t": [(ts - ref) / 1e9 + c[0] / 1e3 for c in chunks] if ts is not None else []})
    out.sort(key=lambda q: (q["arrival_s"], q["request_id"]))
    return out


def is_complete(q: dict) -> bool:
    return q.get("error") is None and q.get("first_s") is not None and q.get("n_tokens") == q.get("output_len") and not q.get("aborted_at_drain")


def slo_params() -> dict:
    cfg = json.loads(V.CONFIG_JSON.read_text())
    sl = cfg["slo"]
    return {"k": float(sl["k"]), "t_min": float(sl["t_min_s"]), "tpot": float(sl["tpot_s"]), "floor": M.Floor({int(a): float(b) for a, b in sl["floor_points"]})}


def load_arm(raw: Path, rd: dict, arm: str) -> dict:
    bid = f"R{rd['round']}_{arm}"
    d = raw / "boots" / bid
    d1 = raw / "boots" / f"{bid}.attempt1"
    res0 = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else None
    if d1.exists() and (res0 is None or res0.get("status") != "OK"):
        d = d1
    A = {"arm": arm, "boot_id": bid, "dir": str(d), "problems": [], "present": (d / "result.json").exists()}
    if not A["present"]:
        A["problems"].append("boot: no result.json")
        return A
    A["result"] = json.loads((d / "result.json").read_text())
    A["boot"] = json.loads((d / "boot.json").read_text()) if (d / "boot.json").exists() else {}
    A["mode"] = json.loads((d / "mode_check.json").read_text()) if (d / "mode_check.json").exists() else None
    cd = d / "cells" / f"w{rd['k']}"
    A["cell"] = json.loads((cd / "cell.json").read_text()) if (cd / "cell.json").exists() else None
    A["reqs"] = load_requests(cd, A["cell"]) if A["cell"] and (cd / "requests.jsonl.gz").exists() else []
    A["events"], A["events_bad_lines"] = V.read_events_counted(d / "preempt_events.jsonl")      # a line cut off by a kill is skipped and counted, never raised
    lp = d / "server.log"
    A["log_text"] = lp.read_text(errors="replace") if lp.exists() else ""
    return A


# ------------------------------------------------------------------ validity / fault classification --------------------------------------------------
def arm_of(A: dict) -> str:
    return A["arm"]


_KIND_RX = (("kv_overalloc", re.compile(r"out of memory")), ("server_exception", re.compile(r"Traceback|Scheduler hit an exception|NotImplementedError|AssertionError")),
            ("leak", re.compile(r"memory leak")))
_XID_RX = re.compile(V.XID_RX)


def _classify_leak_text(text: str) -> list:
    out = []
    for kind, rx in _KIND_RX:
        n = len(rx.findall(text))
        if n:
            out.append((kind, f"{n} x {rx.pattern}"))
    return out


def arm_ready(A: dict) -> bool:
    """The arm's server printed the ready line (boot facts) and the runner did not fail it as a boot failure."""
    res = A.get("result") or {}
    return bool((A.get("boot") or {}).get("facts", {}).get("ready")) and res.get("status") not in ("BOOT_FAIL", "DEAD")


def _pci(x):
    """(domain, bus, device) of '0000:01:00', '00000000:01:00.0', ...; None if unreadable."""
    try:
        p = str(x).strip().split(".")[0].split(":")
        return tuple(int(v, 16) for v in ([0] * (3 - len(p)) + p)) if len(p) in (2, 3) else None
    except ValueError:
        return None


def platform_evidence(A: dict) -> list:
    """The only evidence that excuses a window fault (user decision 2026-12-16, audit r2 M-3): a kernel-log line that is NEW between the start and the end of the window, carries one of V.HW_XIDS and
    names this arm's GPU.  Kernel log not readable at either end, or the GPU address unknown = no evidence = the fault stands."""
    c = A.get("cell") or {}
    d0, d1 = c.get("dmesg0") or {}, c.get("dmesg1") or {}
    own = _pci(c.get("gpu_pci"))
    if d0.get("rc") != 0 or d1.get("rc") != 0 or own is None:
        return []
    ev = []
    for ln in (Counter(d1.get("xid") or []) - Counter(d0.get("xid") or [])).elements():
        m = _XID_RX.search(ln)
        if m and int(m.group(2)) in V.HW_XIDS and _pci(m.group(1)) == own:
            ev.append(f"Xid {m.group(2)} inside the window: {ln[:160]}")
    return ev


def arm_findings(A: dict, rd: dict) -> dict:
    """Everything wrong with one arm's cell, by category (PREREG rev0.2 sec 7):
       trace_hash / mode  : the arm is not the registered window / arm                               -> void the round (any arm)
       integrity / flush / boot (incl. faults BEFORE the window start): the arm has no usable window -> void the round for P and N6, drop the arm's values for F0 and N3
       window             : (kind, text) faults AFTER the window started: server_exception, leak, kv_overalloc, server_death, hang, unfinished
       evidence           : hardware Xid of this GPU inside the window (platform_evidence)       -> a window fault with evidence voids the round instead of failing P."""
    F = {"trace_hash": [], "mode": [], "integrity": [], "flush": [], "boot": [], "window": [], "evidence": []}
    if not A.get("present"):
        F["boot"] += list(A["problems"])
        return F
    r = A["result"]
    arm = arm_of(A)
    st = r.get("status")
    A["ready"] = arm_ready(A)
    if st == "MODE_MISMATCH":
        F["mode"].append(f"mode: status MODE_MISMATCH {r.get('reason', '')[:120]}")
    elif st == "TRACE_MISMATCH":
        F["trace_hash"].append(f"trace: status TRACE_MISMATCH {r.get('reason', '')[:120]}")
    elif st == "FLUSH_FAIL":
        F["flush"].append(f"fault: /flush_cache failed before the window ({r.get('reason', '')[:80]})")
    elif st != "OK":
        F["boot"].append(f"boot: status {st} {r.get('reason', '')[:120]}")
    if A["ready"]:                                            # an arm whose server never became ready has no boot event: that is a boot failure, not a mode mismatch
        mc = V.verify_mode(arm, Path(A["dir"]) / "preempt_events.jsonl")      # re-derived from the raw event file; mode_check.json is not trusted
        A["mode_recheck"] = mc
        if not mc["ok"] and st != "MODE_MISMATCH":
            F["mode"].append(f"mode: server record does not match arm {arm}: {mc['why']}")
        if st in ("OK",) and (A["mode"] is None or not A["mode"].get("ok") or A["mode"].get("arm") != arm):
            F["mode"].append(f"mode: mode_check.json missing / not ok / for another arm ({(A['mode'] or {}).get('arm')})")
    if A["boot"].get("arm") != arm or r.get("arm") != arm or A["boot"].get("arm_env") != V.ARM_ENV[arm]:
        F["mode"].append("mode: boot.json / result.json arm or requested env differs from the directory's arm (swapped labels?)")
    f = A["boot"].get("facts", {})
    if A["ready"]:
        for k, v in V.EXPECT_BOOT.items():
            if f.get(k) != v:
                F["integrity"].append(f"boot: fact {k}={f.get(k)} != registered {v}")
        if "disable_overlap_schedule=True" not in (f.get("server_args") or ""):
            F["integrity"].append("boot: server_args dump does not show disable_overlap_schedule=True")
    if "tree_default" in (A["boot"].get("sglang_file") or ""):
        F["integrity"].append(f"fault: sglang import path {A['boot'].get('sglang_file')} is not the patched tree")
    c = A["cell"]
    if c is None:
        if st == "OK":
            F["boot"].append("missing: no cell.json (the window did not run)")
        pre, post = A["log_text"], ""
    else:
        if not (c.get("flush") or {}).get("ok"):
            F["flush"].append(f"fault: /flush_cache before the window did not answer 200 ({c.get('flush')})")
        for key, want in (("rate", V.RATE), ("cell_s", V.CELL_S), ("drain_s", V.DRAIN_S)):
            if c.get(key) != want:
                F["integrity"].append(f"trace: cell {key} {c.get(key)!r} != registered {want!r}")
        if c.get("n_sent_planned") != rd["expect_n"] or len(A["reqs"]) != rd["expect_n"]:
            F["integrity"].append(f"trace: {c.get('n_sent_planned')} planned / {len(A['reqs'])} recorded requests != registered {rd['expect_n']}")
        late = max([abs(q["send_s"] - q["arrival_s"]) for q in A["reqs"] if q.get("send_s") is not None] or [0.0])
        A["send_lateness_max_s"] = late
        if late > V.SEND_LATE_MAX_S:
            F["integrity"].append(f"trace: client send lateness {late:.2f} s > {V.SEND_LATE_MAX_S} s (arrivals not replayed at their trace times)")
        if c.get("trace_hash") != rd["expect_hash"]:
            F["trace_hash"].append(f"trace: window hash {str(c.get('trace_hash'))[:12]} != registered {rd['expect_hash'][:12]}")
        if c.get("n_requests") != rd["expect_n"]:
            F["integrity"].append(f"trace: {c.get('n_requests')} requests != registered {rd['expect_n']}")
        lb = c.get("log_bytes") or [len(A["log_text"].encode()), len(A["log_text"].encode())]
        raw_log = A["log_text"].encode("utf-8", "replace")
        pre, post = raw_log[:lb[0]].decode("utf-8", "replace"), raw_log[lb[0]:].decode("utf-8", "replace")
        if not r.get("alive_after") or not r.get("alive_at_end", True):
            F["window"].append(("server_death", "server: died during or before the end of the window"))
        if c.get("unjoined"):
            F["window"].append(("hang", f"{c['unjoined']} request thread(s) still alive after abort_all: the server did not answer"))
        if (c.get("metrics1") or {}).get("error") and r.get("alive_at_end", True):
            F["window"].append(("hang", f"/metrics probe after the window failed while the process was alive: {c['metrics1']['error'][:80]}"))
        n = len(A["reqs"])
        miss = sum(1 for q in A["reqs"] if not is_complete(q))
        A["n_missing"] = miss
        if n == 0 or miss / n > V.MISSING_MAX:
            F["window"].append(("unfinished", f"missing: {miss} of {n} requests unfinished (> {100 * V.MISSING_MAX:.0f} %)"))
        F["window"] += [(k, f"{k}: {t} in the server log after the window started") for k, t in _classify_leak_text(post)]
    if st == "ERROR" and F["window"]:                                  # a runner exception after the window started while the server's death / hang / faults are recorded: the recorded fault decides
        F["boot"] = [x for x in F["boot"] if not x.startswith("boot: status ERROR")]
    pre_hits = _classify_leak_text(pre)
    F["boot"] += [f"leak: {t} in the server log BEFORE the window started (boot / warm-up / idle)" for _, t in pre_hits]
    lh = r.get("leak_hits")
    if lh is None:
        F["boot"].append("leak: result.json has no leak_hits")
    F["evidence"] = platform_evidence(A)
    return F


def flat(F: dict) -> list:
    return F["trace_hash"] + F["mode"] + F["integrity"] + F["flush"] + F["boot"] + [t for _, t in F["window"]]


def arm_problems(A: dict, rd: dict) -> list:
    return flat(arm_findings(A, rd))


def classify_round(arms: dict, rd: dict, n6_unfinished: bool = False) -> dict:
    """PREREG rev0.2/0.3 sec 7.  Order: (1) a P-only window fault is decided FIRST -- whenever P has a valid window of its own, N6 has no finding at all, P and N6 agree on window hash and pool size, and there
    is no platform evidence for P: the round is a P fault whatever F0 / N3 did (audit r2 M-2); (2) otherwise the round is void for: N6 fault, P and N6 both faulty, window-hash / mode mismatch of any arm,
    flush / boot / integrity failure of P or N6, platform evidence with a P / N6 window fault, a pool-size or hash disagreement; (3) F0 / N3 problems only drop that arm for the round.
    n6_unfinished (only for a Job cut from outside): N6 of this round never finished, so it has no recorded fault and cannot clear P.
    Cross-arm checks (pool size, hash) look only at arms whose server became ready / whose window ran."""
    out = {"round": rd["round"], "k": rd["k"], "per_arm": {}, "findings": {}, "problems": [], "void_reasons": [], "p_faults": [], "dropped": [], "status": "valid"}
    Fs = {}
    for arm in V.ARMS:
        Fs[arm] = arm_findings(arms[arm], rd)
        out["per_arm"][arm] = flat(Fs[arm])
        out["findings"][arm] = {k: ([f"{kind}: {t}" for kind, t in v] if k == "window" else v) for k, v in Fs[arm].items()}

    def pool_of(a):
        return arms[a].get("boot", {}).get("facts", {}).get("max_total_num_tokens")

    def cross(arm_list):
        """Disagreements between the given arms (ready arms only for the pool, arms with a window for the hash)."""
        msgs = []
        pools = {a: pool_of(a) for a in arm_list if arms[a].get("present") and arms[a].get("ready")}
        if len(set(pools.values())) > 1:
            msgs.append(f"boot: max_total_num_tokens differs between arms {pools}")
        hashes = {a: (arms[a].get("cell") or {}).get("trace_hash") for a in arm_list if arms[a].get("cell")}
        if len(set(hashes.values())) > 1:
            msgs.append(f"trace: arms replayed different window hashes {hashes}")
        return msgs

    def own_void(arm):
        F = Fs[arm]
        return F["trace_hash"] + F["mode"] + F["integrity"] + F["flush"] + F["boot"]
    win = {arm: Fs[arm]["window"] for arm in ("P", "N6")}
    p_first = bool(win["P"]) and not own_void("P") and (n6_unfinished or not flat(Fs["N6"])) and not Fs["P"]["evidence"] and not cross(["P"] if n6_unfinished else ["P", "N6"])
    if p_first:
        out["status"] = "p_fault"
        out["p_faults"] = [f"{k}: {t}" for k, t in win["P"]]
        out["dropped"] = [a for a in ("F0", "N3") if flat(Fs[a])]
        out["problems"] = list(out["p_faults"])
        out["valid"], out["p_only_fault"] = False, True
        return out
    void = cross(V.ARMS)
    for arm in V.ARMS:
        F = Fs[arm]
        void += [f"{arm}: {x}" for x in F["trace_hash"] + F["mode"]]                       # any arm: wrong window / wrong mode
        if arm in ("P", "N6"):
            void += [f"{arm}: {x}" for x in F["integrity"] + F["flush"] + F["boot"]]
        elif F["integrity"] or F["flush"] or F["boot"] or F["window"]:
            out["dropped"].append(arm)                                                        # F0 / N3 only: that arm's values for this round are left out
    for arm in ("P", "N6"):
        if win[arm] and Fs[arm]["evidence"]:
            void.append(f"{arm}: window fault {[k for k, _ in win[arm]]} with recorded platform evidence {Fs[arm]['evidence']} (hardware / platform cause: the round is void, not a P failure)")
    if void:
        out["status"], out["void_reasons"] = "void", void
    elif win["N6"]:
        out["status"], out["void_reasons"] = "void", [f"N6: window fault {[k for k, _ in win['N6']]}" + (" (P also faulted)" if win["P"] else "")]
    elif win["P"]:                                                                              # reached only through a rule that kept p_first false without a void reason (defensive)
        out["status"] = "p_fault"
        out["p_faults"] = [f"{k}: {t}" for k, t in win["P"]]
    out["problems"] = out["void_reasons"] + out["p_faults"]
    out["valid"] = out["status"] == "valid"
    out["p_only_fault"] = out["status"] == "p_fault"
    return out


round_validity = classify_round


# ------------------------------------------------------------------ metrics ----------------------------------------------------------------
def request_flags(q: dict, sp: dict) -> dict:
    """Per-request outcome flags (one place, so every metric uses the same definitions).  ttft / cumulative / itl: ps_metrics.  `dec` and `joint_strict` also require completion."""
    t = M.ttft(q)
    ttft_ok = (q.get("first_s") is not None) and t is not None and t <= M.ttft_deadline(q["input_len"], sp["k"], sp["floor"], sp["t_min"])
    cum = M.cumulative_ok(q, sp["tpot"])
    p = M.itl_p95(q)
    comp = is_complete(q)
    return {"cls": M.length_class(q["input_len"]), "ttft": ttft_ok, "dec": comp and cum, "dec_asdef": cum, "joint_strict": ttft_ok and comp and cum, "joint_asdef": ttft_ok and cum,
            "goodput": ttft_ok and (p is None or p <= sp["tpot"])}


def arm_metrics(A: dict, sp: dict) -> dict:
    reqs = A["reqs"]
    fl = [request_flags(q, sp) for q in reqs]
    out = {"n": len(reqs), "class_n": {c: sum(1 for f in fl if f["cls"] == c) for c in M.CLASS_NAMES}}
    for key in ("ttft", "dec", "dec_asdef", "joint_strict", "joint_asdef", "goodput"):
        out["ok_" + key] = sum(1 for f in fl if f[key])
        out["ok_" + key + "_class"] = {c: sum(1 for f in fl if f[key] and f["cls"] == c) for c in M.CLASS_NAMES}
    tv = [M.ttft(q) for q in reqs]
    out.update({"ok_dec_asdefined": out["ok_dec_asdef"], "ttft": M.pctl(tv), "ttft_class": {c: M.pctl([M.ttft(q) for q in reqs if M.length_class(q["input_len"]) == c]) for c in M.CLASS_NAMES},
                "n_unfinished": sum(1 for q in reqs if not is_complete(q)), "n_aborted_at_drain": sum(1 for q in reqs if q["aborted_at_drain"])})
    return out


def counters(A: dict, rd: dict) -> dict:
    """PREREG section 6 descriptive counters of the window + resumes that shared a batch."""
    cell = A["cell"] or {}
    t0 = cell.get("t_load_start_wall", 0.0)
    t1 = t0 + V.CELL_S + V.DRAIN_S + 10.0
    ev = [e for e in A["events"] if t0 - 1.0 <= e.get("wall", 0) <= t1]
    out = {"park_urgent": 0, "park_decode": 0, "resume_parked_forced": 0, "resume_parked_unforced": 0, "resume_yield": 0, "resume_trivial": 0, "refuse_max_parked": 0,
           "refuse_infeasible": 0, "abort_parked": 0, "gate_on": 0, "gate_off": 0}
    rows = []
    lb = (A["cell"] or {}).get("log_bytes")
    if lb:
        raw_log = A["log_text"].encode("utf-8", "replace")[lb[0]:lb[1]].decode("utf-8", "replace")
        rows = PGA.parse_lines(raw_log)
        out["retract_log_lines"] = len(_RETRACT.findall(raw_log))
    pf = [r for r in rows if r["kind"] == "prefill" and t0 - 1.0 <= r["t"] <= t1]
    out_len = {q["request_id"]: q["output_len"] for q in A["reqs"]}
    parks = {}
    dwell, kv_s, slot_s = [], 0.0, 0.0
    shared = alone = unaligned = 0
    for e in ev:
        k = e.get("ev")
        if k == "park":
            out["park_" + e.get("reason", "urgent")] = out.get("park_" + e.get("reason", "urgent"), 0) + 1
            parks[e["rid"]] = e
        elif k == "resume":
            kind, forced = e.get("kind"), bool(e.get("forced"))
            if kind == "parked":
                out["resume_parked_forced" if forced else "resume_parked_unforced"] += 1
                dwell.append(e.get("dwell_s", 0.0))
                slot_s += e.get("dwell_s", 0.0)
                pk = parks.pop(e["rid"], None)
                if pk is not None:
                    rem = pk.get("input_len", 0) - pk.get("prefilled", 0)
                    mx = out_len.get(str(e["rid"]).split(".")[-1], 0)
                    kv_s += (rem + min(mx, 4096)) * e.get("dwell_s", 0.0)
                i = bisect.bisect_left([r["t"] for r in pf], e.get("wall", 0) - EVENT_TOL_S)
                if i >= len(pf) or pf[i]["t"] - e["wall"] > 2.0 * 60:
                    unaligned += 1
                elif (pf[i]["new_seq"] or 1) >= 2:
                    shared += 1
                else:
                    alone += 1
            elif kind == "yield":
                out["resume_yield"] += 1
            else:
                out["resume_trivial"] += 1
        elif k == "refuse":
            out["refuse_" + ("max_parked" if e.get("why") == "max_parked" else "infeasible")] += 1
        elif k == "abort_parked":
            out["abort_parked"] += 1
        elif k == "gate":
            out["gate_on" if e.get("on") else "gate_off"] += 1
    out["resume_parked_shared_batch"], out["resume_parked_alone"], out["resume_parked_unaligned"] = shared, alone, unaligned
    out["dwell_s"] = M.pctl(dwell) if dwell else None
    out["dwell_max_s"] = max(dwell) if dwell else None
    out["parked_mamba_slot_s"], out["parked_kv_reserved_token_s"] = slot_s, kv_s
    cs = [e["c"] for e in A["events"] if "c" in e]
    inwin = [e["c"] for e in ev if "c" in e]
    pre = [e["c"] for e in A["events"] if "c" in e and e.get("wall", 0) < t0 - 1.0]
    if inwin:
        base = pre[-1] if pre else {"iters": 0, "host_s": 0.0, "gated_iters": 0, "hold_iters": 0}
        out["gated_iters"] = inwin[-1].get("gated_iters", 0) - base.get("gated_iters", 0)
        out["hold_iters"] = inwin[-1].get("hold_iters", 0) - base.get("hold_iters", 0)
        out["host_s"] = inwin[-1].get("host_s", 0.0) - base.get("host_s", 0.0)
        out["controller_iters"] = inwin[-1].get("iters", 0) - base.get("iters", 0)
        out["max_parked_seen"] = max(c.get("max_parked", 0) for c in inwin)
        out["n_prefill_batches_in_window"] = len(pf)
        # the controller exports no busy-iteration counter: host_s per Prefill batch (a busy iteration by definition) and per controller iteration (idle loops included) are both given
        out["host_s_per_prefill_batch"] = (out["host_s"] / len(pf)) if pf else None
        out["host_s_per_controller_iter"] = (out["host_s"] / out["controller_iters"]) if out["controller_iters"] else None
    out["total_retractions_client"] = sum(1 for q in A["reqs"] if (q.get("total_retractions") or 0) > 0)
    return out


# ------------------------------------------------------------------ verdict -----------------------------------------------------------------
def bootstrap_delta(rounds: list, reps: int, seed: int = V.SEED_BOOT) -> dict:
    """Request-level stratified bootstrap (resample requests inside each round, jointly for P and N6 = the same arrivals) of the mean over rounds of (P - N6) TTFT attainment [descriptive]."""
    rng = random.Random(f"{seed}:serve")
    sets = []
    for r in rounds:
        p = {q["request_id"]: q for q in r["reqs"]["P"]}
        n6 = {q["request_id"]: q for q in r["reqs"]["N6"]}
        ids = sorted(set(p) & set(n6))
        sets.append([(1 if r["ok"]["P"].get(i) else 0) - (1 if r["ok"]["N6"].get(i) else 0) for i in ids])
    vals = []
    for _ in range(reps):
        vals.append(sum(sum(s[rng.randrange(len(s))] for _ in s) / len(s) for s in sets) / len(sets))
    vals.sort()
    return {"reps": reps, "lo": 100 * vals[int(0.025 * reps)], "hi": 100 * vals[min(reps - 1, int(0.975 * reps))], "seed": seed}


# ---- the judgment rules (PREREG rev0.2 sec 7), one small function each -------------------------------------------------------------------------------------------------
def rule_gain(delta_mean_pp: float, t_ci_pp: list) -> bool:
    """Gain condition: mean delta >= 3 pp AND lower t bound > 0.  (The old 'all rounds positive' condition is removed: it is implied by this one with 4 rounds.)"""
    return delta_mean_pp >= V.PASS_DELTA_PP and t_ci_pp[0] > 0


def rule_class_ttft_loss(cls: dict) -> list:
    """Harm 1: eligible classes whose pooled TTFT attainment loss (N6 - P) exceeds the limit."""
    return [c for c, r in cls.items() if r["eligible"] and r["ttft_loss_pp"] is not None and r["ttft_loss_pp"] > V.CLASS_LOSS_PP]


def rule_decode_guardrail(cls: dict, dec_all_loss_pp) -> dict:
    """Harm 2: overall UNCONDITIONAL cumulative-deadline loss > 3 pp, or an eligible class whose JOINT 'TTFT met AND cumulative met' loss > 3 pp (rev0.2: class guardrail = joint).
    The old per-class unconditional losses stay in class.dec_loss_pp and are reported next to it."""
    return {"overall": dec_all_loss_pp is not None and dec_all_loss_pp > V.GUARD_LOSS_PP,
            "classes": [c for c, r in cls.items() if r["eligible"] and r["joint_loss_pp"] is not None and r["joint_loss_pp"] > V.GUARD_LOSS_PP]}


def rule_goodput_guardrail(goodput_delta_pp) -> bool:
    """Goodput is NOT a judgment input (rev0.2 sec 6): always False; it is printed in the first table."""
    return False


def gain_label(gain_ok: bool, t_upper_pp: float):
    """Unmet gain: FAIL_NO_GAIN only when the t upper bound is below 3 pp, otherwise UNRESOLVED (does not close the claim)."""
    if gain_ok:
        return "GAIN"
    return "FAIL_NO_GAIN" if t_upper_pp < V.PASS_DELTA_PP else "UNRESOLVED"


def verdict_label(degenerate: bool, gain: str, class_harm: bool, guard_harm: bool) -> str:
    """Order of rev0.2 sec 7 after the fault / validity steps: degenerate -> gain label -> (when the gain condition is met) harm -> PASS.  Harm flags are always computed by the caller."""
    if degenerate:
        return "NO_VERDICT_DEGENERATE"
    if gain != "GAIN":
        return gain
    if class_harm and guard_harm:
        return "FAIL_CLASS_LOSS_AND_GUARDRAIL"            # the text lists the two labels separately; both present is not defined (reported as ambiguity)
    if class_harm:
        return "FAIL_CLASS_LOSS"
    if guard_harm:
        return "FAIL_GUARDRAIL"
    return "PASS"


def pooled_attain(rounds: list, key: str) -> dict:
    out = {}
    for a in V.ARMS:
        rs = [r for r in rounds if a in r["met"]]
        n = sum(r["met"][a]["n"] for r in rs)
        out[a] = frac(sum(r["met"][a][key] for r in rs), n) if rs else None
    return out


def per_round_delta_pp(rounds: list, key: str) -> list:
    return [pp(r["met"]["P"][key] / r["met"]["P"]["n"] - r["met"]["N6"][key] / r["met"]["N6"]["n"]) for r in rounds]


def first_table(rounds: list) -> dict:
    """The first output table (rev0.2 sec 6): TTFT attainment, joint ('TTFT met AND cumulative decode met') and goodput side by side, per arm pooled and per round, with P - N6.  No label depends on it."""
    keys = (("ttft", "ok_ttft"), ("joint", "ok_joint_strict"), ("goodput", "ok_goodput"))
    t = {"columns": ["ttft", "joint", "goodput"], "pooled": {}, "per_round": []}
    pooled = {name: pooled_attain(rounds, key) for name, key in keys}
    for arm in V.ARMS:
        t["pooled"][arm] = {name: pooled[name][arm] for name, _ in keys}
    t["pooled"]["delta_P_minus_N6_pp"] = {name: (pp(pooled[name]["P"] - pooled[name]["N6"]) if pooled[name]["P"] is not None and pooled[name]["N6"] is not None else None) for name, _ in keys}
    for r in rounds:
        row = {"round": r["round"], "k": r["k"]}
        for arm in V.ARMS:
            if arm in r["met"]:
                row[arm] = {name: r["met"][arm][key] / r["met"][arm]["n"] for name, key in keys}
        row["delta_P_minus_N6_pp"] = {name: pp(r["met"]["P"][key] / r["met"]["P"]["n"] - r["met"]["N6"][key] / r["met"]["N6"]["n"]) for name, key in keys}
        t["per_round"].append(row)
    return t


def describe(rounds: list, sim_refs, t_ci=None) -> dict:
    """DESCRIPTIVE outputs; none of them enters a label."""
    out = {}
    cls = {}
    for c in M.CLASS_NAMES:
        n = {a: sum(r["met"][a]["class_n"][c] for r in rounds if a in r["met"]) for a in V.ARMS}
        row = {"n": n}
        for key in ("joint_strict", "joint_asdef", "goodput", "ttft", "dec"):
            okc = {a: frac(sum(r["met"][a]["ok_" + key + "_class"][c] for r in rounds if a in r["met"]), n[a]) if n[a] else None for a in V.ARMS}
            row[key] = okc
            row[key + "_loss_pp"] = pp(okc["N6"] - okc["P"]) if okc["N6"] is not None and okc["P"] is not None else None
        cls[c] = row
    out["class_losses_pp_P_vs_N6"] = cls
    out["overall"] = {}
    for key in ("ttft", "dec", "joint_strict", "joint_asdef", "goodput"):
        pa = pooled_attain(rounds, "ok_" + key)
        pr = per_round_delta_pp(rounds, "ok_" + key)
        out["overall"][key] = {"pooled": pa, "delta_P_minus_N6_pooled_pp": pp(pa["P"] - pa["N6"]), "per_round_delta_pp": pr, "mean_round_delta_pp": sum(pr) / len(pr)}
    out["sim_reference"] = sim_compare(rounds, sim_refs, t_ci)
    return out


def load_sim_refs():
    p = HERE / "SV_SIM_REFS_2026-12-15.json"
    return json.loads(p.read_text()) if p.exists() else None


def sim_compare(rounds: list, sim, t_ci=None) -> dict:
    """Rev0.2 sec 8, descriptive: serving vs the simulator's MATCHED four-window values (F0, N3, N6, P, per window and pooled) and the simulator P - N6 delta against the serving (a) interval;
    F0 at k = 0 / 16 against Job 3's measured F0 attainment (substrate check)."""
    if not sim:
        return {"available": False}
    res = {"available": True, "retune_sha256": sim.get("retune_sha256"), "per_window": {}, "pooled": {}, "broken": []}
    for r in rounds:
        k = str(r["k"])
        sw = sim["per_window"].get(k)
        if not sw:
            continue
        row = {}
        for a in V.ARMS:
            if a in r["met"]:
                serve = r["met"][a]["ok_ttft"] / r["met"][a]["n"]
                row[a] = {"serve": serve, "sim": sw[a]["ttft_attain"], "diff_pp": pp(serve - sw[a]["ttft_attain"])}
        row["delta_P_minus_N6_pp"] = {"serve": pp(row["P"]["serve"] - row["N6"]["serve"]), "sim": sw["delta_P_minus_N6_ttft_pp"]}
        if "F0" in row and r["k"] in V.JOB3_F0_ATTAIN:
            lo, hi = V.JOB3_F0_ATTAIN[r["k"]]
            row["F0_vs_job3_measured"] = {"job3": [lo, hi], "serve": row["F0"]["serve"], "diff_pp_vs_mean": pp(row["F0"]["serve"] - (lo + hi) / 2)}
        res["per_window"][k] = row
    pa = pooled_attain(rounds, "ok_ttft")
    for a in V.ARMS:
        if pa[a] is not None:
            res["pooled"][a] = {"serve": pa[a], "sim": sim["pooled"][a]["ttft_attain"], "diff_pp": pp(pa[a] - sim["pooled"][a]["ttft_attain"])}
            if a in ("F0", "N6", "P") and abs(res["pooled"][a]["diff_pp"]) > 100 * V.SIM_TOL:
                res["broken"].append(f"{a} pooled attainment {pp(pa[a]):.1f} % is {res['pooled'][a]['diff_pp']:+.1f} pp from the simulator ({100 * sim['pooled'][a]['ttft_attain']:.1f} %): outside +-{100 * V.SIM_TOL:.0f} pp")
    res["pooled"]["delta_P_minus_N6_pp"] = {"serve": pp(pa["P"] - pa["N6"]), "sim": sim["pooled"]["delta_P_minus_N6_ttft_pp"]}
    sim_delta = sim["pooled"].get("mean_window_delta_ttft_pp", sim["pooled"]["delta_P_minus_N6_ttft_pp"])      # same estimand as the (a) interval: the mean of the per-window deltas
    res["pooled"]["delta_P_minus_N6_pp"]["sim_mean_of_windows"] = sim_delta
    if t_ci is not None and not (t_ci[0] <= sim_delta <= t_ci[1]):
        res["broken"].append(f"simulator mean window Delta {sim_delta:+.1f} pp is outside the serving (a) interval [{t_ci[0]:+.1f}, {t_ci[1]:+.1f}]")
    res["transfer_broken"] = bool(res["broken"])
    return res


def decide(rounds: list, boot_reps: int = V.BOOT_REPS, sim_refs=None) -> dict:
    """rounds: valid rounds (>= 4 already checked), each {k, met: {arm: arm_metrics} (an arm dropped for a round is absent), reqs, ok}.  PREREG rev0.2 section 7."""
    out = {"n_rounds": len(rounds)}
    arms = V.ARMS
    out["pooled_ttft_attain"] = pooled_attain(rounds, "ok_ttft")
    out["pooled_dec_attain"] = pooled_attain(rounds, "ok_dec")
    f0 = out["pooled_ttft_attain"]["F0"]
    out["degenerate_check"] = "not possible (no valid F0 round): continuing" if f0 is None else ("degenerate" if (f0 < V.DEGENERATE_LO or f0 > V.DEGENERATE_HI) else "ok")
    out["per_round_delta_pp"] = per_round_delta_pp(rounds, "ok_ttft")
    ci = t_interval_df3([d / 100.0 for d in out["per_round_delta_pp"]])
    out["delta_mean_pp"], out["delta_sd_pp"] = pp(ci["mean"]), pp(ci["sd"])
    out["t_ci_df3_pp"] = [pp(ci["lo"]), pp(ci["hi"])]
    out["delta_pooled_requests_pp_descriptive"] = pp(out["pooled_ttft_attain"]["P"] - out["pooled_ttft_attain"]["N6"])
    out["bootstrap_ci_pp_descriptive"] = bootstrap_delta(rounds, boot_reps) if boot_reps else None
    cls = {}
    for c in M.CLASS_NAMES:
        n = {a: sum(r["met"][a]["class_n"][c] for r in rounds if a in r["met"]) for a in arms}
        row = {"n": n["N6"], "n_by_arm": n, "eligible": n["N6"] >= V.CLASS_MIN_N and n["P"] >= V.CLASS_MIN_N}
        for key, name in (("ok_ttft_class", "ttft"), ("ok_dec_class", "dec"), ("ok_joint_strict_class", "joint")):
            okc = {a: (frac(sum(r["met"][a][key][c] for r in rounds if a in r["met"]), n[a]) if n[a] else None) for a in arms}
            row[name] = okc
            row[name + "_loss_pp"] = pp(okc["N6"] - okc["P"]) if okc["N6"] is not None and okc["P"] is not None else None
        cls[c] = row
    out["class"] = cls
    out["ttft_class_loss_fail"] = rule_class_ttft_loss(cls)
    dec_all = pp(out["pooled_dec_attain"]["N6"] - out["pooled_dec_attain"]["P"])
    out["decode_loss_overall_pp"] = dec_all
    g = rule_decode_guardrail(cls, dec_all)
    out["decode_loss_fail_overall"], out["decode_loss_fail_classes_joint"] = g["overall"], g["classes"]
    out["decode_loss_unconditional_class_values_pp"] = {c: r["dec_loss_pp"] for c, r in cls.items()}                     # old per-class rule: reported only
    out["n_rounds_delta_gt_0_descriptive"] = sum(1 for d in out["per_round_delta_pp"] if d > 0)
    gain_ok = rule_gain(out["delta_mean_pp"], out["t_ci_df3_pp"])
    out["gain_condition_met"] = gain_ok
    out["gain_label"] = gain_label(gain_ok, out["t_ci_df3_pp"][1])
    harm_class, harm_guard = bool(out["ttft_class_loss_fail"]), bool(g["overall"] or g["classes"])
    out["harm_flags"] = {"class_ttft_loss": out["ttft_class_loss_fail"], "overall_cumulative_loss": g["overall"], "class_joint_loss": g["classes"], "goodput_guardrail": rule_goodput_guardrail(None)}   # always computed and printed
    out["pass_conditions"] = {"gain": gain_ok, "no_class_ttft_loss": not harm_class, "no_decode_loss": not harm_guard}
    out["verdict"] = verdict_label(out["degenerate_check"] == "degenerate", out["gain_label"], harm_class, harm_guard)
    out["first_table"] = first_table(rounds)
    out["descriptive"] = describe(rounds, sim_refs, out["t_ci_df3_pp"])
    return out


# ------------------------------------------------------------------ job level --------------------------------------------------------------
def _reasons(row: str):
    try:
        return int(str(row).split(",")[-1].strip(), 16)
    except ValueError:
        return None


def substrate(raw: Path) -> dict:
    """GPU uuid / driver / host and clock-throttle (power cap = bit 0x4, HW slowdown 0x8, SW thermal 0x20, HW thermal 0x40) observations of one Job, from the runner's nvidia-smi snapshots."""
    out = {"gpu_csv": None, "host": None, "snapshots": 0, "throttle_snapshots": {"sw_power_cap_0x4": 0, "hw_slowdown_0x8": 0, "sw_thermal_0x20": 0, "hw_thermal_0x40": 0}, "uuids": [], "drivers": [], "per_arm_power_cap": {}}
    p = raw / "substrate_gpu.csv"
    out["gpu_csv"] = p.read_text().strip().splitlines() if p.exists() else None
    h = raw / "substrate_host.txt"
    out["host"] = h.read_text().strip() if h.exists() else None
    for d in sorted((raw / "boots").glob("*")) if (raw / "boots").exists() else []:
        snaps = []
        cp = d / "clk_snapshots.json"
        if cp.exists():
            snaps += [r for x in json.loads(cp.read_text()) for r in x.get("rows", [])]
        for cell in (d / "cells").glob("*/cell.json") if (d / "cells").exists() else []:
            c = json.loads(cell.read_text())
            for key in ("smi0", "smi1"):
                snaps += (c.get(key) or {}).get("rows", [])
        n4 = 0
        for row in snaps:
            f = str(row).split(",")
            if len(f) > 3 and f[1].strip().startswith("GPU-"):
                if f[1].strip() not in out["uuids"]:
                    out["uuids"].append(f[1].strip())
                if f[3].strip() not in out["drivers"]:
                    out["drivers"].append(f[3].strip())
            rs = _reasons(row)
            if rs is None:
                continue
            out["snapshots"] += 1
            for bit, key in ((0x4, "sw_power_cap_0x4"), (0x8, "hw_slowdown_0x8"), (0x20, "sw_thermal_0x20"), (0x40, "hw_thermal_0x40")):
                if rs & bit:
                    out["throttle_snapshots"][key] += 1
                    if bit == 0x4:
                        n4 += 1
        out["per_arm_power_cap"][d.name] = n4
    return out


def load_job(raw, part: str) -> dict:
    """valid = the Job can be compared.  cut = it was stopped from outside (RUN_DONE TERMINATED, or no RUN_DONE: killed); fault_usable = nothing else is wrong with it, so a P fault recorded by an arm
    that had finished still counts (user decision 2026-12-16, audit r2 M-5)."""
    J = {"part": part, "raw": str(raw), "present": False, "valid": False, "cut": False, "fault_usable": False, "problems": [], "rounds": []}
    raw = Path(raw) if raw else None
    if raw is None or not raw.exists():
        J["problems"].append("job directory missing")
        return J
    J["present"] = True
    cut_why = []
    rd_p = raw / "RUN_DONE.json"
    if not rd_p.exists():
        cut_why.append("RUN_DONE.json missing (the Job did not finish)")
        rd_p = raw / "PROGRESS.json"
        if not rd_p.exists():
            J["problems"] += cut_why
            return J
    rdn = json.loads(rd_p.read_text())
    J["run_done"] = {k: rdn.get(k) for k in ("job", "part", "status", "plan_sha", "elapsed_min")}
    if rdn.get("status") == "TERMINATED":
        cut_why.append("RUN_DONE status TERMINATED (a Job stopped from outside is not compared)")
    elif not cut_why and rdn.get("status") not in ("DONE", "INCOMPLETE"):          # INCOMPLETE = some arm did not finish: judged per round below; PREFLIGHT_FAIL / anything else = no usable Job
        J["problems"].append(f"RUN_DONE status {rdn.get('status')} (an aborted Job is not scored against any arm)")
    J["cut"] = bool(cut_why)
    if rdn.get("part") != part:
        J["problems"].append(f"RUN_DONE part {rdn.get('part')!r} != expected {part!r} (job directories swapped?)")
    exp_plan = V.sha(V.plan(part))
    if rdn.get("plan_sha") != exp_plan:
        J["problems"].append("plan sha differs from sv_spec.plan(part) (arm order / windows / argv / env changed)")
    if J["cut"] and not (raw / "SHA256SUMS").exists():
        cut_why.append("sums: SHA256SUMS missing (killed before it was written; finished arms carry their own checksums)")
    else:
        J["problems"] += [f"sums: {x}" for x in verify_sums(raw)]
    pfp = raw / "preflight.json"
    if not pfp.exists():
        J["problems"].append("preflight.json missing")
    else:
        pf = json.loads(pfp.read_text())
        J["preflight_problems"] = pf.get("problems")
        if pf.get("problems"):
            J["problems"].append("preflight problems: " + "; ".join(pf["problems"])[:300])
        if pf.get("config_sha256") != V.CONFIG_SHA256 or pf.get("trace_sha256") != V.TRACE_SHA256:
            J["problems"].append("preflight config / trace sha != registered")
    dg = raw / "engine_digest_patched.txt"
    if not dg.exists() or f"actual={V.ENGINE_DIGEST_PREEMPT}" not in dg.read_text() or "match=True" not in dg.read_text():
        J["problems"].append("engine digest check (8a1443fc) missing or not matched")
    J["fault_usable"] = not J["problems"]
    J["problems"] = cut_why + J["problems"]
    J["valid"] = not J["problems"]
    return J


def arm_sums_state(d: Path) -> str:
    """ok / unfinished (no checksum file: the arm was not finished) / bad."""
    f = d / V.ARM_SUMS
    if not f.exists():
        return "unfinished"
    want = dict(reversed(ln.split("  ", 1)) for ln in f.read_text().splitlines() if ln.strip())
    have = {str(p.relative_to(d)): sha256_file(p) for p in d.rglob("*") if p.is_file() and p.name != V.ARM_SUMS}
    return "ok" if want and want == have else "bad"


def load_round(J: dict, rd: dict) -> tuple:
    """(arms, n6_unfinished).  In a cut Job only arms whose own checksums verify are read."""
    raw, arms, state = Path(J["raw"]), {}, {}
    for a in V.ARMS:
        if J.get("cut"):
            d = raw / "boots" / f"R{rd['round']}_{a}"
            d1 = d.with_name(d.name + ".attempt1")
            state[a] = arm_sums_state(d1 if d1.exists() else d)
            if state[a] != "ok":
                arms[a] = {"arm": a, "present": False, "problems": [f"boot: arm {state[a]} when the Job was cut"]}
                continue
        arms[a] = load_arm(raw, rd, a)
    return arms, state.get("N6") == "unfinished"


def recorded_p_faults(J: dict) -> list:
    """Rounds of a usable or cut Job in which P alone has a recorded window fault."""
    out = []
    if J["fault_usable"]:
        for rd in V.plan(J["part"])["rounds"]:
            arms, n6u = load_round(J, rd)
            v = classify_round(arms, rd, n6u)
            if v["status"] == "p_fault":
                out.append({"part": J["part"], "round": rd["round"], "k": rd["k"], "p_faults": v["p_faults"], "n6_unfinished": n6u})
    return out


def build_rounds(J: dict, sp: dict, with_metrics: bool = True) -> list:
    out = []
    for rd in V.plan(J["part"])["rounds"]:
        arms, n6u = load_round(J, rd)
        val = classify_round(arms, rd, n6u)
        R = {"round": rd["round"], "k": rd["k"], "order": rd["order"], "validity": val, "counters": {a: counters(arms[a], rd) for a in V.ARMS if arms[a].get("present") and arms[a].get("cell")}}
        if val["valid"] and with_metrics:
            keep = [a for a in V.ARMS if a not in val["dropped"]]
            R["met"] = {a: arm_metrics(arms[a], sp) for a in keep}
            R["reqs"] = {a: arms[a]["reqs"] for a in keep}
            R["ok"] = {a: {q["request_id"]: ((q.get("first_s") is not None) and M.ttft(q) is not None and M.ttft(q) <= M.ttft_deadline(q["input_len"], sp["k"], sp["floor"], sp["t_min"])) for q in arms[a]["reqs"]} for a in keep}
        out.append(R)
    return out


def strip(R: dict) -> dict:
    return {k: v for k, v in R.items() if k not in ("reqs", "ok")}


def attempt_report(path, part: str, sp: dict) -> dict:
    """One attempt (a Job directory): structure validity + per-round classification, no attainment."""
    J = load_job(path, part)
    rep = {"path": str(path), "part": part, "job_valid": J["valid"], "job_problems": J["problems"], "present": J["present"], "status": (J.get("run_done") or {}).get("status"), "rounds": []}
    if J["present"] and J.get("run_done") and J["valid"]:
        rep["rounds"] = [{"round": R["round"], "k": R["k"], "status": R["validity"]["status"], "void_reasons": R["validity"]["void_reasons"], "p_faults": R["validity"]["p_faults"],
                          "dropped": R["validity"]["dropped"]} for R in build_rounds(J, sp, with_metrics=False)]
    rep["void"] = (not J["valid"]) or any(r["status"] == "void" for r in rep["rounds"])
    rep["recorded_p_faults"] = recorded_p_faults(J)                      # also from a Job that was cut from outside
    rep["p_fault"] = bool(rep["recorded_p_faults"])
    return rep, J


def no_comparison(res: dict, JA: dict, JB: dict, sp: dict) -> dict:
    """A Job is missing, invalid or cut: no arm comparison.  A P fault that was completely recorded is still FAIL_ENGINE_FAULT (user decision 2026-12-16, audit r2 M-5), whichever Job it is in."""
    bad = [p for p, J in (("A", JA), ("B", JB)) if not J["valid"]]
    faults = recorded_p_faults(JA) + recorded_p_faults(JB)
    if faults:
        res["verdict"], res["recorded_p_faults"] = "FAIL_ENGINE_FAULT", faults
        res["reason"] = f"Job(s) {bad} missing, invalid or cut; P fault recorded: " + "; ".join(f"R{f['round']} (k={f['k']}): {f['p_faults']}" for f in faults)
    else:
        res["verdict"] = "NO_COMPARISON"
        res["reason"] = f"Job(s) {bad} missing or invalid -> no arm comparison is computed (PREREG sec 5/7): " + "; ".join((JA["problems"] + JB["problems"])[:4])
    vo = {}
    for p, J in (("A", JA), ("B", JB)):          # validity + counters only: attainment is never computed on this path
        if J["present"] and J.get("run_done"):
            vo[p] = [strip(R) for R in build_rounds(J, sp, with_metrics=False)]
    res["rounds_validity_only"] = vo
    return res


def compare(job_a, job_b, boot_reps: int = V.BOOT_REPS, replaced=None) -> dict:
    """job_a / job_b = the attempts that count; replaced = {"A": [paths], "B": [paths]} earlier attempts of the same Job that are replaced whole (rev0.2 sec 7: only for a void reason, never after
    FAIL_ENGINE_FAULT or UNRESOLVED).  All attempts are listed in the result."""
    sp = slo_params()
    replaced = replaced or {}
    res = {"schema": "pdmux.serve_pb_n6/v2", "verdict": None, "attempts": {"A": [], "B": []}}
    JA, JB = load_job(job_a, "A"), load_job(job_b, "B")
    res["jobs"] = {"A": {k: v for k, v in JA.items() if k != "rounds"}, "B": {k: v for k, v in JB.items() if k != "rounds"}}
    for part, cur in (("A", job_a), ("B", job_b)):
        for p in replaced.get(part, []):
            rep, _ = attempt_report(p, part, sp)
            rep["role"] = "replaced"
            res["attempts"][part].append(rep)
        res["attempts"][part].append({"path": str(cur), "part": part, "role": "counted"})
    bad_rep = [r for part in "AB" for r in res["attempts"][part] if r["role"] == "replaced"]
    pf_rep = [r for r in bad_rep if r["p_fault"]]
    if pf_rep:
        res["verdict"], res["reason"] = "FAIL_ENGINE_FAULT", f"replaced attempt(s) {[r['path'] for r in pf_rep]} contain a P-only window fault: FAIL_ENGINE_FAULT is never replaced"
        return res
    no_void = [r for r in bad_rep if not r["void"]]
    if no_void:
        res["verdict"], res["reason"] = "NO_COMPARISON", f"replacement without a void reason (attempt(s) {[r['path'] for r in no_void]} were valid): a Job is replaced for a void reason only"
        return res
    if not (JA["valid"] and JB["valid"]):
        return no_comparison(res, JA, JB, sp)
    rounds = build_rounds(JA, sp) + build_rounds(JB, sp)
    res["rounds"] = [strip(R) for R in rounds]
    res["substrate"] = {"A": substrate(Path(JA["raw"])), "B": substrate(Path(JB["raw"]))}
    p_fault = [R for R in rounds if R["validity"]["status"] == "p_fault"]
    valid = [R for R in rounds if R["validity"]["valid"]]
    res["n_valid_rounds"] = len(valid)
    res["p_fault_rounds"] = [R["round"] for R in p_fault]
    res["void_rounds"] = [R["round"] for R in rounds if R["validity"]["status"] == "void"]
    if p_fault:                                       # first rule of sec 7: a P-only window fault is FAIL_ENGINE_FAULT (hardware / platform evidence turns the round void instead)
        res["verdict"] = "FAIL_ENGINE_FAULT"
        res["reason"] = "; ".join(f"R{R['round']} (k={R['k']}): {R['validity']['p_faults']}" for R in p_fault)
        return res
    if len(valid) < 4:
        res["verdict"] = "NO_VERDICT_INVALID_ROUNDS"
        res["reason"] = f"valid rounds {len(valid)} < 4; void: " + "; ".join(f"R{R['round']}: {R['validity']['void_reasons'][:2]}" for R in rounds if R["validity"]["status"] == "void")
        return res
    valid.sort(key=lambda R: R["round"])
    d = decide(valid, boot_reps, load_sim_refs())
    res["decision"] = d
    res["verdict"] = d["verdict"]
    res["first_table"] = d["first_table"]
    res["dropped_arm_rounds"] = {R["round"]: R["validity"]["dropped"] for R in valid if R["validity"]["dropped"]}
    return res


def check_job(raw, part) -> dict:
    """In-Job report: validity and counters only (no attainment, no comparison)."""
    sp = slo_params()
    J = load_job(raw, part)
    rr = []
    if J["present"]:
        for rd in V.plan(part)["rounds"]:
            arms, n6u = load_round(J, rd)
            rr.append({"round": rd["round"], "k": rd["k"], "validity": round_validity(arms, rd, n6u), "counters": {a: counters(arms[a], rd) for a in V.ARMS if arms[a].get("present") and arms[a].get("cell")}})
    return {"job": {k: v for k, v in J.items() if k != "rounds"}, "rounds": rr, "substrate": substrate(Path(raw)) if J["present"] else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--raw", required=True)
    c.add_argument("--job", required=True, choices=("A", "B"))
    c.add_argument("--out", default="")
    k = sub.add_parser("compare")
    k.add_argument("--job-a", default="")
    k.add_argument("--job-b", default="")
    k.add_argument("--out", default="")
    k.add_argument("--boot-reps", type=int, default=V.BOOT_REPS)
    k.add_argument("--replaced-a", nargs="*", default=[])
    k.add_argument("--replaced-b", nargs="*", default=[])
    a = ap.parse_args(argv)
    res = check_job(a.raw, a.job) if a.cmd == "check" else compare(a.job_a or None, a.job_b or None, a.boot_reps, {"A": a.replaced_a, "B": a.replaced_b})
    txt = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    if a.cmd == "compare":
        if res.get("first_table"):
            t = res["first_table"]
            print("pooled          TTFT    joint   goodput   (joint = TTFT met AND cumulative decode met)")
            for arm in V.ARMS:
                print(f"  {arm:3s}          " + "  ".join(f"{100 * t['pooled'][arm][c]:6.1f}" if t["pooled"][arm][c] is not None else "     -" for c in t["columns"]))
            print("  P - N6 (pp)    " + "  ".join(f"{t['pooled']['delta_P_minus_N6_pp'][c]:+6.2f}" for c in t["columns"]))
        print(json.dumps({"verdict": res.get("verdict"), "reason": res.get("reason")}))
    else:
        print(json.dumps({"job_valid": res["job"]["valid"], "rounds": [r["validity"]["status"] for r in res["rounds"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
