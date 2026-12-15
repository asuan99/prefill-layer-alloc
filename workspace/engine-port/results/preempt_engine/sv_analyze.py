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
    A["events"] = [json.loads(x) for x in (d / "preempt_events.jsonl").read_text().splitlines() if x.strip()] if (d / "preempt_events.jsonl").exists() else []
    lp = d / "server.log"
    A["log_text"] = lp.read_text(errors="replace") if lp.exists() else ""
    return A


# ------------------------------------------------------------------ validity -------------------------------------------------------------
def arm_of(A: dict) -> str:
    return A["arm"]


def arm_problems(A: dict, rd: dict) -> list:
    """Reasons this arm's cell is unusable (prefix: boot / mode / server / leak / trace / missing / fault)."""
    P = []
    if not A.get("present"):
        return list(A["problems"])
    r = A["result"]
    if r.get("status") != "OK":
        P.append(f"boot: status {r.get('status')} {r.get('reason', '')[:120]}")
    mc = V.verify_mode(arm_of(A), Path(A["dir"]) / "preempt_events.jsonl")      # re-derived from the raw event file; mode_check.json is not trusted
    A["mode_recheck"] = mc
    if not mc["ok"]:
        P.append(f"mode: server record does not match arm {arm_of(A)}: {mc['why']}")
    if A["mode"] is None or not A["mode"].get("ok") or A["mode"].get("arm") != arm_of(A):
        P.append(f"mode: mode_check.json missing / not ok / for another arm ({(A['mode'] or {}).get('arm')})")
    if A["boot"].get("arm") != arm_of(A) or A["result"].get("arm") != arm_of(A) or A["boot"].get("arm_env") != V.ARM_ENV[arm_of(A)]:
        P.append("mode: boot.json / result.json arm or requested env differs from the directory's arm (swapped labels?)")
    f = A["boot"].get("facts", {})
    for k, v in V.EXPECT_BOOT.items():
        if f.get(k) != v:
            P.append(f"boot: fact {k}={f.get(k)} != registered {v}")
    if "disable_overlap_schedule=True" not in (f.get("server_args") or ""):
        P.append("boot: server_args dump does not show disable_overlap_schedule=True")
    if A["cell"] is None:
        P.append("missing: no cell.json (the window did not run)")
        return P
    if not r.get("alive_after") or not r.get("alive_at_end", True):
        P.append("server: died during or before the end of the window")
    lh = r.get("leak_hits")
    if lh is None or lh > 0:
        P.append(f"leak: {lh} leak / exception strings in the server log")
    if "Prefill out of memory" in A["log_text"]:
        P.append("fault: 'Prefill out of memory' in the server log (KV over-allocation)")
    if A["cell"].get("trace_hash") != rd["expect_hash"]:
        P.append(f"trace: window hash {str(A['cell'].get('trace_hash'))[:12]} != registered {rd['expect_hash'][:12]}")
    if A["cell"].get("n_requests") != rd["expect_n"]:
        P.append(f"trace: {A['cell'].get('n_requests')} requests != registered {rd['expect_n']}")
    n = len(A["reqs"])
    miss = sum(1 for q in A["reqs"] if not is_complete(q))
    A["n_missing"] = miss
    if n == 0 or miss / n > V.MISSING_MAX:
        P.append(f"missing: {miss} of {n} requests unfinished (> {100 * V.MISSING_MAX:.0f} %)")
    sg = (A["boot"].get("sglang_file") or "")
    if "tree_default" in sg:
        P.append(f"fault: sglang import path {sg} is not the patched tree")
    return P


def round_validity(arms: dict, rd: dict) -> dict:
    out = {"round": rd["round"], "k": rd["k"], "per_arm": {}, "problems": [], "valid": True, "p_only_fault": False}
    faulty = {}
    for arm in V.ARMS:
        pr = arm_problems(arms[arm], rd)
        out["per_arm"][arm] = pr
        if pr:
            faulty[arm] = pr
    pools = {a: arms[a].get("boot", {}).get("facts", {}).get("max_total_num_tokens") for a in V.ARMS if arms[a].get("present")}
    if len({v for v in pools.values()}) > 1:
        out["problems"].append(f"boot: max_total_num_tokens differs between arms {pools}")
    hashes = {a: (arms[a].get("cell") or {}).get("trace_hash") for a in V.ARMS}
    if len({h for h in hashes.values()}) > 1:
        out["problems"].append(f"trace: arms replayed different window hashes {hashes}")
    out["problems"] += [f"{a}: {p}" for a, ps in faulty.items() for p in ps]
    out["valid"] = not out["problems"]
    out["p_only_fault"] = set(faulty) == {"P"} and all(p.startswith("P:") for p in out["problems"])
    return out


# ------------------------------------------------------------------ metrics ----------------------------------------------------------------
def arm_metrics(A: dict, sp: dict) -> dict:
    reqs = A["reqs"]
    n = len(reqs)
    tt = M.attainment(reqs, sp["k"], sp["floor"], sp["t_min"])
    cls_n = tt["class_n"]
    ok_tt = {c: round((tt["class"][c] or 0.0) * cls_n[c]) for c in M.CLASS_NAMES}
    dec_strict = {c: 0 for c in M.CLASS_NAMES}
    dec_asdef = {c: 0 for c in M.CLASS_NAMES}
    for q in reqs:
        c = M.length_class(q["input_len"])
        dec_asdef[c] += 1 if M.cumulative_ok(q, sp["tpot"]) else 0
        dec_strict[c] += 1 if (is_complete(q) and M.cumulative_ok(q, sp["tpot"])) else 0
    joint = M.attainment(reqs, sp["k"], sp["floor"], sp["t_min"], sp["tpot"], "cum")
    good = M.attainment(reqs, sp["k"], sp["floor"], sp["t_min"], sp["tpot"], "itl")
    tv = [M.ttft(q) for q in reqs]
    return {"n": n, "class_n": cls_n, "ok_ttft": sum(ok_tt.values()), "ok_ttft_class": ok_tt, "ok_dec": sum(dec_strict.values()), "ok_dec_class": dec_strict,
            "ok_dec_asdefined": sum(dec_asdef.values()), "joint_attain": joint["all"], "goodput_attain": good["all"],
            "ttft": M.pctl(tv), "ttft_class": {c: M.pctl([M.ttft(q) for q in reqs if M.length_class(q["input_len"]) == c]) for c in M.CLASS_NAMES},
            "n_unfinished": sum(1 for q in reqs if not is_complete(q)), "n_aborted_at_drain": sum(1 for q in reqs if q["aborted_at_drain"])}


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
    pf = [r for r in rows if r["kind"] == "prefill"]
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


def decide(rounds: list, boot_reps: int = V.BOOT_REPS) -> dict:
    """rounds: valid rounds, each {k, met: {arm: arm_metrics}, reqs, ok}.  PREREG section 7 exactly."""
    out = {"n_rounds": len(rounds)}
    arms = V.ARMS
    pooled = {a: {"n": sum(r["met"][a]["n"] for r in rounds), "ok_ttft": sum(r["met"][a]["ok_ttft"] for r in rounds), "ok_dec": sum(r["met"][a]["ok_dec"] for r in rounds)} for a in arms}
    out["pooled_ttft_attain"] = {a: frac(pooled[a]["ok_ttft"], pooled[a]["n"]) for a in arms}
    out["pooled_dec_attain"] = {a: frac(pooled[a]["ok_dec"], pooled[a]["n"]) for a in arms}
    f0 = out["pooled_ttft_attain"]["F0"]
    out["transfer_check_descriptive"] = {a: {"serve": out["pooled_ttft_attain"][a], "sim_ref": V.SIM_REF[a], "within_tol": abs(out["pooled_ttft_attain"][a] - V.SIM_REF[a]) <= V.SIM_TOL} for a in ("F0", "N6")}
    out["per_round_delta_pp"] = [pp(r["met"]["P"]["ok_ttft"] / r["met"]["P"]["n"] - r["met"]["N6"]["ok_ttft"] / r["met"]["N6"]["n"]) for r in rounds]
    deltas = [d / 100.0 for d in out["per_round_delta_pp"]]
    ci = t_interval_df3(deltas)
    out["delta_mean_pp"], out["delta_sd_pp"] = pp(ci["mean"]), pp(ci["sd"])
    out["t_ci_df3_pp"] = [pp(ci["lo"]), pp(ci["hi"])]
    out["delta_pooled_requests_pp_descriptive"] = pp(out["pooled_ttft_attain"]["P"] - out["pooled_ttft_attain"]["N6"])
    out["bootstrap_ci_pp_descriptive"] = bootstrap_delta(rounds, boot_reps) if boot_reps else None
    # class / guardrail losses (pooled over the rounds, classes with pooled n >= CLASS_MIN_N)
    cls = {}
    for c in M.CLASS_NAMES:
        n = {a: sum(r["met"][a]["class_n"][c] for r in rounds) for a in arms}
        row = {"n": n["N6"], "eligible": n["N6"] >= V.CLASS_MIN_N and n["P"] >= V.CLASS_MIN_N}
        for key, name in (("ok_ttft_class", "ttft"), ("ok_dec_class", "dec")):
            okc = {a: sum(r["met"][a][key][c] for r in rounds) for a in arms}
            row[name] = {a: frac(okc[a], n[a]) for a in arms}
            row[name + "_loss_pp"] = pp(row[name]["N6"] - row[name]["P"]) if row[name]["N6"] is not None and row[name]["P"] is not None else None
        cls[c] = row
    out["class"] = cls
    out["ttft_class_loss_fail"] = [c for c, r in cls.items() if r["eligible"] and r["ttft_loss_pp"] is not None and r["ttft_loss_pp"] > V.CLASS_LOSS_PP]
    dec_all = pp(out["pooled_dec_attain"]["N6"] - out["pooled_dec_attain"]["P"])
    out["decode_loss_overall_pp"] = dec_all
    out["decode_loss_fail_classes"] = [c for c, r in cls.items() if r["eligible"] and r["dec_loss_pp"] is not None and r["dec_loss_pp"] > V.GUARD_LOSS_PP]
    out["decode_loss_fail_overall"] = dec_all is not None and dec_all > V.GUARD_LOSS_PP
    out["all_rounds_positive"] = all(d > 0 for d in out["per_round_delta_pp"])
    out["pass_conditions"] = {"delta_ge_3pp": out["delta_mean_pp"] >= V.PASS_DELTA_PP, "t_lower_gt_0": out["t_ci_df3_pp"][0] > 0, "all_rounds_positive": out["all_rounds_positive"],
                              "no_class_ttft_loss": not out["ttft_class_loss_fail"], "no_decode_loss": not (out["decode_loss_fail_overall"] or out["decode_loss_fail_classes"])}
    if f0 is None or f0 < V.DEGENERATE_LO or f0 > V.DEGENERATE_HI:
        out["verdict"] = "NO_VERDICT_DEGENERATE"
    elif not (out["pass_conditions"]["delta_ge_3pp"] and out["pass_conditions"]["t_lower_gt_0"]):
        out["verdict"] = "FAIL_NO_GAIN"
    else:
        cl, gd = not out["pass_conditions"]["no_class_ttft_loss"], not out["pass_conditions"]["no_decode_loss"]
        if cl and gd:
            out["verdict"] = "FAIL_CLASS_LOSS_AND_GUARDRAIL"
        elif cl:
            out["verdict"] = "FAIL_CLASS_LOSS"
        elif gd:
            out["verdict"] = "FAIL_GUARDRAIL"
        elif not out["all_rounds_positive"]:
            out["verdict"] = "FAIL_ROUND_SIGN"
        else:
            out["verdict"] = "PASS"
    return out


# ------------------------------------------------------------------ job level --------------------------------------------------------------
def load_job(raw, part: str) -> dict:
    J = {"part": part, "raw": str(raw), "present": False, "valid": False, "problems": [], "rounds": []}
    raw = Path(raw) if raw else None
    if raw is None or not raw.exists():
        J["problems"].append("job directory missing")
        return J
    J["present"] = True
    rd_p = raw / "RUN_DONE.json"
    if not rd_p.exists():
        J["problems"].append("RUN_DONE.json missing (the Job did not finish)")
        return J
    rdn = json.loads(rd_p.read_text())
    J["run_done"] = {k: rdn.get(k) for k in ("job", "part", "status", "plan_sha", "elapsed_min")}
    if rdn.get("status") != "DONE":
        J["problems"].append(f"RUN_DONE status {rdn.get('status')}")
    if rdn.get("part") != part:
        J["problems"].append(f"RUN_DONE part {rdn.get('part')!r} != expected {part!r} (job directories swapped?)")
    exp_plan = V.sha(V.plan(part))
    if rdn.get("plan_sha") != exp_plan:
        J["problems"].append("plan sha differs from sv_spec.plan(part) (arm order / windows / argv / env changed)")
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
    J["valid"] = not J["problems"]
    return J


def build_rounds(J: dict, sp: dict, with_metrics: bool = True) -> list:
    raw = Path(J["raw"])
    out = []
    for rd in V.plan(J["part"])["rounds"]:
        arms = {a: load_arm(raw, rd, a) for a in V.ARMS}
        val = round_validity(arms, rd)
        R = {"round": rd["round"], "k": rd["k"], "order": rd["order"], "validity": val, "counters": {a: counters(arms[a], rd) for a in V.ARMS if arms[a].get("present") and arms[a].get("cell")}}
        if val["valid"] and with_metrics:
            R["met"] = {a: arm_metrics(arms[a], sp) for a in V.ARMS}
            R["reqs"] = {a: arms[a]["reqs"] for a in V.ARMS}
            R["ok"] = {a: {q["request_id"]: ((q.get("first_s") is not None) and M.ttft(q) is not None and M.ttft(q) <= M.ttft_deadline(q["input_len"], sp["k"], sp["floor"], sp["t_min"])) for q in arms[a]["reqs"]} for a in V.ARMS}
        out.append(R)
    return out


def strip(R: dict) -> dict:
    return {k: v for k, v in R.items() if k not in ("reqs", "ok")}


def compare(job_a, job_b, boot_reps: int = V.BOOT_REPS) -> dict:
    sp = slo_params()
    JA, JB = load_job(job_a, "A"), load_job(job_b, "B")
    res = {"schema": "pdmux.serve_pb_n6/v1", "jobs": {"A": {k: v for k, v in JA.items() if k != "rounds"}, "B": {k: v for k, v in JB.items() if k != "rounds"}}, "verdict": None}
    if not (JA["valid"] and JB["valid"]):
        bad = [p for p, J in (("A", JA), ("B", JB)) if not J["valid"]]
        res["verdict"] = "NO_COMPARISON"
        res["reason"] = f"Job(s) {bad} missing or invalid -> no arm comparison is computed (PREREG sec 5/7)"
        vo = {}
        for p, J in (("A", JA), ("B", JB)):          # validity + counters only: attainment is never computed on this path
            if J["present"] and J.get("run_done"):
                vo[p] = [strip(R) for R in build_rounds(J, sp, with_metrics=False)]
        res["rounds_validity_only"] = vo
        return res
    rounds = build_rounds(JA, sp) + build_rounds(JB, sp)
    res["rounds"] = [strip(R) for R in rounds]
    valid = [R for R in rounds if R["validity"]["valid"]]
    res["n_valid_rounds"] = len(valid)
    res["p_only_fault_rounds"] = [R["round"] for R in rounds if R["validity"].get("p_only_fault")]
    if len(valid) < 4:
        res["verdict"] = "NO_VERDICT_INVALID_ROUNDS"
        res["reason"] = f"valid rounds {len(valid)} < 4; invalid: " + "; ".join(f"R{R['round']}: {R['validity']['problems'][:2]}" for R in rounds if not R["validity"]["valid"])
        if res["p_only_fault_rounds"]:
            res["warning"] = f"rounds {res['p_only_fault_rounds']} are invalid because of a fault confined to arm P: voiding them hides a P fault (user decision on rerun vs counting against P)"
        return res
    valid.sort(key=lambda R: R["round"])
    d = decide(valid, boot_reps)
    res["decision"] = d
    res["verdict"] = d["verdict"]
    res["descriptive"] = {"per_arm_pooled": {a: {"ttft_attain": d["pooled_ttft_attain"][a], "dec_attain": d["pooled_dec_attain"][a]} for a in V.ARMS},
                          "per_round": [{"round": R["round"], "k": R["k"], "met": {a: {k: v for k, v in R["met"][a].items()} for a in V.ARMS}} for R in valid]}
    return res


def check_job(raw, part) -> dict:
    """In-Job report: validity and counters only (no attainment, no comparison)."""
    sp = slo_params()
    J = load_job(raw, part)
    rr = []
    if J["present"]:
        for rd in V.plan(part)["rounds"]:
            arms = {a: load_arm(Path(raw), rd, a) for a in V.ARMS}
            rr.append({"round": rd["round"], "k": rd["k"], "validity": round_validity(arms, rd), "counters": {a: counters(arms[a], rd) for a in V.ARMS if arms[a].get("present") and arms[a].get("cell")}})
    return {"job": {k: v for k, v in J.items() if k != "rounds"}, "rounds": rr}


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
    a = ap.parse_args(argv)
    res = check_job(a.raw, a.job) if a.cmd == "check" else compare(a.job_a or None, a.job_b or None, a.boot_reps)
    txt = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(json.dumps({"verdict": res.get("verdict"), "reason": res.get("reason")} if a.cmd == "compare" else {"job_valid": res["job"]["valid"], "rounds_valid": [r["validity"]["valid"] for r in res["rounds"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
