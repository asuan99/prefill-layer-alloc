#!/usr/bin/env python3
"""Analyzer of the G6 serving comparison (FP1 - FN on "both"; F0 / N3 descriptive), PREREG_G6_SERVE sec 5-10 (DRAFT rev1.1 until sealed as rev1).  UNSEALED.

  g6_analyze.py check   --raw DIR                         one fetched Job: integrity, round validity, counters; NO arm comparison
  g6_analyze.py compare --raw DIR [--raw DIR ...] --out DIR [--final]   the verdict over the 8 Jobs (G6_RESULT.json).  Copies of one job index: only infrastructure-loss copies (no RUN_DONE.json, or
      RUN_DONE status TERMINATED) may sit next to exactly one finished copy (harness audit r1 #1); a dropped copy's judged-arm window faults are carried as a fault round.  --final (registered rule,
      PREREG sec 7-1): a job index that is permanently lost (no finished copy) counts as a VOID round instead of blocking the comparison.

Reuses read-only (edits none): sv_analyze (request loading, request_flags = the "both" / first-token / goodput definitions of the earlier serving comparison, counters, platform_evidence, leak
classification, verify_sums), ps_metrics (classes, cumulative deadline, percentiles), cg_runner.cell_is_done, g6_spec (registered constants).  The scoring config is G5's costgate config (its slo block is
the main config's, copied unchanged).
Judged family: ONE pair A = FP1 - FN on "both", per-round paired differences, 97.5 % t interval (df = valid rounds - 1).  Labels in the priority order of PREREG sec 7-1; the first-token label and the
guardrails are separate (95 %).  Everything else is descriptive.  Analysis only after all eight Jobs are fetched (the CLI refuses fewer unless --allow-partial, which never yields a judged label).
"""
from __future__ import annotations

import argparse
import calendar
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
import g6_spec as G  # noqa: E402
import sv_analyze as SA  # noqa: E402
import cg_runner as CR  # noqa: E402
import ps_metrics as M  # noqa: E402

S = G.S
LABEL = "G6 analyzer (PREREG_G6_SERVE); investment-gate serving comparison; not a serving-gain citation outside the registered sentences"
_DEC = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?[^\]]*\] (Decode|Prefill) batch(?: \[(\d+)\])?, (.*)$")
_RUN = re.compile(r"#running-req: (\d+)")
_FULLTOK = re.compile(r"#full token: (\d+)")


# ------------------------------------------------------------------ small helpers -------------------------------------------------------------
def read_json(p: Path):
    return json.loads(Path(p).read_text())


def pp(x):
    return None if x is None else 100.0 * x


def t_interval(d: list, table: dict) -> dict:
    """Mean and two-sided t interval of per-round differences (pp) with the registered quantile table; None when df is not in the table."""
    n = len(d)
    df = n - 1
    if df not in table:
        return None
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / df)
    h = table[df] * sd / math.sqrt(n)
    return {"n": n, "df": df, "t": table[df], "mean": m, "sd": sd, "half": h, "lo": m - h, "hi": m + h}


def slo_params() -> dict:
    sl = S.load_config()["slo"]
    return {"k": float(sl["k"]), "t_min": float(sl["t_min_s"]), "tpot": float(sl["tpot_s"]), "floor": M.Floor({int(a): float(b) for a, b in sl["floor_points"]})}


def multi_token_chunks(p: Path) -> int:
    """Requests whose stream had a chunk carrying more than one new token (cumulative count step > 1; harness audit r1 #8): checks the chunk = token assumption of the "both" metric on G6 data."""
    n = 0
    with gzip.open(p, "rt") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            prev, multi = 0, False
            for _, c in (json.loads(ln).get("chunks_ms") or []):
                if c is None or c < 0:
                    continue
                if c - prev > 1:
                    multi = True
                prev = c
            n += multi
    return n


# ------------------------------------------------------------------ loading one Job -------------------------------------------------------------
def load_arm(raw: Path, boot: dict, k: int) -> dict:
    arm = boot["arm"]
    A = {"arm": arm, "boot_id": boot["id"], "present": False, "problems": [], "reqs": [], "events": [], "log_text": "", "cell": None, "cell_status": None, "cell_done": False}
    runs = sorted((raw / "boots").glob(f"{boot['id']}.r*")) if (raw / "boots").exists() else []
    A["n_boot_runs"] = len(runs)
    if not runs:
        A["problems"].append("boot: no boot directory")
        return A
    if len(runs) > 1:
        A["problems"].append(f"boot: {len(runs)} boot runs in one Job (no resume is allowed)")
    d = runs[0]
    A["dir"] = str(d)
    if not (d / "result.json").exists():
        A["problems"].append("boot: no result.json")
        return A
    A["present"] = True
    A["result"] = read_json(d / "result.json")
    A["boot"] = read_json(d / "boot.json") if (d / "boot.json").exists() else {}
    A["mode"] = read_json(d / "mode_check.json") if (d / "mode_check.json").exists() else None
    A["boot_sums"] = CR.verify_sums(d, CR.BOOT_SUMS)
    cd = CR.cell_dir(raw, boot["id"], f"w{k}")
    if (cd / "cell.json").exists():
        meta = read_json(cd / "cell.json")
        ex = dict(meta.get("extra") or {})
        ex["status"] = meta.get("status")
        ex["log_bytes"] = [ex.get("log_bytes0"), ex.get("log_bytes1")] if ex.get("log_bytes1") is not None else None
        A["cell"], A["cell_status"] = ex, meta.get("status")
        A["cell_done"] = CR.cell_is_done(raw, boot["id"], f"w{k}")
        wr = ex.get("wall_ref_replay")
        if wr and (cd / "requests.jsonl.gz").exists():
            A["reqs"] = SA.load_requests(cd, {"wall_ref": wr})
            A["n_req_multi_token_chunk"] = multi_token_chunks(cd / "requests.jsonl.gz")
    A["events"], A["events_bad_lines"] = G.V.read_events_counted(d / "preempt_events.jsonl")
    lp = d / "server.log"
    A["log_text"] = lp.read_text(errors="replace") if lp.exists() else ""
    return A


def read_provenance(raw: Path) -> dict:
    """What g6_job.sh records about the bytes it ran (harness audit r1 #2): sealed-harness digest, patched-tree digest line, installed preempt_pb.py sha256."""
    def txt(name):
        f = raw / name
        return f.read_text(errors="replace").strip() if f.exists() else None
    pb = txt("preempt_pb_sha256.txt")
    return {"harness_seal_sha256": txt("harness_seal_sha256.txt"), "engine_digest": txt("engine_digest_patched.txt"), "pb_sha256": pb.split()[0] if pb else None}


def committed_seal_sha() -> str:
    """sha256 of the committed G6_HARNESS_SHA256 next to this analyzer; None while the harness is unsealed (CPU tests)."""
    f = HERE / "G6_HARNESS_SHA256"
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None


def provenance_problems(J: dict, committed=None) -> list:
    """Per-raw provenance (harness audit r1 #2).  committed = sha256 of the committed G6_HARNESS_SHA256; None = unsealed analyzer (CPU tests): the byte checks are not applied and the result says so.
    A failing check voids the round; a seal that differs between Jobs refuses the comparison (compare())."""
    if committed is None:
        return []
    pv = J.get("provenance") or {}
    out = []
    if pv.get("harness_seal_sha256") != committed:
        out.append(f"provenance: harness seal sha {str(pv.get('harness_seal_sha256'))[:12]} != committed G6_HARNESS_SHA256 {committed[:12]}")
    ed = pv.get("engine_digest") or ""
    if "match=True" not in ed.split():
        out.append(f"provenance: engine digest line does not say match=True ({ed[:80]!r})")
    if pv.get("pb_sha256") != S.EXPECT_PB_SHA256:
        out.append(f"provenance: preempt_pb.py sha {str(pv.get('pb_sha256'))[:12]} != EXPECT_PB_SHA256 {str(S.EXPECT_PB_SHA256)[:12]}")
    return out


def load_job(raw) -> dict:
    raw = Path(raw)
    J = {"raw": str(raw), "problems": []}
    J["sums"] = SA.verify_sums(raw)
    if J["sums"]:
        J["problems"] += [f"raw: {x}" for x in J["sums"]]
    if not (raw / "PLAN.json").exists():
        J["problems"].append("raw: no PLAN.json")
        J["job_index"] = None
        return J
    plan = read_json(raw / "PLAN.json")
    j = plan.get("job_index")
    J["job_index"], J["plan"] = j, plan
    J["run_done"] = read_json(raw / "RUN_DONE.json") if (raw / "RUN_DONE.json").exists() else None
    if j not in G.JOB_ORDER:
        J["problems"].append(f"plan: job index {j!r} not registered")
        return J
    reg = G.make_plan(j)
    for key in ("k", "order"):
        if plan.get(key) != reg[key]:
            J["problems"].append(f"plan: {key} {plan.get(key)!r} != registered {reg[key]!r}")
    for b, rb in zip(plan.get("boots", []), reg["boots"]):
        if (b.get("arm"), b.get("env"), b.get("kind")) != (rb["arm"], rb["env"], rb["kind"]):
            J["problems"].append(f"plan: boot {b.get('id')} arm / env / kind differs from the registered plan")
    if plan.get("plan_sha") != G.plan_sha(reg) or {k2: v for k2, v in plan.items() if k2 != "plan_sha"} != json.loads(json.dumps(reg, default=str)):
        J["problems"].append(f"provenance: PLAN.json plan_sha {str(plan.get('plan_sha'))[:12]} != registered make_plan({j}) {G.plan_sha(reg)[:12]}")
    J["provenance"] = read_provenance(raw)
    J["k"] = reg["k"]
    J["arms"] = {b["arm"]: load_arm(raw, b, reg["k"]) for b in reg["boots"]}
    J["clk"] = load_clk(raw / "clk.csv")
    return J


# ------------------------------------------------------------------ findings / round validity (PREREG sec 7-1) -------------------------------------------------
def arm_findings(A: dict, k: int) -> dict:
    """trace_hash / mode (any arm voids the round) · integrity / flush / boot (judged arm: void; F0 / N3: drop the arm) · window = (kind, text) faults after the window started · evidence = hardware Xid."""
    F = {"trace_hash": [], "mode": [], "integrity": [], "flush": [], "boot": [], "window": [], "evidence": []}
    arm = A["arm"]
    if not A["present"]:
        F["boot"] += list(A["problems"])
        return F
    F["boot"] += [p for p in A["problems"] if p.startswith("boot:")]
    r, b, c = A["result"], A.get("boot") or {}, A.get("cell")
    st = r.get("status")
    facts = b.get("facts") or {}
    ready = bool(facts.get("ready")) and st not in ("BOOT_FAIL", "DEAD")
    if st == "MODE_MISMATCH":
        F["mode"].append(f"mode: status MODE_MISMATCH {str(r.get('reason', ''))[:120]}")
    if ready:
        mc = G.verify_mode(G.KIND[arm], Path(A["dir"]) / "preempt_events.jsonl")          # re-derived from the raw event file; mode_check.json is not trusted
        A["mode_recheck"] = mc
        if not mc["ok"] and st != "MODE_MISMATCH":
            F["mode"].append(f"mode: server record does not match arm {arm}: {mc['why']}")
    if b.get("kind") != G.KIND[arm] or b.get("env_request") != G.ARM_ENV[arm]:
        F["mode"].append("mode: boot.json kind / requested env differs from the registered arm")
    if A.get("boot_sums"):
        F["integrity"].append(f"integrity: boot directory sums {A['boot_sums'][:3]}")
    if ready:
        for key, v in G.EXPECT_BOOT.items():
            if facts.get(key) != v:
                F["integrity"].append(f"boot: fact {key}={facts.get(key)} != registered {v}")
        if "disable_overlap_schedule=True" not in (facts.get("server_args") or ""):
            F["integrity"].append("boot: server_args dump does not show disable_overlap_schedule=True")
    if "tree_default" in (b.get("sglang_file") or ""):
        F["integrity"].append(f"fault: sglang import path {b.get('sglang_file')} is not the patched tree")
    started = c is not None and c.get("log_bytes0") is not None and c.get("wall_ref_replay") is not None
    if c is None:
        if st in ("OK", "INCOMPLETE"):
            F["boot"].append("missing: no cell.json (the window did not run)")
        elif st != "MODE_MISMATCH":
            F["boot"].append(f"boot: status {st} {str(r.get('reason', ''))[:120]}")
        pre, post = A["log_text"], ""
    else:
        cs = A["cell_status"]
        if cs == "TRACE_MISMATCH" or c.get("trace_hash") != G.WINDOW_HASH.get(k):
            F["trace_hash"].append(f"trace: window hash {str(c.get('trace_hash'))[:12]} != registered {str(G.WINDOW_HASH.get(k))[:12]}")
        if cs == "FLUSH_FAIL" or not (c.get("flush") or {}).get("ok"):
            F["flush"].append("fault: /flush_cache before the window did not answer 200")
        if cs == "OK" and not A["cell_done"]:
            F["integrity"].append("integrity: cell status OK but DONE does not verify (sums / byte ranges)")
        for key, want in (("rate", G.RATE), ("cell_s", G.CELL_S), ("drain_s", G.DRAIN_S)):
            if started and c.get(key) != want:
                F["integrity"].append(f"trace: cell {key} {c.get(key)!r} != registered {want!r}")
        if started:
            if c.get("n_sent_planned") != G.WINDOW_N.get(k) or len(A["reqs"]) != G.WINDOW_N.get(k):
                F["integrity"].append(f"trace: {c.get('n_sent_planned')} planned / {len(A['reqs'])} recorded requests != registered {G.WINDOW_N.get(k)}")
            late = max([abs(q["send_s"] - q["arrival_s"]) for q in A["reqs"] if q.get("send_s") is not None] or [0.0])
            A["send_lateness_max_s"] = late
            if late > G.SEND_LATE_MAX_S:
                F["integrity"].append(f"trace: client send lateness {late:.2f} s > {G.SEND_LATE_MAX_S} s")
        elif c.get("replay_entered"):                                    # harness audit r1 #4: the replay was entered but did not return a wall_ref -> a fault inside the window
            F["window"].append(("runner_error", f"the replay was entered but recorded no wall_ref (cell status {cs})"))
        elif cs not in ("TRACE_MISMATCH", "FLUSH_FAIL"):
            F["boot"].append(f"boot: cell status {cs} before the window started ({c.get('status')})")
        raw_log = A["log_text"].encode("utf-8", "replace")
        a0 = c.get("log_bytes0") if started else len(raw_log)
        pre, post = raw_log[:a0].decode("utf-8", "replace"), raw_log[a0:].decode("utf-8", "replace")
        if started:
            if cs == "SERVER_DEAD" or not r.get("alive_at_end", True):
                F["window"].append(("server_death", "server: died during or before the end of the window"))
            if c.get("unjoined"):
                F["window"].append(("hang", f"{c['unjoined']} request thread(s) still alive after abort_all"))
            if (c.get("metrics1") or {}).get("error") and r.get("alive_at_end", True):
                F["window"].append(("hang", f"/metrics probe after the window failed while the process was alive: {str(c['metrics1']['error'])[:80]}"))
            if cs == "ERROR":
                F["window"].append(("runner_error", "the cell raised after the window started"))
            n = len(A["reqs"])
            miss = sum(1 for q in A["reqs"] if not SA.is_complete(q))
            A["n_missing"] = miss
            if n == 0 or miss / n > G.MISSING_MAX:
                F["window"].append(("unfinished", f"missing: {miss} of {n} requests unfinished (> {100 * G.MISSING_MAX:.0f} %)"))
            F["window"] += [(kd, f"{kd}: {t} in the server log after the window started") for kd, t in SA._classify_leak_text(post)]
    F["boot"] += [f"leak: {t} in the server log BEFORE the window started" for _, t in SA._classify_leak_text(pre)]
    F["evidence"] = SA.platform_evidence(A) if c is not None else []
    return F


def flat(F: dict) -> list:
    return F["trace_hash"] + F["mode"] + F["integrity"] + F["flush"] + F["boot"] + [t for _, t in F["window"]]


def classify_round(J: dict) -> dict:
    """PREREG sec 7-1 / 8.  (1) FAULT: exactly one judged arm (FN or FP1) has a window fault, that arm has no own void finding and no platform evidence, the OTHER judged arm has no finding at all, and the two
    judged arms agree on pool size and window hash -> the round is a fault round of that arm (-> FAIL_ENGINE_FAULT).  (2) VOID: any arm's trace hash / mode mismatch, a judged arm's integrity / flush / boot
    finding, a judged window fault that is not (1), cross-arm disagreement.  (3) F0 / N3 other findings only drop that arm's descriptive values."""
    out = {"job_index": J.get("job_index"), "k": J.get("k"), "status": "valid", "void_reasons": [], "fault_arm": None, "fault": [], "dropped": [], "findings": {}}
    if J["problems"] or "arms" not in J:
        out["status"], out["void_reasons"] = "void", list(J["problems"]) or ["job not loadable"]
        return out
    arms = J["arms"]
    Fs = {a: arm_findings(arms[a], J["k"]) for a in G.ARMS}
    out["findings"] = {a: {kk: ([f"{x}: {t}" for x, t in v] if kk == "window" else v) for kk, v in Fs[a].items()} for a in G.ARMS}

    def own_void(a):
        F = Fs[a]
        return F["trace_hash"] + F["mode"] + F["integrity"] + F["flush"] + F["boot"]

    def cross(lst):
        msgs = []
        pools = {a: (arms[a].get("boot") or {}).get("facts", {}).get("max_total_num_tokens") for a in lst if arms[a]["present"] and (arms[a].get("boot") or {}).get("facts", {}).get("ready")}
        if len(set(pools.values())) > 1:
            msgs.append(f"boot: max_total_num_tokens differs between arms {pools}")
        hs = {a: (arms[a].get("cell") or {}).get("trace_hash") for a in lst if arms[a].get("cell")}
        if len(set(hs.values())) > 1:
            msgs.append(f"trace: arms replayed different window hashes {hs}")
        return msgs
    cand = []
    for a, b in (("FN", "FP1"), ("FP1", "FN")):
        if Fs[a]["window"] and not own_void(a) and not Fs[a]["evidence"] and not flat(Fs[b]) and not cross(list(G.JUDGED)):
            cand.append(a)
    if len(cand) == 1:
        a = cand[0]
        out["status"], out["fault_arm"] = "fault", a
        out["fault"] = [f"{kd}: {t}" for kd, t in Fs[a]["window"]]
        out["dropped"] = [x for x in ("F0", "N3") if flat(Fs[x])]
        return out
    void = cross(list(G.ARMS))
    for a in G.ARMS:
        F = Fs[a]
        void += [f"{a}: {x}" for x in F["trace_hash"] + F["mode"]]
        if a in G.JUDGED:
            void += [f"{a}: {x}" for x in F["integrity"] + F["flush"] + F["boot"]]
            if F["window"]:
                why = "with platform evidence" if F["evidence"] else "while the other judged arm also has a finding"
                void.append(f"{a}: window fault {[kd for kd, _ in F['window']]} {why}")
        elif flat(F):
            out["dropped"].append(a)
    if void:
        out["status"], out["void_reasons"] = "void", void
    return out


# ------------------------------------------------------------------ metrics -------------------------------------------------------------------------
def late_ok(q: dict, tpot: float, slack_s: float) -> bool:
    t = q.get("tok_t") or []
    if not t:
        return False
    return all(ti <= t[0] + i * tpot + slack_s + 1e-9 for i, ti in enumerate(t))


def request_row(q: dict, sp: dict) -> dict:
    f = SA.request_flags(q, sp)
    comp = SA.is_complete(q)
    row = {"cls": f["cls"], "ttft": f["ttft"], "both": f["joint_strict"], "goodput": f["goodput"], "dec": f["dec"], "complete": comp}
    for x in G.TIGHTEN:
        row[f"both_x{x}"] = f["ttft"] and comp and M.cumulative_ok(q, sp["tpot"] * x)
    row["late_5pct"] = f["ttft"] and comp and M.cumulative_late_frac(q, sp["tpot"]) <= 0.05
    row["late_1s"] = f["ttft"] and comp and late_ok(q, sp["tpot"], 1.0)
    gaps = M.itl_gaps(q)
    row["max_gap_s"] = max(gaps) if gaps else 0.0
    return row


METRIC_KEYS = ("both", "ttft", "goodput", "dec") + tuple(f"both_x{x}" for x in G.TIGHTEN) + ("late_5pct", "late_1s")


def arm_metrics(A: dict, sp: dict) -> dict:
    rows = {q["request_id"]: request_row(q, sp) for q in A["reqs"]}
    out = {"n": len(rows), "rows": rows, "class_n": {c: sum(1 for r in rows.values() if r["cls"] == c) for c in M.CLASS_NAMES}}
    for key in METRIC_KEYS:
        out["ok_" + key] = sum(1 for r in rows.values() if r[key])
        out["ok_" + key + "_class"] = {c: sum(1 for r in rows.values() if r[key] and r["cls"] == c) for c in M.CLASS_NAMES}
    out["ttft_s"] = M.pctl([M.ttft(q) for q in A["reqs"]])
    mg = sorted(r["max_gap_s"] for r in rows.values())
    out["stall"] = {"max_gap_p95_s": M.percentile(mg, 95) if mg else None, "n_req_gap_gt_10s": sum(1 for x in mg if x > 10.0)}
    return out


def frac_of(m: dict, key: str):
    return (m["ok_" + key] / m["n"]) if m["n"] else None


# ------------------------------------------------------------------ descriptive substrate values -------------------------------------------------------------
def load_clk(p: Path) -> list:
    """raw/clk.csv rows (nvidia-smi -l 1) -> [(epoch s, uuid, throttle reasons int)]; the timestamp is UTC (g6_job.sh runs nvidia-smi with TZ=UTC, harness audit r1 #7)."""
    out = []
    if not Path(p).exists():
        return out
    for ln in Path(p).read_text(errors="replace").splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) < 7:
            continue
        try:
            d, t = f[0].split(" ")
            y, mo, da = (int(x) for x in d.split("/"))
            hh, mm, ss = t.split(":")
            ts = calendar.timegm((y, mo, da, int(hh), int(mm), 0, 0, 0, 0)) + float(ss)
            out.append((ts, f[1], int(f[6], 16)))
        except (ValueError, IndexError):
            continue
    return out


def throttle_share(clk: list, c: dict):
    if not clk or not c or c.get("t_load_start_wall") is None:
        return None
    t0 = c["t_load_start_wall"]
    rows = [r for r in clk if t0 <= r[0] <= t0 + G.CELL_S]
    if not rows:
        return None
    return {"n": len(rows), "sw_power_cap_share": sum(1 for r in rows if r[2] & G.PW_CAP_BIT) / len(rows)}


def decode_step_ratio(A: dict):
    """Median over pure decode stretches in the window of (measured step = stamp gap / forward-counter gap between two adjacent Decode lines with the same #running-req and no Prefill line between) /
    formula (a0 + a1 * nr + a2 * ctx, ctx = #full token of the first line).  Descriptive (PREREG sec 5 (iii))."""
    c = A.get("cell") or {}
    lb = c.get("log_bytes")
    if not lb or lb[0] is None:
        return None
    text = A["log_text"].encode("utf-8", "replace")[lb[0]:lb[1]].decode("utf-8", "replace")
    rows = []
    for ln in text.splitlines():
        m = _DEC.search(ln)
        if not m or m.group(4) is None:
            continue
        y, mo, d = (int(x) for x in m.group(1)[:10].split("-"))
        hh, mi, ss = (int(x) for x in m.group(1)[11:].split(":"))
        ts = calendar.timegm((y, mo, d, hh, mi, ss, 0, 0, 0)) + (float(m.group(2)) if m.group(2) else 0.0)
        nr, ft = _RUN.search(m.group(5)), _FULLTOK.search(m.group(5))
        rows.append({"t": ts, "kind": m.group(3), "fwd": int(m.group(4)), "nr": int(nr.group(1)) if nr else None, "ctx": int(ft.group(1)) if ft else None})
    dm = S.load_config()["decode_model"]
    ratios = []
    for a, b in zip(rows, rows[1:]):
        if a["kind"] == b["kind"] == "Decode" and a["nr"] and a["nr"] == b["nr"] and b["fwd"] > a["fwd"] and a["ctx"] is not None:
            step = (b["t"] - a["t"]) / (b["fwd"] - a["fwd"])
            ratios.append(step / (dm["a0_s"] + dm["a1_s_per_req"] * a["nr"] + dm["a2_s_per_tok"] * a["ctx"]))
    return {"n_pairs": len(ratios), "median": statistics.median(ratios) if ratios else None}


# ------------------------------------------------------------------ labels (PREREG sec 7-1) -------------------------------------------------------------------
def main_label(ci) -> dict:
    """Pair A three-way on the 97.5 % interval; the headline split is the SAME interval three-way at 3 pp (r2 N2, never the point value)."""
    if ci["lo"] > 0:
        hl = "HEADLINE" if ci["lo"] > G.HEADLINE_PP else ("NOT_HEADLINE" if ci["hi"] < G.HEADLINE_PP else "HEADLINE_UNRESOLVED")
        return {"label": "A_ABOVE", "headline": hl}
    if ci["hi"] < 0:
        return {"label": "A_BELOW", "headline": None}
    return {"label": "UNRESOLVED", "headline": None}


def guard_label(lo: float, hi: float) -> str:
    """First-token loss (FN - FP1) interval vs 3 pp: lower > 3 -> LOSS, upper < 3 -> OK, else UNRESOLVED."""
    if lo > G.GUARD_LOSS_PP:
        return "GUARDRAIL_LOSS"
    if hi < G.GUARD_LOSS_PP:
        return "GUARDRAIL_OK"
    return "GUARDRAIL_UNRESOLVED"


def class_boot_loss(rounds: list, cls: str, reps: int, seed: int) -> dict:
    """Pooled first-token loss (FN - FP1, pp) of one class over the valid rounds and its request-level stratified bootstrap 95 % interval (resample paired requests inside each round)."""
    sets = []
    for R in rounds:
        a, b = R["met"]["FN"]["rows"], R["met"]["FP1"]["rows"]
        ids = sorted(i for i in a if i in b and a[i]["cls"] == cls)
        sets.append([(1 if a[i]["ttft"] else 0) - (1 if b[i]["ttft"] else 0) for i in ids])
    n = sum(len(s) for s in sets)
    if n == 0:
        return {"n": 0}
    point = 100.0 * sum(sum(s) for s in sets) / n
    rng = random.Random(f"{seed}:{cls}")
    vals = []
    for _ in range(reps):
        tot = 0
        for s in sets:
            if s:
                tot += sum(s[rng.randrange(len(s))] for _ in s)
        vals.append(100.0 * tot / n)
    vals.sort()
    return {"n": n, "point": point, "lo": vals[int(0.025 * reps)], "hi": vals[min(reps - 1, int(0.975 * reps))], "reps": reps, "seed": seed}


def guardrails(rounds: list, reps: int) -> dict:
    out = {}
    d = [pp(frac_of(R["met"]["FN"], "ttft") - frac_of(R["met"]["FP1"], "ttft")) for R in rounds]
    ci = t_interval(d, G.T_95)
    out["ALL"] = {"n": sum(R["met"]["FN"]["n"] for R in rounds), "interval": "per-round paired 95 % t", "ci": ci, "label": guard_label(ci["lo"], ci["hi"]) if ci else "NOT_JUDGED"}
    for c in ("S", "XL"):
        nfn = sum(R["met"]["FN"]["class_n"][c] for R in rounds)
        nfp = sum(R["met"]["FP1"]["class_n"][c] for R in rounds)
        row = {"n_FN": nfn, "n_FP1": nfp, "interval": "request-level stratified bootstrap 95 % (pooled class)"}
        if nfn >= G.CLASS_MIN_N and nfp >= G.CLASS_MIN_N and not reps:
            row["label"] = "NOT_COMPUTED_REPS_0"                       # CPU tests only; the registered run uses G.BOOT_REPS
        elif nfn >= G.CLASS_MIN_N and nfp >= G.CLASS_MIN_N:
            b = class_boot_loss(rounds, c, reps, G.SEED_BOOT)
            row.update({"ci": b, "label": guard_label(b["lo"], b["hi"])})
        else:
            row["label"] = "NOT_JUDGED_N_LT_100"
        out[c] = row
    return out


BRANCH = {
    "FAIL_ENGINE_FAULT": ("엔진 구현으로 되돌림. G6 판정 없음. 교체 재실행 금지(선행 규약)", "해당 없음"),
    "NO_COMPARISON": ("판정 없음. 같은 자료로 재판정 금지. 다시 재려면 새 사전등록 + 사용자 결정", "해당 없음"),
    "A_ABOVE·HEADLINE": ("헤드라인 후보: \"이 셀에서 FN 위에 세 처치(정지 허용·θ_g B 분기·θ_p 식)를 함께 더한 FP1이 '둘 다'가 높았다\" + 재개 꼬리 조건부. 다음(2대 설계·layer span 비교의 상대 arm = FP1)은 사용자 결정",
                         "\"해치지 않고\"를 쓰지 않는다. 첫 토큰 손해를 같은 문장에"),
    "A_ABOVE·Δ<3": ("라벨과 Δ·구간을 그대로 적되 헤드라인이 아니다. FP1을 주 시스템으로 올리지 않는다. 다음은 사용자 결정", "같음"),
    "UNRESOLVED": ("주장 없음. UNRESOLVED를 FP1 접기 근거로 쓰지 않는다. 라운드 추가는 새 사전등록과 사용자 결정으로만", "기술값으로만 적는다"),
    "A_BELOW": ("\"이 셀에서 FP1이 FN보다 낮았다.\" FP1 접기 후보(사용자 결정), FN을 주 시스템 후보로. 정지 중심 논문 정의 재검토를 사용자 결정으로", "같음"),
}


def branch_row(label: str, headline) -> str:
    if label == "A_ABOVE":
        return "A_ABOVE·HEADLINE" if headline == "HEADLINE" else "A_ABOVE·Δ<3"
    return label


# ------------------------------------------------------------------ compare (the verdict) -------------------------------------------------------------------
def is_infra_loss(J: dict) -> bool:
    """A copy lost to the infrastructure (PREREG sec 7-1): no RUN_DONE.json, or RUN_DONE status TERMINATED (VESSL preemption / SIGTERM: g6_runner writes TERMINATED)."""
    rd = J.get("run_done")
    return rd is None or rd.get("status") == "TERMINATED"


RERUN_BUDGET = G.RERUN_BUDGET
INFRA_LOSS_IGNORED = ("raw: SHA256SUMS missing", "raw: file not in SHA256SUMS: ")   # a preempted copy dies before g6_job.sh writes raw/SHA256SUMS (harness audit r2 R1)


def unopened_reason(J: dict):
    """Why a dropped copy cannot be opened for fault carrying (harness audit r2 R1): any problem other than the ones a preempted copy necessarily has; None = it can be opened."""
    other = [x for x in J.get("problems", []) if not any(x == t or (t.endswith(": ") and x.startswith(t)) for t in INFRA_LOSS_IGNORED)]
    if other:
        return "; ".join(other)[:500]
    if "arms" not in J:
        return "no arms loaded (no registered PLAN.json)"
    return None


def carried_faults(J: dict) -> list:
    """Judged-arm window faults in a DROPPED (infrastructure-loss) copy (harness audit r1 #1): a judged arm whose window ran to a recorded result and shows a window fault without platform evidence.
    The boot interrupted by the loss has no result.json -> only boot findings -> nothing carried.  A copy that cannot be opened (unopened_reason) carries nothing here and is listed as unopened."""
    if unopened_reason(J) is not None:
        return []
    out = []
    for a in G.JUDGED:
        A = J["arms"][a]
        if not A["present"] or (A.get("result") or {}).get("status") == "TERMINATED":
            continue
        F = arm_findings(A, J["k"])
        if F["window"] and not F["evidence"]:
            out.append({"arm": a, "fault": [f"{kd}: {t}" for kd, t in F["window"]]})
    return out


def select_jobs(jobs: list) -> tuple:
    """One finished copy per job index.  Extra copies are allowed only when they are infrastructure-loss copies (is_infra_loss) next to EXACTLY ONE finished copy; anything else refuses.
    Returns (chosen {j: J}, copies [status of every copy], refuse [reasons], carried {j: [faults of dropped copies]}, lost [indices whose only copies are infrastructure losses]).
    budget_exhausted(lost index) = it has >= 1 + RERUN_BUDGET infrastructure-loss copies (PREREG sec 7-1, harness audit r2 R1)."""
    by = {}
    for J in jobs:
        by.setdefault(J.get("job_index"), []).append(J)
    chosen, copies, refuse, carried, lost = {}, [], [], {}, []
    for j, lst in by.items():
        for x in lst:
            c = {"raw": x["raw"], "job_index": j, "run_done_status": (x.get("run_done") or {}).get("status"), "infra_loss": is_infra_loss(x)}
            if is_infra_loss(x) and unopened_reason(x) is not None:
                c["unopened"] = "unopened: " + unopened_reason(x)
            copies.append(c)
        if j not in G.JOB_ORDER:
            refuse.append(f"raw {[x['raw'] for x in lst]}: job index {j!r} not registered")
            continue
        fin = [x for x in lst if not is_infra_loss(x)]
        for x in lst:
            if is_infra_loss(x):
                cf = carried_faults(x)
                if cf:
                    carried.setdefault(j, []).append({"raw": x["raw"], "faults": cf})
        if len(fin) == 1:
            chosen[j] = fin[0]
        elif len(fin) == 0:
            lost.append(j)
        else:
            refuse.append(f"job {j}: {len(fin)} finished copies (a re-run is allowed only after an infrastructure loss: no RUN_DONE.json or status TERMINATED)")
    for c in copies:
        c["chosen"] = any(c["raw"] == J["raw"] for J in chosen.values())
    return chosen, copies, refuse, carried, sorted(lost)


def budget_exhausted(copies: list, j) -> bool:
    """A lost index used its re-run budget: all its copies are infrastructure losses and there are at least 1 + RERUN_BUDGET of them (original + RERUN_BUDGET re-runs)."""
    cs = [c for c in copies if c["job_index"] == j]
    return bool(cs) and all(c["infra_loss"] for c in cs) and len(cs) >= 1 + RERUN_BUDGET


def decide(rounds: list, n_fault_rounds: int, boot_reps: int = G.BOOT_REPS) -> dict:
    """rounds: the VALID rounds [{job_index, k, met: {arm: metrics}, dropped}].  Priority: FAIL_ENGINE_FAULT > NO_COMPARISON > A_ABOVE / A_BELOW / UNRESOLVED."""
    out = {"n_valid_rounds": len(rounds), "n_fault_rounds": n_fault_rounds}
    if n_fault_rounds:
        out.update(label="FAIL_ENGINE_FAULT", headline=None)
        return out
    if len(rounds) < G.MIN_VALID_ROUNDS:
        out.update(label="NO_COMPARISON", headline=None, why=f"{len(rounds)} valid rounds < {G.MIN_VALID_ROUNDS}")
        return out
    deg = None
    for a in ("F0", "N3"):
        rs = [R for R in rounds if a not in R["dropped"]]
        if rs:
            n = sum(R["met"][a]["n"] for R in rs)
            deg = {"arm": a, "n_rounds": len(rs), "pooled_ttft": sum(R["met"][a]["ok_ttft"] for R in rs) / n if n else None}
            break
    out["degeneracy"] = deg
    if deg is None or deg["pooled_ttft"] is None or not (G.DEGENERATE_LO <= deg["pooled_ttft"] <= G.DEGENERATE_HI):
        out.update(label="NO_COMPARISON", headline=None, why="degenerate (or no valid F0 / N3 round)")
        return out
    d = [pp(frac_of(R["met"]["FP1"], "both") - frac_of(R["met"]["FN"], "both")) for R in rounds]
    ci = t_interval(d, G.T_JUDGE)
    out["per_round_delta_pp"] = d
    out["ci_975"] = ci
    out.update(main_label(ci))
    dt = [pp(frac_of(R["met"]["FP1"], "ttft") - frac_of(R["met"]["FN"], "ttft")) for R in rounds]
    ct = t_interval(dt, G.T_95)
    out["first_token"] = {"per_round_delta_pp": dt, "ci_95": ct, "label": ("TTFT_ABOVE" if ct["lo"] > 0 else "TTFT_BELOW" if ct["hi"] < 0 else "TTFT_UNRESOLVED")}
    out["guardrails"] = guardrails(rounds, boot_reps)
    return out


def bootstrap_main(rounds: list, reps: int, seed: int = G.SEED_BOOT) -> dict:
    """Request-level stratified bootstrap of the mean over rounds of (FP1 - FN) "both" [descriptive]."""
    rng = random.Random(f"{seed}:main")
    sets = []
    for R in rounds:
        a, b = R["met"]["FP1"]["rows"], R["met"]["FN"]["rows"]
        ids = sorted(i for i in a if i in b)
        sets.append([(1 if a[i]["both"] else 0) - (1 if b[i]["both"] else 0) for i in ids])
    vals = sorted(sum(sum(s[rng.randrange(len(s))] for _ in s) / len(s) for s in sets if s) / len(sets) for _ in range(reps))
    return {"reps": reps, "seed": seed, "lo": 100 * vals[int(0.025 * reps)], "hi": 100 * vals[min(reps - 1, int(0.975 * reps))]}


def describe(rounds: list, all_rounds: list, jobs: dict, boot_reps: int) -> dict:
    out = {"pooled": {}, "per_round": [], "tightening": {}, "decomposition_FN_minus_N3_both_pp": None, "replay_transfer": {}, "F0_vs_job3": {}, "nodes": {}, "per_cell": {}}
    for a in G.ARMS:
        rs = [R for R in rounds if a not in R["dropped"]]
        n = sum(R["met"][a]["n"] for R in rs)
        out["pooled"][a] = {key: (sum(R["met"][a]["ok_" + key] for R in rs) / n if n else None) for key in METRIC_KEYS}
        out["pooled"][a]["n"], out["pooled"][a]["n_rounds"] = n, len(rs)
    for R in rounds:
        out["per_round"].append({"job_index": R["job_index"], "k": R["k"], **{a: {key: frac_of(R["met"][a], key) for key in ("both", "ttft", "goodput")} for a in G.ARMS if a not in R["dropped"]}})
    for key in ("both",) + tuple(f"both_x{x}" for x in G.TIGHTEN):
        d = [pp(frac_of(R["met"]["FP1"], key) - frac_of(R["met"]["FN"], key)) for R in rounds]
        out["tightening"][key] = {"FP1_minus_FN_mean_pp": sum(d) / len(d) if d else None, "per_round": d}
    rs = [R for R in rounds if "N3" not in R["dropped"]]
    if rs:
        d = [pp(frac_of(R["met"]["FN"], "both") - frac_of(R["met"]["N3"], "both")) for R in rs]
        out["decomposition_FN_minus_N3_both_pp"] = {"mean": sum(d) / len(d), "per_round": d}
    for a, (both_ref, ttft_ref) in G.REPLAY_REF.items():
        p = out["pooled"][a]
        if p["both"] is None:
            continue
        diff = (pp(p["both"]) - both_ref, pp(p["ttft"]) - ttft_ref)
        out["replay_transfer"][a] = {"serve_both": pp(p["both"]), "replay_both": both_ref, "serve_ttft": pp(p["ttft"]), "replay_ttft": ttft_ref, "diff_pp": diff,
                                     "broken": any(abs(x) > G.REPLAY_TOL_PP for x in diff), "note": "replay = the same 8 windows pooled (analysis_g6_replay_ref.json, sealed baseline_sim code); serving = the valid rounds of those windows"}
    for R in all_rounds:
        J = jobs.get(R["job_index"])
        if not J or "arms" not in J:
            continue
        for a in G.ARMS:
            A = J["arms"][a]
            c = A.get("cell") or {}
            key = f"J{R['job_index']}_{a}"
            out["per_cell"][key] = {"gpu_uuid": c.get("gpu_uuid"), "throttle": throttle_share(J.get("clk", []), c), "decode_step_ratio": decode_step_ratio(A),
                                    "counters": SA.counters(A, {"k": J["k"]}) if A.get("cell") and A.get("present") else None,
                                    "stall": (R.get("met", {}).get(a) or {}).get("stall"), "ttft_s": (R.get("met", {}).get(a) or {}).get("ttft_s"),
                                    "n_req_multi_token_chunk": A.get("n_req_multi_token_chunk")}
            if c.get("gpu_uuid"):
                out["nodes"].setdefault(c["gpu_uuid"], set()).add(R["job_index"])
        if R["k"] in G.JOB3_F0_ATTAIN and R.get("met", {}).get("F0"):
            lo, hi = G.JOB3_F0_ATTAIN[R["k"]]
            out["F0_vs_job3"][str(R["k"])] = {"job3": [lo, hi], "serve": frac_of(R["met"]["F0"], "ttft")}
    out["nodes"] = {u: sorted(v) for u, v in out["nodes"].items()}
    out["n_nodes_gpu_uuid"] = len(out["nodes"])
    out["bootstrap_main_95_descriptive"] = bootstrap_main(rounds, boot_reps) if rounds and boot_reps else None
    return out


_AUTO = object()


def compare(raws: list, out_dir=None, boot_reps: int = G.BOOT_REPS, allow_partial: bool = False, final: bool = False, committed=_AUTO) -> dict:
    """committed: _AUTO = read the committed G6_HARNESS_SHA256 next to this analyzer; a sha string = that seal (tests); None = explicitly no committed seal."""
    return compare_jobs([load_job(r) for r in raws], out_dir, boot_reps, allow_partial, final, committed)


def compare_jobs(jobs_all: list, out_dir=None, boot_reps: int = G.BOOT_REPS, allow_partial: bool = False, final: bool = False, committed=_AUTO) -> dict:
    committed = committed_seal_sha() if committed is _AUTO else committed
    chosen, copies, refuse, carried, lost = select_jobs(jobs_all)
    seals = sorted({(J.get("provenance") or {}).get("harness_seal_sha256") for J in jobs_all if J.get("provenance") is not None and committed is not None})
    if len(seals) > 1:
        refuse.append(f"provenance: harness seal sha differs between Jobs {[str(x)[:12] for x in seals]} (a re-seal between Jobs mixes harnesses)")
    for J in chosen.values():
        J["problems"] += provenance_problems(J, committed)
    pre = Path(HERE.parents[1]) / G.prereg_path()
    res = {"label_note": LABEL, "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "prereg": G.prereg_path(),
           "prereg_sha256": hashlib.sha256(pre.read_bytes()).hexdigest() if pre.is_file() else None, "prereg_sealed": G.prereg_path() != G.PREREG_DRAFT,
           "first_lines": list(G.RESULT_FIRST_LINES), "resume_tail": G.RESUME_TAIL, "caveats": list(G.CAVEATS), "copies": copies, "carried_faults": carried, "lost_jobs": lost,
           "final": final, "provenance_checked": committed is not None, "committed_seal_sha256": committed, "refused": refuse}
    if committed is None and (res["prereg_sealed"] or any((J.get("provenance") or {}).get("harness_seal_sha256") for J in jobs_all)):
        refuse.append("provenance: no committed G6_HARNESS_SHA256 but the PREREG is sealed or a raw records a harness seal - a sealed run is not judged without its byte checks (harness audit r2 R2)")
    if final and allow_partial:
        refuse.append("--final and --allow-partial are mutually exclusive (PREREG sec 7-1)")
    missing = [j for j in G.JOBS if j not in chosen]
    res["missing_jobs"] = missing
    if final:
        no_copy = [j for j in missing if not any(c["job_index"] == j for c in copies)]
        not_spent = [j for j in missing if j not in no_copy and not budget_exhausted(copies, j)]
        if no_copy:
            refuse.append(f"--final: job indices {no_copy} have no copy at all (never submitted / not fetched): not voidable (PREREG sec 7-1)")
        if not_spent:
            refuse.append(f"--final: lost job indices {not_spent} have not used their re-run budget ({RERUN_BUDGET} re-run): re-run first (PREREG sec 7-1)")
    if refuse:
        res.update(label="REFUSED", why=refuse)
        return _write(res, out_dir)
    void_missing = final and bool(missing)                               # --final: lost indices whose budget is spent are void rounds (registered rule, PREREG sec 7-1)
    if missing and not allow_partial and not final:
        res.update(label="REFUSED", why=f"jobs {missing} not fetched / lost: the comparison is computed only after all eight Jobs (PREREG sec 6), or with --final (lost index = void round)")
        return _write(res, out_dir)
    sp = slo_params()
    rounds_all, valid, n_fault = [], [], 0
    for j in G.JOBS:
        if j in carried:                                                 # a dropped copy's judged-arm window fault: the index is a fault round whatever the re-run shows
            rounds_all.append({"job_index": j, "k": G.job_window(j), "status": "fault", "fault_arm": carried[j][0]["faults"][0]["arm"], "fault": carried[j], "dropped": [], "carried_from_dropped_copy": True})
            n_fault += 1
            continue
        if j not in chosen:
            rounds_all.append({"job_index": j, "k": G.job_window(j), "status": "void" if void_missing else "missing", "void_reasons": ["lost: re-run budget spent, no finished copy (--final)"] if void_missing else [], "dropped": []})
            continue
        J = chosen[j]
        cr = classify_round(J)
        R = {**cr}
        if cr["status"] in ("valid", "fault"):
            R["met"] = {a: arm_metrics(J["arms"][a], sp) for a in G.ARMS}
        rounds_all.append(R)
        if cr["status"] == "valid":
            valid.append(R)
        elif cr["status"] == "fault":
            n_fault += 1
    res["rounds"] = [{k: v for k, v in R.items() if k != "met"} for R in rounds_all]
    dec = decide(valid, n_fault, boot_reps)
    if missing and not final:                                            # --allow-partial: descriptive only, never a judged label
        dec = {"label": "PARTIAL_NOT_JUDGED", "headline": None, "missing_jobs": missing}   # no would-be label (harness audit r2 R1)
    res["verdict"] = dec
    row = branch_row(dec["label"], dec.get("headline"))
    res["branch"] = {"row": row, "next": BRANCH.get(row, ("", ""))[0], "if_guardrail_loss": BRANCH.get(row, ("", ""))[1],
                     "guardrail_loss": any(g.get("label") == "GUARDRAIL_LOSS" for g in (dec.get("guardrails") or {}).values())}
    res["descriptive"] = describe(valid, rounds_all, chosen, boot_reps)
    return _write(res, out_dir)


def _write(res: dict, out_dir) -> dict:
    if out_dir is not None:
        o = Path(out_dir)
        o.mkdir(parents=True, exist_ok=True)
        (o / "G6_RESULT.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda x: sorted(x) if isinstance(x, set) else str(x)))
    return res


def check_job(raw) -> dict:
    J = load_job(raw)
    cr = classify_round(J)
    return {"job_index": J.get("job_index"), "k": J.get("k"), "problems": J["problems"], "round": cr, "run_done_status": (J.get("run_done") or {}).get("status")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--raw", required=True)
    m = sub.add_parser("compare")
    m.add_argument("--raw", action="append", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--allow-partial", action="store_true")
    m.add_argument("--final", action="store_true", help="registered rule (PREREG sec 7-1): a lost job index whose re-run budget is spent counts as a void round")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(json.dumps(check_job(a.raw), indent=1, ensure_ascii=False, default=str))
        return 0
    res = compare(a.raw, a.out, allow_partial=a.allow_partial, final=a.final)
    v = res.get("verdict") or {}
    print(json.dumps({"label": v.get("label", res.get("label")), "headline": v.get("headline"), "first_token": (v.get("first_token") or {}).get("label"),
                      "guardrails": {k: g.get("label") for k, g in (v.get("guardrails") or {}).items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
