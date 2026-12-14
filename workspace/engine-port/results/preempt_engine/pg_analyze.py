#!/usr/bin/env python3
"""Analyzer of the Pb-engine gate Job: labels G0-G6 / K1 / abort (rules: PG_RULES_2026-12-14.txt) and the pause / resume / yield cost estimator.

  pg_analyze.py RAW [--out ANALYSIS.json]

Labels are PASS / FAIL / INCONCLUSIVE(<why>) only; no performance claim.  Costs are descriptive [측정] of A100x1, Nano, this config, closed batch.
Iteration time of prefill iteration k = ms stamp of Prefill line k minus the stamp of Prefill line k-1 (forward_ct consecutive).  The Prefill line is written AFTER its forward
(observed in the raw logs: the first Decode line follows the last Prefill line by one decode step), so the first iteration of a window is not observable.  The fresh-chunk
reference of the pause cost is therefore extrapolated from the controls (see cost_trials) -- ADDENDUM_2026-12-14 documents this post-run correction.
"""
from __future__ import annotations

import argparse
import calendar
import gzip
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import pg_spec as S  # noqa: E402

_LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?[^\]]*\] (Prefill|Decode) batch(?: \[(\d+)\])?, (.*)")
_NS, _NT, _RN = re.compile(r"#new-seq: (\d+)"), re.compile(r"#new-token: (\d+)"), re.compile(r"#running-req: (\d+)")
_LEAK = re.compile(S.LEAK_RX)
EVENT_TOL_S = 0.005
BUDGET_RESUME_S = 0.2


# ------------------------------------------------------------------ log parsing ------------------------------------------------------
def parse_lines(text: str) -> list:
    rows = []
    for ln in text.splitlines():
        m = _LINE.search(ln)
        if not m:
            continue
        t = float(calendar.timegm((int(m.group(1)[0:4]), int(m.group(1)[5:7]), int(m.group(1)[8:10]), int(m.group(1)[11:13]),
                                   int(m.group(1)[14:16]), int(m.group(1)[17:19]), 0, 0, 0))) + (float(m.group(2)) if m.group(2) else 0.0)
        body = m.group(5)
        g = lambda rx: (int(rx.search(body).group(1)) if rx.search(body) else None)  # noqa: E731
        rows.append({"t": t, "kind": m.group(3).lower(), "fwd": int(m.group(4)) if m.group(4) else None, "new_seq": g(_NS), "new_token": g(_NT), "running": g(_RN)})
    return rows


def prefill_lines(rows):
    return [(i, r) for i, r in enumerate(rows) if r["kind"] == "prefill"]


def iter_durations(rows) -> list:
    """For every Prefill line k: duration of iteration k = stamp(line k) - stamp(line k-1) when line k-1 is the Prefill line of the previous forward (fwd - 1), else None.
    The Prefill line is written AFTER its forward (observed: the first Decode line follows the last Prefill line by one decode step, ~14 ms), so the first iteration of a window has
    no observable duration (d[0] = None) and the duration of iteration k is the gap BEFORE line k.  (The first draft of this function read the gap AFTER line k -- corrected, see ADDENDUM.)"""
    out = []
    for i, r in enumerate(rows):
        if r["kind"] != "prefill":
            continue
        pv = rows[i - 1] if i > 0 else None
        d = None
        if pv is not None and pv["kind"] == "prefill" and r["fwd"] is not None and pv["fwd"] == r["fwd"] - 1:
            d = r["t"] - pv["t"]
        out.append({"row": i, "t": r["t"], "seq": r["new_seq"], "tok": r["new_token"], "d": d})
    return out


def pattern(rows) -> list:
    return [(r["new_seq"], r["new_token"]) for r in rows if r["kind"] == "prefill"]


def decode_after_prefill(rows) -> list:
    last = max([i for i, r in enumerate(rows) if r["kind"] == "prefill"], default=-1)
    return [r for r in rows[last + 1:] if r["kind"] == "decode"]


def dec_step_median(rows, n=S.DECODE_STEPS_FOR_DELTA):
    dec = decode_after_prefill(rows)
    gaps = [b["t"] - a["t"] for a, b in zip(dec, dec[1:]) if a["fwd"] is not None and b["fwd"] == a["fwd"] + 1][:n]
    return statistics.median(gaps) if len(gaps) >= 5 else None


def total_prefill_s(rows):
    """Stamp of the last Prefill line - stamp of the first Prefill line (= sum of iterations 1..n-1), None when an iteration has no consecutive predecessor."""
    it = iter_durations(rows)
    if len(it) < 2 or any(x["d"] is None for x in it[1:]):
        return None
    return it[-1]["t"] - it[0]["t"]


# ------------------------------------------------------------------ stats ------------------------------------------------------------
def quant(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summ(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "median": quant(xs, 0.5), "q25": quant(xs, 0.25), "q75": quant(xs, 0.75), "min": min(xs), "max": max(xs)}


def boot_ci(xs, stat=statistics.median, n=2000, seed=S.SEED):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    rng = random.Random(f"{seed}:ci")
    vals = sorted(stat([xs[rng.randrange(len(xs))] for _ in xs]) for _ in range(n))
    return [vals[int(0.025 * n)], vals[int(0.975 * n)]]


def fit_f(cfg, x):
    sm = cfg["service_model"]
    return sm["b1_s_per_tok"] * x + sm["b2_s_per_tok2"] * x * x


# ------------------------------------------------------------------ loading ----------------------------------------------------------
def load_raw(raw: Path) -> dict:
    boots = {}
    for bd in sorted((raw / "boots").glob("*")):
        bj = json.loads((bd / "boot.json").read_text()) if (bd / "boot.json").exists() else {"spec": {"id": bd.name}, "facts": {}}
        trials = []
        for tp in sorted((bd / "trials").glob("*.json")):
            if tp.name.endswith("server_info.json"):
                continue
            tr = json.loads(tp.read_text())
            lp = bd / "trials" / f"{tp.stem}.log.gz"
            tr["rows"] = parse_lines(gzip.open(lp, "rt").read()) if lp.exists() else []
            trials.append(tr)
        log = bd / "server.log"
        boots[bd.name] = {"boot": bj, "trials": trials, "log_leak_hits": len(_LEAK.findall(log.read_text(errors="replace"))) if log.exists() else None,
                          "events_path": str(bd / "preempt_events.jsonl")}
    return boots


def req(tr, name):
    for r in tr["reqs"]:
        if r.get("name") == name:
            return r
    return None


def evs(tr, kind):
    return [e for e in tr.get("events", []) if e.get("ev") == kind]


def bit_equal(a, b) -> bool:
    return a is not None and b is not None and a.get("ids") is not None and a.get("lp") is not None and a["ids"] == b["ids"] and a["lp"] == b["lp"]


def first_div(a, b):
    if a is None or b is None or a.get("ids") is None or b.get("ids") is None:
        return None
    for i, (x, y) in enumerate(zip(a["ids"], b["ids"])):
        if x != y:
            return i
    la, lb = a.get("lp") or [], b.get("lp") or []
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return i
    return None if len(a["ids"]) == len(b["ids"]) else min(len(a["ids"]), len(b["ids"]))


def run_ok(tr) -> bool:
    return bool(tr.get("valid_run")) and not tr.get("problems") and tr.get("alive_after") and tr.get("leak_hits", 1) == 0 and all(r.get("status") == 200 for r in tr["reqs"])


def running_set(rows):
    return sorted({r["running"] for r in rows if r["kind"] == "decode"})


def label(parts) -> str:
    """parts: list of PASS / FAIL / INCONCLUSIVE(..) strings -> overall."""
    if any(p.startswith("FAIL") for p in parts):
        return "FAIL"
    inc = [p for p in parts if p.startswith("INCONCLUSIVE")]
    if inc:
        return inc[0]
    return "PASS" if parts and all(p == "PASS" for p in parts) else "INCONCLUSIVE(no data)"


# ------------------------------------------------------------------ G0 / G1 ---------------------------------------------------------
def valid_single(tr, n) -> bool:
    return run_ok(tr) and pattern(tr["rows"]) == [(1, c) for c in S.chunks_of(n)] and running_set(tr["rows"]) in ([], [1])


def g0_g1(boots) -> dict:
    d = {t["cell"]["n"]: [] for t in boots.get("B1_default", {}).get("trials", []) if t["cell"].get("phase") == "g0"}
    res = {"G0": {}, "G1": {}}
    for ph, bid, key in (("g0", "B2_patched_off", "G0"), ("g1", "B3_pb_A", "G1")):
        parts = []
        for n in S.G0_LENGTHS:
            ref = [t for t in boots.get("B1_default", {}).get("trials", []) if t["cell"].get("phase") == "g0" and t["cell"].get("n") == n and valid_single(t, n)]
            tst = [t for t in boots.get(bid, {}).get("trials", []) if t["cell"].get("phase") == ph and t["cell"].get("n") == n and valid_single(t, n)]
            row = {"n": n, "default_valid": len(ref), "test_valid": len(tst)}
            if len(ref) < 2 or len(tst) < 2:
                row["label"] = "INCONCLUSIVE(valid trials < 2)"
            else:
                r0 = req(ref[0], "X")
                row["baseline_stable"] = all(bit_equal(r0, req(t, "X")) for t in ref[1:])
                row["equal"] = [bit_equal(r0, req(t, "X")) for t in tst]
                row["first_div"] = [first_div(r0, req(t, "X")) for t in tst]
                if key == "G1":
                    row["park_events"] = sum(len(evs(t, "park")) for t in tst)
                if not row["baseline_stable"]:
                    row["label"] = "INCONCLUSIVE(BASELINE_UNSTABLE: default pass-to-pass not bit-equal)"
                elif all(row["equal"]) and row.get("park_events", 0) == 0:
                    row["label"] = "PASS"
                else:
                    row["label"] = "FAIL"
            parts.append(row["label"])
            res[key][n] = row
        res[key]["label"] = label(parts)
    return res


# ------------------------------------------------------------------ G2 / G3 / G4 / K1 / abort / G5a / G6 ------------------------------
def g2_g3(boots, allow_forced=False) -> dict:
    out = {}
    B3 = boots.get("B3_pb_A", {}).get("trials", [])
    for key, ph, running in (("G2", "g2", 1), ("G3", "g3", 1 + S.G3_DECODERS)):
        T = [t for t in B3 if t["cell"].get("phase") == ph]
        pat_ref = [(1, c) for c in S.chunks_of(S.L_LEN_G)]
        pat_test = [(1, S.CHUNK)] * 5

        def dec_ok(t):
            dec = decode_after_prefill(t["rows"])[:60]
            return len(dec) >= 60 and all(r["running"] == running for r in dec)
        refs = [t for t in T if t["cell"]["kind"] == "ref" and run_ok(t) and pattern(t["rows"]) == pat_ref and dec_ok(t)]
        tests = []
        for t in T:
            if t["cell"]["kind"] != "test" or not run_ok(t) or pattern(t["rows"]) != pat_test or not dec_ok(t):
                continue
            pk, rs = evs(t, "park"), evs(t, "resume")
            if len(pk) == 1 and pk[0].get("reason") == "urgent" and len(rs) == 1 and rs[0].get("kind") == "parked" and (allow_forced or not rs[0].get("forced")):
                tests.append(t)
        row = {"refs_valid": len(refs), "tests_valid": len(tests), "tests_total": sum(1 for t in T if t["cell"]["kind"] == "test"),
               "discarded": [t["tid"] for t in T if t["cell"]["kind"] in ("ref", "test") and t not in refs and t not in tests]}
        if len(refs) < 2:
            row["label"] = "INCONCLUSIVE(BASELINE: < 2 valid reference trials)"
        elif not all(bit_equal(req(refs[0], "L"), req(r, "L")) for r in refs[1:]):
            row["label"] = "INCONCLUSIVE(BASELINE_UNSTABLE: reference L not bit-equal across repeats)"
        elif len(tests) < 2:
            row["label"] = "INCONCLUSIVE(NOT_REALIZED: < 2 trials with the registered park/resume composition)"
        else:
            r0 = req(refs[0], "L")
            row["L_equal"] = [bit_equal(r0, req(t, "L")) for t in tests]
            row["L_first_div"] = [first_div(r0, req(t, "L")) for t in tests]
            parts = ["PASS" if all(row["L_equal"]) else "FAIL"]
            if key == "G2":
                srefs = [t for t in T if t["cell"]["kind"] == "sref" and run_ok(t)]
                if srefs:
                    s0 = req(srefs[0], "S")
                    row["S_equal"] = [bit_equal(s0, req(t, "S")) for t in tests]
                    parts.append("PASS" if all(row["S_equal"]) else "FAIL")
                else:
                    parts.append("INCONCLUSIVE(no S reference)")
            row["dwell_s"] = [evs(t, "resume")[0].get("dwell_s") for t in tests]
            row["leak_hits"] = sum(t.get("leak_hits", 0) for t in T)
            parts.append("PASS" if row["leak_hits"] == 0 else "FAIL")
            row["label"] = label(parts)
        out[key] = row
    return out


def g4(boots) -> dict:
    T = [t for t in boots.get("B3_pb_A", {}).get("trials", []) if t["cell"].get("phase") == "g4"]
    pat = [(1, S.CHUNK), (2, S.CHUNK)] + [(1, c) for c in S.chunks_of(S.L_LEN_G - S.CHUNK - (S.CHUNK - S.S_YIELD_LEN))]
    ok = []
    for t in T:
        pk, rs = evs(t, "park"), evs(t, "resume")
        if run_ok(t) and pattern(t["rows"]) == pat and len(pk) == 1 and len(rs) == 1 and rs[0].get("kind") == "yield" and rs[0].get("position") == 1:
            ok.append(t)
    refs = [t for t in boots.get("B3_pb_A", {}).get("trials", []) if t["cell"].get("phase") == "g2" and t["cell"].get("kind") == "ref" and run_ok(t)]
    row = {"valid": len(ok), "total": len(T), "L_vs_g2ref_bit_equal(descriptive)": [bit_equal(req(refs[0], "L"), req(t, "L")) for t in ok] if refs else None,
           "L_first_div(descriptive)": [first_div(req(refs[0], "L"), req(t, "L")) for t in ok] if refs else None}
    row["label"] = "PASS" if len(ok) >= 2 else "INCONCLUSIVE(NOT_REALIZED)" if all(run_ok(t) for t in T) and T else "FAIL" if T else "INCONCLUSIVE(no data)"
    return row


def k1(boots) -> dict:
    T = [t for t in boots.get("B3_pb_A", {}).get("trials", []) if t["cell"].get("phase") == "k1"]
    good, realized = 0, 0
    for t in T:
        refuse = [e for e in evs(t, "refuse") if e.get("why") == "max_parked"]
        mp = max([e["c"]["max_parked"] for e in t.get("events", [])], default=0)
        parks = len(evs(t, "park"))
        if refuse:
            realized += 1
        if run_ok(t) and parks == 1 and mp <= 1 and refuse:
            good += 1
    row = {"trials": len(T), "realized(refuse max_parked)": realized, "good": good}
    row["label"] = "PASS" if good >= 2 else "INCONCLUSIVE(NOT_REALIZED: no refuse event)" if realized == 0 and all(run_ok(t) for t in T) and T else "FAIL" if T else "INCONCLUSIVE(no data)"
    return row


def abort_gate(boots) -> dict:
    T = [t for t in boots.get("B3_pb_A", {}).get("trials", []) if t["cell"].get("phase") == "abort"]
    rows = []
    for t in T:
        ab = evs(t, "abort_parked")
        L, Sx = req(t, "L"), req(t, "S")
        rows.append({"tid": t["tid"], "abort_parked": len(ab), "L_finish": L.get("finish") if L else None, "S_ok": bool(Sx and Sx.get("status") == 200 and not Sx.get("error")),
                     "settled": t.get("settle", {}).get("ok"), "leak": t.get("leak_hits"), "alive": t.get("alive_after"), "flush_next_ok": None})
    n_real = sum(1 for r in rows if r["abort_parked"] == 1)
    bad = [r for r in rows if r["abort_parked"] == 1 and (not r["S_ok"] or not r["settled"] or r["leak"] or not r["alive"])]
    label_ = "PASS" if n_real >= 1 and not bad else "FAIL" if bad else "INCONCLUSIVE(NOT_REALIZED: no abort_parked event)" if rows else "INCONCLUSIVE(no data)"
    return {"rows": rows, "label": label_}


def g5a(boots) -> dict:
    b = boots.get("B4_pb_smallkv", {})
    T = [t for t in b.get("trials", []) if t["cell"].get("phase") == "g5a"]
    f = b.get("boot", {}).get("facts", {})
    mtok = f.get("max_total_num_tokens")
    row = {"max_total_num_tokens": mtok}
    if mtok is None or mtok > S.SMALL_KV_TOKENS + 64:
        row["label"] = f"INCONCLUSIVE(KV_NOT_SMALL: max_total_num_tokens={mtok})"
        return row
    tests = [t for t in T if t["cell"]["kind"] == "test"]
    good = 0
    row["tests"] = []
    for t in tests:
        rs = evs(t, "resume")
        forced = [e for e in rs if e.get("forced")]
        dur = (t["t_reqs_done"] - t["t0"]) if t.get("t_reqs_done") else None
        r = {"tid": t["tid"], "park": len(evs(t, "park")), "resume_forced": len(forced), "kinds": [e.get("kind") for e in rs], "duration_s": dur, "run_ok": run_ok(t)}
        row["tests"].append(r)
        if run_ok(t) and r["park"] >= 1 and forced and dur is not None and dur < 120.0:
            good += 1
    refs = [t for t in T if t["cell"]["kind"] == "ref" and run_ok(t)]
    row["L_vs_ref_bit_equal(descriptive)"] = [bit_equal(req(refs[0], "L"), req(t, "L")) for t in tests if run_ok(t)] if refs else None
    row["label"] = "PASS" if good >= 2 else ("FAIL" if any(not x["run_ok"] or (x["duration_s"] or 0) >= 120.0 for x in row["tests"]) else "INCONCLUSIVE(NOT_REALIZED: no forced resume)")
    return row


def g6(boots) -> dict:
    b = boots.get("B5_gate", {})
    T = [t for t in b.get("trials", []) if t["cell"].get("phase") == "g6"]
    viol, n_on, rows = 0, 0, []
    for t in T:
        gates = sorted(evs(t, "gate"), key=lambda e: e["wall"])
        ivs, cur = [], None
        for e in gates:
            if e.get("on") and cur is None:
                cur = e["wall"]
            elif not e.get("on") and cur is not None:
                ivs.append((cur, e["wall"]))
                cur = None
        if cur is not None:
            ivs.append((cur, t["t1"]))
        n_on += len(ivs)
        # Prefill rows have ms stamps in UTC = wall clock; compare against the interval with a small guard
        v = [r for r in t["rows"] if r["kind"] == "prefill" and any(a + EVENT_TOL_S < r["t"] < bb - EVENT_TOL_S for a, bb in ivs)]
        viol += len(v)
        rows.append({"tid": t["tid"], "gate_intervals": len(ivs), "prefill_lines_inside": len(v), "run_ok": run_ok(t)})
    gated = max([e["c"].get("gated_iters", 0) for t in T for e in t.get("events", [])], default=0)
    row = {"trials": rows, "gate_on_intervals": n_on, "gated_iters_max": gated, "violations": viol}
    row["label"] = "FAIL" if viol or any(not r["run_ok"] for r in rows) else ("PASS" if n_on >= 1 and T else "INCONCLUSIVE(NOT_ENGAGED: no gate-on interval)" if T else "INCONCLUSIVE(no data)")
    return row


# ------------------------------------------------------------------ cost -------------------------------------------------------------
def expected_pattern(L, dw):
    base = [(1, c) for c in S.chunks_of(L)]
    if dw == "ctrl":
        return base
    if dw == "one":
        return [(1, S.CHUNK)] * 2 + base[1:]
    if dw == "long":
        return [(1, S.CHUNK)] * 5 + base[1:]
    return [(1, S.CHUNK), (2, S.CHUNK)] + [(1, c) for c in S.chunks_of(L - S.CHUNK - (S.CHUNK - S.S_YIELD_LEN))]


def cost_trials(boots, cfg) -> dict:
    """Per trial derived quantities; controls first (per boot x L x D), then trial minus control medians."""
    recs = []
    for bid, b in boots.items():
        for t in b["trials"]:
            ph = t["cell"].get("phase")
            if ph not in ("cost_A", "cost_B", "off_ctrl"):
                continue
            L, dw, D = t["cell"]["L"], t["cell"]["dwell"], t["cell"]["D"]
            rows = t["rows"]
            it = iter_durations(rows)
            r = {"tid": t["tid"], "boot": bid, "L": L, "dwell": dw, "D": D, "rep": t["cell"]["rep"], "valid": False, "why": []}
            if not run_ok(t):
                r["why"].append("run not ok: " + "; ".join(t.get("problems", [])[:2]) + (f" leak={t.get('leak_hits')}" if t.get("leak_hits") else ""))
            if pattern(rows) != expected_pattern(L, dw):
                r["why"].append("composition differs from the registered pattern")
            r["d"] = [x["d"] for x in it]
            i0 = it[0]["row"] if it else None
            # D > 0 only: the row before the first Prefill line is a Decode line, so the first iteration (a fresh chunk at offset 0) IS observable as the gap since that decode step ended
            r["dur0_prev"] = (rows[i0]["t"] - rows[i0 - 1]["t"]) if (i0 is not None and i0 > 0 and rows[i0 - 1]["kind"] == "decode") else None
            r["T"] = total_prefill_s(rows)
            r["dec_step"] = dec_step_median(rows)
            if dw != "ctrl":
                pk, rs = evs(t, "park"), evs(t, "resume")
                exp_kind = "yield" if dw == "yield" else "parked"
                if len(pk) != 1 or len(rs) != 1 or rs[0].get("kind") != exp_kind:
                    r["why"].append("park/resume events differ from the registered pattern")
                else:
                    i_park, i_res = 1, {"yield": 1, "one": 2, "long": 5}[dw]
                    P = [x for x in it]
                    if len(P) > i_res:
                        ok_park = P[i_park - 1]["t"] - EVENT_TOL_S <= pk[0]["wall"] <= P[i_park]["t"] + EVENT_TOL_S if dw != "yield" else True
                        ok_res = P[i_res - 1]["t"] - EVENT_TOL_S <= rs[0]["wall"] <= P[i_res]["t"] + EVENT_TOL_S
                        if not (ok_park and ok_res):
                            r["why"].append("event wall time not aligned with the log iterations")
                    r.update(i_park=i_park, i_res=i_res, dwell_s=rs[0].get("dwell_s"), dwell_iters=rs[0].get("dwell_iters"), host_s_c=pk[0]["c"].get("host_s"))
                    pr = pk[0]
                    rem = pr.get("input_len", L) - pr.get("prefilled", 0)
                    r["kv_reserved_tokens"] = rem + min(S.L_OUT_G, 4096)
                    if r.get("dwell_s") is not None:
                        r["kv_token_s"] = r["kv_reserved_tokens"] * r["dwell_s"] if dw != "yield" else 0.0
                        r["mamba_slot_s"] = r["dwell_s"] if dw != "yield" else 0.0
            r["valid"] = not r["why"]
            recs.append(r)
    # controls per (boot, L, D)
    ctrl = {}
    for r in recs:
        if r["dwell"] == "ctrl" and r["valid"]:
            ctrl.setdefault((r["boot"], r["L"], r["D"]), []).append(r)

    def cmed(key, j=None):
        out = {}
        for k, rs in ctrl.items():
            xs = [(x["d"][j] if (j is not None and len(x["d"]) > j) else (x[key] if j is None else None)) for x in rs]
            xs = [x for x in xs if x is not None]
            out[k] = statistics.median(xs) if xs else None
        return out
    c1, cT, cDec = cmed(None, 1), cmed("T"), cmed("dec_step")
    # fresh-chunk reference for the pause cost: iteration time of a NON-last 8192 chunk at offset j*8192 (j >= 1) from the controls of the same boot and D (all L pooled),
    # least squares dur = a + b j; a = the extrapolated duration of a fresh chunk at offset 0 (chunk 1 itself is not observable in the log).
    c0hat = {}
    groups = {}
    for (bid, L, D), rs in ctrl.items():
        for x in rs:
            n = len(x["d"])
            for j in range(1, n - 1):
                if x["d"][j] is not None:
                    groups.setdefault((bid, D), []).append((j, x["d"][j]))
    for g, pts in groups.items():
        if len({j for j, _ in pts}) >= 3:
            mx, my = statistics.fmean(j for j, _ in pts), statistics.fmean(y for _, y in pts)
            sxx = sum((j - mx) ** 2 for j, _ in pts)
            bb = sum((j - mx) * (y - my) for j, y in pts) / sxx
            c0hat[g] = {"a": my - bb * mx, "b_per_chunk": bb, "n_points": len(pts)}
    # fresh 8192-token chunk reference (what the S iteration of a park trial is): first-iteration gap of the D=16 controls of the same boot, all L pooled.  Used for D=0 as well
    # (the decode rows are not part of a prefill iteration); the D=0 vs D=16 equality of the chunk-2 control is reported as a check.
    c0ref = {}
    for (bid, L, D), rs in ctrl.items():
        if D == 16:
            xs = [x["dur0_prev"] for x in rs if x.get("dur0_prev") is not None]
            c0ref.setdefault(bid, []).extend(xs)
    c0ref = {b: {"median": statistics.median(v), "n": len(v), "q25": quant(v, 0.25), "q75": quant(v, 0.75)} for b, v in c0ref.items() if len(v) >= 5}
    for r in recs:
        if r["dwell"] == "ctrl" or not r["valid"]:
            continue
        key = (r["boot"], r["L"], r["D"])
        if key not in c1 or c1[key] is None:
            r["valid"] = False
            r["why"].append("no valid control in the same boot / cell")
            continue
        d = r["d"]
        r["cost"] = {}
        if r["dwell"] in ("one", "long"):
            h = c0ref.get(r["boot"])
            r["cost"]["pause"] = (d[r["i_park"]] - h["median"]) if d[r["i_park"]] is not None and h else None
            r["cost"]["pause_vs_ctrl_chunk2"] = (d[r["i_park"]] - c1[key]) if d[r["i_park"]] is not None else None
            r["cost"]["resume"] = (d[r["i_res"]] - c1[key]) if d[r["i_res"]] is not None else None
            s_work = sum(d[r["i_park"]:r["i_res"]]) if all(x is not None for x in d[r["i_park"]:r["i_res"]]) else None
            r["cost"]["net_overhead_excl_S"] = (r["T"] - cT[key] - s_work) if None not in (r["T"], cT.get(key), s_work) else None
            fit = fit_f(cfg, 16384) - fit_f(cfg, 8192)
            r["resume_vs_fit"] = (d[r["i_res"]] - fit) if d[r["i_res"]] is not None else None
        else:
            r["cost"]["yield"] = (d[r["i_res"]] - c1[key]) if d[r["i_res"]] is not None else None
            fitS = fit_f(cfg, S.S_YIELD_LEN)
            r["cost"]["net_delta_total"] = (r["T"] - cT[key]) if None not in (r["T"], cT.get(key)) else None
            r["cost"]["net_overhead_excl_S_fit"] = (r["cost"]["net_delta_total"] - fitS) if r["cost"]["net_delta_total"] is not None else None
        r["cost"]["dec_step_delta"] = (r["dec_step"] - cDec[key]) if None not in (r["dec_step"], cDec.get(key)) else None
    return {"recs": recs, "c0hat": {f"{k[0]}|D{k[1]}": v for k, v in c0hat.items()}, "c0ref": c0ref,
            "ctrl_medians": {f"{k[0]}|L{k[1]}|D{k[2]}": {"chunk2": c1[k], "T": cT[k], "dec_step": cDec[k], "n": len(ctrl[k])} for k in ctrl}}


def cost_summary(ct, cfg, boots) -> dict:
    recs = ct["recs"]
    out = {"cells": {}, "controller_overhead_on_ctrl": {}, "boot_spread": {}, "discarded": [], "pooled": {}}
    for r in recs:
        if not r["valid"] and r["dwell"] != "ctrl":
            out["discarded"].append({"tid": r["tid"], "why": r["why"]})
    cells = {}
    for r in recs:
        if r["valid"] and r["dwell"] != "ctrl":
            cells.setdefault((r["boot"], r["L"], r["dwell"], r["D"]), []).append(r)
    for k, rs in sorted(cells.items()):
        row = {"n": len(rs)}
        for m in ("pause", "pause_vs_ctrl_chunk2", "resume", "yield", "net_overhead_excl_S", "net_delta_total", "net_overhead_excl_S_fit", "dec_step_delta"):
            row[m] = summ([x["cost"].get(m) for x in rs])
        row["resume_vs_fit"] = summ([x.get("resume_vs_fit") for x in rs])
        row["dwell_s"] = summ([x.get("dwell_s") for x in rs])
        row["kv_token_s"] = summ([x.get("kv_token_s") for x in rs])
        row["mamba_slot_s"] = summ([x.get("mamba_slot_s") for x in rs])
        out["cells"]["|".join(map(str, k))] = row
    # controller overhead on non-park iterations: ctrl chunks in the Pb boots vs the flag-OFF boot
    cm = ct["ctrl_medians"]
    for key, v in cm.items():
        bid, L, D = key.split("|")
        if bid in ("B3_pb_A", "B6_pb_B"):
            off = cm.get(f"B2_patched_off|{L}|{D}")
            if off and v["chunk2"] is not None and off["chunk2"] is not None:
                out["controller_overhead_on_ctrl"][key] = {"chunk2_on_minus_off_s": v["chunk2"] - off["chunk2"]}
    # boot-to-boot spread at L=32768 (cells run in both Pb boots)
    for dw in ("yield", "one", "long"):
        for D in S.COST_D:
            a, b = cells.get(("B3_pb_A", 32768, dw, D)), cells.get(("B6_pb_B", 32768, dw, D))
            m = "yield" if dw == "yield" else "resume"
            if a and b:
                ma, mb = statistics.median([x["cost"][m] for x in a if x["cost"].get(m) is not None] or [float("nan")]), statistics.median([x["cost"][m] for x in b if x["cost"].get(m) is not None] or [float("nan")])
                out["boot_spread"][f"L32768|{dw}|D{D}"] = {"metric": m, "A_median": ma, "B_median": mb, "diff_B_minus_A": mb - ma}
    # pooled single number: resume cost, parked cells (one + long), all L / D / Pb boots
    pool = [x["cost"]["resume"] for rs in cells.values() for x in rs if x["dwell"] in ("one", "long") and x["cost"].get("resume") is not None]
    if pool:
        ci = boot_ci(pool)
        out["pooled"]["resume_cost_parked"] = {"n": len(pool), "median_s": statistics.median(pool), "ci95": ci, "mean_s": statistics.fmean(pool),
                                               "below_budget_0p2s": (ci[1] < BUDGET_RESUME_S) if ci else None, "scope": "[측정] A100x1, Nano, this config, closed batch (not the Mooncake load)"}
        worst = max(((k, statistics.median([x["cost"]["resume"] for x in rs if x["cost"].get("resume") is not None] or [float("-inf")])) for k, rs in cells.items() if rs and rs[0]["dwell"] in ("one", "long")), key=lambda z: z[1])
        out["pooled"]["worst_cell_resume_median"] = {"cell": worst[0], "median_s": worst[1]}
    yl = [x["cost"]["yield"] for rs in cells.values() for x in rs if x["dwell"] == "yield" and x["cost"].get("yield") is not None]
    if yl:
        out["pooled"]["yield_cost"] = {"n": len(yl), "median_s": statistics.median(yl), "ci95": boot_ci(yl)}
    pl = [x["cost"]["pause"] for rs in cells.values() for x in rs if x["dwell"] in ("one", "long") and x["cost"].get("pause") is not None]
    if pl:
        out["pooled"]["pause_cost"] = {"n": len(pl), "median_s": statistics.median(pl), "ci95": boot_ci(pl)}
    # regression resume ~ 1 + L/32768 + dwell_s + D/16 + bootB
    try:
        import numpy as np
        rows = [(x["cost"]["resume"], x["L"] / 32768.0, x.get("dwell_s") or 0.0, x["D"] / 16.0, 1.0 if x["boot"] == "B6_pb_B" else 0.0)
                for rs in cells.values() for x in rs if x["dwell"] in ("one", "long") and x["cost"].get("resume") is not None and x.get("dwell_s") is not None]
        if len(rows) >= 12:
            A = np.array([[1.0, *r[1:]] for r in rows])
            y = np.array([r[0] for r in rows])
            beta = np.linalg.lstsq(A, y, rcond=None)[0]
            rng = random.Random(f"{S.SEED}:reg")
            bs = []
            for _ in range(500):
                idx = [rng.randrange(len(rows)) for _ in rows]
                bs.append(np.linalg.lstsq(A[idx], y[idx], rcond=None)[0])
            bs = np.array(bs)
            names = ["intercept_s", "per_32768_tokens_L_s", "per_s_dwell_s", "per_16_decoders_s", "boot_B_minus_A_s"]
            out["pooled"]["resume_fit"] = {nm: {"coef": float(beta[i]), "ci95": [float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]} for i, nm in enumerate(names)}
            out["pooled"]["resume_fit"]["structure"] = [nm for i, nm in enumerate(names[1:4], 1) if not (np.percentile(bs[:, i], 2.5) <= 0 <= np.percentile(bs[:, i], 97.5))]
    except ImportError:
        out["pooled"]["resume_fit"] = "numpy missing"
    # host time of the controller hooks, mean per iteration, from event snapshots
    for bid in ("B3_pb_A", "B6_pb_B"):
        p = boots.get(bid, {}).get("events_path")
        if not p:
            continue
        try:
            es = [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
            es = [e for e in es if "c" in e]
            if len(es) >= 2 and es[-1]["c"]["iters"] > es[0]["c"]["iters"]:
                out.setdefault("host_s_per_iter", {})[bid] = (es[-1]["c"]["host_s"] - es[0]["c"]["host_s"]) / (es[-1]["c"]["iters"] - es[0]["c"]["iters"])
        except OSError:
            pass
    return out


# ------------------------------------------------------------------ main -------------------------------------------------------------
def analyze(raw: Path) -> dict:
    boots = load_raw(raw)
    cfg = S.load_config()
    a = {"schema": "pdmux.pg_gate/v1", "raw": str(raw), "boots": {k: {"facts": {kk: v["boot"].get("facts", {}).get(kk) for kk in ("ready", "boot_s", "max_total_num_tokens", "chunked_prefill_size", "max_prefill_tokens",
                                                                                                               "cuda_graph_captured", "disable_overlap_in_args", "sglang_file", "smi_start", "smi_end")},
                                                  "n_trials": len(v["trials"]), "log_leak_hits": v["log_leak_hits"]} for k, v in boots.items()}}
    a.update(g0_g1(boots))
    a.update(g2_g3(boots))
    # POST-HOC (not registered): the registered rule demanded forced=false on the resume; the engine resumes a parked request with forced=true whenever nothing can go ahead of it
    # (waiting queue empty after S).  Same rule with the forced flag ignored; reported separately, never replaces the registered label.
    a["posthoc_forced_allowed"] = g2_g3(boots, allow_forced=True)
    a["G4"] = g4(boots)
    a["K1"] = k1(boots)
    a["ABORT"] = abort_gate(boots)
    a["G5a"] = g5a(boots)
    a["G6"] = g6(boots)
    ct = cost_trials(boots, cfg)
    a["cost"] = cost_summary(ct, cfg, boots)
    a["cost"]["ctrl_medians"] = ct["ctrl_medians"]
    a["cost"]["c0ref_fresh_chunk_first_iteration_gap_D16_controls"] = ct["c0ref"]
    a["cost"]["c0hat_linear_extrapolation_DIAGNOSTIC_NOT_USED"] = ct["c0hat"]
    a["cost"]["n_trials"] = len(ct["recs"])
    a["cost"]["n_valid"] = sum(1 for r in ct["recs"] if r["valid"])
    a["labels"] = {k: (a[k]["label"] if isinstance(a[k], dict) and "label" in a[k] else None) for k in ("G0", "G1", "G2", "G3", "G4", "K1", "ABORT", "G5a", "G6")}
    return a


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = analyze(Path(a.raw))
    txt = json.dumps(res, indent=1, default=str)   # no sort_keys: G0 / G1 rows mix int (length) and str keys (post-run fix 2026-12-14, serialization only)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(json.dumps(res["labels"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
