"""CPU tests of the gate-Job analyzer results/preempt_engine/cg_analyze.py and the Q10 replay results/preempt_sim/cg_q10_replay.py (PREREG_COSTGATE_GATE rev1.1).
No GPU data exists: a synthetic raw dir is written in the cg_runner layout (boots/<id>.r1/{preempt_events.jsonl, server.log, result.json}, cells/<boot>/<cell>/{cell.json,
requests.jsonl.gz, trials.json, CELL_SHA256SUMS, DONE}, PLAN.json, RUN_DONE.json) by a small iteration-level world (prefill chunks, parks / resumes, decode steps, client token
streams with a receive lag, Prefill log lines numbered forward_ct + 2) and by direct event builders for the closed / M / L cells.
Every label table of the analyzer docstring is driven to each of its outcomes; PREREG sec 10 mutations t1-t10, sec 9 m1-m3, delta boundary, Wilson 381, J-1 union / grid, J-2,
Q12 labels and the selection's independence from output ids / logprobs are tested.  Set CG_ANALYZE_DIR / CG_Q10_DIR to test a scratch copy (mutation runs).  PYTHONDONTWRITEBYTECODE=1.
"""
import ast
import gzip
import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
PSIM = ENG / "results" / "preempt_sim"
sys.path.insert(0, str(PE))
sys.path.insert(0, os.environ.get("CG_ANALYZE_DIR", str(PE)))
import cg_analyze as A  # noqa: E402
import cg_runner as CR  # noqa: E402
import cg_spec as S  # noqa: E402

CFG = S.load_config()
OFF = 1.7e9
T0 = 5000.0
B_TEST = 2000


def Fn(n):
    return S.F(CFG, n)


C0 = CFG["service_model"]["c0_s"]
A0 = CFG["decode_model"]["a0_s"]


def stamp(wall):
    d = datetime.fromtimestamp(wall, tz=timezone.utc)
    return d.strftime("%Y-%m-%d %H:%M:%S") + ".%03d" % int((wall % 1) * 1000)


def pline(wall, fwd, new_seq, new_tok, running=0, queue=0, cached=0):
    return (f"[{stamp(wall)}] Prefill batch [{fwd}], #new-seq: {new_seq}, #new-token: {new_tok}, #cached-token: {cached}, full token usage: 0.00, mamba usage: 0.01, "
            f"#running-req: {running}, #queue-req: {queue}, cuda graph: False, input throughput (token/s): 0.00\n")


class BootW:
    """Event file + server log of one boot run, with byte marks."""

    def __init__(self, bid, kind, run=1):
        self.bid, self.kind, self.run = bid, kind, run
        self.ev, self.log, self.evb, self.logb = [], [], 0, 0
        self.status, self.reason, self.leak = "OK", "", 0
        self.cells = []
        self.e({"ev": "boot", "t": T0 - 50.0, "wall": T0 - 50.0 + OFF, "iter": 0, "mode": "Pd", "c": {"max_parked": 0},
                "config": dict(S.expected_echo(kind), config_path=str(S.CONFIG_JSON))})

    @property
    def rel(self):
        return f"boots/{self.bid}.r{self.run}"

    def e(self, rec):
        ln = json.dumps(rec, sort_keys=True) + "\n"
        self.ev.append(ln)
        self.evb += len(ln.encode())

    def l(self, ln):
        self.log.append(ln)
        self.logb += len(ln.encode())

    def mark(self):
        return self.evb, self.logb

    def write(self, raw):
        d = Path(raw) / self.rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "preempt_events.jsonl").write_text("".join(self.ev))
        (d / "server.log").write_text("".join(self.log))
        (d / "result.json").write_text(json.dumps({"id": self.bid, "kind": self.kind, "status": self.status, "reason": self.reason, "leak_hits": self.leak,
                                                   "cells": [{"cell": c, "status": "OK"} for c in self.cells]}))
        (d / "mode_check.json").write_text(json.dumps({"ok": True}))


class RawW:
    def __init__(self, root):
        self.raw = Path(root)
        self.boots, self.cells, self.plan = [], [], {}

    def boot(self, bid, kind, run=1):
        b = BootW(bid, kind, run)
        self.boots.append(b)
        self.plan.setdefault(bid, {"id": bid, "kind": kind, "cells": []})
        return b

    def cell(self, b, cid, typ, records, extra=None, trials=None, ev=(0, None), lg=(0, None), plan_cell=None, wall_ref=None):
        self.plan[b.bid]["cells"].append(dict(plan_cell or {}, id=cid, type=typ))
        b.cells.append(cid)
        self.cells.append((b, cid, typ, records, extra or {}, trials, ev, lg, wall_ref))

    def finish(self, run_done_extra=None):
        for b in self.boots:
            b.write(self.raw)
        for b, cid, typ, recs, extra, trials, ev, lg, wr in self.cells:
            cd = CR.cell_dir(self.raw, b.bid, cid)
            cd.mkdir(parents=True, exist_ok=True)
            ea, eb = ev[0], (b.evb if ev[1] is None else ev[1])
            la, lb = lg[0], (b.logb if lg[1] is None else lg[1])
            bd = self.raw / b.rel
            meta = {"cell_id": cid, "boot_id": b.bid, "boot_run": b.run, "boot_dir": b.rel, "type": typ, "status": "OK", "problems": [],
                    "wall_ref": wr or {"perf_ns": int(T0 * 1e9), "wall_s": T0 + OFF}, "server_log_bytes": [la, lb], "events_bytes": [ea, eb],
                    "server_log_range_sha256": CR.range_sha(bd / "server.log", la, lb), "events_range_sha256": CR.range_sha(bd / "preempt_events.jsonl", ea, eb),
                    "extra": extra, "params": {}}
            with gzip.open(cd / "requests.jsonl.gz", "wt") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            if trials is not None:
                (cd / "trials.json").write_text(json.dumps(trials))
            (cd / "cell.json").write_text(json.dumps(meta))
            sha = CR.write_sums(cd, CR.CELL_SUMS, exclude=("DONE", "FAILED"))
            (cd / "DONE").write_text(json.dumps({"cell_id": cid, "boot_id": b.bid, "status": "OK", "sums_sha256": sha, "server_log_range_sha256": meta["server_log_range_sha256"],
                                                 "events_range_sha256": meta["events_range_sha256"]}))
        plan = {"plan_sha": "x", "boots": list(self.plan.values())}
        (self.raw / "PLAN.json").write_text(json.dumps(plan))
        rd = {"status": "DONE", "boot_runs_all": CR.boot_runs_all(self.raw), "probe_table": [], "carried": []}
        rd.update(run_done_extra or {})
        (self.raw / "RUN_DONE.json").write_text(json.dumps(rd))
        return self.raw


# ------------------------------------------------------------------ iteration-level world for R windows -------------------------------------------------------------
def world(b, k, reqs, r_rs=1.0, r_cn=1.0, r_cc=1.0, mut=(), lag=0.002, t0=T0, decode_s=0.015, emit_cost=True):
    """reqs: [{name, arr, L, out, park: None | {after, dwell, kind, forced, ct_none, r}}].  Appends events / log lines to b; returns client records.
    r_rs may be a function of the request (its park dict's r)."""
    st = {}
    for q in reqs:
        st[q["name"]] = {"q": q, "rid": f"{b.bid}.w{k}.{q['name']}", "pre": 0, "out": 0, "state": "pending", "chunks": [], "first": None, "done_chunks": 0, "parked": False,
                         "last_n": 0}
    pend = sorted(st.values(), key=lambda s: s["q"]["arr"])
    waiting, running, chunked, parked = [], [], None, None
    t, it, fc = t0, 0, 100
    while True:
        while pend and t0 + pend[0]["q"]["arr"] <= t:
            s = pend.pop(0)
            s["state"] = "waiting"
            waiting.append(s)
        if not (waiting or running or chunked or parked):
            if not pend:
                break
            it += 1
            b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "chunk_rid": None, "prefilled": None, "parked_rid": None, "n_running": 0, "n_waiting": 0, "mode": "Pd"})
            t = max(t + 0.005, t0 + pend[0]["q"]["arr"])
            continue
        it += 1
        b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "chunk_rid": None if chunked is None else chunked["rid"],
             "prefilled": None if chunked is None else chunked["pre"], "parked_rid": None if parked is None else parked["rid"], "n_running": len(running),
             "n_waiting": len(waiting), "mode": "Pd"})
        if emit_cost and running:
            n_run = len(running) + (1 if ("m2" in mut and chunked is not None) else 0)
            ctx = sum(s["q"]["L"] + s["out"] for s in running)
            if "m3" in mut and running:
                ctx -= running[-1]["q"]["L"] + running[-1]["out"]
            cl = None
            if chunked is not None:
                cl = chunked["q"]["L"] - chunked["pre"] + (chunked["last_n"] if "m1" in mut else 0)
            b.e({"ev": "cost", "iter": it, "t": t, "t_sync": t, "use": "cost", "n_running": n_run, "ctx": ctx, "chunk_rid": None if chunked is None else chunked["rid"],
                 "chunk_left": cl, "parked_rid": None if parked is None else parked["rid"], "gate": False, "mode": "Pd"})
        comp, kind_it = None, None
        if parked is not None and chunked is None and it - parked["park_iter"] >= parked["q"]["park"]["dwell"]:
            p = parked["q"]["park"]
            n = min(S.CHUNK if hasattr(S, "CHUNK") else 8192, parked["q"]["L"] - parked["pre"])
            ev = {"ev": "resume", "iter": it, "t": t, "wall": t + OFF, "rid": parked["rid"], "kind": p.get("kind", "parked"), "forced": p.get("forced", False), "position": 0,
                  "prefilled": parked["pre"], "dwell_s": 0.1, "c": {"max_parked": 1}, "mode": "Pd"}
            if not p.get("ct_none"):
                ev["chunk_tokens"] = n
            else:
                ev["chunk_tokens"] = None
            b.e(ev)
            chunked, parked = parked, None
            comp, kind_it = chunked, "rs"
        elif chunked is not None:
            p = chunked["q"].get("park")
            if p and parked is None and not chunked["parked"] and chunked["done_chunks"] == p.get("after", 1):
                b.e({"ev": "park", "iter": it, "t": t, "wall": t + OFF, "rid": chunked["rid"], "reason": "urgent", "prefilled": chunked["pre"], "input_len": chunked["q"]["L"],
                     "c": {"max_parked": 1}, "mode": "Pd"})
                chunked["parked"], chunked["park_iter"], chunked["state"] = True, it, "parked"
                parked, chunked = chunked, None
                if waiting:
                    comp, kind_it = waiting.pop(0), "cn"
            else:
                comp, kind_it = chunked, "cc"
        elif waiting:
            comp, kind_it = waiting.pop(0), "cn"
        if comp is not None:
            o = comp["pre"]
            n = min(8192, comp["q"]["L"] - o)
            b.e({"ev": "iter_comp", "iter": it, "t": t, "forward_ct": fc, "comp": [[comp["rid"], n, o]], "new_chunked_rid": comp["rid"] if o + n < comp["q"]["L"] else None,
                 "n_running": len(running), "mixed_chunk": False, "mode": "Pd"})
            den = Fn(o + n) - Fn(o)
            if kind_it == "rs":
                rr = (comp["q"]["park"].get("r", r_rs) if not callable(r_rs) else r_rs(comp["q"]))
            elif kind_it == "cn":
                rr = r_cn
            else:
                rr = r_cc
            dt = rr * den + C0
            b.l(pline(t + OFF + dt - 0.0005, fc + 2, 1, n, len(running), len(waiting)))
            comp["pre"] += n
            comp["last_n"] = n
            comp["done_chunks"] += 1
            if comp["pre"] < comp["q"]["L"]:
                chunked = comp
            else:
                chunked = None if chunked is comp else chunked
                comp["out"] = 1
                comp["chunks"].append((t + dt + lag, 1))
                if comp["q"]["out"] > 1:
                    running.append(comp)
                    comp["state"] = "running"
                else:
                    comp["state"] = "done"
        else:
            dt = decode_s + 0.0002 * len(running)
            keep = []
            for s in running:
                s["out"] += 1
                s["chunks"].append((t + dt + lag, s["out"]))
                if s["out"] >= s["q"]["out"]:
                    s["state"] = "done"
                else:
                    keep.append(s)
            running = keep
        fc += 1
        t += dt
    it += 1
    b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "chunk_rid": None, "prefilled": None, "parked_rid": None, "n_running": 0, "n_waiting": 0, "mode": "Pd"})
    recs = []
    for s in st.values():
        q = s["q"]
        ts = (t0 + q["arr"]) * 1e9
        recs.append({"request_id": q["name"], "rid": s["rid"], "input_len": q["L"], "output_len": q["out"], "arrival_s": q["arr"], "t_send_ns": ts,
                     "t_first_ns": s["chunks"][0][0] * 1e9 if s["chunks"] else None, "t_end_ns": (s["chunks"][-1][0] * 1e9 + 1e5) if s["chunks"] else None,
                     "n_tokens": s["out"], "finish": "length", "error": None, "chunks_ms": [[(tt * 1e9 - ts) / 1e6, n] for tt, n in s["chunks"]]})
    return recs


def window_extra(k, t0=T0, span=1e5):
    return {"k": k, "sync": "on", "t_load_start_wall": t0 + OFF, "t_load_end_wall": t0 + OFF + span, "wall_ref_replay": {"perf_ns": int(t0 * 1e9), "wall_s": t0 + OFF},
            "trace_hash": f"h{k}"}


def rs_reqs(n_units, r_of=lambda i: 1.0, L=16384, gap=5.0, kind="parked", forced=False, ct_none=False, extra=()):
    out = [{"name": f"q{i}", "arr": i * gap, "L": L, "out": 2, "park": {"after": 1, "dwell": 2, "kind": kind, "forced": forced, "ct_none": ct_none, "r": r_of(i)}}
           for i in range(n_units)]
    return out + list(extra)


def build_r(root, reqs, k=31, **kw):
    w = RawW(root)
    b = w.boot(f"R_w{k}", "R")
    a = b.mark()
    recs = world(b, k, reqs, **kw)
    w.cell(b, f"w{k}", "window", recs, extra=window_extra(k), ev=(a[0], None), lg=(a[1], None), plan_cell={"k": k})
    return w


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cgan_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# ------------------------------------------------------------------ statistics / rule boundaries -------------------------------------------------------------------
class TestRules(unittest.TestCase):
    def test_quantile_rule(self):
        self.assertEqual(A.q([3, 1, 2, 4], 0.5), 3)              # x[min(n-1, floor(0.5*4))] = x[2]
        self.assertEqual(A.q([1, 2, 3], 0.975), 3)
        self.assertEqual(A.q([5], 0.025), 5)

    def test_t5_three_way_boundary(self):
        self.assertEqual(A.three_way(1.05, 1.10, 1.10), "OK_FOR_MARGIN")
        self.assertEqual(A.three_way(1.10, 1.15, 1.10), "UNRESOLVED")
        self.assertEqual(A.three_way(1.1000001, 1.2, 1.10), "MARGIN_TOO_SMALL")

    def test_wilson_381(self):
        self.assertEqual(A.wilson_label(381, 381)[0], "PASS")
        self.assertGreaterEqual(A.wilson(381, 381)[0], 0.99)
        self.assertEqual(A.wilson_label(380, 380)[0], "INCONCLUSIVE")
        self.assertLess(A.wilson(380, 380)[0], 0.99)
        self.assertEqual(A.wilson_label(900, 1000)[0], "FAIL")
        self.assertEqual(A.wilson_label(995, 1000)[0], "INCONCLUSIVE")
        self.assertEqual(A.wilson_label(250, 300)[0], "INCONCLUSIVE")     # clearly below 0.99 but fewer than 381 determinable -> INCONCLUSIVE, never FAIL

    def test_t6_q2_combination(self):
        self.assertEqual(A.q2_combine(["OK_FOR_MARGIN"] * 3), "OK_FOR_MARGIN")
        self.assertEqual(A.q2_combine(["OK_FOR_MARGIN", "UNRESOLVED", "OK_FOR_MARGIN"]), "UNRESOLVED")
        self.assertEqual(A.q2_combine(["MARGIN_TOO_SMALL", "UNRESOLVED", "INSUFFICIENT"]), "MARGIN_TOO_SMALL")
        self.assertEqual(A.q2_combine(["INSUFFICIENT"] * 3), "INSUFFICIENT")
        self.assertEqual(A.q2_combine(["OK_FOR_MARGIN", "INSUFFICIENT", "OK_FOR_MARGIN"]), "UNRESOLVED")

    def test_t_interval_uses_student_t(self):
        xs = [1.0 + 0.01 * i for i in range(12)]
        m, (lo, hi), sd = A.t_interval(xs)
        self.assertAlmostEqual(hi - m, 2.2009852 * sd / math.sqrt(12), places=9)
        m, (lo, hi), sd = A.t_interval(xs[:8])
        self.assertAlmostEqual(hi - m, 2.3646243 * sd / math.sqrt(8), places=9)

    def test_grid_both_ends(self):
        self.assertEqual(A.grid(0.75, 1.25), [0.75, 0.85, 0.95, 1.05, 1.15, 1.25])
        g = A.grid(0.42, 0.67)
        self.assertEqual(g[0], 0.42)
        self.assertEqual(g[-1], 0.67)
        self.assertTrue(all(abs((g[i + 1] - g[i]) - 0.1) < 1e-9 for i in range(len(g) - 2)))
        self.assertEqual(A.grid(0.5, 0.5), [0.5])

    def test_registered_constants(self):
        self.assertEqual(A.DELTA_S, 0.069)
        self.assertEqual((A.MIN_NR, A.MIN_L_PROMPTS, A.MIN_CN, A.MIN_Q6, A.MIN_Q11), (100, 8, 30, 381, 100))
        self.assertEqual((A.SEED_Q1, A.SEED_Q3, A.SEED_Q4, A.SEED_Q11, A.SEED_Q12), (20261218, 20261219, 20261220, 20261219, 20261220))
        self.assertEqual(A.B_BOOT, 10000)
        self.assertEqual(A.FIRST_LINE, "Q10 예보 = UNRESOLVED. 이 Job은 FP1 − FN을 주 짝으로 올릴 가능성이 낮다.")

    def test_branch_rows(self):
        base = {"Q1": "OK_FOR_MARGIN", "Q2": "OK_FOR_MARGIN", "Q3": "OK_FOR_MARGIN", "Q6": "PASS", "Q7": "PASS", "Q8": "PASS", "Q9": "PASS", "Q11": "F_PRECISE",
                "Q11_union": [0.5, 0.72], "Q12": "PASS"}
        for q10, frag in (("FP1_ABOVE", "FP1 − FN"), ("UNRESOLVED", "FN − N3"), ("INSUFFICIENT", "FN − N3"), ("FP1_BELOW", "FP1 arm을 G6 판정에서 뺌")):
            br = A.branch(dict(base, Q10=q10))
            self.assertIn(frag, br["8-1"])
            self.assertTrue(br["automatic"])
            self.assertEqual(br["8-3"]["f_grid"], A.grid(0.5, 0.72))
            self.assertFalse(br["8-4"]["g6_submission_blocked"])
        br = A.branch(dict(base, Q10="FP1_ABOVE", Q1="MARGIN_TOO_SMALL", Q3="UNRESOLVED", Q8="INCONCLUSIVE(NOT_REALIZED)", Q11="INSUFFICIENT", Q12="UNRESOLVED"))
        self.assertTrue(br["q1_q10_disagreement"])
        self.assertFalse(br["automatic"])
        self.assertTrue(br["8-4"]["g6_submission_blocked"])
        self.assertEqual(br["8-3"]["f_grid"], A.grid(0.75, 1.25))
        br = A.branch(dict(base, Q10="UNRESOLVED", Q12="INCONCLUSIVE(NOT_REALIZED)", Q6="FAIL"))
        self.assertIn("재현 불가", br["8-3"]["action"])
        self.assertIn("엔진 구현으로 되돌림", br["8-4"]["action"])


# ------------------------------------------------------------------ R windows: Q1 / Q3 / t1-t4, t7, t8 -------------------------------------------------------------------
class TestR(TmpCase):
    def run_r(self, reqs, **kw):
        raw = build_r(self.tmp / "raw", reqs, **kw).finish()
        return A.Raw(raw)

    def test_q1_labels(self):
        cases = [(lambda i: 1.0, "OK_FOR_MARGIN", 110), (lambda i: 1.25, "MARGIN_TOO_SMALL", 110), (lambda i: 1.0 if i % 2 else 1.2, "UNRESOLVED", 110), (lambda i: 1.0, "INSUFFICIENT", 90)]
        for j, (rf, lab, n) in enumerate(cases):
            with self.subTest(lab=lab):
                d = self.tmp / f"c{j}"
                raw = A.Raw(build_r(d, rs_reqs(n, rf)).finish())
                r = A.q1_q3_q4(raw, B=B_TEST)
                self.assertEqual(r["Q1"]["label"], lab, r["Q1"])
                self.assertEqual(r["Q1"]["units"], n)
                if lab == "INSUFFICIENT":                  # PREREG sec 5: unit counts only, no interval, no tail values
                    self.assertNotIn("ci95", r["Q1"])
                    self.assertNotIn("p95", r["Q1"]["descriptive"])
                    self.assertNotIn("estimate", r["Q1"])

    def test_rs_values_are_ratios(self):
        raw = self.run_r(rs_reqs(5, lambda i: 1.0 + 0.01 * i))
        r = A.q1_q3_q4(raw, B=50)
        got = sorted(round(x["r_k"], 9) for x in r["RS_rows"])
        self.assertEqual(got, [round(1.0 + 0.01 * i, 9) for i in range(5)])
        den = Fn(16384) - Fn(8192)
        self.assertAlmostEqual(r["RS_rows"][0]["r_sim"], (1.0 * den + C0) / den, places=9)
        self.assertEqual(r["RS_rows"][0]["o"], 8192)

    def test_t1_out_of_window_injection(self):
        good = rs_reqs(110, lambda i: 1.0)
        good = [dict(q, arr=q["arr"] + 1100.0) for q in good]
        bad = [{"name": f"z{i}", "arr": i * 5.0, "L": 16384, "out": 2, "park": {"after": 1, "dwell": 2, "kind": "parked", "r": 2.0}} for i in range(200)]
        w = RawW(self.tmp / "raw")
        b = w.boot("R_w31", "R")
        a = b.mark()
        recs = world(b, 31, bad + good, t0=T0 - 1100.0)
        w.cell(b, "w31", "window", recs, extra=window_extra(31), ev=(a[0], None), lg=(a[1], None), plan_cell={"k": 31})
        raw = A.Raw(w.finish())
        self.assertEqual(A.q1_q3_q4(raw, B=B_TEST)["Q1"]["label"], "OK_FOR_MARGIN")
        self.assertEqual(A.q1_q3_q4(raw, B=B_TEST, window_filter=False)["Q1"]["label"], "MARGIN_TOO_SMALL")

    def test_t2_yield_and_bundled_do_not_enter_q1(self):
        good = rs_reqs(110, lambda i: 1.0)
        ylds = [{"name": f"y{i}", "arr": 600.0 + i * 5, "L": 16384, "out": 2, "park": {"after": 1, "dwell": 2, "kind": "yield", "r": 3.0}} for i in range(150)]
        raw = self.run_r(good + ylds)
        r = A.q1_q3_q4(raw, B=B_TEST)
        self.assertEqual(r["Q1"]["label"], "OK_FOR_MARGIN")
        self.assertEqual(r["Q1"]["units"], 110)
        self.assertEqual(r["RB_RY"]["RY"]["n"], 150)

    def test_t3_duplicated_records_do_not_narrow(self):
        reqs = rs_reqs(110, lambda i: 1.0 + 0.002 * (i % 50))
        raw0 = A.Raw(build_r(self.tmp / "a", reqs).finish())
        w = build_r(self.tmp / "b", reqs)
        b = w.boots[0]
        rs = [ln for ln in b.ev if '"ev": "resume"' in ln][:1]
        idx = b.ev.index(rs[0])
        b.ev[idx + 1:idx + 1] = rs * 100
        b.evb += 100 * len(rs[0].encode())
        bw = list(w.cells[0])
        bw[6] = (bw[6][0], None)
        w.cells[0] = tuple(bw)
        raw1 = A.Raw(w.finish())
        r0, r1 = A.q1_q3_q4(raw0, B=B_TEST)["Q1"], A.q1_q3_q4(raw1, B=B_TEST)["Q1"]
        self.assertEqual(r0["units"], r1["units"])
        self.assertGreaterEqual(r1["ci95"][1] - r1["ci95"][0], r0["ci95"][1] - r0["ci95"][0])
        self.assertEqual(r1["values"], r0["values"])

    def test_t4_missing_pair_is_value_independent(self):
        reqs = rs_reqs(110, lambda i: 5.0 if i == 7 else 1.0)
        w = build_r(self.tmp / "raw", reqs)
        b = w.boots[0]
        # drop the iter_sync that closes the resume iteration of requests 3 and 4 (chosen by index, not by value)
        res = [json.loads(ln) for ln in b.ev if '"ev": "resume"' in ln]
        drop = {res[3]["iter"] + 1, res[4]["iter"] + 1}
        keep = [ln for ln in b.ev if not ('"ev": "iter_sync"' in ln and json.loads(ln)["iter"] in drop)]
        b.ev = keep
        b.evb = sum(len(x.encode()) for x in keep)
        raw = A.Raw(w.finish())
        r = A.q1_q3_q4(raw, B=B_TEST)
        self.assertEqual(r["per_cell"][0]["counts"]["rs_missing_pair"], 2)
        self.assertEqual(r["Q1"]["units"], 108)
        self.assertIn(5.0, [round(x["r_k"], 9) for x in r["RS_rows"]])     # the extreme value with its pair present stays
        src = ast.unparse(ast.parse(Path(A.__file__).read_text()))
        fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "dt")
        self.assertNotIn("r_k", ast.unparse(fn))

    def test_t7_chunk_tokens_none_recovered(self):
        reqs = rs_reqs(110, lambda i: 1.0, forced=True, ct_none=True)
        raw = self.run_r(reqs)
        r = A.q1_q3_q4(raw, B=B_TEST)
        self.assertEqual(r["Q1"]["units"], 110)
        self.assertEqual(r["Q1"]["descriptive"]["rs_by_n_path"], {"iter_comp_extend": 110})
        self.assertTrue(all(x["n"] == 8192 for x in r["RS_rows"]))
        r2 = A.q1_q3_q4(raw, B=B_TEST, recover=False)
        self.assertEqual(r2["Q1"]["units"], 0)
        self.assertEqual(r2["Q1"]["label"], "INSUFFICIENT")

    def test_t7b_recovery_chain_order(self):
        class Bt:
            sync = {11: {"chunk_rid": "x", "prefilled": 12288}}
        ev = {"rid": "x", "iter": 10, "prefilled": 8192, "chunk_tokens": None, "input_len": 20000}
        self.assertEqual(A.recover_n(Bt, ev, {"comp": [["x", 4096, 8192]]}), (4096, "iter_comp_extend"))
        self.assertEqual(A.recover_n(Bt, ev, {"comp": [["y", 1, 0]]}), (4096, "next_iter_sync_prefilled"))
        Bt.sync = {}
        self.assertEqual(A.recover_n(Bt, ev, None), (11808, "input_len_minus_prefilled"))

    def test_t8_kind_mapping(self):
        triv = [{"name": f"t{i}", "arr": 600.0 + i * 5, "L": 16384, "out": 2, "park": {"after": 1, "dwell": 2, "kind": "trivial", "r": 3.0}} for i in range(120)]
        forced = rs_reqs(105, lambda i: 1.0, forced=True)
        raw = self.run_r(forced + triv)
        r = A.q1_q3_q4(raw, B=B_TEST)
        self.assertEqual(r["Q1"]["units"], 105)
        self.assertEqual(r["Q1"]["label"], "OK_FOR_MARGIN")
        self.assertEqual(r["per_cell"][0]["counts"]["trivial"], 120)
        self.assertEqual(r["Q1"]["descriptive"]["rs_forced"], 105)

    def test_rs_short_chunk_and_offset_source(self):
        reqs = rs_reqs(4, lambda i: 1.0) + [{"name": "s0", "arr": 100.0, "L": 8192 + 1024, "out": 2, "park": {"after": 1, "dwell": 2, "kind": "parked", "r": 1.0}}]
        w = build_r(self.tmp / "raw", reqs)
        b = w.boots[0]
        i = next(j for j, ln in enumerate(b.ev) if '"ev": "resume"' in ln)
        e = json.loads(b.ev[i])
        e["prefilled"] = 1234                     # resume.prefilled disagrees with the iter_comp offset
        new = json.dumps(e, sort_keys=True) + "\n"
        b.evb += len(new.encode()) - len(b.ev[i].encode())
        b.ev[i] = new
        raw = A.Raw(w.finish())
        r = A.q1_q3_q4(raw, B=50)
        c = r["per_cell"][0]["counts"]
        self.assertEqual(c["rs_short_n"], 1)
        self.assertEqual(c["offset_differs_from_resume_prefilled"], 1)
        self.assertEqual(len(r["RS_rows"]), 4)
        self.assertTrue(all(x["o"] == 8192 for x in r["RS_rows"]))

    def test_q3_labels(self):
        for j, (rc, lab) in enumerate(((1.0, "OK_FOR_MARGIN"), (1.08, "MARGIN_TOO_SMALL"))):
            raw = A.Raw(build_r(self.tmp / f"q3{j}", rs_reqs(40, lambda i: 1.0), r_cn=rc).finish())
            r = A.q1_q3_q4(raw, B=200)
            cn = r["CN_R_units"]
            self.assertEqual(len(cn), 40)
            self.assertEqual(A.pooled_label(cn, A.C_Q3, A.MIN_CN, A.SEED_Q3, B=B_TEST)["label"], lab)
        self.assertEqual(A.pooled_label([[1.0]] * 29, A.C_Q3, A.MIN_CN, A.SEED_Q3, B=50)["label"], "INSUFFICIENT")

    def test_rs_distribution_file(self):
        raw = self.run_r(rs_reqs(12, lambda i: 1.0))
        r = A.q1_q3_q4(raw, B=50)
        d = A.rs_distribution(r["RS_rows"])
        self.assertEqual(d["N_R"], 12)
        self.assertTrue(all(len(u["r_sim"]) == 1 and u["r_sim"][0] > 1.0 for u in d["units"]))


# ------------------------------------------------------------------ Q6 (G-2) -----------------------------------------------------------------------------------------
def q6_reqs(n_long=60, n_dec=4):
    dec = [{"name": f"d{i}", "arr": 0.01 * i, "L": 2048, "out": 3000} for i in range(n_dec)]
    longs = [{"name": f"p{i}", "arr": 2.0 + i * 9.0, "L": 65536, "out": 3} for i in range(n_long)]
    return dec + longs


class TestQ6(TmpCase):
    def q6(self, mut=(), delta=A.DELTA_S, n_long=60):
        w = RawW(self.tmp / ("raw" + "".join(mut) + str(delta)))
        b = w.boot("R_w31", "R")
        a = b.mark()
        recs = world(b, 31, q6_reqs(n_long), mut=mut)
        w.cell(b, "w31", "window", recs, extra=window_extra(31), ev=(a[0], None), lg=(a[1], None), plan_cell={"k": 31})
        raw = A.Raw(w.finish())
        return A.q6(raw, delta=delta)

    def test_clean_pass(self):
        r = self.q6()
        self.assertEqual(r["label"], "PASS", json.dumps(r["fields"]))
        lj = r["log_join_time_consistency"]
        self.assertEqual(lj[0], lj[1])
        self.assertGreater(r["per_cell"][0]["undeterminable"]["n_running"], 0)

    def test_m1_stale_prefix(self):
        r = self.q6(mut=("m1",))
        self.assertEqual(r["fields"]["chunk_left"]["label"], "FAIL")
        self.assertEqual(r["label"], "FAIL")

    def test_m2_chunk_in_running_fails_at_registered_delta(self):
        r = self.q6(mut=("m2",))
        self.assertEqual(r["fields"]["n_running"]["label"], "FAIL")
        self.assertEqual(r["label"], "FAIL")

    def test_m3_join_ctx_missing(self):
        r = self.q6(mut=("m3",))
        self.assertEqual(r["fields"]["ctx"]["label"], "FAIL")

    def test_too_few_is_inconclusive(self):
        r = self.q6(n_long=3)
        self.assertEqual(r["fields"]["chunk_left"]["label"], "INCONCLUSIVE")
        self.assertEqual(r["label"], "INCONCLUSIVE")

    def test_delta_boundary_closed(self):
        """The undeterminable zone is closed: [a - delta, b + delta] (registered delta 69 ms)."""
        a, b, d = 100.0, 100.5, A.DELTA_S
        self.assertTrue(A.edge_in_zone([a - d], a, b))
        self.assertFalse(A.edge_in_zone([a - d - 1e-6], a, b))
        self.assertTrue(A.edge_in_zone([b + d], a, b))
        self.assertFalse(A.edge_in_zone([b + d + 1e-6], a, b))
        self.assertTrue(A.edge_in_zone([10.0, 100.2, 500.0], a, b))
        self.assertFalse(A.edge_in_zone([10.0, 500.0], a, b))

    def test_m2_survives_with_a_huge_delta(self):
        """B-2 reverse test: with delta -> infinity every iteration is undeterminable and the m2 defect is no longer FAIL (why delta is fixed before the data)."""
        r = self.q6(mut=("m2",), delta=1e6)
        self.assertNotEqual(r["fields"]["n_running"]["label"], "FAIL")


# ------------------------------------------------------------------ L cell (Q2) -----------------------------------------------------------------------------------------
def build_l(w, ratio=lambda L, i: 1.0, n_per=12, drop=()):
    b = w.boot("L", "L")
    a = b.mark()
    t, it, fc = T0, 0, 10
    recs = []
    for L in S.L_LENS:
        for i in range(n_per):
            rid = f"L.L{L}.i{i}"
            rr = ratio(L, i)
            for j in range(L // 8192):
                it += 1
                b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": 0})
                if (L, i, j) not in drop:
                    b.e({"ev": "iter_comp", "iter": it, "t": t, "forward_ct": fc, "comp": [[rid, 8192, 8192 * j]], "n_running": 0, "mixed_chunk": False})
                dt = rr * (Fn(8192 * (j + 1)) - Fn(8192 * j)) + C0
                b.l(pline(t + OFF + dt - 0.0005, fc + 2, 1, 8192))
                t += dt
                fc += 1
            for _ in range(3):
                it += 1
                b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": 1})
                t += 0.02
                fc += 1
            recs.append({"rid": rid, "kind": "long", "meta": {"L": L, "i": i, "settle_ok": True}, "input_len": L, "max_new": 64, "t_send_ns": 0, "chunks_ms": [], "error": None})
    it += 1
    b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": 0})
    w.cell(b, "L_all", "long", recs, ev=(a[0], None), lg=(a[1], None))


class TestQ2(TmpCase):
    def test_labels(self):
        w = RawW(self.tmp / "raw")
        build_l(w, ratio=lambda L, i: {32768: 1.0, 49152: 1.2, 65536: 1.09 + (0.04 if i % 2 else -0.04)}[L] + 0.001 * i)
        raw = A.Raw(w.finish())
        q2, cn_l = A.q2_q3l(raw)
        self.assertEqual(q2["per_length"][32768]["label"], "OK_FOR_MARGIN")
        self.assertEqual(q2["per_length"][49152]["label"], "MARGIN_TOO_SMALL")
        self.assertEqual(q2["per_length"][65536]["label"], "UNRESOLVED")
        self.assertEqual(q2["combined"], "MARGIN_TOO_SMALL")
        self.assertEqual(len(cn_l), 36)
        self.assertAlmostEqual(q2["per_length"][32768]["estimate_mean"], 1.0 + 0.001 * 5.5, places=6)

    def test_insufficient_and_discard(self):
        w = RawW(self.tmp / "raw")
        drop = {(32768, i, 1) for i in range(5)}
        build_l(w, drop=drop)
        raw = A.Raw(w.finish())
        q2, _ = A.q2_q3l(raw)
        self.assertEqual(q2["per_length"][32768]["label"], "INSUFFICIENT")
        self.assertEqual(len(q2["discarded"]), 5)
        self.assertEqual(q2["combined"], "UNRESOLVED")


# ------------------------------------------------------------------ M cells (Q11 / Q12) -------------------------------------------------------------------------------
def build_m_group(w, b, gid, nr, ctx, cs, f_of=lambda c, i: 0.6, mixed_realized=True, n_running_of=None, dup=0, t0=T0):
    a = b.mark()
    d = A0 + 0.0003 * nr + 1e-8 * nr * ctx
    t, it = t0, getattr(b, "_it", 0)
    fc = getattr(b, "_fc", 1000)
    decs = [{"rid": f"M1.{gid}.r0.D{i}", "kind": "decoder", "meta": {"group": gid, "round": 0}, "input_len": ctx, "max_new": 8192, "t_send_ns": (t0 - 5) * 1e9, "_ch": []}
            for i in range(nr)]
    probes = []
    for i, c in enumerate(cs):
        for _ in range(4):
            it += 1
            nrun = nr
            b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": nrun})
            t += d
            fc += 1
            for x in decs:
                x["_ch"].append(t + 0.002)
        it += 1
        rid = f"M1.{gid}.p{i}"
        c_eff = c if c < 8192 else 8192 - nr
        v = None if n_running_of is None else n_running_of(i)
        nrun = nr if v is None else v
        b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": nrun})
        b.e({"ev": "iter_comp", "iter": it, "t": t, "forward_ct": fc, "comp": [[rid, c_eff, 0]], "n_running": nrun, "mixed_chunk": True})
        f = f_of(c, i)
        dt = Fn(c_eff) + (d - A0) + f * A0
        b.l(pline(t + OFF + dt - 0.0005, fc + 2, 1, c_eff, nr))
        t += dt
        fc += 1
        if mixed_realized:
            for x in decs:
                x["_ch"].append(t + 0.002)
        probes.append({"rid": rid, "kind": "probe", "meta": {"group": gid, "round": 0, "c": c, "seq": i}, "input_len": c, "max_new": 1, "t_send_ns": (t - 0.01) * 1e9,
                       "chunks_ms": [[10.0, 1]], "error": None})
    for _ in range(4):
        it += 1
        b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": nr})
        t += d
        fc += 1
        for x in decs:
            x["_ch"].append(t + 0.002)
    it += 1
    b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": 0})
    b._it, b._fc = it, fc
    recs = []
    for x in decs:
        ch = x.pop("_ch")
        x["chunks_ms"] = [[(tt * 1e9 - x["t_send_ns"]) / 1e6, j + 1] for j, tt in enumerate(ch)]
        x["error"] = None
        recs.append(x)
    recs += probes + [dict(probes[0]) for _ in range(dup)]
    w.cell(b, gid, "m_group", recs, extra={"nr": nr, "ctx": ctx, "probes_planned": len(cs), "probes_sent": len(cs)}, ev=(a[0], None), lg=(a[1], None),
           plan_cell={"nr": nr, "ctx": ctx, "probes": cs})
    return t


def cs_list(n_per=6, cs=(128, 256, 320, 384, 448, 512, 1024, 2048, 8192)):
    out = [c for c in cs for _ in range(n_per)]
    random.Random(5).shuffle(out)
    return out


class TestQ11(TmpCase):
    def build(self, name, f_of, nrs=(1, 8, 16, 32, 56), ctxs=(2048,), n_per=4, **kw):
        w = RawW(self.tmp / name)
        b = w.boot("M1", "M1")
        t = T0
        for nr in nrs:
            for cx in ctxs:
                t = build_m_group(w, b, f"g_nr{nr}_ctx{cx}", nr, cx, cs_list(n_per), f_of=f_of, t0=t + 10, **kw)
        return w

    def test_precise(self):
        raw = A.Raw(self.build("p", lambda c, i: 0.6 + 0.01 * (i % 5)).finish())
        r = A.q11(raw, B=B_TEST)
        self.assertEqual(r["label"], "F_PRECISE")
        self.assertEqual(r["valid_probes"], 5 * 7 * 4)
        self.assertTrue(0.6 <= r["estimate_median"] <= 0.64)
        self.assertEqual(set(r["intervals"]), {"pooled_median", "pooled_mean", "median_nr1", "median_nr8", "median_nr16", "median_nr32", "median_nr56"})
        self.assertLessEqual(r["union"][0], min(v[0] for v in r["intervals"].values()))

    def test_imprecise_by_layer_heterogeneity(self):
        """J-1: the pooled median alone is narrow, one nr layer sits far away -> the union is wide -> F_IMPRECISE."""
        w = RawW(self.tmp / "i")
        b = w.boot("M1", "M1")
        t = T0
        for nr in (1, 8, 16, 32, 56):
            t = build_m_group(w, b, f"g_nr{nr}_ctx2048", nr, 2048, cs_list(4), f_of=(lambda c, i: 1.4) if nr == 56 else (lambda c, i: 0.6 + 0.01 * (i % 5)), t0=t + 10)
        r = A.q11(A.Raw(w.finish()), B=B_TEST)
        self.assertLess(r["intervals"]["pooled_median"][1] - r["intervals"]["pooled_median"][0], 0.2)
        self.assertEqual(r["label"], "F_IMPRECISE")

    def test_insufficient(self):
        raw = A.Raw(self.build("s", lambda c, i: 0.6, nrs=(1, 8), n_per=2).finish())
        r = A.q11(raw, B=50)
        self.assertEqual(r["label"], "INSUFFICIENT")
        self.assertNotIn("f_median_by_c_nr_ctx", r["descriptive"])          # f is not reported
        self.assertNotIn("estimate_median", r)

    def test_t9_duplicated_probe_refused(self):
        r0 = A.q11(A.Raw(self.build("a", lambda c, i: 0.6 + 0.05 * (i % 7)).finish()), B=B_TEST)
        r1 = A.q11(A.Raw(self.build("b", lambda c, i: 0.6 + 0.05 * (i % 7), dup=30).finish()), B=B_TEST)
        self.assertEqual(r0["valid_probes"], r1["valid_probes"])
        self.assertEqual(r0["union"], r1["union"])
        self.assertEqual(sum(t["dup_refused"] for t in r1["probe_table"]), 5 * 30)

    def test_t10_n_running_mismatch_excluded_value_free(self):
        r = A.q11(A.Raw(self.build("n", lambda c, i: 50.0 if i % 3 == 0 else 0.6, n_running_of=lambda i: 0 if i % 3 == 0 else None, n_per=6).finish()), B=200)
        for t in r["probe_table"]:
            self.assertGreater(t["excluded"].get("n_running != nr", 0), 0)
        self.assertLess(r["estimate_mean"], 1.0)
        r2 = A.q11(A.Raw(self.build("n2", lambda c, i: 0.6, n_running_of=lambda i: 0 if i % 3 == 0 else None, n_per=6).finish()), B=200)
        self.assertEqual(r["valid_probes"], r2["valid_probes"])

    def test_j2_not_realized_excluded(self):
        w = RawW(self.tmp / "j")
        b = w.boot("M1", "M1")
        t = build_m_group(w, b, "g_nr8_ctx2048", 8, 2048, cs_list(4), mixed_realized=False)
        t = build_m_group(w, b, "g_nr16_ctx2048", 16, 2048, cs_list(4), t0=t + 10)
        r = A.q11(A.Raw(w.finish()), B=50)
        self.assertEqual(r["unrealized_groups"], ["g_nr8_ctx2048"])
        rows = {x["cell"]: x for x in r["probe_table"]}
        self.assertFalse(rows["g_nr8_ctx2048"]["realized"])
        self.assertTrue(rows["g_nr16_ctx2048"]["realized"])
        self.assertEqual(r["valid_probes"], 7 * 4)


def build_q12(w, m1_ids, m0_ids, ref_ids, realized=True, m1_status="OK", ref_unstable=()):
    """Scene: 16 decoders + 30 probes; m1_ids / m0_ids / ref_ids: name -> token ids."""
    out = {}
    for bid in ("M1", "M0"):
        b = w.boot(bid, bid)
        if bid == "M1":
            b.status = m1_status
        a = b.mark()
        t, it, fc = T0, 0, 10
        dec = [f"D{i}" for i in range(16)]
        prb = [f"P{j}" for j in range(30)]
        ch = {n: [] for n in dec}
        for j, p in enumerate(prb):
            for _ in range(3):
                it += 1
                b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": 16})
                t += 0.02
                fc += 1
                for n in dec:
                    ch[n].append(t + 0.002)
            it += 1
            b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": 16})
            b.e({"ev": "iter_comp", "iter": it, "t": t, "forward_ct": fc, "comp": [[f"{bid}.q12.{p}", 512, 0]], "n_running": 16, "mixed_chunk": bid == "M1"})
            t += 0.05
            fc += 1
            if bid == "M0" or realized:
                for n in dec:
                    ch[n].append(t + 0.002)
        it += 1
        b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": fc, "n_running": 0})
        ids = m1_ids if bid == "M1" else m0_ids
        recs = [{"rid": f"{bid}.q12.{n}", "name": n, "kind": "decoder", "t_send_ns": (T0 - 1) * 1e9, "chunks_ms": [[(tt - T0 + 1) * 1e3, k + 1] for k, tt in enumerate(ch[n])],
                 "out_ids": ids[n], "error": None} for n in dec]
        recs += [{"rid": f"{bid}.q12.{p}", "name": p, "kind": "probe", "t_send_ns": T0 * 1e9, "chunks_ms": [[1.0, 1]], "out_ids": ids[p], "error": None} for p in prb]
        w.cell(b, "q12", "q12_scene", recs, ev=(a[0], None), lg=(a[1], None))
        out[bid] = b
        b._it, b._fc = it, fc
        if bid == "M1":
            build_m_group(w, b, "g_nr8_ctx2048", 8, 2048, [256] * 3, t0=t + 10)
    rr = []
    for p in range(3):
        for n, v in ref_ids.items():
            vv = list(v) if not (n in ref_unstable and p == 2) else list(v) + [9]
            rr.append({"rid": f"M0.ref{p}.{n}", "name": n, "kind": "ref_solo", "out_ids": vv, "error": None})
    w.cell(out["M0"], "ref_solo", "ref_solo", rr)


def names46():
    return [f"D{i}" for i in range(16)] + [f"P{j}" for j in range(30)]


class TestQ12(TmpCase):
    def run12(self, name, m1_bad=(), m0_bad=(), **kw):
        ref = {n: [1, 2, 3] for n in names46()}
        m1 = {n: ([1, 9, 3] if n in m1_bad else [1, 2, 3]) for n in names46()}
        m0 = {n: ([1, 9, 3] if n in m0_bad else [1, 2, 3]) for n in names46()}
        w = RawW(self.tmp / name)
        build_q12(w, m1, m0, ref, **kw)
        return A.q12(A.Raw(w.finish()), B=B_TEST)

    def test_pass_zero(self):
        r = self.run12("a")
        self.assertEqual(r["label"], "PASS")
        self.assertEqual(r["D_M1"], 0)

    def test_mixed_worse(self):
        r = self.run12("b", m1_bad=names46()[:20])
        self.assertEqual(r["label"], "MIXED_WORSE")
        self.assertEqual(r["first_divergence_positions"], [1] * 20)

    def test_pass_by_interval(self):
        r = self.run12("c", m1_bad=names46()[:3], m0_bad=names46()[:20])
        self.assertEqual(r["label"], "PASS")
        self.assertGreater(r["D_M1"], 0)

    def test_unresolved(self):
        r = self.run12("d", m1_bad=names46()[:3], m0_bad=names46()[2:4])
        self.assertEqual(r["label"], "UNRESOLVED")

    def test_fail_on_m1_boot_failure(self):
        r = self.run12("e", m1_status="DEAD")
        self.assertEqual(r["label"], "FAIL")

    def test_not_realized(self):
        r = self.run12("f", realized=False)
        self.assertEqual(r["label"], "INCONCLUSIVE(NOT_REALIZED)")

    def test_unstable_ref_excluded(self):
        r = self.run12("g", ref_unstable=("P3", "P4"))
        self.assertEqual(r["ref_unstable_excluded"], ["P3", "P4"])
        self.assertEqual(r["n_requests"], 44)


# ------------------------------------------------------------------ closed cells (Q7 / Q8 / selection) ---------------------------------------------------------------------
def c1a_trial(b, tid, phase, ok_sig=True, L_off=16384, out_L=(5, 6, 7), out_S2=(8, 9), lp=(-0.1, -0.2, -0.3), t=None, late=False, problems=()):
    e0, l0 = b.mark()
    t = t if t is not None else T0 + 100 * (len(b.ev) + 1)
    it = getattr(b, "_it", 0) + 1
    Lr, Sr = f"C1.{tid}.L", f"C1.{tid}.S2"
    recs = [{"rid": Lr, "name": "L", "kind": "closed", "meta": {"trial": tid, "phase": phase, "delay_s": 0.0}, "input_len": 32768, "max_new": 64, "slo": None,
             "n_tokens": 64, "finish": "length", "error": None, "out_ids": list(out_L), "lp": list(lp)}]
    if phase.startswith("test"):
        recs.append({"rid": Sr, "name": "S2", "kind": "closed", "meta": {"trial": tid, "phase": phase, "delay_s": 1.2}, "input_len": 2048, "max_new": 16,
                     "slo": (-50.0 if late else 3.0) + Fn(2048) + C0 + 1.0, "n_tokens": 16, "finish": "length", "error": None, "out_ids": list(out_S2), "lp": [-0.5, -0.6]})
        b.e({"ev": "iter_sync", "iter": it, "t": t - OFF + 2.0, "t_sync": t - OFF + 2.0, "forward_ct": 5, "n_running": 0})
        if ok_sig:
            b.e({"ev": "iter_comp", "iter": it, "t": t - OFF + 2.0, "forward_ct": 5, "comp": [[Sr, 2048, 0], [Lr, 6144, L_off]], "n_running": 0, "mixed_chunk": False})
            b.e({"ev": "resume", "iter": it, "t": t - OFF + 2.0, "wall": t + 2.0, "rid": Lr, "kind": "parked", "forced": False, "position": 1, "prefilled": L_off, "c": {"max_parked": 1}})
        else:
            b.e({"ev": "iter_comp", "iter": it, "t": t - OFF + 2.0, "forward_ct": 5, "comp": [[Lr, 8192, L_off]], "n_running": 0, "mixed_chunk": False})
    elif phase == "refS2":
        recs = [{"rid": Sr, "name": "S2", "kind": "closed", "meta": {"trial": tid, "phase": phase, "delay_s": 0.0}, "input_len": 2048, "max_new": 16, "slo": None,
                 "n_tokens": 16, "finish": "length", "error": None, "out_ids": list(out_S2), "lp": [-0.5, -0.6]}]
    b._it = it
    e1, l1 = b.mark()
    return {"tid": tid, "phase": phase, "problems": list(problems), "t0": t, "events_bytes0": e0, "events_bytes1": e1, "log_bytes0": l0, "log_bytes1": l1}, recs


def build_c1a(w, plan, bid="C1"):
    """plan: list of (tid, phase, kwargs)."""
    b = w.boot(bid, bid)
    trials, recs = [], []
    for tid, phase, kw in plan:
        tr, rs = c1a_trial(b, tid, phase, **kw)
        trials.append(tr)
        recs += rs
    w.cell(b, "c1a", "closed", recs, trials=trials)
    return b


def std_c1a(v_valid=(0, 3, 3), over=None):
    """REF x3 each, then per variant v: 5 TEST trials of which v_valid[v] have the signature."""
    p = [(f"c1a-refL{i}", "refL", {}) for i in range(3)] + [(f"c1a-refS2{i}", "refS2", {}) for i in range(3)]
    for v in range(3):
        for i in range(5):
            kw = dict(ok_sig=i < v_valid[v])
            kw.update((over or {}).get((v, i), {}))
            p.append((f"c1a-test-v{v}-{i}", f"test_v{v}", kw))
    return p


class TestSelection(TmpCase):
    def test_selection_ast_does_not_read_outputs(self):
        tree = ast.parse(Path(A.__file__).read_text())
        fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for name in ("select_variants", "c1a_signature", "timing_view"):
            src = ast.unparse(fns[name])
            for bad in ("out_ids", "'lp'", '"lp"', ".lp"):
                self.assertNotIn(bad, src, f"{name} references {bad}")
        self.assertNotIn("out_ids", A.ALLOWED_REQ_FIELDS)
        self.assertNotIn("lp", A.ALLOWED_REQ_FIELDS)

    def test_selection_field_poison(self):
        class Poison(dict):
            def __getitem__(self, k):
                if k in ("out_ids", "lp"):
                    raise AssertionError("selection read an output field")
                return dict.__getitem__(self, k)

            def get(self, k, d=None):
                if k in ("out_ids", "lp"):
                    raise AssertionError("selection read an output field")
                return dict.get(self, k, d)
        w = RawW(self.tmp / "raw")
        build_c1a(w, std_c1a())
        raw = A.Raw(w.finish())
        tr = A.closed_trials(raw, "C1", "c1a")
        for t in tr:
            t["requests"] = [Poison(r) for r in t["requests"]]
        sel = A.select_variants(A.timing_view(tr), [], "C1", raw.cfg)
        self.assertEqual(sel["c1a"]["variant"], 1)

    def test_selection_is_unchanged_by_outputs(self):
        w1, w2 = RawW(self.tmp / "a"), RawW(self.tmp / "b")
        build_c1a(w1, std_c1a())
        build_c1a(w2, std_c1a(over={(1, 0): {"out_L": (9, 9, 9)}, (2, 1): {"out_S2": (1, 1)}}))
        s = []
        for w in (w1, w2):
            raw = A.Raw(w.finish())
            tr = A.closed_trials(raw, "C1", "c1a")
            s.append(A.select_variants(A.timing_view(tr), [], "C1", raw.cfg))
        self.assertEqual(s[0], s[1])

    def test_selection_file_sha_guard(self):
        p = self.tmp / "selection.json"
        sha = A.write_selection({"c1a": None}, p)
        self.assertEqual(A.load_selection(p, sha), {"c1a": None})
        p.write_text(p.read_text().replace("null", '{"variant": 0}'))
        with self.assertRaises(RuntimeError):
            A.load_selection(p, sha)


class TestQ8(TmpCase):
    def q8(self, name, plan):
        w = RawW(self.tmp / name)
        build_c1a(w, plan)
        raw = A.Raw(w.finish())
        tr = A.closed_trials(raw, "C1", "c1a")
        sel = A.select_variants(A.timing_view(tr), [], "C1", raw.cfg)
        return A.q8(tr, "C1", sel), sel

    def test_pass_first_realized_variant(self):
        r, sel = self.q8("a", std_c1a(v_valid=(2, 3, 4)))
        self.assertEqual(r["label"], "PASS")
        self.assertEqual(sel["c1a"]["variant"], 1)
        self.assertEqual(sel["c1a"]["L_offset"], 16384)

    def test_fail_in_non_selected_variant(self):
        r, sel = self.q8("b", std_c1a(v_valid=(0, 3, 3), over={(2, i): {"out_L": (5, 6, 0)} for i in range(3)}))
        self.assertEqual(sel["c1a"]["variant"], 1)
        self.assertEqual(r["label"], "FAIL")
        self.assertEqual({(f["variant"], f["what"][:3]) for f in r["fail_evidence"]}, {(2, "(b)")})

    def test_fail_logprob_only_within_signature(self):
        r, _ = self.q8("c", std_c1a(v_valid=(0, 3, 0), over={(1, 2): {"lp": (-0.1, -0.2, -0.31)}}))
        self.assertEqual(r["label"], "FAIL")
        self.assertIn("(a)", r["fail_evidence"][0]["what"])

    def test_not_realized(self):
        r, _ = self.q8("d", std_c1a(v_valid=(2, 2, 1)))
        self.assertEqual(r["label"], "INCONCLUSIVE(NOT_REALIZED)")

    def test_late_s2_is_not_valid(self):
        r, sel = self.q8("e", std_c1a(v_valid=(3, 3, 0), over={(0, i): {"late": True} for i in range(5)}))
        self.assertEqual(sel["c1a"]["variant"], 1)
        self.assertIn("S2 late", " ".join(sel["c1a_table"][0]["not_valid"]))

    def test_baseline_unstable(self):
        p = std_c1a()
        p[1] = ("c1a-refL1", "refL", {"out_L": (5, 6, 8)})
        r, _ = self.q8("f", p)
        self.assertEqual(r["label"], "INCONCLUSIVE(BASELINE_UNSTABLE)")

    def test_different_offsets_are_separate_signatures(self):
        p = std_c1a(v_valid=(0, 4, 0), over={(1, 0): {"L_off": 8192}, (1, 1): {"L_off": 8192}})
        r, sel = self.q8("g", p)
        self.assertIsNone(sel["c1a"])                       # 2 + 2: no signature reaches 3 in variant 1
        self.assertEqual(r["label"], "INCONCLUSIVE(NOT_REALIZED)")


def c1b_trial(b, tid, phase, parks=1, refuse=1, complete=True, max_parked=1, t=None):
    e0, l0 = b.mark()
    t = t if t is not None else T0 + 1000 + 50 * len(b.ev)
    it = getattr(b, "_it", 0)
    for j in range(parks):
        it += 1
        b.e({"ev": "park", "iter": it, "t": t - OFF + 1.0, "wall": t + 1.0, "rid": f"C1.{tid}.L", "reason": "urgent", "c": {"max_parked": max_parked}})
    for j in range(refuse):
        it += 1
        b.e({"ev": "refuse", "iter": it, "t": t - OFF + 2.8, "wall": t + 2.8, "rid": f"C1.{tid}.S1", "why": "max_parked", "c": {"max_parked": max_parked}})
    b._it = it
    e1, l1 = b.mark()
    recs = [{"rid": f"C1.{tid}.{n}", "name": n, "meta": {"trial": tid, "phase": phase}, "max_new": m, "n_tokens": m if (complete or n != "S2") else 0, "error": None,
             "finish": "length"} for n, m in (("L", 64), ("S1", 1), ("S2", 1))]
    return {"tid": tid, "phase": phase, "problems": [], "t0": t, "events_bytes0": e0, "events_bytes1": e1, "log_bytes0": l0, "log_bytes1": l1}, recs


class TestQ7(TmpCase):
    def c1b(self, name, spec):
        w = RawW(self.tmp / name)
        b = w.boot("C1", "C1")
        trials, recs = [], []
        for v, rows in enumerate(spec):
            for i, kw in enumerate(rows):
                tr, rs = c1b_trial(b, f"c1b-v{v}-{i}", f"k1_v{v}", **kw)
                trials.append(tr)
                recs += rs
        w.cell(b, "c1b", "closed", recs, trials=trials)
        raw = A.Raw(w.finish())
        tr = A.closed_trials(raw, "C1", "c1b")
        sel = A.select_variants([], A.timing_view(tr), "C1", raw.cfg)
        return A.q7_c1b(sel, True), sel

    def test_c1b_pass_on_first_realized(self):
        r, sel = self.c1b("a", [[{"refuse": 0}] * 3, [{}, {}, {"refuse": 0}], [{}] * 3, [{}] * 3])
        self.assertEqual(sel["c1b"]["variant"], 1)
        self.assertEqual(r["label"], "PASS")
        self.assertAlmostEqual(r["table"][1]["trials"][0]["t3_s_after_t0"], 2.8, places=6)

    def test_c1b_violation_anywhere_fails(self):
        r, sel = self.c1b("b", [[{}] * 3, [{}] * 3, [{"parks": 2}, {}, {}], [{}] * 3])
        self.assertEqual(sel["c1b"]["variant"], 0)
        self.assertEqual(r["label"], "FAIL")
        r, _ = self.c1b("c", [[{}] * 3, [{}] * 3, [{}] * 3, [{"complete": False}, {}, {}]])
        self.assertEqual(r["label"], "FAIL")
        r, _ = self.c1b("d", [[{"max_parked": 2}, {}, {}]] + [[{}] * 3] * 3)
        self.assertEqual(r["label"], "FAIL")

    def test_c1b_not_realized(self):
        r, sel = self.c1b("e", [[{"refuse": 0}] * 3, [{"refuse": 0}, {}, {"refuse": 0}], [{"refuse": 0}] * 3, [{"refuse": 0}] * 3])
        self.assertIsNone(sel["c1b"])
        self.assertEqual(r["label"], "INCONCLUSIVE(NOT_REALIZED)")

    def gate_cell(self, name, bid, arm, spec, sync=True):
        """spec per trial: list of iterations (gate, chunk_rid, can_pause, parked_rid, refused, park, line_new_seq or None)."""
        w = RawW(self.tmp / name)
        b = w.boot(bid, bid)
        trials, recs = [], []
        for i, its in enumerate(spec):
            e0, l0 = b.mark()
            t = T0 + 500 * (i + 1)
            it0 = getattr(b, "_it", 0)
            for j, (gate, ch, cp, pr, refused, park, ln) in enumerate(its):
                it = it0 + j + 1
                if sync:
                    b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": 1})
                b.e({"ev": "cost", "iter": it, "t": t, "gate": gate, "chunk_rid": ch, "can_pause": cp, "parked_rid": pr, "decode_park_refused": refused, "use": "cost"})
                if park:
                    b.e({"ev": "park", "iter": it, "t": t, "wall": t + OFF, "rid": ch, "reason": "decode", "c": {"max_parked": 1}})
                if ln is not None:
                    b.l(pline(t + OFF + 0.004, 7, ln, 1024))
                t += 0.02
            it = it0 + len(its) + 1
            b.e({"ev": "cost" if not sync else "iter_sync", "iter": it, "t": t, "t_sync": t, "gate": False, "use": "cost"})
            b._it = it
            e1, l1 = b.mark()
            trials.append({"tid": f"{arm}-{i}", "phase": "flood", "problems": [], "t0": T0 + 500 * (i + 1), "events_bytes0": e0, "events_bytes1": e1, "log_bytes0": l0, "log_bytes1": l1})
        prog = "c1c" if bid == "C1" else "c2a"
        w.cell(b, prog, "closed", recs, trials=trials)
        raw = A.Raw(w.finish())
        return A.q7_gate(A.closed_trials(raw, bid, prog), arm)

    def test_fn_gate(self):
        ok = [[(True, None, False, None, False, False, None), (True, "x", False, None, False, False, 1), (False, None, False, None, False, False, 3)]]
        self.assertEqual(self.gate_cell("f1", "C2", "FN", ok, sync=False)["label"], "PASS")
        bad = [[(True, None, False, None, False, False, 2)]]
        self.assertEqual(self.gate_cell("f2", "C2", "FN", bad, sync=False)["label"], "FAIL")
        bad2 = [[(True, "x", False, None, False, False, 2)]]
        self.assertEqual(self.gate_cell("f3", "C2", "FN", bad2, sync=False)["label"], "FAIL")
        ne = [[(False, None, False, None, False, False, 2)]]
        self.assertEqual(self.gate_cell("f4", "C2", "FN", ne, sync=False)["label"], "INCONCLUSIVE(NOT_ENGAGED)")

    def test_fp1_gate(self):
        ok = [[(True, "x", True, None, False, True, None), (True, "y", False, "x", True, False, 1), (True, None, False, "x", False, False, None)]]
        self.assertEqual(self.gate_cell("p1", "C1", "FP1", ok)["label"], "PASS")
        nopark = [[(True, "x", True, None, False, False, None)]]
        self.assertEqual(self.gate_cell("p2", "C1", "FP1", nopark)["label"], "FAIL")
        norefuse = [[(True, "y", False, "x", False, False, None)]]
        self.assertEqual(self.gate_cell("p3", "C1", "FP1", norefuse)["label"], "FAIL")
        admitted = [[(True, "x", True, None, False, True, 1)]]
        self.assertEqual(self.gate_cell("p4", "C1", "FP1", admitted)["label"], "FAIL")

    def c34(self, name, diff=None, sigdiff=False, empty_prog=None):
        w = RawW(self.tmp / name)
        for bid in ("C3", "C4"):
            b = w.boot(bid, bid)
            for prog in ("c1a", "c1b", "c1c"):
                trials, recs = [], []
                if prog != empty_prog:
                    for i in range(3):
                        e0, l0 = b.mark()
                        t = T0 + 100 * i
                        b.l(pline(t + OFF, 5, 1, 8192))
                        b.l(pline(t + OFF + 1, 6, 1, 8192 if not (sigdiff and bid == "C4") else 4096))
                        b.e({"ev": "park", "iter": 1, "t": t, "wall": t + OFF, "reason": "urgent" if not (diff == "reason" and bid == "C4" and i == 1) else "decode"})
                        b.e({"ev": "resume", "iter": 2, "t": t, "wall": t + OFF, "kind": "parked", "position": 0, "prefilled": 8192})
                        e1, l1 = b.mark()
                        tid = f"{prog}-{i}"
                        trials.append({"tid": tid, "phase": "x", "problems": [], "t0": t, "events_bytes0": e0, "events_bytes1": e1, "log_bytes0": l0, "log_bytes1": l1})
                        ids = [1, 2] if not (diff == "ids" and bid == "C4" and prog == "c1a" and i == 2) else [1, 3]
                        recs.append({"rid": f"{bid}.{tid}.L", "name": "L", "meta": {"trial": tid}, "out_ids": ids if prog == "c1a" else None, "lp": [0.1, 0.2] if prog == "c1a" else None})
                w.cell(b, prog, "closed", recs, trials=trials)
        return A.q7_c3c4(A.Raw(w.finish()))

    def test_c3_c4(self):
        self.assertEqual(self.c34("a")["label"], "PASS")
        self.assertEqual(self.c34("b", diff="ids")["label"], "FAIL")
        self.assertEqual(self.c34("c", diff="reason")["label"], "FAIL")
        r = self.c34("d", sigdiff=True)
        self.assertEqual(r["label"], "INCONCLUSIVE")
        self.assertEqual(r["c1a"]["pairs"], 0)
        self.assertEqual(self.c34("e", empty_prog="c1c")["c1c"]["label"], "INCONCLUSIVE")


# ------------------------------------------------------------------ Q9 / end to end ---------------------------------------------------------------------------------
class TestQ9(TmpCase):
    def test_pass_and_failures(self):
        w = RawW(self.tmp / "a")
        build_r(self.tmp / "a", rs_reqs(3)).finish()
        self.assertEqual(A.q9(A.Raw(self.tmp / "a"))["label"], "PASS")
        w = build_r(self.tmp / "b", rs_reqs(3))
        w.boots[0].leak = 2
        self.assertEqual(A.q9(A.Raw(w.finish()))["label"], "FAIL")
        w = build_r(self.tmp / "c", rs_reqs(3))
        w.finish()
        old = w.raw / "boots" / "R_w31.r0"            # an isolated earlier boot run carried from an origin Job
        old.mkdir(parents=True)
        (old / "result.json").write_text(json.dumps({"id": "R_w31", "status": "BOOT_FAIL", "reason": "server died", "cells": []}))
        r = A.q9(A.Raw(w.raw))
        self.assertEqual(r["label"], "FAIL")
        self.assertEqual(r["failed"][0]["dir"], "R_w31.r0")

    def test_origin_run_done_counts(self):
        w = build_r(self.tmp / "d", rs_reqs(3))
        w.finish()
        o = w.raw / "origin_jobs" / "jobA"
        o.mkdir(parents=True)
        (o / "RUN_DONE.json").write_text(json.dumps({"boot_runs_all": [{"dir": "M1.r1", "id": "M1", "status": "DEAD", "reason": "x", "cells": []}]}))
        r = A.q9(A.Raw(w.raw))
        self.assertEqual(r["label"], "FAIL")
        self.assertIn("M1.r1", [f["dir"] for f in r["failed"]])

    def test_cost_events_against_echo(self):
        w = RawW(self.tmp / "e")
        b = w.boot("M1", "M1")
        b.e({"ev": "cost", "iter": 3, "t": T0, "use": "cost"})
        w.cell(b, "q12", "q12_scene", [])
        r = A.q9(A.Raw(w.finish()))
        self.assertEqual(r["label"], "FAIL")
        self.assertIn("cost events without a cost block", " ".join(r["failed"][0]["why"]))


class TestEndToEnd(TmpCase):
    def test_full_analyze(self):
        w = RawW(self.tmp / "raw")
        b = w.boot("R_w31", "R")
        a = b.mark()
        recs = world(b, 31, rs_reqs(105, lambda i: 1.0))
        w.cell(b, "w31", "window", recs, extra=window_extra(31), ev=(a[0], None), lg=(a[1], None), plan_cell={"k": 31})
        build_c1a(w, std_c1a())
        build_l(w)
        raw = w.finish()
        out = self.tmp / "out"
        res = A.analyze(raw, out, B=200)
        self.assertTrue(res["first_line"].startswith(A.FIRST_LINE))
        self.assertTrue((out / "selection.json").exists() and (out / "rs_distribution.json").exists() and (out / "CG_RESULT.json").exists())
        self.assertEqual(res["Q10"]["label"], "PENDING")
        self.assertEqual(res["Q8"]["label"], "PASS")
        self.assertIn("8-4", res["branch_sec8"])
        self.assertIn("R_Q10", res["caveats"])
        self.assertEqual(len(res["caveats"]["R_Q10"]), 5)
        self.assertTrue(all(len(v) <= 5 for v in res["caveats"].values()))
        self.assertTrue(res["not_measured"])
        js = json.loads((out / "CG_RESULT.json").read_text())
        self.assertEqual(list(js)[0], "first_line")
        rs = json.loads((out / "rs_distribution.json").read_text())
        self.assertEqual(rs["N_R"], 105)
        # Q10 merge guard: a result from another input is refused
        bad = self.tmp / "q10.json"
        bad.write_text(json.dumps({"label": "UNRESOLVED", "input_sha256": "0" * 64}))
        with self.assertRaises(RuntimeError):
            A.analyze(raw, out, q10_path=bad, B=50)
        good = self.tmp / "q10g.json"
        good.write_text(json.dumps({"label": "UNRESOLVED", "input_sha256": res["rs_distribution_sha256"]}))
        res2 = A.analyze(raw, out, q10_path=good, B=50)
        self.assertIn("FN − N3", res2["branch_sec8"]["8-1"])

    def test_no_arm_comparison_or_serving_label(self):
        src = Path(A.__file__).read_text()
        for bad in ("서빙 이득이 있다", "FP1 wins", "FP1이 낫다"):
            self.assertNotIn(bad, src)


# ------------------------------------------------------------------ Q10 replay -------------------------------------------------------------------------------------------
class TestQ10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(PSIM))
        sys.path.insert(0, os.environ.get("CG_Q10_DIR", str(PSIM)))
        import cg_q10_replay as Q  # noqa: E402
        cls.Q = Q

    def test_labels(self):
        L = self.Q.label
        self.assertEqual(L(0.01, 1.0, 120), "FP1_ABOVE")
        self.assertEqual(L(0.0, 1.0, 120), "UNRESOLVED")
        self.assertEqual(L(-1.0, -0.01, 120), "FP1_BELOW")
        self.assertEqual(L(-1.0, 0.0, 120), "UNRESOLVED")
        self.assertEqual(L(0.5, 1.0, 99), "INSUFFICIENT")
        self.assertEqual((self.Q.SEED, self.Q.REPS, self.Q.MIN_NR, self.Q.ARM_P, self.Q.ARM_N), (20261218, 1000, 100, "K1", "FN kpark"))
        self.assertEqual(len(self.Q.WINDOWS), 16)

    def test_parity_and_injection_restored(self):
        Q = self.Q
        import kpark_sim as KP
        import cost_rule_sim as CRS
        import ps_run as R
        import posthoc_engine_retune as PR
        w = PR.TUNE[0]
        sp, kp, sd, bias, s7 = KP.ARMS["K1"]
        outs, eng, _ = KP.sim(sp, R.window(PR.COND["rate"], w, 32), kp, sd, f"tune:{w}", bias, s7=s7)
        base = CRS.score(outs)["ok"]
        self.assertEqual(Q.run_arm("K1", w)["ok"], base)
        one = Q.run_arm("K1", w, lambda: 1.0)
        self.assertEqual(one["ok"], base)
        self.assertGreater(one["applied"]["parked"], 0)
        self.assertEqual(one["applied"]["parked"] + one["applied"]["yield"], one["resumes"]["resume_parked"] + one["resumes"]["resume_yield"])
        self.assertIs(KP.KEngine, Q._ORIG_KENGINE)
        self.assertLess(Q.run_arm("K1", w, lambda: 3.0)["ok"], base)
        fn = Q.run_arm("FN kpark", w, lambda: 3.0)
        self.assertEqual(fn["applied"], {"parked": 0, "yield": 0, "trivial_unmultiplied": 0})

    def test_insufficient_runs_no_replay(self):
        d = Path(tempfile.mkdtemp())
        try:
            p = d / "rs.json"
            p.write_text(json.dumps({"units": [{"unit": f"u{i}", "r_sim": [1.0]} for i in range(99)]}))
            r = self.Q.run(p, reps=3)
            self.assertEqual(r["label"], "INSUFFICIENT")
            self.assertNotIn("ci95", r)
        finally:
            shutil.rmtree(d)

    def test_small_run(self):
        d = Path(tempfile.mkdtemp())
        try:
            p = d / "rs.json"
            p.write_text(json.dumps({"units": [{"unit": f"u{i}", "r_sim": [1.0 + 0.001 * i]} for i in range(100)]}))
            r = self.Q.run(p, reps=2, windows=tuple(self.Q.WINDOWS[:2]))
            self.assertIn(r["label"], ("FP1_ABOVE", "FP1_BELOW", "UNRESOLVED"))
            self.assertEqual(len(r["ci95"]), 2)
            self.assertEqual(r["input_sha256"], __import__("hashlib").sha256(p.read_text().encode()).hexdigest())
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
