"""CPU tests of the Q7 redesign analyzer results/preempt_engine/q7r_analyze.py (PREREG_Q7_REDESIGN DRAFT rev0.3 / sealed rev1, sec 4 / 5).  No GPU data: a synthetic raw dir in the cg_runner layout is
written with the G5 analyzer tests' writer (test_cg_analyze.RawW / BootW), cell type closed_fl, one FL request record per trial (send time) and per-iteration cost / park / iter_sync events.
Covers: realization per program (FP1 / FN identity, FL send time), R5 determinability, the PREREG sec 4 mutation cases (a) (b) (c) -- each passes unmutated and fails mutated --, the R1-R3
combination (FAIL in an unrealized variant, PASS only from the first realized variant), descriptive hold_new, R4 with a G5 result file, caveats verbatim, an end-to-end analyze().
PYTHONDONTWRITEBYTECODE=1.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
sys.path.insert(0, str(ENG / "tests"))
import q7r_spec as Q  # noqa: E402
import q7r_analyze as QA  # noqa: E402
import test_cg_analyze as T  # noqa: E402  (writer helpers only; its test classes stay in its own module)

S = Q.S
A = QA.A
CFG = S.load_config()
OFF, T0 = T.OFF, T.T0


def it_row(gate=True, ch=None, cp=False, pr=None, B=None, park=False, line=None, park_rid=None, park_reason="decode"):
    return {"gate": gate, "ch": ch, "cp": cp, "pr": pr, "B": B, "park": park, "line": line, "park_rid": park_rid, "park_reason": park_reason}


def build(root, bid, trials_spec, sync=None, send_lead=0.5, closing=True, problems=None):
    """trials_spec: {tid: [it_row ...]} (ch = "FL" means the trial's FL rid).  Iterations of a trial start at t_base and are 0.02 s apart; FL is sent send_lead s before t_base
    (negative = after).  closing: an event of the iteration after the last (gives the last row its t_next)."""
    sync = (bid == "C1") if sync is None else sync
    prog = Q.PROGRAM[bid]
    w = T.RawW(Path(root))
    b = w.boot(bid, bid)
    trials, recs = [], []
    it = 0
    for n, (tid, rows) in enumerate(trials_spec.items()):
        e0, l0 = b.mark()
        tb = T0 + 500 * (n + 1)
        fl_rid = f"{bid}.{tid}.FL"
        recs.append({"rid": fl_rid, "name": "FL", "kind": "closed", "meta": {"trial": tid}, "t_send_ns": int((tb - send_lead - T0) * 1e9 + T0 * 1e9), "chunks_ms": [[1.0, 1]]})
        t = tb
        for r in rows:
            it += 1
            ch = fl_rid if r["ch"] == "FL" else r["ch"]
            if sync:
                b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t, "forward_ct": 1})
            b.e({"ev": "cost", "iter": it, "t": t, "gate": r["gate"], "chunk_rid": ch, "can_pause": r["cp"], "parked_rid": r["pr"], "decode_park_refused": False, "use": "cost",
                 "B": r["B"], "chunk_left": None})
            if r["park"]:
                b.e({"ev": "park", "iter": it, "t": t, "wall": t + OFF, "rid": ch if r.get("park_rid") is None else r["park_rid"], "reason": r.get("park_reason", "decode"), "c": {"max_parked": 1}})
            if r["line"] is not None:
                b.l(T.pline(t + OFF + 0.004, 7, r["line"], 1024))
            t += 0.02
        if closing:
            it += 1
            b.e({"ev": "iter_sync" if sync else "cost", "iter": it, "t": t, "t_sync": t, "gate": False, "use": "cost"})
        e1, l1 = b.mark()
        trials.append({"tid": tid, "phase": "fl", "problems": list((problems or {}).get(tid, [])), "t0": tb, "events_bytes0": e0, "events_bytes1": e1, "log_bytes0": l0, "log_bytes1": l1})
    w.cell(b, prog, "closed_fl", recs, trials=trials, plan_cell={"program": prog})
    return A.Raw(w.finish())


def FLF(v):
    return S.F(CFG, Q.FL_VARIANTS[v][1])


def fp1_ok():
    return [it_row(True, "FL", True, None, 1.0, park=True), it_row(False, None, False, "FL")]


def fn_ok(v=0):
    return [it_row(True, None, False, None, FLF(v)), it_row(True, None, False, None, FLF(v)), it_row(False, None, False, None, FLF(v), line=1)]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.n = 0

    def run_prog(self, bid, spec, **kw):
        self.n += 1
        raw = build(self.tmp / f"r{self.n}", bid, spec, **kw)
        return QA.program_result(raw, bid, CFG)


def tids(prog, v, k=3):
    return [Q.trial_id(prog, v, i) for i in range(k)]


class TestRealization(Base):
    def test_fp1_clean_pass_and_mutation_c_park_removed_fails(self):
        spec = {t: fp1_ok() for t in tids("c1c_fl", 0)}
        r = self.run_prog("C1", spec)
        self.assertEqual((r["label"], r["selected_variant"]), ("PASS", 0), r["why"])
        mut = {t: fp1_ok() for t in tids("c1c_fl", 0)}
        mut[tids("c1c_fl", 0)[1]] = [it_row(True, "FL", True, None, 1.0, park=False), it_row(False, None, False, None)]
        r2 = self.run_prog("C1", mut)
        self.assertEqual(r2["label"], "FAIL")

    def test_fp1_identity_other_chunk_or_cannot_pause_not_realized(self):
        spec = {t: [it_row(True, "x", True, None, 1.0, park=True), it_row(False)] for t in tids("c1c_fl", 0)}     # a chunk that is not FL (park on x keeps q7_gate quiet)
        self.assertEqual(self.run_prog("C1", spec)["label"], "INCONCLUSIVE(NOT_ENGAGED)")
        spec2 = {t: [it_row(True, "FL", False, None, 1.0), it_row(False)] for t in tids("c1c_fl", 0)}             # can_pause false (seat taken would need refused; here no seat logic) -> not realized
        r = self.run_prog("C1", spec2)
        self.assertEqual(r["variants"][0]["realized_trials"], 0)

    def test_fn_clean_pass(self):
        spec = {t: fn_ok() for t in tids("c2a_fl", 0)}
        r = self.run_prog("C2", spec)
        self.assertEqual((r["label"], r["selected_variant"]), ("PASS", 0), r["why"])
        self.assertEqual(r["variants"][0]["trials"][0]["realizing_iters"], 2)

    def test_mutation_a_decoder_only_gate_on_is_not_fn_realization(self):
        base = {t: fn_ok() for t in tids("c2a_fl", 0)}
        self.assertEqual(self.run_prog("C2", base)["label"], "PASS")
        mut = {t: [it_row(True, None, False, None, 0.169), it_row(False, None, False, None, 0.169)] for t in tids("c2a_fl", 0)}   # G5 outside-trial shape: B = 3 F(512)
        r = self.run_prog("C2", mut)
        self.assertEqual(r["label"], "INCONCLUSIVE(NOT_ENGAGED)")
        self.assertEqual(r["variants"][0]["realized_trials"], 0)

    def test_mutation_b_fake_prefill_line_in_a_gate_on_window_fails(self):
        base = {t: fn_ok() for t in tids("c2a_fl", 0)}
        self.assertEqual(self.run_prog("C2", base)["label"], "PASS")
        mut = {t: fn_ok() for t in tids("c2a_fl", 0)}
        mut[tids("c2a_fl", 0)[2]] = [it_row(True, None, False, None, FLF(0), line=1), it_row(False, None, False, None, FLF(0))]
        self.assertEqual(self.run_prog("C2", mut)["label"], "FAIL")

    def test_mutation_a_boundary_and_coefficient(self):
        """harness audit r1 #8: B = 0.9 F(L) exactly realizes (kills '>='->'>'), just below does not, B = 0.5 F(L) does not (kills a smaller coefficient)."""
        def rows(b):
            return [it_row(True, None, False, None, b), it_row(False, None, False, None, b, line=1)]
        thr = Q.FN_B_FRACTION * FLF(0)
        for b, lab in ((thr, "PASS"), (thr - 1e-9, "INCONCLUSIVE(NOT_ENGAGED)"), (0.5 * FLF(0), "INCONCLUSIVE(NOT_ENGAGED)"), (0.89 * FLF(0), "INCONCLUSIVE(NOT_ENGAGED)")):
            self.assertEqual(self.run_prog("C2", {t: rows(b) for t in tids("c2a_fl", 0)})["label"], lab, b)

    def test_realization_reads_timing_fields_only(self):
        """harness audit r1 #9: realizing() gives the same counts when the request records are cut to ALLOWED_REQ_FIELDS (and fl_trials already cuts them)."""
        for bid, rows in (("C1", fp1_ok), ("C2", fn_ok)):
            self.n += 1
            raw = build(self.tmp / f"r{self.n}", bid, {t: rows() for t in tids(Q.PROGRAM[bid], 0)})
            trials, _ = QA.fl_trials(raw, bid, Q.PROGRAM[bid])
            for t in trials:
                self.assertTrue(all(set(r) <= set(A.ALLOWED_REQ_FIELDS) for r in t["requests"]))
                cut = dict(t, requests=[{k: r.get(k) for k in ("rid", "t_send_ns")} for r in t["requests"]])
                a, b = QA.realizing(t, Q.ARM[Q.PROGRAM[bid]], CFG), QA.realizing(cut, Q.ARM[Q.PROGRAM[bid]], CFG)
                self.assertEqual(a, b)
                self.assertGreaterEqual(a["realizing_iters"], 1)

    def test_fp1_park_not_fl_decode_is_a_contradiction(self):
        """harness audit r1 #7: a realizing FP1 iteration whose park is on another rid (or another reason) -> FAIL."""
        spec = {t: fp1_ok() for t in tids("c1c_fl", 0)}
        raw = build(self.tmp / "pm", "C1", spec)
        self.assertEqual(QA.program_result(raw, "C1", CFG)["label"], "PASS")
        for kw in ({"park_reason": "urgent"}, {"park_rid": "other"}):
            mut = {t: fp1_ok() for t in tids("c1c_fl", 0)}
            mut[tids("c1c_fl", 0)[0]] = [it_row(True, "FL", True, None, 1.0, park=True, **kw), it_row(False, None, False, "FL")]
            r = self.run_prog("C1", mut)
            self.assertEqual(r["label"], "FAIL", (kw, r["why"]))
            self.assertTrue(any("not (FL rid, decode)" in c.get("what", "") for v in r["variants"] for tr in v["trials"] for c in tr["contradictions"]), kw)

    def test_fn_iteration_before_fl_send_not_counted(self):
        spec = {t: fn_ok() for t in tids("c2a_fl", 0)}
        self.assertEqual(self.run_prog("C2", spec, send_lead=-5.0)["label"], "INCONCLUSIVE(NOT_ENGAGED)")

    def test_r5_undeterminable_iterations_do_not_count(self):
        spec = {t: [it_row(True, None, False, None, FLF(0))] for t in tids("c2a_fl", 0)}
        ok = self.run_prog("C2", spec, sync=False, closing=True)
        self.assertEqual(ok["label"], "PASS")
        nd = self.run_prog("C2", spec, sync=False, closing=False)                 # the only gate-on iteration has no next-iteration time
        self.assertEqual(nd["label"], "INCONCLUSIVE(NOT_ENGAGED)")
        self.assertEqual(nd["variants"][0]["trials"][0]["realizing_undeterminable"], 1)

    def test_contradiction_in_a_trial_with_problems_still_fails(self):
        """harness audit r1 #2 (i): the failure scenario of the audit -- V0 trial 0 has a problem and a prefill line in a gate-on window, trials 1-2 realize -> FAIL, not PASS."""
        spec = {t: fn_ok() for t in tids("c2a_fl", 0)}
        spec[tids("c2a_fl", 0)[0]] = [it_row(True, None, False, None, FLF(0), line=1), it_row(False, None, False, None, FLF(0))]
        r = self.run_prog("C2", spec, problems={tids("c2a_fl", 0)[0]: ["request FS2: error"]})
        self.assertEqual(r["label"], "FAIL", r["why"])

    def test_cell_not_done_is_contradiction_checked_and_not_short_circuited(self):
        """harness audit r1 #2 (b): a FAILED cell (DONE removed) -> its trials are read, never realized, still contradiction-checked."""
        spec = {t: fn_ok() for t in tids("c2a_fl", 0)}
        self.n += 1
        raw = build(self.tmp / f"r{self.n}", "C2", spec)
        cd = QA.CR.cell_dir(raw.raw, "C2", "c2a_fl")
        (cd / "DONE").unlink()
        r = QA.program_result(A.Raw(raw.raw), "C2", CFG)
        self.assertEqual((r["label"], r["cell_state"]), ("INCONCLUSIVE(NOT_ENGAGED)", "NOT_DONE"))
        self.assertEqual(sum(len(v["trials"]) for v in r["variants"]), 3)
        spec[tids("c2a_fl", 0)[1]] = [it_row(True, None, False, None, FLF(0), line=1), it_row(False, None, False, None, FLF(0))]
        self.n += 1
        raw = build(self.tmp / f"r{self.n}", "C2", spec)
        (QA.CR.cell_dir(raw.raw, "C2", "c2a_fl") / "DONE").unlink()
        self.assertEqual(QA.program_result(A.Raw(raw.raw), "C2", CFG)["label"], "FAIL")

    def test_trial_with_problems_excluded_and_listed(self):
        spec = {t: fn_ok() for t in tids("c2a_fl", 0)}
        r = self.run_prog("C2", spec, problems={tids("c2a_fl", 0)[0]: ["x"], tids("c2a_fl", 0)[1]: ["y"]})
        self.assertEqual(r["label"], "INCONCLUSIVE(NOT_ENGAGED)")
        self.assertEqual(sum(1 for t in r["variants"][0]["trials"] if t["excluded"]), 2)

    def test_hold_new_is_descriptive(self):
        spec = {t: fn_ok() + [it_row(True, "FL", False, None, 0.5, line=1)] for t in tids("c2a_fl", 0)}
        r = self.run_prog("C2", spec)
        self.assertEqual(r["label"], "PASS")
        self.assertEqual(r["variants"][0]["trials"][0]["hold_new_iters"], 1)


class TestCombination(Base):
    def test_fail_in_an_unrealized_variant_is_fail(self):
        spec = {t: fn_ok(0) for t in tids("c2a_fl", 0)}
        spec[tids("c2a_fl", 2)[0]] = [it_row(True, None, False, None, 0.169, line=2), it_row(False)]    # V2: not realizing (B small) but a contradiction
        self.assertEqual(self.run_prog("C2", spec)["label"], "FAIL")

    def test_pass_only_from_first_realized_variant(self):
        spec = {}
        for i, t in enumerate(tids("c2a_fl", 0)):
            spec[t] = fn_ok(0) if i == 0 else [it_row(False)]
        for t in tids("c2a_fl", 1):
            spec[t] = fn_ok(1)
        r = self.run_prog("C2", spec)
        self.assertEqual((r["label"], r["selected_variant"]), ("PASS", 1))
        spec2 = {t: fn_ok(0) for t in tids("c2a_fl", 0)[:2]}
        spec2[tids("c2a_fl", 0)[2]] = [it_row(False)]
        for t in tids("c2a_fl", 1):
            spec2[t] = fn_ok(1)
        self.assertEqual(self.run_prog("C2", spec2)["selected_variant"], 0)

    def test_combine_ordering_direct(self):
        v = lambda k, real, con=(): {"variant": k, "trials": [{"tid": f"t{k}{i}", "realized": r, "contradictions": list(con) if i == 0 else []} for i, r in enumerate(real)]}  # noqa: E731
        self.assertEqual(QA.combine([v(0, (1, 1, 0)), v(1, (0, 0, 0), ("c",))])["label"], "FAIL")
        self.assertEqual(QA.combine([v(0, (1, 0, 0)), v(1, (1, 1, 1))])["selected_variant"], 1)
        self.assertEqual(QA.combine([v(0, (1, 0, 0)), v(1, (0, 1, 0))])["label"], "INCONCLUSIVE(NOT_ENGAGED)")


class TestOverall(Base):
    def g5(self, **labels):
        p = self.tmp / f"g5_{self.n}.json"
        self.n += 1
        q7 = {k: {"label": labels.get(k, "PASS")} for k in ("C1b", "C3_vs_C4", "R")}
        p.write_text(json.dumps({"Q7": q7}))
        return p

    def test_r4(self):
        self.assertEqual(QA.q7_overall({"C1c_fl": "PASS", "C2a_fl": "PASS"}, self.g5())["label"], "PASS")
        self.assertEqual(QA.q7_overall({"C1c_fl": "PASS", "C2a_fl": "PASS"}, self.g5(R="FAIL"))["label"], "FAIL")
        self.assertEqual(QA.q7_overall({"C1c_fl": "PASS", "C2a_fl": "INCONCLUSIVE(NOT_ENGAGED)"}, self.g5())["label"], "INCONCLUSIVE")
        self.assertEqual(QA.q7_overall({"C1c_fl": "PASS", "C2a_fl": "PASS"}, None)["label"], "INCONCLUSIVE")

    def test_real_g5_result_parts(self):
        p = ENG / Q.G5_RESULT
        if not p.is_file():
            self.skipTest("G5 CG_RESULT.json not present")
        o = QA.q7_overall({"C1c_fl": "PASS", "C2a_fl": "PASS"}, p)
        self.assertEqual({k: o["parts"][k] for k in ("C1b", "C3_vs_C4", "R")}, {"C1b": "PASS", "C3_vs_C4": "PASS", "R": "PASS"})
        self.assertEqual(o["label"], "PASS")

    def test_end_to_end_analyze_writes_result_with_caveats(self):
        root = self.tmp / "e2e"
        w = T.RawW(root)
        for bid, rows in (("C1", fp1_ok), ("C2", fn_ok)):
            b = w.boot(bid, bid)
            trials, recs, it = [], [], 0
            for n, tid in enumerate(tids(Q.PROGRAM[bid], 0)):
                e0, l0 = b.mark()
                tb = T0 + 500 * (n + 1)
                fl = f"{bid}.{tid}.FL"
                recs.append({"rid": fl, "name": "FL", "meta": {"trial": tid}, "t_send_ns": int((tb - 0.5) * 1e9), "chunks_ms": [[1.0, 1]]})
                t = tb
                for r in rows():
                    it += 1
                    if bid == "C1":
                        b.e({"ev": "iter_sync", "iter": it, "t": t, "t_sync": t})
                    b.e({"ev": "cost", "iter": it, "t": t, "gate": r["gate"], "chunk_rid": fl if r["ch"] == "FL" else r["ch"], "can_pause": r["cp"], "parked_rid": r["pr"], "B": r["B"]})
                    if r["park"]:
                        b.e({"ev": "park", "iter": it, "t": t, "wall": t + OFF, "rid": fl, "reason": "decode"})
                    t += 0.02
                it += 1
                b.e({"ev": "iter_sync" if bid == "C1" else "cost", "iter": it, "t": t, "t_sync": t, "gate": False})
                e1, l1 = b.mark()
                trials.append({"tid": tid, "phase": "fl", "problems": [], "t0": tb, "events_bytes0": e0, "events_bytes1": e1, "log_bytes0": l0, "log_bytes1": l1})
            w.cell(b, Q.PROGRAM[bid], "closed_fl", recs, trials=trials, plan_cell={"program": Q.PROGRAM[bid]})
        raw = w.finish()
        res = QA.analyze(raw, self.tmp / "out", self.g5())
        self.assertEqual({p: r["label"] for p, r in res["programs"].items()}, {"c1c_fl": "PASS", "c2a_fl": "PASS"})
        self.assertEqual(res["Q7"]["label"], "PASS")
        on_disk = json.loads((self.tmp / "out" / "Q7R_RESULT.json").read_text())
        self.assertEqual(on_disk["caveats"], list(Q.CAVEATS))
        self.assertIn(on_disk["Q9"]["label"], ("PASS", "FAIL"))                  # harness audit r1 #1: Q9 reported, separate from R4
        self.assertEqual(on_disk["Q9"], json.loads(json.dumps(QA.A.q9(QA.A.Raw(Path(raw))), ensure_ascii=False, default=str)))  # harness audit r2 N-a: exactly the sealed q9
        self.assertNotIn("Q9", res["Q7"]["parts"])
        self.assertEqual(on_disk["prereg"], Q.prereg_path())
        self.assertEqual(len(on_disk["prereg_sha256"]), 64)


class TestRegistered(unittest.TestCase):
    def test_prereg_carries_r1_r5_and_caveats_verbatim(self):
        import html
        import re
        t = html.unescape(re.sub(r"<[^>]+>", "", (ENG / Q.prereg_path()).read_text(encoding="utf-8")))      # the sealed rev1 once it exists, else the DRAFT (harness audit r1 #4)
        for tag in ("(R1)", "(R2)", "(R3)", "(R4)", "(R5)"):
            self.assertIn(tag, t)
        for c in Q.CAVEATS:
            self.assertIn(c[4:], t)      # "Cn. " prefix aside, the sentence is the PREREG's
        self.assertIn("0.9·F(L_FL)", t)



class TestPreregAmbiguity(unittest.TestCase):
    def test_two_rev1_matches_refuse(self):                                    # harness audit r2 N-b
        old = Q.Q7R_SEAL_PREREG_GLOB
        try:
            Q.Q7R_SEAL_PREREG_GLOB = "results/preempt_engine/q7r_*.py"          # matches several files
            with self.assertRaises(SystemExit):
                QA.analyze("/nonexistent-raw", tempfile.mkdtemp())
        finally:
            Q.Q7R_SEAL_PREREG_GLOB = old

if __name__ == "__main__":
    unittest.main()
