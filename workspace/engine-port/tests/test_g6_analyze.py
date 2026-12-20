"""CPU tests of the G6 analyzer (results/preempt_engine/g6_analyze.py), PREREG_G6_SERVE sec 5-10 (DRAFT rev1.1 / sealed rev1).

  labels    : pair A three-way on the 97.5 % t interval (strict bounds, the 97.5 % table and not the 95 % one), the headline split on the SAME interval at 3 pp (never the point value), the priority
              FAIL_ENGINE_FAULT > NO_COMPARISON (< 6 valid rounds, degenerate F0, F0 -> N3 fallback, neither) > A_ABOVE / A_BELOW / UNRESOLVED, identical arms -> UNRESOLVED, guardrail bounds,
              class guardrails only with n >= 100 in both arms, every label has exactly one branch row, duplicate job copies (infrastructure-loss rule)
  rounds    : on a fake-engine Job (test_g6_harness runner): valid round; one judged arm's window fault -> fault round; both judged arms faulted / evidence / trace or mode mismatch -> void;
              F0 / N3 problems only drop the arm; compare() on fewer than 8 Jobs refuses, --allow-partial never yields a judged label
  descriptive: clock-trace parsing and throttle share, decode-step ratio on synthetic log lines; caveats verbatim in the PREREG
PYTHONDONTWRITEBYTECODE=1.
"""
import copy
import hashlib
import html
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
sys.path.insert(0, str(ENG / "tests"))
import g6_spec as G  # noqa: E402
import g6_analyze as A  # noqa: E402
import test_cg_harness as TH  # noqa: E402
import test_g6_harness as TGH  # noqa: E402


def met(n, both, ttft, cls_ttft=None):
    """A synthetic arm_metrics row: n requests, `both` / `ttft` successes; rows carry class + flags (classes: first 120 S, then XL, rest M) for the guardrail bootstrap."""
    rows = {}
    for i in range(n):
        c = "S" if i < 120 else ("XL" if i < 240 else "M")
        rows[f"r{i}"] = {"cls": c, "both": i < both, "ttft": (i < ttft) if cls_ttft is None else cls_ttft(i, c)}
    m = {"n": n, "rows": rows, "class_n": {c: sum(1 for r in rows.values() if r["cls"] == c) for c in ("S", "M", "L", "XL")}}
    m["ok_both"] = sum(1 for r in rows.values() if r["both"])
    m["ok_ttft"] = sum(1 for r in rows.values() if r["ttft"])
    return m


def round_(fp1_both, fn_both, n=300, f0_ttft=200, fp1_ttft=250, fn_ttft=250, j=1):
    return {"job_index": j, "k": G.job_window(j), "dropped": [], "met": {"F0": met(n, 100, f0_ttft), "N3": met(n, 100, 200), "FN": met(n, fn_both, fn_ttft), "FP1": met(n, fp1_both, fp1_ttft)}}


def rounds_from_deltas(deltas_req, base=150, n=300):
    return [round_(base + d, base, n=n, j=i + 1) for i, d in enumerate(deltas_req)]


class TestLabels(unittest.TestCase):
    def test_t_tables(self):
        self.assertAlmostEqual(G.T_JUDGE[7], 2.841, places=3)
        self.assertAlmostEqual(G.T_95[7], 2.365, places=3)
        self.assertEqual(sorted(G.T_JUDGE), [5, 6, 7])

    def test_main_label_strict_bounds_and_headline_on_the_interval(self):
        L = A.main_label
        self.assertEqual(L({"lo": 0.0, "hi": 5.0})["label"], "UNRESOLVED")          # lower bound exactly 0 is not above
        self.assertEqual(L({"lo": 0.01, "hi": 5.0}), {"label": "A_ABOVE", "headline": "HEADLINE_UNRESOLVED"})
        self.assertEqual(L({"lo": 3.0, "hi": 8.0})["headline"], "HEADLINE_UNRESOLVED")  # L > 3 strictly
        self.assertEqual(L({"lo": 3.01, "hi": 8.0})["headline"], "HEADLINE")
        self.assertEqual(L({"lo": 0.5, "hi": 3.0})["headline"], "HEADLINE_UNRESOLVED")  # U < 3 strictly
        self.assertEqual(L({"lo": 0.5, "hi": 2.99})["headline"], "NOT_HEADLINE")
        self.assertEqual(L({"lo": -5.0, "hi": 0.0})["label"], "UNRESOLVED")
        self.assertEqual(L({"lo": -5.0, "hi": -0.01})["label"], "A_BELOW")

    def test_headline_never_from_the_point_value(self):
        # mean 5 pp (point >= 3) but L <= 3 -> HEADLINE_UNRESOLVED, not HEADLINE
        r = A.decide(rounds_from_deltas([3, 30, 9, 21, 15, 12, 18, 12]), 0, boot_reps=0)
        self.assertEqual(r["label"], "A_ABOVE")
        self.assertGreater(r["ci_975"]["mean"], 3.0)
        self.assertLessEqual(r["ci_975"]["lo"], 3.0)
        self.assertEqual(r["headline"], "HEADLINE_UNRESOLVED")

    def test_judged_interval_is_the_975_table(self):
        # deltas chosen so that the 95 % interval excludes 0 but the 97.5 % interval does not
        d = [-1, 11, 2, 14, -4, 17, 5, 8]                                              # requests of 300 -> pp = d / 3; t = 2.50 (between 2.365 and 2.841)
        pp = [x / 3.0 for x in d]
        c95, c975 = A.t_interval(pp, G.T_95), A.t_interval(pp, G.T_JUDGE)
        self.assertGreater(c95["lo"], 0)
        self.assertLessEqual(c975["lo"], 0)
        self.assertEqual(A.decide(rounds_from_deltas(d), 0, boot_reps=0)["label"], "UNRESOLVED")

    def test_identical_arms_are_unresolved(self):
        r = A.decide(rounds_from_deltas([0] * 8), 0, boot_reps=0)
        self.assertEqual(r["label"], "UNRESOLVED")
        self.assertEqual(r["per_round_delta_pp"], [0.0] * 8)

    def test_priority_fault_then_no_comparison(self):
        rs = rounds_from_deltas([30] * 8)
        self.assertEqual(A.decide(rs, 1, boot_reps=0)["label"], "FAIL_ENGINE_FAULT")
        self.assertEqual(A.decide(rs[:5], 0, boot_reps=0)["label"], "NO_COMPARISON")
        self.assertEqual(A.decide(rs[:6], 0, boot_reps=0)["label"], "A_ABOVE")            # 6 valid rounds are enough (df 5)
        self.assertEqual(A.decide(rs[:5], 1, boot_reps=0)["label"], "FAIL_ENGINE_FAULT")

    def test_degeneracy_and_fallback(self):
        rs = rounds_from_deltas([30] * 8)
        for R in rs:
            R["met"]["F0"] = met(300, 100, 20)                                              # F0 first token 6.7 % < 10 %
        self.assertEqual(A.decide(rs, 0, boot_reps=0)["label"], "NO_COMPARISON")
        rs = rounds_from_deltas([30] * 8)
        for R in rs:
            R["met"]["F0"] = met(300, 100, 290)                                             # 96.7 % > 95 %
        self.assertEqual(A.decide(rs, 0, boot_reps=0)["label"], "NO_COMPARISON")
        rs = rounds_from_deltas([30] * 8)
        for R in rs:
            R["dropped"] = ["F0"]
            R["met"]["F0"] = met(300, 0, 0)                                                 # would be degenerate, but F0 is dropped everywhere -> N3 decides
        r = A.decide(rs, 0, boot_reps=0)
        self.assertEqual(r["degeneracy"]["arm"], "N3")
        self.assertEqual(r["label"], "A_ABOVE")
        for R in rs:
            R["dropped"] = ["F0", "N3"]
        self.assertEqual(A.decide(rs, 0, boot_reps=0)["label"], "NO_COMPARISON")

    def test_guardrail_bounds(self):
        self.assertEqual(A.guard_label(3.0, 9.0), "GUARDRAIL_UNRESOLVED")
        self.assertEqual(A.guard_label(3.01, 9.0), "GUARDRAIL_LOSS")
        self.assertEqual(A.guard_label(-1.0, 3.0), "GUARDRAIL_UNRESOLVED")
        self.assertEqual(A.guard_label(-1.0, 2.99), "GUARDRAIL_OK")

    def test_first_token_loss_guardrail_and_class_eligibility(self):
        # FP1 loses 30 first tokens of 300 in every round (10 pp) -> overall LOSS; class S: FP1 loses all S first tokens
        rs = [round_(160, 150, fp1_ttft=220, fn_ttft=250, j=i + 1) for i in range(8)]
        for R in rs:
            R["met"]["FP1"] = met(300, 160, 0, cls_ttft=lambda i, c: c != "S")
            R["met"]["FN"] = met(300, 150, 0, cls_ttft=lambda i, c: True)
        r = A.decide(rs, 0, boot_reps=200)
        self.assertEqual(r["guardrails"]["ALL"]["label"], "GUARDRAIL_LOSS")
        self.assertEqual(r["guardrails"]["S"]["label"], "GUARDRAIL_LOSS")
        self.assertEqual(r["guardrails"]["XL"]["label"], "GUARDRAIL_OK")
        self.assertEqual(r["label"], "A_ABOVE")                                             # the guardrail sits next to the main label, never replaces it
        small = [round_(60, 50, n=100, f0_ttft=50, fp1_ttft=80, fn_ttft=80, j=i + 1) for i in range(8)]                     # 100 requests x 8 rounds: S = 100 per round -> 800, XL = 0 -> not judged
        r2 = A.decide(small, 0, boot_reps=50)
        self.assertEqual(r2["guardrails"]["XL"]["label"], "NOT_JUDGED_N_LT_100")

    def test_every_label_has_exactly_one_branch_row(self):
        seen = set()
        for lab, hl in (("FAIL_ENGINE_FAULT", None), ("NO_COMPARISON", None), ("A_ABOVE", "HEADLINE"), ("A_ABOVE", "NOT_HEADLINE"), ("A_ABOVE", "HEADLINE_UNRESOLVED"), ("UNRESOLVED", None), ("A_BELOW", None)):
            row = A.branch_row(lab, hl)
            self.assertIn(row, A.BRANCH)
            seen.add(row)
        self.assertEqual(seen, set(A.BRANCH))
        self.assertEqual(A.branch_row("A_ABOVE", "NOT_HEADLINE"), A.branch_row("A_ABOVE", "HEADLINE_UNRESOLVED"))

    def test_duplicate_job_copies(self):
        a = {"raw": "a", "job_index": 3, "run_done": None}
        b = {"raw": "b", "job_index": 3, "run_done": {"status": "DONE"}}
        ch, rep, ref = A.select_jobs([a, b])
        self.assertIs(ch[3], b)
        self.assertEqual((rep, ref), (["a"], []))
        c = {"raw": "c", "job_index": 3, "run_done": {"status": "INCOMPLETE"}}            # two copies that both ran to the end: refused (no choosing between finished rounds)
        self.assertTrue(A.select_jobs([b, c])[2])
        self.assertTrue(A.select_jobs([{"raw": "x", "job_index": 9}])[2])

    def test_caveats_and_first_lines_verbatim_in_the_prereg(self):
        txt = html.unescape(re.sub(r"<[^>]+>", "", (ENG / G.prereg_path()).read_text()))
        txt = re.sub(r"\s+", " ", txt)
        for c in G.CAVEATS:
            body = c.split(" ", 1)[1]
            self.assertIn(re.sub(r"\s+", " ", body), txt, c[:10])
        for ln in G.RESULT_FIRST_LINES[:1]:
            self.assertIn(ln, txt)
        self.assertEqual(len(G.CAVEATS), 5)


class TestDescriptive(unittest.TestCase):
    def test_clock_trace_and_throttle_share(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        p = d / "clk.csv"
        p.write_text("2026/12/20 09:57:09.215, GPU-x, 1395 MHz, 1593 MHz, 300 W, 60, 0x0000000000000004, 99 %\n"
                     "2026/12/20 09:57:10.215, GPU-x, 1410 MHz, 1593 MHz, 300 W, 60, 0x0000000000000000, 99 %\n"
                     "2026/12/20 10:20:10.215, GPU-x, 1395 MHz, 1593 MHz, 300 W, 60, 0x0000000000000004, 99 %\n"
                     "garbage line\n")
        rows = A.load_clk(p)
        self.assertEqual(len(rows), 3)
        t0 = rows[0][0]
        sh = A.throttle_share(rows, {"t_load_start_wall": t0 - 0.1})
        self.assertEqual(sh, {"n": 2, "sw_power_cap_share": 0.5})                        # the 10:20 sample is outside the 600 s window
        self.assertIsNone(A.throttle_share([], {"t_load_start_wall": t0}))

    def test_decode_step_ratio(self):
        dm = G.S.load_config()["decode_model"]
        step = 2 * (dm["a0_s"] + dm["a1_s_per_req"] * 4 + dm["a2_s_per_tok"] * 10000)    # measured step = 2 x formula
        lines = ["[2026-12-20 10:00:00.000] Decode batch [100], #running-req: 4, #full token: 10000, cuda graph: True, gen throughput (token/s): 1.0, #queue-req: 0",
                 f"[2026-12-20 10:00:{40 * step:06.3f}] Decode batch [140], #running-req: 4, #full token: 10160, cuda graph: True, gen throughput (token/s): 1.0, #queue-req: 0",
                 "[2026-12-20 10:00:05.000] Prefill batch [141], #new-seq: 1, #new-token: 8192, #cached-token: 0, #running-req: 4, #queue-req: 0",
                 "[2026-12-20 10:00:06.000] Decode batch [180], #running-req: 4, #full token: 10300, cuda graph: True, gen throughput (token/s): 1.0, #queue-req: 0"]
        text = "pre\n" + "\n".join(lines) + "\n"
        Aa = {"cell": {"log_bytes": [4, len(text.encode())]}, "log_text": text}
        r = A.decode_step_ratio(Aa)
        self.assertEqual(r["n_pairs"], 1)                                                    # the pair across the Prefill line is not a pure decode stretch
        self.assertAlmostEqual(r["median"], 2.0, places=2)


@unittest.skipUnless(TH.HAVE_TRACE, "trace")
class TestRounds(TGH.G6RunnerBase):
    def job(self, j=2):
        rc, out, w = self.run_one(j)
        self.assertEqual(rc, 0)
        rows = []
        for p in sorted(out.rglob("*")):                                                     # what g6_job.sh writes last: raw SHA256SUMS
            if p.is_file() and p.name != "SHA256SUMS":
                rows.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(out)}")
        (out / "SHA256SUMS").write_text("\n".join(rows) + "\n")
        return out

    def test_round_validity_faults_and_partial_compare(self):
        out = self.job(2)
        J = A.load_job(out)
        self.assertEqual(J["problems"], [])
        cr = A.classify_round(J)
        self.assertEqual(cr["status"], "valid", json.dumps(cr["findings"])[:2000])
        sp = A.slo_params()
        m = {a: A.arm_metrics(J["arms"][a], sp) for a in G.ARMS}
        self.assertEqual({m[a]["n"] for a in G.ARMS}, {G.WINDOW_N[4]})

        def mut(fn):
            J2 = copy.deepcopy(J)
            fn(J2)
            return A.classify_round(J2)
        dead = lambda X, a: X["arms"][a]["result"].__setitem__("alive_at_end", False)  # noqa: E731
        r = mut(lambda X: dead(X, "FP1"))
        self.assertEqual((r["status"], r["fault_arm"]), ("fault", "FP1"))
        r = mut(lambda X: dead(X, "FN"))
        self.assertEqual((r["status"], r["fault_arm"]), ("fault", "FN"))
        r = mut(lambda X: (dead(X, "FN"), dead(X, "FP1")))
        self.assertEqual(r["status"], "void")
        r = mut(lambda X: X["arms"]["FP1"].__setitem__("log_text", X["arms"]["FP1"]["log_text"] + "\nTraceback (most recent call last):\n"))
        self.assertEqual((r["status"], r["fault_arm"]), ("fault", "FP1"))
        r = mut(lambda X: X["arms"]["FP1"].__setitem__("log_text", "Traceback (most recent call last):\n" + X["arms"]["FP1"]["log_text"]))
        self.assertEqual(r["status"], "void")                                                 # before the window (the offset moves the old text after the window start: a boot-time leak voids)

        def evid(X):
            dead(X, "FP1")
            c = X["arms"]["FP1"]["cell"]
            c["gpu_pci"] = "00000000:07:00.0"
            c["dmesg0"] = {"rc": 0, "xid": []}
            c["dmesg1"] = {"rc": 0, "xid": ["NVRM: Xid (PCI:0000:07:00): 79, GPU has fallen off the bus"]}
        r = mut(evid)
        self.assertEqual(r["status"], "void")
        r = mut(lambda X: X["arms"]["N3"]["cell"].__setitem__("trace_hash", "0" * 64))
        self.assertEqual(r["status"], "void")
        r = mut(lambda X: X["arms"]["FN"]["result"].__setitem__("status", "MODE_MISMATCH"))
        self.assertEqual(r["status"], "void")
        r = mut(lambda X: dead(X, "F0"))
        self.assertEqual((r["status"], r["dropped"]), ("valid", ["F0"]))
        r = mut(lambda X: X["arms"]["FN"].__setitem__("reqs", X["arms"]["FN"]["reqs"][:-1]))
        self.assertEqual(r["status"], "void")                                                 # a judged arm with a request missing: integrity
        r = mut(lambda X: (dead(X, "FP1"), X["arms"]["FN"].__setitem__("reqs", X["arms"]["FN"]["reqs"][:-1])))
        self.assertEqual(r["status"], "void")                                                 # FP1 window fault while FN has its own finding: not a FP1-only fault

        res = A.compare([out], None, boot_reps=0)
        self.assertEqual(res["label"], "REFUSED")
        res = A.compare([out], None, boot_reps=0, allow_partial=True)
        self.assertEqual(res["verdict"]["label"], "PARTIAL_NOT_JUDGED")
        self.assertEqual([R["status"] for R in res["rounds"] if R["job_index"] == 2], ["valid"])
        self.assertEqual(res["caveats"], list(G.CAVEATS))
        self.assertEqual(res["descriptive"]["n_nodes_gpu_uuid"], 1)

    def test_tampered_raw_is_void(self):
        out = self.job(2)
        f = next(out.rglob("result.json"))
        f.write_text(f.read_text() + " ")
        J = A.load_job(out)
        self.assertTrue(J["problems"])
        self.assertEqual(A.classify_round(J)["status"], "void")


if __name__ == "__main__":
    unittest.main()
