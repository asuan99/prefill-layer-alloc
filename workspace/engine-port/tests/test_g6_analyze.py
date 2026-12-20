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
        """harness audit r1 #1: extra copies only as infrastructure losses (no RUN_DONE / TERMINATED) next to EXACTLY ONE finished copy."""
        a = {"raw": "a", "job_index": 3, "run_done": None, "problems": ["raw: x"]}
        b = {"raw": "b", "job_index": 3, "run_done": {"status": "DONE"}}
        t = {"raw": "t", "job_index": 3, "run_done": {"status": "TERMINATED"}, "problems": ["raw: x"]}
        ch, cp, ref, car, lost = A.select_jobs([a, b])
        self.assertIs(ch[3], b)
        self.assertEqual((ref, car, lost), ([], {}, []))
        self.assertEqual({c["raw"]: (c["infra_loss"], c["chosen"]) for c in cp}, {"a": (True, False), "b": (False, True)})
        ch, cp, ref, car, lost = A.select_jobs([t, b])                                       # failure scenario 1: a preempted copy wrote RUN_DONE status TERMINATED -> still an infrastructure loss
        self.assertIs(ch[3], b)
        self.assertEqual(ref, [])
        c = {"raw": "c", "job_index": 3, "run_done": {"status": "INCOMPLETE"}}            # two finished copies: refused (no choosing between finished rounds)
        self.assertTrue(A.select_jobs([b, c])[2])
        ch, cp, ref, car, lost = A.select_jobs([t])                                          # only a lost copy -> the index is lost (void with --final, else the comparison waits)
        self.assertEqual((ch, lost), ({}, [3]))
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
    def test_multi_token_chunk_counter(self):
        import gzip
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        p = d / "requests.jsonl.gz"
        with gzip.open(p, "wt") as fh:
            fh.write(json.dumps({"chunks_ms": [[1.0, 1], [2.0, 2], [3.0, 3]]}) + "\n")         # one token per chunk
            fh.write(json.dumps({"chunks_ms": [[1.0, 1], [2.0, 3]]}) + "\n")                   # a chunk with 2 tokens
            fh.write(json.dumps({"chunks_ms": [[1.0, 2]]}) + "\n")                             # first chunk with 2 tokens
            fh.write(json.dumps({"chunks_ms": [[1.0, -1], [2.0, 1]]}) + "\n")                  # unparsed count ignored
        self.assertEqual(A.multi_token_chunks(p), 2)

    def test_replay_reference_is_the_eight_window_file(self):
        """harness audit r1 #5: REPLAY_REF = the same 8 windows (analysis_g6_replay_ref.json, sealed baseline_sim code)."""
        d = json.loads((PE / "analysis_g6_replay_ref.json").read_text())
        self.assertEqual(d["windows"], list(G.WINDOWS))
        for a in G.ARMS:
            self.assertEqual(G.REPLAY_REF[a], (round(d["arms"][a]["both_pct"], 2), round(d["arms"][a]["ttft_pct"], 2)), a)
            self.assertEqual({int(w): v["n"] for w, v in d["arms"][a]["per_window"].items()}, {k: G.WINDOW_N[k] for k in G.WINDOWS})
        for a, v in d["reproduces_16_window_eval"].items():
            self.assertAlmostEqual(v["joint16"], v["registered"][0], places=9)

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
    FAKE_SEAL = "f" * 64                                                                     # the seal these synthetic raws claim; compare() gets it explicitly, so the tests do not depend on whether this tree is sealed (harness audit r2 R3)

    def job(self, j=2, tag="", sums=True):
        rc, out, w = self.run_one(j, (self.tmp / f"raw{j}{tag}") if tag else None)
        self.assertEqual(rc, 0)
        (out / "harness_seal_sha256.txt").write_text(self.FAKE_SEAL + "\n")                # what g6_job.sh records on a sealed run
        (out / "engine_digest_patched.txt").write_text("sealed=x actual=x scheme=pathless-v1 match=True\n")
        (out / "preempt_pb_sha256.txt").write_text(f"{G.S.EXPECT_PB_SHA256}  /opt/x/preempt_pb.py\n")
        if not sums:
            return out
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

        res = A.compare([out], None, boot_reps=0, committed=self.FAKE_SEAL)
        self.assertEqual(res["label"], "REFUSED")
        res = A.compare([out], None, boot_reps=0, allow_partial=True, committed=self.FAKE_SEAL)
        self.assertEqual(res["verdict"]["label"], "PARTIAL_NOT_JUDGED")
        self.assertNotIn("would_be", res["verdict"])                                          # harness audit r2 R1: no would-be label in partial output
        self.assertTrue(res["provenance_checked"])
        self.assertEqual([R["status"] for R in res["rounds"] if R["job_index"] == 2], ["valid"])
        self.assertEqual(res["caveats"], list(G.CAVEATS))
        self.assertEqual(res["descriptive"]["n_nodes_gpu_uuid"], 1)

    def test_replay_entered_without_wall_ref_is_a_window_fault(self):
        """harness audit r1 #4."""
        J = A.load_job(self.job(2))
        J["arms"]["FP1"]["cell"]["wall_ref_replay"] = None
        J["arms"]["FP1"]["cell"]["replay_entered"] = True
        r = A.classify_round(J)
        self.assertEqual((r["status"], r["fault_arm"]), ("fault", "FP1"))
        J["arms"]["FP1"]["cell"]["replay_entered"] = False                                   # not entered: a boot finding -> void
        self.assertEqual(A.classify_round(J)["status"], "void")

    def test_dropped_copy_fault_is_carried(self):
        """harness audit r1 #1 failure scenario 2: a TERMINATED copy whose FN window shows a fault (the boot after it was interrupted) -> the index is a fault round, not hidden by the re-run."""
        J = A.load_job(self.job(2))
        J["run_done"] = {"status": "TERMINATED"}
        J["arms"]["FN"]["result"]["alive_at_end"] = False
        ok = A.load_job(self.job(2, "b"))
        ch, cp, ref, car, lost = A.select_jobs([J, ok])
        self.assertIs(ch[2], ok)
        self.assertEqual([f["arm"] for f in car[2][0]["faults"]], ["FN"])
        J2 = A.load_job(self.job(2, "c"))
        J2["run_done"] = {"status": "TERMINATED"}
        J2["arms"]["FN"]["result"]["status"] = "TERMINATED"                                    # the interrupted boot itself: nothing carried
        J2["arms"]["FN"]["result"]["alive_at_end"] = False
        self.assertEqual(A.select_jobs([J2, ok])[3], {})

    def test_provenance(self):
        """harness audit r1 #2: seal sha / engine digest / pb sha per raw (sealed analyzer), plan_sha always; a seal that differs between Jobs refuses."""
        out = self.job(2)
        good_seal = "a" * 64
        (out / "harness_seal_sha256.txt").write_text(good_seal + "\n")
        (out / "engine_digest_patched.txt").write_text("sealed=x actual=x scheme=pathless-v1 match=True\n")
        (out / "preempt_pb_sha256.txt").write_text(f"{G.S.EXPECT_PB_SHA256}  /opt/x/preempt_pb.py\n")
        J = A.load_job(out)
        self.assertEqual(A.provenance_problems(J, None), [])                                  # unsealed analyzer: byte checks not applied
        self.assertEqual(A.provenance_problems(J, good_seal), [])

        def bad(fn):
            J2 = copy.deepcopy(J)
            fn(J2["provenance"])
            return A.provenance_problems(J2, good_seal)
        self.assertTrue(bad(lambda p: p.__setitem__("harness_seal_sha256", "b" * 64)))
        self.assertTrue(bad(lambda p: p.__setitem__("harness_seal_sha256", None)))
        self.assertTrue(bad(lambda p: p.__setitem__("engine_digest", "sealed=x actual=y match=False")))
        self.assertTrue(bad(lambda p: p.__setitem__("pb_sha256", "0" * 64)))
        pl = json.loads((out / "PLAN.json").read_text())
        pl["plan_sha"] = "0" * 64
        (out / "PLAN.json").write_text(json.dumps(pl))
        self.assertTrue(any(x.startswith("provenance: PLAN.json") for x in A.load_job(out)["problems"]))
        pl = json.loads((out / "PLAN.json").read_text())
        pl["plan_sha"] = G.plan_sha(G.make_plan(2))
        pl["server_argv"] = pl["server_argv"] + ["--extra"]
        (out / "PLAN.json").write_text(json.dumps(pl))
        self.assertTrue(any(x.startswith("provenance: PLAN.json") for x in A.load_job(out)["problems"]))
        o2 = self.job(3)
        (o2 / "harness_seal_sha256.txt").write_text("c" * 64 + "\n")
        res = A.compare([out, o2], None, boot_reps=0, committed=good_seal)
        self.assertEqual(res["label"], "REFUSED")
        self.assertTrue(any("seal sha differs between Jobs" in x for x in res["refused"]))

    def lost_copy(self, j, tag):
        """A fetched copy of job j lost to the infrastructure: preempted (RUN_DONE TERMINATED) before g6_job.sh wrote raw/SHA256SUMS."""
        return {"raw": f"lost{j}{tag}", "job_index": j, "run_done": {"status": "TERMINATED"}, "problems": ["raw: SHA256SUMS missing"]}

    def test_final_counts_lost_indices_as_void(self):
        """harness audit r2 R1: --final voids only lost indices whose re-run budget is spent; zero-copy indices, unspent budgets and --allow-partial refuse."""
        good = A.load_job(self.job(2))
        others = [j for j in G.JOBS if j != 2]
        spent = [self.lost_copy(j, t) for j in others for t in "ab"]                           # original + 1 re-run, both lost
        res = A.compare_jobs([good] + spent, None, boot_reps=0, final=True, committed=self.FAKE_SEAL)
        self.assertNotEqual(res.get("label"), "REFUSED", res.get("why"))
        st = {R["job_index"]: R["status"] for R in res["rounds"]}
        self.assertEqual(st[2], "valid")
        self.assertEqual({st[j] for j in others}, {"void"})
        self.assertEqual(res["verdict"]["label"], "NO_COMPARISON")                            # 1 valid round < 6
        self.assertFalse(any("SHA256SUMS" in (c.get("unopened") or "") for c in res["copies"]))  # SHA256SUMS-missing alone never blocks opening (these synthetic copies have no arms: "no arms loaded")
        res = A.compare_jobs([good] + spent[:-1], None, boot_reps=0, final=True, committed=self.FAKE_SEAL)
        self.assertEqual(res["label"], "REFUSED")                                              # one index lost once only: budget not spent
        self.assertTrue(any("re-run budget" in x for x in res["why"]))
        res = A.compare_jobs([good] + spent[2:], None, boot_reps=0, final=True, committed=self.FAKE_SEAL)
        self.assertEqual(res["label"], "REFUSED")                                              # an index with no copy at all
        self.assertTrue(any("no copy at all" in x for x in res["why"]))
        res = A.compare_jobs([good] + spent, None, boot_reps=0, final=True, allow_partial=True, committed=self.FAKE_SEAL)
        self.assertEqual(res["label"], "REFUSED")
        self.assertTrue(any("mutually exclusive" in x for x in res["why"]))
        self.assertFalse(A.budget_exhausted([{"job_index": 3, "infra_loss": True}], 3))
        self.assertTrue(A.budget_exhausted([{"job_index": 3, "infra_loss": True}] * 2, 3))
        self.assertFalse(A.budget_exhausted([{"job_index": 3, "infra_loss": True}, {"job_index": 3, "infra_loss": False}], 3))

    def test_dropped_copy_fault_carried_from_disk(self):
        """harness audit r2 R1: an on-disk preempted copy (no raw SHA256SUMS, RUN_DONE TERMINATED) whose FN window shows a fault is carried; another problem -> listed as unopened."""
        out = self.job(2, "t", sums=False)
        (out / "RUN_DONE.json").write_text(json.dumps({"status": "TERMINATED"}))
        J0 = A.load_job(out)
        rf = Path(J0["arms"]["FN"]["dir"]) / "result.json"
        r = json.loads(rf.read_text())
        r["alive_at_end"] = False
        rf.write_text(json.dumps(r))
        Jt = A.load_job(out)
        self.assertIn("raw: SHA256SUMS missing", Jt["problems"])
        ok = A.load_job(self.job(2, "ok"))
        ch, cp, ref, car, lost = A.select_jobs([Jt, ok])
        self.assertIs(ch[2], ok)
        self.assertEqual([f["arm"] for f in car[2][0]["faults"]], ["FN"])
        res = A.compare_jobs([Jt, ok], None, boot_reps=0, allow_partial=True, committed=self.FAKE_SEAL)
        self.assertEqual([R["status"] for R in res["rounds"] if R["job_index"] == 2], ["fault"])
        Jt["problems"].append("plan: k 9 != registered 4")                                     # any other problem: not opened, but listed
        ch, cp, ref, car, lost = A.select_jobs([Jt, ok])
        self.assertEqual(car, {})
        self.assertTrue(any((c.get("unopened") or "").startswith("unopened: plan:") for c in cp))

    def test_sealed_run_without_committed_seal_refuses(self):
        """harness audit r2 R2: no committed seal + a raw that records a harness seal -> REFUSED (never judged with provenance_checked false)."""
        out = self.job(2)
        res = A.compare([out], None, boot_reps=0, allow_partial=True, committed=None)
        self.assertEqual(res["label"], "REFUSED")
        self.assertTrue(any("harness audit r2 R2" in x for x in res["why"]))
        (out / "harness_seal_sha256.txt").unlink()
        J = A.load_job(out)
        J["problems"] = [x for x in J["problems"] if "harness_seal_sha256.txt" not in x]
        res = A.compare_jobs([J], None, boot_reps=0, allow_partial=True, committed=None)
        if res["prereg_sealed"]:
            self.assertEqual(res["label"], "REFUSED")                                          # sealed PREREG alone is enough
        else:
            self.assertEqual(res["verdict"]["label"], "PARTIAL_NOT_JUDGED")
            self.assertFalse(res["provenance_checked"])

    def test_tampered_raw_is_void(self):
        out = self.job(2)
        f = next(out.rglob("result.json"))
        f.write_text(f.read_text() + " ")
        J = A.load_job(out)
        self.assertTrue(J["problems"])
        self.assertEqual(A.classify_round(J)["status"], "void")


if __name__ == "__main__":
    unittest.main()
