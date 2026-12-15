"""Judgment rules of PREREG_SERVE rev0.2 section 7 in sv_analyze: every label reached, cases either side of each limit (more in test_sv_serve_m5.TestThresholds), the order of precedence,
P-only fault kinds, hardware / platform evidence, a Job-wide timeout that must not be scored against P, dropped F0 / N3 rounds, whole-Job replacement, the first table, and the simulator
references of section 9."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
sys.path.insert(0, str(ENG / "tests"))
import sv_spec as V  # noqa: E402
import sv_analyze as A  # noqa: E402
from test_sv_serve import Spec, Synth, make_job, seal  # noqa: E402
from test_sv_serve_m5 import edit_json  # noqa: E402

GOOD = Spec(deltas=[9 / 120, 10 / 120, 9 / 120, 10 / 120])


def p_result(raw, rnd=1, arm="P", **kv):
    edit_json(raw / "boots" / f"R{rnd}_{arm}" / "result.json", **kv)


def p_cell(raw, rnd=1, k=0, arm="P", **kv):
    edit_json(raw / "boots" / f"R{rnd}_{arm}" / "cells" / f"w{k}" / "cell.json", **kv)


class TestLabelsAndPrecedence(Synth):
    def test_each_label_is_reachable(self):
        got = {}
        got["PASS"] = self.cmp(GOOD)["verdict"]
        got["FAIL_NO_GAIN"] = self.cmp(Spec(deltas=[3 / 120] * 4))["verdict"]
        got["UNRESOLVED"] = self.cmp(Spec(deltas=[3 / 120, 3 / 120, 3 / 120, 4 / 120]))["verdict"]
        got["FAIL_GUARDRAIL"] = self.cmp(Spec(deltas=[0.08] * 4, dec_late_p=0.05))["verdict"]
        got["FAIL_CLASS_LOSS"] = self.cmp(Spec(deltas=[0.20] * 4, class_loss={"XL": 0.45}, late_classes=("XL",)))["verdict"]
        got["FAIL_CLASS_LOSS_AND_GUARDRAIL"] = self.cmp(Spec(deltas=[0.20] * 4, class_loss={"XL": 0.45}, dec_late_p=0.10))["verdict"]
        with mock.patch.object(Spec, "ok", lambda s, r, arm, i: (False if arm == "F0" else (i % 10 < 7))):
            got["NO_VERDICT_DEGENERATE"] = self.cmp(GOOD)["verdict"]
        a, b = self.both(GOOD, tamperA=lambda raw: p_result(raw, 1, "P", alive_after=False))
        got["FAIL_ENGINE_FAULT"] = A.compare(a, b, boot_reps=10)["verdict"]
        a, b = self.both(GOOD, tamperA=lambda raw: p_result(raw, 1, "N6", alive_after=False))
        got["NO_VERDICT_INVALID_ROUNDS"] = A.compare(a, b, boot_reps=10)["verdict"]
        got["NO_COMPARISON"] = A.compare(a, Path(self.tmp) / "none", boot_reps=10)["verdict"]
        self.assertEqual({k: k for k in got}, got)

    def test_harm_flags_are_always_computed_and_printed_next_to_the_gain_label(self):
        res = self.cmp(Spec(deltas=[3 / 120] * 4, dec_late_p=0.05))               # gain unmet (no gain) AND the overall guardrail would fire
        d = res["decision"]
        self.assertEqual(res["verdict"], "FAIL_NO_GAIN")
        self.assertTrue(d["harm_flags"]["overall_cumulative_loss"])
        res2 = self.cmp(Spec(deltas=[3 / 120, 3 / 120, 3 / 120, 4 / 120], class_loss={"XL": 0.45}, late_classes=("XL",)))
        self.assertFalse(res2["decision"]["gain_condition_met"])
        self.assertIn(res2["verdict"], ("UNRESOLVED", "FAIL_NO_GAIN"))                 # never a harm label while the gain condition is unmet
        self.assertIn("XL", res2["decision"]["harm_flags"]["class_ttft_loss"])

    def test_harm_decides_only_when_gain_is_met(self):
        res = self.cmp(Spec(deltas=[0.20] * 4, class_loss={"XL": 0.45}, late_classes=("XL",)))
        self.assertTrue(res["decision"]["gain_condition_met"])
        self.assertEqual(res["verdict"], "FAIL_CLASS_LOSS")

    def test_engine_fault_beats_a_passing_comparison(self):
        a, b = self.both(GOOD, tamperB=lambda raw: p_result(raw, 3, "P", leak_hits=0, alive_at_end=False))
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
        self.assertNotIn("decision", res)

    def test_p_and_n6_both_faulty_voids_the_round(self):
        def both(raw):
            p_result(raw, 1, "P", alive_after=False)
            p_result(raw, 1, "N6", alive_after=False)
        a, b = self.both(GOOD, tamperA=both)
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")
        self.assertEqual(res["void_rounds"], [1])
        self.assertEqual(res["p_fault_rounds"], [])

    def test_n6_only_fault_voids_the_round(self):
        a, b = self.both(GOOD, tamperA=lambda raw: p_result(raw, 2, "N6", alive_after=False))
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")
        self.assertEqual(res["void_rounds"], [2])

    def test_literal_order_p_fault_in_one_round_wins_over_a_void_round_elsewhere(self):
        a, b = self.both(GOOD, tamperA=lambda raw: p_result(raw, 2, "N6", alive_after=False), tamperB=lambda raw: p_result(raw, 3, "P", alive_after=False))
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
        self.assertEqual(res["void_rounds"], [2])

    def test_degenerate_check_not_possible_without_a_valid_f0_round(self):
        def drop_f0(raw):                                                   # F0 fails (boot) in every round of Job A
            for r in (1, 2):
                p_result(raw, r, "F0", status="BOOT_FAIL", reason="DIED")
        def drop_f0_b(raw):
            for r in (3, 4):
                p_result(raw, r, "F0", status="BOOT_FAIL", reason="DIED")
        a, b = self.both(GOOD, tamperA=drop_f0, tamperB=drop_f0_b)
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["decision"]["degenerate_check"].split(":")[0], "not possible (no valid F0 round)")
        self.assertEqual(res["verdict"], "PASS")                            # continues
        self.assertEqual(sorted(res["dropped_arm_rounds"]), [1, 2, 3, 4])

    def test_f0_or_n3_only_fault_drops_that_arm_for_that_round(self):
        def tamper(raw):
            p_result(raw, 1, "F0", alive_after=False)
            p_result(raw, 2, "N3", status="BOOT_FAIL", reason="x")
        a, b = self.both(GOOD, tamperA=tamper)
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["dropped_arm_rounds"], {1: ["F0"], 2: ["N3"]})
        self.assertEqual(res["n_valid_rounds"], 4)
        pooled_rounds = res["decision"]["first_table"]["per_round"]
        self.assertNotIn("F0", pooled_rounds[0])
        self.assertIn("F0", pooled_rounds[1])


class TestPOnlyFaultKinds(Synth):
    def fault(self, tamper, rnd=1):
        a, b = self.both(GOOD, tamperA=tamper)
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT", res.get("reason"))
        return res

    def test_server_death(self):
        res = self.fault(lambda raw: p_result(raw, 1, "P", alive_at_end=False))
        self.assertTrue(any("server_death" in x for x in res["rounds"][0]["validity"]["p_faults"]))

    def test_hang_requests_still_alive_after_abort(self):
        res = self.fault(lambda raw: p_cell(raw, 1, 0, "P", unjoined=3))
        self.assertTrue(any(x.startswith("hang") for x in res["rounds"][0]["validity"]["p_faults"]))

    def test_hang_metrics_probe_fails_while_the_process_is_alive(self):
        res = self.fault(lambda raw: p_cell(raw, 1, 0, "P", metrics1={"error": "TimeoutError: timed out"}))
        self.assertTrue(any(x.startswith("hang") for x in res["rounds"][0]["validity"]["p_faults"]))

    def test_unfinished_over_one_percent(self):
        a, b = self.both(Spec(deltas=[0.08] * 4, unfinished={(0, "P"): 2}))
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
        self.assertTrue(any(x.startswith("unfinished") for x in res["rounds"][0]["validity"]["p_faults"]))

    def test_unfinished_at_exactly_one_percent_is_not_a_fault(self):
        nb = [100] * 4
        with mock.patch.dict(V.WINDOW_N, dict(zip(V.WINDOWS, nb))):
            res = self.cmp(Spec(deltas=[0.08] * 4, unfinished={(0, "P"): 1}, n_by_round=nb))
        self.assertNotEqual(res["verdict"], "FAIL_ENGINE_FAULT")

    def test_an_external_termination_in_a_p_window_is_not_scored_against_p(self):
        """The runner turns SIGTERM into arm status TERMINATED and RUN_DONE status TERMINATED with no cell for the interrupted arm: the Job is unusable, nobody is scored.  A hang is different: it needs
        server-side evidence in the cell (request threads alive after abort_all, a failed /metrics probe while the process lives), which a SIGTERM never produces."""
        def timeout(raw):
            shutil_rmtree(raw / "boots" / "R3_P" / "cells")
            p_result(raw, 3, "P", status="TERMINATED", reason="SIGTERM from outside the Job while this arm was running", alive_after=None)
            for r in (3, 4):
                for arm in ("N6", "F0", "N3"):
                    if (r, arm) != (3, "N6") and r == 4:
                        pass
            edit_json(raw / "RUN_DONE.json", status="TERMINATED")
        a, b = self.both(GOOD, tamperB=timeout)
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "NO_COMPARISON")
        self.assertIn("terminated", res["reason"].lower() + json.dumps(res["jobs"]["B"]["problems"]).lower())
        self.assertNotEqual(res["verdict"], "FAIL_ENGINE_FAULT")

    def test_status_terminated_arm_alone_is_a_boot_class_finding_not_a_window_fault(self):
        a, b = self.both(GOOD, tamperB=lambda raw: (shutil_rmtree(raw / "boots" / "R3_P" / "cells"), p_result(raw, 3, "P", status="TERMINATED", alive_after=None)))
        R = A.build_rounds(A.load_job(b, "B"), A.slo_params(), with_metrics=False)[0]
        self.assertEqual(R["validity"]["status"], "void")


def shutil_rmtree(p):
    import shutil
    shutil.rmtree(p, ignore_errors=True)


class TestPlatformEvidence(Synth):
    def one(self, tamper, expect_void=True):
        a, b = self.both(GOOD, tamperA=tamper)
        return A.compare(a, b, boot_reps=10)

    def test_gpu_lost_voids_instead_of_failing_p(self):
        def t(raw):
            p_result(raw, 1, "P", alive_after=False, gpu_probe={"rc": 9, "out": "Unable to determine the device handle for GPU 0: GPU is lost"})
        res = self.one(t)
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")
        self.assertEqual(res["void_rounds"], [1])
        self.assertTrue(any("platform evidence" in x for x in res["rounds"][0]["validity"]["void_reasons"]))

    def test_xid_in_dmesg_voids(self):
        res = self.one(lambda raw: p_result(raw, 1, "P", alive_after=False, dmesg_xid="NVRM: Xid (PCI:0000:00:04): 79, GPU has fallen off the bus."))
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")

    def test_xid_in_the_server_log_voids(self):
        def t(raw):
            p_result(raw, 1, "P", alive_after=False)
            f = raw / "boots" / "R1_P" / "server.log"
            f.write_text(f.read_text() + "NVRM: Xid 94 contained ECC error\\n")
        self.assertEqual(self.one(t)["verdict"], "NO_VERDICT_INVALID_ROUNDS")

    def test_no_evidence_is_an_engine_fault(self):
        self.assertEqual(self.one(lambda raw: p_result(raw, 1, "P", alive_after=False, gpu_probe={"rc": 0, "out": "GPU 0: NVIDIA A100"}, dmesg_xid=""))["verdict"], "FAIL_ENGINE_FAULT")

    def test_evidence_without_a_fault_changes_nothing(self):
        self.assertEqual(self.one(lambda raw: p_result(raw, 1, "P", dmesg_xid="NVRM: Xid 31"))["verdict"], "PASS")


class TestReplacement(Synth):
    def test_replacing_a_void_job_is_allowed_and_listed(self):
        old = Path(self.tmp) / "old_B"
        a, b = self.both(GOOD)
        import shutil
        shutil.copytree(b.parent, old)
        edit_json(old / "raw" / "boots" / "R3_N6" / "result.json", alive_after=False)             # the replaced attempt had a void round (N6 fault)
        seal(old / "raw")
        res = A.compare(a, b, boot_reps=10, replaced={"B": [old / "raw"]})
        self.assertEqual(res["verdict"], "PASS")
        roles = [(x["role"], x.get("void")) for x in res["attempts"]["B"]]
        self.assertEqual(roles, [("replaced", True), ("counted", None)])

    def test_replacing_a_valid_job_is_refused(self):
        a, b = self.both(GOOD)
        res = A.compare(a, b, boot_reps=10, replaced={"B": [b]})
        self.assertEqual(res["verdict"], "NO_COMPARISON")
        self.assertIn("void reason", res["reason"])

    def test_replacing_a_job_with_a_p_fault_is_refused_and_the_label_stands(self):
        import shutil
        a, b = self.both(GOOD)
        old = Path(self.tmp) / "old_B"
        shutil.copytree(b.parent, old)
        edit_json(old / "raw" / "boots" / "R3_P" / "result.json", alive_after=False)
        seal(old / "raw")
        res = A.compare(a, b, boot_reps=10, replaced={"B": [old / "raw"]})
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
        self.assertIn("never replaced", res["reason"])


class TestFirstTableAndOutput(Synth):
    def test_first_table_has_ttft_joint_goodput_side_by_side(self):
        res = self.cmp(GOOD)
        t = res["first_table"]
        self.assertEqual(t["columns"], ["ttft", "joint", "goodput"])
        for arm in V.ARMS:
            self.assertEqual(sorted(t["pooled"][arm]), ["goodput", "joint", "ttft"])
        self.assertEqual(sorted(t["pooled"]["delta_P_minus_N6_pp"]), ["goodput", "joint", "ttft"])
        self.assertAlmostEqual(t["pooled"]["delta_P_minus_N6_pp"]["ttft"], res["decision"]["delta_pooled_requests_pp_descriptive"], places=9)

    def test_cli_prints_the_table_before_the_verdict(self):
        a, b = self.both(GOOD)
        buf = io.StringIO()
        with redirect_stdout(buf):
            A.main(["compare", "--job-a", str(a), "--job-b", str(b), "--boot-reps", "10"])
        out = buf.getvalue().splitlines()
        self.assertTrue(out[0].startswith("pooled") and "TTFT" in out[0] and "joint" in out[0] and "goodput" in out[0])
        self.assertIn("verdict", out[-1])
        self.assertLess([i for i, x in enumerate(out) if "P - N6" in x][0], len(out) - 1)


class TestSimReferences(unittest.TestCase):
    FILE = PE / "SV_SIM_REFS_2026-12-15.json"

    def test_committed_references_reproduce_section_9(self):
        d = json.loads(self.FILE.read_text())
        p = d["pooled"]
        self.assertEqual([round(p[a]["ttft_attain"], 3) for a in ("F0", "N3", "N6", "P")], [0.774, 0.824, 0.831, 0.881])
        self.assertAlmostEqual(p["delta_P_minus_N6_joint_pp"], 0.5, delta=0.1)                            # "joint about +0.5 pp"
        self.assertEqual((round(p["N6"]["goodput_attain"], 3), round(p["P"]["goodput_attain"], 3)), (0.767, 0.756))
        self.assertEqual(sorted(d["per_window"]), ["0", "16", "24", "8"])
        self.assertAlmostEqual(p["delta_P_minus_N6_ttft_pp"], 5.0, delta=0.1)

    @unittest.skipUnless((Path.home() / "Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results/preempt_runs").exists()
                         and (Path.home() / "Experiments/KISTI/data_staging/mooncake/conversation_trace.jsonl").exists(), "needs the Job 3 raw tree and the trace")
    def test_script_regenerates_the_committed_file(self):
        import sv_sim_refs as SR
        new = SR.build()
        old = json.loads(self.FILE.read_text())
        self.assertEqual(json.dumps(new["pooled"], sort_keys=True), json.dumps(old["pooled"], sort_keys=True))

    def test_transfer_check_flags_a_break(self):
        sim = json.loads(self.FILE.read_text())
        rounds = []
        for k in V.WINDOWS:
            n = sim["per_window"][str(k)]["F0"]["n"]
            met = {a: {"n": n, "ok_ttft": round(sim["per_window"][str(k)][a]["ttft_attain"] * n)} for a in V.ARMS}
            rounds.append({"round": k, "k": k, "met": met})
        ok = A.sim_compare(rounds, sim, [4.0, 6.0])
        self.assertFalse(ok["transfer_broken"])
        self.assertAlmostEqual(ok["pooled"]["F0"]["diff_pp"], 0.0, delta=0.2)
        self.assertIn("F0_vs_job3_measured", ok["per_window"]["0"])
        bad = [dict(r, met=dict(r["met"], P={"n": r["met"]["P"]["n"], "ok_ttft": int(0.7 * r["met"]["P"]["n"])})) for r in rounds]
        self.assertTrue(A.sim_compare(bad, sim, [4.0, 6.0])["transfer_broken"])                          # P pooled more than 5 pp from the simulator
        outside = A.sim_compare(rounds, sim, [-3.0, 2.0])                                                  # simulator delta outside the serving (a) interval
        self.assertTrue(outside["transfer_broken"])


if __name__ == "__main__":
    unittest.main()
