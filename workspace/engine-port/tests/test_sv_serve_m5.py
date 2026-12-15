"""Audit r1 (M5) tests of the serving harness: thresholds either side of the limits, one test per fault string / validity check, the measurement path end to end through the REAL
run_job / run_arm / run_window / replay with a stub client, runner behaviour (flush, SIGTERM, event log copy, return code), and the descriptive outputs."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
sys.path.insert(0, str(ENG / "tests"))
import sv_spec as V  # noqa: E402
import sv_analyze as A  # noqa: E402
import sv_runner as R  # noqa: E402
import ps_metrics as M  # noqa: E402
import pf_runner as PFR  # noqa: E402
import xt_runner as XR  # noqa: E402
import test_sv_serve as TS  # noqa: E402
from test_sv_serve import Spec, Synth, make_job, seal, echo_for, FakeServer  # noqa: E402

TRACE = Path(os.environ.get("PS_TRACE", str(Path.home() / "Experiments/KISTI/data_staging/mooncake/conversation_trace.jsonl")))


def edit_json(path, **kv):
    j = json.loads(Path(path).read_text())
    j.update(kv)
    Path(path).write_text(json.dumps(j))


class TestRegisteredConstants(unittest.TestCase):
    """Literal values: a changed constant must fail here (the audit's constant mutations)."""

    def test_literals(self):
        self.assertEqual((V.RATE, V.CELL_S, V.DRAIN_S, V.N_WIN), (0.4394, 600.0, 300.0, 32))
        self.assertEqual((V.PASS_DELTA_PP, V.CLASS_LOSS_PP, V.GUARD_LOSS_PP), (3.0, 3.0, 3.0))
        self.assertEqual((V.CLASS_MIN_N, V.MISSING_MAX, V.DEGENERATE_LO, V.DEGENERATE_HI), (100, 0.01, 0.10, 0.95))
        self.assertEqual(V.WINDOWS, (0, 8, 16, 24))
        self.assertEqual(V.SEED_BOOT, 20261215)
        self.assertAlmostEqual(V.T975_DF3, 3.1824463, places=6)
        self.assertEqual(V.ENGINE_DIGEST_PREEMPT[:8], "8a1443fc")

    def test_arm_env_literals_and_full_echo(self):
        self.assertEqual(V.ARM_ENV["P"], {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_THETA_P": "4.0", "PDMUX_PREEMPT_THETA_G": "0.1", "PDMUX_PREEMPT_TAU": "0", "PDMUX_PREEMPT_MAX_PARKED": "1"})
        self.assertEqual(V.ARM_ENV["N6"], {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_THETA_G": "0.1", "PDMUX_PREEMPT_TAU": "0"})
        for arm, mode in (("N3", "Pb"), ("N6", "N6"), ("P", "Pd")):
            e = V.expected_echo(arm)
            self.assertEqual(e["mode"], mode)
            self.assertEqual(sorted(e), sorted(["mode", "pb", "gate", "theta_p", "tau", "max_parked", "theta_g", "b1", "b2", "c0", "tpot", "slo_k", "slo_t_min", "floor_points"]))
        self.assertEqual(V.expected_echo("N3")["max_parked"], 0)
        self.assertIsNone(V.expected_echo("F0"))


class TestThresholds(Synth):
    def test_gain_limit_either_side_of_3pp_and_unresolved_band(self):
        up = self.cmp(Spec(deltas=[4 / 120, 4 / 120, 3 / 120, 4 / 120]))          # mean 3.125 pp: gain
        mid = self.cmp(Spec(deltas=[3 / 120, 3 / 120, 3 / 120, 4 / 120]))         # mean 2.917 pp, t upper ~3.6 pp: not met but not excluded
        down = self.cmp(Spec(deltas=[3 / 120] * 4))                               # mean 2.5 pp, upper 2.5 pp < 3: no gain
        self.assertAlmostEqual(up["decision"]["delta_mean_pp"], 100 * 15 / 480, places=3)
        self.assertEqual(up["verdict"], "PASS")
        self.assertAlmostEqual(mid["decision"]["delta_mean_pp"], 100 * 13 / 480, places=3)
        self.assertGreaterEqual(mid["decision"]["t_ci_df3_pp"][1], 3.0)
        self.assertEqual(mid["verdict"], "UNRESOLVED")
        self.assertLess(down["decision"]["t_ci_df3_pp"][1], 3.0)
        self.assertEqual(down["verdict"], "FAIL_NO_GAIN")

    def test_gain_label_at_the_upper_bound_limit(self):
        self.assertEqual(A.gain_label(False, 2.999), "FAIL_NO_GAIN")
        self.assertEqual(A.gain_label(False, 3.0), "UNRESOLVED")
        self.assertEqual(A.gain_label(True, -1.0), "GAIN")
        self.assertFalse(A.rule_gain(2.999, [0.1, 5.0]))
        self.assertTrue(A.rule_gain(3.0, [0.001, 5.0]))
        self.assertFalse(A.rule_gain(3.0, [0.0, 5.0]))                            # lower bound must be > 0

    def test_lower_bound_condition(self):
        res = self.cmp(Spec(deltas=[0.10, 0.10, 0.10, -0.05]))                    # mean 6.25 pp but lower < 0, upper >= 3
        self.assertGreaterEqual(res["decision"]["delta_mean_pp"], 3.0)
        self.assertLessEqual(res["decision"]["t_ci_df3_pp"][0], 0)
        self.assertEqual(res["verdict"], "UNRESOLVED")

    def _class_loss_pp(self, m, nb=None, late=("XL",)):
        nb = nb or [TS.N_REQ] * 4
        with mock.patch.dict(V.WINDOW_N, dict(zip(V.WINDOWS, nb))):
            return self.cmp(Spec(deltas=[0.20] * 4, lose_count={"XL": m}, late_classes=late, n_by_round=nb))

    def test_class_ttft_loss_limit_either_side(self):
        loss = {m: self._class_loss_pp(m) for m in range(0, 10)}
        pp_ = {m: r["decision"]["class"]["XL"]["ttft_loss_pp"] for m, r in loss.items()}
        first_over = min(m for m, v in pp_.items() if v > 3.0)
        self.assertGreaterEqual(first_over, 1)
        under, over = loss[first_over - 1], loss[first_over]
        self.assertLessEqual(pp_[first_over - 1], 3.0)
        self.assertEqual(under["verdict"], "PASS")
        self.assertEqual(over["verdict"], "FAIL_CLASS_LOSS")
        self.assertEqual(over["decision"]["decode_loss_fail_classes_joint"], [])             # XL joint is 0 in both arms: only the TTFT rule fired

    def test_class_min_n_100_vs_99(self):
        for nb, eligible, verdict in (([100] * 4, True, "FAIL_CLASS_LOSS"), ([100, 100, 100, 99], False, "PASS")):
            res = self._class_loss_pp(8, nb)
            xl = res["decision"]["class"]["XL"]
            self.assertEqual(xl["n"], sum(len([i for i in range(n) if i % 4 == 3]) for n in nb))
            self.assertEqual(xl["eligible"], eligible, nb)
            self.assertEqual(res["verdict"], verdict, (nb, res["decision"]["ttft_class_loss_fail"], xl["ttft_loss_pp"]))
            if not eligible:
                self.assertGreater(xl["ttft_loss_pp"], 3.0)                                  # the loss exists; an ineligible class has no protection, the value is only reported

    def test_missing_limit_1pct_exact(self):
        nb = [100] * 4
        with mock.patch.dict(V.WINDOW_N, dict(zip(V.WINDOWS, nb))):
            ok1 = self.cmp(Spec(deltas=[0.08] * 4, unfinished={(0, "P"): 1}, n_by_round=nb))
            bad2 = self.cmp(Spec(deltas=[0.08] * 4, unfinished={(0, "P"): 2}, n_by_round=nb))
        self.assertTrue(ok1["rounds"][0]["validity"]["valid"])          # 1 of 100 = exactly 1 %: allowed (limit is "> 1 %")
        self.assertFalse(bad2["rounds"][0]["validity"]["valid"])
        self.assertEqual(bad2["verdict"], "FAIL_ENGINE_FAULT")           # >1 % unfinished in P alone is an engine fault, not a void round

    def test_overall_guardrail_limit_either_side(self):
        under = self.cmp(Spec(deltas=[0.08] * 4, dec_late_p=0.01))       # 2 of 120 late requests: 1.67 pp
        over = self.cmp(Spec(deltas=[0.08] * 4, dec_late_p=0.02))        # 4 of 120: 3.33 pp
        self.assertLessEqual(under["decision"]["decode_loss_overall_pp"], 3.0)
        self.assertGreater(over["decision"]["decode_loss_overall_pp"], 3.0)
        self.assertEqual(under["verdict"], "PASS")
        self.assertEqual(over["verdict"], "FAIL_GUARDRAIL")

    def test_class_joint_guardrail_fires_when_overall_is_fine(self):
        a, b = self.both(Spec(deltas=[0.04] * 4))
        import gzip
        for raw in (a, b):
            for f in raw.glob("boots/R*_P/cells/*/requests.jsonl.gz"):
                rows = [json.loads(x) for x in gzip.open(f, "rt")]
                for r in rows:
                    if int(r["request_id"].split("r")[-1]) % 40 == 0:                  # 3 S requests per round (12 pooled, ~2 more than the TTFT flips gain): P's tokens are late
                        r["chunks_ms"] = [[c[0] + j * 200.0, c[1]] for j, c in enumerate(r["chunks_ms"])]
                with gzip.open(f, "wt") as fh:
                    for r in rows:
                        fh.write(json.dumps(r) + "\n")
            seal(raw)
        res = A.compare(a, b, boot_reps=10)
        d = res["decision"]
        self.assertEqual(d["decode_loss_fail_classes_joint"], ["S"])
        self.assertFalse(d["decode_loss_fail_overall"])                                    # overall unconditional loss ~1.7 pp
        self.assertEqual(res["verdict"], "FAIL_GUARDRAIL")
        self.assertIn("S", d["decode_loss_unconditional_class_values_pp"])                 # the old per-class value is still reported


FAULT_STRINGS = [("memory leak detected", "leak"), ("Traceback (most recent call last)", "server_exception"), ("Scheduler hit an exception", "server_exception"),
                 ("CUDA out of memory", "kv_overalloc"), ("NotImplementedError", "server_exception"), ("AssertionError", "server_exception"), ("Prefill out of memory", "kv_overalloc")]


def _fault_after_window_test(s, kind):
    def test(self):
        def tamper(raw):
            f = raw / "boots" / "R2_P" / "server.log"
            f.write_text(f.read_text() + f"[2026-12-15 10:00:00.000] {s}\n")          # after the window start; result.json keeps leak_hits = 0: the analyzer must find it itself
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=tamper)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")                          # P alone, after the window started
        self.assertEqual(res["p_fault_rounds"], [2])
        self.assertTrue(any(p.startswith(kind) for p in res["rounds"][1]["validity"]["p_faults"]), res["rounds"][1]["validity"]["p_faults"])
    return test


def _fault_before_window_test(s, kind):
    def test(self):
        def tamper(raw):
            f = raw / "boots" / "R2_P" / "server.log"
            cj = raw / "boots" / "R2_P" / "cells" / "w8" / "cell.json"
            pre = f"[2026-12-15 09:00:00.000] {s}\n"
            f.write_text(pre + f.read_text())
            c = json.loads(cj.read_text())
            c["log_bytes"] = [c["log_bytes"][0] + len(pre.encode()), c["log_bytes"][1] + len(pre.encode())]
            cj.write_text(json.dumps(c))
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=tamper)
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")                  # before the window: boot failure of the arm, the round is void (not a P failure)
        self.assertEqual(res["void_rounds"], [2])
    return test


class TestFaultStrings(Synth):
    pass


for _i, (_s, _k) in enumerate(FAULT_STRINGS):
    setattr(TestFaultStrings, f"test_after_window_{_i}_{_s.split()[0].lower()}", _fault_after_window_test(_s, _k))
    setattr(TestFaultStrings, f"test_before_window_{_i}_{_s.split()[0].lower()}", _fault_before_window_test(_s, _k))


class TestValidityChecks(Synth):
    def one(self, tamper, needle, arm="P"):
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=tamper)
        self.assertEqual(res["n_valid_rounds"], 3, res.get("reason"))
        probs = res["rounds"][0]["validity"]["per_arm"][arm] + res["rounds"][0]["validity"]["problems"]
        self.assertTrue(any(needle in p for p in probs), (needle, probs))

    def cell(self, raw, arm="P", **kv):
        edit_json(raw / "boots" / f"R1_{arm}" / "cells" / "w0" / "cell.json", **kv)

    def test_failed_flush_voids_the_cell(self):
        self.one(lambda raw: self.cell(raw, flush={"ok": False, "status": 400}), "flush_cache")

    def test_rate_mismatch(self):
        self.one(lambda raw: self.cell(raw, rate=0.5), "rate")

    def test_cell_s_mismatch(self):
        self.one(lambda raw: self.cell(raw, cell_s=60), "cell_s")

    def test_drain_s_mismatch(self):
        self.one(lambda raw: self.cell(raw, drain_s=0), "drain_s")

    def test_only_five_requests_planned_and_recorded(self):
        self.one(lambda raw: self.cell(raw, n_sent_planned=5), "planned")

        def cut(raw):
            import gzip
            f = raw / "boots" / "R1_P" / "cells" / "w0" / "requests.jsonl.gz"
            rows = [json.loads(x) for x in gzip.open(f, "rt")][:5]
            with gzip.open(f, "wt") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        self.one(cut, "recorded")

    def test_pool_size_differs_between_arms(self):
        def pool(raw):
            j = json.loads((raw / "boots" / "R1_N3" / "boot.json").read_text())
            j["facts"]["max_total_num_tokens"] = 1000
            (raw / "boots" / "R1_N3" / "boot.json").write_text(json.dumps(j))
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=pool)
        self.assertTrue(any("max_total_num_tokens" in p for p in res["rounds"][0]["validity"]["problems"]))

    def test_server_died_in_window(self):
        self.one(lambda raw: edit_json(raw / "boots" / "R1_P" / "result.json", alive_after=False), "died")
        self.one(lambda raw: edit_json(raw / "boots" / "R1_P" / "result.json", alive_at_end=False), "died")

    def test_send_lateness(self):
        def late(raw):
            import gzip
            f = raw / "boots" / "R1_P" / "cells" / "w0" / "requests.jsonl.gz"
            rows = [json.loads(x) for x in gzip.open(f, "rt")]
            rows[3]["t_send_ns"] += int(5e9)
            with gzip.open(f, "wt") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        self.one(late, "lateness")

    def test_retry_directory_used_and_first_attempt_kept(self):
        def retry(raw):
            d, d1 = raw / "boots" / "R1_P", raw / "boots" / "R1_P.attempt1"
            shutil.copytree(d, d1)
            edit_json(d / "result.json", status="BOOT_FAIL", reason="DIED", alive_after=False)
            for p in (d / "cells", d / "mode_check.json"):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=retry)
        self.assertEqual(res["n_valid_rounds"], 4)                       # the attempt1 directory was used
        a, b = self.both(Spec(deltas=[0.08] * 4))
        self.assertEqual(json.loads((a / "boots" / "R1_P" / "result.json").read_text())["status"], "OK")   # an OK first attempt is never replaced

    def test_full_echo_inactive_fields_and_service_model(self):
        def theta(raw):                                                   # theta_g of N3 is unused by the policy but must still equal the registered value
            f = raw / "boots" / "R1_N3" / "preempt_events.jsonl"
            e = json.loads(f.read_text().splitlines()[0])
            e["config"]["theta_g"] = 9.0
            f.write_text(json.dumps(e) + "\n")
        self.one(theta, "theta_g", arm="N3")

        def floor(raw):
            f = raw / "boots" / "R1_P" / "preempt_events.jsonl"
            lines = [json.loads(x) for x in f.read_text().splitlines()]
            lines[0]["config"]["floor_points"] = [[1024.0, 1.0], [2048.0, 2.0]]
            f.write_text("".join(json.dumps(x) + "\n" for x in lines))
        self.one(floor, "floor_points")

        def b1(raw):
            f = raw / "boots" / "R1_N6" / "preempt_events.jsonl"
            e = json.loads(f.read_text().splitlines()[0])
            e["config"]["b1"] = 0.5
            f.write_text(json.dumps(e) + "\n")
        self.one(b1, "b1", arm="N6")

    def test_theta_p_dropped_from_p_echo(self):
        def drop(raw):
            f = raw / "boots" / "R1_P" / "preempt_events.jsonl"
            lines = [json.loads(x) for x in f.read_text().splitlines()]
            lines[0]["config"]["theta_p"] = 0.4
            f.write_text("".join(json.dumps(x) + "\n" for x in lines))
        self.one(drop, "theta_p")


class TestDescriptive(Synth):
    def test_joint_class_goodput_deltas_and_sim_refs_do_not_change_the_label(self):
        spec = Spec(deltas=[9 / 120, 10 / 120, 9 / 120, 10 / 120])
        res = self.cmp(spec)
        d = res["decision"]["descriptive"]
        self.assertEqual(sorted(d["class_losses_pp_P_vs_N6"]), ["L", "M", "S", "XL"])
        self.assertIn("joint_strict_loss_pp", d["class_losses_pp_P_vs_N6"]["S"])
        for k in ("ttft", "goodput", "joint_strict", "joint_asdef", "dec"):
            self.assertIn("delta_P_minus_N6_pooled_pp", d["overall"][k])
            self.assertEqual(len(d["overall"][k]["per_round_delta_pp"]), 4)
        self.assertEqual(res["verdict"], "PASS")
        sim = d["sim_reference"]
        self.assertTrue(sim["available"])
        self.assertEqual(sorted(sim["per_window"]), ["0", "16", "24", "8"])
        self.assertEqual(sorted(sim["pooled"]), ["F0", "N3", "N6", "P", "delta_P_minus_N6_pp"])
        # the label is independent of the descriptive block: no sim file -> same verdict
        with mock.patch.object(A, "load_sim_refs", lambda: None):
            self.assertEqual(self.cmp(spec)["verdict"], "PASS")

    def test_substrate_and_power_cap_events(self):
        def snaps(raw):
            for d in (raw / "boots").glob("R*_*"):
                reason = "0x0000000000000004" if d.name.endswith("_P") else "0x0000000000000000"
                (d / "clk_snapshots.json").write_text(json.dumps([{"at": "boot_start", "rows": [f"0, GPU-abc-123, NVIDIA A100-SXM4-80GB, 580.178.04, 1410 MHz, 1410 MHz, 90 W, 400 W, 400 W, 40, {reason}"]}]))
            (raw / "substrate_gpu.csv").write_text("uuid, name\nGPU-abc-123, NVIDIA A100-SXM4-80GB\n")
            (raw / "substrate_host.txt").write_text("host-1\n")
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=snaps)
        s = res["substrate"]["A"]
        self.assertEqual(s["uuids"], ["GPU-abc-123"])
        self.assertEqual(s["drivers"], ["580.178.04"])
        self.assertEqual(s["host"], "host-1")
        self.assertEqual(s["throttle_snapshots"]["sw_power_cap_0x4"], 2)          # one P boot per round
        self.assertEqual(s["per_arm_power_cap"]["R1_P"], 1)
        json.dumps(res, default=str)

    def test_host_s_per_prefill_batch_in_counters(self):
        a, b = self.both(Spec(deltas=[0.08] * 4))
        rd = V.plan("A")["rounds"][0]
        c = A.counters(A.load_arm(a, rd, "P"), rd)
        self.assertEqual(c["n_prefill_batches_in_window"], 1)
        self.assertAlmostEqual(c["host_s_per_prefill_batch"], c["host_s"] / 1)
        self.assertIsNotNone(c["host_s_per_controller_iter"])


# ------------------------------------------------------------------ runner behaviour --------------------------------------------------------------
class FlushFailClient:
    def __init__(self, fail_flush=False):
        self.fail_flush = fail_flush
        self.calls = []

    def post_path(self, port, path, body, timeout=60.0):
        self.calls.append(path)
        return (400 if (self.fail_flush and path == "/flush_cache") else 200), b""

    def get(self, port, path, timeout=30.0):
        return ""

    def stream_ts(self, port, body, timeout=0, keep_ids=False):
        raise AssertionError("no request may be sent")


class TestRunnerBehaviour(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.servers = []

    def ctx(self, **kw):
        def spawn(name, argv, env, log_path, stamp_path):
            s = FakeServer(log_path, env)
            self.servers.append((s, env))
            return s
        c = R.make_ctx("py", str(self.tmp / "cache"), base_env={"PATH": "/bin"}, spawn=spawn, run_cmd=lambda argv, timeout=60: (0, "/opt/pdmux/sglang_engine_dev/python/sglang/__init__.py"),
                       sleep=lambda s: None, **kw)
        c.events_dir = str(self.tmp / "localev")
        return c

    def patches(self, **over):
        def warm(ctx_, boot, bdir):
            self.servers[-1][0].emit_boot()
            return {"status": "OK"}
        base = {"warm_step": warm, "idle_step": lambda *a, **k: {}, "smi_snapshot": lambda ctx_: {"rows": []}}
        base.update(over)
        ps = [mock.patch.object(PFR, k, v) for k, v in base.items()]
        ps += [mock.patch.object(XR, "wait_ready", lambda ctx_, ss, timeout=0: ""),
               mock.patch.object(R.V, "window", lambda rows, stats, k: {"trace_hash": V.WINDOW_HASH[k], "requests": [0] * V.WINDOW_N[k]}),
               mock.patch.object(R.PT, "build_requests", lambda w, store: []),
               mock.patch.object(R.PT, "spread", lambda r: r), mock.patch.object(R.PT, "load_trace", lambda p: []), mock.patch.object(R.PT, "trace_stats", lambda r: {}),
               mock.patch.object(R, "preflight", lambda *a, **k: {"problems": []})]
        return ps

    def go(self, ctx, over=None, job="A"):
        ps = self.patches(**(over or {}))
        for p in ps:
            p.start()
        try:
            return R.run_job(ctx, self.tmp / "raw", job, "trace")
        finally:
            for p in ps:
                p.stop()

    def test_failed_flush_skips_the_window_and_marks_the_arm(self):
        ctx = self.ctx(client=FlushFailClient(fail_flush=True))
        rc = self.go(ctx, {"flush_cache": lambda c: {"ok": False, "status": 400, "tries": 4}})
        done = json.loads((self.tmp / "raw" / "RUN_DONE.json").read_text())
        self.assertEqual(rc, R.EXIT_ABORT)
        self.assertTrue(all(b["status"] == "FLUSH_FAIL" for b in done["boots"]), done["boots"])
        cj = json.loads(next((self.tmp / "raw" / "boots" / "R1_F0" / "cells").glob("*/cell.json")).read_text())
        self.assertEqual(cj["skipped"], "FLUSH_FAIL")
        self.assertFalse((self.tmp / "raw" / "boots" / "R1_F0" / "cells" / "w0" / "requests.jsonl.gz").exists())

    def test_event_log_written_locally_and_copied_at_stop(self):
        ctx = self.ctx()
        calls = []
        orig = R.arm_env

        def spy(ctx_, arm, events_path, cache):
            calls.append(events_path)
            return orig(ctx_, arm, events_path, cache)
        with mock.patch.object(R, "arm_env", spy):
            with mock.patch.object(R, "sv_replay", lambda *a, **k: {"records": [], "aborted": 0, "unjoined": 0, "t_start_ns": 0, "wall_ref": {"perf_ns": 0, "wall_s": 0.0}}):
                self.go(ctx, {"flush_cache": lambda c: {"ok": True}, "scrape": lambda c: {}})
        self.assertTrue(all(p.startswith(str(self.tmp / "localev")) for p in calls), calls)       # scheduler writes on the local disk, not in the raw tree
        self.assertTrue((self.tmp / "raw" / "boots" / "R1_P" / "preempt_events.jsonl").exists())   # copied when the server stopped
        self.assertFalse((self.tmp / "raw" / "boots" / "R1_F0" / "preempt_events.jsonl").exists())  # F0: no controller, no file
        self.assertNotIn(str(self.tmp / "raw"), "".join(calls))

    def test_sigterm_stops_server_and_writes_run_done_terminated_with_progress(self):
        ctx = self.ctx()
        R.install_term_handler()
        old = signal.getsignal(signal.SIGTERM)
        n = {"i": 0}

        def window(ctx_, boot, bdir, rd, w, store):
            n["i"] += 1
            if n["i"] == 3:
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.5)
            (bdir / "cells" / f"w{rd['k']}").mkdir(parents=True, exist_ok=True)
            return {"n_requests": 1, "aborted_at_drain": 0}
        try:
            with mock.patch.object(R, "run_window", window):
                rc = self.go(ctx)
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
        self.assertEqual(rc, R.EXIT_TERMINATED)
        done = json.loads((self.tmp / "raw" / "RUN_DONE.json").read_text())
        self.assertEqual(done["status"], "TERMINATED")
        self.assertEqual(len([b for b in done["boots"] if b["status"] == "OK"]), 2)          # arms finished before the signal are kept
        self.assertTrue((self.tmp / "raw" / "PROGRESS.json").exists())
        self.assertTrue(all(not s.alive() for s, _ in self.servers))                          # every server, including the interrupted one, was stopped
        res3 = json.loads((self.tmp / "raw" / "boots" / "R1_P" / "result.json").read_text())
        self.assertEqual(res3["status"], "TERMINATED")
        self.assertFalse((self.tmp / "raw" / "boots" / "R1_P" / V.ARM_SUMS).exists())             # the interrupted arm is not sealed, the finished ones are
        self.assertEqual([A.arm_sums_state(self.tmp / "raw" / "boots" / b["boot_id"]) for b in done["boots"] if b["status"] == "OK"], ["ok", "ok"])
        self.assertEqual(A.load_job(self.tmp / "raw", "A")["valid"], False)

    def test_progress_after_each_arm(self):
        ctx = self.ctx()
        seen = []

        def window(ctx_, boot, bdir, rd, w, store):
            seen.append(json.loads((self.tmp / "raw" / "PROGRESS.json").read_text())["boots"].__len__() if (self.tmp / "raw" / "PROGRESS.json").exists() else 0)
            (bdir / "cells" / f"w{rd['k']}").mkdir(parents=True, exist_ok=True)
            return {"n_requests": 1, "aborted_at_drain": 0}
        with mock.patch.object(R, "run_window", window):
            self.go(ctx)
        self.assertEqual(seen, list(range(8)))


class TestRunnerDeathAndRetry(TestRunnerBehaviour):
    def test_server_dying_inside_the_window_is_recorded_as_not_alive(self):
        ctx = self.ctx()

        def window(ctx_, boot, bdir, rd, w, store):
            self.servers[-1][0]._alive = False                 # the server dies while the window runs
            (bdir / "cells" / f"w{rd['k']}").mkdir(parents=True, exist_ok=True)
            return {"n_requests": 1, "aborted_at_drain": 0}
        with mock.patch.object(R, "run_window", window):
            self.go(ctx)
        res = json.loads((self.tmp / "raw" / "boots" / "R1_F0" / "result.json").read_text())
        self.assertFalse(res["alive_after"])
        self.assertFalse(res["alive_at_end"])

    def test_boot_failure_is_retried_once_in_its_own_directory(self):
        ctx = self.ctx()
        calls = {"n": 0}

        def ready(ctx_, servers, timeout=0):
            calls["n"] += 1
            return "DIED:server:1" if calls["n"] == 1 else ""
        with mock.patch.object(R, "run_window", lambda *a, **k: {"n_requests": 1, "aborted_at_drain": 0}):
            ps = self.patches()
            for p_ in ps:
                p_.start()
            try:
                with mock.patch.object(XR, "wait_ready", ready):
                    R.run_job(ctx, self.tmp / "raw", "A", "trace")
            finally:
                for p_ in ps:
                    p_.stop()
        first = json.loads((self.tmp / "raw" / "boots" / "R1_F0" / "result.json").read_text())
        retry = json.loads((self.tmp / "raw" / "boots" / "R1_F0.attempt1" / "result.json").read_text())
        self.assertEqual(first["status"], "BOOT_FAIL")                  # the first attempt is kept, not overwritten
        self.assertEqual(retry["status"], "OK")
        done = json.loads((self.tmp / "raw" / "RUN_DONE.json").read_text())
        self.assertTrue(done["boots"][0]["retried"])


class TestJobScriptRc(unittest.TestCase):
    def test_no_job_time_limit(self):
        """User decision 2026-12-16: the registered runtime is a prediction, never enforced."""
        code = "\n".join(l for l in (PE / "sv_job.sh").read_text().splitlines() if not l.lstrip().startswith("#"))
        self.assertNotRegex(code, r"(?i)\btimeout\b|hard_?cap")
        self.assertFalse(hasattr(R.V, "HARDCAP_MIN"))

    def test_runner_return_code_is_the_job_return_code(self):
        d = tempfile.mkdtemp()
        cp = Path(d) / "workspace/engine-port/results/preempt_engine"
        shutil.copytree(PE, cp, ignore=shutil.ignore_patterns("__pycache__", "pg_runs", "pgu_runs", "sv_runs", "vessl"))
        (cp / "sv_runner.py").write_text("import sys\nsys.exit(17)\n")
        env = {"PATH": os.environ["PATH"], "PDMUX_JOB_NAME": "t", "PDMUX_SV_TEST_MODE": "1", "PDMUX_SV_TEST_RUN": "1", "PDMUX_SV_PART": "A", "PDMUX_SV_SUMMARY": d + "/s", "PDMUX_DATA": d + "/d"}
        r = subprocess.run(["bash", str(cp / "sv_job.sh")], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 17, r.stderr + r.stdout)
        (cp / "sv_runner.py").write_text("import sys, pathlib\nout = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\nout.mkdir(parents=True, exist_ok=True)\n(out / 'x').write_text('x')\nsys.exit(0)\n")
        r = subprocess.run(["bash", str(cp / "sv_job.sh")], env=dict(env, PDMUX_SV_SUMMARY=d + "/s2"), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)


# ------------------------------------------------------------------ end to end through the real measurement path --------------------------------------
K = 300


@unittest.skipUnless(TRACE.exists(), "needs the Mooncake trace (PS_TRACE)")
class TestEndToEndRealPath(unittest.TestCase):
    """Real run_job / run_arm / run_window / PFR.replay / warm_step / idle_step / flush_cache / scrape with a stub client and a 300x clock; then the real analyzer on the produced files."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        b0 = time.perf_counter_ns()
        now = lambda: b0 + (time.perf_counter_ns() - b0) * K        # noqa: E731
        cls.sent, cls.flush_before, cls.replay_args, cls.servers = [], [], [], []
        outer = cls

        class Client:
            def post_path(s, port, path, body, timeout=60.0):
                if path == "/flush_cache":
                    outer.flush_before.append(len(outer.sent))
                return 200, b""

            def get(s, port, path, timeout=30.0):
                return ""

            def stream_ts(s, port, body, timeout=0, keep_ids=False):
                srv = outer.servers[-1]
                if outer.mode_gate(srv):
                    srv.emit_boot()
                t = now()
                n = body["sampling_params"]["max_new_tokens"]
                f = t + 50_000_000
                ch = [(f + i * 30_000_000, i + 1) for i in range(n)]
                outer.sent.append((srv.log_path.parent.name, len(body["input_ids"]), n, body["sampling_params"]["ignore_eos"], body["sampling_params"]["temperature"]))
                return {"t0_ns": t, "chunks": ch, "first_ns": f, "end_ns": ch[-1][0], "retr": 0, "meta": {}, "out_ids": None, "finish": "length", "error": None}

        def spawn(name, argv, env, log_path, stamp_path):
            s = FakeServer(log_path, env)
            cls.servers.append(s)
            return s
        cls.mode_gate = staticmethod(lambda srv: srv.events and srv.mode is not None and "PDMUX_PREEMPT_CONFIG" in srv.env and not Path(srv.events).exists())
        cls.ctx = R.make_ctx("py", str(cls.tmp / "cache"), base_env={"PATH": "/bin"}, spawn=spawn, run_cmd=lambda argv, timeout=60: (0, "/opt/pdmux/sglang_engine_dev/python/sglang/__init__.py"),
                             sleep=lambda s: time.sleep(s / K), client=Client(), now_ns=now)
        cls.ctx.events_dir = str(cls.tmp / "localev")
        orig = R.sv_replay

        def spy(ctx, reqs, tag, cell_s, drain_s):
            cls.replay_args.append((tag, len(reqs), cell_s, drain_s))
            return orig(ctx, reqs, tag, cell_s, drain_s)
        cls.rc = {}
        with mock.patch.object(XR, "wait_ready", lambda *a, **k: ""), mock.patch.object(R, "sv_replay", spy), mock.patch.object(V, "SEND_LATE_MAX_S", 120.0), \
                mock.patch.object(A.V, "SEND_LATE_MAX_S", 120.0):
            for j in "AB":
                cls.rc[j] = R.run_job(cls.ctx, cls.tmp / j, j, str(TRACE))
                (cls.tmp / j / "engine_digest_patched.txt").write_text(f"sealed={V.ENGINE_DIGEST_PREEMPT} actual={V.ENGINE_DIGEST_PREEMPT} match=True\n")
                seal(cls.tmp / j)
            cls.res = A.compare(cls.tmp / "A", cls.tmp / "B", boot_reps=50)

    def test_run_finished_and_every_round_valid(self):
        self.assertEqual(self.rc, {"A": 0, "B": 0})
        self.assertEqual(self.res["n_valid_rounds"], 4, [r["validity"]["problems"][:3] for r in self.res["rounds"]])
        self.assertEqual(self.res["verdict"], "NO_VERDICT_DEGENERATE")               # the stub answers every request in 50 ms: F0 attains 100 % -> degenerate, as the rule says
        json.dumps(self.res, default=str)

    def test_registered_values_reach_the_replay(self):
        self.assertEqual(len(self.replay_args), 16)
        for tag, n, cell_s, drain_s in self.replay_args:
            k = int(tag.split(".w")[1])
            self.assertEqual((n, cell_s, drain_s), (V.WINDOW_N[k], 600.0, 300.0), tag)

    def test_cell_json_records_the_registered_values_and_hashes(self):
        for j in "AB":
            for cj in (self.tmp / j / "boots").glob("R*/cells/*/cell.json"):
                c = json.loads(cj.read_text())
                self.assertEqual((c["rate"], c["cell_s"], c["drain_s"], c["n_sent_planned"]), (0.4394, 600.0, 300.0, V.WINDOW_N[c["k"]]))
                self.assertEqual(c["trace_hash"], V.WINDOW_HASH[c["k"]])
                self.assertTrue(c["flush"]["ok"])

    def test_kernel_log_and_arm_checksums_are_recorded_for_every_arm(self):
        cells = sorted(self.tmp.rglob("cells/w*/cell.json"))
        self.assertEqual(len(cells), 16)
        for c in cells:
            j = json.loads(c.read_text())
            self.assertTrue({"dmesg0", "dmesg1", "gpu_pci"} <= set(j))
            self.assertEqual(A.arm_sums_state(c.parents[2]), "ok")

    def test_flush_happens_before_the_window_requests(self):
        # every flush call precedes the window's requests of that boot: the number of requests sent so far at each flush is the warm/idle count of that boot (never the window's)
        window_sizes = set(V.WINDOW_N.values())
        self.assertTrue(self.flush_before)
        per_boot = {}
        for boot, L, n, ie, T in self.sent:
            per_boot.setdefault(boot, []).append((L, n, ie, T))
        self.assertEqual(len(per_boot), 16)
        for boot, reqs in per_boot.items():
            self.assertTrue(all(ie and T == 0 for _, _, ie, T in reqs), boot)          # ignore_eos, temperature 0 for every request
            k = {0: 0, 1: 8, 2: 16, 3: 24}[int(boot[1]) - 1]
            self.assertEqual(sum(1 for r in reqs) - (4 + sum(S_ for S_ in __import__("pf_spec").IDLE_REPS.values())), V.WINDOW_N[k], boot)   # warm 4 + idle + window

    def test_modes_from_server_records_and_arm_order(self):
        for r in self.res["rounds"]:
            self.assertEqual(r["order"], V.plan("A" if r["round"] <= 2 else "B")["rounds"][(r["round"] - 1) % 2]["order"])
            for arm, probs in r["validity"]["per_arm"].items():
                self.assertEqual(probs, [], (r["round"], arm))
        for s in self.servers:
            self.assertFalse(s.alive())

    def test_p_vs_n6_labels_not_swapped_by_the_path(self):
        d = self.res["decision"]
        self.assertAlmostEqual(d["delta_mean_pp"], 0.0, places=6)
        self.assertEqual(d["degenerate_check"], "degenerate")


if __name__ == "__main__":
    unittest.main()
