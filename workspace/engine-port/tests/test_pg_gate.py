"""CPU tests of the Pb-engine gate harness (results/preempt_engine/pg_*.py): plan, request bodies, log parsing, labels on synthetic raw data (with mutations that must flip a
label), cost estimator on injected costs, a fake-server run of the runner, and pg_job.sh gating.  No GPU, no network."""
import calendar
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PG = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PG))
import pg_analyze as A  # noqa: E402
import pg_runner as R  # noqa: E402
import pg_spec as S  # noqa: E402

T0 = calendar.timegm((2026, 12, 14, 10, 0, 0, 0, 0, 0))


def stamp(t):
    ms = int(round((t - int(t)) * 1000))
    sec = int(t)
    return time_fmt(sec) + f".{ms:03d}"


def time_fmt(sec):
    import time
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(sec))


class Gen:
    """Synthetic raw directory writer."""

    def __init__(self, raw):
        self.raw = Path(raw)
        self.t = float(T0)
        self.fwd = 100

    def boot(self, bid, facts=None):
        d = self.raw / "boots" / bid
        (d / "trials").mkdir(parents=True, exist_ok=True)
        (d / "server.log").write_text("")
        (d / "boot.json").write_text(json.dumps({"spec": {"id": bid}, "facts": facts or {"ready": True}}))
        return d

    def lines(self, prefill, decode_n=0, decode_running=1, d_dec=0.015):
        """prefill = [(seq, tok, duration)] back to back; then decode lines.  The Prefill line is stamped at the iteration start; the Decode line after its step."""
        out, t0 = [], self.t
        t = self.t
        for seq, tok, dur in prefill:
            self.fwd += 1
            t += dur                                   # the Prefill line is written AFTER its forward (end of the iteration)
            out.append(f"[{stamp(t)}] Prefill batch [{self.fwd}], #new-seq: {seq}, #new-token: {tok}, #cached-token: 0, #running-req: 0, #queue-req: 0, ")
        for k in range(decode_n):
            self.fwd += 0 if k == 0 else 1             # the first Decode line carries the forward_ct of the last Prefill line (observed)
            t += d_dec
            out.append(f"[{stamp(t)}] Decode batch [{self.fwd}], #running-req: {decode_running}, #token: 1, ")
        self.t = t + 5.0
        return "\n".join(out) + "\n", t0

    def trial(self, bid, tid, cell, prefill, ids, lp, events=(), decode_n=64, decode_running=1, leak=0, reqs_extra=()):
        text, t0 = self.lines(prefill, decode_n, decode_running)
        if leak:
            text += "memory leak detected!\n" * leak
        evs = []
        for e in events:
            e = dict(e)
            e["wall"] = t0 + e.pop("at")
            e.setdefault("c", {"iters": 10, "host_s": 0.001, "max_parked": 1, "gated_iters": 0})
            evs.append(e)
        tr = {"tid": tid, "boot": bid, "cell": cell, "valid_run": True, "problems": [], "alive_after": True, "leak_hits": leak, "t0": t0, "t1": t0 + 30, "t_reqs_done": t0 + 20,
              "reqs": [{"name": "L" if "L" in str(cell.get("kind", "L")) or True else "X", "status": 200, "error": None, "ids": ids, "lp": lp, "finish": "length"}], "events": evs,
              "settle": {"ok": True}}
        for x in reqs_extra:
            tr["reqs"].append(x)
        d = self.raw / "boots" / bid / "trials"
        (d / f"{tid}.json").write_text(json.dumps(tr))
        with gzip.open(d / f"{tid}.log.gz", "wt") as fh:
            fh.write(text)
        return t0


def one(name, ids, lp):
    return {"name": name, "status": 200, "error": None, "ids": ids, "lp": lp, "finish": "length"}


def build(raw, mutate=None, resume_cost=0.03):
    g = Gen(raw)
    ids = list(range(64))
    lpf = lambda n, salt=0: [round(-0.001 * (i + 1) - n * 1e-9 + salt, 12) for i in range(64)]  # noqa: E731
    for bid in ("B1_default", "B2_patched_off", "B3_pb_A"):
        g.boot(bid)
    for ph, bid in (("g0", "B1_default"), ("g0", "B2_patched_off"), ("g1", "B3_pb_A")):
        for p in (1, 2, 3):
            for n in S.G0_LENGTHS:
                lp = lpf(n)
                if mutate == "g0_diff" and bid == "B2_patched_off" and n == 8192 and p == 2:
                    lp = lpf(n, 1e-9)
                if mutate == "base_unstable" and bid == "B1_default" and n == 1024 and p == 2:
                    lp = lpf(n, 1e-9)
                tid = f"{ph}-n{n}-p{p}"
                tr_pf = [(1, c, 0.9) for c in S.chunks_of(n)]
                g.trial(bid, tid, {"phase": ph, "n": n, "pass": p}, tr_pf, ids, lp)
                # the single request is named X in g0
                f = g.raw / "boots" / bid / "trials" / f"{tid}.json"
                j = json.loads(f.read_text())
                j["reqs"][0]["name"] = "X"
                f.write_text(json.dumps(j))
    # G2: ref x3 + test x3 + sref x3
    lpL = lpf(32768)
    for i in range(3):
        g.trial("B3_pb_A", f"g2-ref{i}", {"phase": "g2", "kind": "ref"}, [(1, 8192, 0.9)] * 4, ids, lpL, decode_n=64)
        lp = lpL if not (mutate == "g2_state" and i == 1) else lpf(32768, 3e-9)
        g.trial("B3_pb_A", f"g2-test{i}", {"phase": "g2", "kind": "test"}, [(1, 8192, 0.9)] * 5, ids, lp, decode_n=64,
                events=[{"ev": "park", "at": 0.95 + 0.0, "reason": "urgent", "c": {"iters": 5, "host_s": 0.0, "max_parked": 1}},
                        {"ev": "resume", "at": 0.95 + 1.8, "kind": "parked", "forced": False, "position": 0, "dwell_s": 0.9, "dwell_iters": 1}],
                reqs_extra=[one("S", [7], [-0.5])])
        g.trial("B3_pb_A", f"g2-sref{i}", {"phase": "g2", "kind": "sref"}, [(1, 8192, 0.9)], [7], [-0.5], decode_n=0)
        f = g.raw / "boots" / "B3_pb_A" / "trials" / f"g2-sref{i}.json"
        j = json.loads(f.read_text())
        j["reqs"][0]["name"] = "S"
        f.write_text(json.dumps(j))
    # cost: L=16384, D=0: ctrl x4, one x4 with the injected resume cost on chunk 2
    for rep in range(1, 5):
        for dw in ("ctrl", "one"):
            cell = {"phase": "cost_A", "L": 16384, "dwell": dw, "D": 0, "rep": rep}
            if dw == "ctrl":
                pf = [(1, 8192, 0.92), (1, 8192, 0.93 + 0.001 * rep)]
                g.trial("B3_pb_A", f"cost_A-L16384-ctrl-D0-r{rep}", cell, pf, ids, None, decode_n=30, events=[])
            else:
                pf = [(1, 8192, 0.92), (1, 8192, 0.95), (1, 8192, 0.93 + 0.001 * rep + resume_cost)]
                g.trial("B3_pb_A", f"cost_A-L16384-one-D0-r{rep}", cell, pf, ids, None, decode_n=30,
                        events=[{"ev": "park", "at": 0.92 + 0.0, "reason": "urgent", "input_len": 16384, "prefilled": 8192},
                                {"ev": "resume", "at": 0.92 + 0.95, "kind": "parked", "forced": False, "position": 0, "dwell_s": 0.95, "dwell_iters": 1}])
    for rep in range(1, 5):   # long controls give the fresh-chunk extrapolation: duration 0.92 + 0.004 j at offset j
        pf = [(1, 8192, 0.92)] + [(1, 8192, 0.92 + 0.004 * j) for j in range(1, 8)]
        g.trial("B3_pb_A", f"cost_A-L65536-ctrl-D0-r{rep}", {"phase": "cost_A", "L": 65536, "dwell": "ctrl", "D": 0, "rep": rep}, pf, ids, None, decode_n=30)
    for rep in range(1, 7):   # D = 16 controls: a Decode row precedes the first Prefill line, so the fresh-chunk gap is observable (0.89 s)
        text = f"[{stamp(g.t)}] Decode batch [{g.fwd}], #running-req: 16, #token: 1, \n"
        g.t += 0.89
        g.fwd += 1
        for j, (seq, tok, dur) in enumerate([(1, 8192, 0.89), (1, 8192, 0.95)]):
            text += f"[{stamp(g.t + 0.0)}] Prefill batch [{g.fwd + j}], #new-seq: {seq}, #new-token: {tok}, #running-req: 16, \n"
            g.t += dur
        g.fwd += 2
        d = g.raw / "boots" / "B3_pb_A" / "trials"
        tr = {"tid": f"cost_A-L16384-ctrl-D16-r{rep}", "boot": "B3_pb_A", "cell": {"phase": "cost_A", "L": 16384, "dwell": "ctrl", "D": 16, "rep": rep}, "valid_run": True, "problems": [],
              "alive_after": True, "leak_hits": 0, "t0": g.t, "t1": g.t + 1, "t_reqs_done": g.t + 1, "reqs": [{"name": "L", "status": 200, "error": None, "ids": ids, "lp": None}], "events": [], "settle": {"ok": True}}
        (d / f"{tr['tid']}.json").write_text(json.dumps(tr))
        with gzip.open(d / f"{tr['tid']}.log.gz", "wt") as fh:
            fh.write(text)
    return g


class TestPlan(unittest.TestCase):
    def test_plan_shape(self):
        p = S.make_plan()
        self.assertEqual([b["id"] for b in p["boots"]], ["B1_default", "B2_patched_off", "B3_pb_A", "B4_pb_smallkv", "B5_gate", "B6_pb_B"])
        self.assertEqual(len(p["rounds"]["cost_A"]), 10)
        self.assertEqual(len(p["rounds"]["cost_A"][0]), 24)
        self.assertEqual(len(p["rounds"]["cost_B"][0]), 8)
        self.assertEqual(len(p["rounds"]["off_ctrl"][0]), 6)
        self.assertEqual(S.sha(S.make_plan()), S.sha(p))

    def test_prompts_deterministic_and_unique(self):
        self.assertEqual(S.prompt_ids("a", 50), S.prompt_ids("a", 50))
        self.assertNotEqual(S.prompt_ids("a", 50), S.prompt_ids("b", 50))

    def test_s_slo_keeps_slack_in_window(self):
        cfg = S.load_config()
        for n in (S.S_YIELD_LEN, S.S_PARK_LEN, S.S_LONG_LEN):
            slack = S.s_slo(cfg, n) - 0.55 - S.p_hat(cfg, n) - cfg["service_model"]["c0_s"]
            self.assertTrue(0 < slack < cfg["theta_p_s"], (n, slack))

    def test_request_body(self):
        b = R.request_body({"name": "S", "tag": "S-8192", "n": 8, "out": 1, "slo": 3.0, "logprob": True}, "t1")
        self.assertEqual(b["sampling_params"]["custom_params"], {"pdmux_ttft_slo_s": 3.0})
        self.assertTrue(b["return_logprob"])
        self.assertEqual(b["rid"], "t1.S")

    def test_server_env_scrubs_and_selects(self):
        ctx = R.Ctx("py", "/tree/default", "/c", base_env={"HF_TOKEN": "x", "PDMUX_FOO": "1", "PDMUX_PREEMPT_PB": "1", "PATH": "/bin"})
        e = R.server_env(ctx, {"tree": "default", "env": "pb"}, "/e.jsonl", "/c/b")
        self.assertNotIn("HF_TOKEN", e)
        self.assertNotIn("PDMUX_FOO", e)
        self.assertEqual(e["PDMUX_PREEMPT_PB"], "1")
        self.assertEqual(e["PYTHONPATH"], "/tree/default")
        e2 = R.server_env(ctx, {"tree": "patched", "env": {}}, "/e.jsonl", "/c/b")
        self.assertNotIn("PDMUX_PREEMPT_PB", e2)
        self.assertNotIn("PYTHONPATH", e2)
        e3 = R.server_env(ctx, {"tree": "patched", "env": "gate"}, "/e.jsonl", "/c/b")
        self.assertEqual(e3["PDMUX_PREEMPT_THETA_G"], str(S.GATE_THETA_G_S))
        self.assertNotIn("PDMUX_PREEMPT_PB", e3)


class TestParse(unittest.TestCase):
    def test_lines_and_iteration_durations(self):
        g = Gen(tempfile.mkdtemp())
        text, _ = g.lines([(1, 8192, 0.9), (1, 8192, 0.95)], decode_n=3)
        rows = A.parse_lines(text)
        self.assertEqual(len(rows), 5)
        it = A.iter_durations(rows)
        self.assertIsNone(it[0]["d"])                        # the first iteration of a window is not observable
        self.assertAlmostEqual(it[1]["d"], 0.95, 3)
        self.assertAlmostEqual(A.total_prefill_s(rows), 0.95, 3)
        self.assertEqual(A.pattern(rows), [(1, 8192), (1, 8192)])

    def test_gap_in_forward_ct_gives_none(self):
        g = Gen(tempfile.mkdtemp())
        text, _ = g.lines([(1, 8192, 0.9), (1, 8192, 0.9)], decode_n=0)
        rows = A.parse_lines(text)
        rows[1]["fwd"] += 1
        self.assertIsNone(A.iter_durations(rows)[0]["d"])

    def test_quantiles(self):
        self.assertEqual(A.quant([1, 2, 3, 4, 5], 0.5), 3)
        self.assertIsNone(A.summ([None]).get("median"))


class TestLabels(unittest.TestCase):
    def run_an(self, mutate=None, **kw):
        d = tempfile.mkdtemp()
        build(d, mutate, **kw)
        return A.analyze(Path(d))

    def test_pass_baseline(self):
        a = self.run_an()
        self.assertEqual(a["G0"]["label"], "PASS")
        self.assertEqual(a["G1"]["label"], "PASS")
        self.assertEqual(a["G2"]["label"], "PASS", a["G2"])

    def test_mutation_g0_diff_fails(self):
        a = self.run_an("g0_diff")
        self.assertEqual(a["G0"]["label"], "FAIL")

    def test_baseline_unstable_is_inconclusive_not_fail(self):
        a = self.run_an("base_unstable")
        self.assertTrue(a["G0"]["label"].startswith("INCONCLUSIVE(BASELINE_UNSTABLE"), a["G0"]["label"])

    def test_g2_state_corruption_fails(self):
        a = self.run_an("g2_state")
        self.assertEqual(a["G2"]["label"], "FAIL")

    def test_g2_composition_mismatch_is_discarded(self):
        d = tempfile.mkdtemp()
        build(d)
        for i in range(3):   # break the realized composition of every test trial: 6 chunks instead of 5
            f = Path(d) / "boots/B3_pb_A/trials" / f"g2-test{i}.log.gz"
            txt = gzip.open(f, "rt").read()
            first = txt.splitlines()[0]
            with gzip.open(f, "wt") as fh:
                fh.write(first + "\n" + txt)
        a = A.analyze(Path(d))
        self.assertTrue(a["G2"]["label"].startswith("INCONCLUSIVE(NOT_REALIZED"), a["G2"]["label"])

    def test_leak_flips_g2(self):
        d = tempfile.mkdtemp()
        build(d)
        f = Path(d) / "boots/B3_pb_A/trials/g2-test0.json"
        j = json.loads(f.read_text())
        j["leak_hits"] = 1
        f.write_text(json.dumps(j))
        a = A.analyze(Path(d))
        self.assertNotEqual(a["G2"]["label"], "PASS")

    def test_main_writes_json_with_mixed_keys(self):
        d = tempfile.mkdtemp()
        build(d)
        out = Path(d) / "a.json"
        self.assertEqual(A.main([d, "--out", str(out)]), 0)
        self.assertIn("G0", json.loads(out.read_text()))

    def test_cost_recovers_injected_resume_cost(self):
        a = self.run_an(resume_cost=0.03)
        c = a["cost"]["pooled"]["resume_cost_parked"]
        self.assertAlmostEqual(c["median_s"], 0.03, delta=0.004)
        self.assertTrue(c["below_budget_0p2s"])
        a2 = self.run_an(resume_cost=0.30)
        self.assertFalse(a2["cost"]["pooled"]["resume_cost_parked"]["below_budget_0p2s"])
        self.assertAlmostEqual(a2["cost"]["pooled"]["pause_cost"]["median_s"], 0.95 - 0.89, delta=0.004)

    def test_cost_discards_trial_with_wrong_events(self):
        d = tempfile.mkdtemp()
        build(d)
        f = Path(d) / "boots/B3_pb_A/trials/cost_A-L16384-one-D0-r1.json"
        j = json.loads(f.read_text())
        j["events"] = j["events"][:1]
        f.write_text(json.dumps(j))
        a = A.analyze(Path(d))
        self.assertEqual(a["cost"]["n_valid"], a["cost"]["n_trials"] - 1)


class FakeServer:
    def __init__(self, log):
        self.log = Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.log.write_text(S.READY_MARK + "\nmax_total_num_tokens=1000\n")

    def alive(self):
        return True

    def returncode(self):
        return None

    def stop(self, *a):
        pass


class FakeClient:
    def post(self, path, body, timeout=0):
        if path == "/generate":
            return 200, json.dumps({"meta_info": {"finish_reason": {"type": "length"}, "completion_tokens": 1, "output_token_logprobs": [[-0.1, 5, None]]}}).encode()
        return 200, b"{}"

    def get(self, path, timeout=0):
        return 200, b"sglang:num_running_reqs 0.0\nsglang:num_queue_reqs 0.0\n"


class TestRunnerFake(unittest.TestCase):
    def test_runs_all_boots_without_a_gpu(self):
        d = Path(tempfile.mkdtemp())
        clock = [1000.0]

        def wall():
            clock[0] += 0.2
            return clock[0]
        ctx = R.Ctx("py", "/tree", str(d / "cache"), base_env={"PATH": "/bin"}, client=FakeClient(), spawn=lambda n, c, e, l: FakeServer(l),
                    run_cmd=lambda argv, timeout=60, env=None: (0, "ok"), sleep=lambda s: clock.__setitem__(0, clock[0] + s), wall=wall)
        rc = R.run_job(ctx, d / "raw", boots=["B1_default", "B4_pb_smallkv"], budget_min=0.0)
        self.assertEqual(rc, R.EXIT_OK)
        self.assertTrue((d / "raw" / "RUN_DONE.json").exists())
        tj = list((d / "raw" / "boots" / "B1_default" / "trials").glob("*.json"))
        phases = [json.loads(x.read_text())["cell"]["phase"] for x in tj]
        self.assertEqual(phases.count("g0"), len(S.G0_LENGTHS) * S.G0_PASSES)
        self.assertEqual(phases.count("warm"), len(S.G0_LENGTHS))      # warm-up trials are separate and never labelled
        j = json.loads(tj[0].read_text())
        self.assertEqual(j["reqs"][0]["ids"], [5])

    def test_budget_guard_skips_cost_rounds(self):
        d = Path(tempfile.mkdtemp())
        clock = [1000.0]
        ctx = R.Ctx("py", "/tree", str(d / "cache"), base_env={}, client=FakeClient(), spawn=lambda n, c, e, l: FakeServer(l),
                    run_cmd=lambda argv, timeout=60, env=None: (0, "ok"), sleep=lambda s: None, wall=lambda: clock.__setitem__(0, clock[0] + 0.2) or clock[0])
        R.run_job(ctx, d / "raw", boots=["B6_pb_B"], budget_min=0.0)
        prog = json.loads((d / "raw" / "RUN_DONE.json").read_text())
        self.assertTrue(all("skipped" in r for r in prog["boots"][0]["cost_B"]))
        tj = list((d / "raw" / "boots" / "B6_pb_B" / "trials").glob("*.json"))
        self.assertTrue(all(json.loads(x.read_text())["cell"]["phase"] == "warm" for x in tj))


class TestTreeCheck(unittest.TestCase):
    def test_wrong_tree_is_a_boot_failure(self):
        d = Path(tempfile.mkdtemp())
        spawned = []
        ctx = R.Ctx("py", "/x/tree_default/python", str(d / "cache"), base_env={}, client=FakeClient(), spawn=lambda n, c, e, l: spawned.append(n) or FakeServer(l),
                    run_cmd=lambda argv, timeout=60, env=None: (0, "/opt/pdmux/sglang_engine_dev/python/sglang/__init__.py"), sleep=lambda s: None)
        ctx.strict_tree = True
        b = R.Boot(ctx, S.make_plan()["boots"][0], d)       # B1 wants the default tree but the import resolves to the patched one
        f = b.start()
        self.assertFalse(f["ready"])
        self.assertIn("TREE_MISMATCH", f["ready_reason"])
        self.assertEqual(spawned, [])


class TestJob(unittest.TestCase):
    def test_refuses_unsealed(self):
        r = subprocess.run(["bash", str(PG / "pg_job.sh")], env={"PATH": os.environ["PATH"], "PDMUX_JOB_NAME": "t"}, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 16)
        self.assertIn("ABORT_UNSEALED", r.stderr)


    def test_test_mode_plans_and_sealed_digest_mismatch_refuses(self):
        d = tempfile.mkdtemp()
        env = {"PATH": os.environ["PATH"], "PDMUX_JOB_NAME": "t", "PDMUX_PG_TEST_MODE": "1", "PDMUX_PG_SUMMARY": d + "/s", "PDMUX_DATA": d + "/data"}
        r = subprocess.run(["bash", str(PG / "pg_job.sh")], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((Path(d) / "s" / "raw" / "plan_summary.json").exists())
        env2 = dict(env, PDMUX_PG_TEST_MODE="", PDMUX_PG_SEALED="1")
        shutil.copytree(PG, d + "/pgcopy/workspace/engine-port/results/preempt_engine", ignore=shutil.ignore_patterns("__pycache__", "pg_runs"))
        cp = Path(d) / "pgcopy/workspace/engine-port/results/preempt_engine"
        (cp / "pg_spec.py").write_text((cp / "pg_spec.py").read_text() + "\n# tampered\n")
        r2 = subprocess.run(["bash", str(cp / "pg_job.sh")], env=env2, capture_output=True, text=True, timeout=60)
        self.assertEqual(r2.returncode, 13, r2.stderr)


if __name__ == "__main__":
    unittest.main()
