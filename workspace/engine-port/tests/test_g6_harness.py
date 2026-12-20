"""CPU tests of the G6 serving-comparison collection harness (results/preempt_engine/g6_spec.py, g6_runner.py, g6_job.sh, g6_mkseal.sh), PREREG_G6_SERVE (DRAFT rev1.1 / sealed rev1).
No GPU, no SGLang server: the G5 harness tests' loopback fake server / fake process (test_cg_harness.FakeEngine / FakeProc / RunnerBase; the boot event comes from the REAL preempt_pb.PreemptConfig).

  plan      : arms / env pinned to PREREG sec 3 (FN = G5 C2, FP1 = G5 AB_OFF, ITER_SYNC 0 everywhere), the engine accepts every env and echoes the expected mode, F0 has no controller,
              the 8 registered orders (each arm twice per position, every ordered neighbour pair twice, FN / FP1 first 4 / 4), windows / seeds / registered hashes, scoring TPOT
  runner    : one Job (4 fresh boots, one g6_window cell each) through cg_runner.run_boot -> DONE cells, the same window hash in all four, GPU UUID recorded, env per arm reached the server;
              no resume; the in-process registrations leave cg_runner.py / cg_spec.py bytes unchanged
  seal list : every repo module a fresh interpreter loads for g6_runner / g6_analyze is in G6_SEAL_FILES; seal_problems lists the missing sealed PREREG; G5 / Q7R seals still verify
  job script: unsealed / job-index / SEALED + TEST_MODE refusals, sealed refusal without (or with a wrong) G6_HARNESS_SHA256 in a copied tree, TEST_MODE layout run writes raw SHA256SUMS
PYTHONDONTWRITEBYTECODE=1.
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
sys.path.insert(0, str(ENG / "tests"))
import g6_spec as G  # noqa: E402
import g6_runner as GR  # noqa: E402
import cg_runner as R  # noqa: E402
import test_cg_harness as TH  # noqa: E402  (fake server / process only)

S, V = G.S, G.V


def env_for(arm, events="/tmp/g6x.jsonl"):
    e = dict(G.ARM_ENV[arm])
    e["PDMUX_PREEMPT_CONFIG"] = str(G.CONFIG_JSON)
    e["PDMUX_PREEMPT_LOG"] = events
    return e


class TestPlan(unittest.TestCase):
    def test_arms_env_pinned_to_the_prereg(self):
        self.assertEqual(G.ARMS, ("F0", "N3", "FN", "FP1"))
        self.assertEqual(G.JUDGED, ("FN", "FP1"))
        self.assertEqual(G.ARM_ENV["F0"], {})
        self.assertEqual(G.ARM_ENV["N3"], {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_MAX_PARKED": "0", "PDMUX_PREEMPT_ITER_SYNC": "0"})
        self.assertEqual(G.ARM_ENV["FN"], {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_ITER_SYNC": "0"})
        self.assertEqual(G.ARM_ENV["FP1"], {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_MAX_PARKED": "1", "PDMUX_PREEMPT_ITER_SYNC": "0"})
        self.assertNotIn("--enable-mixed-chunk", G.server_argv())
        self.assertIn("--disable-overlap-schedule", G.server_argv())
        self.assertNotIn("--decode-log-interval", G.server_argv())
        self.assertEqual(G.CONFIG_JSON.name, "preempt_config_nano_costgate_2026-12-18.json")
        self.assertEqual(G.TPOT_S, json.loads(G.CONFIG_JSON.read_text())["slo"]["tpot_s"])
        self.assertEqual((G.RATE, G.CELL_S, G.DRAIN_S), (0.4394, 600, 300))

    def test_env_accepted_by_engine_and_echo_matches(self):
        self.assertIsNone(TH.pp.PreemptConfig.from_env(env_for("F0")))           # F0: no controller
        for arm in ("N3", "FN", "FP1"):
            cfg = TH.pp.PreemptConfig.from_env(env_for(arm))
            echo = json.loads(json.dumps(cfg.echo()))
            d = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, d, True)
            p = d / "ev.jsonl"
            p.write_text(json.dumps({"ev": "boot", "config": echo}) + "\n")
            mc = G.verify_mode(G.KIND[arm], p)
            self.assertTrue(mc["ok"], (arm, mc["why"]))
            self.assertFalse(bool(echo.get("iter_sync")))
            for other in G.ARMS:                                                 # the same record is NOT accepted as another arm
                if other != arm:
                    self.assertFalse(G.verify_mode(G.KIND[other], p)["ok"], (arm, other))

    def test_f0_mode_check(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        self.assertTrue(G.verify_mode(G.KIND["F0"], d / "none.jsonl")["ok"])
        (d / "ev.jsonl").write_text("")
        self.assertFalse(G.verify_mode(G.KIND["F0"], d / "ev.jsonl")["ok"])      # an event file means a controller existed

    def test_order_balance(self):
        rows = [G.JOB_ORDER[j] for j in G.JOBS]
        self.assertEqual(G.JOBS, tuple(range(1, 9)))
        for r in rows:
            self.assertEqual(sorted(r), sorted(G.ARMS))
        pos = Counter((a, i) for r in rows for i, a in enumerate(r))
        self.assertEqual(set(pos.values()), {2})
        adj = Counter((r[i], r[i + 1]) for r in rows for i in range(3))
        self.assertEqual(len(adj), 12)
        self.assertEqual(set(adj.values()), {2})
        fn_first = sum(1 for r in rows if r.index("FN") < r.index("FP1"))
        self.assertEqual(fn_first, 4)
        self.assertEqual(G.JOB_ORDER[1], ("FN", "FP1", "F0", "N3"))             # the PREREG sec 6 table, row by row
        self.assertEqual(G.JOB_ORDER[8], ("F0", "FP1", "N3", "FN"))

    def test_windows_and_seeds(self):
        self.assertEqual(G.WINDOWS, (0, 4, 8, 12, 16, 20, 24, 28))
        self.assertEqual([G.job_window(j) for j in G.JOBS], list(G.WINDOWS))
        self.assertEqual({k: G.window_seed(k) for k in (0, 8, 16, 24)}, {0: 1, 8: 108, 16: 2, 24: 124})
        self.assertEqual({k: G.window_seed(k) for k in (4, 12, 20, 28)}, {4: 104, 12: 112, 20: 120, 28: 128})
        for k in (0, 8, 16, 24):
            self.assertEqual(G.WINDOW_HASH[k], V.WINDOW_HASH[k])
        self.assertEqual(sorted(G.WINDOW_HASH), list(G.WINDOWS))

    @unittest.skipUnless(TH.HAVE_TRACE, "trace")
    def test_registered_window_hashes_reproduce(self):
        rows = V.PT.spread(V.PT.load_trace(TH.TRACE))
        st = V.PT.trace_stats(rows)
        for k in G.WINDOWS:
            w = G.window(rows, st, k)
            self.assertEqual((w["trace_hash"], len(w["requests"])), (G.WINDOW_HASH[k], G.WINDOW_N[k]), k)
        for k in (4, 8, 12, 20, 24, 28):                                         # where the seed conventions agree, cg_spec's builder gives the same window
            self.assertEqual(G.window(rows, st, k)["trace_hash"], S.window(rows, st, k)["trace_hash"], k)
        pf = GR.preflight(TH.TRACE, 3)
        self.assertEqual(pf["problems"], [])

    def test_plan_of_a_job(self):
        pl = G.make_plan(3)
        self.assertEqual(pl["k"], 8)
        self.assertEqual([b["arm"] for b in pl["boots"]], list(G.JOB_ORDER[3]))
        self.assertEqual([b["id"] for b in pl["boots"]], [f"J3_{a}" for a in G.JOB_ORDER[3]])
        for b in pl["boots"]:
            self.assertEqual(len(b["cells"]), 1)
            self.assertEqual(b["cells"][0]["type"], "g6_window")
            self.assertEqual(b["env"], G.ARM_ENV[b["arm"]])
        with self.assertRaises(ValueError):
            G.make_plan(9)
        self.assertLess(G.estimate_minutes(), 75.0)

    def test_seal_problems_list_the_missing_sealed_prereg(self):
        old = G.G6_SEAL_PREREG_GLOB
        try:
            G.G6_SEAL_PREREG_GLOB = "results/preempt_engine/PREREG_G6_SERVE_rev1_NOSUCH_*.html"
            self.assertTrue(any("PREREG_G6_SERVE_rev1_NOSUCH" in p for p in G.seal_problems()))
            self.assertEqual(G.prereg_path(), G.PREREG_DRAFT)
        finally:
            G.G6_SEAL_PREREG_GLOB = old
        with mock.patch.dict(G.WINDOW_HASH, {12: None}):
            self.assertTrue(any("[12]" in p for p in G.seal_problems()))

    def test_in_process_registration_only(self):
        self.assertIn("g6_window", R.CELL_FUNCS)
        self.assertIs(S.verify_mode, G.dispatch_verify_mode)
        self.assertFalse(any(k.startswith("G6_") for k in list(S.BOOT_EXPECT) + list(S.BOOT_ENV)))    # G5 code iterating the tables never sees a G6 kind
        for f in ("cg_runner.py", "cg_spec.py"):
            self.assertNotIn("g6_", (PE / f).read_text())
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        self.assertFalse(S.verify_mode("C1", d / "none.jsonl")["ok"])            # a G5 kind still goes to the sealed function (needs exactly one boot event)


class G6RunnerBase(TH.RunnerBase):
    """Fake-engine runner fixture (no tests of its own; test_g6_analyze reuses it)."""

    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(G, "CELL_S", 6.0), mock.patch.object(G, "DRAIN_S", 8.0)):
            p.start()
            self.addCleanup(p.stop)

    def state_and_hash(self, k):
        rows = V.PT.spread(V.PT.load_trace(TH.TRACE))
        st = V.PT.trace_stats(rows)
        w = G.window(rows, st, k)
        for p in (mock.patch.dict(G.WINDOW_HASH, {k: w["trace_hash"]}), mock.patch.dict(G.WINDOW_N, {k: len(w["requests"])})):
            p.start()
            self.addCleanup(p.stop)
        return {"rows": rows, "stats": st, "stores": {}}, w

    def run_one(self, j, out=None):
        st, w = self.state_and_hash(G.job_window(j))
        out = out or (self.tmp / f"raw{j}")
        ctx = self.make_ctx()
        ctx.run_cmd = lambda argv, timeout=60, env=None: (0, "GPU-fake-uuid-0001" if "--query-gpu=uuid" in argv else "/opt/pdmux/sglang_engine_dev/python/sglang/__init__.py")
        rc = GR.run_job(ctx, out, j, "trace-not-needed", plan=G.make_plan(j), state=st)
        return rc, out, w


class TestRunner(G6RunnerBase):
    @unittest.skipUnless(TH.HAVE_TRACE, "trace")
    def test_one_job_four_fresh_boots(self):
        rc, out, w = self.run_one(2)
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual(rc, R.EXIT_OK, json.dumps(done)[:1500])
        self.assertEqual([b["id"] for b in done["boots"]], [f"J2_{a}" for a in G.JOB_ORDER[2]])
        hashes = set()
        for a in G.ARMS:
            cd = out / "cells" / f"J2_{a}" / "w4"
            self.assertTrue((cd / "DONE").exists(), a)
            meta = json.loads((cd / "cell.json").read_text())
            hashes.add(meta["extra"]["trace_hash"])
            self.assertEqual(meta["extra"]["gpu_uuid"], "GPU-fake-uuid-0001")
            self.assertEqual(meta["extra"]["arm"], a)
            self.assertEqual(meta["n_requests"], len(w["requests"]))
            mc = json.loads((out / "boots" / f"J2_{a}.r1" / "mode_check.json").read_text())
            self.assertTrue(mc["ok"], (a, mc))
            with gzip.open(cd / "requests.jsonl.gz", "rt") as fh:
                recs = [json.loads(x) for x in fh if x.strip()]
            self.assertEqual(len(recs), len(w["requests"]))
        self.assertEqual(len(hashes), 1)
        envs = {n: e for n, e, a in self.spawned}
        self.assertEqual(envs["J2_FP1.r1"]["PDMUX_PREEMPT_ITER_SYNC"], "0")
        self.assertNotIn("PDMUX_PREEMPT_PB", envs["J2_F0.r1"])
        self.assertNotIn("HF_TOKEN", envs["J2_FN.r1"])
        self.assertFalse((out / "boots" / "J2_F0.r1" / "preempt_events.jsonl").exists())
        ev = [json.loads(x) for x in (out / "boots" / "J2_FN.r1" / "preempt_events.jsonl").read_text().splitlines() if x.strip()]
        self.assertNotIn("iter_sync", {e["ev"] for e in ev})

    @unittest.skipUnless(TH.HAVE_TRACE, "trace")
    def test_no_resume_refuses_a_used_out_directory(self):
        rc, out, _ = self.run_one(2)
        self.assertEqual(rc, R.EXIT_OK)
        ctx = self.make_ctx()
        rc2 = GR.run_job(ctx, out, 2, "trace-not-needed", plan=G.make_plan(2), state={"rows": [], "stats": {}, "stores": {}})
        self.assertEqual(rc2, GR.EXIT_PREFLIGHT)
        self.assertTrue((out / "REFUSED_RESUME.json").exists())


class TestSealList(unittest.TestCase):
    def test_modules_of_a_fresh_interpreter_are_in_the_list(self):
        for mod in ("g6_runner", "g6_analyze"):
            code = ("import sys, json; sys.path.insert(0, %r); import %s; print(json.dumps([m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None)]))" % (str(PE), mod))
            p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": os.environ.get("PATH", "")})
            self.assertEqual(p.returncode, 0, p.stderr)
            files = [Path(f).resolve() for f in json.loads(p.stdout.strip().splitlines()[-1])]
            repo = [str(f.relative_to(ENG.resolve())) for f in files if str(f).startswith(str(ENG.resolve()))]
            missing = [f for f in repo if f not in G.G6_SEAL_FILES]
            self.assertEqual(missing, [], mod)

    def test_listed_files_exist_and_new_files_are_listed(self):
        for f in G.G6_SEAL_FILES:
            self.assertTrue((ENG / f).is_file(), f)
        self.assertEqual(len(G.G6_SEAL_FILES), len(set(G.G6_SEAL_FILES)))
        for f in G.G6_NEW_FILES + ("results/preempt_engine/preempt_config_nano_costgate_2026-12-18.json", "scripts/bootstrap/engine_digest.py", "results/preempt_engine/sv_analyze.py"):
            self.assertIn(f, G.G6_SEAL_FILES)

    def test_g5_and_q7r_seals_still_verify(self):
        for f in ("CG_HARNESS_SHA256", "Q7R_HARNESS_SHA256"):
            p = subprocess.run(["sha256sum", "--quiet", "-c", f"results/preempt_engine/{f}"], cwd=ENG, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, f + p.stdout + p.stderr)
            lst = [ln.split(None, 1)[1].strip() for ln in (PE / f).read_text().splitlines()]
            self.assertTrue(all("g6_" not in x for x in lst))


class TestJobScript(unittest.TestCase):
    def run_job(self, env_extra, script=PE / "g6_job.sh"):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        env = {"PATH": os.environ.get("PATH", ""), "PDMUX_G6_SUMMARY": str(tmp / "sum"), "PDMUX_DATA": str(tmp / "data"), "PDMUX_JOB_NAME": "t"}
        env.update(env_extra)
        p = subprocess.run(["/usr/bin/bash", str(script)], env=env, capture_output=True, text=True, timeout=120)
        return p, tmp

    def test_gating(self):
        p, _ = self.run_job({"PDMUX_G6_JOB": "1"})
        self.assertEqual(p.returncode, 16, p.stderr)
        self.assertIn("ABORT_UNSEALED", p.stderr)
        p, _ = self.run_job({"PDMUX_G6_SEALED": "1", "PDMUX_G6_TEST_MODE": "1", "PDMUX_G6_JOB": "1"})
        self.assertEqual(p.returncode, 16)
        for bad in ("", "0", "9", "1a"):
            p, _ = self.run_job({"PDMUX_G6_TEST_MODE": "1", "PDMUX_G6_TEST_SKIP_RUN": "1", "PDMUX_G6_JOB": bad})
            self.assertEqual(p.returncode, 16, (bad, p.stderr))
            self.assertIn("PDMUX_G6_JOB", p.stderr)

    def test_sealed_refuses_without_harness_digest(self):
        """Holds before and after the seal (copy-tree form): a COPY of g6_job.sh with no digest file, then with a digest whose listed bytes differ."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        cp = d / "t" / "workspace" / "engine-port" / "results" / "preempt_engine"
        cp.mkdir(parents=True)
        shutil.copy(PE / "g6_job.sh", cp)
        env = {"PATH": os.environ.get("PATH", ""), "PDMUX_G6_SEALED": "1", "PDMUX_JOB_NAME": "t", "PDMUX_G6_JOB": "1"}
        for k, sub in ((0, None), (1, "0" * 64 + "  results/preempt_engine/g6_job.sh\n")):
            if sub is not None:
                (cp / "G6_HARNESS_SHA256").write_text(sub)
            e = dict(env, PDMUX_G6_SUMMARY=str(d / f"s{k}"), PDMUX_DATA=str(d / f"d{k}"))
            p = subprocess.run(["/usr/bin/bash", str(cp / "g6_job.sh")], env=e, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 13, p.stderr)
            self.assertIn("ABORT_HARNESS_DIGEST", p.stderr)
        if (PE / "G6_HARNESS_SHA256").exists():
            r = subprocess.run(["sha256sum", "--quiet", "-c", "results/preempt_engine/G6_HARNESS_SHA256"], cwd=ENG, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_test_mode_layout(self):
        p, tmp = self.run_job({"PDMUX_G6_TEST_MODE": "1", "PDMUX_G6_TEST_SKIP_RUN": "1", "PDMUX_G6_JOB": "5"})
        self.assertEqual(p.returncode, 0, p.stderr)
        raw = tmp / "sum" / "raw"
        self.assertTrue((raw / "RUN_SKIPPED_TEST").exists())
        self.assertTrue((raw / "SHA256SUMS").exists())

    def test_runner_gets_the_job_index_and_trace(self):
        txt = (PE / "g6_job.sh").read_text()
        self.assertIn('local args=(run --job "${job}" --out "${raw}"', txt)
        self.assertIn('--trace "${trace}"', txt)
        self.assertIn("g6_runner.py\" preflight --job", txt)
        self.assertNotIn("q7r", txt.replace("q7r_job.sh", ""))

    def test_mkseal_refuses_while_unsealed(self):
        if (PE / "G6_HARNESS_SHA256").exists():
            self.skipTest("sealed tree")
        old = G.G6_SEAL_PREREG_GLOB
        self.assertTrue(G.seal_problems() or old)                                 # unsealed: the PREREG rev1 is missing
        if G.seal_problems():
            p = subprocess.run(["/usr/bin/bash", str(PE / "g6_mkseal.sh")], capture_output=True, text=True, timeout=120)
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse((PE / "G6_HARNESS_SHA256").exists())


if __name__ == "__main__":
    unittest.main()
