"""CPU tests of the Q7 redesign collection harness (results/preempt_engine/q7r_spec.py, q7r_runner.py, q7r_job.sh, q7r_mkseal.sh), PREREG_Q7_REDESIGN (DRAFT rev0.3 / sealed rev1).  No GPU, no SGLang server:
the G5 harness tests' loopback fake server / fake process (test_cg_harness.FakeEngine / FakeProc / RunnerBase; the boot event comes from the REAL preempt_pb.PreemptConfig) run the plan.

  plan      : constants pinned to PREREG sec 3, env / argv / config = G5's C1 / C2, registered trial order, FS deadline override, the engine accepts the env and echoes the expected mode
  runner    : both boots through cg_runner.run_boot -> closed_fl cells DONE with 9 trials each, every trial = 4 decoders + FL + 4 FS with the registered lengths / delays / slo; an end-to-end
              q7r_analyze on that raw dir (the fake engine writes no cost record -> INCONCLUSIVE(NOT_ENGAGED), never PASS)
  wait      : run_trial's request wait (cg_runner literal) covers the V2 forecast trial
  G5 intact : the sealed G5 list still verifies; cg_runner.py bytes unchanged by registering the cell type
  seal list : every repo module a fresh interpreter loads for q7r_runner / q7r_analyze is in Q7R_SEAL_FILES; seal_problems lists the missing sealed PREREG
  job script: unsealed refusal, SEALED + TEST_MODE exclusive, sealed refusal without Q7R_HARNESS_SHA256, TEST_MODE layout run writes raw SHA256SUMS
PYTHONDONTWRITEBYTECODE=1.
"""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
sys.path.insert(0, str(ENG / "tests"))
import q7r_spec as Q  # noqa: E402
import q7r_runner as QR  # noqa: E402
import q7r_analyze as QA  # noqa: E402
import cg_runner as R  # noqa: E402
import test_cg_harness as TH  # noqa: E402  (fake server / process only)

S = Q.S


class TestPlan(unittest.TestCase):
    def test_constants_pinned_to_the_prereg(self):
        self.assertEqual(Q.FL_VARIANTS, (("V0", 28672), ("V1", 45056), ("V2", 61440)))
        self.assertTrue(all(L % 8192 == 4096 for _, L in Q.FL_VARIANTS))
        self.assertEqual((Q.DEC_N, Q.DEC_PROMPT, Q.DEC_OUT), (4, 512, 300))
        self.assertEqual((Q.FS_N, Q.FS_LEN, Q.FS_OUT, Q.FS_SLO_S), (4, 1024, 1, 30.0))
        self.assertAlmostEqual(Q.FL_DELAY_S, 0.3)
        self.assertAlmostEqual(Q.FS_DELAY_S - Q.FL_DELAY_S, 0.5)
        self.assertEqual((Q.TRIALS_PER_VARIANT, Q.REALIZED_TRIALS_MIN, Q.FN_B_FRACTION), (3, 2, 0.9))
        self.assertEqual(len(Q.CAVEATS), 4)

    def test_boots_env_argv_are_g5s(self):
        pl = Q.make_plan()
        self.assertEqual([b["id"] for b in pl["boots"]], ["C1", "C2"])
        for b in pl["boots"]:
            self.assertEqual(b["env"], S.BOOT_ENV[b["kind"]])
            self.assertEqual(b["expect"], S.BOOT_EXPECT[b["kind"]])
            self.assertEqual(pl["server_argv"][b["id"]], S.server_argv(b["kind"]))
            self.assertEqual([c["program"] for c in b["cells"]], [Q.PROGRAM[b["kind"]]])
        self.assertEqual(Q.ARM, {"c1c_fl": "FP1", "c2a_fl": "FN"})

    def test_trial_order_is_registered_order(self):
        ts = Q.trials_of("c1c_fl")
        self.assertEqual([(t["variant"], t["rep"]) for t in ts], [(v, i) for v in range(3) for i in range(3)])
        reqs = Q.trial_requests(2)
        self.assertEqual([r["name"] for r in reqs], ["FL", "FS0", "FS1", "FS2", "FS3"])
        self.assertEqual(reqs[0]["n"], 61440)
        self.assertIsNone(reqs[0].get("slo"))
        self.assertTrue(all(r["slo"] == 30.0 for r in reqs[1:]))

    def test_env_accepted_by_engine_and_echo_matches(self):
        for kind in ("C1", "C2"):
            cfg = TH.pp.PreemptConfig.from_env(TH.env_for(kind))
            echo = json.loads(json.dumps(cfg.echo()))
            exp = S.expected_echo(kind)
            self.assertEqual(echo["mode"], exp["mode"])
            self.assertEqual(bool(echo.get("iter_sync")), bool(exp.get("iter_sync")))

    def test_fs_slo_reaches_the_engine_override_field(self):
        b = R.request_body({"rid": "x", "tag": "q7r-fs-0", "n": 8, "max_new": 1, "slo": Q.FS_SLO_S})
        self.assertEqual(b["sampling_params"]["custom_params"], {"pdmux_ttft_slo_s": 30.0})

    def test_seal_problems_list_the_missing_sealed_prereg(self):
        """Holds before and after the seal (harness audit r1 #3): the glob is pointed at a pattern that matches nothing, and prereg_path falls back to the DRAFT only then."""
        old = Q.Q7R_SEAL_PREREG_GLOB
        try:
            Q.Q7R_SEAL_PREREG_GLOB = "results/preempt_engine/PREREG_Q7_REDESIGN_rev1_NOSUCH_*.html"
            self.assertTrue(any("PREREG_Q7_REDESIGN_rev1_NOSUCH" in p for p in Q.seal_problems()))
            self.assertEqual(Q.prereg_path(), Q.PREREG_DRAFT)
        finally:
            Q.Q7R_SEAL_PREREG_GLOB = old
        self.assertEqual(Q.make_plan()["prereg"], Q.prereg_path())


class TestRunner(TH.RunnerBase):
    def test_two_boots_closed_fl_cells_and_end_to_end_analyze(self):
        ctx = self.make_ctx()
        out = self.tmp / "raw"
        rc = QR.run_job(ctx, out)
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual(rc, QR.EXIT_OK, json.dumps(done)[:1500])
        self.assertEqual(done["job"], Q.JOB)
        for bid in ("C1", "C2"):
            prog = Q.PROGRAM[bid]
            cd = R.cell_dir(out, bid, prog)
            self.assertTrue(R.cell_is_done(out, bid, prog))
            trials = json.loads((cd / "trials.json").read_text())
            self.assertEqual([t["tid"] for t in trials], [t["tid"] for t in Q.trials_of(prog)])
            with gzip.open(cd / "requests.jsonl.gz", "rt") as fh:
                recs = [json.loads(x) for x in fh]
            for t in Q.trials_of(prog):
                rr = {r["name"]: r for r in recs if (r.get("meta") or {}).get("trial") == t["tid"]}
                self.assertEqual(sorted(rr), sorted(["D0", "D1", "D2", "D3", "FL", "FS0", "FS1", "FS2", "FS3"]))
                self.assertEqual(rr["FL"]["input_len"], t["L_FL"])
                self.assertIsNone(rr["FL"]["slo"])
                self.assertEqual({rr[f"FS{j}"]["slo"] for j in range(4)}, {30.0})
                self.assertAlmostEqual(rr["FL"]["meta"]["delay_s"], Q.FL_DELAY_S)
                self.assertAlmostEqual(rr["FS0"]["meta"]["delay_s"], Q.FS_DELAY_S)
        envs = {name.split(".")[0]: env for name, env, argv in self.spawned}
        for bid in ("C1", "C2"):
            for k, v in S.BOOT_ENV[bid].items():
                self.assertEqual(envs[bid][k], v)
        res = QA.analyze(out, self.tmp / "ana", None)                   # the fake engine writes no cost records: never PASS
        self.assertEqual({p: r["label"] for p, r in res["programs"].items()}, {"c1c_fl": "INCONCLUSIVE(NOT_ENGAGED)", "c2a_fl": "INCONCLUSIVE(NOT_ENGAGED)"})
        self.assertEqual(res["Q7"]["label"], "INCONCLUSIVE")


    def test_no_resume_refuses_a_used_out_directory(self):
        out = self.tmp / "used"
        (out / "cells").mkdir(parents=True)
        self.assertEqual(QR.run_job(self.make_ctx(), out), QR.EXIT_PREFLIGHT)
        self.assertTrue((out / "REFUSED_RESUME.json").exists())
        self.assertFalse((out / "RUN_DONE.json").exists())
        self.assertEqual(self.spawned, [])
        out2 = self.tmp / "used2"
        (out2 / "boots").mkdir(parents=True)
        self.assertEqual(QR.run_job(self.make_ctx(), out2), QR.EXIT_PREFLIGHT)


class TestWaitAndG5(unittest.TestCase):
    def test_run_trial_wait_covers_the_v2_forecast(self):
        src = (PE / "cg_runner.py").read_text()
        self.assertIn(f"cc.join(threads, {Q.RUN_TRIAL_WAIT_S})", src)
        self.assertGreaterEqual(Q.RUN_TRIAL_WAIT_S, 10 * Q.FORECAST_TRIAL_MAX_S)

    def test_g5_seal_still_verifies(self):
        p = subprocess.run(["sha256sum", "--quiet", "-c", "results/preempt_engine/CG_HARNESS_SHA256"], cwd=ENG, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        lst = [ln.split(None, 1)[1].strip() for ln in (PE / "CG_HARNESS_SHA256").read_text().splitlines()]
        self.assertTrue(all("q7r" not in x for x in lst))

    def test_cell_type_registration_is_in_process_only(self):
        self.assertIn("closed_fl", R.CELL_FUNCS)
        self.assertNotIn("closed_fl", (PE / "cg_runner.py").read_text())


class TestSealList(unittest.TestCase):
    def test_modules_of_a_fresh_interpreter_are_in_the_list(self):
        for mod in ("q7r_runner", "q7r_analyze"):
            code = ("import sys, json; sys.path.insert(0, %r); import %s; print(json.dumps([m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None)]))" % (str(PE), mod))
            p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": os.environ.get("PATH", "")})
            self.assertEqual(p.returncode, 0, p.stderr)
            files = [Path(f).resolve() for f in json.loads(p.stdout.strip().splitlines()[-1])]
            repo = [str(f.relative_to(ENG.resolve())) for f in files if str(f).startswith(str(ENG.resolve()))]
            missing = [f for f in repo if f not in Q.Q7R_SEAL_FILES]
            self.assertEqual(missing, [], mod)

    def test_listed_files_exist_and_new_files_are_listed(self):
        for f in Q.Q7R_SEAL_FILES:
            self.assertTrue((ENG / f).is_file(), f)
        for f in ("results/preempt_engine/q7r_spec.py", "results/preempt_engine/q7r_runner.py", "results/preempt_engine/q7r_analyze.py", "results/preempt_engine/q7r_job.sh",
                  "tests/test_q7r_harness.py", "tests/test_q7r_analyze.py", Q.G5_RESULT, "results/preempt_engine/preempt_config_nano_costgate_2026-12-18.json",
                  "scripts/bootstrap/engine_digest.py"):
            self.assertIn(f, Q.Q7R_SEAL_FILES)


class TestJobScript(unittest.TestCase):
    def run_job(self, env_extra):
        tmp = Path(tempfile.mkdtemp())
        env = {"PATH": os.environ.get("PATH", ""), "PDMUX_Q7R_SUMMARY": str(tmp / "sum"), "PDMUX_DATA": str(tmp / "data"), "PDMUX_JOB_NAME": "t"}
        env.update(env_extra)
        p = subprocess.run(["/usr/bin/bash", str(PE / "q7r_job.sh")], env=env, capture_output=True, text=True, timeout=120)
        return p, tmp

    def test_gating(self):
        p, _ = self.run_job({})
        self.assertEqual(p.returncode, 16, p.stderr)
        self.assertIn("ABORT_UNSEALED", p.stderr)
        p, _ = self.run_job({"PDMUX_Q7R_SEALED": "1", "PDMUX_Q7R_TEST_MODE": "1"})
        self.assertEqual(p.returncode, 16)

    def test_sealed_refuses_without_harness_digest(self):
        """Holds before and after the seal (harness audit r1 #3, G5's copy-tree form): a COPY of q7r_job.sh with no digest file, then with a digest whose listed bytes differ."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        cp = d / "t" / "workspace" / "engine-port" / "results" / "preempt_engine"
        cp.mkdir(parents=True)
        shutil.copy(PE / "q7r_job.sh", cp)
        env = {"PATH": os.environ.get("PATH", ""), "PDMUX_Q7R_SEALED": "1", "PDMUX_JOB_NAME": "t"}
        for k, sub in ((0, None), (1, "0" * 64 + "  results/preempt_engine/q7r_job.sh\n")):
            if sub is not None:
                (cp / "Q7R_HARNESS_SHA256").write_text(sub)
            e = dict(env, PDMUX_Q7R_SUMMARY=str(d / f"s{k}"), PDMUX_DATA=str(d / f"d{k}"))
            p = subprocess.run(["/usr/bin/bash", str(cp / "q7r_job.sh")], env=e, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 13, p.stderr)
            self.assertIn("ABORT_HARNESS_DIGEST", p.stderr)
        if (PE / "Q7R_HARNESS_SHA256").exists():                       # sealed tree: the repository seal itself verifies
            r = subprocess.run(["sha256sum", "--quiet", "-c", "results/preempt_engine/Q7R_HARNESS_SHA256"], cwd=ENG, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_test_mode_layout(self):
        p, tmp = self.run_job({"PDMUX_Q7R_TEST_MODE": "1", "PDMUX_Q7R_TEST_SKIP_RUN": "1"})
        self.assertEqual(p.returncode, 0, p.stderr)
        raw = tmp / "sum" / "raw"
        self.assertTrue((raw / "RUN_SKIPPED_TEST").exists())
        self.assertTrue((raw / "SHA256SUMS").exists())


if __name__ == "__main__":
    unittest.main()
