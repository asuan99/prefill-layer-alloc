"""CPU tests of the unforced-resume cell (results/preempt_engine/pgu_*.py): labels on synthetic data, mutations (logprob perturbation -> FAIL; zero unforced resumes -> discarded ->
INCONCLUSIVE; solo reference instability -> INCONCLUSIVE), injected resume cost recovered, runner scenario, job gating."""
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
sys.path.insert(0, str(ENG / "tests"))
import pg_spec as S  # noqa: E402
import pgu_analyze as U  # noqa: E402
import pgu_runner as UR  # noqa: E402
from test_pg_gate import Gen, FakeClient, FakeServer, one  # noqa: E402
import pg_runner as R  # noqa: E402


def lp(salt=0.0, n=64):
    return [round(-0.01 * (i + 1) + salt, 12) for i in range(n)]


def build(raw, mut=None, resume_cost=0.004):
    g = Gen(raw)
    g.boot("U1_pb")
    ids = list(range(64))
    for D in (0, 4):
        for i in range(5):
            g.trial("U1_pb", f"u-ref-D{D}-{i}", {"phase": "u", "kind": "ref", "D": D}, [(1, 8192, 0.9), (1, 8192, 0.97), (1, 8192, 0.99), (1, 8192, 1.01)], ids, lp(), decode_n=64, decode_running=1 + D)
        for i in range(5):
            pf = [(1, 8192, 0.9), (1, 8192, 0.89), (1, 8192, 0.97 + resume_cost), (1, 8192, 0.99), (1, 8192, 1.01), (1, 8192, 0.9)]
            l = lp(1e-9 if (mut == "perturb" and D == 4 and i == 1) else 0.0)
            forced = mut == "forced"
            t0 = g.t
            g.trial("U1_pb", f"u-test-D{D}-{i}", {"phase": "u", "kind": "test", "D": D}, pf, ids, l, decode_n=64, decode_running=1 + D,
                    events=[{"ev": "park", "at": 0.9 + 0.05, "reason": "urgent"},
                            {"ev": "resume", "at": 0.9 + 0.89 + 0.05, "kind": "parked", "forced": forced, "position": 0, "dwell_s": 0.9}],
                    reqs_extra=[one("S", [7], [-0.5]), one("R", [8], [-0.6 if not (mut == "rperturb") else -0.7])])
    for k, nm, ii, ll in (("sref", "S", [7], [-0.5]), ("rref", "R", [8], [-0.6])):
        for i in range(3):
            g.trial("U1_pb", f"u-{k}-D0-{i}", {"phase": "u", "kind": k, "D": 0}, [(1, 8192, 0.9)], ii, ll, decode_n=0)
            f = Path(raw) / "boots/U1_pb/trials" / f"u-{k}-D0-{i}.json"
            j = json.loads(f.read_text())
            j["reqs"][0]["name"] = nm
            f.write_text(json.dumps(j))
    return g


class TestUnforced(unittest.TestCase):
    def an(self, mut=None, **kw):
        d = tempfile.mkdtemp()
        build(d, mut, **kw)
        return U.analyze(Path(d))

    def test_pass(self):
        a = self.an()
        self.assertEqual(a["label"], "PASS", a)
        self.assertEqual(a["conditions"]["D4"]["tests_valid"], 5)

    def test_logprob_perturbation_fails(self):
        a = self.an("perturb")
        self.assertEqual(a["conditions"]["D4"]["label"], "FAIL")
        self.assertEqual(a["label"], "FAIL")

    def test_r_perturbation_fails(self):
        self.assertEqual(self.an("rperturb")["label"], "FAIL")

    def test_zero_unforced_resumes_are_discarded_not_judged(self):
        a = self.an("forced")
        self.assertTrue(a["label"].startswith("INCONCLUSIVE(NOT_REALIZED"), a["label"])
        self.assertEqual(len([x for x in a["discarded"] if x.startswith("u-test")]), 10)

    def test_unstable_solo_reference_is_inconclusive(self):
        d = tempfile.mkdtemp()
        build(d)
        f = Path(d) / "boots/U1_pb/trials/u-sref-D0-1.json"
        j = json.loads(f.read_text())
        j["reqs"][0]["lp"] = [-0.51]
        f.write_text(json.dumps(j))
        self.assertTrue(U.analyze(Path(d))["label"].startswith("INCONCLUSIVE(BASELINE"))

    def test_resume_cost_recovered(self):
        a = self.an(resume_cost=0.004)
        self.assertAlmostEqual(a["conditions"]["D0"]["resume_cost"]["summary"]["median"], 0.004, delta=0.0015)
        self.assertEqual(a["conditions"]["D0"]["resume_cost"]["n"], 5)

    def test_discard_wrong_composition(self):
        d = tempfile.mkdtemp()
        build(d)
        for i in range(5):   # D4 tests: drop the R line -> composition differs
            f = Path(d) / "boots/U1_pb/trials" / f"u-test-D4-{i}.log.gz"
            import gzip
            txt = gzip.open(f, "rt").read().splitlines()
            idx = [k for k, x in enumerate(txt) if "Prefill batch" in x][-1]
            del txt[idx]
            with gzip.open(f, "wt") as fh:
                fh.write("\n".join(txt) + "\n")
        a = U.analyze(Path(d))
        self.assertTrue(a["conditions"]["D4"]["label"].startswith("INCONCLUSIVE(NOT_REALIZED"))


class TestRunner(unittest.TestCase):
    def test_scenario_requests(self):
        d = Path(tempfile.mkdtemp())
        clock = [1000.0]
        ctx = R.Ctx("py", "", str(d / "cache"), base_env={}, client=FakeClient(), spawn=lambda n, c, e, l: FakeServer(l),
                    run_cmd=lambda argv, timeout=60, env=None: (0, "ok"), sleep=lambda s: clock.__setitem__(0, clock[0] + s), wall=lambda: clock.__setitem__(0, clock[0] + 0.2) or clock[0])
        self.assertEqual(UR.run_job(ctx, d / "raw"), R.EXIT_OK)
        tj = [json.loads(x.read_text()) for x in (d / "raw/boots/U1_pb/trials").glob("*.json")]
        tests = [t for t in tj if t["cell"].get("kind") == "test"]
        self.assertEqual(len(tests), 10)
        self.assertEqual(sorted(r["name"] for r in tests[0]["reqs"]), ["L", "R", "S"])
        self.assertEqual(len([t for t in tj if t["cell"].get("kind") == "ref"]), 10)

    def test_urgency_order_L_before_R_and_S_urgent(self):
        cfg = S.load_config()
        self.assertGreater(UR.R_SLO_S, S.L_SLO_S)
        self.assertLess(S.s_slo(cfg, S.S_PARK_LEN), S.L_SLO_S)


class TestJob(unittest.TestCase):
    def test_refuses_unsealed_and_digest_mismatch(self):
        env = {"PATH": os.environ["PATH"], "PDMUX_JOB_NAME": "t"}
        r = subprocess.run(["bash", str(PG / "pgu_job.sh")], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 16)
        d = tempfile.mkdtemp()
        cp = Path(d) / "workspace/engine-port/results/preempt_engine"
        shutil.copytree(PG, cp, ignore=shutil.ignore_patterns("__pycache__", "pg_runs", "pgu_runs", "vessl"))
        (cp / "pgu_runner.py").write_text((cp / "pgu_runner.py").read_text() + "\n# tampered\n")
        r2 = subprocess.run(["bash", str(cp / "pgu_job.sh")], env=dict(env, PDMUX_PGU_SEALED="1", PDMUX_PGU_SUMMARY=d + "/s", PDMUX_DATA=d + "/data"), capture_output=True, text=True, timeout=60)
        self.assertEqual(r2.returncode, 13, r2.stderr)


if __name__ == "__main__":
    unittest.main()
