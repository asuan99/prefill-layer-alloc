"""CPU tests of xt_job.sh gating (unsealed refusal, exclusive modes, digest, layout in test mode) and xt_digest.py."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XT = Path(ENG) / "results" / "xfer_time"
sys.path.insert(0, str(XT))
import xt_digest as D  # noqa: E402


def run_job(env_extra, summary):
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp"), "PDMUX_JOB_NAME": "pdmux-xfer-test",
           "PDMUX_XFER_SUMMARY": summary, "PDMUX_DATA": str(Path(summary).parent / "data")}
    env.update(env_extra)
    return subprocess.run(["bash", str(XT / "xt_job.sh")], env=env, capture_output=True, text=True, timeout=120)


class JobGateTest(unittest.TestCase):
    def test_unsealed_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job({}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("ABORT_UNSEALED", r.stderr)

    def test_sealed_and_test_mode_are_exclusive(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job({"PDMUX_XFER_SEALED": "1", "PDMUX_XFER_TEST_MODE": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("exclusive", r.stderr)

    def test_sealed_without_digest_file_refuses(self):
        if (XT / "HARNESS_DIGEST.txt").exists():
            self.skipTest("digest present (post-seal)")
        with tempfile.TemporaryDirectory() as t:
            r = run_job({"PDMUX_XFER_SEALED": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 13)
            self.assertIn("ABORT_HARNESS_DIGEST", r.stderr)

    def test_layout_in_test_mode(self):
        with tempfile.TemporaryDirectory() as t:
            s = Path(t) / "s"
            r = run_job({"PDMUX_XFER_TEST_MODE": "1", "PDMUX_XFER_TEST_SKIP_RUN": "1"}, str(s))
            self.assertEqual(r.returncode, 0, r.stderr)
            ps = json.loads((s / "plan_summary.json").read_text())
            self.assertEqual((ps["problems"], ps["boots"], ps["gate_boots"]), ([], 8, 3))
            self.assertTrue((s / "raw" / "RUN_SKIPPED_TEST").exists())
            self.assertTrue((s / "raw" / "SHA256SUMS").exists())
            self.assertFalse((s / "preflight.txt").exists())                       # no GPU probing in test mode
            chk = subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=s / "raw", capture_output=True)
            self.assertEqual(chk.returncode, 0)


class DigestTest(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "d.json"
            p.write_text(json.dumps(D.make()))
            self.assertEqual(D.check(p), 0)
            d = json.loads(p.read_text())
            d["files"][sorted(d["files"])[0]] = "0" * 64
            p.write_text(json.dumps(d))
            self.assertEqual(D.check(p), 13)
            self.assertEqual(D.check(Path(t) / "absent.json"), 13)

    def test_covers_the_harness_and_the_recipe(self):
        names = {str(p.relative_to(D.ENG)) for p in D.covered()}
        for want in ("results/xfer_time/xt_job.sh", "results/xfer_time/xt_runner.py", "results/xfer_time/xt_spec.py",
                     "results/xfer_time/xt_analyze.py", "env/docker/Dockerfile.sglang-py312-xfer-runtime",
                     "scripts/vessl/engine_tree.py", "scripts/costmodel/analytic_terms.py"):
            self.assertIn(want, names)


if __name__ == "__main__":
    unittest.main()
