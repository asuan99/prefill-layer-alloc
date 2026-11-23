"""CPU tests of xg_job.sh gating and of its path handling in the Job layout (results/ is a symlink to a volume), and of xg_digest.py."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
XG = ENG / "results" / "xfer_grid"
sys.path.insert(0, str(XG))
import xg_digest as D  # noqa: E402
import xg_spec as G  # noqa: E402


def run_job(script, env_extra, summary=None, cwd=None):
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp"), "PDMUX_JOB_NAME": "pdmux-xgrid-test"}
    if summary:
        env["PDMUX_XGRID_SUMMARY"] = summary
        env["PDMUX_DATA"] = str(Path(summary).parent / "data")
    env.update(env_extra)
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=120, cwd=cwd)


def job_layout(root: Path) -> tuple:
    """Imitates job_entry.sh: <root>/ck/workspace/engine-port/results -> symlink to <root>/vol/results (a COPY of the tracked results/ files); scripts/ stays checkout-side."""
    eng = root / "ck" / "workspace" / "engine-port"
    eng.mkdir(parents=True)
    (eng / "scripts").symlink_to(ENG / "scripts")
    (eng / "env").symlink_to(ENG / "env")
    vol = root / "vol" / "results"
    for d in ("xfer_grid", "xfer_load", "xfer_time"):
        shutil.copytree(ENG / "results" / d, vol / d, ignore=shutil.ignore_patterns("__pycache__", "*_runs*", "vessl", "analysis_*", "probe_*", "raw"))
    (eng / "results").symlink_to(vol)
    return eng, vol


class JobGateTest(unittest.TestCase):
    def test_unsealed_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(XG / "xg_job.sh", {}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("ABORT_UNSEALED", r.stderr)

    def test_other_jobs_seal_flags_do_not_open_this_job(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(XG / "xg_job.sh", {"PDMUX_XFER_SEALED": "1", "PDMUX_XFER_TEST_MODE": "1", "PDMUX_XLOAD_SEALED": "1", "PDMUX_XLOAD_TEST_MODE": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)

    def test_sealed_and_test_mode_are_exclusive(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(XG / "xg_job.sh", {"PDMUX_XGRID_SEALED": "1", "PDMUX_XGRID_TEST_MODE": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("exclusive", r.stderr)

    def test_sealed_without_digest_file_refuses(self):
        if (XG / "HARNESS_DIGEST.txt").exists():
            self.skipTest("digest present (post-seal)")
        with tempfile.TemporaryDirectory() as t:
            r = run_job(XG / "xg_job.sh", {"PDMUX_XGRID_SEALED": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 13)
            self.assertIn("ABORT_HARNESS_DIGEST", r.stderr)

    def test_layout_in_test_mode_plain_checkout(self):
        with tempfile.TemporaryDirectory() as t:
            s = Path(t) / "s"
            r = run_job(XG / "xg_job.sh", {"PDMUX_XGRID_TEST_MODE": "1", "PDMUX_XGRID_TEST_SKIP_RUN": "1"}, str(s))
            self.assertEqual(r.returncode, 0, r.stderr)
            ps = json.loads((s / "plan_summary.json").read_text())
            self.assertEqual((ps["problems"], ps["boots"], ps["gate_boots"]), ([], 8, 2))
            self.assertTrue((s / "raw" / "SHA256SUMS").exists())
            self.assertFalse((s / "preflight.txt").exists())
            self.assertEqual(subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=s / "raw", capture_output=True).returncode, 0)

    def test_cap_in_script_equals_spec(self):
        m = re.search(r"^cap_min=(\d+)", (XG / "xg_job.sh").read_text(), re.M)
        self.assertEqual(int(m.group(1)), G.HARD_CAP_MIN)

    def test_cap_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            sh = Path(t) / "ck" / "workspace" / "engine-port" / "results" / "xfer_grid"
            shutil.copytree(ENG / "results" / "xfer_grid", sh, ignore=shutil.ignore_patterns("__pycache__", "probe_*"))
            for d in ("xfer_load", "xfer_time"):
                shutil.copytree(ENG / "results" / d, sh.parent / d, ignore=shutil.ignore_patterns("__pycache__", "*_runs*", "vessl", "analysis_*", "probe_*", "raw"))
            (sh.parent.parent / "scripts").symlink_to(ENG / "scripts")
            (sh.parent.parent / "env").symlink_to(ENG / "env")
            p = sh / "xg_job.sh"
            p.write_text(re.sub(r"^cap_min=\d+", "cap_min=999", p.read_text(), flags=re.M))
            r = run_job(p, {"PDMUX_XGRID_TEST_MODE": "1", "PDMUX_XGRID_TEST_SKIP_RUN": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("cap_min", r.stderr)


class JobSymlinkLayoutTest(unittest.TestCase):
    """The first xfer_time submit failed after 55 s because `${here}/../..` left the checkout when results/ is a volume symlink."""

    def test_job_runs_in_the_symlinked_layout(self):
        with tempfile.TemporaryDirectory() as t:
            eng, vol = job_layout(Path(t))
            script = eng / "results" / "xfer_grid" / "xg_job.sh"
            r = run_job(script, {"PDMUX_XGRID_TEST_MODE": "1", "PDMUX_XGRID_TEST_SKIP_RUN": "1", "PDMUX_DATA": str(Path(t) / "data")}, cwd=t)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = vol / "xfer_grid_runs" / "pdmux-xgrid-test"
            roots = (out / "roots.txt").read_text()
            self.assertIn(f"eng={eng}\n", roots)
            for want in ("xl_spec=found", "xt_spec=found", "make_variant=found", "analytic_terms=found"):
                self.assertIn(want, roots)
            self.assertEqual(json.loads((out / "plan_summary.json").read_text())["problems"], [])
            self.assertTrue((out / "raw" / "SHA256SUMS").exists())

    def test_no_dotdot_dotdot_in_the_script(self):
        txt = (XG / "xg_job.sh").read_text()
        self.assertNotIn("/../..", "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#")))

    def test_python_modules_resolve_lexically_in_the_layout(self):
        with tempfile.TemporaryDirectory() as t:
            eng, vol = job_layout(Path(t))
            code = "import xg_spec, sys; print(xg_spec.ENG); print(xg_spec.XL_DIR); print(xg_spec.XT_DIR); print(xg_spec.HARD_CAP_MIN)"
            r = subprocess.run([sys.executable, "-c", code], env={"PATH": os.environ["PATH"], "PYTHONPATH": str(eng / "results" / "xfer_grid")},
                               capture_output=True, text=True, cwd=t)
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.split()
            self.assertEqual(lines[0], str(eng))
            self.assertEqual(lines[1], str(eng / "results" / "xfer_load"))
            self.assertEqual(lines[2], str(eng / "results" / "xfer_time"))
            self.assertEqual(int(lines[3]), G.HARD_CAP_MIN)

    def test_runner_plan_runs_in_the_layout(self):
        with tempfile.TemporaryDirectory() as t:
            eng, vol = job_layout(Path(t))
            r = subprocess.run([sys.executable, str(eng / "results" / "xfer_grid" / "xg_runner.py"), "plan"], env={"PATH": os.environ["PATH"]}, capture_output=True, text=True, cwd=t)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout)["problems"], [])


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

    def test_covers_all_three_harnesses_and_the_recipe(self):
        names = {str(p.relative_to(D.ENG)) for p in D.covered()}
        for want in ("results/xfer_grid/xg_job.sh", "results/xfer_grid/xg_runner.py", "results/xfer_grid/xg_spec.py", "results/xfer_grid/xg_analyze.py",
                     "results/xfer_grid/xg_digest.py", "results/xfer_load/xl_runner.py", "results/xfer_load/xl_analyze.py", "results/xfer_time/xt_runner.py",
                     "env/docker/Dockerfile.sglang-py312-xfer-runtime", "scripts/vessl/vessl.xfer.env", "scripts/vessl/engine_tree.py", "scripts/costmodel/analytic_terms.py"):
            self.assertIn(want, names)

    def test_plan_sha_is_in_the_digest(self):
        self.assertEqual(D.make()["plan_sha"], G.sha(G.make_plan()))

    def test_a_change_of_an_imported_sealed_file_would_change_the_digest(self):
        d = D.make()
        self.assertIn("results/xfer_load/xl_spec.py", d["files"])
        self.assertIn("results/xfer_time/xt_spec.py", d["files"])


if __name__ == "__main__":
    unittest.main()
