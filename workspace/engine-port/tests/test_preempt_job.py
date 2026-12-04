"""CPU tests of pf_job.sh gating (seal env, stage / config selection, 360-min principle, lambda_sat requirement, cap = time model), its path handling in the Job layout
(results/ is a symlink to a volume) and of pf_digest.py."""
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
PF = ENG / "results" / "preempt"
sys.path.insert(0, str(ENG / "tests"))
import preempt_synth  # noqa: F401,E402
import pf_digest as D  # noqa: E402
import pf_spec as S  # noqa: E402

IGN = shutil.ignore_patterns("__pycache__", "*_runs*", "vessl", "analysis_*", "probe_*", "raw", "*.html")


def run_job(script, env_extra, summary=None, cwd=None):
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp"), "PDMUX_JOB_NAME": "pdmux-preempt-test"}
    if summary:
        env["PDMUX_PREEMPT_SUMMARY"] = summary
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
    for d in ("preempt", "xfer_time"):
        shutil.copytree(ENG / "results" / d, vol / d, ignore=IGN)
    (eng / "results").symlink_to(vol)
    return eng, vol


TEST = {"PDMUX_PREEMPT_TEST_MODE": "1", "PDMUX_PREEMPT_TEST_SKIP_RUN": "1"}


class JobGateTest(unittest.TestCase):
    def test_unsealed_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", {}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("ABORT_UNSEALED", r.stderr)

    def test_other_jobs_seal_flags_do_not_open_this_job(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", {"PDMUX_XGRID_SEALED": "1", "PDMUX_XGRID_TEST_MODE": "1", "PDMUX_XFER_SEALED": "1", "PDMUX_XLOAD_SEALED": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)

    def test_sealed_and_test_mode_are_exclusive(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", {"PDMUX_PREEMPT_SEALED": "1", "PDMUX_PREEMPT_TEST_MODE": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("exclusive", r.stderr)

    def test_sealed_without_digest_file_refuses(self):
        if (PF / "HARNESS_DIGEST.txt").exists():
            self.skipTest("digest present (post-seal)")
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", {"PDMUX_PREEMPT_SEALED": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 13)
            self.assertIn("ABORT_HARNESS_DIGEST", r.stderr)

    def test_default_selection_is_over_360_and_refused(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", dict(TEST), str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("ABORT_OVER_360", r.stderr)

    def test_allow_long_overrides_the_360_refusal(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", {**TEST, "PDMUX_PREEMPT_ALLOW_LONG": "1"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_unknown_stage_and_empty_selection_refused(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", {**TEST, "PDMUX_PREEMPT_STAGES": "nope"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("selection refused", r.stderr)
            r = run_job(PF / "pf_job.sh", {**TEST, "PDMUX_PREEMPT_STAGES": "retract", "PDMUX_PREEMPT_CONFIGS": "a31_on"}, str(Path(t) / "s2"))
            self.assertEqual(r.returncode, 16)

    def test_freq_without_ladder_needs_the_ladder_job(self):
        import test_preempt_lambda as TL
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            env = {**TEST, "PDMUX_PREEMPT_STAGES": "freq", "PDMUX_PREEMPT_CONFIGS": "n_on"}
            r = run_job(PF / "pf_job.sh", env, str(t / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("LADDER_FROM", r.stderr)
            # a finished, checksummed Job 2 export is accepted; the value comes from its LADDER_RESULT.json
            d = TL.export(t / "io" / "results")
            r = run_job(PF / "pf_job.sh", {**env, "PDMUX_PREEMPT_LADDER_FROM": TL.JOB2, "PDMUX_PREEMPT_LADDER_DIR": str(d)}, str(t / "s2"))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"lambda_sat={S.ladder_rates()[4]}", (t / "s2" / "selection.txt").read_text())
            self.assertEqual(json.loads((t / "s2" / "LAMBDA_PROVENANCE.json").read_text())["job_name"], TL.JOB2)

    def test_default_ladder_dir_is_the_object_volume_results_of_the_named_job(self):
        import test_preempt_lambda as TL
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            TL.export(t / "io" / "results")
            env = {**TEST, "PDMUX_PREEMPT_STAGES": "freq", "PDMUX_PREEMPT_CONFIGS": "n_on", "PDMUX_PREEMPT_LADDER_FROM": TL.JOB2, "PDMUX_IO": str(t / "io")}
            self.assertEqual(run_job(PF / "pf_job.sh", env, str(t / "s")).returncode, 0)

    def test_free_lambda_number_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_job(PF / "pf_job.sh", {**TEST, "PDMUX_PREEMPT_STAGES": "freq", "PDMUX_PREEMPT_CONFIGS": "n_on", "PDMUX_PREEMPT_LAMBDA_SAT": "0.8"}, str(Path(t) / "s"))
            self.assertEqual(r.returncode, 16)
            self.assertIn("not accepted", r.stderr)

    def test_unfinished_tampered_or_wrong_named_ladder_job_is_refused(self):
        import test_preempt_lambda as TL
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            env = {**TEST, "PDMUX_PREEMPT_STAGES": "freq", "PDMUX_PREEMPT_CONFIGS": "n_on"}
            for i, (kw, name) in enumerate(((dict(done=None), TL.JOB2), (dict(tamper=True), TL.JOB2), (dict(), "pdmux-other-job"))):
                d = TL.export(t / f"io{i}" / "results", **kw)
                r = run_job(PF / "pf_job.sh", {**env, "PDMUX_PREEMPT_LADDER_FROM": name, "PDMUX_PREEMPT_LADDER_DIR": str(d)}, str(t / f"s{i}"))
                self.assertEqual(r.returncode, 16, (kw, name, r.stderr))
                self.assertIn("ABORT_LAMBDA", r.stderr)

    def test_ladder_from_is_refused_with_a_ladder_stage_or_without_freq(self):
        import test_preempt_lambda as TL
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d = TL.export(t / "io" / "results")
            base = {"PDMUX_PREEMPT_LADDER_FROM": TL.JOB2, "PDMUX_PREEMPT_LADDER_DIR": str(d), "PDMUX_PREEMPT_CONFIGS": "n_on"}
            for i, st in enumerate(("ladder,freq", "ladder", "retract")):
                r = run_job(PF / "pf_job.sh", {**TEST, **base, "PDMUX_PREEMPT_STAGES": st}, str(t / f"s{i}"))
                self.assertEqual(r.returncode, 16, (st, r.stderr))

    def test_retract_only_job_is_selectable_and_cap_comes_from_the_time_model(self):
        with tempfile.TemporaryDirectory() as t:
            s = Path(t) / "s"
            r = run_job(PF / "pf_job.sh", {**TEST, "PDMUX_PREEMPT_STAGES": "retract", "PDMUX_PREEMPT_CONFIGS": "n_on,n_off"}, str(s))
            self.assertEqual(r.returncode, 0, r.stderr)
            ps = json.loads((s / "plan_summary.json").read_text())
            self.assertEqual((ps["problems"], ps["boots"]), ([], 6))
            m = re.search(r"cap_min=(\d+)", (s / "selection.txt").read_text())
            self.assertEqual(int(m.group(1)), S.cap_for(["retract"], ["n_on", "n_off"]))
            self.assertTrue((s / "raw" / "SHA256SUMS").exists())
            self.assertEqual(subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=s / "raw", capture_output=True).returncode, 0)
            self.assertFalse((s / "preflight.txt").exists())

    def test_capsep_part_selection(self):
        """PREREG_PREEMPT_CAPSEP rev0: stage capsep alone, both arms, exactly one part, the ladder Job named; each part = 2 boots, cap from the time model."""
        import test_preempt_lambda as TL
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d = TL.export(t / "io" / "results")
            base = {**TEST, "PDMUX_PREEMPT_STAGES": "capsep", "PDMUX_PREEMPT_CONFIGS": "n_off_c174,n_off_c58", "PDMUX_PREEMPT_LADDER_FROM": TL.JOB2, "PDMUX_PREEMPT_LADDER_DIR": str(d)}
            for part in ("A", "B"):
                s = t / f"ok{part}"
                r = run_job(PF / "pf_job.sh", {**base, "PDMUX_PREEMPT_PART": part}, str(s))
                self.assertEqual(r.returncode, 0, r.stderr)
                ps = json.loads((s / "plan_summary.json").read_text())
                self.assertEqual((ps["problems"], ps["boots"]), ([], 2))
                sel = (s / "selection.txt").read_text()
                self.assertIn(f"part={part}", sel)
                self.assertEqual(int(re.search(r"cap_min=(\d+)", sel).group(1)), S.cap_for(["capsep"], sorted(S.CAPSEP_CONFIGS), [part]))
            bad = ({"PDMUX_PREEMPT_PART": ""}, {"PDMUX_PREEMPT_PART": "A,B"}, {"PDMUX_PREEMPT_PART": "A", "PDMUX_PREEMPT_CONFIGS": "n_off_c174"},
                   {"PDMUX_PREEMPT_PART": "A", "PDMUX_PREEMPT_STAGES": "capsep,freq", "PDMUX_PREEMPT_CONFIGS": "n_off_c174,n_off_c58,n_on"},
                   {"PDMUX_PREEMPT_PART": "A", "PDMUX_PREEMPT_LADDER_FROM": ""})
            for i, kw in enumerate(bad):
                r = run_job(PF / "pf_job.sh", {**base, **kw}, str(t / f"bad{i}"))
                self.assertEqual(r.returncode, 16, (kw, r.stderr))

    def test_no_hardcoded_cap_in_the_script(self):
        txt = (PF / "pf_job.sh").read_text()
        self.assertIsNone(re.search(r"^cap_min=\d+", txt, re.M))
        self.assertIn("pf_spec.py\" cap", txt)

    def test_no_dotdot_dotdot_in_the_script(self):
        txt = (PF / "pf_job.sh").read_text()
        self.assertNotIn("/../..", "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#")))

    def test_script_never_prints_the_environment(self):
        txt = "\n".join(ln for ln in (PF / "pf_job.sh").read_text().splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotRegex(txt, r"\b(env|printenv|export -p)\s*(\||>|$)")
        self.assertNotIn("set -x", txt)


class JobSymlinkLayoutTest(unittest.TestCase):
    def test_job_runs_in_the_symlinked_layout(self):
        with tempfile.TemporaryDirectory() as t:
            eng, vol = job_layout(Path(t))
            script = eng / "results" / "preempt" / "pf_job.sh"
            r = run_job(script, {**TEST, "PDMUX_PREEMPT_STAGES": "retract", "PDMUX_PREEMPT_CONFIGS": "n_on", "PDMUX_DATA": str(Path(t) / "data")}, cwd=t)
            self.assertEqual(r.returncode, 0, r.stderr)
            out = vol / "preempt_runs" / "pdmux-preempt-test"
            roots = (out / "roots.txt").read_text()
            self.assertIn(f"eng={eng}\n", roots)
            for want in ("xt_spec=found", "make_variant=found", "analytic_terms=found", "engine_tree=found"):
                self.assertIn(want, roots)
            self.assertEqual(json.loads((out / "plan_summary.json").read_text())["problems"], [])
            self.assertTrue((out / "raw" / "SHA256SUMS").exists())

    def test_python_modules_resolve_lexically_in_the_layout(self):
        with tempfile.TemporaryDirectory() as t:
            eng, vol = job_layout(Path(t))
            r = subprocess.run([sys.executable, str(eng / "results" / "preempt" / "pf_spec.py"), "cap", "retract", "n_on"], capture_output=True, text=True, cwd=t)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(int(r.stdout), S.cap_for(["retract"], ["n_on"]))


class DigestTest(unittest.TestCase):
    def copy_tree(self, root: Path) -> Path:
        eng = root / "ck" / "workspace" / "engine-port"
        eng.mkdir(parents=True)
        for d in ("scripts", "env"):
            shutil.copytree(ENG / d, eng / d, ignore=shutil.ignore_patterns("__pycache__"))
        for d in ("preempt", "xfer_time"):
            shutil.copytree(ENG / "results" / d, eng / "results" / d, ignore=IGN)
        return eng / "results" / "preempt"

    def run_digest(self, d: Path, *args):
        return subprocess.run([sys.executable, str(d / "pf_digest.py"), *args], capture_output=True, text=True)

    def test_make_then_check_passes_and_one_byte_fails(self):
        with tempfile.TemporaryDirectory() as t:
            d = self.copy_tree(Path(t))
            out = d / "HARNESS_DIGEST.txt"
            self.assertEqual(self.run_digest(d, "make", "--out", str(out)).returncode, 0)
            self.assertEqual(self.run_digest(d, "check", "--file", str(out)).returncode, 0)
            rel = json.loads(out.read_text())["files"]
            for must in ("results/preempt/pf_runner.py", "results/preempt/pf_job.sh", "results/xfer_time/xt_spec.py", "scripts/vessl/engine_tree.py", "scripts/vessl/vessl.sg312.env",
                         "env/docker/Dockerfile.sglang-py312-runtime", "scripts/compo/make_variant.py"):
                self.assertIn(must, rel)
            (d / "pf_rules.py").write_text((d / "pf_rules.py").read_text() + "\n# changed\n")
            r = self.run_digest(d, "check", "--file", str(out))
            self.assertEqual(r.returncode, 13)
            self.assertIn("DIFF results/preempt/pf_rules.py", r.stderr)

    def test_imported_harness_change_is_caught(self):
        with tempfile.TemporaryDirectory() as t:
            d = self.copy_tree(Path(t))
            out = d / "HARNESS_DIGEST.txt"
            self.run_digest(d, "make", "--out", str(out))
            xt = d.parent / "xfer_time" / "xt_runner.py"
            xt.write_text(xt.read_text() + "\n# x\n")
            self.assertEqual(self.run_digest(d, "check", "--file", str(out)).returncode, 13)

    def test_plan_change_is_caught(self):
        with tempfile.TemporaryDirectory() as t:
            d = self.copy_tree(Path(t))
            out = d / "HARNESS_DIGEST.txt"
            self.run_digest(d, "make", "--out", str(out))
            data = json.loads(out.read_text())
            data["plan_sha"] = "0" * 64
            out.write_text(json.dumps(data))
            r = self.run_digest(d, "check", "--file", str(out))
            self.assertEqual(r.returncode, 13)
            self.assertIn("DIFF plan_sha", r.stderr)

    def test_absent_digest_file(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.run_digest(PF, "check", "--file", str(Path(t) / "none")).returncode, 13)

    def test_sealed_job_passes_only_with_a_matching_digest(self):
        with tempfile.TemporaryDirectory() as t:
            eng, vol = job_layout(Path(t))
            d = eng / "results" / "preempt"
            env = {"PDMUX_PREEMPT_SEALED": "1", "PDMUX_PREEMPT_STAGES": "retract", "PDMUX_PREEMPT_CONFIGS": "n_on", "PDMUX_DATA": str(Path(t) / "data")}
            (d / "HARNESS_DIGEST.txt").unlink(missing_ok=True)                           # the copied layout may carry the real seal (sealed 2026-12-03)
            r = run_job(d / "pf_job.sh", env, cwd=t)
            self.assertEqual(r.returncode, 13)                                           # no digest file yet
            self.assertEqual(self.run_digest(d, "make", "--out", str(d / "HARNESS_DIGEST.txt")).returncode, 0)
            r = run_job(d / "pf_job.sh", env, cwd=t)
            self.assertNotEqual(r.returncode, 13, r.stderr)                              # digest ok; later preflight (no GPU here) is what stops it
            self.assertIn(r.returncode, (15, 16))                             # GPU count (16) or pristine tree (15), whichever this machine hits first


if __name__ == "__main__":
    unittest.main()
