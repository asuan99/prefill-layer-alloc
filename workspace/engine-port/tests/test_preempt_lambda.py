"""CPU tests of pf_lambda.py (audit r1 M2): lambda_sat reaches the frequency Job only through a finished, checksummed ladder Job export; no free number."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ENG / "tests"))
import preempt_synth  # noqa: F401,E402
import pf_lambda as L  # noqa: E402
import pf_spec as S  # noqa: E402

JOB2 = "pdmux-preempt-ladder-aaaaaaa-20261204000000"


def ladder_result(k=4, job=JOB2, status="OK", sat_first=True):
    rates = S.ladder_rates()
    rungs = [{"rate": r, "cell_id": f"ladder_r{i:02d}", "saturation": {"status": "OK", "saturated": i == k, "n_bins": 30}} for i, r in enumerate(rates[:k + 1])]
    return {"status": status, "lambda_sat": rates[k] if status == "OK" else None, "rung": k, "job_name": job, "boot_id": "PF_ladder", "rungs": rungs, "grid": rates, "rule": "x"}


def export(root: Path, name=JOB2, lr=None, done="exit_code=0 2026-12-04T00:00:00Z", idle=True, tamper=False, sums=True):
    d = root / name
    raw = d / "results" / "preempt_runs" / name / "raw"
    raw.mkdir(parents=True)
    lr = ladder_result(job=name) if lr is None else lr
    (raw / "LADDER_RESULT.json").write_text(json.dumps(lr, sort_keys=True))
    files = ["results/preempt_runs/%s/raw/LADDER_RESULT.json" % name]
    if idle:
        b = raw / "boots" / "PF_ladder.attempt0"
        b.mkdir(parents=True)
        (b / "idle.json").write_text(json.dumps({"1024": {"ttft_s": [0.1, 0.12, 0.11], "step_s": [0.02], "n_err": 0}, "4096": {"ttft_s": [0.4], "step_s": [], "n_err": 0}}))
        files.append("results/preempt_runs/%s/raw/boots/PF_ladder.attempt0/idle.json" % name)
    if sums:
        (d / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((d / f).read_bytes()).hexdigest()}  ./{f}\n" for f in files))
    if done is not None:
        (d / "DONE").write_text(done + "\n")
    if tamper:
        (raw / "LADDER_RESULT.json").write_text(json.dumps(dict(lr, lambda_sat=S.ladder_rates()[5])))
    return d


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_good_export_resolves_with_provenance(self):
        d = export(self.root)
        r = L.resolve(JOB2, d)
        self.assertEqual((r["status"], r["job_name"], r["lambda_sat"]), ("OK", JOB2, S.ladder_rates()[4]))
        self.assertEqual(r["sha256"], hashlib.sha256((d / r["ladder_result"]).read_bytes()).hexdigest())
        self.assertEqual(r["idle_ttft_s"]["1024"], 0.11)
        self.assertEqual(r["idle_ttft_s"]["4096"], 0.4)

    def refuses(self, d, job=JOB2, match=None):
        with self.assertRaises(L.LambdaRefused) as cm:
            L.resolve(job, d)
        if match:
            self.assertIn(match, str(cm.exception))

    def test_unfinished_or_failed_job_is_refused(self):
        self.refuses(export(self.root, done=None), match="DONE")
        self.refuses(export(self.root / "b", done="exit_code=17 2026-12-04"), match="exit_code=0")

    def test_missing_or_mismatching_sha_is_refused(self):
        self.refuses(export(self.root / "a", sums=False), match="SHA256SUMS")
        self.refuses(export(self.root / "b", tamper=True), match="sha256")

    def test_status_job_name_grid_and_rung_conditions(self):
        self.refuses(export(self.root / "a", lr=dict(ladder_result(), status="NO_SATURATION")), match="status")
        self.refuses(export(self.root / "b", lr=ladder_result(job="some-other-job")), match="job_name")
        lr = ladder_result()
        lr["grid"] = [round(x * 1.01, 4) for x in lr["grid"]]
        self.refuses(export(self.root / "c", lr=lr), match="grid")
        lr = ladder_result()
        lr["lambda_sat"] = 0.8                                                    # not a rung
        self.refuses(export(self.root / "d", lr=lr), match="element")
        lr = ladder_result()
        lr["rungs"][1]["saturation"]["saturated"] = True                          # an earlier rung was already saturated: lambda_sat is not the FIRST saturated rung
        self.refuses(export(self.root / "e", lr=lr), match="first saturated")
        lr = ladder_result()
        lr["rungs"][4]["saturation"]["saturated"] = False
        self.refuses(export(self.root / "f", lr=lr), match="first saturated")
        lr = ladder_result()
        lr["rungs"][2]["saturation"]["status"] = "NO_DATA"
        self.refuses(export(self.root / "g", lr=lr), match="first saturated")

    def test_cli_prints_the_value_and_writes_provenance(self):
        d = export(self.root)
        out = self.root / "prov.json"
        r = subprocess.run([sys.executable, str(ENG / "results" / "preempt" / "pf_lambda.py"), "resolve", "--job", JOB2, "--dir", str(d), "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(float(r.stdout), S.ladder_rates()[4])
        self.assertEqual(json.loads(out.read_text())["job_name"], JOB2)
        r = subprocess.run([sys.executable, str(ENG / "results" / "preempt" / "pf_lambda.py"), "resolve", "--job", "nope", "--dir", str(d), "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("ABORT_LAMBDA", r.stderr)


if __name__ == "__main__":
    unittest.main()
