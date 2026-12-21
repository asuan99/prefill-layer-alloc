"""CPU tests of the G7(a) re-run analyzer (results/layerchunk_gate/lcg_analyze_g7a.py), PREREG_LCGATE_G7a_addendum_rev1_2026-12-21.

Fixture = the REAL boots U1.r1 and A1.r1 of Job pdmux-layerchunk-gate-0a0800c-20261220190243 (tracked under lcg_runs/, read-only: copied into a scratch dir), re-labelled as the raw dir of a g7a-plan
Job (PLAN.json / RUN_DONE.json rewritten, the A1 ledger recomputed with the addendum realization, sums re-written like lcg_job.sh).  Mutants edit the copy only.
Run with PYTHONDONTWRITEBYTECODE=1.
"""
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.dont_write_bytecode = True
ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LG = ENG / "results" / "layerchunk_gate"
sys.path.insert(0, str(LG))
sys.path.insert(0, str(ENG / "tests"))
import lcg_spec as S  # noqa: E402
import lcg_runner as R  # noqa: E402
import lcg_analyze as A  # noqa: E402
import lcg_analyze_g7a as G  # noqa: E402

JOB3 = LG / "lcg_runs" / "pdmux-layerchunk-gate-0a0800c-20261220190243"
HAVE = (JOB3 / "raw" / "boots" / "A1.r1" / "layerchunk.jsonl").exists() and (JOB3 / "VERDICT.json").exists()


def resum(raw: Path):
    for d in sorted((raw / "boots").iterdir()):
        R.write_sums(d, R.BOOT_SUMS)
    rows = []
    for p in sorted(raw.rglob("*"), key=lambda x: "./" + str(x.relative_to(raw))):
        if p.is_file() and p.name != "SHA256SUMS":
            rows.append(f"{R.sha_file(p)}  ./{p.relative_to(raw)}")
    (raw / "SHA256SUMS").write_text("\n".join(rows) + "\n")


def edit_json(p: Path, f):
    d = json.loads(p.read_text())
    f(d)
    p.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")


def edit_reqs(raw, bid, key, f):
    p = raw / "boots" / f"{bid}.r1" / "requests.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    for r in rows:
        if r.get("key") == key:
            f(r)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def refresh_ledger(raw: Path):
    """The ledger the g7a runner would have written for A1 (realization_of with the v2 rule), then re-sum."""
    b = A.Boot("A1", 1, raw / "boots" / "A1.r1")
    part = G.v2_part(b)

    def f(d):
        d["realization"]["parts"]["ABORT_A"] = part
        d["realization"]["realized"] = bool(part["realized"])
    edit_json(raw / "boots" / "A1.r1" / "result.json", f)
    resum(raw)


def build_raw(dst: Path) -> Path:
    raw = dst / "raw"
    (raw / "boots").mkdir(parents=True)
    for bid in ("U1", "A1"):
        shutil.copytree(JOB3 / "raw" / "boots" / f"{bid}.r1", raw / "boots" / f"{bid}.r1")
    shutil.copy(JOB3 / "raw" / "substrate_runner.json", raw / "substrate_runner.json")
    plan = S.make_plan_g7a()
    (raw / "PLAN.json").write_text(json.dumps({"plan_sha": S.plan_sha(plan), "plan_variant": "g7a", **plan}, indent=1, sort_keys=True))
    (raw / "RUN_DONE.json").write_text(json.dumps({"job": S.JOB, "status": "DONE", "plan_sha": S.plan_sha(plan), "plan_variant": "g7a", "boots": [{"id": "U1"}, {"id": "A1"}], "carried": [], "boots_filter": None}))
    (raw / "harness_seal_sha256.txt").write_text(R.sha_file(LG / "LCG_HARNESS_SHA256") + "\n")
    refresh_ledger(raw)
    return raw


@unittest.skipUnless(HAVE, "Job 3 raw data (lcg_runs/) not present")
class TestG7aAnalyzer(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="g7a_"))
        self.raw = build_raw(self.d)
        self.job3 = JOB3 / "VERDICT.json"

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def run_an(self, job3=None):
        return G.analyze(self.raw, job3 or self.job3)

    def test_pass_path_through_corrected_branch(self):
        v = self.run_an()
        self.assertEqual(v["g7a"]["realization"]["branch"], "corrected")
        self.assertEqual(v["g7a"]["label"], "PASS", v["g7a"]["question"])
        self.assertEqual(v["g7a"]["question"]["n_judged_pairs"], 2)
        self.assertEqual(v["g7b_job3"]["label"], "PASS")
        self.assertEqual(v["g7"]["label"], "PASS")
        self.assertEqual(v["gate"]["label"], "PASS", v["gate"])
        self.assertTrue(v["integrity"]["ok"], v["integrity"]["problems"])
        self.assertEqual(v["questions"]["G7"]["label"], "PASS")
        self.assertEqual(v["questions"]["G5"]["label"], "PASS")                       # Job 3 labels carried unchanged
        self.assertEqual(v["analyzer"]["sha256"], A.sha_file(Path(G.__file__)))
        self.assertTrue(v["job3_verdict"]["analyzer_sha_is_frozen_one"])
        self.assertIn("G-6", v["limitations"][0])

    def test_tolerates_two_boot_raw_dir(self):
        self.assertEqual(sorted(A.Ctx(self.raw).all), ["A1", "U1"])

    def test_unrefreshed_ledger_is_not_realized_and_gate_incomplete(self):
        """The Job 3 ledger (old rule: not realized) is part of the judgment (q_g7 ledger check): a ledger claimed by only one of the two does not count."""
        def f(d):
            d["realization"]["parts"]["ABORT_A"] = {"realized": False, "why": ["no abort_inflight record for the request"], "abort_inflight": []}
            d["realization"]["realized"] = False
        edit_json(self.raw / "boots" / "A1.r1" / "result.json", f)
        resum(self.raw)
        v = self.run_an()
        self.assertEqual(v["g7a"]["label"], "NOT_REALIZED")
        self.assertEqual(v["g7"]["label"], "NOT_REALIZED")
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")
        self.assertIn("G7 NOT_REALIZED", v["gate"]["why"])

    def test_unrealized_when_send_outside_chunk(self):
        def f(d):
            d["scene_results"]["ABORT_A"]["abort_sent_wall"] += 5.0
        edit_json(self.raw / "boots" / "A1.r1" / "result.json", f)
        refresh_ledger(self.raw)
        v = self.run_an()
        self.assertEqual(v["g7a"]["label"], "NOT_REALIZED")
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")
        self.assertTrue(any("(2)" in x for x in v["g7a"]["realization"]["why"]))

    def test_resend_output_difference_is_fail(self):
        def f(r):
            r["out_ids"][3] += 1
        edit_reqs(self.raw, "A1", "ABA:resend", f)
        resum(self.raw)
        v = self.run_an()
        self.assertEqual(v["g7a"]["label"], "FAIL")
        self.assertEqual(v["g7"]["label"], "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")
        self.assertIn("G7 FAIL", v["gate"]["why"])

    def test_pa_after_logprob_bit_difference_is_fail(self):
        import struct

        def f(r):
            b = bytearray(struct.pack(">d", float(r["lp"][5])))
            b[-1] ^= 1
            r["lp"][5] = struct.unpack(">d", bytes(b))[0]
        edit_reqs(self.raw, "A1", "PA:after", f)
        resum(self.raw)
        self.assertEqual(self.run_an()["gate"]["label"], "FAIL")

    def test_server_death_of_a1_is_fail(self):
        def f(d):
            d["status"] = "DEAD"
            d["reason"] = "server died (test)"
            d["alive_at_end"] = False
        edit_json(self.raw / "boots" / "A1.r1" / "result.json", f)
        resum(self.raw)
        v = self.run_an()
        self.assertEqual(v["g7a"]["label"], "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")

    def test_leak_line_is_fail(self):
        p = self.raw / "boots" / "A1.r1" / "server.log"
        p.write_text(p.read_text() + "\nmemory leak detected in token_to_kv_pool\n")
        resum(self.raw)
        self.assertEqual(self.run_an()["g7a"]["label"], "FAIL")

    def test_error_in_resend_request_is_fail(self):
        edit_reqs(self.raw, "A1", "ABA:resend", lambda r: r.update(error="boom"))
        resum(self.raw)
        self.assertEqual(self.run_an()["g7a"]["label"], "FAIL")

    def test_abort_request_error_is_exempt(self):
        edit_reqs(self.raw, "A1", "ABA:abort", lambda r: r.update(error="x"))             # the aborted request itself may end any way (q_g7 exempts it); (4) still reads finish / tokens only
        resum(self.raw)
        self.assertEqual(self.run_an()["g7a"]["label"], "PASS")

    def test_u1_reference_output_difference_is_fail(self):
        def f(r):
            r["out_ids"][0] += 1
        edit_reqs(self.raw, "U1", "REF:ABA", f)
        resum(self.raw)
        self.assertEqual(self.run_an()["g7a"]["label"], "FAIL")

    def test_integrity_problem_demotes_pass_only(self):
        (self.raw / "PLAN.json").write_text(json.dumps({"plan_sha": "x", "plan_variant": "g7a"}))
        resum(self.raw)
        v = self.run_an()
        self.assertFalse(v["integrity"]["ok"])
        self.assertEqual(v["g7"]["label"], "PASS")
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")
        self.assertIn("integrity", v["gate"]["why"][0])

    def test_plan_variant_mismatch_is_integrity_problem(self):
        edit_json(self.raw / "RUN_DONE.json", lambda d: d.update(plan_variant="default"))
        resum(self.raw)
        v = self.run_an()
        self.assertTrue(any("plan_variant" in x for x in v["integrity"]["problems"]))
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")

    def test_extra_boot_is_integrity_problem(self):
        shutil.copytree(self.raw / "boots" / "U1.r1", self.raw / "boots" / "A0.r1")
        resum(self.raw)
        self.assertTrue(any("boot dirs" in x for x in self.run_an()["integrity"]["problems"]))

    def test_job3_fail_is_never_erased(self):
        j3 = json.loads(self.job3.read_text())
        j3["questions"]["G7"]["fails"] = [{"kind": "mismatch", "detail": "IAB:I:A vs U1:REF:IA16: token ids differ at 3"}]
        p = self.d / "j3.json"
        p.write_text(json.dumps(j3))
        v = self.run_an(p)
        self.assertEqual(v["g7b_job3"]["label"], "FAIL")
        self.assertEqual(v["g7"]["label"], "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")

    def test_job3_b_block_stays(self):
        j3 = json.loads(self.job3.read_text())
        j3["questions"]["G7"]["blocks"].append({"label": "UNRESOLVED", "detail": "IAB: something"})
        p = self.d / "j3.json"
        p.write_text(json.dumps(j3))
        v = self.run_an(p)
        self.assertEqual(v["g7"]["label"], "UNRESOLVED")
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")

    def test_addendum_does_not_apply_without_a_block(self):
        j3 = json.loads(self.job3.read_text())
        j3["questions"]["G7"]["blocks"] = []
        p = self.d / "j3.json"
        p.write_text(json.dumps(j3))
        with self.assertRaises(ValueError):
            self.run_an(p)
        r = subprocess.run([sys.executable, str(LG / "lcg_analyze_g7a.py"), "--raw", str(self.raw), "--job3-verdict", str(p), "--out", str(self.d / "o.json")], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 2)

    def test_other_job3_fail_keeps_gate_fail_and_other_blocks_keep_incomplete(self):
        j3 = json.loads(self.job3.read_text())
        j3["questions"]["G5"]["label"] = "UNRESOLVED"
        p = self.d / "j3.json"
        p.write_text(json.dumps(j3))
        self.assertEqual(self.run_an(p)["gate"]["label"], "INCOMPLETE")
        j3["questions"]["G3"]["label"] = "FAIL"
        p.write_text(json.dumps(j3))
        self.assertEqual(self.run_an(p)["gate"]["label"], "FAIL")

    def test_job3_analyzer_sha_not_frozen_demotes_pass(self):
        j3 = json.loads(self.job3.read_text())
        j3["analyzer"]["sha256"] = "0" * 64
        p = self.d / "j3.json"
        p.write_text(json.dumps(j3))
        self.assertEqual(self.run_an(p)["gate"]["label"], "INCOMPLETE")

    def test_baseline_unstable_demotes_mismatch(self):
        j3 = json.loads(self.job3.read_text())
        j3["questions"]["G0"]["label"] = "BASELINE_UNSTABLE"
        p = self.d / "j3.json"
        p.write_text(json.dumps(j3))
        edit_reqs(self.raw, "A1", "ABA:resend", lambda r: r["out_ids"].__setitem__(3, r["out_ids"][3] + 1))
        resum(self.raw)
        v = self.run_an(p)
        self.assertEqual(v["g7a"]["label"], "UNRESOLVED")
        self.assertNotEqual(v["gate"]["label"], "PASS")

    def test_real_abort_a_is_restored_after_the_call(self):
        orig = R.real_abort_a
        self.run_an()
        self.assertIs(R.real_abort_a, orig)

    def test_same_code_path_as_q_g7_on_the_existing_branch(self):
        """When the abort_inflight record exists ([기존]) q_g7a judges exactly what the frozen q_g7 judges for (a): same fails / blocks / pair counts on a raw tree whose A1 has the hook record."""
        p = self.raw / "boots" / "A1.r1" / "layerchunk.jsonl"
        recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        rid = "lcg.A1.ABA:abort.end"
        ent = {"ev": S.ABORT_EV, "rid": rid, "ord": 64, "next_cell": 3, "wall": 1797794571.57}
        i = next(k for k, r in enumerate(recs) if r.get("ev") == "cell" and r.get("ord") == 64 and r.get("i") == 1)
        recs.insert(i, ent)
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
        resum(self.raw)
        refresh_ledger(self.raw)
        ctx = A.Ctx(self.raw)
        part = G.v2_part(ctx.b("A1"))
        self.assertEqual(part["branch"], "existing")
        self.assertTrue(part["realized"])
        qa = G.q_g7a(ctx).as_dict()
        # frozen q_g7 sees the same existing-branch realization through the ledger / rule it has always used
        ctx2 = A.Ctx(self.raw)
        q_old = A.q_g7(ctx2)
        self.assertEqual(qa["label"], "PASS")
        self.assertEqual([f for f in qa["fails"]], [f for f in q_old.fails])
        self.assertEqual(qa["n_judged_pairs"], q_old.judged)

    def test_cli_writes_verdict_and_html(self):
        out, html_ = self.d / "V.json", self.d / "S.html"
        r = subprocess.run([sys.executable, str(LG / "lcg_analyze_g7a.py"), "--raw", str(self.raw), "--job3-verdict", str(self.job3), "--out", str(out), "--html", str(html_)],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        v = json.loads(out.read_text())
        self.assertEqual(v["gate"]["label"], "PASS")
        self.assertIn("sha256", v["analyzer"])
        self.assertIn("G7(a)", html_.read_text())
        self.assertEqual(json.loads(r.stdout.strip().splitlines()[-1]), {"G7a": "PASS", "G7": "PASS", "gate": "PASS"})

    # ------------------------------------------------------------------ audit r1 repairs
    def write_j3(self, mod, pin=True):
        j3 = json.loads(self.job3.read_text())
        mod(j3)
        (self.d / "j3").mkdir(exist_ok=True)
        p = self.d / "j3" / "j3.json"
        p.write_text(json.dumps(j3))
        return p

    def run_pinned(self, p):
        with mock.patch.object(G, "JOB3_VERDICT_FILE_SHA256", A.sha_file(p)):
            return G.analyze(self.raw, p)

    def test_same_job_evidence_is_pass_on_the_clean_raw(self):
        v = self.run_an()
        self.assertEqual(v["same_job_evidence"]["label"], "PASS", v["same_job_evidence"])
        self.assertGreater(v["same_job_evidence"]["n_judged_pairs"], 10)
        self.assertEqual(v["gate"]["labels"]["SAME_JOB"], "PASS")

    def test_a1_g6_cold_output_difference_is_gate_fail(self):
        edit_reqs(self.raw, "A1", "G6:cold", lambda r: r["out_ids"].__setitem__(2, r["out_ids"][2] + 1))
        resum(self.raw)
        v = self.run_an()
        self.assertEqual(v["g7"]["label"], "PASS")                                          # q_g7 alone would not see it (the audit's MAJOR 1)
        self.assertEqual(v["same_job_evidence"]["label"], "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")
        self.assertIn("SAME_JOB FAIL", v["gate"]["why"])

    def test_a1_s_and_m_differences_and_errors_are_gate_fail(self):
        keys = [k for k in {q["key"] for q in A.read_jsonl(self.raw / "boots" / "A1.r1" / "requests.jsonl")}]
        skey = next(k for k in sorted(keys) if k.startswith("S:"))
        mkey = next(k for k in sorted(keys) if k.startswith("M:"))
        for key, f in ((skey, lambda r: r["out_ids"].__setitem__(0, r["out_ids"][0] + 1)), (mkey, lambda r: r["lp"].__setitem__(1, r["lp"][1] + 1e-9)),
                       (skey, lambda r: r.update(error="boom")), ("G6:second", lambda r: r.update(finish="abort"))):
            shutil.rmtree(self.raw)
            self.raw = build_raw(self.d / "x")
            edit_reqs(self.raw, "A1", key, f)
            resum(self.raw)
            v = self.run_an()
            self.assertEqual(v["gate"]["label"], "FAIL", (key, v["same_job_evidence"]["fails"][:2]))

    def test_u1_request_error_and_death_are_gate_fail(self):
        key = next(k for k in sorted({q["key"] for q in A.read_jsonl(self.raw / "boots" / "U1.r1" / "requests.jsonl")}) if k.startswith("REF:IA"))
        edit_reqs(self.raw, "U1", key, lambda r: r.update(error="boom"))
        resum(self.raw)
        v = self.run_an()
        self.assertEqual(v["same_job_evidence"]["label"], "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")
        shutil.rmtree(self.raw)
        self.raw = build_raw(self.d / "y")
        edit_json(self.raw / "boots" / "U1.r1" / "result.json", lambda d: d.update(status="DEAD", alive_at_end=False, reason="died"))
        resum(self.raw)
        self.assertEqual(self.run_an()["gate"]["label"], "FAIL")

    def test_aborted_request_error_alone_is_not_a_fail(self):
        edit_reqs(self.raw, "A1", "ABA:abort", lambda r: r.update(error="x"))
        resum(self.raw)
        self.assertEqual(self.run_an()["same_job_evidence"]["label"], "PASS")

    def test_non_fail_non_pass_same_job_label_caps_at_incomplete(self):
        p = self.raw / "boots" / "A1.r1" / "requests.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows if r["key"] != "G6:cold"))        # a registered pair is missing -> UNRESOLVED (C-1), not FAIL
        resum(self.raw)
        v = self.run_an()
        self.assertEqual(v["same_job_evidence"]["label"], "UNRESOLVED")
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")

    def test_job3_g0_baseline_unstable_does_not_demote_same_job_fails(self):
        edit_reqs(self.raw, "A1", "G6:cold", lambda r: r["out_ids"].__setitem__(2, r["out_ids"][2] + 1))
        resum(self.raw)
        p = self.write_j3(lambda j: j["questions"]["G0"].update(label="BASELINE_UNSTABLE"))
        self.assertEqual(self.run_pinned(p)["gate"]["label"], "FAIL")

    def test_job3_integrity_not_ok_demotes_pass(self):
        p = self.write_j3(lambda j: j["integrity"].update(ok=False))
        self.assertEqual(self.run_pinned(p)["gate"]["label"], "INCOMPLETE")
        p = self.write_j3(lambda j: j.pop("integrity"))
        self.assertEqual(self.run_pinned(p)["gate"]["label"], "INCOMPLETE")
        p = self.write_j3(lambda j: None)                                                       # control: same content re-written, pin patched -> PASS
        self.assertEqual(self.run_pinned(p)["gate"]["label"], "PASS")

    def test_job3_verdict_file_sha_is_pinned(self):
        self.assertEqual(A.sha_file(self.job3), G.JOB3_VERDICT_FILE_SHA256)
        v = self.run_an()
        self.assertTrue(v["job3_verdict"]["file_sha256_is_pinned_one"])
        p = self.write_j3(lambda j: None)                                                       # semantically equal, different bytes
        v = G.analyze(self.raw, p)
        self.assertFalse(v["job3_verdict"]["file_sha256_is_pinned_one"])
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")
        self.assertIn("file sha256", v["gate"]["why"][0])

    def test_final_gate_pass_needs_every_flag(self):
        j3 = json.loads(self.job3.read_text())
        self.assertEqual(G.final_gate(j3, "PASS", True, True)["label"], "PASS")
        for kw in ({"integ_ok": False}, {"job3_sha_ok": False}, {"sj_label": "UNRESOLVED"}, {"job3_integrity_ok": False}, {"job3_file_ok": False}):
            args = dict(integ_ok=True, job3_sha_ok=True, sj_label="PASS", job3_integrity_ok=True, job3_file_ok=True)
            args.update(kw)
            self.assertEqual(G.final_gate(j3, "PASS", args["integ_ok"], args["job3_sha_ok"], args["sj_label"], args["job3_integrity_ok"], args["job3_file_ok"])["label"], "INCOMPLETE", kw)
        self.assertEqual(G.final_gate(j3, "PASS", True, True, "FAIL")["label"], "FAIL")

    def test_substrate_of_both_jobs_and_u1_comparison_are_recorded(self):
        v = self.run_an()
        self.assertTrue(v["substrate"]["this_job"] and v["substrate"]["job3"])
        self.assertEqual(len(v["substrate"]["this_job"][0]), 3)                                  # uuid, driver, host
        self.assertTrue(v["substrate"]["same_gpu_and_host"])
        u = v["u1_vs_job3_u1"]
        self.assertTrue(u["available"])
        self.assertEqual((u["n_differ"], u["n_unusable"]), (0, 0))
        self.assertGreater(u["n_equal"], 20)

    def test_u1_vs_u1_difference_is_descriptive_only(self):
        edit_reqs(self.raw, "U1", "REF:IB", lambda r: r["out_ids"].__setitem__(1, r["out_ids"][1] + 1))      # a key no same-Job pair uses
        resum(self.raw)
        v = self.run_an()
        u = v["u1_vs_job3_u1"]
        self.assertEqual(u["n_differ"], 1)
        self.assertTrue(u["differing"][0].startswith("REF:IB"))
        self.assertEqual(v["gate"]["label"], "PASS")                                              # labels unaffected
        p = self.write_j3(lambda j: None)
        self.assertFalse(G.u1_vs_u1(A.Ctx(self.raw), p)["available"])                            # no raw dir next to this verdict file

    def test_caveat_sentence_verbatim_in_output_and_addendum(self):
        v = self.run_an()
        self.assertIn(G.CAVEAT_CORRECTED, v["limitations"])
        self.assertIn("칸 사이 중단(next_cell < n)은 이 장면에서 일어나지 않았고 검사되지 않았다", G.CAVEAT_CORRECTED)
        add = html.unescape((LG / "PREREG_LCGATE_G7a_addendum_rev1.1_2026-12-21.html").read_text())
        self.assertIn(G.CAVEAT_CORRECTED, add)
        for s in G.DISCLOSURES:
            self.assertIn(s, v["disclosures"])

    def test_addendum_rev11_registers_every_repair(self):
        add = html.unescape((LG / "PREREG_LCGATE_G7a_addendum_rev1.1_2026-12-21.html").read_text())
        for s in ("R1 ", "R2 ", "R3 ", "R4 ", "R5 ", "R6 ", "R7 ", "R8 ", "정확히 ceil(ABORT_A_LEN / chunked_prefill_size) = 8개", "T+6", "message = \"Aborted\"", "같은 Job 증거", "FAIL이다", "최대 INCOMPLETE",
                  "공시 #18의 예외", "G0가 없다", "처음 기록된 것만 유효", "새 U1 = Job 3 U1", "JOB3_VERDICT_FILE_SHA256", "PLAN_SHA_REGISTERED", "SUPERSEDED"):
            self.assertIn(s, add, s)
        self.assertIn("SUPERSEDED", (LG / "PREREG_LCGATE_G7a_addendum_rev1_2026-12-21.html").read_text())

    def test_same_job_includes_the_g4_no_pair_block(self):
        """q_g4 on A1 adds NOT_REALIZED when no M repetition has a signature-matched pair; q_g123 alone would not say so."""
        import re as _re
        p = self.raw / "boots" / "A1.r1" / "server.log"
        p.write_text("\n".join(x for x in p.read_text().splitlines() if "Prefill batch" not in x) + "\n")
        resum(self.raw)
        v = self.run_an()
        self.assertTrue(any("no signature-matched M pair" in b["detail"] for b in v["same_job_evidence"]["blocks"]), v["same_job_evidence"]["blocks"])
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")

    def test_reading_choices_pinned(self):
        self.assertEqual(G.READING_CHOICES, tuple(f"G-{i}" for i in range(1, 10)))
        for k in G.READING_CHOICES:
            self.assertIn(k + "  ", Path(G.__file__).read_text())


if __name__ == "__main__":
    unittest.main()
