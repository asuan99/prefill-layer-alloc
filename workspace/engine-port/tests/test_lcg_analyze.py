"""CPU tests of the layerchunk correctness gate judgment code (results/layerchunk_gate/lcg_analyze.py), PREREG_LCGATE rev1.3 sec 4-6 + sec 0-rev1.3.

The raw trees are the REAL harness layout: the sealed runner (lcg_runner.run_job) drives the harness's own loopback fake server (tests/test_lcg_harness.py FakeWorld / FakeEngine) through
the full 19-boot plan once (setUpModule), with two test-side additions to the fake that do not touch the sealed files:
  * the fake logs one stock-format "Prefill batch, #new-seq: .., #new-token: .., #cached-token: .." line (ms stamp, UTC) per chunk, as SGLang's report_prefill_stats does (G4 signature input);
  * when the fake engine "dies" (die_on_mut, VR) every open request ends with an error, as a dead server's closed sockets would (the stock fake keeps B's socket open for request_timeout,
    and the late record breaks BOOT_SHA256SUMS: audit r2 "daemon-thread" note).
VS outputs are then perturbed (the fake's tokens do not depend on the mutation) so the base tree is the GATE PASS path; every other test mutates a copy of it (re-summed like lcg_job.sh unless
the test is about integrity) and checks one label path or one mutant (dropping a FAIL pair, an empty pair set, a last-bit logprob change, ...).
Run with PYTHONDONTWRITEBYTECODE=1.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LG = ENG / "results" / "layerchunk_gate"
sys.path.insert(0, str(LG))
sys.path.insert(0, str(ENG / "tests"))
import lcg_spec as S  # noqa: E402
import lcg_runner as R  # noqa: E402
import lcg_analyze as A  # noqa: E402
import test_lcg_harness as T  # noqa: E402

BASE = {}


# ====================================================================================================================== fixture
def _patch_fake():
    orig_finish, orig_step = T.FakeEngine.finish_chunk, T.FakeEngine.step_cell

    def finish_chunk(self, req, length, final):
        t = time.time()
        cached = req.cached if req.done_tokens == req.cached else 0
        self.log(time.strftime("[%Y-%m-%d %H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1000):03d} TP0] Prefill batch, #new-seq: 1, #new-token: {length}, "
                 f"#cached-token: {cached}, token usage: 0.00, #running-req: 0, #queue-req: 0, ")
        return orig_finish(self, req, length, final)

    def step_cell(self):
        r = orig_step(self)
        if self.dead:                                            # a dead server closes its sockets: every open request ends with an error now
            reqs = list(self.waiting) + list(self.running) + ([self.active["req"]] if self.active else [])
            for q in reqs:
                if not q.done:
                    q.finish_with("abort", error="server died")
        return r

    T.FakeEngine.finish_chunk, T.FakeEngine.step_cell = finish_chunk, step_cell
    return orig_finish, orig_step


def _ctx(world, tmp):
    trees = {"U": "/fake/trees/U/python", "A": "/fake/trees/A/python"}
    return R.Ctx("python", str(Path(tmp) / "cache"), trees, str(Path(tmp) / "snap"), base_env={"PATH": "/usr/bin", "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "0"},
                 spawn=world.spawn, run_cmd=world.run_cmd, port=world.port, idle_settle=0.01, poll_s=0.002, ready_poll=0.02, idle_poll=0.01, boot_timeout=60, request_timeout=20)


def resum(raw: Path, boots=None):
    """Re-write BOOT_SHA256SUMS of the given boot dirs (all when None) and the raw SHA256SUMS exactly as lcg_job.sh does (find . -type f ! -name SHA256SUMS | sort | sha256sum)."""
    for d in sorted((raw / "boots").iterdir()):
        if boots is None or d.name.split(".r")[0] in boots:
            R.write_sums(d, R.BOOT_SUMS)
    rows = []
    for p in sorted(raw.rglob("*"), key=lambda x: "./" + str(x.relative_to(raw))):
        if p.is_file() and p.name != "SHA256SUMS":
            rows.append(f"{R.sha_file(p)}  ./{p.relative_to(raw)}")
    (raw / "SHA256SUMS").write_text("\n".join(rows) + "\n")


def flip_last_bit(x: float) -> float:
    b = bytearray(struct.pack(">d", float(x)))
    b[-1] ^= 1
    return struct.unpack(">d", bytes(b))[0]


def bdir(raw, bid):
    return raw / "boots" / f"{bid}.r1"


def edit_reqs(raw, bid, fn):
    """fn(list of records) -> list of records (in place edits allowed)."""
    p = bdir(raw, bid) / "requests.jsonl"
    recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    recs = fn(recs)
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))


def edit_key(raw, bid, key, fn):
    def f(recs):
        hit = 0
        for r in recs:
            if r["key"] == key:
                fn(r)
                hit += 1
        assert hit, (bid, key)
        return recs
    edit_reqs(raw, bid, f)


def edit_jsonl(raw, bid, fn):
    p = bdir(raw, bid) / "layerchunk.jsonl"
    recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    recs = fn(recs)
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))


def edit_json(raw, bid, name, fn):
    p = bdir(raw, bid) / name
    d = json.loads(p.read_text())
    d = fn(d) or d
    p.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")


def flip_lp(raw, bid, key, j=5):
    def f(r):
        r["lp"][j] = flip_last_bit(r["lp"][j])
    edit_key(raw, bid, key, f)


def setUpModule():
    tmp = Path(tempfile.mkdtemp(prefix="lcga_"))
    BASE["tmp"] = tmp
    saved = _patch_fake()
    try:
        w = T.FakeWorld(boot_opts={"VR": {"die_on_mut": True}})
        raw = tmp / "base" / "raw"
        rc = R.run_job(_ctx(w, tmp / "base"), raw, plan=S.make_plan())
        BASE["rc"] = rc
        w2 = T.FakeWorld()
        raw2 = tmp / "alive" / "raw"
        R.run_job(_ctx(w2, tmp / "alive"), raw2, plan=T.small_plan("VR"))
        BASE["alive_vr"] = bdir(raw2, "VR")
    finally:
        T.FakeEngine.finish_chunk, T.FakeEngine.step_cell = saved
    (raw / "harness_seal_sha256.txt").write_text(R.sha_file(LG / "LCG_HARNESS_SHA256") + "\n")
    flip_lp(raw, "VS", "G6:second")                                  # V2 DETECTED path (the fake's tokens ignore the mutation)
    resum(raw)
    BASE["raw"] = raw


def tearDownModule():
    shutil.rmtree(BASE["tmp"], ignore_errors=True)


class Base(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="lcga_case_"))
        self.raw = self.d / "raw"
        shutil.copytree(BASE["raw"], self.raw)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def verdict(self, sums=True):
        if sums:
            resum(self.raw)
        return A.analyze(self.raw)

    def L(self, v, q):
        return v["questions"][q]["label"]

    def assertNotPass(self, v):
        self.assertNotEqual(v["gate"]["label"], "PASS", v["gate"])


# ====================================================================================================================== base
class TestBase(Base):
    def test_fixture_is_the_real_layout(self):
        self.assertEqual(BASE["rc"], 0)
        self.assertEqual(sorted(p.name.split(".r")[0] for p in (self.raw / "boots").iterdir()), sorted(S.EXPECTED_BOOT_IDS))
        for f in ("PLAN.json", "RUN_DONE.json", "SHA256SUMS", "harness_seal_sha256.txt"):
            self.assertTrue((self.raw / f).exists(), f)
        self.assertEqual(json.loads((bdir(self.raw, "VR") / "result.json").read_text())["status"], "DEAD")

    def test_gate_pass_path(self):
        v = self.verdict()
        self.assertTrue(v["integrity"]["ok"], v["integrity"])
        for q in ("G0",) + A.GATE_QS:
            self.assertEqual(self.L(v, q), "PASS", (q, v["questions"][q]))
        self.assertEqual(self.L(v, "V1"), "DETECTED", v["questions"]["V1"])
        self.assertEqual(self.L(v, "V2"), "DETECTED", v["questions"]["V2"])
        self.assertEqual(self.L(v, "G8"), "EXCLUDED")
        self.assertEqual(v["gate"]["label"], "PASS", v["gate"])
        self.assertTrue(v["questions"]["V1"]["death_path"]["all"])
        self.assertIn(A.DISCLOSURE_M2, v["disclosures"])                                  # (3) was read -> the m2 disclosure line
        self.assertIn(A.DISCLOSURE_D2, v["disclosures"])                                  # R-3: G5 read C-2's stream order on the GATE PASS path
        for s in A.DISCLOSURES_ALWAYS:
            self.assertIn(s, v["disclosures"])
        self.assertNotIn(A.DISCLOSURE_MINOR_M4, v["disclosures"])
        self.assertGreater(v["questions"]["G4"]["n_judged_pairs"], 0)
        self.assertEqual(v["questions"]["G5"]["notes"][0]["coverage"], {k: True for k in ("l13_A1", "l14", "l15", "l42_A3", "k3")})
        self.assertEqual(v["descriptive"], {})

    def test_vs_unperturbed_is_missed_and_g6_vacuous(self):
        flip_lp(self.raw, "VS", "G6:second")                                               # flip back: equal again
        v = self.verdict()
        self.assertEqual(self.L(v, "V2"), "MISSED")
        self.assertEqual(self.L(v, "G6"), "VACUOUS")
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")

    def test_labels_are_registered_and_readings_listed(self):
        v = self.verdict()
        for k, d in v["questions"].items():
            self.assertIn(d["label"], A.G_LABELS | A.V_LABELS | {"EXCLUDED"}, k)
        for c in A.CONSERVATIVE_READINGS:
            self.assertRegex(A.__doc__, rf"(?m)^\s+{re.escape(c)}\s", c)
        self.assertEqual(len(A.CONSERVATIVE_READINGS), len(re.findall(r"(?m)^  C-\d+ ", A.__doc__)))
        self.assertEqual(v["analyzer"]["sha256"], R.sha_file(LG / "lcg_analyze.py"))


# ====================================================================================================================== equality (sec 4)
class TestEquality(unittest.TestCase):
    def rec(self, lp, ids=None):
        ids = ids or list(range(1000, 1000 + len(lp)))
        return {"error": None, "http_status": 200, "finish": "length", "out_ids": ids, "lp": lp, "max_new": len(lp)}

    def test_bitwise(self):
        a = self.rec([-0.5, -1.25])
        self.assertTrue(A.outputs_equal(a, self.rec([-0.5, -1.25]))[0])
        self.assertFalse(A.outputs_equal(a, self.rec([-0.5, flip_last_bit(-1.25)]))[0])
        self.assertFalse(A.outputs_equal(self.rec([0.0]), self.rec([-0.0]))[0])
        self.assertFalse(A.outputs_equal(a, self.rec([-0.5, -1.25], ids=[1000, 1002]))[0])
        nan = float("nan")
        self.assertTrue(A.outputs_equal(self.rec([nan]), self.rec([nan]))[0])

    def test_request_problem(self):
        self.assertEqual(A.request_problem(self.rec([-1.0])), "")
        for k, v in (("error", "x"), ("http_status", 400), ("finish", "abort"), ("lp", None), ("lp", ["a"]), ("max_new", 2)):
            r = self.rec([-1.0])
            r[k] = v
            self.assertTrue(A.request_problem(r), k)

    def test_empty_question_is_not_pass(self):
        q = A.Q("Gx")
        self.assertEqual(q.label(), "UNRESOLVED")
        q.judged = 1
        self.assertEqual(q.label(), "PASS")
        q.block("NOT_REALIZED", "x")
        self.assertEqual(q.label(), "NOT_REALIZED")
        q.fail("death", "y")
        self.assertEqual(q.label(), "FAIL")


# ====================================================================================================================== mutants on G1-G3
class TestSolo(Base):
    def test_logprob_last_bit_fails(self):
        flip_lp(self.raw, "A3", "S:512:0")
        v = self.verdict()
        self.assertEqual(self.L(v, "G3"), "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")
        self.assertIn("G3 FAIL", v["gate"]["why"])

    def test_token_id_mismatch_fails(self):
        edit_key(self.raw, "A0", "S:8192:1", lambda r: r["out_ids"].__setitem__(0, r["out_ids"][0] + 1))
        v = self.verdict()
        self.assertEqual(self.L(v, "G1"), "FAIL")

    def test_dropping_a_fail_pair_is_not_pass(self):
        flip_lp(self.raw, "A3", "S:512:0")
        edit_reqs(self.raw, "A3", lambda rs: [r for r in rs if r["key"] != "S:512:0"])
        v = self.verdict()
        self.assertNotEqual(self.L(v, "G3"), "PASS")
        self.assertEqual(self.L(v, "G3"), "UNRESOLVED")
        self.assertNotPass(v)

    def test_empty_pair_set_is_not_pass(self):
        edit_reqs(self.raw, "A56", lambda rs: [])
        v = self.verdict()
        self.assertNotEqual(self.L(v, "G2"), "PASS")
        self.assertNotPass(v)
        for b in [p for p in (self.raw / "boots").iterdir() if p.name.startswith(("IA1", "IA3"))]:
            shutil.rmtree(b)
        v = self.verdict()
        self.assertNotEqual(self.L(v, "G5"), "PASS")
        self.assertNotPass(v)

    def test_request_error_fails(self):
        edit_key(self.raw, "A0", "S:512:2", lambda r: r.update(error="HTTP 500", http_status=500))
        self.assertEqual(self.L(self.verdict(), "G1"), "FAIL")

    def test_s_cached_tokens_exclusion(self):
        edit_key(self.raw, "A3", "S:512:0", lambda r: r.update(cached_tokens=5))
        v = self.verdict()
        self.assertEqual(self.L(v, "G3"), "INVALID")

    def test_invalid_boot_fail_evidence_counts(self):
        edit_json(self.raw, "A56", "result.json", lambda d: d["validity"].update(valid=False, problems=["synthetic"]))
        v = self.verdict()
        self.assertEqual(self.L(v, "G2"), "INVALID")
        flip_lp(self.raw, "A56", "S:65536:2")
        v = self.verdict()
        self.assertEqual(self.L(v, "G2"), "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")

    def test_death_is_fail_in_every_question_of_the_boot(self):
        edit_json(self.raw, "A3", "result.json", lambda d: d.update(status="DEAD", reason="synthetic"))
        v = self.verdict()
        for q in ("G3", "G4", "G6", "G9"):
            self.assertEqual(self.L(v, q), "FAIL", q)

    def test_reference_invalid_gives_no_pass(self):
        edit_json(self.raw, "U1", "result.json", lambda d: d["validity"].update(valid=False, problems=["synthetic"]))
        v = self.verdict()
        self.assertEqual(self.L(v, "G0"), "UNRESOLVED")
        for q in A.GATE_QS:
            self.assertNotEqual(self.L(v, q), "PASS", q)

    def test_boot_fail_before_vs_after_engine_validation(self):
        edit_json(self.raw, "A56", "result.json", lambda d: d.update(status="BOOT_FAIL", reason="DIED:1"))
        v = self.verdict()
        self.assertEqual(self.L(v, "G2"), "FAIL")                                          # JSONL boot record exists: the engine validated, then died
        edit_jsonl(self.raw, "A56", lambda rs: [])
        v = self.verdict()
        self.assertEqual(self.L(v, "G2"), "INVALID")


# ====================================================================================================================== G0 and C-7
class TestBaseline(Base):
    def test_baseline_unstable_demotes_only_mismatches(self):
        flip_lp(self.raw, "U2", "S:512:0")
        flip_lp(self.raw, "A3", "S:8192:0")
        v = self.verdict()
        self.assertEqual(self.L(v, "G0"), "BASELINE_UNSTABLE")
        self.assertEqual(self.L(v, "G3"), "UNRESOLVED")
        self.assertEqual(self.L(v, "V2"), "UNRESOLVED")                                   # mismatch-based DETECTED needs G0 PASS
        self.assertEqual(self.L(v, "V1"), "DETECTED")                                     # server-error DETECTED stands
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")
        with open(bdir(self.raw, "A1") / "server.log", "a") as fh:
            fh.write("ValueError: token_to_kv_pool_allocator memory leak detected! synthetic\n")
        v = self.verdict()
        self.assertEqual(self.L(v, "G7"), "FAIL")                                         # leak FAIL is not demoted
        self.assertEqual(v["gate"]["label"], "FAIL")

    def test_u_signature_differ_is_descriptive_in_g0(self):
        """Audit r1 R-1: U2 M rep 0 has another batch signature (#new-seq 1 -> 2 on its Prefill lines) and a different M:0:3 output -> rep 0 is not a G0 pair: G0 PASS,
        the A3 S mismatch stays G3 FAIL and the GATE FAIL.  The same mismatch on a signature-equal repetition is still BASELINE_UNSTABLE."""
        p = bdir(self.raw, "U2") / "server.log"
        recs = [json.loads(x) for x in (bdir(self.raw, "U2") / "requests.jsonl").read_text().splitlines() if x.strip()]
        rs = [r for r in recs if r.get("key", "").startswith("M:0:")]
        lo, hi = min(r["t_send_wall"] for r in rs) - 0.001, max(r["t_end_wall"] for r in rs) + 0.001
        out, n = [], 0
        for ln in p.read_text().splitlines(True):
            m = A.PREFILL_RX.match(ln)
            if m and lo <= A.parse_log_stamp(m.group(1), m.group(2)) <= hi:
                ln = ln.replace("#new-seq: 1,", "#new-seq: 2,")
                n += 1
            out.append(ln)
        self.assertGreater(n, 0)
        p.write_text("".join(out))
        flip_lp(self.raw, "U2", "M:0:3", j=1)
        flip_lp(self.raw, "A3", "S:512:0")
        v = self.verdict()
        self.assertEqual(self.L(v, "G0"), "PASS", v["questions"]["G0"])
        self.assertTrue(any(d["akey"] == "M:0:3" and d["result"] == "differ" for d in v["questions"]["G0"]["descriptive"]))
        self.assertEqual(self.L(v, "G3"), "FAIL")
        self.assertEqual(v["gate"]["label"], "FAIL")
        flip_lp(self.raw, "U2", "M:1:3", j=1)                                             # rep 1 signatures are equal -> judged
        self.assertEqual(self.L(self.verdict(), "G0"), "BASELINE_UNSTABLE")

    def test_u_request_error_on_unpaired_rep_is_not_hidden(self):
        """Audit r2 (2026-12-21): an error on U2 M:0:3 must block G0 (UNRESOLVED) even when rep 0's signatures differ (unpaired) -> GATE not PASS."""
        p = bdir(self.raw, "U2") / "server.log"
        recs = [json.loads(x) for x in (bdir(self.raw, "U2") / "requests.jsonl").read_text().splitlines() if x.strip()]
        rs = [r for r in recs if r.get("key", "").startswith("M:0:")]
        lo, hi = min(r["t_send_wall"] for r in rs) - 0.001, max(r["t_end_wall"] for r in rs) + 0.001
        out, n = [], 0
        for ln in p.read_text().splitlines(True):
            m = A.PREFILL_RX.match(ln)
            if m and lo <= A.parse_log_stamp(m.group(1), m.group(2)) <= hi:
                ln = ln.replace("#new-seq: 1,", "#new-seq: 2,")
                n += 1
            out.append(ln)
        self.assertGreater(n, 0)
        p.write_text("".join(out))

        def err(r):
            r["error"] = "injected"
        edit_key(self.raw, "U2", "M:0:3", err)
        v = self.verdict()
        self.assertEqual(self.L(v, "G0"), "UNRESOLVED", v["questions"]["G0"])
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")

    def test_u2_missing_keeps_fails(self):
        shutil.rmtree(bdir(self.raw, "U2"))
        v = self.verdict()
        self.assertEqual(self.L(v, "G0"), "UNRESOLVED")
        self.assertNotPass(v)
        flip_lp(self.raw, "A3", "S:512:0")
        v = self.verdict()
        self.assertEqual(self.L(v, "G3"), "FAIL")


# ====================================================================================================================== env / leak check (C-6)
class TestEnv(Base):
    def test_strict_mem_names_present_make_the_boot_invalid(self):
        for name in A.STRICT_MEM_NAMES:
            shutil.rmtree(self.raw)
            shutil.copytree(BASE["raw"], self.raw)
            edit_json(self.raw, "A1", "env_registered.json", lambda d: d.update({name: "1"}))
            v = self.verdict()
            self.assertEqual(self.L(v, "G7"), "INVALID", name)
            self.assertNotPass(v)

    def test_registered_env_value_and_own_knobs(self):
        edit_json(self.raw, "A3", "env_registered.json", lambda d: d.update(SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="1"))
        self.assertEqual(self.L(self.verdict(), "G9"), "INVALID")
        shutil.rmtree(self.raw)
        shutil.copytree(BASE["raw"], self.raw)
        edit_json(self.raw, "IA1_k0_l13", "env_registered.json", lambda d: d.update({S.ENV_FORCE: "2:13:32"}))
        v = self.verdict()
        self.assertFalse(v["boots"]["IA1_k0_l13"]["valid"])

    def test_the_fixture_job_env_idle_zero_was_scrubbed(self):
        """The fixture's Job env carries SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0; the harness scrubs it (R-3) and the analyzer sees it absent on every boot."""
        v = self.verdict()
        self.assertTrue(all(b["valid"] for b in v["boots"].values()), {k: b["problems"] for k, b in v["boots"].items() if not b["valid"]})


# ====================================================================================================================== G4 (C-3)
class TestG4(Base):
    def strip_prefill(self, bid):
        p = bdir(self.raw, bid) / "server.log"
        p.write_text("".join(ln for ln in p.read_text().splitlines(True) if "Prefill batch" not in ln))

    def test_no_signature_is_not_realized(self):
        self.strip_prefill("U1")
        v = self.verdict()
        self.assertEqual(self.L(v, "G4"), "NOT_REALIZED")
        self.assertNotPass(v)

    def test_signature_mismatch_unpairs_and_hides_no_error(self):
        p = bdir(self.raw, "A0") / "server.log"
        t = p.read_text()
        m0 = json.loads(next(x for x in (bdir(self.raw, "A0") / "requests.jsonl").read_text().splitlines() if '"M:0:0"' in x))
        lines = t.splitlines(True)
        out, done = [], False
        for ln in lines:
            m = A.PREFILL_RX.match(ln)
            if m and not done and m0["t_send_wall"] - 0.001 <= A.parse_log_stamp(m.group(1), m.group(2)) <= m0["t_end_wall"] + 0.001:
                ln = ln.replace(f"#new-token: {m.group(4)}", f"#new-token: {int(m.group(4)) + 1}")
                done = True
            out.append(ln)
        self.assertTrue(done)
        p.write_text("".join(out))
        flip_lp(self.raw, "A0", "M:0:1")                                                  # rep 0 is now unpaired: its mismatch is descriptive
        v = self.verdict()
        self.assertEqual(self.L(v, "G4"), "PASS", v["questions"]["G4"])
        self.assertTrue(any(d["akey"] == "M:0:1" and d["result"] == "differ" for d in v["questions"]["G4"]["descriptive"]))
        flip_lp(self.raw, "A0", "M:1:3")                                                  # rep 1 is paired
        self.assertEqual(self.L(self.verdict(), "G4"), "FAIL")

    def test_record_defect_blocks_pass(self):
        """chunk_end rids of the M window disagree with the Prefill lines (#new-seq 1, two rids of the same repetition) -> unpaired AND G4 cannot PASS (C-3)."""
        m0 = json.loads(next(x for x in (bdir(self.raw, "A56") / "requests.jsonl").read_text().splitlines() if '"M:0:0"' in x))
        r1 = A.rid_of("A56", "M:0:1")
        done = []

        def f(rs):
            for r in rs:
                if r.get("ev") == "chunk_end" and not done and m0["t_send_wall"] <= r["wall"] <= m0["t_end_wall"]:
                    r["rids"] = r["rids"] + [r1]
                    done.append(1)
            return rs
        edit_jsonl(self.raw, "A56", f)
        self.assertTrue(done)
        v = self.verdict()
        self.assertTrue(v["boots"]["A56"]["valid"], v["boots"]["A56"]["problems"])
        self.assertEqual(self.L(v, "G4"), "UNRESOLVED", v["questions"]["G4"]["blocks"])

    def test_m_request_error_fails_whatever_the_signature(self):
        self.strip_prefill("A56")
        edit_key(self.raw, "A56", "M:2:0", lambda r: r.update(error="no result for rid in batch response"))
        self.assertEqual(self.L(self.verdict(), "G4"), "FAIL")


# ====================================================================================================================== G5 (C-2, C-9, C-10)
class TestG5(Base):
    def break_batch1(self, bid):
        """A's last stream event after B's first (client order) -> not a valid pair."""
        b_first = min(w for w, n in next(json.loads(x) for x in (bdir(self.raw, bid) / "requests.jsonl").read_text().splitlines() if '"I:B"' in x)["stream_events"] if n >= 1)
        edit_key(self.raw, bid, "I:A", lambda r: r["stream_events"].__setitem__(-1, [b_first + 1.0, r["stream_events"][-1][1]]))

    def test_coverage_item_not_covered(self):
        for bid in ("IA1_k0_l13", "IA1_k2_l13"):
            self.break_batch1(bid)
        v = self.verdict()
        self.assertEqual(self.L(v, "G5"), "NOT_COVERED")
        self.assertFalse(v["questions"]["G5"]["notes"][0]["coverage"]["l13_A1"])

    def test_mismatch_on_not_valid_pair_is_descriptive(self):
        self.break_batch1("IA1_k0_l13")
        flip_lp(self.raw, "IA1_k0_l13", "I:B")
        v = self.verdict()
        self.assertNotEqual(self.L(v, "G5"), "FAIL")
        self.assertTrue(any(d["arm"] == "IA1_k0_l13" and d["result"] == "differ" for d in v["questions"]["G5"]["descriptive"]))

    def test_mismatch_on_valid_pair_fails_also_on_invalid_boot(self):
        edit_json(self.raw, "IA3_k2_l42", "result.json", lambda d: d["validity"].update(valid=False, problems=["synthetic"]))
        flip_lp(self.raw, "IA3_k2_l42", "I:A", j=2)
        v = self.verdict()
        self.assertEqual(self.L(v, "G5"), "FAIL")

    def test_no_valid_pair_is_not_realized(self):
        for p in (self.raw / "boots").iterdir():
            if p.name.startswith(("IA1", "IA3")):
                self.break_batch1(p.name.split(".r")[0])
        self.assertEqual(self.L(self.verdict(), "G5"), "NOT_REALIZED")

    def test_stop_layer_not_registered_unrealizes(self):
        edit_jsonl(self.raw, "IA3_k2_l42", lambda rs: [dict(r, b=28) if (r.get("ev") == "cell" and "stop" in r) else r for r in rs])
        v = self.verdict()
        cell = next(c for c in v["questions"]["G5"]["notes"][0]["cells"] if c["cell"] == "IA3_k2_l42")
        self.assertFalse(cell["candidates"][0]["realized"])

    def test_i_boot_death_fails(self):
        edit_json(self.raw, "IA1_k3_l15", "result.json", lambda d: d.update(status="DEAD", reason="synthetic"))
        self.assertEqual(self.L(self.verdict(), "G5"), "FAIL")

    def test_missing_retry_candidate_blocks(self):
        edit_json(self.raw, "IA1_k3_l15", "result.json", lambda d: d["realization"]["parts"]["I"].update(realized=False))
        v = self.verdict()
        self.assertTrue(any("IA1_k3_l15_c1" in b["detail"] for b in v["questions"]["G5"]["blocks"]))
        self.assertNotPass(v)


# ====================================================================================================================== G6 (C-20)
class TestG6(Base):
    def test_u1_second_cached_unrealized(self):
        for bid in ("U1", "A0", "A56", "A3", "A1", "VS"):
            edit_key(self.raw, bid, "G6:second", lambda r: r.update(cached_tokens=0))
        v = self.verdict()
        self.assertEqual(self.L(v, "G6"), "NOT_REALIZED")

    def test_cached_divergence_fails_even_when_unrealized(self):
        edit_key(self.raw, "U1", "G6:second", lambda r: r.update(cached_tokens=0))
        edit_key(self.raw, "U2", "G6:second", lambda r: r.update(cached_tokens=0))
        v = self.verdict()
        self.assertEqual(self.L(v, "G6"), "FAIL")                                         # arms still read 16384


# ====================================================================================================================== G7 (C-11)
class TestG7(Base):
    def test_abort_not_reached(self):
        edit_jsonl(self.raw, "A1", lambda rs: [r for r in rs if r.get("ev") != "abort_inflight"])
        v = self.verdict()
        self.assertEqual(self.L(v, "G7"), "NOT_REALIZED")
        flip_lp(self.raw, "A1", "PA:after")
        flip_lp(self.raw, "A1", "ABA:resend")
        v = self.verdict()
        self.assertEqual(self.L(v, "G7"), "NOT_REALIZED", v["questions"]["G7"])           # audit r1 R-2: unrealized cell -> outputs descriptive (C-11)
        self.assertTrue({"PA:after", "ABA:resend"} <= {d["akey"] for d in v["questions"]["G7"]["descriptive"] if d["result"] == "differ"})
        edit_key(self.raw, "A1", "PA:after", lambda r: r.update(error="synthetic"))
        self.assertEqual(self.L(self.verdict(), "G7"), "FAIL")                            # request errors stay FAIL
        shutil.rmtree(self.raw)
        shutil.copytree(BASE["raw"], self.raw)
        edit_jsonl(self.raw, "A1", lambda rs: [r for r in rs if r.get("ev") != "abort_inflight"])
        with open(bdir(self.raw, "A1") / "server.log", "a") as fh:
            fh.write("ValueError: token_to_kv_pool_allocator memory leak detected! synthetic\n")
        self.assertEqual(self.L(self.verdict(), "G7"), "FAIL")                            # leak stays FAIL
        shutil.rmtree(self.raw)
        shutil.copytree(BASE["raw"], self.raw)
        flip_lp(self.raw, "A1", "PA:after")
        self.assertEqual(self.L(self.verdict(), "G7"), "FAIL")                            # realized cell: mismatch FAIL

    def test_abort_b_not_between(self):
        def mv(rs):
            ab = [r for r in rs if r.get("ev") == "abort_inflight"]
            rest = [r for r in rs if r.get("ev") != "abort_inflight"]
            return rest + ab                                                              # after the next cell record
        edit_jsonl(self.raw, "IAB", mv)
        self.assertEqual(self.L(self.verdict(), "G7"), "NOT_REALIZED")

    def test_unrealized_iab_a_mismatch_is_not_realized(self):
        """Audit r1 R-2: IAB abort_inflight removed (not realized) + I:A last-bit change -> G7 NOT_REALIZED, GATE INCOMPLETE."""
        edit_jsonl(self.raw, "IAB", lambda rs: [r for r in rs if r.get("ev") != "abort_inflight"])
        flip_lp(self.raw, "IAB", "I:A", j=1)
        v = self.verdict()
        self.assertEqual(self.L(v, "G7"), "NOT_REALIZED", v["questions"]["G7"])
        self.assertTrue(any(d["arm"] == "IAB" and d["akey"] == "I:A" and d["result"] == "differ" for d in v["questions"]["G7"]["descriptive"]))
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")

    def test_resend_descriptive_is_unresolved(self):
        for bid in ("U1", "U2"):
            flip_lp(self.raw, bid, "G6:second")                                           # U1 cold != second (G0 still PASS)
        v = self.verdict()
        self.assertEqual(self.L(v, "G0"), "PASS")
        self.assertEqual(self.L(v, "G7"), "UNRESOLVED")

    def test_iab_a_mismatch_fails(self):
        flip_lp(self.raw, "IAB", "I:A", j=1)
        self.assertEqual(self.L(self.verdict(), "G7"), "FAIL")


# ====================================================================================================================== G9 (C-4, C-12)
class TestG9(Base):
    def scene(self, fn):
        edit_json(self.raw, "A3", "result.json", lambda d: fn(d["scene_results"]["G9"]["flush_update"]))

    def test_unsupported_processed_fails(self):
        edit_key(self.raw, "A3", "G9:U:regex", lambda r: r.update(error=None, http_status=200))
        self.assertEqual(self.L(self.verdict(), "G9"), "FAIL")

    def test_engine_kind_without_reject_record(self):
        rid = A.rid_of("A3", "G9:U:logprob")
        edit_jsonl(self.raw, "A3", lambda rs: [r for r in rs if not (r.get("ev") == "reject_request" and r.get("rid") == rid)])
        self.assertEqual(self.L(self.verdict(), "G9"), "NOT_REALIZED")

    def test_tokenizer_kind_with_reject_record(self):
        rid = A.rid_of("A3", "G9:U:input_embeds")
        edit_jsonl(self.raw, "A3", lambda rs: rs + [{"ev": "reject_request", "rid": rid, "wall": 0.0, "why": ["x"]}])
        self.assertEqual(self.L(self.verdict(), "G9"), "UNRESOLVED")

    def test_flush_paths(self):
        edit_jsonl(self.raw, "A3", lambda rs: [r for r in rs if r.get("ev") != "refuse_flush"])
        self.assertEqual(self.L(self.verdict(), "G9"), "NOT_REALIZED")
        self.scene(lambda fu: fu.update(flush_status=200))
        self.assertEqual(self.L(self.verdict(), "G9"), "FAIL")

    def test_update_paths(self):
        edit_jsonl(self.raw, "A3", lambda rs: [r for r in rs if r.get("ev") != "refuse_inflight"])
        self.assertEqual(self.L(self.verdict(), "G9"), "NOT_REALIZED")                    # failure without the tied record
        self.scene(lambda fu: fu.update(update_status=200, update_wall=1.0))              # success, no record, no chunk in flight -> rev1.3 (b)
        self.assertEqual(self.L(self.verdict(), "G9"), "NOT_REALIZED")
        walls = [r["wall"] for r in (json.loads(x) for x in (bdir(self.raw, "A3") / "layerchunk.jsonl").read_text().splitlines()) if r.get("ev") == "cell"]
        self.scene(lambda fu: fu.update(update_status=200, update_wall=walls[-2]))         # success while a chunk is in flight
        self.assertEqual(self.L(self.verdict(), "G9"), "FAIL")

    def test_supported_chunk_condition(self):
        rid = A.rid_of("A3", "G9:S:regex")
        edit_jsonl(self.raw, "A3", lambda rs: [dict(r, rids=r["rids"] + ["other"]) if (r.get("ev") == "chunk_end" and rid in r.get("rids", [])) else r for r in rs])
        v = self.verdict()
        self.assertEqual(self.L(v, "G9"), "UNRESOLVED")

    def test_supported_mismatch_fails(self):
        flip_lp(self.raw, "A3", "G9:F")
        self.assertEqual(self.L(self.verdict(), "G9"), "FAIL")


# ====================================================================================================================== V1 (rev1.3 (a), C-13)
class TestV1(Base):
    def test_each_death_condition_is_necessary(self):
        vr = bdir(self.raw, "VR")
        b_rid = A.rid_of("VR", "I:B")
        D = A.expected_boot("VR")["params"]["D"]
        muts = {
            "c1": lambda: edit_jsonl(self.raw, "VR", lambda rs: [r for r in rs if not (r.get("ev") == "chunk_end" and r.get("ord") == 2)]),
            "c2": lambda: edit_jsonl(self.raw, "VR", lambda rs: [dict(r, stop=D + 1) if (r.get("ev") == "cell" and "stop" in r) else r for r in rs]),
            "c3": lambda: edit_key(self.raw, "VR", "I:A", lambda r: r.update(stream_events=[])),
            "c4": lambda: edit_jsonl(self.raw, "VR", lambda rs: rs + [{"ev": "cell", "ord": 3, "i": 2, "b": 28, "wall": time.time() + 10, "c": {}}]),
        }
        for c, fn in muts.items():
            shutil.rmtree(self.raw)
            shutil.copytree(BASE["raw"], self.raw)
            fn()
            v = self.verdict()
            self.assertFalse(v["questions"]["V1"]["death_path"][c], c)
            self.assertEqual(self.L(v, "V1"), "UNRESOLVED", c)
            self.assertNotPass(v)
            self.assertIn(A.DISCLOSURE_M2, v["disclosures"])
        self.assertTrue(vr.exists() and b_rid)

    def test_c3_needs_strictly_more_tokens_after_the_stop(self):
        def f(r):
            ce2 = next(x for x in (json.loads(y) for y in (bdir(self.raw, "VR") / "layerchunk.jsonl").read_text().splitlines()) if x.get("ev") == "chunk_end" and x.get("ord") == 2)
            r["stream_events"] = [[w, n] for w, n in r["stream_events"] if w < ce2["wall"]]   # nothing received after the stop
        edit_key(self.raw, "VR", "I:A", f)
        self.assertEqual(self.L(self.verdict(), "V1"), "UNRESOLVED")

    def test_c3_equal_count_is_not_more(self):
        """(3) needs strictly MORE tokens after the stop cell than before ord 2's chunk_end: an equal count fails."""
        recs = [json.loads(y) for y in (bdir(self.raw, "VR") / "layerchunk.jsonl").read_text().splitlines()]
        ce2 = next(x for x in recs if x.get("ev") == "chunk_end" and x.get("ord") == 2)
        stop = next(x for x in recs if x.get("ev") == "cell" and "stop" in x)

        def f(r):
            before = [n for w, n in r["stream_events"] if w < ce2["wall"]]
            r["stream_events"] = [[w, n] for w, n in r["stream_events"] if w < ce2["wall"]] + [[stop["wall"] + 0.5, before[-1]]]
        edit_key(self.raw, "VR", "I:A", f)
        v = self.verdict()
        self.assertFalse(v["questions"]["V1"]["death_path"]["c3"])
        self.assertEqual(self.L(v, "V1"), "UNRESOLVED")

    def test_alive_mismatch_needs_g0_pass(self):
        self.use_alive()
        flip_lp(self.raw, "VR", "I:B")
        flip_lp(self.raw, "U2", "S:512:0")
        v = self.verdict()
        self.assertEqual(self.L(v, "G0"), "BASELINE_UNSTABLE")
        self.assertEqual(self.L(v, "V1"), "UNRESOLVED")

    def test_dead_with_counter_record_is_detected(self):
        edit_jsonl(self.raw, "VR", lambda rs: rs + [{"ev": "summary", "wall": time.time(), "c": {"mut_reinit_skipped": 1}}])
        v = self.verdict()
        self.assertEqual(self.L(v, "V1"), "DETECTED")
        self.assertIsNone(v["questions"]["V1"]["death_path"])

    def test_dead_invalid_boot_is_invalid(self):
        edit_json(self.raw, "VR", "env_registered.json", lambda d: d.update(SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY="1"))
        self.assertEqual(self.L(self.verdict(), "V1"), "INVALID")

    def use_alive(self):
        shutil.rmtree(bdir(self.raw, "VR"))
        shutil.copytree(BASE["alive_vr"], bdir(self.raw, "VR"))

    def test_alive_missed_makes_g5_vacuous(self):
        self.use_alive()
        v = self.verdict()
        self.assertEqual(self.L(v, "V1"), "MISSED", v["questions"]["V1"])
        self.assertEqual(self.L(v, "G5"), "VACUOUS")
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")
        self.assertIn(A.DISCLOSURE_D2, v["disclosures"])

    def test_alive_mismatch_detected_and_counter_zero_unresolved(self):
        self.use_alive()
        flip_lp(self.raw, "VR", "I:B")
        self.assertEqual(self.L(self.verdict(), "V1"), "DETECTED")
        edit_jsonl(self.raw, "VR", lambda rs: [dict(r, c=dict(r["c"], mut_reinit_skipped=0)) if isinstance(r.get("c"), dict) else r for r in rs])
        self.assertEqual(self.L(self.verdict(), "V1"), "UNRESOLVED")


# ====================================================================================================================== V2 (C-14)
class TestV2(Base):
    def test_cached_differs_unresolved(self):
        edit_key(self.raw, "VS", "G6:second", lambda r: r.update(cached_tokens=8192))
        self.assertEqual(self.L(self.verdict(), "V2"), "UNRESOLVED")

    def test_error_without_cached_unresolved(self):
        edit_key(self.raw, "VS", "G6:second", lambda r: r.update(error="x", cached_tokens=None))
        self.assertEqual(self.L(self.verdict(), "V2"), "UNRESOLVED")

    def test_detected_on_invalid_boot_is_invalid(self):
        edit_json(self.raw, "VS", "env_registered.json", lambda d: d.update(SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE="1"))
        v = self.verdict()
        self.assertEqual(self.L(v, "V2"), "INVALID")
        self.assertNotPass(v)

    def test_counter_zero_unresolved(self):
        edit_jsonl(self.raw, "VS", lambda rs: [dict(r, c=dict(r["c"], mut_stash=0)) if isinstance(r.get("c"), dict) else r for r in rs])
        self.assertEqual(self.L(self.verdict(), "V2"), "UNRESOLVED")


# ====================================================================================================================== integrity (C-15) and G2 -> A56 reference
class TestIntegrity(Base):
    def test_tampered_file_demotes_pass_keeps_fail(self):
        (bdir(self.raw, "A0") / "server.log").write_text("tampered\n")
        v = self.verdict(sums=False)
        self.assertFalse(v["integrity"]["ok"])
        self.assertEqual(v["gate"]["label"], "INCOMPLETE")
        self.assertIn(A.DISCLOSURE_MINOR_M4, v["disclosures"])                            # boot INVALID by a broken BOOT_SHA256SUMS -> m-4

    def test_integrity_problems(self):
        cases = {
            "seal": lambda: (self.raw / "harness_seal_sha256.txt").write_text("0" * 64 + "\n"),
            "plan": lambda: (self.raw / "PLAN.json").write_text(json.dumps({"plan_sha": "x"})),
            "extra_run": lambda: shutil.copytree(bdir(self.raw, "A56"), self.raw / "boots" / "A56.r2"),
            "substrate": lambda: edit_json(self.raw, "A0", "substrate_boot.json", lambda d: [dict(x, rows=["GPU-other, 535.0"]) for x in d]),
            "carried": lambda: (self.raw / "origin_jobs").mkdir(),
        }
        for name, fn in cases.items():
            shutil.rmtree(self.raw)
            shutil.copytree(BASE["raw"], self.raw)
            fn()
            v = self.verdict()
            self.assertFalse(v["integrity"]["ok"], name)
            self.assertEqual(v["gate"]["label"], "INCOMPLETE", name)

    def test_g2_fail_gives_a56_reference_outside_the_gate(self):
        flip_lp(self.raw, "A56", "S:512:1")
        v = self.verdict()
        self.assertEqual(self.L(v, "G2"), "FAIL")
        d = v["descriptive"]["a56_reference"]["questions"]
        self.assertEqual(set(d), {"G3", "G4", "G5", "G6", "G7", "G9"})
        self.assertEqual(d["G3"]["label"], "FAIL")                                         # A3 / A1 S differ from A56's (perturbed) output
        for k in ("G5", "G7", "G9"):
            self.assertEqual(d[k]["label"], "UNRESOLVED")
        self.assertEqual(v["gate"]["why"], ["G2 FAIL"])                                    # the A56-reference labels do not enter the GATE
        self.assertEqual(self.L(v, "G3"), "PASS")


# ====================================================================================================================== CLI + HTML
class TestCli(Base):
    def test_cli_and_html(self):
        out, h = self.d / "v.json", self.d / "s.html"
        r = subprocess.run([sys.executable, str(LG / "lcg_analyze.py"), "--raw", str(self.raw), "--out", str(out), "--html", str(h)], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        v = json.loads(out.read_text())
        self.assertEqual(v["gate"]["label"], "PASS")
        t = h.read_text()
        self.assertIn("게이트 종합: PASS", t)
        self.assertIn("layerchunk 정확성 게이트 판정 요약", t)
        self.assertEqual(len(A.prereg_sentences()), 5)
        for s in A.prereg_sentences():
            self.assertIn(A.html.escape(s), t)
        r = subprocess.run([sys.executable, str(LG / "lcg_analyze.py"), "--raw", str(self.d / "nope"), "--out", str(out)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
