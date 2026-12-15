"""Acceptance tests of the audit r2 fixes (AUDIT_serve_harness_r2_2026-12-15.md): M-1 shared abort deadline, M-2 P fault decided before voiding, M-4 probe retries, MINOR 1, 2, 3, 4, 6.
M-3 (which Xids excuse P) and M-5 (P faults recorded before an external Job termination) follow the user decision of 2026-12-16."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
sys.path.insert(0, str(ENG / "tests"))
import sv_spec as V  # noqa: E402
import sv_analyze as A  # noqa: E402
import sv_runner as R  # noqa: E402
import pf_runner as PFR  # noqa: E402
import test_sv_serve as TS  # noqa: E402
from test_sv_serve import Spec, Synth, make_job, seal  # noqa: E402
from test_sv_serve_m5 import edit_json  # noqa: E402

GOOD = Spec(deltas=[9 / 120, 10 / 120, 9 / 120, 10 / 120])


# ---------------------------------------------------------------- M-1 ---------------------------------------------------------------------------------------
class StuckClient:
    def __init__(self, release=None):
        self.ev = release or threading.Event()
        self.aborted = False

    def stream_ts(self, port, body, timeout=0, keep_ids=False):
        self.ev.wait()
        return {"t0_ns": 0, "chunks": [], "first_ns": None, "end_ns": 0, "retr": 0, "meta": {}, "out_ids": None, "finish": "abort", "error": "aborted", }

    def post_path(self, port, path, body, timeout=60.0):
        return 200, b""

    def get(self, port, path, timeout=30.0):
        return ""


def fake_reqs(n, arrival=0.0):
    return [{"request_id": f"r{i}", "arrival_s": arrival, "input_len": 1, "output_len": 1, "input_ids": [1], "sampling_params": {}} for i in range(n)]


class TestM1SharedAbortDeadline(unittest.TestCase):
    def test_registered_constant(self):
        self.assertEqual(V.ABORT_WAIT_S, 60.0)

    def test_150_stuck_requests_share_one_deadline(self):
        cl = StuckClient()
        ctx = R.make_ctx("py", "/tmp/x", base_env={}, spawn=lambda *a: None, client=cl)
        t0 = time.monotonic()
        with mock.patch.object(V, "ABORT_WAIT_S", 2.0):                       # 60 s scaled down: the property is "one deadline", not "150 deadlines"
            rep = R.sv_replay(ctx, fake_reqs(150), "t", 0.01, 0.01)
        waited = time.monotonic() - t0
        cl.ev.set()
        self.assertEqual((rep["aborted"], rep["unjoined"]), (150, 150))
        self.assertLessEqual(waited, 2.0 * 70.0 / 60.0 + 1.0, waited)          # <= 70 s of waiting at the real 60 s, scaled; the per-request wait would be 150 x 2 s = 300 s
        self.assertTrue(all(r["error"].startswith("NO_RESULT") and r["aborted_at_drain"] for r in rep["records"]))

    def test_pf_runner_replay_would_wait_per_request(self):
        """The reason for the wrapper: PFR.replay joins every outstanding request for 60 s in turn (here: the join timeouts it asks for)."""
        waits = []
        cl = StuckClient()
        ctx = R.make_ctx("py", "/tmp/x", base_env={}, spawn=lambda *a: None, client=cl)
        orig = threading.Thread.join
        with mock.patch.object(threading.Thread, "join", lambda self, timeout=None: waits.append(timeout)):
            PFR.replay(ctx, fake_reqs(150), "t", 0.01, 0.01)
        cl.ev.set()
        self.assertEqual(sum(w for w in waits if w == 60.0), 150 * 60.0)

    def test_healthy_replay_gives_the_same_records_as_pf_runner_apart_from_timing(self):
        def run(fn, abort_one):
            ev = threading.Event()

            class C:
                def stream_ts(s, port, body, timeout=0, keep_ids=False):
                    rid = body["rid"]
                    if abort_one and rid.endswith(".r3"):
                        ev.wait()                                              # one request outstanding at the drain, released by abort_all
                    t = time.perf_counter_ns()
                    n = body["sampling_params"]["max_new_tokens"]
                    ch = [(t + 1_000_000 * (i + 1), i + 1) for i in range(n)]
                    return {"t0_ns": t, "chunks": ch, "first_ns": ch[0][0], "end_ns": ch[-1][0], "retr": 0, "meta": {"completion_tokens": n}, "out_ids": None,
                            "finish": "length", "error": None}

                def post_path(s, port, path, body, timeout=60.0):
                    if path == "/abort_request":
                        ev.set()
                    return 200, b""
            ctx = R.make_ctx("py", "/tmp/x", base_env={}, spawn=lambda *a: None, client=C())
            reqs = [{"request_id": f"r{i}", "arrival_s": 0.01 * i, "input_len": 100 + i, "output_len": 3, "input_ids": [1] * 4, "sampling_params": {"temperature": 0, "max_new_tokens": 3, "ignore_eos": True}} for i in range(20)]
            return fn(ctx, reqs, "tag", 0.3, 0.3)
        timing = {"t_send_ns", "t_first_ns", "t_end_ns", "t_sched_ns", "chunks_ms", "meta"}
        for abort_one in (False, True):
            a, b = run(PFR.replay, abort_one), run(R.sv_replay, abort_one)
            self.assertEqual((a["aborted"], a["unjoined"]), (b["aborted"], b["unjoined"]))
            self.assertEqual(sorted(a), sorted(b))
            self.assertEqual(sorted(a["wall_ref"]), sorted(b["wall_ref"]))
            norm = lambda recs: [{k: (v if k not in timing else None) for k, v in r.items()} for r in recs]      # noqa: E731
            self.assertEqual(norm(a["records"]), norm(b["records"]))
            self.assertEqual([[c[1] for c in r["chunks_ms"]] for r in a["records"]], [[c[1] for c in r["chunks_ms"]] for r in b["records"]])   # token counts per chunk equal
            self.assertEqual(a["aborted"], 1 if abort_one else 0)

    def test_full_hang_is_fail_engine_fault(self):
        class T(Synth):
            def runTest(self):
                pass
        t = T()
        t.setUp()
        try:
            a, b = t.both(GOOD, tamperA=lambda raw: edit_json(raw / "boots" / "R1_P" / "cells" / "w0" / "cell.json", unjoined=150, aborted_at_drain=150))
            res = A.compare(a, b, boot_reps=10)
            self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
            self.assertTrue(any(x.startswith("hang") for x in res["rounds"][0]["validity"]["p_faults"]))
        finally:
            t.tearDown()


# ---------------------------------------------------------------- M-2 ---------------------------------------------------------------------------------------
def ed(p, **k):
    edit_json(p, **k)


def pcrash(raw, r=1):
    ed(raw / f"boots/R{r}_P/result.json", alive_after=False, alive_at_end=False)


def bootfail(raw, arm, r=1):
    d = raw / f"boots/R{r}_{arm}"
    ed(d / "result.json", status="BOOT_FAIL", reason="TIMEOUT")
    shutil.rmtree(d / "cells")
    j = json.loads((d / "boot.json").read_text())
    j["facts"] = {}
    (d / "boot.json").write_text(json.dumps(j))
    (d / "preempt_events.jsonl").unlink(missing_ok=True)
    (d / "mode_check.json").unlink(missing_ok=True)
    shutil.copytree(d, raw / f"boots/R{r}_{arm}.attempt1")                 # the retry failed too


def f0_wrong_mode(raw):
    shutil.copy(raw / "boots/R1_N6/preempt_events.jsonl", raw / "boots/R1_F0/preempt_events.jsonl")


def both(*fs):
    return lambda raw: [f(raw) for f in fs]


class TestM2PFaultBeforeVoid(Synth):
    def run_case(self, tamper):
        d = tempfile.mkdtemp(dir=self.tmp)                       # a fresh directory per case
        a, b = make_job(d, "A", GOOD, 0, tamper), make_job(d, "B", GOOD, 2)
        return A.compare(a, b, boot_reps=10)

    def test_the_five_audit_rows(self):
        rows = {"P crash + F0 boot failure": (both(pcrash, lambda w: bootfail(w, "F0")), "FAIL_ENGINE_FAULT"),
                "P crash + N3 boot failure": (both(pcrash, lambda w: bootfail(w, "N3")), "FAIL_ENGINE_FAULT"),
                "P crash + F0 wrong mode": (both(pcrash, f0_wrong_mode), "FAIL_ENGINE_FAULT"),
                "F0 boot fails twice, rest healthy": (lambda w: bootfail(w, "F0"), "PASS"),
                "N3 boot fails twice, rest healthy": (lambda w: bootfail(w, "N3"), "PASS")}
        for name, (tamper, want) in rows.items():
            res = self.run_case(tamper)
            self.assertEqual(res["verdict"], want, (name, res.get("reason")))
        res = self.run_case(lambda w: bootfail(w, "F0"))
        self.assertEqual(res["dropped_arm_rounds"], {1: ["F0"]})                 # F0 dropped for that round only
        res = self.run_case(lambda w: bootfail(w, "N3"))
        self.assertEqual(res["dropped_arm_rounds"], {1: ["N3"]})

    def test_p_crash_with_n6_boot_failure_stays_void(self):
        res = self.run_case(both(pcrash, lambda w: bootfail(w, "N6")))
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")
        self.assertEqual(res["void_rounds"], [1])
        self.assertEqual(res["p_fault_rounds"], [])

    def test_pool_size_and_mode_checks_skip_arms_that_never_became_ready(self):
        a, b = self.both(GOOD, tamperA=lambda w: bootfail(w, "F0"))
        rd = V.plan("A")["rounds"][0]
        arms = {x: A.load_arm(a, rd, x) for x in V.ARMS}
        v = A.classify_round(arms, rd)
        self.assertEqual(v["status"], "valid")
        self.assertEqual(v["dropped"], ["F0"])
        self.assertFalse(arms["F0"]["ready"])
        self.assertEqual(v["findings"]["F0"]["mode"], [])                         # no boot event is not a mode mismatch

    def test_pool_size_difference_between_ready_arms_still_voids(self):
        def pool(raw):
            j = json.loads((raw / "boots" / "R1_N3" / "boot.json").read_text())
            j["facts"]["max_total_num_tokens"] = 5
            (raw / "boots" / "R1_N3" / "boot.json").write_text(json.dumps(j))
        res = self.run_case(pool)
        self.assertTrue(any("max_total_num_tokens" in x for x in res["rounds"][0]["validity"]["void_reasons"]))

    def test_n6_own_fault_with_p_fault_is_void_and_f0_wrong_mode_alone_is_void(self):
        self.assertEqual(self.run_case(f0_wrong_mode)["verdict"], "NO_VERDICT_INVALID_ROUNDS")             # rule line 104: a mode mismatch voids (no P fault to decide first)


# ---------------------------------------------------------------- M-4 ---------------------------------------------------------------------------------------
class FlakyClient:
    def __init__(self, fails):
        self.fails, self.n = fails, 0

    def get(self, port, path, timeout=30.0):
        self.n += 1
        if self.n <= self.fails:
            raise TimeoutError("timed out")
        return "sglang:num_running_reqs 0\n"


class TestM4ProbeRetries(Synth):
    def probe(self, fails):
        cl = FlakyClient(fails)
        slept = []
        ctx = R.make_ctx("py", "/tmp/x", base_env={}, spawn=lambda *a: None, client=cl, sleep=lambda s: slept.append(s))
        return R.probe_metrics(ctx), cl.n, slept

    def test_constants(self):
        self.assertEqual((V.PROBE_TRIES, V.PROBE_WAIT_S), (3, 10.0))

    def test_one_failure_then_success_is_no_hang(self):
        s, n, slept = self.probe(1)
        self.assertFalse(s.get("error"))
        self.assertEqual((n, s["probe_tries"], slept), (2, 2, [10.0]))

    def test_two_failures_then_success_is_no_hang(self):
        s, n, slept = self.probe(2)
        self.assertFalse(s.get("error"))
        self.assertEqual((n, slept), (3, [10.0, 10.0]))

    def test_three_failures_is_a_hang_record(self):
        s, n, slept = self.probe(3)
        self.assertTrue(s["error"])
        self.assertEqual((n, s["probe_tries"], len(s["probe_errors"]), slept), (3, 3, 3, [10.0, 10.0]))

    def test_analyzer_hang_only_when_the_recorded_probe_failed(self):
        a, b = self.both(GOOD, tamperA=lambda w: ed(w / "boots/R1_P/cells/w0/cell.json", metrics1={"probe_tries": 2, "wall": 1.0, "sglang:num_running_reqs": 0.0}))
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "PASS")                       # a probe that succeeded on try 2 left no error key
        a, b = self.both(GOOD, tamperA=lambda w: ed(w / "boots/R1_P/cells/w0/cell.json", metrics1={"error": "TimeoutError", "probe_tries": 3, "probe_errors": ["a", "b", "c"]}))
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "FAIL_ENGINE_FAULT")


# ---------------------------------------------------------------- MINOR 1, 2, 3, 4, 6 ---------------------------------------------------------------------------------
class TestMinors(Synth):
    def test_minor1_cut_off_event_line(self):
        d = tempfile.mkdtemp()
        p = Path(d) / "e.jsonl"
        p.write_text('{"ev": "boot"}\n{"ev":"par')
        evs, bad = V.read_events_counted(p)
        self.assertEqual((len(evs), bad), (1, 1))
        a, b = self.both(GOOD, tamperA=both(pcrash, lambda w: open(w / "boots/R1_P/preempt_events.jsonl", "a").write('{"ev":"par')))
        res = A.compare(a, b, boot_reps=10)                                   # the analyzer does not raise
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")

    def test_minor2_exactly_which_statuses_are_retried(self):
        retried = {}
        for status in ("BOOT_FAIL", "DEAD", "BOOT_INVALID", "ERROR", "FLUSH_FAIL", "MODE_MISMATCH", "TRACE_MISMATCH", "TERMINATED", "OK"):
            calls = []

            def run_arm(ctx, out, rd, arm, pos, rows, stats, store_cache, attempt=0, status=status):
                calls.append(attempt)
                return {"boot_id": "x", "arm": arm, "round": rd["round"], "status": status if attempt == 0 else "OK", "n_requests": None}
            tmp = Path(tempfile.mkdtemp())
            ctx = R.make_ctx("py", str(tmp / "c"), base_env={}, spawn=lambda *a: None)
            with mock.patch.object(R, "run_arm", run_arm), mock.patch.object(R, "preflight", lambda *a, **k: {"problems": []}), mock.patch.object(R.PT, "spread", lambda r: r), \
                    mock.patch.object(R.PT, "load_trace", lambda p: []), mock.patch.object(R.PT, "trace_stats", lambda r: {}):
                R.run_job(ctx, tmp / "raw", "A", "t")
            retried[status] = calls.count(1) > 0
        self.assertEqual({k for k, v in retried.items() if v}, {"BOOT_FAIL", "DEAD"})        # only a failed boot / a server that died before the window, once, on a fresh boot

    def test_minor3_runner_exception_after_the_window_with_a_dead_server(self):
        res = A.compare(*self.both(GOOD, tamperA=both(pcrash, lambda w: ed(w / "boots/R1_P/result.json", status="ERROR"))), boot_reps=10)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
        res = A.compare(*self.both(GOOD, tamperA=lambda w: ed(w / "boots/R1_P/result.json", status="ERROR")), boot_reps=10)     # ERROR with a healthy server stays void
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")

    def test_minor4_unfinished_request_is_a_joint_miss(self):
        sp = A.slo_params()
        q = {"request_id": "r", "input_len": 1000, "output_len": 4, "send_s": 0.0, "first_s": 0.1, "end_s": 0.2, "n_tokens": 1, "error": None, "aborted_at_drain": False, "tok_t": [0.1]}
        f = A.request_flags(q, sp)
        self.assertTrue(f["ttft"])
        self.assertTrue(f["joint_asdef"])                       # ps_metrics reading: the one token on time counts
        self.assertFalse(f["joint_strict"])                     # strict: unfinished = joint miss (first token on time -> TTFT still met)
        self.assertFalse(f["dec"])

    def test_minor4_cli_external_sigterm_stops_server_and_writes_terminated(self):
        driver = Path(tempfile.mkdtemp()) / "drv.py"
        driver.write_text('''import sys, os
from pathlib import Path
sys.path.insert(0, %r)
sys.dont_write_bytecode = True
import sv_runner as R, xt_runner as XR, pf_runner as PFR
o = Path(sys.argv[1])
(o / "srv.sh").write_text('trap "sleep 1; exit 0" TERM\\necho $$ > ' + str(o / "pid") + '\\nwhile :; do sleep 0.1; done\\n')
real = XR.ProcessServer
orig = R.make_ctx
def mk(py, cache, **kw):
    ctx = orig(py, cache, base_env=dict(os.environ), spawn=lambda n, a, e, l, s: real("server", ["bash", str(o / "srv.sh")], e, l), **kw)
    ctx.events_dir = str(o / "ev")
    return ctx
R.make_ctx = mk
PFR.smi_snapshot = lambda c: {"rows": []}
R.preflight = lambda *a, **k: {"problems": []}
R.PT.spread = lambda r: r; R.PT.load_trace = lambda p: []; R.PT.trace_stats = lambda r: {}
sys.exit(R.main(["run", "--out", str(o / "raw"), "--job", "A", "--py", "py", "--cache-root", str(o / "c"), "--trace", "t"]))
''' % str(PE))
        for _ in range(2):
            d = Path(tempfile.mkdtemp())
            subprocess.run(["timeout", "-k", "20", "3", sys.executable, str(driver), str(d)], capture_output=True, text=True, timeout=60)
            rd = d / "raw" / "RUN_DONE.json"
            self.assertTrue(rd.exists(), "no RUN_DONE.json: the SIGTERM handler is not installed by main()")
            self.assertEqual(json.loads(rd.read_text())["status"], "TERMINATED")
            self.assertEqual(json.loads((d / "raw/boots/R1_F0/result.json").read_text())["status"], "TERMINATED")
            pid = int((d / "pid").read_text())
            self.assertFalse(os.path.exists(f"/proc/{pid}"), "the server survived the external SIGTERM")

    def test_minor6_seal_list_holds_the_rev1_prereg_and_refuses_without_it(self):
        root = Path(tempfile.mkdtemp())
        text = (PE / "sv_mkseal.sh").read_text()
        listed = set(re.findall(r"(?:results|src|scripts|env)/[A-Za-z0-9_./\-]+", text.split("sha256sum", 1)[1]))
        (root / "results/preempt_engine").mkdir(parents=True)
        shutil.copy(PE / "sv_mkseal.sh", root / "results/preempt_engine/sv_mkseal.sh")
        for rel in listed:
            if "rev1_" in rel or rel.endswith("SV_HARNESS_SHA256"):
                continue
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(rel)
        r = subprocess.run(["bash", str(root / "results/preempt_engine/sv_mkseal.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse((root / "results/preempt_engine/SV_HARNESS_SHA256").exists())
        (root / "results/preempt_engine/PREREG_SERVE_pb_vs_n6_rev1_2026-12-16.html").write_text("rules")
        r = subprocess.run(["bash", str(root / "results/preempt_engine/sv_mkseal.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PREREG_SERVE_pb_vs_n6_rev1_2026-12-16.html", (root / "results/preempt_engine/SV_HARNESS_SHA256").read_text())


# ---------------------------------------------------------------- M-3 / M-5 (user decision 2026-12-16) -----------------------------------------------------------------
def xid(n, pci="0000:01:00", t="100.0"):
    return f"[{t}] NVRM: Xid (PCI:{pci}): {n}, pid=1, text"


def dm(raw, before=(), after=(), rc0=0, rc1=0, pci="00000000:01:00.0", arm="P", r=1, k=0):
    ed(raw / f"boots/R{r}_{arm}/cells/w{k}/cell.json", dmesg0={"rc": rc0, "xid": list(before)}, dmesg1={"rc": rc1, "xid": list(after)}, gpu_pci=pci)


class TestM3HardwareXid(Synth):
    def verdict(self, fault=pcrash, **kw):
        a, b = self.both(GOOD, tamperA=lambda raw: (fault(raw), dm(raw, **kw)))
        return A.compare(a, b, boot_reps=10)["verdict"]

    def test_registered_list(self):
        self.assertEqual(V.HW_XIDS, (48, 63, 64, 74, 79, 94, 95, 119))

    def test_each_hardware_xid_inside_the_window_voids(self):
        for n in (48, 63, 64, 74, 79, 94, 95, 119):
            self.assertEqual(self.verdict(after=[xid(n)]), "NO_VERDICT_INVALID_ROUNDS", n)

    def test_application_or_unlisted_xids_are_p_failures(self):
        for n in (13, 31, 43, 45, 92, 7, 790):
            self.assertEqual(self.verdict(after=[xid(n)]), "FAIL_ENGINE_FAULT", n)

    def test_xid_from_before_the_window_is_a_p_failure(self):
        self.assertEqual(self.verdict(before=[xid(79)], after=[xid(79)]), "FAIL_ENGINE_FAULT")
        self.assertEqual(self.verdict(before=[xid(79)], after=[xid(79), xid(79, t="900.0")]), "NO_VERDICT_INVALID_ROUNDS")      # a second one inside the window

    def test_another_gpu_or_unknown_gpu_is_no_excuse(self):
        self.assertEqual(self.verdict(after=[xid(79, pci="0000:02:00")]), "FAIL_ENGINE_FAULT")
        self.assertEqual(self.verdict(after=[xid(79)], pci=None), "FAIL_ENGINE_FAULT")

    def test_unreadable_kernel_log_is_no_excuse(self):
        self.assertEqual(self.verdict(after=[xid(79)], rc0=1), "FAIL_ENGINE_FAULT")
        self.assertEqual(self.verdict(after=[xid(79)], rc1=1), "FAIL_ENGINE_FAULT")

    def test_xid_without_a_fault_changes_nothing(self):
        self.assertEqual(self.verdict(fault=lambda raw: None, after=[xid(79)]), "PASS")

    def test_runner_reads_all_xid_lines_uncapped(self):
        ctx = mock.Mock()
        ctx.run_cmd = lambda argv, t=60: (0, "\n".join(["boot"] + [xid(31, t=str(i)) for i in range(50)]))
        self.assertEqual(len(R.dmesg_xids(ctx)["xid"]), 50)
        ctx.run_cmd = lambda argv, t=60: (1, "xid denied")
        self.assertEqual(R.dmesg_xids(ctx), {"rc": 1, "xid": []})


def cut(raw, finished, killed=False):
    """The Job was stopped from outside: only `finished` arms have their own checksums; killed = no RUN_DONE.json either."""
    for d in (raw / "boots").iterdir():
        if d.name in finished:
            R.write_arm_sums(d)
        else:
            (d / "cells").exists() and shutil.rmtree(d / "cells")
            (d / "result.json").write_text('{"status": "TERM')                              # half-written
    if killed:
        shutil.copy(raw / "RUN_DONE.json", raw / "PROGRESS.json")
        (raw / "RUN_DONE.json").unlink()
        ed(raw / "PROGRESS.json", status="RUNNING")
    else:
        ed(raw / "RUN_DONE.json", status="TERMINATED")


R1 = ("R1_F0", "R1_N3", "R1_P", "R1_N6")


class TestM5FaultBeforeTheJobWasCut(Synth):
    def test_p_fault_in_a_terminated_job_counts(self):
        a, b = self.both(GOOD, tamperA=lambda raw: (pcrash(raw), cut(raw, R1)))
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
        self.assertNotIn("decision", res)
        self.assertEqual(A.compare(a, None, boot_reps=10)["verdict"], "FAIL_ENGINE_FAULT")          # the other Job is missing

    def test_p_fault_in_a_killed_job_without_job_level_sums_counts(self):
        a, b = self.both(GOOD, tamperA=lambda raw: (pcrash(raw), cut(raw, R1, killed=True)))
        (a / "SHA256SUMS").unlink()
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "FAIL_ENGINE_FAULT")

    def test_p_fault_when_n6_had_not_finished_counts_but_an_n6_fault_does_not(self):
        a, b = self.both(GOOD, tamperA=lambda raw: (pcrash(raw), cut(raw, ("R1_F0", "R1_P"))))
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "FAIL_ENGINE_FAULT")
        a, b = self.both(GOOD, tamperA=lambda raw: (pcrash(raw), ed(raw / "boots/R1_N6/result.json", alive_after=False), cut(raw, R1)))
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "NO_COMPARISON")

    def test_fault_in_a_usable_job_counts_when_the_other_is_missing_or_cut(self):
        a, b = self.both(GOOD, tamperA=pcrash, tamperB=lambda raw: cut(raw, ()))
        self.assertEqual(A.compare(a, None, boot_reps=10)["verdict"], "FAIL_ENGINE_FAULT")
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "FAIL_ENGINE_FAULT")

    def test_interrupted_p_or_no_fault_is_no_comparison(self):
        a, b = self.both(GOOD, tamperA=lambda raw: (pcrash(raw), cut(raw, ("R1_F0", "R1_N6"))))
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "NO_COMPARISON")
        a, b = self.both(GOOD, tamperA=lambda raw: cut(raw, R1))
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "NO_COMPARISON")

    def test_checksums_must_hold(self):
        a, b = self.both(GOOD, tamperA=lambda raw: (cut(raw, R1), pcrash(raw)))                       # result.json changed after the arm was sealed
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "NO_COMPARISON")
        a, b = self.both(GOOD, tamperA=lambda raw: (pcrash(raw), cut(raw, R1)))
        (a / "boots/R1_F0/server.log").write_text("changed")                                          # job-level sums broken
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "NO_COMPARISON")
        a, b = self.both(GOOD, tamperA=pcrash)
        (a / "boots/R1_F0/server.log").write_text("changed")                                          # a finished Job with broken sums is not evidence either
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "NO_COMPARISON")

    def test_replacing_a_cut_job(self):
        for fault, want in ((True, "FAIL_ENGINE_FAULT"), (False, "PASS")):
            a, b = self.both(GOOD)
            old = Path(self.tmp) / f"old{fault}"
            shutil.copytree(a, old)
            if fault:
                pcrash(old)
            cut(old, R1)
            seal(old)
            self.assertEqual(A.compare(a, b, boot_reps=10, replaced={"A": [old]})["verdict"], want)


if __name__ == "__main__":
    unittest.main()
