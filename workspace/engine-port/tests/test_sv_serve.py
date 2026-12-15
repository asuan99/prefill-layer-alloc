"""CPU tests of the serving-comparison harness (results/preempt_engine/sv_*.py): plan / Latin order, mode verification from the server record, the analyzer on SYNTHETIC raw output in the real
file format (RUN_DONE, SHA256SUMS, boots/<arm>/{result,boot,mode_check}.json, preempt_events.jsonl, server.log, cells/<w>/{cell.json,requests.jsonl.gz}) including JSON serialization,
mutations (swapped arm labels, wrong trace hash, missing / tampered Job, arm whose mode did not activate, P-only fault, unfinished requests), an injected delta that must be recovered and
every verdict branch."""
import calendar
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
import sv_spec as V  # noqa: E402
import sv_analyze as A  # noqa: E402
import sv_runner as R  # noqa: E402
import ps_metrics as M  # noqa: E402

T0 = 1_800_000_000.0
LENS = (1000, 8000, 20000, 40000)          # classes S, M, L, XL
N_REQ = 120
OUT_LEN = 4
STEP_OK, STEP_LATE = 0.05, 0.20            # token gap; TPOT = 0.0690275 s
SP = A.slo_params()


def stamp(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(int(t))) + f".{int(round((t - int(t)) * 1000)):03d}"


def echo_for(arm):
    e = V.expected_echo(arm)
    if e is None:
        return None
    e["config_path"] = "/x/" + V.ARM_ECHO_CONFIG_BASENAME
    return e


class Spec:
    """Synthetic outcome model: request i of class c is TTFT-ok in arm a iff ok[a](i, c); decode-late iff late[a](i, c)."""

    def __init__(self, deltas, class_loss=None, dec_late_p=0.0, unfinished=None, n_by_round=None, lose_count=None, late_classes=()):
        self.n_by_round = n_by_round or [N_REQ] * 4
        self.lose_count = lose_count or {}              # class -> number of N6-ok requests of that class P misses in every round
        self.late_classes = set(late_classes)            # classes whose tokens are late in EVERY arm (their joint attainment is 0 everywhere)
        self.deltas = deltas                    # per round: P - N6 TTFT attainment difference (fraction of N_REQ requests; may be negative)
        self.class_loss = class_loss or {}      # class -> fraction of that class's N6-ok requests that P misses
        self.dec_late_p = dec_late_p            # fraction of requests whose tokens are late in P (decode guardrail)
        self.unfinished = unfinished or {}      # (round_idx, arm) -> number of unfinished requests

    def n(self, rnd):
        return self.n_by_round[rnd]

    def ok(self, rnd, arm, i):
        c = M.CLASS_NAMES[i % 4]
        base = (i // 4) % 10                     # 0..9 inside each class: N6 ok for base < 7
        n6 = base < 7
        if arm == "F0":
            return base < 6
        if arm == "N3":
            return base < 6 or (base == 6 and i % 8 == 0)
        if arm == "N6":
            return n6
        k = round(abs(self.deltas[rnd]) * self.n(rnd))      # P: flip |delta| * N requests (from the class-balanced front of the list)
        flips = [j for j in range(self.n(rnd)) if (self.ok(rnd, "N6", j) == (self.deltas[rnd] < 0))][:k]
        v = n6
        if i in flips:
            v = not n6
        cl = self.class_loss.get(c)
        if cl and n6 and (i // 4) % 10 < round(7 * cl):
            v = False
        m = self.lose_count.get(c)
        if m and n6 and i in [j for j in range(self.n(rnd)) if M.CLASS_NAMES[j % 4] == c and (j // 4) % 10 < 7][:m]:
            v = False
        return v


def write_arm(raw, rd, arm, spec, rnd, mode_events=True, mutate=None):
    bid = f"R{rd['round']}_{arm}"
    d = raw / "boots" / bid
    cd = d / "cells" / f"w{rd['k']}"
    cd.mkdir(parents=True, exist_ok=True)
    perf0 = 5_000_000_000
    recs = []
    nreq = spec.n(rnd)
    for i in range(nreq):
        L = LENS[i % 4]
        T = M.ttft_deadline(L, SP["k"], SP["floor"], SP["t_min"])
        ttft = 0.5 * T if spec.ok(rnd, arm, i) else 1.5 * T
        step = STEP_LATE if ((arm == "P" and (i % 100) / 100.0 < spec.dec_late_p) or M.CLASS_NAMES[i % 4] in spec.late_classes) else STEP_OK
        send = int(perf0 + (i * 4.0) * 1e9)
        nunf = spec.unfinished.get((rnd, arm), 0)
        ntok = OUT_LEN if i >= nunf else 1
        ch = [[round(ttft * 1e3 + j * step * 1e3, 3), j + 1] for j in range(ntok)]
        recs.append({"request_id": f"w{rd['k']}r{i}", "rid": f"{bid}.w{rd['k']}.w{rd['k']}r{i}", "input_len": L, "output_len": OUT_LEN, "arrival_s": i * 4.0, "t_send_ns": send,
                     "t_sched_ns": send, "t_first_ns": send + int(ttft * 1e9), "t_end_ns": send + int((ttft + ntok * step) * 1e9), "n_tokens": ntok, "total_retractions": None,
                     "finish": "length", "error": None, "meta": {}, "chunks_ms": ch})
    with gzip.open(cd / "requests.jsonl.gz", "wt") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    # log + events
    t0 = T0 + 100 * rd["round"]
    lines = f"[{stamp(t0 - 5)}] Prefill batch [1], #new-seq: 1, #new-token: 100, #running-req: 0, \n"
    ev = []
    if echo_for(arm):
        ev.append({"ev": "boot", "t": 1.0, "wall": t0 - 50, "iter": 0, "mode": echo_for(arm)["mode"], "c": {"iters": 0, "host_s": 0.0}, "config": echo_for(arm)})
    if arm in ("N3", "P"):
        ev.append({"ev": "park", "t": 2.0, "wall": t0 + 10, "iter": 5, "mode": "x", "c": {"iters": 5, "host_s": 0.001, "max_parked": 1, "gated_iters": 0}, "rid": f"{bid}.w{rd['k']}.w{rd['k']}r3",
                   "reason": "urgent", "prefilled": 8192, "input_len": 40000})
        ev.append({"ev": "resume", "t": 3.0, "wall": t0 + 12, "iter": 7, "mode": "x", "c": {"iters": 7, "host_s": 0.002, "max_parked": 1, "gated_iters": 3}, "rid": f"{bid}.w{rd['k']}.w{rd['k']}r3",
                   "kind": "parked", "forced": False, "position": 1, "dwell_s": 2.0, "dwell_iters": 2})
        lines += f"[{stamp(t0 + 12.4)}] Prefill batch [9], #new-seq: 2, #new-token: 8192, #running-req: 1, \n"
    log = "The server is fired up and ready to roll!\n" + lines
    (d / "server.log").write_text(log)
    cell = {"cell_id": f"w{rd['k']}", "boot_id": bid, "arm": arm, "round": rd["round"], "k": rd["k"], "n_requests": nreq, "trace_hash": rd["expect_hash"], "cell_s": 600, "drain_s": 300,
            "wall_ref": {"perf_ns": perf0, "wall_s": t0}, "t_load_start_wall": t0, "aborted_at_drain": 0,
            "flush": {"ok": True, "status": 200}, "rate": V.RATE, "n_sent_planned": nreq, "log_bytes": [len("The server is fired up and ready to roll!\n"), len(log)]}
    (cd / "cell.json").write_text(json.dumps(cell))
    (d / "preempt_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev) if ev else "")
    if not ev:
        (d / "preempt_events.jsonl").unlink()
    facts = {"max_total_num_tokens": 1702371, "chunked_prefill_size": 8192, "max_prefill_tokens": 16384, "context_len": 131072, "page_size": 1, "ready": True,
             "server_args": "server_args=ServerArgs(disable_overlap_schedule=True, disable_radix_cache=False)"}
    (d / "boot.json").write_text(json.dumps({"boot_id": bid, "arm": arm, "attempt": 0, "arm_env": V.ARM_ENV[arm], "facts": facts, "sglang_file": "/opt/pdmux/sglang_engine_dev/python/sglang/__init__.py"}))
    (d / "mode_check.json").write_text(json.dumps({"arm": arm, "ok": True}))
    (d / "result.json").write_text(json.dumps({"boot_id": bid, "arm": arm, "round": rd["round"], "status": "OK", "alive_after": True, "alive_at_end": True, "leak_hits": 0}))


def seal(raw):
    lines = []
    for p in sorted(raw.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(raw)}")
    (raw / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def make_job(root, part, spec, first_round_idx, tamper=None):
    raw = Path(root) / f"job{part}" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    pl = V.plan(part)
    for rd in pl["rounds"]:
        for arm in V.ARMS:
            write_arm(raw, rd, arm, spec, rd["round"] - 1)
    (raw / "RUN_DONE.json").write_text(json.dumps({"job": f"{V.JOB}-{part}", "part": part, "status": "DONE", "plan_sha": V.sha(pl), "elapsed_min": 100.0}))
    (raw / "preflight.json").write_text(json.dumps({"problems": [], "config_sha256": V.CONFIG_SHA256, "trace_sha256": V.TRACE_SHA256}))
    (raw / "engine_digest_patched.txt").write_text(f"sealed={V.ENGINE_DIGEST_PREEMPT} actual={V.ENGINE_DIGEST_PREEMPT} scheme=pathless-v1 match=True\n")
    if tamper:
        tamper(raw)
    seal(raw)
    return raw


class Synth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.patch = mock.patch.dict(V.WINDOW_HASH, {k: f"hash{k}" for k in V.WINDOWS})
        self.patch2 = mock.patch.dict(V.WINDOW_N, {k: N_REQ for k in V.WINDOWS})
        self.patch.start()
        self.patch2.start()

    def tearDown(self):
        self.patch.stop()
        self.patch2.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def both(self, spec, tamperA=None, tamperB=None, onlyA=False):
        a = make_job(self.tmp, "A", spec, 0, tamperA)
        b = None if onlyA else make_job(self.tmp, "B", spec, 2, tamperB)
        return a, b

    def cmp(self, spec, **kw):
        a, b = self.both(spec, **kw)
        return A.compare(a, b, boot_reps=300)


class TestPlan(unittest.TestCase):
    def test_latin_williams(self):
        rows = [V.plan(p)["rounds"] for p in ("A", "B")]
        orders = [r["order"] for pl in rows for r in pl]
        self.assertEqual(len(orders), 4)
        for pos in range(4):
            self.assertEqual({o[pos] for o in orders}, set(V.ARMS))
        for o in orders:
            self.assertEqual(sorted(o), sorted(V.ARMS))
        pairs = {(o[i], o[i + 1]) for o in orders for i in range(3)}
        self.assertEqual(len(pairs), 12)                                   # carry-over balanced: every ordered neighbour pair once
        self.assertEqual([r["k"] for pl in rows for r in pl], [0, 8, 16, 24])
        self.assertEqual(V.plan("A")["rounds"][0]["order"][0], "F0")

    def test_server_argv_is_job3_plus_overlap_flag(self):
        job3 = ["-m", "sglang.launch_server", "--model-path", "nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base", "--revision", "dc0661c829b14e5b9246c05cfa89094a0875e052", "--trust-remote-code",
                "--dtype", "bfloat16", "--attention-backend", "flashinfer", "--random-seed", "1", "--disable-piecewise-cuda-graph", "--host", "127.0.0.1", "--port", "30000",
                "--enable-metrics", "--enable-request-time-stats-logging"]          # verbatim from Job 3's boot.json argv
        self.assertEqual(V.server_argv(), job3 + ["--disable-overlap-schedule"])

    def test_arm_env_differences(self):
        self.assertEqual(set(V.ARM_ENV["F0"]), set())
        self.assertEqual({k: v for k, v in V.ARM_ENV["P"].items() if V.ARM_ENV["N6"].get(k) != v}, {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_THETA_P": "4.0", "PDMUX_PREEMPT_MAX_PARKED": "1"})
        self.assertEqual(V.ARM_ENV["N3"]["PDMUX_PREEMPT_MAX_PARKED"], "0")

    def test_window_hashes_registered_equal_job3(self):
        self.assertEqual(V.WINDOW_HASH[0], "e41360b20ee4d3b5f06a3ba9189fbfdd99c09d5edbff6236dd9eb3c973dc8d7d")   # Job 3 f0.6_s1
        self.assertEqual(V.WINDOW_HASH[16], "e09d0e47d3b557e5606e43e2a0b4aa8b5b772b4253b2d36603da188988c1f251")  # Job 3 f0.6_s2
        self.assertEqual(V.CONFIG_SHA256, hashlib.sha256(V.CONFIG_JSON.read_bytes()).hexdigest())

    def test_preflight_catches_wrong_trace_and_config(self):
        d = tempfile.mkdtemp()
        bad = Path(d) / "t.jsonl"
        bad.write_text("{}\n")
        res = R.preflight(bad, "A")
        self.assertTrue(res["problems"])
        cfg = Path(d) / "cfg.json"
        cfg.write_text("{}")
        self.assertTrue(any("config sha256" in p for p in R.preflight(bad, "A", config_path=cfg)["problems"]))


class TestModeVerification(unittest.TestCase):
    def ev(self, d, arm, **over):
        p = Path(d) / "e.jsonl"
        e = echo_for(arm)
        e.update(over)
        p.write_text(json.dumps({"ev": "boot", "config": e}) + "\n")
        return p

    def test_each_arm_ok(self):
        d = tempfile.mkdtemp()
        for arm in ("N3", "N6", "P"):
            self.assertTrue(V.verify_mode(arm, self.ev(d, arm))["ok"], arm)
        self.assertTrue(V.verify_mode("F0", Path(d) / "none.jsonl")["ok"])

    def test_wrong_mode_detected(self):
        d = tempfile.mkdtemp()
        self.assertFalse(V.verify_mode("P", self.ev(d, "N6"))["ok"])                           # P asked, server reports N6 (PB flag did not take)
        self.assertFalse(V.verify_mode("N6", self.ev(d, "N6", theta_g=0.5))["ok"])
        self.assertFalse(V.verify_mode("N3", self.ev(d, "N3", max_parked=1))["ok"])
        self.assertFalse(V.verify_mode("P", self.ev(d, "P", config_path="/x/other.json"))["ok"])
        self.assertFalse(V.verify_mode("F0", self.ev(d, "N6"))["ok"])                          # F0 must have no controller at all


class TestAnalyzer(Synth):
    def test_injected_delta_recovered_and_pass_and_json(self):
        spec = Spec(deltas=[9 / 120, 10 / 120, 9 / 120, 10 / 120])
        res = self.cmp(spec)
        self.assertEqual(res["verdict"], "PASS", res.get("reason"))
        d = res["decision"]
        self.assertAlmostEqual(d["delta_mean_pp"], 100 * sum(spec.deltas) / 4, delta=0.01)
        self.assertEqual(len(d["per_round_delta_pp"]), 4)
        self.assertGreater(d["t_ci_df3_pp"][0], 0)
        self.assertTrue(all(v for v in d["pass_conditions"].values()))
        self.assertAlmostEqual(d["pooled_ttft_attain"]["N6"], 0.7, delta=0.01)
        txt = json.dumps(res, default=str)                   # serialization of the real result (the in-Job analyzer once crashed here)
        self.assertIn("PASS", txt)
        out = Path(self.tmp) / "o.json"
        a, b = self.both(spec)
        self.assertEqual(A.main(["compare", "--job-a", str(a), "--job-b", str(b), "--out", str(out), "--boot-reps", "50"]), 0)
        self.assertEqual(json.loads(out.read_text())["verdict"], "PASS")

    def test_swapped_arm_labels_invalid(self):
        def swap(raw):
            for r in (1, 2):
                a, b = raw / "boots" / f"R{r}_P", raw / "boots" / f"R{r}_N6"
                tmp = raw / "boots" / "tmp"
                a.rename(tmp), b.rename(a), tmp.rename(b)
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=swap)
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")
        self.assertTrue(any("mode" in p for r in res["rounds"] for p in r["validity"]["problems"]))

    def test_wrong_trace_hash_invalid(self):
        def bad(raw):
            f = raw / "boots" / "R2_N6" / "cells" / "w8" / "cell.json"
            j = json.loads(f.read_text())
            j["trace_hash"] = "0" * 64
            f.write_text(json.dumps(j))
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=bad)
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")
        self.assertEqual(res["n_valid_rounds"], 3)
        self.assertTrue(any("trace" in p for r in res["rounds"] for p in r["validity"]["problems"]))

    def test_missing_job_refuses_comparison_and_computes_no_attainment(self):
        a, _ = self.both(Spec(deltas=[0.08] * 4), onlyA=True)
        res = A.compare(a, Path(self.tmp) / "nojobB", boot_reps=10)
        self.assertEqual(res["verdict"], "NO_COMPARISON")
        self.assertNotIn("decision", res)
        txt = json.dumps(res, default=str)
        self.assertNotIn("ok_ttft", txt)
        self.assertNotIn("pooled_ttft_attain", txt)
        self.assertEqual(A.compare(None, None)["verdict"], "NO_COMPARISON")

    def test_tampered_job_is_invalid(self):
        def tamper(raw):
            pass
        a, b = self.both(Spec(deltas=[0.08] * 4))
        (b / "boots" / "R3_P" / "server.log").write_text("edited after the Job")
        self.assertEqual(A.compare(a, b, boot_reps=10)["verdict"], "NO_COMPARISON")
        a2, b2 = self.both(Spec(deltas=[0.08] * 4))
        self.assertEqual(A.compare(b2, a2, boot_reps=10)["verdict"], "NO_COMPARISON")         # directories passed in the wrong slots: part mismatch

    def test_arm_mode_not_activated(self):
        def nomode(raw):                                          # P's server reports N6: PB flag was not honoured
            f = raw / "boots" / "R1_P" / "preempt_events.jsonl"
            lines = [json.loads(x) for x in f.read_text().splitlines()]
            lines[0]["config"] = {**lines[0]["config"], **echo_for("N6")}
            f.write_text("".join(json.dumps(x) + "\n" for x in lines))
        res = self.cmp(Spec(deltas=[0.08] * 4), tamperA=nomode)
        self.assertEqual(res["verdict"], "NO_VERDICT_INVALID_ROUNDS")
        self.assertTrue(any("mode" in p for p in res["rounds"][0]["validity"]["per_arm"]["P"]))
        def f0ctl(raw):                                           # F0 with a controller
            shutil.copy(raw / "boots" / "R1_N6" / "preempt_events.jsonl", raw / "boots" / "R1_F0" / "preempt_events.jsonl")
        self.assertEqual(self.cmp(Spec(deltas=[0.08] * 4), tamperA=f0ctl)["verdict"], "NO_VERDICT_INVALID_ROUNDS")

    def test_p_only_fault_is_fail_engine_fault(self):
        def crash(raw):
            f = raw / "boots" / "R3_P" / "result.json"
            j = json.loads(f.read_text())
            j["alive_after"], j["leak_hits"] = False, 2
            f.write_text(json.dumps(j))
        a, b = self.both(Spec(deltas=[0.08] * 4), tamperB=crash)
        res = A.compare(a, b, boot_reps=10)
        self.assertEqual(res["verdict"], "FAIL_ENGINE_FAULT")
        self.assertEqual(res["p_fault_rounds"], [3])

    def test_unfinished_requests_threshold_and_scoring(self):
        # 1 unfinished request of 120 = 0.83 % (valid) ; 2 = 1.67 % (round void)
        res1 = self.cmp(Spec(deltas=[0.08] * 4, unfinished={(0, "P"): 1}))
        self.assertTrue(res1["rounds"][0]["validity"]["valid"])
        res2 = self.cmp(Spec(deltas=[0.08] * 4, unfinished={(0, "P"): 2}))
        self.assertFalse(res2["rounds"][0]["validity"]["valid"])
        self.assertTrue(any("missing" in p for p in res2["rounds"][0]["validity"]["per_arm"]["P"]))
        # strict decode scoring: the unfinished request counts as a miss although its single token is "on time" under ps_metrics.cumulative_ok
        a, b = self.both(Spec(deltas=[0.08] * 4, unfinished={(0, "P"): 1}))
        sp = A.slo_params()
        rd = V.plan("A")["rounds"][0]
        met = A.arm_metrics(A.load_arm(a, rd, "P"), sp)
        self.assertEqual(met["ok_dec_asdefined"] - met["ok_dec"], 1)

    def test_degenerate_f0(self):
        spec = Spec(deltas=[0.08] * 4)
        with mock.patch.object(Spec, "ok", lambda s, r, arm, i: (False if arm == "F0" else (i % 10 < 7))):
            res = self.cmp(spec)
        self.assertEqual(res["verdict"], "NO_VERDICT_DEGENERATE")

    def test_fail_no_gain_small_delta(self):
        res = self.cmp(Spec(deltas=[0.0167] * 4))
        self.assertEqual(res["verdict"], "FAIL_NO_GAIN")

    def test_fail_no_gain_t_interval_includes_zero(self):
        res = self.cmp(Spec(deltas=[0.10, 0.10, 0.10, -0.05]))
        d = res["decision"]
        self.assertGreaterEqual(d["delta_mean_pp"], 3.0)
        self.assertLessEqual(d["t_ci_df3_pp"][0], 0)
        self.assertGreaterEqual(d["t_ci_df3_pp"][1], 3.0)
        self.assertEqual(res["verdict"], "UNRESOLVED")              # gain not met but the interval still contains >= 3 pp: not "no gain"

    def test_fail_class_loss(self):
        # XL tokens are late in every arm, so the joint (TTFT AND decode) class value is 0 everywhere: only the TTFT class loss can fire
        res = self.cmp(Spec(deltas=[0.20] * 4, class_loss={"XL": 0.45}, late_classes=("XL",)))
        d = res["decision"]
        self.assertIn("XL", d["ttft_class_loss_fail"])
        self.assertEqual(d["decode_loss_fail_classes_joint"], [])
        self.assertEqual(res["verdict"], "FAIL_CLASS_LOSS")

    def test_fail_guardrail(self):
        res = self.cmp(Spec(deltas=[0.08] * 4, dec_late_p=0.10))
        self.assertTrue(res["decision"]["decode_loss_fail_overall"])
        self.assertEqual(res["verdict"], "FAIL_GUARDRAIL")

    def test_fail_class_and_guardrail(self):
        res = self.cmp(Spec(deltas=[0.20] * 4, class_loss={"XL": 0.45}, dec_late_p=0.10))
        self.assertEqual(res["verdict"], "FAIL_CLASS_LOSS_AND_GUARDRAIL")

    def test_p_and_n6_swap_would_flip_sign(self):
        res = self.cmp(Spec(deltas=[-0.08] * 4))
        self.assertEqual(res["verdict"], "FAIL_NO_GAIN")
        self.assertLess(res["decision"]["delta_mean_pp"], 0)

    def test_counters_and_shared_batch_resumes(self):
        a, b = self.both(Spec(deltas=[0.08] * 4))
        rd = V.plan("A")["rounds"][0]
        c = A.counters(A.load_arm(a, rd, "P"), rd)
        self.assertEqual(c["park_urgent"], 1)
        self.assertEqual(c["resume_parked_unforced"], 1)
        self.assertEqual(c["resume_parked_shared_batch"], 1)
        self.assertAlmostEqual(c["parked_mamba_slot_s"], 2.0)
        self.assertAlmostEqual(c["parked_kv_reserved_token_s"], (40000 - 8192 + OUT_LEN) * 2.0)
        self.assertEqual(c["gated_iters"], 3)

    def test_check_job_has_no_attainment(self):
        a, _ = self.both(Spec(deltas=[0.08] * 4), onlyA=True)
        rep = A.check_job(a, "A")
        txt = json.dumps(rep, default=str)
        for w in ("ttft_attain", "ok_ttft", "pooled", "decision", "joint_attain"):
            self.assertNotIn(w, txt)
        self.assertTrue(rep["job"]["valid"])
        self.assertTrue(all(r["validity"]["valid"] for r in rep["rounds"]))


class FakeServer:
    def __init__(self, log, env):
        self.log_path = Path(log)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.name, self._alive = "server", True
        self.log_path.write_text("max_total_num_tokens=1702371\ncontext_len=131072\nchunked_prefill_size=8192\nmax_prefill_tokens=16384\npage_size=1\nCapture cuda graph end. Time elapsed: 5 s\n"
                                 "server_args=ServerArgs(disable_overlap_schedule=True, disable_radix_cache=False)\n" + V_READY + "\n")
        pb, gate = env.get("PDMUX_PREEMPT_PB") == "1", env.get("PDMUX_PREEMPT_GATE") == "1"
        self.events = env.get("PDMUX_PREEMPT_LOG")
        self.mode = {(True, False): "Pb", (False, True): "N6", (True, True): "Pd"}.get((pb, gate))
        self.env = env

    def alive(self):
        return self._alive

    def returncode(self):
        return None if self._alive else 1

    def stop(self, *a):
        self._alive = False

    def log_tail(self, n=25):
        return []

    def emit_boot(self, ignore_pb=False):
        if self.mode is None or "PDMUX_PREEMPT_CONFIG" not in self.env:      # the real controller raises at boot without the config file: no boot event
            return
        mode = self.mode
        if ignore_pb and mode == "Pd":
            mode = "N6"
        e = echo_for({"Pb": "N3" if self.env.get("PDMUX_PREEMPT_MAX_PARKED") == "0" else "N3", "N6": "N6", "Pd": "P"}[mode])
        e["mode"] = mode
        Path(self.events).write_text(json.dumps({"ev": "boot", "config": e}) + "\n")


V_READY = V.PS.READY_MARK


class TestRunnerFlow(unittest.TestCase):
    def run_job(self, honour_pb=True):
        import pf_runner as PFR
        import xt_runner as XR
        tmp = Path(tempfile.mkdtemp())
        servers = []

        def spawn(name, argv, env, log_path, stamp_path):
            s = FakeServer(log_path, env)
            servers.append((s, env, argv))
            return s

        clock = [1000.0]
        ctx = R.make_ctx("py", str(tmp / "cache"), base_env={"HF_TOKEN": "secret", "PDMUX_X": "1", "PATH": "/bin"}, spawn=spawn,
                         run_cmd=lambda argv, timeout=60: (0, "/opt/pdmux/sglang_engine_dev/python/sglang/__init__.py"), sleep=lambda s: None, wall=lambda: clock.__setitem__(0, clock[0] + 0.01) or clock[0])

        def warm(ctx_, boot, bdir):
            servers[-1][0].emit_boot(ignore_pb=not honour_pb)
            return {"status": "OK"}

        def fake_window(ctx_, boot, bdir, rd, w, store):
            (bdir / "cells" / f"w{rd['k']}").mkdir(parents=True, exist_ok=True)
            return {"n_requests": len(w["requests"]), "aborted_at_drain": 0}
        patches = [mock.patch.object(PFR, "warm_step", warm), mock.patch.object(PFR, "idle_step", lambda *a, **k: {}), mock.patch.object(PFR, "smi_snapshot", lambda ctx_: {"rows": []}),
                   mock.patch.object(XR, "wait_ready", lambda ctx_, ss, timeout=0: ""), mock.patch.object(R, "run_window", fake_window),
                   mock.patch.object(R.V, "window", lambda rows, stats, k: {"trace_hash": V.WINDOW_HASH[k], "requests": [0] * V.WINDOW_N[k]}),
                   mock.patch.object(R.PT, "spread", lambda r: r), mock.patch.object(R.PT, "load_trace", lambda p: []), mock.patch.object(R.PT, "trace_stats", lambda r: {}),
                   mock.patch.object(R, "preflight", lambda *a, **k: {"problems": []})]
        for p in patches:
            p.start()
        try:
            rc = R.run_job(ctx, tmp / "raw", "A", "trace")
        finally:
            for p in patches:
                p.stop()
        return rc, tmp, servers

    def test_flow_modes_verified_and_env_scrubbed(self):
        rc, tmp, servers = self.run_job()
        self.assertEqual(rc, R.EXIT_OK)
        done = json.loads((tmp / "raw" / "RUN_DONE.json").read_text())
        self.assertEqual(len(done["boots"]), 8)
        self.assertEqual([b["arm"] for b in done["boots"] if b["round"] == 1], V.plan("A")["rounds"][0]["order"])
        for s, env, argv in servers:
            self.assertNotIn("HF_TOKEN", env)
            self.assertNotIn("PDMUX_X", env)
            self.assertEqual(argv, V.server_argv())
        self.assertTrue(all(b["status"] == "OK" and b["mode_ok"] for b in done["boots"]))

    def test_mode_mismatch_stops_the_arm_before_the_window(self):
        rc, tmp, _ = self.run_job(honour_pb=False)
        done = json.loads((tmp / "raw" / "RUN_DONE.json").read_text())
        bad = [b for b in done["boots"] if b["status"] == "MODE_MISMATCH"]
        self.assertTrue(bad and all(b["arm"] == "P" for b in bad))
        self.assertEqual(rc, R.EXIT_ABORT)
        self.assertFalse((tmp / "raw" / "boots" / "R1_P" / "cells").exists())


class TestJobScript(unittest.TestCase):
    def test_gating(self):
        env = {"PATH": os.environ["PATH"], "PDMUX_JOB_NAME": "t"}
        r = subprocess.run(["bash", str(PE / "sv_job.sh")], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 16)
        self.assertIn("ABORT_UNSEALED", r.stderr)
        d = tempfile.mkdtemp()
        r = subprocess.run(["bash", str(PE / "sv_job.sh")], env=dict(env, PDMUX_SV_TEST_MODE="1", PDMUX_SV_SUMMARY=d + "/s", PDMUX_DATA=d + "/d"), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 16)                                       # PART missing
        r = subprocess.run(["bash", str(PE / "sv_job.sh")], env=dict(env, PDMUX_SV_TEST_MODE="1", PDMUX_SV_PART="B", PDMUX_SV_SKIP="", PDMUX_SV_TEST_SKIP_RUN="1", PDMUX_SV_SUMMARY=d + "/s", PDMUX_DATA=d + "/d"),
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((Path(d) / "s" / "raw" / "SHA256SUMS").exists())

    def test_sealed_digest_mismatch_refuses(self):
        d = tempfile.mkdtemp()
        cp = Path(d) / "workspace/engine-port/results/preempt_engine"
        shutil.copytree(PE, cp, ignore=shutil.ignore_patterns("__pycache__", "pg_runs", "pgu_runs", "sv_runs", "vessl"))
        (cp / "SV_HARNESS_SHA256").write_text(f"{'0' * 64}  results/preempt_engine/sv_spec.py\n")
        r = subprocess.run(["bash", str(cp / "sv_job.sh")], env={"PATH": os.environ["PATH"], "PDMUX_JOB_NAME": "t", "PDMUX_SV_SEALED": "1", "PDMUX_SV_PART": "A", "PDMUX_SV_SUMMARY": d + "/s", "PDMUX_DATA": d + "/d"},
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 13, r.stderr)


if __name__ == "__main__":
    unittest.main()
