"""CPU tests of the D* r1 hold-out harness (results/costmodel_holdout, PREREG_DSTAR_R1_HOLDOUT rev1).  No GPU, no server.
Rule tests come in pairs: the registered rule holds, and the same data under the reverted rule gives a different answer
(a test that cannot fail under the reverted rule is an identity gate, lesson 53)."""
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENG = Path(os.path.abspath(__file__)).parents[1]
REPO = ENG.parents[1]
CH = ENG / "results" / "costmodel_holdout"
sys.path.insert(0, str(CH))
import ch_spec as C  # noqa: E402
import ch_runner as CR  # noqa: E402
import ch_analyze as CA  # noqa: E402
import ch_digest as CD  # noqa: E402
import ph_trace as T  # noqa: E402

P = C.P
W1_POOL = [[100 + i, 50 + i] for i in range(300)]
PRED = REPO / C.PREDICTIONS_REL


def req(ttft=500.0, itl=30.0, n_tok=40, err="", arr=0.0, life=1.0):
    return {"request_id": "x", "phase": "W1", "ttft_ms": ttft, "token_itl_ms": [itl] * n_tok, "error": err,
            "scheduled_arrival_s": arr, "completion_s": arr + life}


def run(D, rate, seed, n_good, n_bad, bad=None, dur=160.0):
    bad = bad or {"itl": 90.0}
    reqs = [req(arr=i * 0.1) for i in range(n_good)] + [req(arr=i * 0.1, **bad) for i in range(n_bad)]
    return {"run_id": f"D{D}_r{rate}_s{seed}", "arm": P.static_arm(D), "seed": seed, "spec": {"rate": rate, "seed": seed},
            "segments": [{"segment_id": "c", "phase": "W1", "duration_s": dur, "wall_start_epoch": 0.0,
                          "wall_end_epoch": dur, "requests": reqs}]}


def runs_with_capacity(idx_of_D, bad=None, bad_of_D=None):
    """Every registered cell; rungs up to idx_of_D[D] (global index) pass at 0.95, the rest fail at 0.50."""
    out = []
    for D in C.D_GRID:
        for r in C.rungs_of(D):
            ok = C.RUNGS.index(r) <= idx_of_D[D]
            for s in C.SEEDS:
                out.append(run(D, r, s, 95 if ok else 50, 5 if ok else 50, (bad_of_D or {}).get(D, bad)))
    return out


def per_D(runs):
    return {D: CA.split_capacity([r for r in runs if r["arm"]["D"] == D], D) for D in C.D_GRID}


R1_TRUE = {16: 1, 24: 5, 34: 6, 44: 5, 64: 4}          # lower-rung indices of the r1 brackets
R0_TRUE = {16: 0, 24: 4, 34: 7, 44: 7, 64: 7}


class SpecTests(unittest.TestCase):
    def test_plan_structure(self):
        plan = C.make_plan()
        self.assertEqual(C.plan_problems(plan), [])
        self.assertEqual(len(plan["boots"]), 5)
        self.assertEqual(sorted(b["arm"]["D"] for b in plan["boots"]), [16, 24, 34, 44, 64])
        cells = [c for b in plan["boots"] for c in b["runs"]]
        self.assertEqual(len(cells), 132)
        self.assertEqual(sum(len(C.rungs_of(D)) for D in C.D_GRID), 33)
        self.assertEqual({c["seed"] for c in cells}, set(C.SEEDS))
        self.assertTrue(all(c["n_requests"] == round(c["rate"] * 150) for c in cells))
        self.assertTrue(all(not b["arm"]["sticky"] and b["arm"]["kind"] == "static" for b in plan["boots"]))
        self.assertEqual(P.sha(plan), P.sha(C.make_plan()))                       # deterministic

    def test_seeds_are_new(self):
        self.assertEqual(len(C.SEEDS), 4)
        self.assertFalse(set(C.SEEDS) & (set(P.EVAL_SEEDS) | set(P.TUNE_SEEDS) | set(P.CAP_SEEDS) | set(P.HE0_SEEDS)))

    def test_plan_problems_catch_a_dropped_cell_and_a_changed_ladder(self):
        plan = C.make_plan()
        plan["boots"][0]["runs"].pop()
        self.assertTrue(any("cells != registered" in x for x in C.plan_problems(plan)))
        plan = C.make_plan()
        plan["boots"][0]["runs"][0]["n_requests"] += 1
        self.assertTrue(any("n_requests" in x for x in C.plan_problems(plan)))
        plan = C.make_plan()
        plan["boots"][0]["arm"]["sticky"] = True
        self.assertTrue(C.plan_problems(plan))

    def test_ladder_equals_the_committed_prediction_file(self):
        if not PRED.exists():
            self.skipTest("prediction file not in this tree (submission branch)")
        self.assertEqual(hashlib.sha256(PRED.read_bytes()).hexdigest(), C.PREDICTIONS_SHA256)
        pred = json.loads(PRED.read_text())
        self.assertEqual(pred["ladder"]["rungs"], list(C.RUNGS))
        for D in C.D_GRID:
            self.assertEqual(pred["ladder"]["per_D"][str(D)], C.rungs_of(D))
        self.assertEqual((pred["slo"]["ttft_ms"], pred["slo"]["itl_ms"], pred["attain"]), (C.TTFT_MS, C.ITL_MS, C.ATTAIN))

    def test_same_requests_for_every_split(self):
        a = T.cap_trace("W1", W1_POOL, C.RUNGS[4], 301, C.n_requests(C.RUNGS[4]), "HOLDW1_D16_x")[0]["requests"]
        b = T.cap_trace("W1", W1_POOL, C.RUNGS[4], 301, C.n_requests(C.RUNGS[4]), "HOLDW1_D64_y")[0]["requests"]
        key = lambda q: (q["arrival_s"], q["input_tokens"], q["output_tokens"])
        self.assertEqual([key(x) for x in a], [key(x) for x in b])
        self.assertAlmostEqual(a[-1]["arrival_s"], 150.0, delta=25.0)             # about 150 s of arrivals
        self.assertTrue(all(q["ignore_eos"] for q in a))

    def test_time_model_and_hard_cap(self):
        tm = C.time_model()
        self.assertEqual(tm["n_cells"], 132)
        self.assertGreaterEqual(tm["margin"], 1.2)
        self.assertIn(f"cap_min={C.HARD_CAP_MIN} ", (CH / "ch_job.sh").read_text())


class RuleTests(unittest.TestCase):
    def test_good_request_is_ttft_and_p95_itl(self):
        self.assertTrue(CA.is_good(req(), False))
        self.assertFalse(CA.is_good(req(ttft=3001.0), False))
        self.assertFalse(CA.is_good(req(itl=61.0), False))
        self.assertFalse(CA.is_good(req(err="boom"), False))
        r = req()
        r["token_itl_ms"] = [30.0] * 96 + [500.0] * 4                              # 4 % slow steps: p95 passes, mean would not
        self.assertTrue(CA.is_good(r, False))
        r["token_itl_ms"] = [30.0] * 90 + [500.0] * 10
        self.assertFalse(CA.is_good(r, False))

    def test_drain_rule_and_its_reverted_form(self):
        late = [run(34, C.RUNGS[5], s, 80, 0) for s in C.SEEDS]
        for x in late:                                                            # 20 % of the requests finish 130 s after the last arrival
            x["segments"][0]["requests"] += [req(arr=0.0, life=7.9 + 130.0) for _ in range(20)]
        row = CA.rung_row(late)
        self.assertAlmostEqual(row["attainment"], 0.80)
        self.assertEqual(row["fail_reasons"], {"DRAIN": 80})
        old = C.DRAIN_RULE_S
        try:
            C.DRAIN_RULE_S = 1e9                                                    # reverted rule: no drain limit
            self.assertAlmostEqual(CA.rung_row(late)["attainment"], 1.0)
        finally:
            C.DRAIN_RULE_S = old

    def test_attainment_is_pooled_over_seeds(self):
        rs = [run(34, C.RUNGS[5], 301, 100, 0), run(34, C.RUNGS[5], 302, 100, 0), run(34, C.RUNGS[5], 303, 100, 0),
              run(34, C.RUNGS[5], 304, 580, 220)]                                  # per-seed mean 0.931, pooled 0.80
        self.assertAlmostEqual(CA.rung_row(rs)["attainment"], 880 / 1100)
        self.assertLess(CA.rung_row(rs)["attainment"], C.ATTAIN)

    def test_bracket_and_labels(self):
        pd = per_D(runs_with_capacity(R1_TRUE))
        self.assertEqual(pd[34]["label"], "BRACKETED")
        self.assertEqual(pd[34]["bracket"], [C.RUNGS[6], C.RUNGS[7]])
        self.assertEqual((pd[34]["idx_lo"], pd[34]["idx_hi"]), (6, 6))
        allp = per_D(runs_with_capacity({D: 99 for D in C.D_GRID}))
        self.assertEqual(allp[16]["label"], "NO_FAIL")
        self.assertEqual((allp[16]["idx_lo"], allp[16]["idx_hi"]), (5, CA.IDX_MAX))
        nop = per_D(runs_with_capacity({D: -1 for D in C.D_GRID}))
        self.assertEqual(nop[24]["label"], "NO_PASS")
        self.assertEqual((nop[24]["idx_lo"], nop[24]["idx_hi"]), (-CA.IDX_MAX, 2))    # open downward (audit B1)
        self.assertEqual((nop[16]["idx_lo"], nop[16]["idx_hi"]), (-CA.IDX_MAX, -1))
        rs = runs_with_capacity(R1_TRUE)
        rs = [r for r in rs if not (r["arm"]["D"] == 44 and r["seed"] == 304 and abs(r["spec"]["rate"] - C.RUNGS[4]) < 1e-9)]
        self.assertEqual(per_D(rs)[44]["label"], "INCOMPLETE")
        rs = runs_with_capacity(R1_TRUE)
        for r in rs:                                                              # D34: the top rung passes again above the first fail
            if r["arm"]["D"] == 34 and abs(r["spec"]["rate"] - C.RUNGS[9]) < 1e-9:
                r["segments"][0]["requests"] = [req() for _ in range(100)]
        self.assertEqual(per_D(rs)[34]["label"], "NONMONOTONE")
        self.assertEqual(per_D(rs)[34]["idx_lo"], 6)

    def test_a_mostly_errored_cell_makes_the_split_incomplete(self):
        rs = runs_with_capacity(R1_TRUE)
        dead = next(r for r in rs if r["arm"]["D"] == 24 and r["seed"] == 302 and abs(r["spec"]["rate"] - C.RUNGS[3]) < 1e-9)
        dead["segments"][0]["requests"] = [dict(req(err="ClientConnectorError"), error_kind="client_exception") for _ in range(100)]
        d = per_D(rs)[24]
        self.assertEqual((d["label"], d["invalid_rungs"], d["first_fail_reason"]), ("INCOMPLETE", [C.RUNGS[3]], None))
        self.assertEqual(per_D(rs)[34]["label"], "BRACKETED")
        old = C.ERROR_INVALID_SHARE
        try:
            C.ERROR_INVALID_SHARE = 2.0                                             # reverted rule: the dead cell is a failed rung
            d = per_D(rs)[24]
            self.assertEqual((d["label"], d["idx_hi"]), ("NO_PASS", 2))             # a wrong bracket, silently
        finally:
            C.ERROR_INVALID_SHARE = old
        cut = runs_with_capacity(R1_TRUE)                                         # the registered wall-clock cut stays a failure
        c = next(r for r in cut if r["arm"]["D"] == 24 and r["seed"] == 302 and abs(r["spec"]["rate"] - C.RUNGS[8]) < 1e-9)
        c["segments"][0]["requests"] = [dict(req(err="CELL_WALL_TIMEOUT"), error_kind="CELL_WALL_TIMEOUT") for _ in range(100)]
        self.assertEqual(per_D(cut)[24]["label"], "BRACKETED")

    def test_descriptive_columns(self):
        rs = [run(34, C.RUNGS[5], s, 90 if s != 304 else 60, 10 if s != 304 else 40) for s in C.SEEDS]
        rs[0]["segments"][0]["requests"][0]["ttft_ms"] = 2900.0                    # inside the +-5 % band
        row = CA.rung_row(rs)
        self.assertEqual(row["attainment_per_seed"], {"301": 0.9, "302": 0.9, "303": 0.9, "304": 0.6})
        self.assertAlmostEqual(row["ttft_cliff_share"], 1 / 400)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "segments" / rs[0]["run_id"]
            d.mkdir(parents=True)
            (d / "c.jsonl").write_text("".join(json.dumps({"sent_s": i + 0.004, "scheduled_arrival_s": float(i)}) + "\n" for i in range(10)))
            (d / "c.poisoned0.jsonl").write_text(json.dumps({"sent_s": 99.0, "scheduled_arrival_s": 0.0}) + "\n")
            sd = CA.rung_row(rs, raw=td)["send_delay_ms"]
            self.assertEqual(sd["n"], 10)
            self.assertAlmostEqual(sd["max"], 4.0, places=3)

    def test_pass_threshold_is_090(self):
        rs = [run(34, r, s, 89 if C.RUNGS.index(r) == 5 else (95 if C.RUNGS.index(r) < 5 else 50), 11 if C.RUNGS.index(r) == 5 else (5 if C.RUNGS.index(r) < 5 else 50))
              for r in C.rungs_of(34) for s in C.SEEDS]
        d = CA.split_capacity(rs, 34)
        self.assertEqual(d["bracket"], [C.RUNGS[4], C.RUNGS[5]])                    # 0.89 fails


@unittest.skipUnless(PRED.exists(), "prediction file not in this tree (submission branch)")
class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.pred = json.loads(PRED.read_text())

    def sc(self, idx, **kw):
        return CA.score(per_D(runs_with_capacity(idx, **kw)), self.pred)

    def test_prediction_indices_are_the_registered_brackets(self):
        self.assertEqual({D: CA._pred_idx(self.pred["per_D"][str(D)]["r1_bracket"]) for D in C.D_GRID}, R1_TRUE)
        self.assertEqual({D: CA._pred_idx(self.pred["per_D"][str(D)]["r0_bracket"]) for D in C.D_GRID}, R0_TRUE)

    def test_r1_world(self):
        s = self.sc(R1_TRUE)
        self.assertEqual(s["H-1"]["r1"]["all"], "HIT")
        self.assertEqual(s["H-1"]["r0"]["all"], "MISS")
        self.assertEqual(s["H-1"]["r0"]["per_D"]["64"], "MISS")
        self.assertEqual(s["H-2"]["r1 (D64 strictly below D34)"], "HIT")
        self.assertEqual(s["H-2"]["r0 (D64 >= D34)"], "MISS")
        self.assertEqual(s["H-3"]["r1"]["all"], "HIT")                            # synthetic failures are ITL failures
        self.assertEqual(s["H-3"]["r0"]["per_D"]["34"], "MISS")
        self.assertEqual((s["H-4"], s["H-5"]), ("HIT", "HIT"))

    def test_r0_world(self):
        s = self.sc(R0_TRUE, bad_of_D={34: {"ttft": 9000.0}, 44: {"ttft": 9000.0}, 64: {"ttft": 9000.0}})
        self.assertEqual(s["H-1"]["r0"]["all"], "HIT")
        self.assertEqual(s["H-1"]["r1"]["per_D"]["64"], "MISS")                   # 3 rungs away
        self.assertEqual(s["H-2"]["r1 (D64 strictly below D34)"], "MISS")
        self.assertEqual(s["H-2"]["r0 (D64 >= D34)"], "HIT")
        self.assertEqual(s["H-3"]["r0"]["all"], "HIT")
        self.assertEqual(s["H-3"]["r1"]["per_D"]["64"], "MISS")

    def test_one_rung_tolerance_and_two_rungs_miss(self):
        self.assertEqual(self.sc({**R1_TRUE, 34: 7})["H-1"]["r1"]["per_D"]["34"], "HIT")
        self.assertEqual(self.sc({**R1_TRUE, 34: 8})["H-1"]["r1"]["per_D"]["34"], "MISS")
        self.assertEqual(CA._within_one(6, 6, 4), "MISS")
        self.assertEqual(CA._within_one(6, 6, 5), "HIT")

    def test_h2_equal_brackets_is_a_miss_for_r1(self):
        self.assertEqual(self.sc({**R1_TRUE, 64: 6})["H-2"]["r1 (D64 strictly below D34)"], "MISS")

    def test_h4_and_h5(self):
        self.assertEqual(self.sc({**R1_TRUE, 16: 4, 24: 4})["H-4"], "MISS")       # D16 == D24
        self.assertEqual(self.sc({**R1_TRUE, 24: 1})["H-4"], "UNDECIDED_OPEN")    # D24 below its own ladder: not comparable
        self.assertEqual(self.sc({**R1_TRUE, 44: 8})["H-5"], "MISS")              # D34 two rungs under the best split
        self.assertEqual(self.sc({**R1_TRUE, 44: 7})["H-5"], "HIT")
        # audit M1: D34 open upward and the best split -> HIT (its own open bound is not the "best" it is compared with)
        self.assertEqual(self.sc({**R1_TRUE, 34: 99})["H-5"], "HIT")
        self.assertEqual(self.sc({**R1_TRUE, 34: 99, 44: 99})["H-5"], "UNDECIDED_OPEN")

    def test_open_brackets_never_score_a_hit(self):
        s = self.sc({D: 99 for D in C.D_GRID})                                    # every rung passes everywhere
        self.assertNotIn("HIT", (s["H-2"]["r1 (D64 strictly below D34)"], s["H-5"]))
        self.assertEqual(s["H-1"]["r1"]["per_D"]["16"], "MISS")                    # >= idx 5 against predicted idx 1
        self.assertEqual(s["H-1"]["r0"]["per_D"]["34"], "MISS")                    # >= idx 9 against predicted idx 7
        self.assertEqual(CA._within_one(9, CA.IDX_MAX, 8), "UNDECIDED_OPEN")       # a bound cannot confirm a prediction
        self.assertEqual(CA._within_one(-CA.IDX_MAX, 2, 3), "UNDECIDED_OPEN")
        self.assertEqual(CA._within_one(-CA.IDX_MAX, 2, 4), "MISS")
        self.assertEqual(s["H-3"]["r1"]["all"], "NOT_SCORED")

    def test_no_pass_at_the_bottom_of_the_ladder_is_open_downward(self):
        s = self.sc({**R1_TRUE, 16: -1})                                          # audit B1: D16 fails at 1.80
        self.assertEqual(s["H-1"]["r0"]["per_D"]["16"], "UNDECIDED_OPEN")          # r0 predicted idx 0: "< 1.80" cannot confirm it
        self.assertEqual(s["H-1"]["r1"]["per_D"]["16"], "MISS")                    # r1 predicted idx 1: at least two rungs away
        self.assertEqual(s["H-4"], "HIT")                                          # below the ladder is still below D24

    def test_incomplete_split_is_not_scored(self):
        rs = [r for r in runs_with_capacity(R1_TRUE) if not (r["arm"]["D"] == 34 and r["seed"] == 304)]
        s = CA.score(per_D(rs), self.pred)
        self.assertEqual(s["H-1"]["r1"]["per_D"]["34"], "NOT_SCORED")
        self.assertEqual((s["H-2"]["r1 (D64 strictly below D34)"], s["H-5"]), ("NOT_SCORED", "NOT_SCORED"))
        self.assertEqual((s["H-3"]["r1"]["per_D"]["34"], s["H-3"]["r0"]["per_D"]["34"]), ("NOT_SCORED", "NOT_SCORED"))  # audit B2
        self.assertEqual(s["H-3"]["r1"]["per_D"]["64"], "HIT")

    def test_analyze_refuses_a_changed_prediction_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p.json"
            p.write_text(PRED.read_text().replace("2.07", "2.08", 1))
            with self.assertRaises(SystemExit):
                CA.analyze(td, p)


class RunnerTests(unittest.TestCase):
    def _fakes(self, slow_cell=None, dead_boot=None, die_at=None, die_always=False):
        state = {"slow_done": False, "starts": {}, "died": False, "alive": True}

        class Srv:
            def __init__(s, bdir, argv, env):
                s.log, s.port, s.name = Path(bdir) / "server.log", 1234, Path(bdir).name
                s.log.write_text("[2026-11-17 10:00:00] boot\n")
                state["starts"][s.name] = state["starts"].get(s.name, 0) + 1
                state["alive"] = True
                s.env = env
            def start(s): return "timeout" if dead_boot and dead_boot in s.name else "ok"
            def stop(s): return {"returncode": 0}

        async def inner(endpoint, reqs, out_path):
            first = min(r["arrival_s"] for r in reqs)
            if slow_cell and slow_cell in str(out_path) and not state["slow_done"]:
                state["slow_done"] = True
                await asyncio.sleep(5)
            if die_at and die_at in str(out_path) and (die_always or not state["died"]):
                state["died"], state["alive"] = True, False                      # the server process dies in this cell
            dead = not state["alive"]
            recs = [{"request_id": r["request_id"], "phase": r["phase"], "ttft_ms": 500.0, "token_itl_ms": [30.0] * 3,
                     "error": "ClientConnectorError" if dead else "", "error_side": "client" if dead else "",
                     "error_kind": "client_exception" if dead else "", "scheduled_arrival_s": r["arrival_s"] - first, "completion_s": r["arrival_s"] - first + 1.0,
                     "input_tokens": r["input_tokens"], "requested_output_tokens": r["output_tokens"],
                     "observed_output_tokens": r["output_tokens"]} for r in reqs]
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text("".join(json.dumps(x) + "\n" for x in recs))
            return {"duration_s": max(x["completion_s"] for x in recs)}

        class Fast(CR.Replay):
            def _timeout(s, last):
                return 0.5
        return Srv, Fast(inner=inner), state

    def test_end_to_end_resume_and_analysis(self):
        with tempfile.TemporaryDirectory() as td:
            Srv, replay, state = self._fakes()
            out = Path(td) / "raw"
            res = CR.run_job(C.make_plan(), out, Srv, replay, W1_POOL)
            self.assertEqual(CR.exit_code(res), 0)
            runs = CA.load_runs(out)
            self.assertEqual(len(runs), 132)
            self.assertTrue(all(len(r["segments"]) == 1 and r["switch_count"] == 0 for r in runs))
            self.assertEqual(len({r["trace_hash"] for r in runs if abs(r["spec"]["rate"] - C.RUNGS[4]) < 1e-9 and r["seed"] == 301}), 1)
            self.assertEqual(max(state["starts"].values()), 1)
            done = json.loads((out / "RUN_DONE.json").read_text())
            self.assertEqual((done["cells_cut"], [b["status"] for b in done["boots"]]), ([], ["done"] * 5))
            boot = json.loads(next((out / "boots").glob("*/boot.json")).read_text())
            self.assertEqual(boot["pdmux_env"].get("PDMUX_R2_POLICY"), "fixed")
            self.assertNotIn("PDMUX_STICKY_PARTITION", boot["pdmux_env"])
            self.assertFalse([k for k in boot["pdmux_env"] if k in ("PDMUX_PHASE_EVENTS", "PDMUX_TELEMETRY_PATH")])
            with self.assertRaises(RuntimeError):
                CR.run_job(C.make_plan(), out, Srv, replay, W1_POOL)             # no --resume
            before = {p.name: p.stat().st_mtime_ns for p in (out / "runs").glob("*.json")}
            CR.run_job(C.make_plan(), out, Srv, replay, W1_POOL, resume=True)
            self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in (out / "runs").glob("*.json")})
            if PRED.exists():
                a = CA.analyze(out, PRED)
                self.assertEqual({d["label"] for d in a["per_D"].values()}, {"NO_FAIL"})

    def test_a_cut_cell_is_failed_and_the_boot_restarts(self):
        with tempfile.TemporaryDirectory() as td:
            plan = C.make_plan()
            target = plan["boots"][1]["runs"][2]["run_id"]
            Srv, replay, state = self._fakes(slow_cell=target)
            out = Path(td) / "raw"
            res = CR.run_job(plan, out, Srv, replay, W1_POOL)
            self.assertEqual(CR.exit_code(res), 0)
            self.assertEqual(len(CA.load_runs(out)), 132)
            rec = json.loads((out / "runs" / f"{target}.json").read_text())
            self.assertTrue(all(q["error"] == "CELL_WALL_TIMEOUT" for q in rec["segments"][0]["requests"]))
            self.assertEqual(CA.rung_row([rec])["attainment"], 0.0)
            done = json.loads((out / "RUN_DONE.json").read_text())
            self.assertEqual(done["cells_cut"], [target])
            self.assertEqual(done["boots"][1]["attempts"], ["CELL_CUT_RESTART", "done"])
            self.assertEqual(state["starts"][plan["boots"][1]["boot_id"]], 2)

    def test_a_dead_server_leaves_no_record_and_the_boot_restarts(self):
        with tempfile.TemporaryDirectory() as td:
            plan = C.make_plan()
            b = plan["boots"][2]
            target = b["runs"][3]["run_id"]
            Srv, replay, state = self._fakes(die_at=target)
            out = Path(td) / "raw"
            res = CR.run_job(plan, out, Srv, replay, W1_POOL)
            self.assertEqual(CR.exit_code(res), 0)
            runs = CA.load_runs(out)
            self.assertEqual(len(runs), 132)
            self.assertFalse([r["run_id"] for r in runs if CA.cell_invalid(r)])       # no errored cell was recorded as data
            done = json.loads((out / "RUN_DONE.json").read_text())
            self.assertEqual(done["boots"][2]["attempts"], ["SERVER_GONE_RESTART", "done"])
            self.assertEqual([d["segment"].split("/")[0] for d in done["cells_server_gone"]], [target])
            self.assertTrue(list((out / "segments" / target).glob("*.poisoned0.jsonl")))
            self.assertTrue((out / "boots" / f"{b['boot_id']}.attempt0" / "server.log").exists())   # audit M2
            self.assertTrue((out / "boots" / b["boot_id"] / "DONE.json").exists())
            self.assertEqual(state["starts"][b["boot_id"]], 2)

    def test_a_server_that_dies_twice_is_incomplete_rc17(self):
        with tempfile.TemporaryDirectory() as td:
            plan = C.make_plan()
            target = plan["boots"][0]["runs"][5]["run_id"]
            Srv, replay, state = self._fakes(die_at=target, die_always=True)
            out = Path(td) / "raw"
            res = CR.run_job(plan, out, Srv, replay, W1_POOL)
            self.assertEqual(CR.exit_code(res), 17)
            self.assertIn(target, res[0]["missing"])
            self.assertFalse((out / "runs" / f"{target}.json").exists())

    def test_a_boot_that_never_starts_is_incomplete_rc17(self):
        with tempfile.TemporaryDirectory() as td:
            plan = C.make_plan()
            Srv, replay, state = self._fakes(dead_boot=plan["boots"][0]["boot_id"])
            res = CR.run_job(plan, Path(td) / "raw", Srv, replay, W1_POOL)
            self.assertEqual(CR.exit_code(res), 17)
            self.assertEqual(res[0]["status"], "INCOMPLETE")
            self.assertEqual(state["starts"][plan["boots"][0]["boot_id"]], C.BOOT_ATTEMPTS)
            self.assertEqual([b["status"] for b in res[1:]], ["done"] * 4)

    def test_w1_pool_sha_is_checked_before_any_server(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "w1.json"
            f.write_text(json.dumps(W1_POOL))
            os.environ.pop("PDMUX_HOLDOUT_TEST_MODE", None)
            self.assertEqual(CR.main(["run", "--out", str(Path(td) / "raw"), "--w1-lengths", str(f)]), 13)
            self.assertFalse((Path(td) / "raw").exists())


class DigestTests(unittest.TestCase):
    def test_make_check_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "d.json"
            d = CD.make()
            f.write_text(json.dumps(d))
            self.assertEqual(CD.check(f), 0)
            k = next(x for x in d["files"] if x.endswith("ch_spec.py"))
            d["files"][k] = "0" * 64
            f.write_text(json.dumps(d))
            self.assertEqual(CD.check(f), 13)
            self.assertEqual(CD.check(Path(td) / "absent.json"), 13)
        self.assertTrue(any(x.endswith("policy_harness/HARNESS_DIGEST.txt") for x in CD.make()["files"]))


class VesslLayoutTests(unittest.TestCase):
    """results/ is a symlink into the run volume in the Job; scripts/ and benchmarks/ exist only in the checkout."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ch_layout_"))
        eng, run = cls.tmp / "checkout" / "workspace" / "engine-port", cls.tmp / "run" / "results"
        eng.mkdir(parents=True)
        for d in (x for x in ENG.iterdir() if x.is_dir() and x.name not in ("results", "tests") and not x.name.startswith(".")):
            os.symlink(d, eng / d.name)
        for sub in ("costmodel_holdout", "cap_char/policy_harness", "cap_char/costterms_harness"):
            for src in (ENG / "results" / sub).iterdir():
                if src.is_file():
                    dst = run / sub / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        os.symlink(run, eng / "results")
        cls.ch = eng / "results" / "costmodel_holdout"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _job(self, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith("PDMUX_")}
        e.update(PDMUX_DATA=str(self.tmp / "data"), PDMUX_JOB_NAME="layout-test", **env)
        return subprocess.run(["/usr/bin/bash", str(self.ch / "ch_job.sh")], capture_output=True, text=True, timeout=300, env=e)

    def test_entry_scripts_import_through_the_symlink(self):
        for args in (["ch_runner.py", "plan"], ["ch_digest.py", "make"], ["ch_analyze.py", "--help"], ["ch_spec.py"]):
            with self.subTest(entry=args[0]):
                r = subprocess.run([sys.executable, str(self.ch / args[0]), *args[1:]], capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stderr[-600:])

    def test_the_layout_is_a_real_reproduction(self):
        probe = self.ch / "_probe_layout.py"
        # a script that reaches the cost-term spec through the symlink-RESOLVED path finds no scripts/ next to results/
        probe.write_text("import importlib.util, os\n"
                         "d = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'cap_char', 'costterms_harness')\n"
                         "spec = importlib.util.spec_from_file_location('ct_spec', os.path.join(d, 'ct_spec.py'))\n"
                         "m = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(m)\n")
        r = subprocess.run([sys.executable, str(probe)], capture_output=True, text=True, timeout=120)
        probe.unlink()
        self.assertNotEqual(r.returncode, 0)                                      # the symlink-resolved path has no scripts/
        self.assertIn("ModuleNotFoundError", r.stderr)

    def test_job_script_runs_to_the_runner_in_the_layout(self):
        r = self._job(PDMUX_HOLDOUT_TEST_MODE="1", PDMUX_HOLDOUT_TEST_SKIP_RUN="1")
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        summ = self.ch.parent / "costmodel_holdout_runs" / "layout-test" / "plan_summary.json"
        self.assertEqual(json.loads(summ.read_text())["cells"], 132)

    def test_job_script_refuses_unsealed_and_missing_digest(self):
        self.assertEqual(self._job().returncode, 16)
        r = self._job(PDMUX_HOLDOUT_SEALED="1")                                   # no HARNESS_DIGEST.txt in the copy -> rc 13
        if not (self.ch / "HARNESS_DIGEST.txt").exists():
            self.assertEqual(r.returncode, 13, r.stderr[-400:])
        self.assertEqual(self._job(PDMUX_HOLDOUT_SEALED="1", PDMUX_HOLDOUT_TEST_MODE="1").returncode, 16)
        r = self._job(PDMUX_HOLDOUT_SEALED="1", PDMUX_HOLDOUT_RESUME="1")           # audit M13
        self.assertEqual(r.returncode, 16)
        self.assertIn("RESUME", r.stderr)


if __name__ == "__main__":
    unittest.main()
