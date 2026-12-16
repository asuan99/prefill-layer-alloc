"""CPU tests of the PREREG_SLO modules: thresholds, prior-style policies (with reverted variants that must fail), selection and reading rules."""
import ast
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
D = HERE.parent / "results" / "preempt_sim_slo"
sys.path.insert(0, str(D))
import slo_gate as SG  # noqa: E402
import slo_run as S  # noqa: E402
from slo_run import E, M, PX, R, V  # noqa: E402

B1 = 1e-4                                                      # 10k tokens = 1 s
CO = {"prefill": {"b1_s_per_tok": B1, "b2_s_per_tok2": 0.0, "c0_s": 0.0}, "decode": {"a0_s": 0.01, "a1_s_per_req": 0.0, "a2_s_per_tok": 0.0}}


def view(i, arr, L, dl, pre=0, state="waiting", first=None):
    return V.RequestView(request_id=i, arrival_s=arr, input_len=L, prefilled=pre, generated=0, max_tokens=2000, state=state, ttft_deadline_s=dl, first_token_s=first)


def bullet_keeps_fifo_when_harmful(cls):
    p = cls(B1, 0.0, 0.07)
    v = [view("long", 0.0, 50000, 5.5), view("s1", 0.1, 10000, 99.0), view("s2", 0.2, 10000, 99.0)]       # shortest first would make "long" finish at 7 s
    return p.order(v, 0.0) == ["long", "s1", "s2"]


def mux_one_paused(cls):
    p = cls(B1, 0.0, 0.07)
    return not p.preempt_prefill(view("a", 0.0, 100000, 99.0, 8192, "prefilling"), [view("parked", 0.0, 90000, 99.0, 8192, "paused_p"), view("j", 1.0, 1000, 2.0)], 1.0)


def mux_no_recursion(cls):
    p = cls(B1, 0.0, 0.07)
    assert p.preempt_prefill(view("i", 0.0, 100000, 99.0, 8192, "prefilling"), [view("j", 1.0, 30000, 6.0)], 1.0)
    # j is now the in-progress request; the paused list is hidden to isolate the second rule
    return not p.preempt_prefill(view("j", 1.0, 30000, 60.0, 8192, "prefilling"), [view("k", 1.5, 1000, 2.5)], 1.5)


class NoFallback(PX.BulletForm):
    def meets(self, order, now):
        return set()


class ManyPaused(PX.MuxWiseForm):
    def preempt_prefill(self, chunked, cands, now):
        return super().preempt_prefill(chunked, [v for v in cands if v.state != "paused_p"], now)


class Recursive(PX.MuxWiseForm):
    def preempt_prefill(self, chunked, cands, now):
        self.preemptor = None
        return super().preempt_prefill(chunked, cands, now)


class TestThreshold(unittest.TestCase):
    def test_formulas(self):
        p50 = json.loads((D / "out_2026-12-16" / "S3_coords.json").read_text())["L_p50"]
        for k in S.KS:
            m, a, lo, so = (lambda L, f=f: S.threshold(f"{f}_k{k}", L) for f in S.FORMS)
            self.assertAlmostEqual(m(p50), a(p50), places=9)
            for L in range(200, 126000, 611):
                self.assertEqual(lo(L), m(L) if L <= p50 else a(L))
                self.assertEqual(so(L), a(L) if L <= p50 else m(L))
                self.assertGreaterEqual(min(m(L), a(L), lo(L)), 0.5)
                self.assertEqual(m(L), M.ttft_deadline(L, k, R.floor_fn(), 0.5))


class TestPolicies(unittest.TestCase):
    def test_blind_to_output_length(self):
        t = ast.parse((D / "ps_policy_slo.py").read_text())
        mods = {a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(t) if isinstance(n, ast.ImportFrom)}
        self.assertEqual(mods, {"__future__", "ps_policy"})
        self.assertFalse({n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)} & {"output_len", "max_new", "max_tokens"})

    def test_bullet(self):
        p = PX.BulletForm(B1, 0.0, 0.07)
        self.assertEqual(p.order([view("long", 0.0, 50000, 99.0), view("s", 0.1, 10000, 99.0)], 0.0), ["s", "long"])
        self.assertTrue(bullet_keeps_fifo_when_harmful(PX.BulletForm))
        self.assertFalse(bullet_keeps_fifo_when_harmful(NoFallback))
        self.assertFalse(p.preempts_prefill)

    def test_bullet_counts_latency_outside_the_loop(self):
        p = PX.BulletForm(B1, 0.0, 0.07)
        v = [view("a", 0.0, 10000, 1.005)]
        self.assertEqual(p.meets(v, 0.0), {"a"})
        p.c0 = 0.01
        self.assertEqual(p.meets(v, 0.0), set())

    def test_mux_trigger(self):
        i = view("i", 0.0, 100000, 50.0, 10000, "prefilling")                                               # 9 s left
        go = lambda j, vic=i, now=1.0: PX.MuxWiseForm(B1, 0.0, 0.07).preempt_prefill(vic, [j], now)  # noqa: E731
        self.assertTrue(go(view("j", 1.0, 10000, 5.0)))
        self.assertFalse(go(view("j", 1.0, 10000, 40.0)))                                                   # j can wait
        self.assertFalse(go(view("j", 1.0, 10000, 1.5)))                                                    # j cannot be saved
        self.assertFalse(go(view("j", 1.0, 10000, 5.0), view("i", 0.0, 100000, 10.5, 10000, "prefilling")))  # victim slack 0.5 s < 1 s

    def test_mux_limits_and_reverted_variants(self):
        self.assertTrue(mux_one_paused(PX.MuxWiseForm))
        self.assertFalse(mux_one_paused(ManyPaused))
        self.assertTrue(mux_no_recursion(PX.MuxWiseForm))
        self.assertFalse(mux_no_recursion(Recursive))

    def test_mux_order(self):
        w, j = view("w", 0.5, 10000, 99.0), view("j", 1.0, 10000, 5.0)
        for cls in (PX.MuxWiseForm, PX.MuxWiseQueue):
            p = cls(B1, 0.0, 0.07)
            self.assertTrue(p.preempt_prefill(view("i", 0.0, 100000, 50.0, 10000, "prefilling"), [w, j], 1.0))
            self.assertEqual(p.order([w, j, view("i", 0.0, 100000, 50.0, 10000, "paused_p")], 1.0)[0], "j")
        p = PX.MuxWiseForm(B1, 0.0, 0.07)
        p.preempt_prefill(view("i", 0.9, 100000, 50.0, 10000, "prefilling"), [w, j], 1.0)
        self.assertEqual(p.order([w, j, view("i", 0.9, 100000, 50.0, 10000, "paused_p")], 1.0), ["j", "i", "w"])

    def test_stronger_mux_queues(self):
        a, b, c = view("a", 0.0, 30000, 1.0), view("b", 0.1, 20000, 50.0), view("c", 0.2, 10000, 50.0)           # a is already late
        got = {n: S.make_policy({"arm": n, "mixed": False}, 0.07).order([c, b, a], 1.0) for n in ("X", "XT", "XS")}
        self.assertEqual(got, {"X": ["a", "b", "c"], "XT": ["b", "c", "a"], "XS": ["c", "b", "a"]})

    def test_engine_run(self):
        rng = random.Random(1)
        rows, t = [], 0.0
        for n in range(150):
            t += rng.expovariate(0.8)
            rows.append((f"r{n}", t, rng.choice([800, 3000, 9000, 40000]), rng.randint(5, 60)))
        seen = {}
        for cls, mixed in itertools.product((PX.BulletForm, PX.MuxWiseForm, PX.MuxWiseQueue), (False, True)):
            rq = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
            for r in rq:
                r.deadline_s = r.send_s + max(0.5, 5 * B1 * r.input_len)
            e = S.Engine(CO, policy=cls(B1, 0.0, 0.07, mixed), mixed=mixed, view_fn=V.make_view_factory(2000, 0.0))
            e.run(rq)
            self.assertTrue(all(len(q["tok_t"]) == r.output_len for q, r in zip(e.outcomes(rq), rq)))
            seen[cls, mixed] = (e.stats["pause_p"], e.max_parked_seen)
        for m in (False, True):
            self.assertEqual(seen[PX.BulletForm, m], (0, 0))
            for c in (PX.MuxWiseForm, PX.MuxWiseQueue):
                self.assertGreater(seen[c, m][0], 0)
                self.assertEqual(seen[c, m][1], 1)


class TestRules(unittest.TestCase):
    def test_reading_per_k(self):
        c = lambda s, n=0.8, d=0.01: {"sign": s, "n_star": n, "drop": d}  # noqa: E731
        r = SG.read_k
        self.assertEqual(r(c("+"), c("-")), "kept")
        self.assertEqual(r(c("none", d=None), c("none", d=None)), "no_candidate")
        self.assertEqual(r(c("0", 0.93), c("0")), "little_room")
        self.assertEqual(r(c("-", 0.93), c("-", 0.93)), "depends_on_length_proportional_room")
        self.assertEqual(r(c("0"), c("+")), "lost_but_kept_when_only_long_tightened")
        self.assertEqual(r(c("0"), c("0")), "depends_on_length_proportional_room")
        self.assertEqual(r(c("0"), c("0", d=-0.01)), "lost_cause_unresolved")                            # the gain did not shrink measurably
        self.assertEqual(r(c("0", d=0.0), c("0")), "lost_cause_unresolved")
        self.assertEqual(r(c("0"), c("none", d=None)), "lost_cause_unresolved")
        self.assertEqual(r(c("0"), c("0", 0.95)), "lost_cause_unresolved")
        f = SG.read_formula([c("0"), c("+"), c("+")], [c("+"), c("+"), c("0")])                           # failures at different k are never merged (audit r1 B2)
        self.assertNotIn("depends_on_length_proportional_room", f["per_k"].values())
        self.assertEqual((f["kept_all_k"], f["long_only_not_plus_k"]), (False, [10]))

    def test_reading_prior(self):
        a = {x: "+++" for x in SG.PRIOR}
        self.assertTrue(SG.read_prior(a)["higher_than_every_prior_arm_all_k"])
        for bad, field in (("+0+", "not_distinguished"), ("-++", "lower")):                              # audit r1 B1: never "higher" together with an exception
            for x in SG.PRIOR:
                q = SG.read_prior(dict(a, **{x: bad}))
                self.assertFalse(q["higher_than_every_prior_arm_all_k"])
                self.assertEqual(q[field], {x: [5 if "0" in bad else 3]})

    def test_select_prior_uses_best_and_simple_on_tie(self):
        s = {SG.key(x): {"ttft": {"attain": 0.5}} for x in [SG.F0] + SG.PRIOR_SPECS}
        self.assertEqual(SG.select_prior(s)[1], "F0")
        want = {"arm": "XS", "mixed": True}
        s[SG.key(want)]["ttft"]["attain"] = 0.6
        d, best = SG.select_prior(s)
        self.assertEqual((best, d["XS"], set(d)), ("XS", SG.key(want), set(SG.PRIOR)))

    def test_interval_levels_share_draws(self):
        rng = random.Random(3)
        a = {w: {"n": 200, "ok_ttft": rng.randint(150, 180)} for w in S.EVAL}
        b = {w: {"n": 200, "ok_ttft": rng.randint(140, 170)} for w in S.EVAL}
        x, y, z = SG.boot_ci(a, b, "ok_ttft", S.EVAL), SG.boot_ci(a, b, "ok_ttft", S.EVAL, level=95.0000001), SG.boot_ci(a, b, "ok_ttft", S.EVAL, level=98.3)
        for u, v in zip(x, y):
            self.assertAlmostEqual(u, v, places=6)
        self.assertTrue(z[0] <= x[0] and z[1] >= x[1])
        self.assertEqual([SG.sign(c) for c in ([0.1, 0.2], [-0.2, -0.1], [-0.1, 0.1], [0.0, 0.1])], ["+", "-", "0", "0"])


def res(n_ok, n=100):
    q = {c: n // 4 for c in M.CLASS_NAMES}
    ok = {c: n_ok // 4 for c in M.CLASS_NAMES}
    z = {c: 0 for c in M.CLASS_NAMES}
    return {"n": n, "class_n": q, "ok": n_ok, "class_ok": ok, "ok_ttft": n_ok, "class_ok_ttft": ok, "ok_dec": 40, "class_ok_dec": {c: 10 for c in M.CLASS_NAMES}, "ok_itl": n_ok,
            "ttft_vals": [1.0] * n, "disp": {}, "paused_req_class": z, "dwell": [], "checks": z, "holds": z, "max_parked": 0}


class TestWiring(unittest.TestCase):
    """The multiplicative acceptance run cannot see an error in the other two formulas, so deadlines, scores and comparisons are checked here (audit r1 M2)."""

    def test_deadline_and_score_use_the_formula(self):
        rows = tuple((f"r{i}", 0.4 * i, L, 8) for i, L in enumerate([900, 30000, 2000, 50000, 9000, 1200, 21000, 700] * 4))
        for cond in S.CONDS:
            got = {}

            def run(self, reqs, _f=S.E.Engine.run):
                got.update({r.request_id: r.deadline_s - r.send_s for r in reqs})
                return _f(self, reqs)
            with mock.patch.object(S.R, "window", lambda *a: rows), mock.patch.object(S.E.Engine, "run", run):
                r = S.simulate({"arm": "X", "mixed": False}, cond, 1)
            form, k = cond.rsplit("_k", 1)
            f = {L: R.floor_fn()(L) for _, _, L, _ in rows}
            s = (int(k) - 1) * R.floor_fn()(7033)
            T = {"mult": lambda L: int(k) * f[L], "add": lambda L: f[L] + s, "long_only": lambda L: min(int(k) * f[L], f[L] + s), "short_only": lambda L: max(int(k) * f[L], f[L] + s)}[form]
            for i, _, L, _ in rows:
                self.assertAlmostEqual(got[i], max(0.5, T(L)), places=9)
            self.assertEqual(r["ok_ttft"], sum(t <= max(0.5, T(L)) for t, (_, _, L, _) in zip(r["ttft_vals"], rows)))

    def test_evaluate_pairs(self):
        ok = {"F0": 20, "N6": 40, "Pd": 80, "N3": 32, "Pb": 72, "B": 52, "X": 60, "XT": 56, "XS": 68, "XQ": 64}
        sp = lambda a: json.dumps({"arm": a})  # noqa: E731
        tuned = {"N_star": sp("N6"), "P_star": sp("Pd"), "components": {"N3": sp("N3"), "Pb": sp("Pb")}, "prior": {"F0": SG.key(SG.F0), **{a: sp(a) for a in SG.PRIOR[1:]}}, "prior_best": "X", "chunk": {"c1024": {"arms": {"P*": sp("Pb"), "X": sp("X"), **{a: sp("B") for a in ("F0", "B", "XT", "XS")}}}},
                 "XQ": sp("XQ"), "k1": {"F0": sp("F0"), "N6": sp("N6"), "P*": sp("Pb")}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(SG, "OUT", Path(d)), mock.patch.object(SG, "digest", lambda: {"digest": "x"}), \
                mock.patch.object(SG.S, "run_many", lambda specs, c, w, mode="full": {SG.key(s): {x: res(ok[s["arm"]]) for x in w} for s in specs}):
            (Path(d) / "TUNED_SLO_add_k5.json").write_text(json.dumps(tuned))
            e = SG.evaluate("add_k5")
            want = {"P*-N*": 40, "P*-prior_best": 20, "P*-eval_best": 12, "P*-XT": 24, "P*-XS": 12, "F0-N*": -20, "XT-N*": 16, "XS-N*": 28, "P*-X": 20, "P*-XQ": 16, "P*-B": 28, "P*-F0": 60, "P*-Pb": 8, "Pb-N*": 32, "X-N*": 20, "B-N*": 12}
            self.assertEqual({n: round(100 * v["d_ttft"]) for n, v in e["cmp"].items()}, want)
            self.assertEqual({n: round(100 * v["d_ttft"]) for n, v in e["cmp_k1"].items()}, {"P*-N6": 32, "P*-X": 12})
            ch = {n: round(100 * v["d_ttft"]) for n, v in e["cmp_chunk"]["c1024"].items()}
            self.assertEqual((ch["P*-X"], ch["P*-B"], ch["X(this chunk)-P*(8192)"]), (12, 20, -20))
            self.assertEqual(e["ok_ttft"]["Pb"]["0"], [72, 100])
            with self.assertRaises(FileExistsError):                                                   # one run only, also after a deleted result file
                (Path(d) / "EVAL_SLO_add_k5.json").unlink()
                SG.evaluate("add_k5")

    def test_readout_reads_the_right_cells(self):
        def ev(form, k):
            ok = {"N*": 60, "P*": 80, "Pb": 76}
            if form in ("add", "long_only") and k == 3:
                ok["P*"] = ok["Pb"] = 60                                                               # both fail at the same k, gain clearly smaller than multiplicative
            if form == "add" and k == 10:
                ok["Pb"] = 60
            pw = {a: {w: res(n) for w in S.EVAL} for a, n in ok.items()}
            cmp = {f"{a}-N*": SG.compare(pw[a], pw["N*"], S.EVAL) for a in ("P*", "Pb")}
            cmp |= {f"P*-{a}": dict(cmp["P*-N*"], sign="0" if (a, k, form) == ("XT", 5, "mult") else "+") for a in SG.PRIOR}
            return {"digest": "x", "degenerate": False, "summary": {a: SG.describe({w: dict(r, disp={"pause_p": 3, "pause_p_for_decode": 1}) for w, r in v.items()}) for a, v in pw.items()},
                    "cmp": cmp, "cmp_k1": {"P*-N6": cmp["P*-N*"]}, "ok_ttft": {a: {str(w): [r["ok_ttft"], r["n"]] for w, r in v.items()} for a, v in pw.items()}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(SG, "OUT", Path(d)), mock.patch.object(SG, "digest", lambda: {"digest": "x"}), mock.patch.object(SG.G, "N_BOOT", 200):
            for f in S.FORMS:
                for k in S.KS:
                    (Path(d) / f"EVAL_SLO_{f}_k{k}.json").write_text(json.dumps(ev(f, k)))
            o = SG.readout()
            self.assertEqual(o["formula"]["P*"]["per_k"], {"3": "depends_on_length_proportional_room", "5": "kept", "10": "kept"})
            self.assertEqual(o["formula"]["Pb"]["per_k"], {"3": "depends_on_length_proportional_room", "5": "kept", "10": "lost_but_kept_when_only_long_tightened"})
            self.assertEqual((o["prior"]["higher_than_every_prior_arm_all_k"], o["prior"]["not_distinguished"]), (False, {"XT": [5]}))
            self.assertAlmostEqual(o["cells"]["add"]["P*"][0]["drop"], 0.20)
            e = ev("add", 3)
            (Path(d) / "EVAL_SLO_add_k3.json").write_text(json.dumps(dict(e, digest="y")))
            with self.assertRaises(SystemExit):
                SG.readout()

    def test_chunk_mode_changes_the_engine_and_is_reset(self):
        n = {}
        for m in ("full", "c1024", "full"):
            with mock.patch.object(S.E.Engine, "outcomes", autospec=True, side_effect=S.E.Engine.outcomes) as o:
                S.simulate({"arm": "X", "mixed": False}, "mult_k5", 1, m)
                n.setdefault(m, []).append(o.call_args[0][0].stats["prefill_iters"])
        self.assertEqual(n["full"][0], n["full"][1])
        self.assertGreater(n["c1024"][0], 3 * n["full"][0])

    def test_chunk_mode_reaches_every_run(self):
        self.assertEqual(S.CHUNKS, {"full": 8192, "k1": 8192, "c2048": 2048, "c1024": 1024})
        calls = []

        def run(specs, c, w, mode="full"):
            calls.append((mode, tuple(sorted({s["arm"] for s in specs}))))
            return {SG.key(s): {x: res(40) for x in w} for s in specs}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(SG, "OUT", Path(d)), mock.patch.object(SG, "digest", lambda: {"digest": "x"}), \
                mock.patch.object(SG, "check_sealed", lambda *a: None), mock.patch.object(SG.S, "run_many", run):
            SG.tune("mult_k5")
            tuned = [m for m, a in calls if "Pd" in a]
            self.assertEqual(tuned, ["k1", "c2048", "c1024"])
            self.assertEqual([m for m, a in calls if "XT" in a], ["full", "c2048", "c1024"])
            calls.clear()
            SG.evaluate("mult_k5")
            self.assertEqual([m for m, a in calls], ["full", "k1", "c2048", "c1024"])

    def test_sealed_mismatch_stops(self):
        ref = json.loads((SG.SIM / "out_2026-12-14" / "EVAL_main.json").read_text())["summary"]
        SG.check_sealed("mult_k5", ref)
        bad = json.loads(json.dumps(ref))
        bad["P*"]["ttft"]["attain"] += 1e-6
        with self.assertRaises(SystemExit):
            SG.check_sealed("mult_k5", bad)

    def test_guard(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=d, check=True, capture_output=True)  # noqa: E731
            git("init")
            cur = {"digest": "abc"}
            with mock.patch.multiple(SG, HERE=d, OUT=d, SEAL=d / "SEAL", DIG=d / "DIG", digest=lambda: dict(cur)):
                self.assertEqual(SG.guard("tune", "add_k3"), "no committed seal")
                (d / "SEAL").write_text("digest: abc\n")
                (d / "DIG").write_text(json.dumps(cur))
                self.assertEqual(SG.guard("tune", "add_k3"), "no committed seal")
                git("add", "-A")
                git("commit", "-m", "s")
                self.assertIsNone(SG.guard("tune", "add_k3"))
                self.assertIn("TUNED_SLO_mult_k3", SG.guard("eval", "mult_k3"))
                for c in S.CONDS:
                    (d / f"TUNED_SLO_{c}.json").write_text(json.dumps({"digest": "abc"}))
                self.assertIn("uncommitted", SG.guard("eval", "mult_k3"))
                git("add", "-A")
                git("commit", "-m", "t")
                self.assertIsNone(SG.guard("eval", "mult_k3"))
                self.assertEqual(SG.guard("tune", "add_k3"), "already tuned")
                (d / "EVAL_SLO_mult_k3.started").write_text("abc")
                self.assertEqual(SG.guard("eval", "mult_k3"), "evaluation already run once")
                cur["digest"] = "changed"                                                              # changed code: digest file differs
                self.assertEqual(SG.guard("eval", "add_k3"), "digest differs from the seal")
                (d / "DIG").write_text(json.dumps(cur))                                                # regenerated and committed digest file: the seal note still refuses
                git("add", "-A")
                git("commit", "-m", "x")
                self.assertIn("seal note", SG.guard("eval", "add_k3"))

    def test_counts_match_engine_pauses(self):
        spec = {"arm": "Pd", "mixed": False, "tau": 0.0, "theta_g": 0.1, "theta_p": 4.0}
        for c in ("mult_k5", "add_k5"):
            for sp in (spec, {"arm": "X", "mixed": False}):
                r = S.simulate(sp, c, 1)
                self.assertEqual(sum(r["holds"].values()), r["disp"]["pause_p"] - r["disp"]["pause_p_for_decode"])
                self.assertGreater(sum(r["checks"].values()), sum(r["holds"].values()))


if __name__ == "__main__":
    unittest.main()
