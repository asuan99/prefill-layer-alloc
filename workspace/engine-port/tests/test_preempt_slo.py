"""CPU tests of the PREREG_SLO modules: thresholds, prior-style policies (with reverted variants that must fail), selection and reading rules."""
import ast
import itertools
import json
import os
import random
import sys
import unittest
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
            m, a, lo = (lambda L, f=f: S.threshold(f"{f}_k{k}", L) for f in S.FORMS)
            self.assertAlmostEqual(m(p50), a(p50), places=9)
            for L in range(200, 126000, 611):
                self.assertEqual(lo(L), m(L) if L <= p50 else a(L))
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
    def test_formula_reading(self):
        P, Z, z, N, none = ("+", 0.05), ("0", 0.04), ("0", 0.02), ("-", -0.01), ("none", None)
        r = SG.read_formula
        self.assertEqual(r([P] * 3, [P] * 3), "kept")
        self.assertEqual(r([P] * 3, [P, N, P]), "kept_but_not_long_only")
        self.assertEqual(r([P, z, P], [P] * 3), "lost_not_attributed")
        self.assertEqual(r([P, z, P], [P, N, P]), "depends_on_length_proportional_room")
        self.assertEqual(r([N, P, P], [P, z, P]), "depends_on_length_proportional_room")
        self.assertEqual(r([Z, P, P], [P, Z, P]), "lost_cause_unresolved")
        self.assertEqual(r([none, P, P], [none, P, P]), "lost_cause_unresolved")

    def test_prior_reading(self):
        self.assertEqual(SG.read_prior("+++", "+0+"), {"higher_than_prior_all_k": True, "not_distinguished_from_muxwise_k": [5], "lower_than_prior_k": []})
        self.assertEqual(SG.read_prior("+0-", "+++")["lower_than_prior_k"], [10])

    def test_select_prior_uses_best_and_simple_on_tie(self):
        s = {SG.key(x): {"ttft": {"attain": 0.5}} for x in [SG.F0] + SG.B_SPECS + SG.X_SPECS}
        self.assertEqual(SG.select_prior(s)[1], "F0")
        s[SG.key(SG.X_SPECS[1])]["ttft"]["attain"] = 0.6
        d, best = SG.select_prior(s)
        self.assertEqual((best, d["X"]), ("X", SG.key(SG.X_SPECS[1])))

    def test_interval_levels_share_draws(self):
        rng = random.Random(3)
        a = {w: {"n": 200, "ok_ttft": rng.randint(150, 180)} for w in S.EVAL}
        b = {w: {"n": 200, "ok_ttft": rng.randint(140, 170)} for w in S.EVAL}
        x, y, z = SG.boot_ci(a, b, "ok_ttft", S.EVAL), SG.boot_ci(a, b, "ok_ttft", S.EVAL, level=95.0000001), SG.boot_ci(a, b, "ok_ttft", S.EVAL, level=98.3)
        for u, v in zip(x, y):
            self.assertAlmostEqual(u, v, places=6)
        self.assertTrue(z[0] <= x[0] and z[1] >= x[1])
        self.assertEqual([SG.sign(c) for c in ([0.1, 0.2], [-0.2, -0.1], [-0.1, 0.1], [0.0, 0.1])], ["+", "-", "0", "0"])


if __name__ == "__main__":
    unittest.main()
