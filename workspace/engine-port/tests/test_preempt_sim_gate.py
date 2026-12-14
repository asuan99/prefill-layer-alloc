"""CPU tests for the preempt_sim judged rule, selection and the audit r1 engine regressions (M3, M4, M5, M9, B1)."""
import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent / "results" / "preempt_sim"))
import ps_engine as E  # noqa: E402
import ps_gate as G  # noqa: E402
import ps_policy as P  # noqa: E402
import ps_views as V  # noqa: E402

CO = {"prefill": {"b1_s_per_tok": 1e-4, "b2_s_per_tok2": 0.0, "c0_s": 0.0}, "decode": {"a0_s": 0.01, "a1_s_per_req": 0.0, "a2_s_per_tok": 0.0}}
CL = ("S", "M", "L", "XL")


def win(n, ok_ttft, ok_dec, cls_n=None):
    cls_n = cls_n or {"S": n // 4, "M": n // 4, "L": n // 4, "XL": n - 3 * (n // 4)}
    f_t, f_d = ok_ttft / n, ok_dec / n
    return {"n": n, "ok": 0, "ok_ttft": ok_ttft, "ok_dec": ok_dec, "class_n": cls_n,
            "class_ok": {c: 0 for c in CL}, "class_ok_ttft": {c: round(f_t * cls_n[c]) for c in CL}, "class_ok_dec": {c: round(f_d * cls_n[c]) for c in CL},
            "disp": {}}


WINS = list(range(0, 32, 2))


class TestJudge(unittest.TestCase):
    def mk(self, d_tt, d_dec, jitter=True):
        a, b = {}, {}
        for i, w in enumerate(WINS):
            base = 600 + (20 * (i % 3) if jitter else 0)
            b[w] = win(1000, base, 400)
            a[w] = win(1000, base + round(1000 * d_tt), 400 + round(1000 * d_dec))
        return a, b

    def test_ci_contains_delta_and_pass(self):
        a, b = self.mk(0.08, 0.0)
        j = G.judge(a, b, WINS)
        self.assertAlmostEqual(j["delta_ttft"], 0.08, places=6)
        self.assertLessEqual(j["ci_ttft"][0], 0.08 + 1e-9)
        self.assertGreaterEqual(j["ci_ttft"][1], 0.08 - 1e-9)
        self.assertEqual(j["label_gate"], "통과")

    def test_zero_delta_no_gain(self):
        a, b = self.mk(0.0, 0.0)
        self.assertEqual(G.judge(a, b, WINS)["label_gate"], "불통과-이득 없음")

    def test_small_delta_below_threshold(self):
        a, b = self.mk(0.02, 0.0)
        self.assertEqual(G.judge(a, b, WINS)["label_gate"], "불통과-이득 없음")

    def test_guardrail(self):
        a, b = self.mk(0.08, -0.05)
        self.assertEqual(G.judge(a, b, WINS)["label_gate"], "불통과-가드레일")

    def test_class_loss_and_eligibility(self):
        a, b = self.mk(0.08, 0.0)
        for w in WINS:                                    # XL loses 40 %p; XL pooled n = 16 * 250 = 4000 >= 200 -> eligible
            a[w]["class_ok_ttft"]["XL"] = max(0, b[w]["class_ok_ttft"]["XL"] - 100)
        self.assertEqual(G.judge(a, b, WINS)["label_gate"], "불통과-등급 손실")
        a2, b2 = {}, {}
        for i, w in enumerate(WINS):                      # XL class tiny (n 10 per window -> 160 < 200): not judged
            cn = {"S": 330, "M": 330, "L": 330, "XL": 10}
            b2[w] = win(1000, 600 + 20 * (i % 3), 400, cn)
            a2[w] = win(1000, 680 + 20 * (i % 3), 400, cn)
            a2[w]["class_ok_ttft"]["XL"] = 0
        j = G.judge(a2, b2, WINS)
        self.assertFalse(j["class"]["XL"]["eligible"])
        self.assertEqual(j["label_gate"], "통과")


class TestSelection(unittest.TestCase):
    def summ(self, ttft, dec, acts=None):
        return {"ttft": {"attain": ttft}, "dec": {"attain": dec}, "joint": {}, "acts": acts or {}}

    def test_tie_prefers_simpler_arm_and_inactive_pc_excluded(self):
        k = lambda d: json.dumps(d, sort_keys=True)  # noqa: E731
        s = {k({"arm": "N3", "tau": 1}): self.summ(0.7, 0.4), k({"arm": "N1"}): self.summ(0.7, 0.4),
             k({"arm": "Pb", "theta_p": 1}): self.summ(0.8, 0.4), k({"arm": "Pc", "theta_p": 1, "disp": "pause", "theta_d": 5}): self.summ(0.8, 0.4, {"pause_d": 0}),
             k({"arm": "Pd", "theta_g": 0.1}): self.summ(0.9, 0.3)}
        gi = {key: i for i, key in enumerate(s)}
        n_star, p_star = G.select_stars(s, gi)
        self.assertEqual(json.loads(n_star)["arm"], "N1")
        self.assertEqual(json.loads(p_star)["arm"], "Pb")     # Pd fails the guardrail (0.3 < 0.4 - 0.03); inactive Pc excluded
        s[k({"arm": "Pc", "theta_p": 1, "disp": "pause", "theta_d": 5})]["acts"] = {"evict": 3}
        self.assertEqual(json.loads(G.select_stars(s, gi)[1])["arm"], "Pb")   # tie with active Pc -> simpler Pb


def eng(pol, **kw):
    return E.Engine(CO, policy=pol, view_fn=V.make_view_factory(2000, 0.0), mixed=pol.mixed, **kw)


class TestEngineRegressions(unittest.TestCase):
    def scenario(self):
        rs = [E.Req(f"d{i}", 0.0, 200, 400, 400) for i in range(2)]
        rs += [E.Req(f"u{i}", 0.5 + 0.1 * i, 300, 5, 5) for i in range(3)]
        for r in rs:
            r.deadline_s = r.send_s + (0.2 if r.request_id.startswith("u") else 100.0)
        return rs

    def test_evicted_request_does_not_loop(self):           # audit r1 M3
        e = eng(P.DecodeSacrifice(1e-4, 0.0, 0.05, theta_p=5.0, theta_d=1.0, disp="evict"), cap=2)
        e.run(self.scenario())
        self.assertLessEqual(e.stats["evict"], 6)

    def test_decode_pause_no_deadlock_or_idle_skip(self):    # audit r1 M4
        e = eng(P.DecodeSacrifice(1e-4, 0.0, 0.05, theta_p=5.0, theta_d=1.0, disp="pause"), cap=2)
        rs = self.scenario()
        e.run(rs)
        self.assertTrue(all(r.state == "done" for r in rs))
        self.assertLess(e.stats["idle_s"], 0.6)

    def test_rc_off_charges_full_recompute(self):            # audit r1 M5
        r = E.Req("x", 0.0, 30000, 3, 3)
        e = E.Engine(CO, recompute_mode="off")
        e.paused_p, e.paused_d = [], []
        r.recompute, r.rc_target, r.out, r.prefilled = True, 30001, 1, 0
        cost, chunked, t = 0.0, None, 0.0
        waiting = [r]
        for _ in range(10):
            batch, chunked, _ = e._form_prefill(waiting, [], chunked, 0.7, t)
            if not batch:
                break
            for q, o, c, last in batch:
                cost += e.chunk_cost(o, c)
                if q in waiting:
                    waiting.remove(q)
                q.prefilled = o + c
            if chunked is None:
                break
        self.assertAlmostEqual(cost, e.F(30001), places=9)


if __name__ == "__main__":
    unittest.main()
