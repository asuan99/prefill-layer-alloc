"""CPU tests for preempt_sim policies: output length never visible, hooks behave."""
import ast
import os
import sys
import unittest
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
SIM = HERE.parent / "results" / "preempt_sim"
sys.path.insert(0, str(SIM))
import ps_engine as E  # noqa: E402
import ps_policy as P  # noqa: E402
import ps_views as V  # noqa: E402

CO = {"prefill": {"b1_s_per_tok": 1e-4, "b2_s_per_tok2": 0.0, "c0_s": 0.0}, "decode": {"a0_s": 0.01, "a1_s_per_req": 0.0, "a2_s_per_tok": 0.0}}


class TestNoOutputLength(unittest.TestCase):
    def test_policy_module_does_not_import_engine(self):
        tree = ast.parse((SIM / "ps_policy.py").read_text())
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertFalse({"ps_engine", "ps_load", "ps_run"} & (names | mods))

    def test_output_len_only_in_oracle(self):
        tree = ast.parse((SIM / "ps_policy.py").read_text())
        for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            uses = [n for n in ast.walk(cls) if isinstance(n, ast.Attribute) and n.attr in ("output_len", "max_new")]
            if cls.name != "Oracle":
                self.assertEqual(uses, [], cls.name)

    def test_view_factory_hides_output(self):
        r = E.Req("a", 0.0, 100, 7, 7)
        v = V.make_view_factory(2000, 0.0)(r, 0.0)
        self.assertFalse(hasattr(v, "output_len"))
        self.assertEqual(v.max_tokens, 2000)
        self.assertEqual(V.make_view_factory(2000, 0.0, oracle=True)(r, 0.0).output_len, 7)


def run(policy, reqs, **kw):
    e = E.Engine(CO, policy=policy, view_fn=V.make_view_factory(2000, 0.0), mixed=policy.mixed, **kw)
    e.run(reqs)
    return e


class TestHooks(unittest.TestCase):
    def test_fcfs_policy_equals_legacy(self):
        mk = lambda: [E.Req(f"r{i}", 0.01 * i, 3000 + 2000 * i, 5, 5) for i in range(6)]  # noqa: E731
        a, b = mk(), mk()
        E.Engine(CO).run(a)
        run(P.FCFS(1e-4, 0.0, 0.05), b)
        self.assertEqual([x.tok_gpu for x in a], [x.tok_gpu for x in b])

    def test_pause_prefill_lets_urgent_short_request_through(self):
        big = E.Req("big", 0.0, 40000, 2, 2)
        big.deadline_s = 100.0
        small = E.Req("small", 0.05, 500, 2, 2)
        small.deadline_s = 0.5
        e = run(P.PausePrefill(1e-4, 0.0, 0.05, theta_p=1.0), [big, small])
        self.assertGreaterEqual(e.stats["pause_p"], 1)
        self.assertLess(small.first_gpu_s, big.first_gpu_s)
        fifo_big, fifo_small = E.Req("big", 0.0, 40000, 2, 2), E.Req("small", 0.05, 500, 2, 2)
        E.Engine(CO).run([fifo_big, fifo_small])
        self.assertGreaterEqual(fifo_small.first_gpu_s, fifo_big.first_gpu_s)   # FCFS: small joins only with big's last chunk

    def test_evict_refused_with_radix_off(self):
        with self.assertRaises(ValueError):
            E.Engine(CO, radix=False, policy=P.DecodeSacrifice(1e-4, 0.0, 0.05, disp="evict"), view_fn=V.make_view_factory(2000, 0.0))

    def test_mixed_gives_decode_tokens_during_prefill(self):
        a = E.Req("a", 0.0, 100, 4, 4)
        b = E.Req("b", 0.0105, 20000, 2, 2)
        run(P.FCFS(1e-4, 0.0, 0.05, mixed=True), [a, b])
        self.assertLess(a.tok_gpu[1], b.first_gpu_s)


if __name__ == "__main__":
    unittest.main()
