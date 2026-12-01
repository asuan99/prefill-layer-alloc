"""CPU tests of the xfer-grid analyzer (results/xfer_grid/xg_analyze.py): parsers on real log excerpts (fixtures from the 2026-11-23 Workspace probe), every output label of
the design's two rule tables on synthetic input, and MUTATION tests -- each registered rule is deliberately broken (constant changed / function replaced / conservative choice
switched off) and the test asserts that the label then differs from the registered one.  Plus an end-to-end analysis of synthetic raw directories."""
import collections
import copy
import gzip
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_grid"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xg_analyze as A  # noqa: E402
import xg_spec as G  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_spec as XS  # noqa: E402
import xfer_grid_synth as S  # noqa: E402

FIX = Path(ENG) / "tests" / "fixtures" / "xfer_grid"


# =============================================================== parsers on real excerpts ============================================================
class ParserFixtureTest(unittest.TestCase):
    def test_decode_steps_from_the_real_log(self):
        dec = A.parse_decode_steps((FIX / "decode_step_join_excerpt.txt").read_text())
        self.assertGreater(len(dec["rows"]), 40)
        self.assertTrue(dec["ms_resolution"])
        t, ctr, running, graph = dec["rows"][0]
        self.assertTrue(graph)
        self.assertEqual(dec["rows"][1][1], ctr + 1)                        # forward_ct increments by one per step
        self.assertEqual(sorted({r[2] for r in dec["rows"]}), [11, 12])      # the b = 11 -> 12 join of the probe
        # the line "[2026-11-23 07:14:12.178] Decode batch [870], #running-req: 12" -> UTC epoch
        row = next(r for r in dec["rows"] if r[1] == 870)
        self.assertAlmostEqual(row[0], 1795418052.178, places=3)

    def test_step_gaps_are_ms_scale_and_only_consecutive_counters(self):
        dec = A.parse_decode_steps((FIX / "decode_step_join_excerpt.txt").read_text())
        t0, t1 = dec["times"][0], dec["times"][-1]
        g11 = A.window_gaps(dec["rows"], dec["times"], t0, t1, 11)
        g12 = A.window_gaps(dec["rows"], dec["times"], t0, t1, 12)
        self.assertTrue(g11 and g12)
        for g in (g11, g12):
            self.assertTrue(0.010 < sum(g) / len(g) < 0.025, sum(g) / len(g))
        self.assertEqual(len(g11) + len(g12), len(dec["rows"]) - 2)               # every pair but the one across the 11 -> 12 change

    def test_without_ms_stamps_the_log_is_flagged(self):
        dec = A.parse_decode_steps("[2026-11-23 07:14:12] Decode batch [5], #running-req: 4, #full token: 1, cuda graph: True, gen throughput (token/s): 1.0\n")
        self.assertFalse(dec["ms_resolution"])
        w = {"t_send": 0.0, "t_dec_first": 1.0, "t_dec_end": 2.0}
        self.assertEqual(A.event_server_extra(dec, w, 3, 0.0), {"excluded": "LOG_NOT_MS_RESOLUTION"})

    def test_unified_req_time_stats(self):
        st = A.parse_unified_stats((FIX / "unified_req_time_stats.txt").read_text())
        self.assertEqual(len(st), 3)
        e = st["7bf560309de841f3951d55027d94edb6"]
        self.assertAlmostEqual(e["forward_entry_s"], 2944552.395 + 0.15e-3, places=6)
        self.assertEqual(e["input_len"], 7)

    def test_prefill_batch_lines_with_the_bracketed_counter(self):
        h = A.prefill_batch_hist((FIX / "unified_req_time_stats.txt").read_text())
        self.assertEqual(h, {"seq1_tok7": 1, "seq1_tok1024": 2})

    def test_disaggregated_prefill_and_decode_stats(self):
        p = A.XA.parse_req_time_stats((FIX / "prefill_req_time_stats.txt").read_text())
        d = A.XA.parse_decode_stats((FIX / "decode_req_time_stats.txt").read_text())
        self.assertIn(3030584112520434712, p)
        self.assertIn(3030584112520434712, d)
        self.assertAlmostEqual(p[3030584112520434712]["forward_entry_s"], 2945014.833 + 9.49e-3 + 0.37e-3, places=5)

    def test_batch_grouping_and_its_tolerance(self):
        ent = {"a": 10.0000, "b": 10.0005, "c": 10.0012, "d": 12.0, "e": 12.0003, "f": 15.0}
        grp = A.group_batches(ent)
        self.assertEqual(grp["a"], ("a", "b", "c"))
        self.assertEqual(grp["d"], ("d", "e"))
        self.assertEqual(grp["f"], ("f",))
        self.assertNotEqual(A.group_batches(ent, tol=0.0)["a"], ("a", "b", "c"))       # mutation: no tolerance splits the batch


# =============================================================== MM rules ============================================================================
def ids_for(b, i):
    return [(b * 16 + i + t) % 40 + 10 for t in range(16)]


def mk_mm_boot(tmp, kind, tag, diffs=None, gap=None, tiny=None, far=None, pos0=None):
    """diffs: {(rep, bundle, i): pos} -> the output differs at pos (a token unique to this boot).  gap: default gap function of the logprob repetition (1 .. 4).
    tiny / far: {(bundle, i, pos)} positions whose gap is 0.001 / 6.0 in every boot; pos0: dummy top-2 at position 0 (disaggregated)."""
    diffs, tiny, far = diffs or {}, tiny or set(), far or set()
    events = []
    for rep in (1, 2, 3, "serial"):
        for b in range(G.MM_BUNDLES):
            reqs = []
            for i in range(G.MM_N):
                ids = ids_for(b, i)
                if (rep, b, i) in diffs:
                    ids[diffs[(rep, b, i)]] = 900 + tag
                r = {"i": i, "out_ids": ids, "error": None}
                if rep == 3:
                    top = []
                    for p in range(G.MM_OUT):
                        gp = 0.001 if (b, i, p) in tiny else (6.0 if (b, i, p) in far else 1.0 + ((b * 16 + i + p) % 7) * 0.5)
                        top.append([[-0.1, ids_for(b, i)[p]], [-0.1 - gp, 5]])
                    if kind == "D":
                        top[0] = [[0.0, 0], [0.0, 0]]
                    r["lp_top"] = top
                reqs.append(r)
            events.append({"kind": "MM_BURST", "rep": rep, "bundle": b, "requests": reqs})
    return {"meta": {"kind": kind, "mode": "unified" if kind == "U" else "disagg", "boot_id": f"{kind}{tag}"}, "events": events, "dir": Path(tmp)}


def mm_case(tmp, u_sets, d_sets, **kw):
    """u_sets / d_sets: per boot a dict of rep-1 diffs {(b, i): pos}; kw: extra diffs for rep 3 per mode ('u3', 'd3'), tiny, far."""
    boots = {}
    for kind, sets, extra in (("U", u_sets, kw.get("u3", [{}] * 3)), ("D", d_sets, kw.get("d3", [{}] * 3))):
        for n, sset in enumerate(sets):
            diffs = {(1, b, i): p for (b, i), p in sset.items()}
            diffs.update({(3, b, i): p for (b, i), p in extra[n].items()})
            boots[f"XGRID_{kind.lower()}{n}"] = mk_mm_boot(tmp, kind, n + (0 if kind == "U" else 10), diffs, tiny=kw.get("tiny"), far=kw.get("far"))
    return boots


def keys(n, start=0):
    return {(j // 16, j % 16): 7 for j in range(start, start + n)}


class MMLabelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def run_mm(self, u, d, gate_ok=True, **kw):
        return A.analyze_mm(mm_case(self.tmp, u, d, **kw), gate_ok)

    def test_disagg_only(self):
        r = self.run_mm([{}, {}, {}], [keys(24), {}, {}])
        self.assertEqual(r["pair_sums"], {"U": {"n_diff": 0, "n": 240, "n_pairs": 3}, "D": {"n_diff": 48, "n": 240, "n_pairs": 3}})
        self.assertEqual(r["labels"]["labels"], [A.LABEL_DISAGG_ONLY])
        # mutation: threshold above the observed fraction -> the label disappears
        with mock.patch.object(G, "MM_DISAGG_ONLY_MIN_FRAC", 0.5):
            self.assertEqual(self.run_mm([{}, {}, {}], [keys(24), {}, {}])["labels"]["labels"], [A.LABEL_UNRESOLVED])

    def test_disagg_below_the_threshold_is_not_a_verdict(self):
        r = self.run_mm([{}, {}, {}], [keys(5), {}, {}])                      # 10 / 240 < 12 / 240 (CHOICE-3)
        self.assertEqual(r["pair_sums"]["D"]["n_diff"], 10)
        self.assertEqual(r["labels"]["labels"], [A.LABEL_UNRESOLVED])
        with mock.patch.object(G, "MM_DISAGG_ONLY_MIN_FRAC", 5 / 240):       # mutation: a lower threshold turns it into the verdict
            self.assertEqual(self.run_mm([{}, {}, {}], [keys(5), {}, {}])["labels"]["labels"], [A.LABEL_DISAGG_ONLY])

    def test_no_mismatch_in_either_mode(self):
        r = self.run_mm([{}, {}, {}], [{}, {}, {}])
        self.assertEqual(r["labels"]["labels"], [A.LABEL_UNRESOLVED])
        self.assertTrue(r["labels"]["detail"]["no_mismatch_in_either_mode"])

    def test_no_transfer_needed_and_same_size(self):
        r = self.run_mm([keys(10), {}, {}], [keys(10), {}, {}])
        self.assertEqual(r["labels"]["labels"], [A.LABEL_NO_TRANSFER_NEEDED, A.LABEL_SAME_SIZE])
        # mutation: without any unified mismatch neither label can appear
        r2 = self.run_mm([{}, {}, {}], [keys(10), {}, {}])
        self.assertNotIn(A.LABEL_NO_TRANSFER_NEEDED, r2["labels"]["labels"])

    def test_same_size_is_withheld_when_the_point_difference_is_large(self):
        u, d = {"n_diff": 20, "n": 240}, {"n_diff": 160, "n": 240}                    # 8 % vs 67 %, but the 3-pair interval is wide and contains 0
        ci = {"lo": -0.2, "hi": 0.9, "point": 0.58}
        cc = {"n_far": 0, "close_holds": False}
        self.assertEqual(A.mm_labels(u, d, ci, cc, cc, True)["labels"], [A.LABEL_NO_TRANSFER_NEEDED])
        with mock.patch.object(A, "MM_SAME_SIZE_MAX_ABS_DIFF", 1.0):                   # mutation: without CHOICE-4 the wide interval alone says "same size"
            self.assertIn(A.LABEL_SAME_SIZE, A.mm_labels(u, d, ci, cc, cc, True)["labels"])

    def test_same_size_needs_the_interval_to_contain_zero(self):
        # mutation of the interval: a CI that excludes 0 must not give "같은 크기"
        u = {"n_diff": 20, "n": 240}
        d = {"n_diff": 20, "n": 240}
        ci_zero = {"lo": -0.01, "hi": 0.01, "point": 0.0}
        ci_pos = {"lo": 0.03, "hi": 0.05, "point": 0.04}
        cc = {"n_far": 0, "close_holds": False}
        self.assertIn(A.LABEL_SAME_SIZE, A.mm_labels(u, d, ci_zero, cc, cc, True)["labels"])
        self.assertNotIn(A.LABEL_SAME_SIZE, A.mm_labels(u, d, ci_pos, cc, cc, True)["labels"])

    def test_missing_boot_gate_failure_and_missing_requests_are_not_adjudicated(self):
        boots = mm_case(self.tmp, [{}, {}, {}], [keys(24), {}, {}])
        del boots["XGRID_d2"]
        r = A.analyze_mm(boots, True)
        self.assertEqual(r["labels"]["primary"], "NOT_ADJUDICATED_missing_boots_or_requests")
        self.assertEqual(self.run_mm([{}, {}, {}], [keys(24), {}, {}], gate_ok=False)["labels"]["primary"], "NOT_ADJUDICATED_gate")
        boots = mm_case(self.tmp, [{}, {}, {}], [keys(24), {}, {}])
        ev = boots["XGRID_u1"]["events"][0]
        ev["requests"][0]["error"] = "x"
        self.assertEqual(A.analyze_mm(boots, True)["labels"]["primary"], "NOT_ADJUDICATED_missing_boots_or_requests")

    def test_first_diff_position_and_token_pair(self):
        r = self.run_mm([{}, {}, {}], [{(0, 3): 11}, {}, {}])
        dd = r["modes"]["D"]
        self.assertEqual(dd["first_diff_positions_rep1"], [11, 11])                    # boot d0 against d1 and d2
        self.assertEqual(dd["first_diff_token_pairs_rep1"], {f"910|{ids_for(0, 3)[11]}": 2})
        self.assertEqual(dd["position0_mismatches_rep1"], 0)

    def test_repetition_and_serial_comparisons_are_reported(self):
        boots = mm_case(self.tmp, [{}, {}, {}], [{}, {}, {}])
        for e in boots["XGRID_d1"]["events"]:                                   # D1: rep 2 differs from rep 1 on one key, serial on two
            if e["rep"] == 2 and e["bundle"] == 0:
                e["requests"][0]["out_ids"][4] = 999
            if e["rep"] == "serial" and e["bundle"] == 1:
                e["requests"][2]["out_ids"][1] = 998
                e["requests"][3]["out_ids"][2] = 997
        r = A.analyze_mm(boots, True)["modes"]["D"]
        self.assertEqual(r["within_boot_rep1_vs_rep2"]["XGRID_d1"]["n_diff"], 1)
        self.assertEqual(r["concurrent_vs_serial"]["XGRID_d1"]["n_diff"], 2)
        self.assertEqual(r["concurrent_vs_serial"]["XGRID_d0"]["n_diff"], 0)
        self.assertEqual(r["within_boot_rep1_vs_rep2"]["XGRID_d1"]["diffs"][0]["pos"], 4)


class CloseCallTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def lp_case(self, u3, d3, **kw):
        return A.analyze_mm(mm_case(self.tmp, [{}, {}, {}], [{}, {}, {}], u3=u3, d3=d3, **kw), True)

    def test_close_call_label(self):
        tiny = {(0, i, 5) for i in range(10)}
        r = self.lp_case([{(0, i): 5 for i in range(10)}, {}, {}], [{}, {}, {}], tiny=tiny)
        cc = r["modes"]["U"]["close_call"]
        self.assertEqual((cc["n_mismatch_pos_ge1"], cc["n_close"], cc["n_far"]), (20, 20, 0))
        self.assertTrue(cc["close_holds"])
        self.assertIn(A.LABEL_CLOSE, r["labels"]["labels"])
        # mutation: a stricter close line -> the same mismatches are no longer close
        with mock.patch.object(G, "MM_CLOSE_PCT", 0.0):
            self.assertFalse(self.lp_case([{(0, i): 5 for i in range(10)}, {}, {}], [{}, {}, {}], tiny=tiny)["modes"]["U"]["close_call"]["close_holds"])

    def test_close_share_needs_90_percent(self):
        tiny = {(0, i, 5) for i in range(8)}                                     # 8 of the 10 mismatching keys are tiny-gap, 2 are ordinary gaps (80 %)
        u3 = [{(0, i): 5 for i in range(10)}, {}, {}]
        cc = self.lp_case(u3, [{}, {}, {}], tiny=tiny)["modes"]["U"]["close_call"]
        self.assertAlmostEqual(cc["close_share"], 0.8)
        self.assertFalse(cc["close_holds"])
        with mock.patch.object(G, "MM_CLOSE_SHARE", 0.7):
            self.assertTrue(self.lp_case(u3, [{}, {}, {}], tiny=tiny)["modes"]["U"]["close_call"]["close_holds"])

    def test_far_mismatch_is_descriptive_only_B2(self):
        far = {(0, i, 5) for i in range(3)}
        r = self.lp_case([{}, {}, {}], [{(0, i): 5 for i in range(3)}, {}, {}], far=far)
        self.assertEqual(r["modes"]["D"]["close_call"]["n_far"], 6)
        self.assertEqual(r["modes"]["U"]["close_call"]["n_far"], 0)
        self.assertNotIn(A.LABEL_DISAGG_ONLY, r["labels"]["labels"])                      # no label from the far path (audit r1 B2)
        self.assertEqual(r["labels"]["detail"]["far_from_close_call_by_mode"], {"unified": 0, "disaggregated": 6})
        self.assertEqual(r["labels"]["labels"], [A.LABEL_UNRESOLVED])

    def test_label_lists_are_never_contradictory(self):
        cc0 = {"n_far": 0, "close_holds": False}
        cc1 = {"n_far": 3, "close_holds": True}
        rng = random.Random(11)
        seen = set()
        for _ in range(3000):
            n = 240
            u, d = {"n_diff": rng.choice([0, 0, 1, 5, 10, 30, 60]), "n": n}, {"n_diff": rng.choice([0, 3, 11, 12, 31, 80, 200]), "n": n}
            lo, hi = sorted((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)))
            ci = {"lo": lo, "hi": hi, "point": (lo + hi) / 2}
            lab = A.mm_labels(u, d, ci, rng.choice([cc0, cc1]), rng.choice([cc0, cc1]), True)["labels"]
            seen.add(tuple(lab))
            self.assertFalse(A.LABEL_NO_TRANSFER_NEEDED in lab and A.LABEL_DISAGG_ONLY in lab, (u, d, lab))
            self.assertFalse(A.LABEL_SAME_SIZE in lab and A.LABEL_NO_TRANSFER_NEEDED not in lab, lab)
            self.assertFalse(A.LABEL_UNRESOLVED in lab and any(x not in (A.LABEL_UNRESOLVED, A.LABEL_CLOSE) for x in lab), lab)
            self.assertNotEqual(lab[0], A.LABEL_CLOSE)
            self.assertEqual(len(set(lab)), len(lab))
        self.assertGreaterEqual(len(seen), 5)
        # the audit's counter-example (u 30/240, d 31/240, one far mismatch in the disaggregated mode) no longer gives 분리 모드에서만
        lab = A.mm_labels({"n_diff": 30, "n": 240}, {"n_diff": 31, "n": 240}, {"lo": -0.1, "hi": 0.1, "point": 0.0}, cc0, {"n_far": 1, "close_holds": False}, True)["labels"]
        self.assertEqual(lab, [A.LABEL_NO_TRANSFER_NEEDED, A.LABEL_SAME_SIZE])

    def test_position_zero_is_counted_per_mode_and_never_classified(self):
        r = self.lp_case([{}, {}, {}], [{(0, 0): 0, (0, 1): 0}, {}, {}])
        cc = r["modes"]["D"]["close_call"]
        self.assertEqual(cc["n_mismatch_pos0"], 4)                                # 2 keys x 2 pairs
        self.assertEqual((cc["n_mismatch_pos_ge1"], cc["n_far"], cc["n_close"], cc["close_share"]), (0, 0, 0, None))
        self.assertNotIn(A.LABEL_DISAGG_ONLY, r["labels"]["labels"])

    def test_dummy_values_are_filtered(self):
        self.assertTrue(A.is_dummy([0.0, 0, None]))
        self.assertFalse(A.is_dummy([-0.0001, 0]))
        self.assertFalse(A.is_dummy([0.0, 5]))
        rec = {"lp_top": [[[0.0, 0], [0.0, 0]], [[-0.1, 7], [-1.1, 8]], [[0.0, 0], [-1.0, 5]]]}
        self.assertIsNone(A.gap_at(rec, 0))
        self.assertAlmostEqual(A.gap_at(rec, 1), 1.0)
        self.assertIsNone(A.gap_at(rec, 2))                                       # one valid candidate left
        with mock.patch.object(A, "clean_top", lambda e: (list(e or []), 0)):     # mutation: no filter -> a dummy pair yields a fake gap
            self.assertIsNotNone(A.gap_at(rec, 2))
            self.assertEqual(A.gap_at(rec, 0), 0.0)

    def test_unclassifiable_mismatch_cannot_help_a_close_verdict(self):
        tiny = {(0, i, 5) for i in range(9)}
        boots = mm_case(self.tmp, [{}, {}, {}], [{}, {}, {}], u3=[{(0, i): 5 for i in range(10)}, {}, {}], tiny=tiny)
        for e in boots["XGRID_u0"]["events"]:                                     # the 10th mismatching key has no top-2 in boot u0
            if e["rep"] == 3 and e["bundle"] == 0:
                e["requests"][9]["lp_top"] = None
        cc = A.analyze_mm(boots, True)["modes"]["U"]["close_call"]
        self.assertEqual((cc["n_mismatch_pos_ge1"], cc["n_close"], cc["n_unclassifiable"]), (20, 18, 2))
        self.assertAlmostEqual(cc["close_share"], 0.9)
        self.assertTrue(cc["close_holds"])
        boots = mm_case(self.tmp, [{}, {}, {}], [{}, {}, {}], u3=[{(0, i): 5 for i in range(10)}, {}, {}], tiny={(0, i, 5) for i in range(8)})
        for e in boots["XGRID_u0"]["events"]:
            if e["rep"] == 3 and e["bundle"] == 0:
                e["requests"][9]["lp_top"] = None
        self.assertFalse(A.analyze_mm(boots, True)["modes"]["U"]["close_call"]["close_holds"])

    def test_larger_gap_and_larger_percentile_are_used(self):
        a = {"k": {"out_ids": [1] * 16, "lp_top": [[[0, 1], [0, 2]]] + [[[-0.1, 1], [-0.1 - (0.001 if p == 3 else 2.0 + p), 2]] for p in range(1, 16)]}}
        b = copy.deepcopy(a)
        b["k"]["out_ids"] = [1, 1, 1, 9] + [1] * 12
        b["k"]["lp_top"][3] = [[-0.1, 9], [-0.1 - 3.5, 2]]                          # boot y: a large gap at the mismatching position
        cc = A.close_call({"x": a, "y": b}, [("x", "y")])
        self.assertEqual(cc["n_mismatch_pos_ge1"], 1)
        row = cc["rows"][0]
        self.assertEqual(row["gap"], 3.5)                                          # the larger of 0.001 and 3.5
        self.assertNotEqual(row["class"], "close")                                  # CHOICE-1: x alone would call it close (rank of 0.001 is the lowest)
        dist_x = A.gap_distribution({"k": a["k"]})
        self.assertLessEqual(A.pct_rank(dist_x, 0.001), G.MM_CLOSE_PCT * 5)
        self.assertGreater(row["pct"], G.MM_CLOSE_PCT)


class SurvivorTest(unittest.TestCase):
    """Mutations the first audit found surviving: they must now change a result."""

    def two_boots(self, gap_x, gap_y, pos0_gap=None, n_keys=30, p=5):
        def rec(g_at_p, boot):
            top = []
            for pos in range(16):
                gp = g_at_p if pos == p else (pos0_gap if (pos == 0 and pos0_gap is not None) else 5.0 + 0.01 * pos)
                top.append([[-0.1, 1], [-0.1 - gp, 2]])
            return top
        x, y = {}, {}
        for k in range(n_keys):
            x[(0, k)] = {"out_ids": [1] * 16, "lp_top": rec(gap_x if k == 0 else 5.0 + 0.001 * k, "x")}
            y[(0, k)] = {"out_ids": [1] * 16, "lp_top": rec(gap_y if k == 0 else 5.0 + 0.001 * k, "y")}
        y[(0, 0)]["out_ids"] = [1] * p + [9] + [1] * (15 - p)
        return {"x": x, "y": y}

    def test_larger_percentile_of_the_two_boots_is_used(self):
        lp = self.two_boots(gap_x=0.001, gap_y=9.0)                  # x ranks the mismatch at the very bottom, y at the very top
        cc = A.close_call(lp, [("x", "y")])
        self.assertEqual(cc["n_mismatch_pos_ge1"], 1)
        self.assertEqual(cc["n_close"], 0)                            # CHOICE-1 (max): not close
        orig = A.pct_rank
        calls = []

        def spy(d, v):
            r = orig(d, v)
            calls.append(r)
            return r
        with mock.patch.object(A, "pct_rank", spy):
            A.close_call(lp, [("x", "y")])
        self.assertEqual(len(calls), 2)
        self.assertLess(min(calls), G.MM_CLOSE_PCT)                   # the min of the two WOULD be close: a max -> min mutation changes the class
        self.assertGreater(max(calls), G.MM_CLOSE_PCT)

    def test_position_zero_is_not_in_the_gap_distribution(self):
        lp = self.two_boots(gap_x=0.5, gap_y=0.5, pos0_gap=0.0005)
        cc = A.close_call(lp, [("x", "y")])
        self.assertEqual(cc["n_close"], 1)                            # 0.5 is among the lowest 5 % of the position >= 1 gaps
        dist = A.gap_distribution(lp["x"])
        self.assertEqual(len(dist), 30 * 15)
        self.assertGreater(min(dist), 0.1)
        mutated = sorted(dist + [0.0005] * 30)                        # mutation: the 30 tiny position-0 gaps in the distribution
        self.assertGreater(A.pct_rank(mutated, 0.5), G.MM_CLOSE_PCT)
        self.assertLessEqual(A.pct_rank(dist, 0.5), G.MM_CLOSE_PCT)

    def test_the_baseline_window_ends_before_the_event(self):
        base = ServerExtraTest().timeline(8, 10.0, 12.5, 10.0)
        # steps between the send (t = 50) and the first token (t = 52) are disturbed (15 ms): they are neither baseline nor join
        lines, t, ctr = [], 47.0, 1
        while t < 57.0:
            running, step = (9, 12.5) if 52.0 <= t < 54.0 else (8, 15.0 if 50.0 <= t < 52.0 else 10.0)
            t += step / 1e3
            ctr += 1
            lines.append(f"{S.utc_stamp(S.WALL0 + t)} Decode batch [{ctr}], #running-req: {running}, #full token: 1, cuda graph: True, gen throughput (token/s): 1.0")
        dec = A.parse_decode_steps("\n".join(lines))
        w = {"t_send": 50.0, "t_dec_first": 52.0, "t_dec_end": 54.0}
        ok = A.event_server_extra(dec, w, 8, S.WALL0)["extra_ms"]
        self.assertAlmostEqual(ok, 2.5, delta=0.15)
        with mock.patch.object(G, "PRE_WIN_S", (2.0, -3.0)):          # mutation: baseline window [t_send - 2, t_send + 3] swallows the disturbed steps
            self.assertGreater(abs(A.event_server_extra(dec, w, 8, S.WALL0)["extra_ms"] - ok), 0.3)


# =============================================================== GRID rules ==========================================================================
def mk_cells(m, pred, rng, e4=0.5, sd=0.02, sd_b=None, shift=None, nb=10):
    """cells of one boot: {(b, L): [5 values]}; 32k - 4k difference = pred * m[b] (+ shift[b])."""
    out = {}
    for b in G.B_GRID:
        s = (sd_b or {}).get(b, sd)
        out[(b, 4096)] = [e4 + rng.gauss(0, s) for _ in range(nb)]
        out[(b, 32768)] = [e4 + pred * m[b] + (shift or {}).get(b, 0.0) + rng.gauss(0, s) for _ in range(nb)]
    return out


RISE = 1.02                                                       # earlier Job, a31 NVLink: the 32k - 4k step difference rose 2.17 -> 3.99 ms from b = 8 to 16 = 1.02 x the formula value
BG_PROFILE = {b: 1.2 + (RISE / 8) * (b - 8) for b in G.B_GRID}     # linear in b: boundary share s = 2/15
GRAPH_PROFILE = {8: 1.2, 11: 1.2, 12: 1.2 + RISE / 2, 15: 1.2 + RISE / 2, 16: 1.2 + RISE, 23: 1.2 + RISE}      # steps only across the boundary pairs: s = 1
FLAT_PROFILE = {b: 1.5 for b in G.B_GRID}
_SIG = RISE / 19                                                   # mixed: sigma per b plus a step beta = 5.5 sigma at each boundary -> s = 1/2 and the rise 8 -> 16 is RISE
MIXED_PROFILE = {b: 1.2 + _SIG * (b - 8) + 5.5 * _SIG * ((b >= 12) + (b >= 16)) for b in G.B_GRID}


def crafted(share=(0.9, 0.85, 0.95), by_boot=(0.9, 0.9), total=(1.0, 0.5, 1.5), c16=(1.0, 0.5, 1.5), n_bad=0):
    """A grid_intervals-shaped dict for the label rule alone: share = (point, lo, hi) of s (draws spread evenly between lo and hi), total / 16-8 = (point, lo, hi), n_bad = resamples with
    T <= 0 (out of 1000)."""
    mk = lambda t: {"point": t[0], "lo": t[1], "hi": t[2], "by_boot": [t[0], t[0]]}  # noqa: E731
    n = 1000 - n_bad
    draws = [share[1] + (share[2] - share[1]) * i / (n - 1) for i in range(n)]
    return {"n_boots": 2, "inc": {"total": mk(total), "16-8": mk(c16)},
            "share": {"point": share[0], "lo": share[1], "hi": share[2], "by_boot": list(by_boot), "n_draws": n, "n_bad": n_bad, "n_total": 1000, "draws": draws}}


def profile_for_share(s_target, rise=RISE):
    """m(b) with boundary share s_target and an 8 -> 16 rise of `rise` (units of the formula value): m = sigma (b - 8) + beta ([b >= 12] + [b >= 16]); s < 0.. 1 uses beta >= or <= 0 as needed;
    for s > 1 the within-graph slope is negative (m falls inside a graph size and steps up at the boundaries)."""
    if s_target <= 1.0:
        sig = 1.0
        beta = sig * (15 * s_target - 2) / (2 * (1 - s_target)) if s_target != 1.0 else 0.0
        if s_target == 1.0:
            return {b: 1.2 + (rise / 2) * ((b >= 12) + (b >= 16)) for b in G.B_GRID}
        scale = rise / (8 * sig + 2 * beta)
        return {b: 1.2 + scale * (sig * (b - 8) + beta * ((b >= 12) + (b >= 16))) for b in G.B_GRID}
    beta = 1.0
    sg = (2 * beta - s_target * 2 * beta) / (2 - 15 * s_target)                       # B = 2 beta - 2 sg, T = 2 beta - 15 sg, s = B / T  ->  sg
    scale = rise / (2 * beta - 8 * sg)
    return {b: 1.2 + scale * (beta * ((b >= 12) + (b >= 16)) - sg * (b - 8)) for b in G.B_GRID}


class GridLabelTest(unittest.TestCase):
    pred = 1.79

    def gl(self, profiles, **kw):
        rng = random.Random(5)
        cells = {f"b{i}": mk_cells(p, self.pred, rng, **kw) for i, p in enumerate(profiles)}
        gi = A.grid_intervals(cells, self.pred, B=600)
        return gi, A.grid_label(gi)

    def test_background_count_side_linear_in_b(self):
        gi, lab = self.gl([BG_PROFILE] * 2, sd=0.1)
        self.assertEqual(lab["label"], A.LABEL_BG, lab)
        self.assertAlmostEqual(gi["share"]["point"], 2 / 15, delta=0.05)
        with mock.patch.object(A, "BG_ZONE", (-1 / 3, 0.05)):                           # mutation: a zone that does not reach the true share
            self.assertEqual(A.grid_label(gi)["label"], A.LABEL_UNRESOLVED)

    def test_graph_size_side_steps_at_the_boundaries(self):
        gi, lab = self.gl([GRAPH_PROFILE] * 2, sd=0.1)
        self.assertEqual(lab["label"], A.LABEL_GRAPH, lab)
        self.assertAlmostEqual(gi["share"]["point"], 1.0, delta=0.25)
        with mock.patch.object(A, "GRAPH_ZONE", (1.5, 2.0)):                             # mutation: an unreachable zone
            self.assertEqual(A.grid_label(gi)["label"], A.LABEL_UNRESOLVED)

    def test_half_and_half_gets_no_label(self):
        gi, lab = self.gl([MIXED_PROFILE] * 2, sd=0.1)
        self.assertAlmostEqual(gi["share"]["point"], 0.5, delta=0.08)
        self.assertEqual(lab["label"], A.LABEL_UNRESOLVED, lab)
        with mock.patch.object(A, "BG_ZONE", (-1 / 3, gi["share"]["hi"] + 0.01)):        # mutation: a background zone that reaches 1/2 -> a (wrong) background label
            self.assertEqual(A.grid_label(gi)["label"], A.LABEL_BG)
        with mock.patch.object(A, "GRAPH_ZONE", (gi["share"]["lo"] - 0.01, 4 / 3)):      # ... a graph zone that reaches down to 1/2 -> a (wrong) graph label
            self.assertEqual(A.grid_label(gi)["label"], A.LABEL_GRAPH)

    def test_the_two_sides_are_not_interchangeable(self):
        self.assertNotEqual(self.gl([BG_PROFILE] * 2, sd=0.1)[1]["label"], self.gl([GRAPH_PROFILE] * 2, sd=0.1)[1]["label"])

    def test_B1_a_negative_or_oversized_boundary_share_gets_no_label(self):
        for s_true in (-0.6, 1.6):
            prof = profile_for_share(s_true)
            self.assertAlmostEqual((prof[16] - prof[8]), RISE, places=6)
            gi, lab = self.gl([prof] * 2, sd=0.05)
            self.assertAlmostEqual(gi["share"]["point"], s_true, delta=0.3)
            self.assertEqual(lab["label"], A.LABEL_UNRESOLVED, (s_true, lab))
            with mock.patch.object(A, "BG_ZONE", (-9.0, 1 / 3)), mock.patch.object(A, "GRAPH_ZONE", (2 / 3, 9.0)):   # mutation: the old one-sided lines (<= 1/3, >= 2/3) label them
                self.assertIn(A.grid_label(gi)["label"], (A.LABEL_BG, A.LABEL_GRAPH))
        gi, lab = self.gl([profile_for_share(-0.3)] * 2, sd=0.05)                              # s = -0.3 is inside [-1/3, 1/3] by truth, but its interval straddles -1/3 or not: the label must follow the interval
        self.assertEqual(lab["label"], A.LABEL_BG if A.share_in_zone(gi["share"], A.BG_ZONE) else A.LABEL_UNRESOLVED)
        c = crafted(share=(-0.3, -0.4, -0.2), by_boot=(-0.3, -0.3))
        self.assertEqual(A.grid_label(c)["label"], A.LABEL_UNRESOLVED)                        # straddles -1/3
        self.assertEqual(A.grid_label(crafted(share=(-0.1, -0.25, 0.05), by_boot=(-0.1, -0.1)))["label"], A.LABEL_BG)
        self.assertEqual(A.grid_label(crafted(share=(-0.6, -0.7, -0.5), by_boot=(-0.6, -0.6)))["label"], A.LABEL_UNRESOLVED)
        self.assertEqual(A.grid_label(crafted(share=(1.6, 1.5, 1.7), by_boot=(1.6, 1.6)))["label"], A.LABEL_UNRESOLVED)
        self.assertEqual(A.grid_label(crafted(share=(1.2, 1.1, 1.3), by_boot=(1.2, 1.2)))["label"], A.LABEL_GRAPH)
        self.assertEqual(A.grid_label(crafted(share=(1.2, 1.1, 1.5), by_boot=(1.2, 1.2)))["label"], A.LABEL_UNRESOLVED)      # reaches above 4/3

    def test_resamples_with_nonpositive_total_fail_both_labels(self):
        ok = crafted(share=(0.9, 0.8, 1.0))
        self.assertEqual(A.grid_label(ok)["label"], A.LABEL_GRAPH)
        self.assertEqual(A.grid_label(crafted(share=(0.9, 0.8, 1.0), n_bad=100))["label"], A.LABEL_UNRESOLVED)      # 10 % of the resamples had T <= 0
        self.assertEqual(A.grid_label(crafted(share=(0.1, 0.0, 0.2), by_boot=(0.1, 0.1), n_bad=100))["label"], A.LABEL_UNRESOLVED)
        self.assertEqual(A.grid_label(crafted(share=(0.9, 0.8, 1.0), n_bad=20))["label"], A.LABEL_GRAPH)             # 2 % <= 2.5 %: tolerated
        with mock.patch.object(A, "TAIL", 0.5):                                                                      # mutation: failures tolerated
            self.assertEqual(A.grid_label(crafted(share=(0.9, 0.8, 1.0), n_bad=100))["label"], A.LABEL_GRAPH)

    def test_not_reproduced(self):
        gi, lab = self.gl([FLAT_PROFILE] * 2, sd=0.15)
        self.assertEqual(lab["label"], A.LABEL_NOT_REPRODUCED, lab)
        rising = [{b: 1.5 + 0.1 * i for i, b in enumerate(G.B_GRID)}] * 2
        self.assertNotEqual(self.gl(rising, sd=0.15)[1]["label"], A.LABEL_NOT_REPRODUCED)

    def test_total_change_must_be_resolved_CHOICE6(self):
        gi = crafted(share=(0.9, 0.8, 0.95), total=(0.3, -0.1, 0.7))                  # T's interval contains 0 although s's interval is wholly inside [2/3, 4/3]
        self.assertEqual(A.grid_label(gi)["label"], A.LABEL_UNRESOLVED)
        self.assertIn("total change", A.grid_label(gi)["reason"])
        with mock.patch.object(A, "TOTAL_MUST_RESOLVE", False):                        # mutation: the share is used although its denominator is not resolved
            self.assertEqual(A.grid_label(gi)["label"], A.LABEL_GRAPH)
        gi2 = crafted(share=(0.9, 0.8, 0.95), total=(-0.5, -0.9, -0.1))                # a resolved but NEGATIVE total
        self.assertEqual(A.grid_label(gi2)["label"], A.LABEL_UNRESOLVED)

    def test_every_boot_must_sit_in_the_zone_CHOICE11(self):
        gi = crafted(share=(0.8, 0.75, 0.9), by_boot=(0.95, 0.2))
        lab = A.grid_label(gi)
        self.assertEqual(lab["label"], A.LABEL_UNRESOLVED)
        self.assertIn("a boot's own s", lab["reason"])
        with mock.patch.object(A, "CONFLICT_BLOCKS", False):                            # mutation: the interval alone decides (it has no boot-to-boot variation)
            self.assertEqual(A.grid_label(gi)["label"], A.LABEL_GRAPH)
        self.assertEqual(A.grid_label(crafted(share=(0.8, 0.75, 0.9), by_boot=(0.95, 0.5)))["label"], A.LABEL_UNRESOLVED)   # 0.5 is in neither zone
        self.assertEqual(A.grid_label(crafted(share=(0.8, 0.75, 0.9), by_boot=(0.95, None)))["label"], A.LABEL_UNRESOLVED)
        self.assertEqual(A.grid_label(crafted(share=(0.2, 0.1, 0.3), by_boot=(0.1, 0.4)))["label"], A.LABEL_UNRESOLVED)     # a boot above 1/3
        self.assertEqual(A.grid_label(crafted(share=(0.2, 0.1, 0.3), by_boot=(0.1, 0.3)))["label"], A.LABEL_BG)

    def test_interval_must_lie_wholly_inside_a_zone(self):
        self.assertEqual(A.grid_label(crafted(share=(0.7, 0.6, 0.8), by_boot=(0.7, 0.7)))["label"], A.LABEL_UNRESOLVED)     # reaches below 2/3
        self.assertEqual(A.grid_label(crafted(share=(0.3, 0.2, 0.4), by_boot=(0.3, 0.3)))["label"], A.LABEL_UNRESOLVED)     # reaches above 1/3
        self.assertEqual(A.grid_label(crafted(share=(0.2, 0.1, 0.3), by_boot=(0.2, 0.2)))["label"], A.LABEL_BG)
        self.assertEqual(A.grid_label(crafted(share=(0.9, 0.7, 1.0)))["label"], A.LABEL_GRAPH)

    def test_not_reproduced_precedes_the_share(self):
        gi = crafted(c16=(0.1, -0.2, 0.4))
        self.assertEqual(A.grid_label(gi)["label"], A.LABEL_NOT_REPRODUCED)

    def test_fewer_than_two_complete_boots(self):
        rng = random.Random(1)
        cells = {"b0": mk_cells(BG_PROFILE, self.pred, rng), "b1": mk_cells(BG_PROFILE, self.pred, rng)}
        cells["b1"][(12, 32768)] = cells["b1"][(12, 32768)][:2]
        gi = A.grid_intervals(cells, self.pred, B=200)
        self.assertEqual(gi["n_boots"], 1)
        self.assertEqual(gi["incomplete_boots"], ["b1"])
        self.assertEqual(A.grid_label(gi)["label"], A.LABEL_UNRESOLVED)
        with mock.patch.object(G, "MIN_EVENTS_CELL", 1), mock.patch.object(G, "MAX_LEN_COUNT_DIFF", 99):
            self.assertEqual(A.grid_intervals(cells, self.pred, B=200)["n_boots"], 2)

    def test_cells_need_6_valid_events_and_balanced_counts_C(self):
        def boot_with(n32, n4):
            rng = random.Random(2)
            c = mk_cells(BG_PROFILE, self.pred, rng, sd=0.05)
            c[(12, 32768)], c[(12, 4096)] = c[(12, 32768)][:n32], c[(12, 4096)][:n4]
            return c
        for n32, n4, complete in ((5, 10, False), (10, 4, False), (10, 7, False), (10, 8, True), (6, 6, True), (5, 5, False)):
            gi = A.grid_intervals({"b0": boot_with(n32, n4), "b1": boot_with(10, 10)}, self.pred, B=100)
            self.assertEqual(gi["n_boots"], 2 if complete else 1, (n32, n4))
        gi = A.grid_intervals({"b0": boot_with(10, 7), "b1": boot_with(10, 10)}, self.pred, B=100)
        self.assertEqual(A.grid_label(gi)["label"], A.LABEL_UNRESOLVED)
        with mock.patch.object(G, "MAX_LEN_COUNT_DIFF", 5):                                 # mutation: no balance rule
            self.assertEqual(A.grid_intervals({"b0": boot_with(10, 7), "b1": boot_with(10, 10)}, self.pred, B=100)["n_boots"], 2)
        with mock.patch.object(G, "MIN_EVENTS_CELL", 3):                                    # mutation: the old floor
            self.assertEqual(A.grid_intervals({"b0": boot_with(5, 5), "b1": boot_with(10, 10)}, self.pred, B=100)["n_boots"], 2)

    def test_increments_boundary_and_names(self):
        m = {8: 1.0, 11: 2.0, 12: 3.0, 15: 4.0, 16: 5.0, 23: 6.0}
        inc = A.increments(m)
        self.assertEqual([inc[k] for k in A.INC_NAMES], [1.0] * 5)
        self.assertEqual((inc["total"], inc["16-8"], inc["boundary"]), (5.0, 4.0, 2.0))
        m2 = {8: 1.0, 11: 1.0, 12: 2.0, 15: 2.0, 16: 3.0, 23: 3.0}                  # boundary-only: B = T
        self.assertEqual(A.increments(m2)["boundary"], A.increments(m2)["total"])
        for (a, b), k in zip(G.WITHIN_GRAPH + G.BOUNDARY, ("8->11", "12->15", "16->23", "11->12", "15->16")):
            self.assertEqual(f"{a}->{b}", k)

    def test_share_is_computed_inside_one_resample(self):
        gi, _ = self.gl([GRAPH_PROFILE] * 2, sd=0.1)
        self.assertGreater(gi["share"]["n_draws"] + gi["share"]["n_bad"], 500)
        self.assertLessEqual(gi["share"]["lo"], gi["share"]["point"] + 1e-9)
        self.assertGreaterEqual(gi["share"]["hi"], gi["share"]["point"] - 1e-9)

    def test_mult_divides_by_the_formula_value(self):
        rng = random.Random(3)
        c = mk_cells({b: 2.0 for b in G.B_GRID}, self.pred, rng, sd=0.0)
        m = A.mult_by_boot(c, self.pred)
        for b in G.B_GRID:
            self.assertAlmostEqual(m[b], 2.0, places=6)
        self.assertAlmostEqual(A.mult_by_boot(c, 2 * self.pred)[8], 1.0, places=6)


# =============================================================== audit r2: the old epoch structure and the position balance =====================
def old_runner_epochs(model, b, seq, scale):
    """The structure of the audited rev: the background is renewed when its token count runs out (xl_spec N_BG - NEED_TOK at the modelled decode step), so how many events share an epoch
    depends on how long the events REALLY take (`scale` x the model).  Returns [(length, epoch position)]."""
    st = L.step_s(model, b)
    usable = L.N_BG - L.NEED_TOK
    out, t, pos = [], None, 0
    dur = lambda ln: scale * (XS.prefill_s(model, ln) + XS.xfer_s(model, G.PATH, ln) + L.join_window_nominal_s(model, b, ln) + L.CLIENT_S)  # noqa: E731
    for n, ln in enumerate(seq):
        if t is None or t / st > usable:
            t = b * L.RAMP_STAGGER_S + 1 + L.SETTLE_S + 1 + L.quiet_s(model, G.PATH, ln, b)
            pos = 0
        out.append((ln, pos))
        pos += 1
        t += dur(ln) + L.quiet_s(model, G.PATH, seq[min(n + 1, len(seq) - 1)], b)
    return out


def new_epochs(plan_seq):
    return [(ln, i % 2) for i, ln in enumerate(plan_seq)]


def pattern_cells(m, struct_by_b, rng, step, sd32=0.194, sd4=0.022, e4=0.4):
    out = {}
    pred = G.pred_diff_ms("a31")
    for b in G.B_GRID:
        v4, v32 = [], []
        for ln, pos in struct_by_b[b]:
            if ln == 32768:
                v32.append(e4 + pred * m[b] - step * pos + rng.gauss(0, sd32))
            else:
                v4.append(e4 + rng.gauss(0, sd4))
        out[(b, 4096)], out[(b, 32768)] = v4, v32
    return out


class OldStructureDefectTest(unittest.TestCase):
    """Audit r2: with the token-based renewal and event times shorter than modelled, the number of events per epoch differs between b values, the first length takes positions 0 / 2 in the
    longer epochs, and an epoch-position pattern then looks like a boundary effect.  The repaired structure (2 events per epoch, order flipping every epoch) must not do that."""

    def structures(self, scale, kind):
        plan = G.make_plan()
        out = {}
        for blk in (0, 1):
            g = next(b for b in plan["boots"] if b["block"] == blk and b["kind"] == "G")
            st = {}
            for s_ in [x for x in g["program"] if x["kind"] == "R_phase"]:
                seq = [x["L"] for x in s_["blocks"]]
                if kind == "old":                                                               # the r1 plan: strict 4k/32k alternation from the opening length
                    other = 32768 if seq[0] == 4096 else 4096
                    seq = [seq[0], other] * (len(seq) // 2)
                    st[s_["b"]] = old_runner_epochs("a31", s_["b"], seq, scale)
                else:
                    st[s_["b"]] = new_epochs(seq)
            out[blk] = st
        return out

    def labels(self, kind, scale, step, n=10):
        st = self.structures(scale, kind)
        prof = profile_for_share(0.5)                                                                              # half-and-half truth: boundary share 1/2
        res = collections.Counter()
        for s_ in range(n):
            rng = random.Random(1000 + s_)
            boots = {f"g{blk}": pattern_cells(prof, st[blk], rng, step) for blk in (0, 1)}
            gi = A.grid_intervals(boots, G.pred_diff_ms("a31"), seed=s_, B=200)
            res[A.grid_label(gi)["label"]] += 1
        return res, gi

    def test_the_old_structure_has_epochs_of_unequal_size_and_the_new_one_does_not(self):
        sizes = lambda st: {b: sorted({sum(1 for (ln, pos) in v if pos == 0) for _ in [0]}) for b, v in st[0].items()}  # noqa: E731
        old = self.structures(0.7, "old")
        n_epochs = {b: sum(1 for (ln, pos) in v if pos == 0) for b, v in old[0].items()}
        self.assertGreater(len(set(n_epochs.values())), 1, n_epochs)                           # epochs per phase differ between b values
        new = self.structures(0.7, "new")
        self.assertEqual({sum(1 for (ln, pos) in v if pos == 0) for blk in new.values() for v in blk.values()}, {10})
        for scale in (0.7, 0.8, 0.9, 1.0, 1.2):                                                 # (ii) the new composition does not move with the event time
            self.assertEqual(self.structures(scale, "new"), new)

    def test_the_old_structure_labels_a_half_and_half_truth_wrongly_the_new_one_does_not(self):
        old_labels, _ = self.labels("old", 0.7, 0.32)
        new_labels, _ = self.labels("new", 0.7, 0.32)
        self.assertGreater(old_labels[A.LABEL_GRAPH] + old_labels[A.LABEL_BG], 0, old_labels)  # (iii) the audited defect reproduces: an attribution label on a half-and-half truth
        self.assertEqual(new_labels[A.LABEL_GRAPH] + new_labels[A.LABEL_BG], 0, new_labels)

    def test_position_balance_flags_uneven_loss(self):
        even = [(b, ln, p) for b in G.B_GRID for ln in (4096, 32768) for p in (0, 1) * 5]
        pb = A.position_balance(even)
        self.assertAlmostEqual(pb["range"], 0.0)
        lost = [r for r in even if not (r[0] == 12 and r[1] == 32768 and r[2] == 1)]      # b = 12 loses all of its 32k events at position 1
        self.assertAlmostEqual(A.position_balance(lost)["range"], 0.5, places=6)
        gi = crafted(share=(0.9, 0.85, 0.95))
        gi["position_range"] = 0.3
        self.assertEqual(A.grid_label(gi)["label"], A.LABEL_UNRESOLVED)
        self.assertIn("epoch position", A.grid_label(gi)["reason"])
        gi["position_range"] = 0.2
        self.assertEqual(A.grid_label(gi)["label"], A.LABEL_GRAPH)
        with mock.patch.object(G, "POS_RANGE_MAX", 0.5):                                       # mutation: no position rule
            gi["position_range"] = 0.3
            self.assertEqual(A.grid_label(gi)["label"], A.LABEL_GRAPH)
        gi["position_range"] = float("inf")                                                    # positions missing -> blocked
        self.assertEqual(A.grid_label(gi)["label"], A.LABEL_UNRESOLVED)

    def test_end_to_end_uneven_loss_gives_no_label(self):
        tmp = tempfile.mkdtemp()
        raw = grid_raw(tmp, BG_PROFILE, "unbal", event_sd=0.05)
        base = A.analyze(raw)["GRID"]["models"]["a31"]["server"]
        self.assertEqual((base["label"]["label"], base["intervals"]["position_range"]), (A.LABEL_BG, 0.0))
        # remove the position-1 32k events of b = 12 in BOTH boots (a loss that keeps 5 of 10 events: the cell stays 'complete' under C but the positions are unbalanced)
        for bid in ("XGRID_g0", "XGRID_g1"):
            p = raw / "boots" / f"{bid}.attempt0" / "events.jsonl"
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            for e in rows:
                if e.get("kind") == "R_event" and e["b"] == 12 and e["L"] == 32768 and e["epoch_pos"] == 1:
                    e["error"] = "dropped in the test"
            p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
        r = A.analyze(raw)["GRID"]["models"]["a31"]["server"]
        self.assertGreater(r["intervals"]["position_range"], G.POS_RANGE_MAX)
        self.assertEqual(r["label"]["label"], A.LABEL_UNRESOLVED)


# =============================================================== stall filter ========================================================================
def chunks_every(step, t0, t1, hold=None, gap=None):
    """(t_ns, n) chunk stamps every `step` s on [t0, t1]; `gap`=(a, b): no chunk inside (a, b)."""
    out, n, t = [], 0, t0
    while t < t1:
        t += step
        if gap and gap[0] < t < gap[1]:
            continue
        n += 1
        out.append((int(t * 1e9), n))
    return out


class StallTest(unittest.TestCase):
    def curves(self, gaps):
        return [A.XA.curve(chunks_every(0.01, 0.0, 20.0, gap=g)) for g in gaps]

    def test_all_streams_silent_together_is_a_stall(self):
        st = A.stall_intervals(self.curves([(5.0, 5.5)] * 3))
        self.assertEqual(len(st), 1)
        self.assertAlmostEqual(st[0][1] - st[0][0], 0.5, delta=0.03)

    def test_one_live_stream_is_no_stall(self):
        self.assertEqual(A.stall_intervals(self.curves([(5.0, 5.5), (5.0, 5.5), (30, 31)])), [])

    def test_short_overlap_is_no_stall_and_the_constant_decides(self):
        cur = self.curves([(5.0, 5.5), (5.0, 5.5), (5.35, 5.9)])                       # the three gaps overlap for 0.15 s only
        self.assertEqual(A.stall_intervals(cur), [])
        with mock.patch.object(G, "STALL_MIN_S", 0.1):                                   # mutation: a lower line -> the same data is a stall
            self.assertEqual(len(A.stall_intervals(cur, G.STALL_MIN_S)), 1)

    def test_a_gap_below_the_line_is_no_stall(self):
        self.assertEqual(A.stall_intervals(self.curves([(5.0, 5.15)] * 3)), [])

    def test_overlap_helper(self):
        self.assertTrue(A.overlaps([(1, 2)], [(1.5, 3)]))
        self.assertFalse(A.overlaps([(1, 2)], [(2, 3)]))
        self.assertFalse(A.overlaps([], [(0, 9)]))


# =============================================================== server step time of one event =======================================================
class ServerExtraTest(unittest.TestCase):
    def timeline(self, b, pre_ms, join_ms, post_ms, offset=1000.0, t_send=50.0, t_first=52.0, t_end=54.0):
        """Decode-log text: running == b at pre_ms steps before t_first and post_ms steps after t_end; running == b + 1 at join_ms steps in between (perf seconds + offset)."""
        lines, t, ctr = [], t_send - 3.0, 1
        while t < t_end + 3.0:
            running, step = (b + 1, join_ms) if t_first <= t < t_end else (b, pre_ms if t < t_first else post_ms)
            t += step / 1e3
            ctr += 1
            lines.append(f"{S.utc_stamp(S.WALL0 + t + offset - 1000.0)} Decode batch [{ctr}], #running-req: {running}, #full token: 1, cuda graph: True, gen throughput (token/s): 1.0")
        return "\n".join(lines)

    def event(self, text, b, offset=1000.0 + S.WALL0 - 1000.0):
        dec = A.parse_decode_steps(text)
        return A.event_server_extra(dec, {"t_send": 50.0, "t_dec_first": 52.0, "t_dec_end": 54.0}, b, S.WALL0)

    def test_extra_is_join_minus_baseline_in_ms(self):
        r = self.event(self.timeline(8, 10.0, 12.5, 10.0), 8)
        self.assertAlmostEqual(r["extra_ms"], 2.5, delta=0.1)
        self.assertGreater(r["n_join"], 100)

    def test_drift_is_removed_by_the_two_sided_baseline(self):
        r = self.event(self.timeline(8, 10.0, 12.5, 11.0), 8)               # the bg-only step drifts 10 -> 11 ms; the join (midway) sits on ~10.5
        self.assertAlmostEqual(r["extra_ms"], 2.0, delta=0.25)
        pre_only = r["join_ms"] - r["pre_ms"]
        self.assertGreater(pre_only - r["extra_ms"], 0.3)                    # a pre-only baseline would be off by ~0.5 ms (mutation: single-sided baseline fails the 0.25 bound)

    def test_event_with_a_thin_window_is_excluded(self):
        self.assertTrue(self.event(self.timeline(8, 10.0, 12.5, 10.0), 9)["excluded"].startswith("LOG_WINDOW_THIN"))   # wrong batch size: nothing matches
        thin = self.timeline(8, 10.0, 12.5, 10.0).split("\n")
        r = self.event("\n".join(thin[:len(thin) // 2]), 8)
        self.assertIn("excluded", r)
        with mock.patch.object(G, "MIN_JOIN_GAPS", 0), mock.patch.object(G, "MIN_BASE_GAPS", 0):   # mutation: no thin-window rule -> a ZeroDivision or a bogus value instead of an exclusion
            try:
                bogus = self.event("\n".join(thin[:len(thin) // 2]), 8)
                self.assertNotIn("excluded", bogus)
            except ZeroDivisionError:
                pass

    def test_records_outside_the_event_windows_are_not_inputs(self):
        """B1 (2026-11-01): a boot's log also holds warm-up and other-phase lines.  Slow lines with the join batch size far before the event (a warm-up burst) must not move the value."""
        base = self.timeline(8, 10.0, 12.5, 10.0)
        warm = "\n".join(f"{S.utc_stamp(S.WALL0 + 20.0 + 0.030 * i)} Decode batch [{100 + i}], #running-req: 9, #full token: 1, cuda graph: True, gen throughput (token/s): 1.0" for i in range(200))
        clean = self.event(base, 8)["extra_ms"]
        polluted = self.event(warm + "\n" + base, 8)["extra_ms"]
        self.assertAlmostEqual(clean, polluted, places=6)
        with mock.patch.object(G, "JOIN_LINE_PAD_S", 1000.0):                       # mutation: no window on the join lines -> the warm-up lines enter and move the value
            self.assertGreater(abs(self.event(warm + "\n" + base, 8)["extra_ms"] - clean), 1.0)

    def test_clock_offset_is_applied(self):
        dec = A.parse_decode_steps(self.timeline(8, 10.0, 12.5, 10.0))
        w = {"t_send": 50.0, "t_dec_first": 52.0, "t_dec_end": 54.0}
        self.assertIn("excluded", A.event_server_extra(dec, w, 8, S.WALL0 + 40.0))      # a wrong offset leaves the windows empty
        self.assertNotIn("excluded", A.event_server_extra(dec, w, 8, S.WALL0))

    def test_graph_false_lines_are_not_steps(self):
        text = self.timeline(8, 10.0, 12.5, 10.0).replace("cuda graph: True", "cuda graph: False")
        self.assertIn("excluded", self.event(text, 8))


# =============================================================== end to end on synthetic raw directories =============================================
def grid_raw(tmp, profile, name="raw", stalls=(), seeds=(1, 2), event_sd=0.15, models=("a31",), noise_b=None):
    raw = Path(tmp) / name
    metas = []
    for i, sd_ in enumerate(seeds):
        model = models[i % len(models)]
        bid = f"XGRID_g{i}"
        pred = G.pred_diff_ms(model)
        S.synth_boot(raw / "boots" / f"{bid}.attempt0", bid, model, {b: pred * profile[b] for b in profile}, seed=sd_, event_sd_ms=event_sd,
                     stalls=list(stalls) if i == 0 else [], noise_b=noise_b, first_lo_by_b={b: (b in (8, 12, 16)) != (i == 1) for b in G.B_GRID})
        metas.append(S.meta(bid, "G", model, block=i))
    S.write_raw(raw, metas)
    return raw


class EndToEndGridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.bg = A.analyze(grid_raw(cls.tmp, BG_PROFILE, "bg"))
        cls.gr = A.analyze(grid_raw(cls.tmp, GRAPH_PROFILE, "gr"))
        cls.fl = A.analyze(grid_raw(cls.tmp, FLAT_PROFILE, "fl"))
        cls.mx = A.analyze(grid_raw(cls.tmp, MIXED_PROFILE, "mx"))

    def test_background_count_profile(self):
        self.assertEqual(self.bg["labels"]["GRID|a31"], A.LABEL_BG)
        g = self.bg["GRID"]["models"]["a31"]
        self.assertEqual(g["client"]["label"]["label"], A.LABEL_BG)                                  # the client-chunk parallel value reads the same way
        self.assertTrue(g["judging"])
        self.assertAlmostEqual(g["pred_diff_ms"], 1.79, delta=0.01)

    def test_graph_profile(self):
        self.assertEqual(self.gr["labels"]["GRID|a31"], A.LABEL_GRAPH)

    def test_half_and_half_profile(self):
        self.assertEqual(self.mx["labels"]["GRID|a31"], A.LABEL_UNRESOLVED)

    def test_flat_profile(self):
        self.assertEqual(self.fl["labels"]["GRID|a31"], A.LABEL_NOT_REPRODUCED)

    def test_server_and_client_values_agree_on_synthetic_data(self):
        g = self.bg["GRID"]["models"]["a31"]
        for b in G.B_GRID:
            self.assertAlmostEqual(g["server"]["intervals"]["mult_point"][b], g["client"]["intervals"]["mult_point"][b], delta=0.12)

    def test_result_is_json_serialisable_and_the_cli_writes_it(self):
        json.dumps(self.bg, sort_keys=True, default=str)
        raw = Path(self.tmp) / "bg"
        out = Path(self.tmp) / "out.json"
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.main([str(raw), "--out", str(out)]), 0)
        self.assertEqual(json.loads(out.read_text())["labels"]["GRID|a31"], A.LABEL_BG)

    def test_every_event_is_used_without_stalls(self):
        for bid, c in self.bg["GRID"]["exclusion_counts"].items():
            self.assertEqual((c["events"], c["server_valid"], c["client_valid"], c["stall_excluded"], c["other_excluded"]), (120, 120, 120, 0, 0))

    def test_nano_is_descriptive_and_a31_judges(self):
        raw = grid_raw(self.tmp, BG_PROFILE, "mix", models=("a31", "nano"), event_sd=0.01)
        r = A.analyze(raw)
        self.assertTrue(r["GRID"]["models"]["nano"]["server"]["label"].get("descriptive_only"))
        self.assertFalse(r["GRID"]["models"]["a31"]["server"]["label"].get("descriptive_only", False))

    def test_stall_in_the_join_window_excludes_the_event_everywhere(self):
        raw = grid_raw(self.tmp, BG_PROFILE, "stall_join", stalls=[(16, 7, 0.6, "join_end")])
        r = A.analyze(raw)
        c = r["GRID"]["exclusion_counts"]["XGRID_g0"]
        self.assertEqual((c["stall_excluded"], c["server_valid"], c["client_valid"]), (1, 119, 119))
        st = r["GRID"]["stalls"]
        self.assertEqual(len(st), 1)
        self.assertGreater(st[0]["dur_s"], 0.5)
        self.assertEqual((st[0]["b"], st[0]["events_hit"]), (16, [7]))                        # event index 7 of b = 16
        reason = [e for e in r["GRID"]["events"]["XGRID_g0"] if e["reason"]]
        self.assertEqual([e["reason"] for e in reason], ["BG_ALL_STALL_IN_WINDOW"])
        # mutation: without the filter the client-chunk value of that event is inflated by the stall (server value is not touched by a delivery stall)
        with mock.patch.object(A, "stall_intervals", lambda *a, **k: []):
            r2 = A.analyze(raw)
        c2 = r2["GRID"]["exclusion_counts"]["XGRID_g0"]
        self.assertEqual((c2["stall_excluded"], c2["client_valid"]), (0, 120))
        g1, g2 = r["GRID"]["models"]["a31"]["client"]["intervals"]["mult_point"][16], r2["GRID"]["models"]["a31"]["client"]["intervals"]["mult_point"][16]
        self.assertGreater(abs(g2 - g1), 0.05)

    def test_stall_in_a_quiet_interval_contaminates_the_epoch_for_the_client_value_only(self):
        raw = grid_raw(self.tmp, BG_PROFILE, "stall_quiet", stalls=[(12, 2, 0.3, "quiet")])
        r = A.analyze(raw)
        c = r["GRID"]["exclusion_counts"]["XGRID_g0"]
        self.assertEqual(c["server_valid"], 120)
        self.assertEqual(c["client_epoch_contaminated_events"], 2)                           # the epoch = 2 events
        self.assertEqual(c["client_valid"], 118)
        with mock.patch.object(A, "stall_intervals", lambda *a, **k: []):
            self.assertEqual(A.analyze(raw)["GRID"]["exclusion_counts"]["XGRID_g0"]["client_epoch_contaminated_events"], 0)

    def test_a_clock_pair_error_shows_up_as_excluded_events(self):
        raw = grid_raw(self.tmp, BG_PROFILE, "badclock", seeds=(1, 2))
        p = raw / "boots" / "XGRID_g0.attempt0" / "events.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        for e in rows:
            if e.get("wall_ref"):
                e["wall_ref"]["wall_s"] += 5000.0
        p.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
        c = A.analyze(raw)["GRID"]["exclusion_counts"]["XGRID_g0"]
        self.assertEqual(c["server_valid"], 0)
        self.assertEqual(c["client_valid"], 120)

    def test_gate_failure_and_descriptive_flags_in_the_summary_labels(self):
        raw = grid_raw(self.tmp, BG_PROFILE, "gatefail", models=("a31", "nano"), event_sd=0.05)
        S.write_raw(raw, [json.loads((raw / "plan.json").read_text())["plan"]["boots"][i] for i in (0, 1)], gate_ok=False)
        r = A.analyze(raw)
        self.assertIn("[gate 실패]", r["labels"]["GRID|nano"])
        self.assertIn("(기술값)", r["labels"]["GRID|nano"])
        self.assertIn("[gate 실패]", r["labels"]["GRID|a31"])
        self.assertTrue(r["GRID"]["models"]["nano"]["server"]["label"]["gate_failed"])
        self.assertNotIn("(기술값)", r["labels"]["GRID|a31"])

    def test_exclusions_are_reported_per_boot_b_and_length(self):
        raw = grid_raw(self.tmp, BG_PROFILE, "stall_cell", stalls=[(16, 6, 0.6, "join_end")])           # event 6 of b = 16: epoch 4, position 0, 32k (order flips every epoch)
        cells = A.analyze(raw)["GRID"]["exclusion_by_cell"]["XGRID_g0"]
        self.assertEqual(set(cells), {f"b{b}|L{L}" for b in G.B_GRID for L in G.R_LENGTHS})
        self.assertEqual(cells["b16|L32768"], {"events": 10, "server_valid": 9, "excluded_stall": 1, "excluded_other": 0})
        self.assertEqual(cells["b16|L4096"]["server_valid"], 10)

    def test_substrate_marks_are_summarised(self):
        raw = grid_raw(self.tmp, BG_PROFILE, "smi", seeds=(1, 2))
        p = raw / "boots" / "XGRID_g0.attempt0" / "events.jsonl"
        extra = [{"kind": "MARK", "name": n, "b": 8, "smi": {"rows": ["0, 1410, 1215, 250.1, 40, 0x0000000000000000", "1, 1395, 1215, 300.0, 55, 0x0000000000000080"]}}
                 for n in ("R_phase_start", "R_phase_end")]
        p.write_text(p.read_text() + "\n".join(json.dumps(x) for x in extra) + "\n")
        sub = A.analyze(raw)["GRID"]["substrate"]["XGRID_g0"]
        self.assertTrue(sub[8]["limited"])
        self.assertAlmostEqual(sub[8]["gpu1_sm_mhz_mean"], 1395.0)
        self.assertFalse(A.substrate_summary([{"kind": "MARK", "name": "R_phase_start", "b": 8, "smi": {"rows": ["1, 1395, 1215, 300.0, 55, 0x0000000000000001"]}}])[8]["limited"])   # idle bit only


class EndToEndMMTest(unittest.TestCase):
    def raw_with_d0(self, tmp, status, health, d_sets=None):
        raw = Path(tmp) / "raw"
        metas = []
        boots = mm_case(tmp, [{}, {}, {}], d_sets or [keys(24), {}, {}])
        for bid, bt in boots.items():
            d = raw / "boots" / f"{bid}.attempt0"
            d.mkdir(parents=True)
            (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in bt["events"]) + "\n")
            res = {"status": "OK"}
            if bid == "XGRID_d0":
                res = {"status": status, "health_log": health}
            (d / "result.json").write_text(json.dumps(res))
            metas.append(S.meta(bid, bt["meta"]["kind"], "nano", mode=bt["meta"]["mode"]))
        S.write_raw(raw, metas)
        return raw

    def test_mismatch_data_of_a_not_ok_attempt_is_used_after_a_clean_serial_end_check(self):
        good = [{"where": "MM_rep1_end", "n_session_hits": 0, "prefill_http_ok": True}, {"where": "MM_serial_end", "n_session_hits": 0, "prefill_http_ok": True}]
        # D: the mismatches sit in the pairs with the REUSED boot d0 AND in the pair (d1, d2) -> the label stands
        r = A.analyze(self.raw_with_d0(tempfile.mkdtemp(), "SESSION_DEAD", good, d_sets=[keys(24), keys(10, 40), {}]))
        self.assertEqual(r["labels"]["MM"], A.LABEL_DISAGG_ONLY)
        self.assertEqual(r["mm_from_not_ok_attempt"], ["XGRID_d0"])
        self.assertEqual(r["MM"]["reused_boot_check"]["n_diff"], 10)
        self.assertEqual(r["GRID"]["models"], {})                                              # never used for the grid
        # D (audit r2 D): the mismatches only sit in pairs with the reused boot -> the pair without it shows 0/80 -> no label
        r2 = A.analyze(self.raw_with_d0(tempfile.mkdtemp(), "SESSION_DEAD", good))
        self.assertEqual(r2["labels"]["MM"], A.LABEL_UNRESOLVED)
        self.assertTrue(r2["MM"]["reused_boot_check"]["blocked"])
        self.assertIn("disagg_only_blocked", r2["MM"]["labels"]["detail"])
        with mock.patch.object(G, "MM_REUSE_MIN_DIFF_PER_80", 0):                               # mutation: no extra requirement
            self.assertEqual(A.analyze(self.raw_with_d0(tempfile.mkdtemp(), "SESSION_DEAD", good))["labels"]["MM"], A.LABEL_DISAGG_ONLY)
        # a boot that was OK is not "reused": the same mismatch pattern keeps its label
        self.assertEqual(A.analyze(self.raw_with_d0(tempfile.mkdtemp(), "OK", good))["labels"]["MM"], A.LABEL_DISAGG_ONLY)
        bad = [{"where": "MM_serial_end", "n_session_hits": 1, "prefill_http_ok": True}]
        self.assertEqual(A.analyze(self.raw_with_d0(tempfile.mkdtemp(), "SESSION_DEAD", bad))["labels"]["MM"], "NOT_ADJUDICATED_missing_boots_or_requests")
        self.assertEqual(A.analyze(self.raw_with_d0(tempfile.mkdtemp(), "SESSION_DEAD", []))["labels"]["MM"], "NOT_ADJUDICATED_missing_boots_or_requests")
        down = [{"where": "MM_serial_end", "n_session_hits": 0, "prefill_http_ok": False}]
        self.assertEqual(A.analyze(self.raw_with_d0(tempfile.mkdtemp(), "SESSION_DEAD", down))["labels"]["MM"], "NOT_ADJUDICATED_missing_boots_or_requests")
        self.assertIn("prefill_batch_log_lines_descriptive", r["MM"]["modes"]["D"])

    def test_analyze_reads_mm_from_a_raw_directory(self):
        tmp = tempfile.mkdtemp()
        raw = Path(tmp) / "raw"
        metas = []
        boots = mm_case(tmp, [{}, {}, {}], [keys(24), {}, {}])
        for bid, bt in boots.items():
            d = raw / "boots" / f"{bid}.attempt0"
            d.mkdir(parents=True)
            (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in bt["events"]) + "\n")
            (d / "result.json").write_text(json.dumps({"status": "OK"}))
            metas.append(S.meta(bid, bt["meta"]["kind"], "nano", mode=bt["meta"]["mode"]))
        S.write_raw(raw, metas)
        r = A.analyze(raw)
        self.assertEqual(r["labels"]["MM"], A.LABEL_DISAGG_ONLY)
        self.assertEqual(r["MM"]["pair_sums"]["D"]["n_diff"], 48)
        S.write_raw(raw, metas, gate_ok=False)
        self.assertEqual(A.analyze(raw)["labels"]["MM"], "NOT_ADJUDICATED_gate")


if __name__ == "__main__":
    unittest.main()
