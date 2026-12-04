"""CPU tests of pf_rules.py: slope / interval / saturation rule, lambda_sat, sec 5 label with boundary values, caution sentence, overlap rule, auxiliary SLO."""
import math
import os
import random
import sys
import unittest

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "tests"))
import preempt_synth  # noqa: F401,E402
import pf_rules as R  # noqa: E402
import pf_spec as S  # noqa: E402


def series(kind, n=300, noise=1.0, seed=1, slope=0.05, level=3.0):
    rng = random.Random(seed)
    ts = [i * 2.0 for i in range(n)]                  # 0..598 s, one sample / 2 s
    if kind == "flat":
        return ts, [level + rng.gauss(0, noise) for _ in ts]
    if kind == "ramp":
        return ts, [level + slope * t + rng.gauss(0, noise) for t in ts]
    if kind == "ramp_first_half_only":                # grows in the first half, flat in the second
        return ts, [level + slope * min(t, 300.0) + rng.gauss(0, noise) for t in ts]
    raise ValueError(kind)


class SlopeTest(unittest.TestCase):
    def test_ols_known(self):
        self.assertAlmostEqual(R.ols_slope([0, 1, 2, 3], [1, 3, 5, 7]), 2.0)
        self.assertIsNone(R.ols_slope([1, 1], [2, 3]))
        self.assertIsNone(R.ols_slope([1], [2]))

    def test_bootstrap_interval_covers_true_slope_and_is_seeded(self):
        xs = [float(i) for i in range(60)]
        rng = random.Random(4)
        ys = [0.5 * x + rng.gauss(0, 2) for x in xs]
        a = R.block_bootstrap_slope(xs, ys, seed=5)
        b = R.block_bootstrap_slope(xs, ys, seed=5)
        self.assertEqual(a, b)
        self.assertLess(a["lo"], 0.5)
        self.assertGreater(a["hi"], 0.5)
        self.assertGreater(a["lo"], 0)

    def test_flat_series_interval_contains_zero(self):
        xs = [float(i) for i in range(60)]
        ys = [3 + random.Random(i).gauss(0, 1) for i in range(60)]
        r = R.block_bootstrap_slope(xs, ys)
        self.assertLess(r["lo"], 0)
        self.assertGreater(r["hi"], 0)

    def test_bins(self):
        xs, ys = R.bin_series([0, 1, 2, 11, 12, 25], [1, 3, 5, 10, 20, 7], 0, 30, 10)
        self.assertEqual(ys, [3.0, 15.0, 7.0])
        self.assertEqual(xs, [5.0, 15.0, 25.0])

    def test_empty_bins_skipped_and_out_of_range_ignored(self):
        xs, ys = R.bin_series([1, 29, 35], [4, 6, 9], 0, 30, 10)
        self.assertEqual(ys, [4.0, 6.0])


class SaturationTest(unittest.TestCase):
    def test_flat_is_not_saturated(self):
        t, y = series("flat")
        r = R.saturation(t, y)
        self.assertEqual(r["status"], "OK")
        self.assertFalse(r["saturated"])

    def test_ramp_is_saturated(self):
        t, y = series("ramp")
        r = R.saturation(t, y)
        self.assertTrue(r["saturated"])
        self.assertGreater(r["lo"], 0)
        self.assertAlmostEqual(r["slope"], 0.05, delta=0.02)

    def test_only_second_half_counts(self):
        t, y = series("ramp_first_half_only")
        self.assertFalse(R.saturation(t, y)["saturated"])
        t2, y2 = series("flat")
        y3 = [v + (0.1 * x if x >= 300 else 0) for x, v in zip(t2, y2)]
        self.assertTrue(R.saturation(t2, y3)["saturated"])

    def test_too_few_bins_is_no_data_and_not_saturated(self):
        r = R.saturation([301, 305], [9, 99])
        self.assertEqual(r["status"], "NO_DATA")
        self.assertFalse(r["saturated"])

    def test_decreasing_queue_is_not_saturated(self):
        t, y = series("ramp", slope=-0.02, level=20)
        self.assertFalse(R.saturation(t, y)["saturated"])

    def test_lower_bound_exactly_at_zero_is_not_saturated(self):
        # constant series: every bootstrap slope is 0 -> lo == 0 -> not > 0
        t = [i * 2.0 for i in range(300)]
        self.assertFalse(R.saturation(t, [4.0] * 300)["saturated"])


class FirstSaturatedTest(unittest.TestCase):
    def rung(self, rate, sat, status="OK"):
        return {"rate": rate, "saturation": {"status": status, "saturated": sat}}

    def test_first_saturated_rung(self):
        r = R.first_saturated([self.rung(0.3, False), self.rung(0.4, False), self.rung(0.5, True), self.rung(0.6, True)])
        self.assertEqual((r["status"], r["lambda_sat"]), ("OK", 0.5))

    def test_saturated_at_floor(self):
        r = R.first_saturated([self.rung(0.3, True)])
        self.assertEqual(r["status"], "SATURATED_AT_FLOOR")
        self.assertIsNone(r["lambda_sat"])

    def test_no_saturation(self):
        r = R.first_saturated([self.rung(0.3, False), self.rung(0.4, False)])
        self.assertEqual((r["status"], r["lambda_sat"]), ("NO_SATURATION", None))

    def test_no_data_rung_blocks(self):
        r = R.first_saturated([self.rung(0.3, False), self.rung(0.4, False, "NO_DATA"), self.rung(0.5, True)])
        self.assertEqual(r["status"], "NO_DATA")


def cell(retracted, requests, rec_tok, pre_tok, n_runs=4):
    return {"retracted": retracted, "requests": requests, "recomputed_tokens": rec_tok, "prefill_tokens": pre_tok, "n_runs": n_runs}


SAT = {"status": "OK", "saturated": True}                  # the pooled 1.2 lambda_sat cell is saturated (audit r1 M3): the nominal positions are confirmed


class LabelTest(unittest.TestCase):
    def lab(self, c06, c09, **kw):
        kw.setdefault("sat12", SAT)
        return R.frequency_label({0.6: c06, 0.9: c09}, **kw)["label"]

    def test_fold_both_below_one_percent(self):
        self.assertEqual(self.lab(cell(9, 1000, 99, 10000), cell(0, 1000, 0, 10000)), "접음")

    def test_exactly_one_percent_is_not_fold(self):
        self.assertEqual(self.lab(cell(10, 1000, 0, 10000), cell(0, 1000, 0, 10000)), "보류")
        self.assertEqual(self.lab(cell(0, 1000, 100, 10000), cell(0, 1000, 0, 10000)), "보류")

    def test_one_cell_above_one_percent_is_hold_even_if_other_is_zero(self):
        self.assertEqual(self.lab(cell(0, 1000, 0, 10000), cell(11, 1000, 0, 10000)), "보류")

    def test_keep_at_exactly_five_percent(self):
        self.assertEqual(self.lab(cell(50, 1000, 0, 10000), cell(0, 1000, 0, 10000)), "유지")
        self.assertEqual(self.lab(cell(0, 1000, 0, 10000), cell(0, 1000, 500, 10000)), "유지")

    def test_just_below_five_percent_is_hold(self):
        self.assertEqual(self.lab(cell(49, 1000, 0, 10000), cell(0, 1000, 0, 10000)), "보류")
        self.assertEqual(self.lab(cell(0, 1000, 499, 10000), cell(0, 1000, 0, 10000)), "보류")

    def test_keep_wins_over_fold_in_the_other_cell(self):
        self.assertEqual(self.lab(cell(0, 1000, 0, 10000), cell(60, 1000, 0, 10000)), "유지")

    def test_tokens_alone_can_keep(self):
        self.assertEqual(self.lab(cell(0, 1000, 600, 10000), cell(0, 1000, 0, 10000)), "유지")

    def test_integer_edges_do_not_use_floats(self):
        # 1/100 requests is exactly 1 % -> not < 1 %; 0.99 % with large counts is fold
        self.assertEqual(self.lab(cell(1, 100, 0, 10000), cell(0, 100, 0, 10000)), "보류")
        self.assertEqual(self.lab(cell(99, 10000, 0, 10000), cell(0, 100, 0, 10000)), "접음")

    def test_too_few_runs_withholds_the_label(self):
        r = R.frequency_label({0.6: cell(0, 1000, 0, 10000, n_runs=3), 0.9: cell(0, 1000, 0, 10000)}, sat12=SAT)
        self.assertEqual(r["label"], "판정 불가")
        self.assertIn("3 valid runs", r["reason"])

    def test_missing_cell_withholds(self):
        self.assertEqual(R.frequency_label({0.6: cell(0, 1000, 0, 10000)})["label"], "판정 불가")

    def test_empty_denominator_withholds(self):
        self.assertEqual(R.frequency_label({0.6: cell(0, 0, 0, 0), 0.9: cell(0, 1000, 0, 10000)})["label"], "판정 불가")

    def test_other_fractions_are_ignored(self):
        cells = {0.6: cell(0, 1000, 0, 10000), 0.9: cell(0, 1000, 0, 10000), 1.2: cell(900, 1000, 9000, 10000)}
        self.assertEqual(R.frequency_label(cells, sat12=SAT)["label"], "접음")

    # ---- audit r1 M1: lower / upper bound of the retracted-request count ----
    def test_bounds_with_the_same_label_keep_it(self):
        c06 = dict(cell(0, 1000, 0, 10000), retracted_hi=5)                      # 0 .. 5 of 1000 = below 1 % either way
        self.assertEqual(self.lab(c06, cell(0, 1000, 0, 10000)), "접음")

    def test_bounds_with_different_labels_are_unobserved(self):
        c06 = dict(cell(0, 1000, 0, 10000), retracted_hi=10)                     # lower 0 % (fold), upper exactly 1 % (hold)
        r = R.frequency_label({0.6: c06, 0.9: cell(0, 1000, 0, 10000)}, sat12=SAT)
        self.assertEqual(r["label"], R.UNOBSERVED)
        self.assertEqual((r["label_lower"], r["label_upper"]), ("접음", "보류"))
        c09 = dict(cell(40, 1000, 0, 10000), retracted_hi=50)                    # hold .. keep
        self.assertEqual(R.frequency_label({0.6: cell(0, 1000, 0, 10000), 0.9: c09}, sat12=SAT)["label"], R.UNOBSERVED)

    def test_keep_on_the_lower_bound_stays_keep(self):
        c06 = dict(cell(50, 1000, 0, 10000), retracted_hi=80)
        self.assertEqual(self.lab(c06, cell(0, 1000, 0, 10000)), "유지")

    # ---- audit r1 M3: the 1.2 lambda_sat cell must be saturated ----
    def test_unsaturated_1_2_cell_withholds_every_label(self):
        for sat in (None, {"status": "OK", "saturated": False}, {"status": "NO_DATA", "saturated": False}, {"status": "ABSENT", "saturated": False}):
            for c06, c09, want in ((cell(0, 1000, 0, 10000), cell(0, 1000, 0, 10000), "접음"), (cell(50, 1000, 0, 10000), cell(0, 1000, 0, 10000), "유지"),
                                   (cell(20, 1000, 0, 10000), cell(0, 1000, 0, 10000), "보류")):
                r = R.frequency_label({0.6: c06, 0.9: c09}, sat12=sat)
                self.assertEqual(r["label"], R.UNLOCATED)
                self.assertEqual(r["label_if_located"], want)                 # recorded, not a label
        self.assertEqual(R.UNLOCATED, "판정 불가(λsat 위치 미확인)")

    def test_default_without_sat12_is_withheld(self):
        self.assertEqual(R.frequency_label({0.6: cell(0, 1000, 0, 10000), 0.9: cell(0, 1000, 0, 10000)})["label"], R.UNLOCATED)


class PooledSaturationTest(unittest.TestCase):
    def runs(self, kind, n=4, **kw):
        return [series(kind, seed=i + 1, **kw) for i in range(n)]

    def test_pooled_ramps_are_saturated_flat_are_not(self):
        self.assertTrue(R.saturation_pooled(self.runs("ramp"), cell_s=600.0)["saturated"])
        r = R.saturation_pooled(self.runs("flat"), cell_s=600.0)
        self.assertEqual(r["status"], "OK")
        self.assertFalse(r["saturated"])
        self.assertEqual(r["n_runs"], 4)

    def test_one_ramping_run_among_flat_ones_is_judged_on_the_pool(self):
        runs = self.runs("flat", n=3, noise=0.3) + [series("ramp", seed=9, slope=0.2, noise=0.3)]
        r = R.saturation_pooled(runs, cell_s=600.0)
        self.assertGreater(r["slope"], 0.0)
        self.assertEqual(r["n_bins"], 4 * 30)

    def test_no_runs_and_too_few_bins_are_no_data(self):
        self.assertEqual(R.saturation_pooled([], cell_s=600.0)["status"], "NO_DATA")
        r = R.saturation_pooled([([301.0, 305.0], [9, 99])], cell_s=600.0)
        self.assertEqual((r["status"], r["saturated"]), ("NO_DATA", False))

    def test_run_level_differences_do_not_hide_saturation(self):
        # audit r2 D1: runs at different queue levels (10/30/60/90), noise sd 8 -- a common slope of 0.05/s saturates, slope 0 does not
        lv = (10.0, 30.0, 60.0, 90.0)
        ramp = [series("ramp", seed=i + 1, level=l, slope=0.05, noise=8.0) for i, l in enumerate(lv)]
        flat = [series("flat", seed=i + 11, level=l, noise=8.0) for i, l in enumerate(lv)]
        self.assertTrue(R.saturation_pooled(ramp, cell_s=600.0)["saturated"])
        self.assertFalse(R.saturation_pooled(flat, cell_s=600.0)["saturated"])

    def test_pooling_does_not_mix_in_runs_by_block(self):
        # deterministic with the seed
        a = R.saturation_pooled(self.runs("ramp"), cell_s=600.0)
        b = R.saturation_pooled(self.runs("ramp"), cell_s=600.0)
        self.assertEqual((a["lo"], a["hi"]), (b["lo"], b["hi"]))


class CautionTest(unittest.TestCase):
    def test_surge_rule(self):
        self.assertTrue(R.admission_surge({0.6: 1.0, 0.9: 6.0})["surge"])
        self.assertFalse(R.admission_surge({0.6: 1.0, 0.9: 2.9})["surge"])          # factor 3 not reached
        self.assertFalse(R.admission_surge({0.6: 0.1, 0.9: 4.9})["surge"])          # below the 5 s floor
        self.assertTrue(R.admission_surge({0.6: 0.1, 0.9: 5.0})["surge"])
        self.assertFalse(R.admission_surge({0.6: 1.0})["known"])

    def test_caution_only_on_fold(self):
        surge = {"surge": True}
        self.assertEqual(R.label_with_caution({"label": "접음"}, surge)["caution"], R.CAUTION_SENTENCE)
        self.assertNotIn("caution", R.label_with_caution({"label": "유지"}, surge))
        self.assertNotIn("caution", R.label_with_caution({"label": "보류"}, surge))
        self.assertNotIn("caution", R.label_with_caution({"label": "접음"}, {"surge": False}))
        self.assertEqual(R.CAUTION_SENTENCE, "압박은 회수가 아니라 첫 토큰 시간 기준 대기 급증으로 나타남")


class RetractRulesTest(unittest.TestCase):
    def test_overlap_fraction(self):
        self.assertEqual(R.window_overlap_frac([]), 0.0)
        self.assertEqual(R.window_overlap_frac([(0, 1)]), 0.0)
        self.assertEqual(R.window_overlap_frac([(0, 1), (1, 2), (2, 3)]), 0.0)          # touching is not overlap
        self.assertEqual(R.window_overlap_frac([(0, 2), (1, 3), (5, 6), (7, 8)]), 0.5)
        self.assertEqual(R.window_overlap_frac([(0, 10), (1, 2), (3, 4)]), 1.0)

    def test_interval_128_threshold(self):
        self.assertFalse(R.needs_interval_128(S.RT_OVERLAP_MAX))
        self.assertTrue(R.needs_interval_128(S.RT_OVERLAP_MAX + 1e-9))
        self.assertFalse(R.needs_interval_128(0.0))

    def test_first_ids(self):
        a = list(range(200))
        self.assertTrue(R.first_ids_equal(a, a[:128] + [9] * 72))
        self.assertFalse(R.first_ids_equal(a, [0] + a[1:127] + [999, 1] + [0] * 72))
        self.assertFalse(R.first_ids_equal(a, a[:100]))


class AuxSloTest(unittest.TestCase):
    idle = {1024: 0.1, 4096: 0.5, 16384: 2.0}

    def test_interp(self):
        self.assertEqual(R.interp_length(self.idle, 1024), 0.1)
        self.assertAlmostEqual(R.interp_length(self.idle, 2560), 0.3)
        self.assertEqual(R.interp_length(self.idle, 100), 0.1)
        self.assertEqual(R.interp_length(self.idle, 99999), 2.0)

    def test_ok_and_boundaries(self):
        self.assertTrue(R.aux_slo_ok(0.3, 0.04, 1024, self.idle, 0.02))                # 3 x 0.1 = 0.3 boundary inclusive, 2 x 0.02 = 0.04 inclusive
        self.assertFalse(R.aux_slo_ok(0.3001, 0.04, 1024, self.idle, 0.02))
        self.assertFalse(R.aux_slo_ok(0.3, 0.0401, 1024, self.idle, 0.02))
        self.assertFalse(R.aux_slo_ok(None, 0.01, 1024, self.idle, 0.02))
        self.assertTrue(R.aux_slo_ok(0.2, None, 1024, self.idle, 0.02))

    def test_short_behind_long(self):
        reqs = [{"input_len": 40000, "t_sent": 0.0, "t_first": 10.0}, {"input_len": 1000, "t_sent": 5.0, "t_first": 12.0},
                {"input_len": 1000, "t_sent": 10.0, "t_first": 11.0}, {"input_len": 3000, "t_sent": 6.0, "t_first": 7.0}, {"input_len": 1000, "t_sent": 1.0, "t_first": None}]
        r = R.short_behind_long(reqs)
        self.assertEqual(r["n"], 1)
        self.assertEqual(r["ttft_s"], [7.0])
        self.assertEqual(r["n_long"], 1)

    def test_percentile(self):
        self.assertEqual(R.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertIsNone(R.percentile([], 50))
        self.assertEqual(R.percentile([5], 99), 5.0)


if __name__ == "__main__":
    unittest.main()


class CapsepLabelTest(unittest.TestCase):
    """PREREG_PREEMPT_CAPSEP rev0 sec 5 on integer counts."""

    def cells(self, r174=(0, 0, 0), r58=(0, 0, 0), hi174=None, hi58=None, tok=0, n=1000, runs=4):
        out = {}
        for arm, r, hi in (("n_off_c174", r174, hi174), ("n_off_c58", r58, hi58)):
            for i, f in enumerate(R.CAPSEP_FRACS):
                out[(arm, f)] = {"retracted": r[i], "retracted_hi": (hi or r)[i], "requests": n, "recomputed_tokens": tok, "prefill_tokens": 10 ** 7, "n_runs": runs}
        return out

    TR = {0.6: {"runs": 0, "seeds": 0}, 0.9: {"runs": 2, "seeds": 2}, 1.2: {"runs": 4, "seeds": 2}}

    def test_states(self):
        self.assertEqual(R.capsep_cell_state({"retracted": 10, "requests": 1000, "recomputed_tokens": 0, "prefill_tokens": 1}), "있음")
        self.assertEqual(R.capsep_cell_state({"retracted": 9, "retracted_hi": 9, "requests": 1000, "recomputed_tokens": 0, "prefill_tokens": 10}), "없음")
        self.assertEqual(R.capsep_cell_state({"retracted": 9, "retracted_hi": 10, "requests": 1000, "recomputed_tokens": 0, "prefill_tokens": 10}), "불명")
        self.assertEqual(R.capsep_cell_state({"retracted": 0, "requests": 1000, "recomputed_tokens": 1, "prefill_tokens": 100}), "있음")

    def test_labels(self):
        self.assertEqual(R.capsep_label(self.cells(), self.TR, True)["label"], R.CS_LB)
        self.assertEqual(R.capsep_label(self.cells(), {0.6: {"runs": 0, "seeds": 0}, 0.9: {"runs": 1, "seeds": 1}, 1.2: {"runs": 2, "seeds": 1}}, True)["label"], R.CS_LB0)
        self.assertEqual(R.capsep_label(self.cells(r174=(0, 0, 30)), self.TR, True)["label"], R.CS_LA)
        self.assertEqual(R.capsep_label(self.cells(r174=(30, 0, 0)), self.TR, True)["label"], R.CS_NOTREAT)      # difference only in the untreated 0.6 cell
        self.assertEqual(R.capsep_label(self.cells(r174=(0, 0, 30), r58=(0, 10, 0)), self.TR, True)["label"], R.CS_LC)
        self.assertEqual(R.capsep_label(self.cells(r174=(0, 0, 9), hi174=(0, 0, 12)), self.TR, True)["label"], R.CS_UNOBS)
        self.assertEqual(R.capsep_label(self.cells(tok=10 ** 5), self.TR, True)["label"], R.CS_LC)               # 1 % recomputed tokens in the cap-58 arm

    def test_withheld(self):
        self.assertEqual(R.capsep_label(self.cells(runs=3), self.TR, True)["label"], "판정 불가")
        self.assertEqual(R.capsep_label(self.cells(), self.TR, False)["label"], "판정 불가")
        c = self.cells()
        del c[("n_off_c58", 1.2)]
        self.assertEqual(R.capsep_label(c, self.TR, True)["label"], "판정 불가")

    def test_boundary_is_integer(self):
        self.assertEqual(R.capsep_label(self.cells(r174=(0, 0, 10)), self.TR, True)["label"], R.CS_LA)          # 10 / 1000 = exactly 1 %
        self.assertEqual(R.capsep_label(self.cells(r174=(0, 0, 9)), self.TR, True)["label"], R.CS_LB)
