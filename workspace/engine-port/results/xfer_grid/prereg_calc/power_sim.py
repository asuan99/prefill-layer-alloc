#!/usr/bin/env python3
"""Pre-registration power calculation of the xfer-grid analyzer rules (CPU simulation, NOT a measurement; assumptions are printed with the output).  Not part of the harness digest.
  GRID (rev0.1 rule): see grid().
        per-event step increase swept (ms).  Output: label frequencies of xg_analyze.grid_label (server-log value).
  MM:   3 boots per mode, 80 prompts; a fraction `f` of the prompts is fragile (each boot picks one of two outputs with prob 1/2), the rest is stable.
        Output: label frequencies of xg_analyze.mm_labels (rep-1 pair sums; the close-call input is not simulated: its decision rules are tested on constructed inputs).
Run: python3 power_sim.py > power_sim_output.txt"""
import collections
import zlib
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "..", "tests"))
import xg_analyze as A  # noqa: E402
import xg_spec as G  # noqa: E402

PRED = G.pred_diff_ms("a31")
N_SIM, B = 200, 300
# measured in the earlier Job (measure_sd.py / measure_sd_output.txt): a31 NVLink client-chunk join_extra_ms, event sd inside one (boot, b, length) cell
SD_MEAS = {"a31": (0.022, 0.194), "nano": (0.017, 0.044)}      # (4k, 32k) ms
RISE = 1.02                                                    # a31 32k - 4k step difference 2.17 -> 3.99 ms from b = 8 to 16, in units of the formula value (1.79 ms)
SIG = 1.0 / 19


def truths(rise):
    lin = {b: 1.2 + (rise / 8) * (b - 8) for b in G.B_GRID}
    bnd = {8: 1.2, 11: 1.2, 12: 1.2 + rise / 2, 15: 1.2 + rise / 2, 16: 1.2 + rise, 23: 1.2 + rise}
    mix = {b: 1.2 + rise * SIG * ((b - 8) + 5.5 * ((b >= 12) + (b >= 16))) for b in G.B_GRID}
    flat = {b: 1.2 for b in G.B_GRID}
    return {"linear in b (s=2/15)": (lin, A.LABEL_BG), "boundary steps only (s=1)": (bnd, A.LABEL_GRAPH), "flat": (flat, A.LABEL_NOT_REPRODUCED), "half and half (s=1/2)": (mix, None)}


def cells(m, sd4, sd32, rng, e4=0.4, k=5):
    out = {}
    for b in G.B_GRID:
        out[(b, 4096)] = [e4 + rng.gauss(0, sd4) for _ in range(k)]
        out[(b, 32768)] = [e4 + PRED * m[b] + rng.gauss(0, sd32) for _ in range(k)]
    return out


RESULTS = []


def grid():
    print("GRID (rev0.1 rule: boundary share s = B/T, whole 95%% interval >= 2/3 -> graph, <= 1/3 -> background count; T must be > 0 with interval excluding 0; a31)")
    print("  %d simulations per row, bootstrap B=%d.  event sd (4k, 32k) = measured (%.3f, %.3f) ms, and twice that; boot-to-boot sd of a cell mean was 0.010 ms (not simulated)." % ((N_SIM, B) + SD_MEAS["a31"]))
    print("  columns: correct = the label that names the truth (flat: 재현 안 됨); wrong = an attribution label (graph/background) the truth does not carry (half-and-half: any attribution label;")
    print("           flat: any attribution label); miss = 가르지 못함, or 재현 안 됨 when the truth is not flat.  counts out of %d." % N_SIM)
    for size_name, rise in (("full (rise 8->16 = %.2f x formula)" % RISE, RISE), ("half (rise %.2f)" % (RISE / 2), RISE / 2)):
        for sdk, mult in (("measured sd", 1.0), ("2 x measured sd", 2.0)):
            for tname, (m, right) in truths(rise).items():
                for nb, k in ((2, 5), (2, 10), (4, 5)):
                    c = collections.Counter()
                    sd4, sd32 = SD_MEAS["a31"][0] * mult, SD_MEAS["a31"][1] * mult
                    for s_ in range(N_SIM):
                        rng = random.Random(zlib.crc32(repr((tname, nb, k, mult, rise, s_)).encode()))
                        gi = A.grid_intervals({f"b{i}": cells(m, sd4, sd32, rng, k=k) for i in range(nb)}, PRED, seed=s_, B=B)
                        lab = A.grid_label(gi)["label"]
                        attr = lab in (A.LABEL_BG, A.LABEL_GRAPH)
                        if lab == right:
                            c["correct"] += 1
                        elif attr:
                            c["wrong"] += 1
                        else:
                            c["miss"] += 1
                        c["L:" + lab] += 1
                    RESULTS.append((size_name, sdk, tname, nb, k, c))
                    print(f"  {size_name[:4]:4s} {sdk:16s} truth {tname:28s} boots {nb} K {k:2d}: correct {c['correct']:3d}  wrong {c['wrong']:3d}  miss {c['miss']:3d}   (" + ", ".join(f"{kk[2:]} {v}" for kk, v in sorted(c.items()) if kk.startswith("L:")) + ")")


def mm_case(f_u, f_d, rng, n=80, boots=3):
    def outs(f):
        frag = [rng.random() < f for _ in range(n)]
        return [[(rng.random() < 0.5) if frag[j] else False for j in range(n)] for _ in range(boots)]
    def pair_sums(o):
        d = 0
        for i in range(boots):
            for k in range(i + 1, boots):
                d += sum(1 for j in range(n) if o[i][j] != o[k][j])
        return d, n * boots * (boots - 1) // 2
    return pair_sums(outs(f_u)), pair_sums(outs(f_d)), outs


def mm():
    print("\nMM: 3 boots per mode, 80 prompts, fragile fraction f (each boot takes one of two outputs with prob 1/2); %d simulations" % N_SIM)
    cc = {"n_far": 0, "close_holds": False}
    for name, (fu, fd) in {"same fragility 0.20 / 0.20": (0.2, 0.2), "same fragility 0.10 / 0.10": (0.1, 0.1), "disaggregated doubled 0.20 / 0.40": (0.2, 0.4),
                           "unified none, disaggregated 0.20": (0.0, 0.2), "unified none, disaggregated 0.05": (0.0, 0.05)}.items():
        c = collections.Counter()
        for s in range(N_SIM):
            rng = random.Random(7 * s + 1)
            (du, nu), (dd, nd), _ = mm_case(fu, fd, rng)
            ci = A.ratio_diff_ci([(dd // 3, nd // 3)] * 3, [(du // 3, nu // 3)] * 3, B=B) if False else None
            # pair-level counts (not the mean per pair) for the interval
            rng2 = random.Random(7 * s + 1)
            def pairs(f):
                frag = [rng2.random() < f for _ in range(80)]
                o = [[(rng2.random() < 0.5) if frag[j] else False for j in range(80)] for _ in range(3)]
                return [(sum(1 for j in range(80) if o[i][j] != o[k][j]), 80) for i in range(3) for k in range(i + 1, 3)]
            pu, pd_ = pairs(fu), pairs(fd)
            ci = A.ratio_diff_ci(pd_, pu, seed=s, B=B)
            u = {"n_diff": sum(p[0] for p in pu), "n": 240}
            d = {"n_diff": sum(p[0] for p in pd_), "n": 240}
            lab = A.mm_labels(u, d, ci, cc, cc, True)["labels"]
            c[" + ".join(lab)] += 1
        print(f"  truth: {name:40s} -> " + ", ".join(f"{k} {v}/{N_SIM}" for k, v in c.most_common()))


if __name__ == "__main__":
    grid()
    mm()
