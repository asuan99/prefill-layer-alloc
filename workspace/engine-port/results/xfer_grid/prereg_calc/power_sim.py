#!/usr/bin/env python3
"""Pre-registration power calculation of the xfer-grid analyzer rules (CPU simulation, NOT a measurement; assumptions are printed with the output).  Not part of the harness digest.
  GRID: a31, 2 boots x 5 events per (b, length) cell; truth = background-count driven (linear in b) or graph-size driven (steps at the two boundaries); event-to-event sd of the
        per-event step increase swept (ms).  Output: label frequencies of xg_analyze.grid_label (server-log value).
  MM:   3 boots per mode, 80 prompts; a fraction `f` of the prompts is fragile (each boot picks one of two outputs with prob 1/2), the rest is stable.
        Output: label frequencies of xg_analyze.mm_labels (rep-1 pair sums; the close-call input is not simulated: its decision rules are tested on constructed inputs).
Run: python3 power_sim.py > power_sim_output.txt"""
import collections
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "..", "tests"))
import xg_analyze as A  # noqa: E402
import xg_spec as G  # noqa: E402

PRED = G.pred_diff_ms("a31")
N_SIM, B = 60, 300


def cells(m, sd_ms, rng, e4=0.4, k=5):
    out = {}
    for b in G.B_GRID:
        out[(b, 4096)] = [e4 + rng.gauss(0, sd_ms) for _ in range(k)]
        out[(b, 32768)] = [e4 + PRED * m[b] + rng.gauss(0, sd_ms) for _ in range(k)]
    return out


PROFILES = {
    "background-count driven (linear in b, m(8)=1.2 -> m(16)=2.2)": {b: 1.2 + 0.125 * (b - 8) for b in G.B_GRID},
    "graph-size driven (steps +0.5 at 11->12 and 15->16)": {8: 1.2, 11: 1.2, 12: 1.7, 15: 1.7, 16: 2.2, 23: 2.2},
    "no change with b (m = 1.7)": {b: 1.7 for b in G.B_GRID},
}


def grid():
    print("GRID: a31, bootstrap B=%d, %d simulations per row; pred diff = %.2f ms" % (B, N_SIM, PRED))
    print("  rows: truth x event sd x (boots, events per cell) x rule variant; 'registered' = CHOICE-7 on (zero clause must exclude a share-sized change), 'literal' = design text only (contains 0)")
    for name, m in PROFILES.items():
        for sd in (0.15, 0.30):
            for nb, k in ((2, 5), (2, 10), (4, 5)):
                for variant in ("registered", "literal"):
                    c = collections.Counter()
                    A.ZERO_CLAUSE_NARROW = variant == "registered"
                    for s_ in range(N_SIM):
                        rng = random.Random(1000 * s_ + int(sd * 100) + 7 * nb + k)
                        gi = A.grid_intervals({f"b{i}": cells(m, sd, rng, k=k) for i in range(nb)}, PRED, seed=s_, B=B)
                        c[A.grid_label(gi)["label"]] += 1
                    A.ZERO_CLAUSE_NARROW = True
                    print(f"  {name[:34]:34s} sd {sd:.2f} boots {nb} K {k:2d} {variant:10s} -> " + ", ".join(f"{kk} {v}/{N_SIM}" for kk, v in c.most_common()))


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
