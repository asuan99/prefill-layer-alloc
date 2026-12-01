#!/usr/bin/env python3
"""Pre-registration power calculation of the xfer-grid analyzer rules (CPU simulation, NOT a measurement; assumptions are printed with the output).  Not part of the harness digest.
  GRID: a31, rule of xg_analyze.grid_label (rev0.1 + audit r1 repairs); plans = (a31 grid boots) x (events per length); truths = boundary share s of the 32k-4k multiple over b.
  MM:   3 boots per mode, 80 prompts; a fraction f of the prompts is fragile (each boot picks one of two outputs with prob 1/2), the rest is stable; mm_labels on rep-1 pair sums.
Run: python3 power_sim.py > power_sim_output.txt"""
import collections
import multiprocessing as mp
import os
import random
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import xg_analyze as A  # noqa: E402
import xg_spec as G  # noqa: E402

PRED = G.pred_diff_ms("a31")
N_SIM, B = 200, 300
# measured in the earlier Job (measure_sd.py / measure_sd_output.txt): a31 NVLink client-chunk join_extra_ms, event sd inside one (boot, b, length) cell
SD_MEAS = {"a31": (0.022, 0.194), "nano": (0.017, 0.044)}      # (4k, 32k) ms
RISE = 1.02                                                    # a31 32k - 4k step difference 2.17 -> 3.99 ms from b = 8 to 16, in units of the formula value (1.79 ms)
POS_STEP_MS = 0.32                                             # earlier Job a31 b=16 32k values 5.16 / 4.84 / 4.52 ms at epoch position 0 / 1 / 2 (audit r1 M1): -0.32 ms per position
POS_CAP = 4                                                    # the pattern is assumed to saturate after 4 positions (unobserved beyond 2; assumption)
RESULTS = []


def profile_for_share(s_target, rise=RISE):
    """m(b) (multiples of the formula value) with boundary share s_target and an 8 -> 16 rise of `rise`: linear slope sigma plus a step beta at each boundary (s <= 1); for s > 1 the
    within-graph slope is negative and the boundaries step up."""
    if s_target == 1.0:
        return {b: 1.2 + (rise / 2) * ((b >= 12) + (b >= 16)) for b in G.B_GRID}
    if s_target < 1.0:
        beta = (15 * s_target - 2) / (2 * (1 - s_target))
        scale = rise / (8 + 2 * beta)
        return {b: 1.2 + scale * ((b - 8) + beta * ((b >= 12) + (b >= 16))) for b in G.B_GRID}
    sg = (2 - 2 * s_target) / (2 - 15 * s_target)
    scale = rise / (2 - 8 * sg)
    return {b: 1.2 + scale * (((b >= 12) + (b >= 16)) - sg * (b - 8)) for b in G.B_GRID}


TRUTHS = {"linear in b (s=2/15)": (2 / 15, A.LABEL_BG), "boundary steps only (s=1)": (1.0, A.LABEL_GRAPH), "flat": (None, A.LABEL_NOT_REPRODUCED),
          "half and half (s=1/2)": (0.5, None), "boundary falls (s=-0.6)": (-0.6, None), "boundary outweighs total (s=1.6)": (1.6, None)}


def truth_profile(s_t, rise):
    return {b: 1.2 for b in G.B_GRID} if s_t is None else profile_for_share(s_t, rise)


def old_runner_epochs(model, b, seq, scale):
    """The structure of the audited rev (token-based renewal; how many events share an epoch depends on the REAL event time = `scale` x the model).  [(length, epoch position)]."""
    import xl_spec as L, xt_spec as XS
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


def structure(plan, blk, b, kind, scale):
    """[(length, epoch position)] of the events of (a31 G boot of block blk, b).  kind 'new' = the registered plan (2 events per epoch, order flipping every epoch); 'old' = the audited layout."""
    g = next(x for x in plan["boots"] if x["kind"] == "G" and x["block"] == blk)
    seq = [y["L"] for y in next(s_ for s_ in g["program"] if s_["kind"] == "R_phase" and s_["b"] == b)["blocks"]]
    if kind == "new":
        return [(ln, i % 2) for i, ln in enumerate(seq)]
    other = 32768 if seq[0] == 4096 else 4096
    return old_runner_epochs("a31", b, [seq[0], other] * (len(seq) // 2), scale)


def cells(m, sd4, sd32, rng, st_by_b, pos_mult=0.0, boot_sd=0.0, e4=0.4):
    """One boot's cells from its event structure.  pos_mult x POS_STEP_MS x (epoch position) is SUBTRACTED from every 32k value (the earlier Job's pattern: -0.32 ms per position);
    boot_sd = independent shift of the 32k mean per (boot, b), ms."""
    out = {}
    for b in G.B_GRID:
        shift = rng.gauss(0, boot_sd) if boot_sd else 0.0
        v4, v32 = [], []
        for ln, pos in st_by_b[b]:
            if ln == 32768:
                v32.append(e4 + PRED * m[b] + shift - pos_mult * POS_STEP_MS * pos + rng.gauss(0, sd32))
            else:
                v4.append(e4 + rng.gauss(0, sd4))
        out[(b, 4096)], out[(b, 32768)] = v4, v32
    return out


def run_row(tname, nb, k, rise, sd_mult, pos_mult, boot_sd, kind="new", scale=1.0):
    s_t, right = TRUTHS[tname]
    m = truth_profile(s_t, rise)
    plan = G.make_plan(nb, k)
    structs = {blk: {b: structure(plan, blk, b, kind, scale) for b in G.B_GRID} for blk in range(nb)}
    c = collections.Counter()
    sd4, sd32 = SD_MEAS["a31"][0] * sd_mult, SD_MEAS["a31"][1] * sd_mult
    for s_ in range(N_SIM):
        rng = random.Random(zlib.crc32(repr((tname, nb, k, rise, sd_mult, pos_mult, boot_sd, kind, scale, s_)).encode()))
        boots = {f"b{blk}": cells(m, sd4, sd32, rng, structs[blk], pos_mult, boot_sd) for blk in range(nb)}
        gi = A.grid_intervals(boots, PRED, seed=s_, B=B)
        lab = A.grid_label(gi)["label"]
        attr = lab in (A.LABEL_BG, A.LABEL_GRAPH)
        c["correct" if lab == right else ("wrong" if attr else "miss")] += 1
        c["L:" + lab] += 1
    return c


def grid():
    print("GRID (rev0.1 rule with audit-r1/r2 repairs: s = B/T, the whole 95%% interval inside [-1/3, 1/3] -> background count, inside [2/3, 4/3] -> graph size, and every boot's s inside the same zone;")
    print("  T must be > 0 with its interval excluding 0; resamples with T <= 0 fail both labels; cells need >= 6 valid events and counts within 2.  Structure: the background is renewed after every 2 events")
    print("  (one 4k, one 32k, order flipping every epoch), so each length sits at epoch position 0 / 1 exactly 5 : 5 times per (boot, b).  a31, %d simulations per row, bootstrap B=%d." % (N_SIM, B))
    print("  event sd (4k, 32k) = measured (%.3f, %.3f) ms (earlier Job, client chunk values), x2 where stated.  plans: (a31 grid boots) x (events per length); the CONFIRMED plan is 2 x 10.  counts out of %d." % (SD_MEAS["a31"] + (N_SIM,)))
    print("  correct = the label naming the truth (flat: 재현 안 됨); wrong = an attribution label (graph/background) the truth does not carry (s = 1/2, -0.6, 1.6 and flat: any attribution label;")
    print("  linear: graph; boundary only: background); miss = 가르지 못함, or 재현 안 됨 when the truth is not flat.  Simulated truths: boundary share s in {2/15, 1, 1/2, -0.6, 1.6} and flat.")
    print("  position pattern: -0.32 ms (x1) or -0.64 ms (x2) per EPOCH position (0 / 1) on 32k values (the earlier Job's pattern, per position inside the epoch).  'event time x0.7 / x1.0' rows: the registered")
    print("  structure does not depend on the event time (identical rows by construction); the rows marked OLD emulate the audited token-based renewal with real event times x0.7 / x1.0 (discarded layout).")
    conds = [("A full size, measured sd", RISE, 1.0, 0.0, 0.0, "new", 1.0), ("B half size, measured sd", RISE / 2, 1.0, 0.0, 0.0, "new", 1.0), ("C full size, 2 x sd", RISE, 2.0, 0.0, 0.0, "new", 1.0),
             ("D position pattern x1", RISE, 1.0, 1.0, 0.0, "new", 1.0), ("E position pattern x2", RISE, 1.0, 2.0, 0.0, "new", 1.0),
             ("F boot effect sd 0.1 ms", RISE, 1.0, 0.0, 0.1, "new", 1.0), ("G boot effect sd 0.3 ms", RISE, 1.0, 0.0, 0.3, "new", 1.0),
             ("H event time x0.7, pattern x1", RISE, 1.0, 1.0, 0.0, "new", 0.7), ("I event time x1.0, pattern x1", RISE, 1.0, 1.0, 0.0, "new", 1.0),
             ("OLD event time x0.7, pattern x1", RISE, 1.0, 1.0, 0.0, "old", 0.7), ("OLD event time x1.0, pattern x1", RISE, 1.0, 1.0, 0.0, "old", 1.0)]
    jobs = [(cname, tname, nb, k, rise, sdm, pm, bsd, kind, sc) for cname, rise, sdm, pm, bsd, kind, sc in conds for tname in TRUTHS for nb, k in ((2, 10), (4, 10))]
    with mp.Pool(min(24, os.cpu_count() or 1)) as pool:
        for (cname, tname, nb, k, *_), c in zip(jobs, pool.imap(_job, jobs, chunksize=1)):
            RESULTS.append((cname, tname, nb, k, c))
            print(f"  {cname[:31]:31s} truth {tname:34s} boots {nb} K {k:2d}: correct {c['correct']:3d}  wrong {c['wrong']:3d}  miss {c['miss']:3d}   (" + ", ".join(f"{kk[2:]} {v}" for kk, v in sorted(c.items()) if kk.startswith("L:")) + ")", flush=True)


def _job(j):
    cname, tname, nb, k, rise, sdm, pm, bsd, kind, sc = j
    return run_row(tname, nb, k, rise, sdm, pm, bsd, kind, sc)


def mm():
    print("\nMM: 3 boots per mode, 80 prompts, fragile fraction f (each boot takes one of two outputs with prob 1/2); %d simulations; repaired rule (no label from the far path, coherent label lists)" % N_SIM)
    cc = {"n_far": 0, "close_holds": False}
    for name, (fu, fd, bad) in {"same fragility 0.20 / 0.20": (0.2, 0.2, "분리 모드에서만"), "same fragility 0.10 / 0.10": (0.1, 0.1, "분리 모드에서만"), "disaggregated doubled 0.20 / 0.40": (0.2, 0.4, "같은 크기"),
                                "unified none, disaggregated 0.20": (0.0, 0.2, "전달 없이도 생김"), "unified none, disaggregated 0.05": (0.0, 0.05, "전달 없이도 생김")}.items():
        c, wrong = collections.Counter(), 0
        for s in range(N_SIM):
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
            wrong += bad in lab
        print(f"  truth: {name:40s} -> " + ", ".join(f"{k} {v}/{N_SIM}" for k, v in c.most_common()) + f"   [labels naming '{bad}' (not true here): {wrong}/{N_SIM}]")


if __name__ == "__main__":
    grid()
    mm()
