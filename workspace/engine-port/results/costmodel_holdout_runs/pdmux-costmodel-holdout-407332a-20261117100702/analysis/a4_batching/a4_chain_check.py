#!/usr/bin/env python3
"""Post-hoc check of the proposed A4 batch chain against the hold-out batch composition (CPU, not a prediction).

Chain: batch k+1 = Poisson arrivals during batch k's wall time G_k (alone if none);
G(Lam; D, B) = max(S_pre(Lam; P), n_sp(Lam) * rho * T_dec(D, B, c)).  B is the MEASURED mean running-req of the cell
(an input taken from the data), so this only checks the batch-size and unloaded-TTFT shape, in cells below slot
saturation.  No slot limit is modelled, so saturated cells are skipped.
Usage: a4_chain_check.py <prefill_batch_agg.json> <workload_summary.json> <out.json>
"""
import json, os, random, statistics as st, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5, "scripts", "costmodel"))
import dstar_model as r0  # noqa: E402
import dstar_model_r1 as r1  # noqa: E402

RHO, LMAX = 1.16, 16384


def chain(lam, D, B, c, pool, rng, n_batches=40000):
    G = 0.05
    ns, ttft = [], []
    for _ in range(n_batches):
        arr = []
        t = rng.expovariate(lam)
        while t < G:
            arr.append(t)
            t += rng.expovariate(lam)
        idle = not arr
        if idle:
            arr = [G]                                            # next arrival starts alone, no residual wait
        Ls, tok = [], 0
        for _a in arr:
            L = rng.choice(pool)
            if tok + L > LMAX and Ls:
                break
            Ls.append(L)
            tok += L
        g = max(r0.s_pre(tok, D), r1.n_spans(tok) * RHO * r0.t_dec(D, max(B, 1.0), c)) / 1e3
        ns.append(len(Ls))
        ttft += [((G - a) + g) * 1e3 for a in arr[:len(Ls)]]
        G = g
    ttft.sort()
    tot = sum(ns)
    return {"n_mean": tot / len(ns), "multi_share": sum(n for n in ns if n >= 2) / tot,
            "ttft_p50": ttft[len(ttft) // 2], "ttft_p90": ttft[int(.9 * len(ttft))]}


def main(agg, summary, out):
    cells = json.load(open(agg))["cells"]
    s = json.load(open(summary))["W1"]
    pool = s["in_sample"]
    c = s["in_mean"] + s["out_mean"] / 2
    by = {}
    for x in cells:
        by.setdefault((x["D"], x["rate"]), []).append(x)
    rows = []
    print("D rate B | n mean obs/chain | multi-share obs/chain | TTFT p50 obs/chain | TTFT p90 obs/chain")
    for (D, rate), cs in sorted(by.items()):
        f = lambda k: st.fmean(x[k] for x in cs)
        if f("queue_p50") > 0 or f("running_mean") > 40:
            continue
        m = chain(rate, D, f("running_mean"), c, pool, random.Random(11))
        row = {"D": D, "rate": rate, "B": f("running_mean"), "obs": {k: f(k) for k in ("n_mean", "req_share_in_multi", "ttft_p50", "ttft_p90")}, "chain": m}
        rows.append(row)
        print(f"D{D:<3}{rate:6.3f} {row['B']:5.1f} | {f('n_mean'):.2f} / {m['n_mean']:.2f} | {f('req_share_in_multi'):.2f} / {m['multi_share']:.2f} | "
              f"{f('ttft_p50'):.0f} / {m['ttft_p50']:.0f} | {f('ttft_p90'):.0f} / {m['ttft_p90']:.0f}")
    json.dump({"rho": RHO, "rows": rows}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
