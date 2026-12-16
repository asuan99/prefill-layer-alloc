#!/usr/bin/env python3
"""Two coupled GPUs: request routing, work stealing and state move on top of the engine-constrained simulator (2026-12-16).
CPU 재분석·미감사·인용 불가 · [유도] · 2대 실측 보정 없음 · 서빙 이득 아님.  Rules: TWOGPU_RULES_2026-12-16.html (committed before the first evaluation).
The sealed ps_* files are not edited: the run loop of posthoc_engine_retune (sealed loop + D2) is turned into a generator from its source, so a driver can advance two engines in time order.

Local policy per GPU : F0 (fcfs), N6 (slack queue + decode gate), P (N6 + park the in-progress prefill, at most 1 parked)
Routing at arrival   : S<edge> input length >= edge -> GPU 1;  LW least remaining prefill work;  PW least predicted wait of THIS request under the local policy's own queue order
Rebalancing          : none;  steal = a GPU without prefill work takes the first waiting (not started) request of the other GPU, free;
                       move = steal, and if nothing is waiting, the other GPU's parked prefill with its state, at a transfer cost
"""
from __future__ import annotations

import inspect
import json
import math
import sys
import textwrap
from multiprocessing import Pool

import posthoc_engine_retune as PR
from posthoc_engine_retune import E, G, M, R, V

STATE_B, KV_B = 143_548_416, 16_384                     # analytic_terms.py, Nano [유도]
LINKS = {"nvlink": (0.0, (STATE_B + KV_B * 32768) / 0.0076), "tcp": (0.014, 1.31e9)}  # (s, B/s).  tcp [측정, same node]; nvlink: 32k Nano 7.6 ms [측정] -> one effective rate, outside 32k [외삽]


def _gen_source():
    s = textwrap.dedent(inspect.getsource(E.Engine.run)).replace(PR._OLD, PR._NEW)
    for a, b in (
        ("def run(self, reqs: list) -> list:", "def steps(self):"),
        ("fut = sorted(reqs, key=lambda r: (r.send_s, r.request_id))", "fut = self.fut"),
        ("while done < len(fut):", "while True:"),
        ("    it += 1\n", "    it += 1\n        self.t, self.fi, self.waiting, self.running, self.chunk = t, fi, waiting, running, chunked\n        yield\n"),
        ("while fi < len(fut) and fut[fi].send_s <= t:", "while fi < len(fut) and fut[fi].avail <= t:"),
        ("nt = max(t, fut[fi].send_s)", "nt = max(t, fut[fi].avail)"),
        ('raise RuntimeError(f"deadlock: waiting {len(waiting)} chunked {chunked is not None} blocked {blocked}")', "self.idle = True"),
    ):
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    return s


_ns = dict(E.__dict__)
exec(compile(_gen_source(), "<Engine.run as generator>", "exec"), _ns)


class _Steps:
    steps = _ns["steps"]

    def start(self):
        self.fut, self.fi, self.t, self.idle, self.waiting, self.running, self.chunk = [], 0, 0.0, False, [], [], None
        self.paused_p, self.paused_d = [], []
        self.g = self.steps()
        next(self.g)

    def put(self, r, avail):
        """Hand a request to this GPU; it can be scheduled from `avail` on."""
        r.avail = avail
        i = len(self.fut)
        while i > self.fi and self.fut[i - 1].avail > avail:
            i -= 1
        self.fut.insert(i, r)
        self.idle = False

    def step(self):
        next(self.g)


class Fcfs(_Steps, E.Engine):
    pass


class Pol(_Steps, PR.EngEngine):
    pass


def make_engine(spec, tpot):
    if spec["arm"] == "F0":
        e = Fcfs(R.COEFFS, recompute_mode="on")
    else:
        ref = [None]
        e = Pol(R.COEFFS, policy=PR.EngPolicy(R.make_policy(spec, tpot), ref, 0 if spec["arm"] == "N3" else 1), mixed=False, recompute_mode="on",
                view_fn=V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"]))
        ref[0] = e
    e.start()
    return e


def queued(e):
    return e.waiting + e.fut[e.fi:] + e.paused_p


def work(e, now):
    """Seconds until this GPU has finished every prefill it holds (decode steps not counted)."""
    rest = queued(e) + ([e.chunk] if e.chunk is not None else [])
    return max(0.0, e.t - now if not e.idle else 0.0) + sum(e.F(r.input_len) - e.F(r.prefilled) for r in rest)


def predicted_wait(e, r, now, spec):
    """Prefill seconds ahead of r on this GPU if its local policy orders the queue (input lengths and deadlines only, never the output length)."""
    if spec["arm"] == "F0":
        return work(e, now)
    pol, vf = e.policy, e.view_fn
    vr = vf(r, now)
    sl = pol.slack(vr, now)
    w = max(0.0, e.t - now) if not e.idle else 0.0
    for q in queued(e):
        s = pol.slack(vf(q, now), now)
        if (s >= 0 and (sl < 0 or s <= sl)) or (s < 0 and sl < 0):      # late requests go behind the others in arrival order
            w += e.F(q.input_len) - e.F(q.prefilled)
    c = e.chunk
    if c is not None:
        parks = spec["arm"] in ("Pb", "Pd") and not e.paused_p and 0 <= sl < spec["theta_p"] and pol.slack(vf(c, now), now) > e.F(r.input_len)
        if not parks:
            w += e.F(c.input_len) - e.F(c.prefilled)
    return w


def route(router, engs, r, now, spec):
    if len(engs) == 1:
        return 0
    if router[0] == "S":
        return 0 if r.input_len >= int(router[1:]) else 1
    if router == "RR":
        engs[0].rr = getattr(engs[0], "rr", -1) + 1
        return engs[0].rr % len(engs)
    key = [(work(e, now), work(e, now)) if router == "LW" else (predicted_wait(e, r, now, spec), work(e, now)) for e in engs]
    return min(range(len(engs)), key=lambda i: (key[i], i))


def move_cost(r, link):
    lat, bw = LINKS[link]
    return lat + (STATE_B + KV_B * r.prefilled) / bw


def rebalance(engs, now, mode, link, cnt):
    for i, e in enumerate(engs):
        if e.waiting or e.chunk is not None or e.fi < len(e.fut) or e.paused_p or len(e.running) >= e.cap - 1:
            continue
        o = engs[1 - i]
        at = now if e.idle else max(e.t, now)
        fresh = [x for x in o.waiting if x.prefilled == 0]    # a request with state is never moved for free
        if fresh and not o.idle:
            if at >= o.t and o.chunk is None:
                continue                                     # the other GPU takes its own next request no later than this one could
            if o.policy is None:
                q = fresh[0]
            else:
                rk = {k: n for n, k in enumerate(o.policy.order([o.view_fn(x, now) for x in fresh], now))}
                q = min(fresh, key=lambda x: rk[x.request_id])
            o.waiting.remove(q)
            e.put(q, at)
            cnt["steal"] += 1
        elif mode == "move" and o.paused_p:
            q = o.paused_p.pop(0)
            q.paused_s += now - q._pause_t0
            q.state, q.holds_slot = "waiting", False
            dt = move_cost(q, link)
            e.put(q, at + dt)
            cnt["move"] += 1
            cnt["move_s"] += dt


def simulate(spec, router, mode, link, rows, n_gpu=2, k=5, tpot_mult=5):
    tpot = tpot_mult * R.idle_step()
    fl, tmin = R.floor_fn(), R.CFG["slo"]["t_min_s"]
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, k, fl, tmin)
    arr = sorted(reqs, key=lambda r: (r.send_s, r.request_id))
    engs = [make_engine(spec, tpot) for _ in range(n_gpu)]
    cnt = {"steal": 0, "move": 0, "move_s": 0.0}
    i = 0
    while True:
        busy = [e for e in engs if not e.idle]
        e = min(busy, key=lambda x: x.t) if busy else None
        if i < len(arr) and (e is None or e.t >= arr[i].send_s):
            r = arr[i]
            engs[route(router, engs, r, r.send_s, spec)].put(r, r.send_s)
            now = r.send_s
            i += 1
        elif e is None:
            break
        else:
            e.step()
            now = min([x.t for x in engs if not x.idle] or [e.t])
        if mode != "none" and n_gpu == 2:
            rebalance(engs, now, mode, link, cnt)
    assert all(r.state == "done" for r in reqs), sum(r.state != "done" for r in reqs)
    outs = engs[0].outcomes(reqs)
    tt = M.attainment(outs, k, fl, tmin)
    cn = tt["class_n"]
    dec = [M.cumulative_ok(q, tpot) for q in outs]
    last = max(r.send_s for r in reqs)
    return {"n": len(outs), "ok_ttft": round(tt["all"] * len(outs)), "class_ok_ttft": {c: round((tt["class"][c] or 0) * cn[c]) for c in M.CLASS_NAMES}, "class_n": cn,
            "ok_dec": sum(dec), "class_ok_dec": {c: sum(d for d, q in zip(dec, outs) if M.length_class(q["input_len"]) == c) for c in M.CLASS_NAMES},
            "ok_goodput": round(M.attainment(outs, k, fl, tmin, tpot, "itl")["all"] * len(outs)), "ttft_vals": [M.ttft(q) for q in outs],
            "pause_p": sum(e.stats.get("pause_p", 0) for e in engs), "tail_s": max(e.t for e in engs) - last, **cnt}


# ---------------------------------------------------------------- experiment (TWOGPU_RULES_2026-12-16.html)
LOADS = {"0.60": (0.4394, 16), "0.75": (0.5493, 16), "0.90": (0.6592, 14)}      # share of lambda_sat per GPU -> (req/s per GPU, windows of the 2x trace)
ROUTERS = ["S8192", "S16384", "S32768", "RR", "LW", "PW"]
LABEL = "CPU 재분석·미감사·인용 불가 · [유도] · 2대 실측 보정 없음"
N6S = [{"arm": "N6", "tau": 0.0, "theta_g": g, "mixed": False} for g in G.THETA_G]
PS = [{"arm": "Pd", "tau": 0.0, "theta_p": p, "theta_g": g, "mixed": False} for p in G.THETA_P for g in G.THETA_G]
F0S = [{"arm": "F0"}]
GROUPS = {"F0": (F0S, ("none", "steal"), None), "N6": (N6S, ("none", "steal"), None), "P": (PS, ("none", "steal"), None),
          "P+move": (PS, ("move",), "nvlink"), "P+move(tcp)": (PS, ("move",), "tcp")}


def _job(a):
    key, w, rate, n_win, n_gpu = a
    spec, router, mode, link = json.loads(key)
    return key, w, simulate(spec, router, mode, link, R.window(round(rate * n_gpu, 4), w, n_win), n_gpu=n_gpu)


def run(keys, wins, rate, n_win, n_gpu=2):
    out = {}
    with Pool(24) as p:
        for k, w, r in p.imap_unordered(_job, [(k, w, rate, n_win, n_gpu) for w in wins for k in keys], chunksize=8):
            out.setdefault(k, {})[w] = r
    return out


def att(pw, which="ok_ttft"):
    return sum(r[which] for r in pw.values()) / sum(r["n"] for r in pw.values())


def summ(pw):
    v = [x for r in pw.values() for x in r["ttft_vals"]]
    n = {c: sum(r["class_n"][c] for r in pw.values()) for c in M.CLASS_NAMES}
    return {"n": sum(n.values()), "ttft": att(pw), "dec": att(pw, "ok_dec"), "goodput": att(pw, "ok_goodput"), "class_n": n,
            "class_ttft": {c: sum(r["class_ok_ttft"][c] for r in pw.values()) / n[c] for c in n}, "p50": M.percentile(v, 50), "p95": M.percentile(v, 95), "p99": M.percentile(v, 99),
            **{k: sum(r[k] for r in pw.values()) for k in ("pause_p", "steal", "move", "move_s")}}


def cmp(a, b, wins):
    return {"d_ttft": att(a) - att(b), "ci_ttft": G.boot_ci(a, b, "ok_ttft", wins), "d_dec": att(a, "ok_dec") - att(b, "ok_dec"), "d_goodput": att(a, "ok_goodput") - att(b, "ok_goodput"),
            "class_d_ttft": {c: summ(a)["class_ttft"][c] - summ(b)["class_ttft"][c] for c in M.CLASS_NAMES},
            "per_window": [att({w: a[w]}) - att({w: b[w]}) for w in wins]}


def label(base, c):
    lo, hi = c["ci_ttft"]
    if c["d_ttft"] >= G.THRESH and lo > 0:
        return "GAIN" if c["d_dec"] >= -G.THRESH else "GAIN_BUT_DECODE_LOSS"
    if base >= 0.95:
        return "NO_ROOM"
    return "NO_GAIN" if hi < G.THRESH else "UNRESOLVED"


def experiment(load):
    rate, n_win = LOADS[load]
    tune, ev = [w for w in range(n_win) if w % 2], [w for w in range(n_win) if w % 2 == 0]
    K = lambda s, r, m, l: json.dumps([s, r, m, l])  # noqa: E731
    cand = {g: [K(s, r, m, l) for r in ROUTERS for m in modes for s in specs] for g, (specs, modes, l) in GROUPS.items()}
    one = {g: [K(s, "LW", "none", None) for s in specs] for g, specs in (("F0", F0S), ("N6", N6S), ("P", PS))}
    tr = run(sorted({k for v in cand.values() for k in v}), tune, rate, n_win)
    floor = None
    best = {}
    def pick(tab, keys, fl):  # noqa: E306
        ok = [k for k in keys if fl is None or att(tab[k], "ok_dec") >= fl] or keys
        return max(ok, key=lambda k: (att(tab[k]), -keys.index(k)))
    for g in ("F0", "N6", "P", "P+move", "P+move(tcp)"):
        if g == "P":
            floor = att(tr[best["N6"]], "ok_dec") - G.THRESH
        best[g] = pick(tr, cand[g], floor)
    by_router = {f"{g}|{r}|{m}": pick(tr, [k for k in cand[g] if json.loads(k)[1] == r and json.loads(k)[2] == m], floor if g == "P" else None)
                 for g in ("F0", "N6", "P") for r in ROUTERS for m in ("none", "steal")}
    er = run(sorted(set(best.values()) | set(by_router.values())), ev, rate, n_win)
    n1 = 32 if load != "0.90" else 16                   # 32 windows at 0.6592 req/s run past the end of the trace (found after the rules commit; descriptive load, one-GPU reference only)
    w1 = [w for w in range(n1) if w % 2], [w for w in range(n1) if w % 2 == 0]
    t1 = run(sorted({k for v in one.values() for k in v}), w1[0], rate, n1, 1)
    b1 = {"F0": one["F0"][0], "N6": pick(t1, one["N6"], None)}
    b1["P"] = pick(t1, one["P"], att(t1[b1["N6"]], "ok_dec") - G.THRESH)
    e1 = run(sorted(set(b1.values())), w1[1], rate, n1, 1)
    A = {g: er[k] for g, k in best.items()}
    out = {"label": LABEL, "load_per_gpu": load, "rate_per_gpu": rate, "eval_windows": ev, "best": best, "arms": {g: summ(v) for g, v in A.items()},
           "Q1_P_vs_N6": cmp(A["P"], A["N6"], ev), "Q2_move_vs_P": cmp(A["P+move"], A["P"], ev), "Q2_move_tcp_vs_P": cmp(A["P+move(tcp)"], A["P"], ev),
           "Q3_P_PW_vs_LW_steal": cmp(er[by_router["P|PW|steal"]], er[by_router["P|LW|steal"]], ev),
           "router_table": {k: {"ttft": att(er[v]), "dec": att(er[v], "ok_dec"), "spec": v} for k, v in by_router.items()},
           "per_router_P_minus_N6": {f"{r}|{m}": {x: v for x, v in cmp(er[by_router[f"P|{r}|{m}"]], er[by_router[f"N6|{r}|{m}"]], ev).items() if x in ("d_ttft", "ci_ttft", "d_dec")} for r in ROUTERS for m in ("none", "steal")},
           "one_gpu": {"best": b1, "arms": {g: summ(e1[k]) for g, k in b1.items()}, "P_vs_N6": cmp(e1[b1["P"]], e1[b1["N6"]], w1[1])}}
    out["labels"] = {"Q1": label(out["arms"]["N6"]["ttft"], out["Q1_P_vs_N6"]), "Q2": label(out["arms"]["P"]["ttft"], out["Q2_move_vs_P"])}
    return out


def main():
    d = PR.HERE / "out_2026-12-16"
    d.mkdir(exist_ok=True)
    for load in (sys.argv[1:] or LOADS):
        o = experiment(load)
        (d / f"TWOGPU_{load}.json").write_text(json.dumps(o, indent=1, ensure_ascii=False))
        print(load, o["labels"], flush=True)


if __name__ == "__main__":
    sys.exit(main())
