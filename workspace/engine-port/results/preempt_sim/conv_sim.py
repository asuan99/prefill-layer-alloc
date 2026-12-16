#!/usr/bin/env python3
"""Two GPUs with multi-turn reuse of saved states (2026-12-16).  CPU 재분석·미감사·인용 불가 · [유도] · 재사용이 많은 조건은 실측 보정 없음.
Rules: CONV_RULES_2026-12-16.html (committed before the first evaluation).  Builds on twogpu_sim (engine constraints, slack policies); sealed ps_* untouched.

Load     whole conversations sampled from the trace at their original pace (reuse_count.conversations); a follow-up is not sent before the previous answer is finished.
Reuse    each GPU keeps saved states: save="all" = every prefill chunk end, prompt end, answer end (this engine); save="end" = answer end only.  A request starts at the deepest saved
         position on its own block path; a follow-up also reaches the answer end of the request it continues.  Capacity per GPU: 174 Mamba slots minus those in use, 1,702,371 KV tokens minus live ones, LRU.
         KV of a dropped inner state stays while a deeper state needs it.  The short prefix common to almost all requests (< 512 tokens) is not modelled.
Routing  S<edge> | RR | LW | PW (least predicted wait + own remaining prefill, counting what each GPU can reuse) | HOME (the GPU with the deepest reusable state, else LW)
Extras   steal (not-started requests) ; parkmove (a parked prefill goes to a GPU without prefill work) ; copy=<link> (the deepest state on the other GPU is copied before the request starts)
"""
from __future__ import annotations

import json
import random
import sys
from collections import OrderedDict
from functools import lru_cache
from multiprocessing import Pool

import reuse_count as C
import twogpu_sim as T
from twogpu_sim import E, G, M, PR, R, V

SLOTS, KV = 174, 1_702_371
WARM_S = 600.0


class Store:
    """Saved states of one GPU: key (block-path hash, token position) -> [KV tokens charged, parent key, children]."""

    def __init__(self):
        self.pts, self.at, self.kv = OrderedDict(), {}, 0

    def match(self, r):
        best = None
        for h in r.path:
            for p in self.at.get(h, ()):
                if p <= r.input_len - 1 and (best is None or p > best[1]):
                    best = (h, p)
        return best

    def touch(self, k):
        chain = []
        while k is not None:
            chain.append(k)
            k = self.pts[k][1]
        for k in reversed(chain):
            self.pts.move_to_end(k)

    def save(self, k, parent):
        if parent not in self.pts:
            parent = None
        if k not in self.pts:
            self.pts[k] = [k[1] - (parent[1] if parent else 0), parent, set()]
            self.kv += self.pts[k][0]
            self.at.setdefault(k[0], set()).add(k[1])
            if parent:
                self.pts[parent][2].add(k)
        self.touch(k)

    def drop(self, k):
        cost, par, kids = self.pts.pop(k)
        self.at[k[0]].discard(k[1])
        if par in self.pts:
            self.pts[par][2].discard(k)
        else:
            par = None
        for i, c in enumerate(sorted(kids, key=str)):
            self.pts[c][1] = par
            if par:
                self.pts[par][2].add(c)
            if i == 0:
                self.pts[c][0] += cost
        if not kids:
            self.kv -= cost

    def fit(self, slots, kv):
        while len(self.pts) > max(0, slots):
            self.drop(next(iter(self.pts)))
        while self.pts and self.kv > max(0, kv):
            self.drop(next(k for k, v in self.pts.items() if not v[2]))


class Reuse:
    """Mixed into the two engines of twogpu_sim."""
    save_mode = "all"

    def start(self):
        self.store, self._batch, self._track = Store(), [], {}
        super().start()

    def refresh(self, r):
        if r.entry_s is None:
            r.hit_key = self.store.match(r)
            r.prefilled = r.hit_key[1] if r.hit_key else 0

    def _form_prefill(self, waiting, *a, **k):
        for r in waiting:
            self.refresh(r)
        out = super()._form_prefill(waiting, *a, **k)
        for r, o, c, last in out[0]:
            if r.request_id not in self._track:
                self._track[r.request_id] = r
                r.reused = 0 if getattr(r, "carried", False) else o
                if r.hit_key:
                    self.store.touch(r.hit_key)
        self._batch = out[0]
        return out

    def step(self):
        super().step()
        for r, o, c, last in self._batch:
            if self.save_mode == "all":
                k = (r.hs[(o + c - 1) // C.BLK], o + c)
                self.store.save(k, r.hit_key)
                r.hit_key = k
        self._batch = []
        for i in [i for i, r in self._track.items() if r.state == "done"]:
            r = self._track.pop(i)
            self.store.save(r.end_key, r.hit_key)
        use = len(self.running) + len(self.paused_p) + (self.chunk is not None)
        self.store.fit(SLOTS - use, self.kv_total - self._live(self.running, self.chunk, self.paused_p))


class Fcfs(Reuse, T.Fcfs):
    pass


class Pol(Reuse, T.Pol):
    pass


def make_engine(spec, tpot, save):
    if spec["arm"] == "F0":
        e = Fcfs(R.COEFFS, recompute_mode="on")
    else:
        ref = [None]
        e = Pol(R.COEFFS, policy=PR.EngPolicy(R.make_policy(spec, tpot), ref, 1), mixed=False, recompute_mode="on",
                view_fn=V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"]))
        ref[0] = e
    e.save_mode = save
    e.start()
    return e


@lru_cache(maxsize=None)
def trace():
    q = [x for x in C.LD.trace_rows()[0] if x["input_length"] + x["output_length"] <= C.CTX]
    rows = [(x["input_length"], x["output_length"], x["hash_ids"]) for x in q]
    t0 = q[0]["t_ms"]
    t = [(x["t_ms"] - t0) / 1000 for x in q]
    cid, gap = C.conversations(rows)
    return rows, t, cid, dict(gap)


def sample(rate, seed):
    """Requests of a random share of whole conversations; (index, arrival, L, O, block-path hashes, parent index)."""
    rows, t, cid, par = trace()
    rng = random.Random(seed)
    frac = rate / (len(rows) / t[-1])
    keep = {c for c in range(max(cid) + 1) if rng.random() < frac}
    out = []
    for i, (L, O, h) in enumerate(rows):
        if cid[i] in keep:
            acc, hs = 0, []
            for x in h:
                acc = hash((acc, x))
                hs.append(acc)
            out.append((i, t[i], L, O, hs, par.get(i)))
    return out


def window_rows(k, rate):
    """A time-stretched replay window (as the GPU Jobs send it) in the same format, without continuation links."""
    out = []
    by = {q["row"]: q for q in C.LD.trace_rows()[0]}
    for rid, a, L, O in R.window(rate, k, 32):
        acc, hs = 0, []
        for x in by[int(rid.split("r")[-1])]["hash_ids"]:
            acc = hash((acc, x))
            hs.append(acc)
        out.append((rid, a, L, O, hs, None))
    return out


def own(e, r, hit):
    return e.F(r.input_len) - e.F(hit)


def simulate(spec, router, steal, parkmove, copy, save, rows, n_gpu=2, warm=WARM_S, k=5, tpot_mult=5):
    tpot = tpot_mult * R.idle_step()
    fl, tmin = R.floor_fn(), R.CFG["slo"]["t_min_s"]
    count = {}
    for x in rows:
        for h in x[4]:
            count[h] = count.get(h, 0) + 1
    reqs, byi = [], {}
    for i, a, L, O, hs, par in rows:
        r = E.Req(request_id=str(i), send_s=a, input_len=L, output_len=O, max_new=O)
        r.hs, r.parent, r.hit_key, r.reused, r.kids = hs, byi.get(par), None, 0, []
        r.end_key = (("e", hs[L // C.BLK - 1]), L + O) if L >= 2 * C.BLK else (("solo", i), L + O)
        r.path = [h for h in hs if count[h] > 1]
        if r.parent is not None:
            r.path.append(r.parent.end_key[0])
            r.parent.kids.append(r)
        byi[i] = r
        reqs.append(r)
    ready = sorted(((r.send_s, j) for j, r in enumerate(reqs) if r.parent is None), reverse=True)
    import bisect
    engs = [make_engine(spec, tpot, save) for _ in range(n_gpu)]
    cnt = {"steal": 0, "move": 0, "copy": 0, "copy_s": 0.0}
    watch = {}

    def hits(r):
        return [(e.store.match(r) or (None, 0))[1] for e in engs]

    def release(r, now):
        """Route r at time `now`."""
        for e in engs:
            for q in e.waiting + e.fut[e.fi:]:
                e.refresh(q)
        hb = hits(r)
        eff = [max(hb)] * n_gpu if copy else hb
        if n_gpu == 1:
            g = 0
        elif router[0] == "S":
            g = 0 if r.input_len >= int(router[1:]) else 1
        elif router == "RR":
            g = cnt["rr"] = 1 - cnt.get("rr", 1)
        else:
            lw = [T.work(e, now) + own(e, r, h) for e, h in zip(engs, eff)]
            if router == "LW":
                key = lw
            elif router == "PW":
                key = []
                for e, h, w in zip(engs, eff, lw):
                    r.prefilled = h
                    key.append((T.predicted_wait(e, r, now, spec) + own(e, r, h), w))
            else:                                                  # HOME
                key = [(-h, w) for h, w in zip(hb, lw)]
            g = min(range(n_gpu), key=lambda i: (key[i], i))
        r.prefilled, at = 0, now
        if copy and max(hb) > hb[g]:
            o = engs[1 - g].store
            kk = o.match(r)
            o.touch(kk)
            lat, bw = T.LINKS[copy]
            dt = lat + (T.STATE_B + T.KV_B * kk[1]) / bw
            if dt < own(engs[g], r, hb[g]) - own(engs[g], r, kk[1]):
                engs[g].store.save(kk, None)
                at = now + dt
                cnt["copy"] += 1
                cnt["copy_s"] += dt
        engs[g].put(r, at)

    def rebalance(now):
        for i, e in enumerate(engs):
            if e.waiting or e.chunk is not None or e.fi < len(e.fut) or e.paused_p or len(e.running) >= e.cap - 1:
                continue
            o = engs[1 - i]
            at = now if e.idle else max(e.t, now)
            fresh = [x for x in o.waiting if x.entry_s is None] if steal else []
            if fresh and not o.idle and not (at >= o.t and o.chunk is None):
                rk = {v: n for n, v in enumerate(o.policy.order([o.view_fn(x, now) for x in fresh], now))} if o.policy else None
                q = min(fresh, key=lambda x: rk[x.request_id]) if rk else fresh[0]
                o.waiting.remove(q)
                q.prefilled, q.hit_key = 0, None
                e.put(q, at)
                cnt["steal"] += 1
            elif parkmove and o.paused_p:
                q = o.paused_p.pop(0)
                o._track.pop(q.request_id, None)
                q.paused_s += now - q._pause_t0
                q.state, q.holds_slot, q.hit_key, q.carried = "waiting", False, None, True
                dt = T.move_cost(q, parkmove)
                e.put(q, at + dt)
                cnt["move"] += 1

    while True:
        busy = [e for e in engs if not e.idle]
        e = min(busy, key=lambda x: x.t) if busy else None
        if ready and (e is None or e.t >= ready[-1][0]):
            now, j = ready.pop()
            r = reqs[j]
            r.send_s = now
            r.deadline_s = now + M.ttft_deadline(r.input_len, k, fl, tmin)
            release(r, now)
            if r.kids:
                watch[j] = r
        elif e is None:
            break
        else:
            e.step()
            for j in [j for j, r in watch.items() if r.state == "done"]:
                r = watch.pop(j)
                for c in r.kids:                                   # the user cannot send the next turn before the answer is complete
                    bisect.insort(ready, (max(c.send_s, r.end_gpu_s + e.c0), reqs.index(c)), key=lambda x: (-x[0], -x[1]))
            now = min([x.t for x in engs if not x.idle] or [e.t])
        if n_gpu == 2 and (steal or parkmove):
            rebalance(now)
    assert all(r.state == "done" for r in reqs), sum(r.state != "done" for r in reqs)
    sc = [r for r in reqs if r.send_s >= warm]
    outs = engs[0].outcomes(sc)
    tt = M.attainment(outs, k, fl, tmin)
    cn = tt["class_n"]
    dec = [M.cumulative_ok(q, tpot) for q in outs]
    return {"n": len(outs), "ok_ttft": round(tt["all"] * len(outs)), "class_ok_ttft": {c: round((tt["class"][c] or 0) * cn[c]) for c in M.CLASS_NAMES}, "class_n": cn, "ok_dec": sum(dec),
            "class_ok_dec": {c: sum(d for d, q in zip(dec, outs) if M.length_class(q["input_len"]) == c) for c in M.CLASS_NAMES},
            "ok_goodput": round(M.attainment(outs, k, fl, tmin, tpot, "itl")["all"] * len(outs)), "ttft_vals": [M.ttft(q) for q in outs],
            "pause_p": sum(x.stats.get("pause_p", 0) for x in engs), "steal": cnt["steal"], "move": cnt["move"], "move_s": 0.0, "copy": cnt["copy"],
            "reused": sum(r.reused for r in sc), "input": sum(r.input_len for r in sc), "deep_hits": sum(r.reused > 512 for r in sc)}


# ---------------------------------------------------------------- experiment (CONV_RULES_2026-12-16.html)
LOADS = {"0.60": 0.4394, "0.75": 0.5493, "0.90": 0.6592}              # nominal requests per second per GPU (share of the saturation rate measured WITHOUT reuse)
ROUTERS = ["S8192", "S16384", "S32768", "RR", "LW", "PW", "HOME"]
TUNE, EVAL = [100, 101, 102, 103], list(range(8))
N6S = [{"arm": "N6", "tau": 0.0, "theta_g": g, "mixed": False} for g in (0.05, 0.1)]
PS = [{"arm": "Pd", "tau": 0.0, "theta_p": p, "theta_g": g, "mixed": False} for p in (2.0, 4.0) for g in (0.05, 0.1)]
#            specs  parkmove  copy      save
GROUPS = {"F0": ([{"arm": "F0"}], None, None, "all"), "N6": (N6S, None, None, "all"), "P": (PS, None, None, "all"), "P+parkmove": (PS, "nvlink", None, "all"),
          "N6+copy": (N6S, None, "nvlink", "all"), "P+copy": (PS, None, "nvlink", "all"), "N6+end": (N6S, None, None, "end"), "P+end": (PS, None, None, "end"),
          "N6+end+copy": (N6S, None, "nvlink", "end"), "P+end+copy": (PS, None, "nvlink", "end")}
QUESTIONS = {"Q1 preemption": ("P", "N6"), "Q2 state copy": ("N6+copy", "N6"), "Q3 answer-end states only": ("N6+end", "N6"), "Q4 move parked": ("P+parkmove", "P"),
             "Q5 preemption with Q2 and Q3 in place": ("P+end+copy", "N6+end+copy")}


def _job(a):
    key, seed, rate = a
    spec, router, steal, pm, cp, sv = json.loads(key)
    return key, seed, simulate(spec, router, steal, pm, cp, sv, sample(2 * rate, seed))


def run(pool, keys, seeds, rate):
    out = {}
    for k, w, r in pool.imap_unordered(_job, [(k, s, rate) for s in seeds for k in keys], chunksize=2):
        out.setdefault(k, {})[w] = r
    return out


def summ(pw):
    s = T.summ(pw)
    s.pop("move_s")
    return {**s, "copy": sum(r["copy"] for r in pw.values()), "reuse": sum(r["reused"] for r in pw.values()) / sum(r["input"] for r in pw.values())}


def experiment(pool, load):
    rate = LOADS[load]
    keys = {g: [json.dumps([s, r, st, pm, cp, sv]) for r in ROUTERS for st in (False, True) for s in specs] for g, (specs, pm, cp, sv) in GROUPS.items()}
    tr = run(pool, sorted({k for v in keys.values() for k in v}), TUNE, rate)

    def pick(ks, floor):
        ok = [k for k in ks if floor is None or T.att(tr[k], "ok_dec") >= floor] or ks
        return max(ok, key=lambda k: (T.att(tr[k]), -ks.index(k)))
    best = {}
    for g in GROUPS:
        ref = {"P": "N6", "P+parkmove": "N6", "P+copy": "N6+copy", "P+end": "N6+end", "P+end+copy": "N6+end+copy", "N6+copy": "N6", "N6+end": "N6", "N6+end+copy": "N6"}.get(g)
        best[g] = pick(keys[g], T.att(tr[best[ref]], "ok_dec") - G.THRESH if ref else None)
    rt = {f"{g}|{r}": pick([k for k in keys[g] if json.loads(k)[1] == r], None) for g in GROUPS for r in ROUTERS}
    er = run(pool, sorted(set(best.values()) | set(rt.values())), EVAL, rate)
    arms = {g: summ(er[k]) for g, k in best.items()}
    qs = {q: T.cmp(er[best[a]], er[best[b]], EVAL) for q, (a, b) in QUESTIONS.items()}
    return {"label": T.LABEL + " · 재사용 많은 조건 보정 없음", "load": load, "best": best, "arms": arms, "questions": qs,
            "labels": {q: T.label(arms[QUESTIONS[q][1]]["ttft"], c) for q, c in qs.items()}, "by_router": {k: {x: summ(er[v])[x] for x in ("ttft", "dec", "goodput", "reuse")} | {"spec": v} for k, v in rt.items()}}


def main():
    trace()
    d = PR.HERE / "out_2026-12-16"
    R.idle_step(), R.floor_fn()
    with Pool(26) as pool:
        for load in LOADS:
            o = experiment(pool, load)
            (d / f"CONV_{load}.json").write_text(json.dumps(o, indent=1, ensure_ascii=False))
            print(load, o["labels"], flush=True)


if __name__ == "__main__":
    sys.exit(main())
