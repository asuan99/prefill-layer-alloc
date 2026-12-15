#!/usr/bin/env python3
"""POST-HOC, UNREGISTERED re-tuning of the main cell under the constraints of the Pb engine patch (2026-12-15).
CPU 재분석·미감사·인용 불가 · 사후 기술값(미등록) · 전부 [유도] · 봉인된 관문 판정(GATE_RESULT_2026-12-14)을 바꾸지 않는다.

Purpose: input for the serving-comparison PREREG (Pb vs N6, + F0, N3), not a gate.  Named outside the sealed `ps_*.py` set so the
seal digest stays valid; the sealed engine is subclassed, never edited.

Engine-patch constraints modelled (src/multiplex/preempt_pb.py, design note D1-D5; GPU gate pdmux-preempt-engine-02c0b51-20261214082523):
  K    at most 1 parked prefill (PDMUX_PREEMPT_MAX_PARKED in {0,1}); applies to urgent parks and to Pd decode-gate parks.
       N3 (queue order only) = engine PB=1 with MAX_PARKED=0.
  D1   an urgent park is refused when fewer than 2 request seats are free (cap - running < 2).  (batch_is_full part not modelled.)
  D2   if admission forms an empty batch while a request is parked and no gate holds, the parked request is force-resumed at position 0;
       also when admission is KV-blocked (engine before_admission: batch_is_full -> forced continuation).
  D4   while parked, its remaining need (unprefilled prompt + min(max_new - out, 4096)) is reserved in rem_total; released when it is re-admitted.
  D3   arrival = scheduler receive time in the engine; here = client send time (not modelled, disclosed).
  mixed chunk unsupported by the patch -> mixed=False for every arm.  Engine queue order is slack order -> N6 with slack order only.
  cost  pause +1 ms charged on the next iteration, resume 0 ms (GPU gate measured medians: pause +1.0 ms, resume 0.0 ms) [측정 -> 입력].
  Mamba slot: a parked request keeps its seat under the cap (as in the sealed engine); slot-seconds and reserved KV token-seconds reported.

Selection (same rule shape as the sealed gate): tune windows (odd k) only; N6* = best N6 by tune TTFT attainment; P* = best TTFT among Pb/Pd whose
tune decode-side cumulative attainment >= N6* - 0.03; ties -> simpler arm, earlier grid position.  Each arm re-tuned, never re-scored.
Eval windows (even k): pooled attainment, window bootstrap CI vs N6* (ps_gate.boot_ci, seed 20261214), per class, TTFT p50/p95/p99, parking stats.
Output: out_2026-12-15/RETUNE_engine_main.json
"""
from __future__ import annotations

import inspect
import itertools
import json
import math
import os
import sys
import textwrap
from multiprocessing import Pool
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_engine as E  # noqa: E402
import ps_gate as G  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_run as R  # noqa: E402
import ps_views as V  # noqa: E402

OUT = HERE / "out_2026-12-15"
COND = dict(G.CONDS["main"])
INF = math.inf
PAUSE_COST_S = 0.001
RESUME_COST_S = 0.0
TUNE = [k for k in range(COND["n_win"]) if R.split_of(k) == "tune"]
EVAL = [k for k in range(COND["n_win"]) if R.split_of(k) == "eval"]
LABEL = "CPU 재분석·미감사·인용 불가 · 사후 기술값(미등록) · [유도] · 엔진 제약 재튜닝(서빙 PREREG 입력), 관문 판정 불변"


def specs():
    s = [{"arm": "F0"}]
    s += [{"arm": "N3", "tau": t} for t in G.TAUS]
    s += [{"arm": "N6", "tau": t, "theta_g": g, "mixed": False} for t, g in itertools.product(G.TAUS, G.THETA_G)]
    s += [{"arm": "Pb", "tau": t, "theta_p": p, "mixed": False} for t, p in itertools.product(G.TAUS, G.THETA_P)]
    s += [{"arm": "Pd", "tau": t, "theta_p": p, "theta_g": g, "mixed": False} for t, p, g in itertools.product(G.TAUS, [-INF] + G.THETA_P, G.THETA_G)]
    return s


# ---- run loop of the sealed engine with ONE condition widened (D2 under a KV block).  Patched from source so the sealed bytes stay as they are.
_SRC = textwrap.dedent(inspect.getsource(E.Engine.run))
_OLD = "if chunked is not None or (have_cand and not blocked):"
_NEW = "if chunked is not None or (have_cand and not blocked) or (pol is not None and self.paused_p and blocked and not gate_hold):"
assert _SRC.count(_OLD) == 1, "sealed run() changed: re-check the patch point"
_ns = dict(E.__dict__)
exec(compile(_SRC.replace(_OLD, _NEW), "<ps_engine.Engine.run + D2-under-block>", "exec"), _ns)
_RUN_D2 = _ns["run"]


class EngPolicy:
    """Wraps a sealed policy with K and D1 (urgent park refused with < 2 free seats)."""

    def __init__(self, pol, eng_ref, k):
        self.__dict__.update(_p=pol, _e=eng_ref, _k=k)

    def __getattr__(self, n):
        return getattr(self._p, n)

    def __setattr__(self, n, v):
        setattr(self._p, n, v)

    @property
    def preempts_prefill(self):
        return self._p.preempts_prefill and len(self._e[0].paused_p) < self._k

    def preempt_prefill(self, chunked, cands, now):
        d = self._p.preempt_prefill(chunked, cands, now)
        e = self._e[0]
        if d and e.cap - len(e._running) < 2:
            e.cnt["refuse_infeasible"] += 1
            return False
        if d:
            e.cnt["park_urgent"] += 1
        return d


class EngEngine(E.Engine):
    def __init__(self, *a, pause_cost=PAUSE_COST_S, resume_cost=RESUME_COST_S, **kw):
        super().__init__(*a, **kw)
        self.pause_cost, self.resume_cost = pause_cost, resume_cost
        self._pending, self._running = 0.0, []
        self.cnt = {"refuse_infeasible": 0, "park_urgent": 0, "resume_forced": 0, "resume_unforced": 0, "resume_same_iter": 0}
        self.max_parked_seen, self.max_parked_kv, self.max_resv = 0, 0, 0

    run = _RUN_D2

    def _resume(self, running, waiting, t):
        running = super()._resume(running, waiting, t)
        self._running = running
        return running

    def _resv(self, p):
        return (p.input_len - p.prefilled) + min(p.max_new - p.out, E.CLIP)

    def _pause_prefill(self, r, t):
        super()._pause_prefill(r, t)
        self._pending += self.pause_cost
        r._resv0 = self._resv(r)
        self.max_parked_seen = max(self.max_parked_seen, len(self.paused_p))
        self.max_parked_kv = max(self.max_parked_kv, sum(x.prefilled for x in self.paused_p))
        self.max_resv = max(self.max_resv, r._resv0)

    def chunk_cost(self, o, c):
        x, self._pending = self._pending, 0.0
        return super().chunk_cost(o, c) + x

    def decode_cost(self, b, ctx):
        x, self._pending = self._pending, 0.0
        return super().decode_cost(b, ctx) + x

    def _note_resume(self, r, now, forced):
        dwell = now - r._pause_t0
        self.cnt["resume_forced" if forced else ("resume_unforced" if dwell > 0 else "resume_same_iter")] += 1
        if dwell > 0:
            self._pending += self.resume_cost

    def _forced(self, p, running, rem_total, now):
        if min(E.CHUNK, rem_total) <= 0 and running:                 # D5: let a decode step free KV first
            return None
        tgt = self._target(p)
        c = min(E.CHUNK, tgt - p.prefilled)
        self._note_resume(p, now, True)
        return (p, p.prefilled, c, p.prefilled + c >= tgt)

    def _form_prefill(self, waiting, running, chunked, ratio, now, blocked_in=False, hold_new=False):
        """Sealed admission (ps_engine.Engine._form_prefill, policy branch) + D2, D4 and the engine's parked-continuation path."""
        if self.policy is None:
            return super()._form_prefill(waiting, running, chunked, ratio, now, blocked_in, hold_new)
        held = self._held()
        resv_d = running + [r for r in held if r.state == "paused_d"]
        rem_total = self.kv_total - self._live(running, chunked, held) - sum(min(r.max_new - r.out, E.CLIP) * ratio for r in resv_d)
        if blocked_in and chunked is None and self.paused_p and not hold_new:   # engine before_admission: batch full -> forced continuation
            b = self._forced(self.paused_p[0], running, rem_total, now)
            if b is None:
                return [], None, True
            return [b], (None if b[3] else b[0]), True
        batch, rem_chunk, rem_input, new_chunked = [], E.CHUNK, E.MAX_PREFILL, None
        if chunked is not None:
            tgt = self._target(chunked)
            c = min(E.CHUNK, tgt - chunked.prefilled)
            last = chunked.prefilled + c >= tgt
            batch.append((chunked, chunked.prefilled, c, last))
            rem_chunk -= c
            rem_input -= c
            rem_total -= c + (min(chunked.max_new, E.CLIP) + 1 if last else 0)
            new_chunked = None if last else chunked
            if not last:
                return batch, new_chunked, False
        if blocked_in:
            return batch, new_chunked, True
        if hold_new:
            return batch, new_chunked, False
        parked = self.paused_p[0] if self.paused_p else None
        resv = self._resv(parked) if parked is not None else 0
        rem_total -= resv                                                         # D4
        cands = waiting + list(self.paused_p)
        queue = self.policy.order([self.view_fn(r, now) for r in cands], now)
        byid = {r.request_id: r for r in cands}
        queue = [byid[i] for i in queue]
        n_new, n_slot_held, blocked = 0, len(held), False
        for r in queue:
            if r is parked:                                                       # engine admit_parked -> add_chunked_req (no reservation check)
                rem_total += resv
                resv = 0
                if rem_chunk <= 0 or rem_input <= 0 or (min(rem_chunk, rem_total) <= 0 and running):
                    rem_total -= self._resv(parked)
                    break
                tgt = self._target(r)
                c = min(rem_chunk, tgt - r.prefilled)
                last = r.prefilled + c >= tgt
                self._note_resume(r, now, False)
                batch.append((r, r.prefilled, c, last))
                rem_chunk -= c
                rem_input -= c
                rem_total -= c + (min(r.max_new, E.CLIP) + 1 if last else 0)
                if not last:
                    new_chunked = r
                    break
                continue
            if n_new + (1 if chunked is not None and batch and batch[0][0] is chunked else 0) >= self.cap - len(running) - n_slot_held:
                self.stats["cap_stops"] += 1
                break
            if rem_chunk <= 0:
                break
            extend = self._extend(r)
            if extend + min(r.max_new - r.out, E.CLIP) >= rem_total:
                self.stats["no_token_blocks"] += 1
                blocked = True
                break
            if batch and extend >= rem_input and extend <= rem_chunk:
                break
            if r.recompute and self.recompute_mode != "off" and extend > rem_chunk:
                break
            if extend <= rem_chunk:
                batch.append((r, r.prefilled if not (r.recompute and self.recompute_mode != "off") else 0, extend, True))
                rem_chunk -= extend
                rem_input -= extend
                rem_total -= extend + min(r.max_new, E.CLIP) + 1
                n_new += 1
            else:
                batch.append((r, r.prefilled, rem_chunk, False))
                new_chunked = r
                rem_total -= rem_chunk
                rem_chunk = 0
                n_new += 1
                break
        if not batch and new_chunked is None and parked is not None and parked.state == "paused_p":   # D2 after the loop
            b = self._forced(parked, running, rem_total + resv, now)
            if b is not None:
                batch.append(b)
                new_chunked = None if b[3] else b[0]
        return batch, new_chunked, blocked


def sim(spec, win):
    tpot = COND["tpot_mult"] * R.idle_step()
    fl, tmin, k = R.floor_fn(), R.CFG["slo"]["t_min_s"], COND["k"]
    rows = R.window(COND["rate"], win, COND["n_win"])
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, k, fl, tmin)
    vf = V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"])
    if spec["arm"] == "F0":
        eng = E.Engine(R.COEFFS, recompute_mode="on")
    else:
        ref = [None]
        pol = EngPolicy(R.make_policy(spec, tpot), ref, 0 if spec["arm"] == "N3" else 1)
        eng = EngEngine(R.COEFFS, policy=pol, mixed=False, recompute_mode="on", view_fn=vf)
        ref[0] = eng
    eng.run(reqs)
    outs = eng.outcomes(reqs)
    tt = M.attainment(outs, k, fl, tmin)
    cn = tt["class_n"]
    dec = [M.cumulative_ok(q, tpot) for q in outs]
    prim = M.attainment(outs, k, fl, tmin, tpot, "cum")
    ex = getattr(eng, "cnt", {})
    return {"win": win, "n": len(outs), "ok": round(prim["all"] * len(outs)), "class_ok": {c: round((prim["class"][c] or 0) * cn[c]) for c in M.CLASS_NAMES},
            "ok_ttft": round(tt["all"] * len(outs)), "class_ok_ttft": {c: round((tt["class"][c] or 0) * cn[c]) for c in M.CLASS_NAMES},
            "ok_dec": sum(dec), "class_ok_dec": {c: sum(d for d, q in zip(dec, outs) if M.length_class(q["input_len"]) == c) for c in M.CLASS_NAMES},
            "class_n": cn, "ttft_vals": [M.ttft(q) for q in outs],
            "dwell": [q["paused_s"] for q in outs if q["n_pause_p"]], "n_paused_req": sum(1 for q in outs if q["n_pause_p"]),
            "slot_s": sum(q["paused_s"] for q in outs if q["n_pause_p"]),
            "resv_kv_tok_s": sum(getattr(r, "_resv0", 0) * r.paused_s for r in reqs if r.n_pause_p),
            "pause_p": eng.stats.get("pause_p", 0), "pause_p_for_decode": eng.stats.get("pause_p_for_decode", 0),
            "max_parked": getattr(eng, "max_parked_seen", 0), "max_parked_kv": getattr(eng, "max_parked_kv", 0), "max_resv": getattr(eng, "max_resv", 0),
            **{k_: ex.get(k_, 0) for k_ in ("refuse_infeasible", "park_urgent", "resume_forced", "resume_unforced", "resume_same_iter")},
            "retractions": eng.stats.get("retractions", 0)}


def _job(a):
    spec, win = a
    return json.dumps(spec, sort_keys=True), win, sim(spec, win)


def run(spec_list, wins):
    out = {}
    with Pool(8) as p:
        for key, w, r in p.imap_unordered(_job, [(s, w) for s in spec_list for w in wins], chunksize=1):
            out.setdefault(key, {})[w] = r
    return out


def pooled(pw):
    rs = list(pw.values())
    n = sum(r["n"] for r in rs)
    vals = [v for r in rs for v in r["ttft_vals"] if v is not None]
    dw = [v for r in rs for v in r["dwell"]]
    tt, dec = R.pooled(pw, "ok_ttft"), R.pooled(pw, "ok_dec")
    agg = {k: sum(r[k] for r in rs) for k in ("pause_p", "pause_p_for_decode", "refuse_infeasible", "park_urgent", "resume_forced", "resume_unforced",
                                              "resume_same_iter", "n_paused_req", "retractions")}
    return {"n": n, "ttft_attain": tt["attain"], "ttft_class": tt["class"], "dec_attain": dec["attain"], "dec_class": dec["class"], "class_n": tt["class_n"],
            "joint_attain": R.pooled(pw, "ok")["attain"],
            "ttft_p50": M.percentile(vals, 50), "ttft_p95": M.percentile(vals, 95), "ttft_p99": M.percentile(vals, 99),
            "dwell_p50": M.percentile(dw, 50) if dw else None, "dwell_p99": M.percentile(dw, 99) if dw else None, "dwell_max": max(dw) if dw else None,
            "slot_s_total": sum(r["slot_s"] for r in rs), "resv_kv_tok_s_total": sum(r["resv_kv_tok_s"] for r in rs),
            "max_parked": max(r["max_parked"] for r in rs), "max_parked_kv": max(r["max_parked_kv"] for r in rs), "max_resv": max(r["max_resv"] for r in rs),
            **agg}


def select(summ, order):
    gi = {k: i for i, k in enumerate(order)}
    best = lambda keys: min(keys, key=lambda k: (-summ[k]["ttft_attain"], G.ARM_RANK.get(json.loads(k)["arm"], 9), gi[k]))  # noqa: E731
    by = lambda a: [k for k in order if json.loads(k)["arm"] == a]  # noqa: E731
    st = {a: best(by(a)) for a in ("N3", "N6", "Pb", "Pd")}
    st["F0"] = by("F0")[0]
    floor = summ[st["N6"]]["dec_attain"] - G.THRESH
    ok = [k for k in by("Pb") + by("Pd") if summ[k]["dec_attain"] >= floor]
    st["P*"] = best(ok) if ok else None
    return st


def main():
    OUT.mkdir(exist_ok=True)
    sl = specs()
    order = [json.dumps(s, sort_keys=True) for s in sl]
    tres = run(sl, TUNE)
    tsum = {k: pooled(v) for k, v in tres.items()}
    st = select(tsum, order)
    (OUT / "RETUNE_engine_main_TUNE.json").write_text(json.dumps({"label": LABEL + " — tune windows only", "cond": COND, "windows": TUNE, "stars": st,
                                                                   "summary": {k: {x: v[x] for x in ("ttft_attain", "dec_attain", "pause_p", "refuse_infeasible")} for k, v in tsum.items()}},
                                                                  indent=1, ensure_ascii=False))
    keys = sorted({v for v in st.values() if v})
    eres = run([json.loads(k) for k in keys], EVAL)
    arms = {lab: eres[k] for lab, k in st.items() if k}
    summ = {lab: pooled(v) for lab, v in arms.items()}
    ref = arms["N6"]
    for lab, pw in arms.items():
        s = summ[lab]
        s["spec"] = st[lab]
        s["d_ttft_vs_N6"] = s["ttft_attain"] - summ["N6"]["ttft_attain"]
        s["ci_ttft_vs_N6"] = G.boot_ci(pw, ref, "ok_ttft", EVAL)
        s["d_dec_vs_N6"] = s["dec_attain"] - summ["N6"]["dec_attain"]
        s["ci_dec_vs_N6"] = G.boot_ci(pw, ref, "ok_dec", EVAL)
        s["class_vs_N6"] = {c: {"n": s["class_n"][c], "d_ttft": (s["ttft_class"][c] or 0) - (summ["N6"]["ttft_class"][c] or 0),
                                "d_dec": (s["dec_class"][c] or 0) - (summ["N6"]["dec_class"][c] or 0),
                                "ci_ttft": G.boot_ci(pw, ref, "ok_ttft", EVAL, c)} for c in M.CLASS_NAMES}
    sealed = json.loads((HERE / "out_2026-12-14" / "EVAL_main.json").read_text())["summary"]
    out = {"label": LABEL, "cond": COND, "tune_windows": TUNE, "eval_windows": EVAL, "pause_cost_s": PAUSE_COST_S, "resume_cost_s": RESUME_COST_S,
           "constraints": ["K=1 (N3: K=0)", "D1 seats", "D2 forced resume (empty batch, KV block)", "D4 reservation", "mixed off", "N6 slack order", "D3 not modelled"],
           "stars": st, "arms": summ,
           "sealed_unconstrained_eval_reference": {k: {"ttft": v["ttft"]["attain"], "dec": v["dec"]["attain"]} for k, v in sealed.items()}}
    (OUT / "RETUNE_engine_main.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps(o["stars"], indent=1))
    for lab, v in o["arms"].items():
        print(f"{lab:4s} ttft {v['ttft_attain']:.4f} d {v['d_ttft_vs_N6']*100:+.2f} CI [{v['ci_ttft_vs_N6'][0]*100:+.2f},{v['ci_ttft_vs_N6'][1]*100:+.2f}]"
              f" dec {v['dec_attain']:.4f} d {v['d_dec_vs_N6']*100:+.2f}  cls " + " ".join(f"{c}{x['d_ttft']*100:+.1f}/{x['d_dec']*100:+.1f}" for c, x in v["class_vs_N6"].items())
              + f"  p50/95/99 {v['ttft_p50']:.2f}/{v['ttft_p95']:.1f}/{v['ttft_p99']:.1f}  parks {v['pause_p']} (dec {v['pause_p_for_decode']}) refD1 {v['refuse_infeasible']}"
              f" res f/u/y {v['resume_forced']}/{v['resume_unforced']}/{v['resume_same_iter']} maxKV {v['max_parked_kv']} maxresv {v['max_resv']}"
              f" slot_s {v['slot_s_total']:.0f} retr {v['retractions']}")
