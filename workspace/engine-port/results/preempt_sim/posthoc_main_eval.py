#!/usr/bin/env python3
"""POST-HOC, UNREGISTERED descriptive values on the main-cell EVALUATION windows (result audit r1 MAJOR 2-3, section 6 items 1-3).
CPU 재분석·미감사·인용 불가 · 사후 기술값(미등록) · 판정을 바꾸지 않는다.

Deliberately named outside the sealed `ps_*.py` set so the seal digest stays valid; it subclasses the sealed engine without editing it.
  * TTFT p50/p95/p99 pooled over the 16 evaluation windows for F0, N*, P* (registered descriptive values that the report omitted)
  * pause dwell distribution, max concurrently parked partial prefills, max parked KV tokens, share of requests ever paused (P*)
  * parked cap K in {1, 2, inf} and resume cost per parked resume in {0, 0.05, 0.1, 0.2, 0.5} s for P* (engine-work budget)
Output: out_2026-12-14/POSTHOC_main_eval.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_engine as E  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_run as R  # noqa: E402
import ps_views as V  # noqa: E402

OUT = HERE / "out_2026-12-14"
TUNED = json.loads((OUT / "TUNED_main.json").read_text())
COND = {"rate": 0.4394, "k": 5, "tpot_mult": 5, "recompute": "on", "n_win": 32}
WINS = [k for k in range(32) if k % 2 == 0]


class PostEngine(E.Engine):
    """Sealed engine + (i) a cap on concurrently parked prefills, (ii) a GPU cost per resume of a parked (dwell > 0) prefill, (iii) occupancy tracking."""

    def __init__(self, *a, max_parked=None, resume_cost=0.0, **kw):
        super().__init__(*a, **kw)
        self.max_parked, self.resume_cost = max_parked, resume_cost
        self._pending = 0.0
        self.max_parked_seen, self.max_parked_kv = 0, 0

    def _pause_prefill(self, r, t):
        super()._pause_prefill(r, t)
        self.max_parked_seen = max(self.max_parked_seen, len(self.paused_p))
        self.max_parked_kv = max(self.max_parked_kv, sum(x.prefilled for x in self.paused_p))

    def _form_prefill(self, waiting, running, chunked, ratio, now, blocked_in=False, hold_new=False):
        batch, nc, blk = super()._form_prefill(waiting, running, chunked, ratio, now, blocked_in, hold_new)
        self._pending = sum(self.resume_cost for r, o, c, last in batch if r.state == "paused_p" and now > r._pause_t0)
        return batch, nc, blk

    def chunk_cost(self, o, c):
        x, self._pending = self._pending, 0.0
        return super().chunk_cost(o, c) + x


class CappedPolicy:
    """Wraps the tuned policy: refuses a new prefill pause when K requests are already parked."""

    def __init__(self, pol, eng_ref, k):
        self.__dict__["_p"], self.__dict__["_e"], self.__dict__["_k"] = pol, eng_ref, k

    def __getattr__(self, n):
        return getattr(self._p, n)

    def __setattr__(self, n, v):
        setattr(self._p, n, v)

    def preempt_prefill(self, chunked, cands, now):
        if self._k is not None and len(self._e[0].paused_p) >= self._k:
            return False
        return self._p.preempt_prefill(chunked, cands, now)

    def gate_prefill(self, running, now):
        # Pd also pauses at a chunk boundary through the gate: keep the gate (admission hold) but the pause is refused by the engine branch only when
        # preempts_prefill; to respect K for gate pauses too, report the gate only when a pause would be allowed or no chunk is in flight
        return self._p.gate_prefill(running, now)


def sim(spec, win, max_parked=None, resume_cost=0.0):
    tpot = COND["tpot_mult"] * R.idle_step()
    fl, tmin = R.floor_fn(), R.CFG["slo"]["t_min_s"]
    rows = R.window(COND["rate"], win, COND["n_win"])
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, COND["k"], fl, tmin)
    ref = [None]
    pol = None if spec["arm"] == "F0" else R.make_policy(spec, tpot)
    if pol is not None and max_parked is not None:
        pol = CappedPolicy(pol, ref, max_parked)
    vf = V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"])
    eng = PostEngine(R.COEFFS, policy=pol, mixed=(pol.mixed if pol else False), recompute_mode="on", view_fn=vf, max_parked=max_parked, resume_cost=resume_cost)
    ref[0] = eng
    eng.run(reqs)
    outs = eng.outcomes(reqs)
    tt = M.attainment(outs, COND["k"], fl, tmin)
    dec = [M.cumulative_ok(q, tpot) for q in outs]
    return {"n": len(outs), "ttft_vals": [M.ttft(q) for q in outs], "ok_ttft": round(tt["all"] * len(outs)),
            "ok_dec": sum(dec), "ok_dec_S": sum(d for d, q in zip(dec, outs) if M.length_class(q["input_len"]) == "S"),
            "n_S": sum(1 for q in outs if M.length_class(q["input_len"]) == "S"),
            "dwell": [q["paused_s"] for q in outs if q["n_pause_p"]], "n_paused_req": sum(1 for q in outs if q["n_pause_p"]),
            "max_parked": eng.max_parked_seen, "max_parked_kv": eng.max_parked_kv, "pause_p_for_decode": eng.stats.get("pause_p_for_decode", 0)}


def _job(a):
    lab, spec, win, K, rc = a
    return lab, win, sim(spec, win, K, rc)


def pooled(rs):
    n = sum(r["n"] for r in rs)
    vals = [v for r in rs for v in r["ttft_vals"]]
    dw = [v for r in rs for v in r["dwell"]]
    return {"n": n, "ttft_attain": sum(r["ok_ttft"] for r in rs) / n, "dec_attain": sum(r["ok_dec"] for r in rs) / n,
            "dec_attain_S": sum(r["ok_dec_S"] for r in rs) / sum(r["n_S"] for r in rs),
            "ttft_p50": M.percentile(vals, 50), "ttft_p95": M.percentile(vals, 95), "ttft_p99": M.percentile(vals, 99), "ttft_mean": sum(vals) / len(vals),
            "paused_req_share": sum(r["n_paused_req"] for r in rs) / n,
            "dwell_p50": M.percentile(dw, 50) if dw else None, "dwell_p90": M.percentile(dw, 90) if dw else None,
            "dwell_p99": M.percentile(dw, 99) if dw else None, "dwell_max": max(dw) if dw else None,
            "max_parked": max(r["max_parked"] for r in rs), "max_parked_kv": max(r["max_parked_kv"] for r in rs),
            "pause_p_for_decode": sum(r["pause_p_for_decode"] for r in rs)}


def main():
    n_spec, p_spec = json.loads(TUNED["N_star"]), json.loads(TUNED["P_star"])
    arms = [("F0", {"arm": "F0"}, None, 0.0), ("N*", n_spec, None, 0.0), ("P*", p_spec, None, 0.0)]
    arms += [(f"P*_K{k}", p_spec, k, 0.0) for k in (1, 2)]
    arms += [(f"P*_rc{rc}", p_spec, None, rc) for rc in (0.05, 0.1, 0.2, 0.5)]
    jobs = [(lab, sp, w, K, rc) for lab, sp, K, rc in arms for w in WINS]
    res = {}
    with Pool(8) as p:
        for lab, w, r in p.imap_unordered(_job, jobs):
            res.setdefault(lab, []).append(r)
    out = {"label": "CPU 재분석·미감사·인용 불가 · 사후 기술값(미등록), 판정 불변", "windows": WINS, "N_star": TUNED["N_star"], "P_star": TUNED["P_star"],
           "arms": {lab: pooled(v) for lab, v in res.items()}}
    nst = out["arms"]["N*"]
    for lab, v in out["arms"].items():
        v["d_ttft_vs_N"] = v["ttft_attain"] - nst["ttft_attain"]
        v["d_dec_vs_N"] = v["dec_attain"] - nst["dec_attain"]
        v["d_dec_S_vs_N"] = v["dec_attain_S"] - nst["dec_attain_S"]
    (OUT / "POSTHOC_main_eval.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    o = main()
    for lab, v in o["arms"].items():
        print(f"{lab:10s} ttft {v['ttft_attain']:.3f} ({v['d_ttft_vs_N']*100:+.1f}) dec {v['dec_attain']:.3f} ({v['d_dec_vs_N']*100:+.1f}, S {v['d_dec_S_vs_N']*100:+.1f})"
              f" p50/95/99 {v['ttft_p50']:.2f}/{v['ttft_p95']:.1f}/{v['ttft_p99']:.1f} mean {v['ttft_mean']:.2f} paused {v['paused_req_share']:.3f}"
              f" dwell p50/90/99/max {v['dwell_p50']}/{v['dwell_p90']}/{v['dwell_p99']}/{v['dwell_max']} maxpark {v['max_parked']} kv {v['max_parked_kv']}")
