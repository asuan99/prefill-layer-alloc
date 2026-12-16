#!/usr/bin/env python3
"""Step 2 of SEAT_RULES: in the cells where a shortage remains, does evicting a DECODING request beat the best non-preemptive admission?  One GPU.
CPU 재분석·미감사·인용 불가 · [유도].  Rules: EVICT_RULES_2026-12-16.html (committed before the run).

base   N6.      skip  N6, but a request that does not fit is passed over instead of blocking the queue (non-preemptive).
evict  skip + when the most urgent waiting request (0 <= slack < theta_p) does not fit, running requests with the largest decode slack (>= theta_d) give up seat and KV until it fits.
       They come back through the queue (their slack = time to the next token deadline).  Return cost: "recompute" = full prefill of prompt + generated; "host" = copy out + in at HOST_BW, charged to the GPU."""
import inspect
import json
import sys
import textwrap
from multiprocessing import Pool

import posthoc_engine_retune as PR
import seat_sim as S
import twogpu_sim as T
from posthoc_engine_retune import E, G, M, R, V

HOST_BW = 25e9                                              # [가정] GPU <-> host, not measured
CELLS = [(12, None, 0.75), (12, 0.30, 0.75), (12, 0.50, 0.75)]
TUNE, EVAL = list(range(10, 14)), list(range(20, 28))


def patched(src, pairs):
    s = textwrap.dedent(src)
    for a, b in pairs:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    return s


_run = patched(PR._SRC.replace(PR._OLD, PR._NEW), [
    ("        waiting.append(fut[fi])\n", "        waiting.append(fut[fi])\n            blocked = blocked and not self.skip\n"),
    ("running = self._apply_decode_actions(running, waiting, t)\n", "running = self._apply_decode_actions(running, waiting, t)\n                blocked = blocked and not self._evicted\n"),
])
_form = patched(inspect.getsource(PR.EngEngine._form_prefill).replace("super()._form_prefill", "E.Engine._form_prefill").replace("(waiting, running, chunked, ratio, now, blocked_in, hold_new)", "(self, waiting, running, chunked, ratio, now, blocked_in, hold_new)"), [
    ("    held = self._held()\n", "    held = self._held()\n    self._ratio = ratio\n    passed = False\n"),
    ("        if extend + min(r.max_new - r.out, E.CLIP) >= rem_total:\n            self.stats[\"no_token_blocks\"] += 1\n            blocked = True\n            break\n",
     "        if self._kv(r, extend) + min(r.max_new - r.out, E.CLIP) >= rem_total:\n            self.stats[\"no_token_blocks\"] += 1\n            if self.skip:\n                passed = True\n                continue\n            blocked = True\n            break\n"),
    ("            rem_total -= extend + min(r.max_new, E.CLIP) + 1\n", "            rem_total -= self._kv(r, extend) + min(r.max_new, E.CLIP) + 1\n"),
    ("    return batch, new_chunked, blocked\n", "    return batch, new_chunked, blocked or (passed and not batch)\n"),
])
_ns = dict(E.__dict__, E=E)
exec(compile(_run, "<run+evict>", "exec"), _ns)
exec(compile(_form, "<form+skip>", "exec"), _ns)


class Engine(PR.EngEngine):
    skip, ev = False, None
    run, _form_prefill = _ns["run"], _ns["_form_prefill"]
    _evicted, _ratio = False, E.RATIO_INIT

    def _kv(self, r, extend):
        return r.rc_target if (r.recompute and self.recompute_mode != "off") else extend

    def recompute_cost(self, L):
        return 2 * (T.STATE_B + T.KV_B * L) / HOST_BW

    def _apply_decode_actions(self, running, waiting, t):
        self._evicted = False
        if self.ev is None or not running:
            return running
        pol, vf = self.policy, self.view_fn
        best = None
        for r in waiting:
            if r.first_gpu_s is None:
                s = pol.slack(vf(r, t), t)
                if 0 <= s < self.ev["theta_p"] and (best is None or s < best[0]):
                    best = (s, r)
        if best is None:
            return running
        j = best[1]
        need = self._extend(j) + min(j.max_new, E.CLIP) + 1
        parked = self._held()
        free = self.kv_total - self._live(running, self.chunked, parked) - sum(min(r.max_new - r.out, E.CLIP) * self._ratio for r in running) - sum(self._resv(r) for r in parked)
        seats = self.cap - len(running) - len(parked) - (self.chunked is not None)
        if need < free and seats > 0:
            return running
        vict = []
        for s, _, r in sorted(((pol.slack(vf(r, t), t), r.request_id, r) for r in running if r.n_evict < 3), key=lambda x: (-x[0], x[1])):
            if s < self.ev["theta_d"]:
                break
            vict.append(r)
            free += r.input_len + r.out + min(r.max_new - r.out, E.CLIP) * self._ratio
            seats += 1
            if need < free and seats > 0:
                break
        if not (need < free and seats > 0):
            return running                                  # evicting everyone who can afford it would still not make room: evict no one
        for r in vict:
            r.state, r.recompute, r.holds_slot, r.prefilled = "waiting", True, False, 0
            r.rc_target, r.n_evict = r.input_len + r.out, r.n_evict + 1
            waiting.append(r)
            self.stats["evict"] += 1
        self._evicted = True
        return [r for r in running if r.state != "waiting"]


def simulate(arm, cell, seed):
    """arm = {"cap", "skip", "theta_g", "ev": None | {"theta_p", "theta_d", "back"}}"""
    lam, rows = S.workload(*cell, seed)
    tpot, fl, tmin = 5 * R.idle_step(), R.floor_fn(), R.CFG["slo"]["t_min_s"]
    reqs = [E.Req(request_id=str(i), send_s=a, input_len=L, output_len=O, max_new=O) for i, (a, L, O) in enumerate(rows)]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, 5, fl, tmin)
    ref, (c, kv) = [None], S.CAPS[arm["cap"]]
    ev = arm["ev"]
    pol = PR.EngPolicy(R.make_policy({"arm": "N6", "tau": 0.0, "theta_g": arm["theta_g"], "mixed": False}, tpot), ref, 1)
    pol.acts_on_decode = ev is not None
    e = Engine(R.COEFFS, cap=c, kv_total=kv, policy=pol, mixed=False, recompute_mode="off" if ev and ev["back"] == "recompute" else "on",
               view_fn=V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"]))
    e.skip, e.ev = arm["skip"], ev
    ref[0] = e
    e.run(reqs)
    outs = e.outcomes([r for r in reqs if r.send_s >= S.WARM])
    tt = M.attainment(outs, 5, fl, tmin)
    cn = tt["class_n"]
    dec = [M.cumulative_ok(q, tpot) for q in outs]
    return {"n": len(outs), "ok_ttft": round(tt["all"] * len(outs)), "class_n": cn, "class_ok_ttft": {k: round((tt["class"][k] or 0) * cn[k]) for k in cn}, "ok_dec": sum(dec),
            "ok_goodput": round(M.attainment(outs, 5, fl, tmin, tpot, "itl")["all"] * len(outs)), "ttft_vals": [M.ttft(q) for q in outs], "pause_p": 0, "steal": 0, "move": 0, "move_s": 0.0, "evict": e.stats["evict"], "end_p95": M.percentile([q["end_s"] - q["send_s"] for q in outs], 95)}


def _job(a):
    k, cell, s = a
    return a, simulate(json.loads(k), cell, s)


BASE = [{"cap": c, "skip": sk, "theta_g": g, "ev": None} for sk in (False, True) for c in ("58", "116", "174") for g in (0.05, 0.1)]
EV = {b: [{"cap": c, "skip": True, "theta_g": g, "ev": {"theta_p": p, "theta_d": d, "back": b}} for c in ("58", "116", "174") for g in (0.05, 0.1) for p in (2.0, 10.0) for d in (0.0, 2.0, 10.0)] for b in ("recompute", "host")}


def main():
    R.idle_step(), R.floor_fn()
    K = lambda a: json.dumps(a, sort_keys=True)  # noqa: E731
    groups = {"base": [K(a) for a in BASE if not a["skip"]], "skip": [K(a) for a in BASE if a["skip"]], "evict+recompute": [K(a) for a in EV["recompute"]], "evict+host": [K(a) for a in EV["host"]]}
    out = []
    with Pool(26) as p:
        tr = dict(p.imap_unordered(_job, [(k, c, s) for c in CELLS for s in TUNE for g in groups.values() for k in g], chunksize=2))
        picks = {}
        for c in CELLS:
            tab = {k: {s: tr[(k, c, s)] for s in TUNE} for g in groups.values() for k in g}
            b = max(groups["base"] + groups["skip"], key=lambda k: T.att(tab[k]))
            fl = T.att(tab[b], "ok_dec") - G.THRESH
            sel = {"base": max(groups["base"], key=lambda k: T.att(tab[k])), "skip": max(groups["skip"], key=lambda k: T.att(tab[k])), "best non-preemptive": b}
            for g in ("evict+recompute", "evict+host"):
                ok = [k for k in groups[g] if T.att(tab[k], "ok_dec") >= fl] or groups[g]
                sel[g] = max(ok, key=lambda k: T.att(tab[k]))
            picks[c] = sel
        er = dict(p.imap_unordered(_job, sorted({(k, c, s) for c in CELLS for k in picks[c].values() for s in EVAL}, key=str), chunksize=1))
    for c in CELLS:
        pw = {g: {s: er[(k, c, s)] for s in EVAL} for g, k in picks[c].items()}
        arms = {g: {"spec": json.loads(picks[c][g]), "n": sum(x["n"] for x in v.values()), "ttft": T.att(v), "dec": T.att(v, "ok_dec"), "goodput": T.att(v, "ok_goodput"), "evict": sum(x["evict"] for x in v.values()),
                    "end_p95": sum(x["end_p95"] for x in v.values()) / len(v)} for g, v in pw.items()}
        row = {"cell": c, "arms": arms, "cmp": {g: T.cmp(pw[g], pw["best non-preemptive"], EVAL) for g in ("evict+recompute", "evict+host")}, "skip_vs_base": T.cmp(pw["skip"], pw["base"], EVAL)}
        row["labels"] = {g: T.label(arms["best non-preemptive"]["ttft"], v) for g, v in row["cmp"].items()}
        out.append(row)
        print("==", c, row["labels"])
        for g, a in arms.items():
            print(f"  {g:20s} ttft {100*a['ttft']:.1f} dec {100*a['dec']:.1f} good {100*a['goodput']:.1f} evict {a['evict']} end_p95 {a['end_p95']:.0f}", a["spec"])
        for g, v in {**row["cmp"], "skip-base": row["skip_vs_base"]}.items():
            print(f"  {g}: {100*v['d_ttft']:+.1f} [{100*v['ci_ttft'][0]:+.1f},{100*v['ci_ttft'][1]:+.1f}] dec {100*v['d_dec']:+.1f} good {100*v['d_goodput']:+.1f}")
    (PR.HERE / "out_2026-12-16" / "EVICT.json").write_text(json.dumps({"label": T.LABEL.replace("2대", "긴 응답·축출"), "cells": out}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
