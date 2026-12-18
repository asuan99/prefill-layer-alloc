#!/usr/bin/env python3
"""Parking-slot expansion (K parked prefills) replay simulator with the ENGINE's admission semantics at every K
(DESIGN_kpark_engine_2026-12-18.html rev2 sec 4 S1-S11; re-audit r2 conditions C1-C4).
CPU 재분석·미감사·인용 불가·[유도] · 투자 관문 입력, 서빙 이득 아님 · 판정 규칙 미등록: 평가 창(PR.EVAL)은 이 파일로 돌리지 않는다.

Built on the sealed substrate without editing it (R6): ps_engine.Engine -> posthoc_engine_retune.EngEngine -> cost_rule_sim.Eng
(noise / bias / queue refs) -> KEngine.  This module never imports the engine module (src/multiplex/preempt_pb.py) or SGLang;
test_kpark_sim.py checks that by AST.

What is replaced (policy arms only; policy=None still runs the sealed FCFS substrate):
  run()           cost_rule_sim's patched source of ps_engine.Engine.run, with these source substitutions (each asserted unique):
                    * the policy block (urgent park, Pd gate / decode park) -> _kp_hook1 = the engine's before_admission
                      (gate first; urgent park on the WAITING queue only; D1/S3; S5; forced hand-back of a parked request when
                      the batch is full or nothing waits = S7 target, no D5 there)
                    * the prefill-call condition -> engine early return  (chunked is not None or (waiting and not batch_is_full))
                    * the FIFO re-entry of a paused prefill into the waiting queue (ps_engine.py:424) -> progress violation
                      (the engine never re-admits a parked request as a new request; nothing runnable while parked = C1 breach)
                    * `blocked` = the engine's running_batch.batch_is_full: set by the cap stop and by NO_TOKEN (before or after an
                      add), reset by _kp_post_prefill / _kp_idle_reset (substrate hooks) and, as sealed, on every finish
                    * ratio update / reset through methods (substrate hooks), per-iteration progress bookkeeping (C1 invariant)
  _form_prefill   a port of Scheduler._get_new_batch_prefill_raw hooks 2-6 + PrefillAdder (add_chunked_req, add_one_req,
                  budget_state) for the radix-ON, page 1, no-mixed, no-host-hit path: every chunk continuation (plain, forced,
                  parked) takes min(rem_chunk, int(rem_total)) and falls back to rem_chunk when that is <= 0 (d); per-parked KV
                  reservation, own share released on resume (S4, C4); held_slots = parked outside the batch (S10); parked requests
                  sorted with the waiting queue by the policy order, done -> continue, truncated / skip -> break (S6); after-loop
                  forced resume of the first parked request in that order with D5 (S7).

Four places where posthoc_engine_retune.EngEngine differed from the engine at K = 1 (audit r2 C2), now as the engine:
  (a) D1 refuses an urgent park also when batch_is_full            counter kd["a_d1_full"]
  (b) forced resume before admission when batch_is_full or nothing waits (EngEngine: only when KV-blocked)   kd["b_*"]
  (c) no D5 check on that forced resume (EngEngine: skipped it when min(CHUNK, rem_total) <= 0 with requests running)  kd["c_*"]
  (d) resume chunk = min(rem_chunk, int(rem_total)), <= 0 -> rem_chunk, unforced resume skipped when <= 0   kd["d_*"]
Further differences found while porting (also engine-side now, counted in kd; listed in the hand-off report):
  (e) the cap stop sets batch_is_full                                  kd["e_cap_full"]
  (f) NO_TOKEN from budget_state AFTER an add sets batch_is_full       kd["f_post_add_notoken"]
  (g) a request with extend >= rem_input is not cut into the batch when the batch is not empty (OTHER)  kd["g_rem_input_other"]
  (h) plain chunk continuation also clipped by rem_total               kd["h_chunk_clipped"]
  (i) Pd: gate evaluated first and whenever requests run; urgent park only if the gate is off   kd["i_*"]
  (j) a parked request ahead of the first waiting request still resumes in the loop while batch_is_full   kd["j_resume_under_full"]
  (k) urgent candidates = waiting queue only (EngEngine: waiting + paused)   kd["k_cand_differs"]
  (l) page overhead +1 token for every added request, truncated ones included (EngEngine: none on truncated pieces)
Substrate conventions kept from the sealed engine (not K semantics; hooks so the fake-world test can align them):
  KV of a running request = input + out (engine: input + out - 1) [_live]; batch_is_full after a decode finish is reset
  immediately (engine: at the next decode's filter); new_token_ratio dynamics [_kp_ratio_*]; service times.
S5 (D6) available KV A = available_kv(): schedule_policy.py:447-475 (PrefillAdder._get_running_request_total_token_offset +
  rem_total_tokens) evaluated at the park decision, mixed 0.  A is a new_token_ratio-scaled ESTIMATE: it does not guarantee that
  every parked request can finish (disclosed).  Applied to urgent and decode-protection parks, only when a request is already parked.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import cost_rule_sim as CR  # noqa: E402
import posthoc_engine_retune as PR  # noqa: E402
import ps_engine as E  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_run as R  # noqa: E402
import ps_views as V  # noqa: E402

LABEL = "CPU 재분석·미감사·인용 불가·[유도] · 튜닝 창 기술값, 판정 아님 · K 의미 = DESIGN_kpark rev2 §4"
CONTINUE, NO_TOKEN, OTHER = "continue", "no_token", "other"
PAGE = 1


class ProgressViolation(AssertionError):
    pass


# ------------------------------------------------------------------ S5: available KV (twin of schedule_policy.py:447-475)
def available_kv(*, available, evictable=0, full_available=None, full_evictable=0, swa_available=None, swa_evictable=0,
                 is_hybrid_swa=False, is_hybrid_ssm=False, running=(), new_token_ratio=1.0, mixed=0, clip=E.CLIP):
    """PrefillAdder.rem_total_tokens right after construction: available_and_evictable - (mixed + sum_running
    min(max_new - out, clip) * new_token_ratio).  running = [(max_new_tokens, n_output_ids), ...].
    Branches as in the source: hybrid SWA -> min(full avail + full evictable, swa avail + swa evictable); hybrid SSM ->
    avail + full evictable; else avail + evictable.  Own implementation (R6): the engine module must carry its own twin."""
    if is_hybrid_swa:
        ae = min(full_available + full_evictable, swa_available + swa_evictable)
    elif is_hybrid_ssm:
        ae = available + full_evictable
    else:
        ae = available + evictable
    off = mixed + sum([min(max_new - out, clip) * new_token_ratio for max_new, out in running])   # same summation order as the source
    return ae - off


# ------------------------------------------------------------------ run(): source substitutions on cost_rule_sim's run
def _sub(src, old, new, count=1):
    assert src.count(old) == count, f"sealed run() changed: anchor found {src.count(old)} times, expected {count}: {old[:70]!r}"
    return src.replace(old, new)


def _build_run():
    s = CR._src
    s = _sub(s, "fi, t, ratio = 0, 0.0, RATIO_INIT", "fi, t, ratio = 0, 0.0, self._kp_ratio_reset()")
    s = _sub(s, "            fi += 1\n        gate_hold = False\n",
             "            fi += 1\n        if pol is not None:\n            self._kp_iter_start(t, waiting, running, chunked, blocked)\n"
             "        gate_hold = False\n")
    a = "            self._waiting_now, self._running_now, self._chunked_now = waiting, running, chunked\n            if pol.preempts_prefill"
    b = "            gate_hold = gate and chunked is not None\n"
    assert s.count(a) == 1 and s.count(b) == 1
    i, j = s.index(a), s.index(b) + len(b)
    s = s[:i] + "            chunked, gate, gate_hold = self._kp_hook1(waiting, running, chunked, blocked, t, ratio)\n" + s[j:]
    s = _sub(s, "ratio = max(RATIO_MIN, ratio - RATIO_DECAY)", "ratio = self._kp_ratio_decay(ratio)", count=2)
    s = _sub(s, "                ctx = sum(r.input_len + r.out for r in running)\n                t += self.decode_cost(",
             "                self._kp_tokens(len(running))\n                ctx = sum(r.input_len + r.out for r in running)\n"
             "                t += self.decode_cost(")
    s = _sub(s, "            ctx = sum(r.input_len + r.out for r in running)\n            t += self.decode_cost(",
             "            self._kp_tokens(len(running))\n            ctx = sum(r.input_len + r.out for r in running)\n"
             "            t += self.decode_cost(")
    s = _sub(s, "        if chunked is not None or (have_cand and not blocked) or (pol is not None and self.paused_p and blocked and not gate_hold):",
             "        if chunked is not None or (waiting and not blocked):")
    s = _sub(s, "        if batch:\n            dt, rc_dt = 0.0, 0.0\n",
             "        if batch:\n            _kp_d0, _kp_r0 = done, len(running)\n            self._kp_note_batch(batch)\n"
             "            dt, rc_dt = 0.0, 0.0\n")
    s = _sub(s, "            chunked = new_chunked\n            if blk:\n                blocked = True\n",
             "            chunked = new_chunked\n            if blk:\n                blocked = True\n"
             "            blocked = self._kp_post_prefill(blocked, new_chunked is not None, done > _kp_d0, _kp_r0 == 0)\n")
    s = _sub(s, "        # nothing runnable this iteration\n",
             "        # nothing runnable this iteration\n        if pol is not None and self.paused_p:\n"
             "            self._kp_stuck(t, waiting, running, chunked, blocked)\n")
    s = _sub(s, "            if self.paused_p:\n                r = self.paused_p.pop(0)\n                r.state, r.holds_slot = \"waiting\", False\n"
                "                r.paused_s += t - r._pause_t0\n                waiting.append(r)\n", "")   # FIFO re-entry (ps_engine.py:424) removed
    s = _sub(s, "            ratio = RATIO_INIT\n            blocked = False\n",
             "            ratio = self._kp_ratio_reset()\n            blocked = self._kp_idle_reset(blocked)\n")
    s = _sub(s, "    return fut\n", "    if pol is not None:\n        self._kp_iter_start(t, None, None, None, blocked)\n    return fut\n")
    ns = dict(E.__dict__)
    exec(compile(s, "<ps_engine.Engine.run + D2 + queue refs + kpark engine hooks>", "exec"), ns)
    return ns["run"], s


_RUN, RUN_SRC = _build_run()


class KEngine(CR.Eng):
    """Engine-semantics admission with up to k_park parked prefills (policy arms).  kc = engine counter names (preempt_pb.py c),
    kd = difference / diagnostic counters, kp_viol = progress / safety violations (C1), kp_events = park / resume / refuse records."""
    run = _RUN
    s7 = "order"                     # forced-resume target: "order" (design S7) | "fifo" (descriptive alternative row)
    mut_no_after_forced = False      # mutation for the C1 test: drop the after-loop forced resume (hook 6)
    strict = True                    # raise ProgressViolation on the first C1 breach
    trace = False                    # record per-iteration snapshots (decision-parity test)

    def __init__(self, *a, k_park=1, chunk=E.CHUNK, max_prefill=E.MAX_PREFILL, **kw):
        super().__init__(*a, **kw)
        if self.mixed:
            raise ValueError("mixed chunk is not supported by the engine patch")
        if not 0 <= k_park:
            raise ValueError("k_park >= 0")
        self.k_park, self.kp_chunk, self.kp_max_prefill = k_park, chunk, max_prefill
        self.kc = {k: 0 for k in ("park_urgent", "park_decode", "resume_trivial", "resume_yield", "resume_parked", "resume_forced",
                                  "refuse_k", "refuse_infeasible", "refuse_infeasible_kv", "gated_iters", "hold_iters", "max_parked",
                                  "iters")}
        self.kd = {k: 0 for k in ("a_d1_full", "a_s3_parked_seats", "b_forced_pre", "b_forced_pre_full", "b_forced_pre_nowait",
                                  "b_old_would_not", "c_old_d5_block", "d_resume_clipped", "d_resume_fallback", "d_unforced_skip_norun",
                                  "d_forced_d5_skip", "e_cap_full", "f_post_add_notoken", "g_rem_input_other", "h_chunk_clipped",
                                  "i_gate_extra_evals", "i_gate_on_with_chunk", "j_resume_under_full", "k_cand_differs",
                                  "s5_checks", "kv_over_iters", "kv_over_prefill")}
        self.kp_viol, self.kp_events, self.kp_trace = [], [], []
        self.kp_parked_hist = {}          # n_parked at iteration start -> iterations
        self.kp_resv_tok_s = 0.0          # reserved KV token-seconds (S4), R13
        self._kp_iter, self._kp_full_src, self._kp_prev, self._kp_t_prev = 0, None, None, 0.0
        self._kp_hold = False

    # ---- substrate hooks (defaults = the sealed substrate / the real scheduler)
    def _kp_ratio_reset(self):
        return E.RATIO_INIT

    def _kp_ratio_decay(self, ratio):
        return max(E.RATIO_MIN, ratio - E.RATIO_DECAY)

    def _kp_post_prefill(self, full, truncated_in_batch, finished_in_batch, running_was_empty):
        """Scheduler.get_next_batch_to_run: last_batch.filter_batch drops finished requests AND the chunked request, so
        batch_is_full is reset after any prefill batch that had a finished or a still-chunked request; when the running
        batch was empty it is replaced by the prefill batch (flag False)."""
        if finished_in_batch or truncated_in_batch or running_was_empty:
            self._kp_full_src = None
            return False
        return full

    def _kp_idle_reset(self, full):
        self._kp_full_src = None
        return False

    def _kp_running_off(self, r, ratio):
        return min(r.max_new - r.out, E.CLIP) * ratio

    def _kp_avail(self, running, chunked):
        """allocator available + evictable (prefix-cache hits not modelled -> 0, hybrid-SSM branch)."""
        return self.kv_total - self._live(running, chunked, self._held())

    # ---- events / bookkeeping
    def _kp_ev(self, ev, **kw):
        self.kp_events.append({"ev": ev, "iter": self._kp_iter, **kw})

    def _kp_resv_of(self, p):
        return self._resv(p)

    def _kp_order(self, reqs, now):
        if not reqs:
            return []
        by = {r.request_id: r for r in reqs}
        return [by[i] for i in self.policy.order([self.view_fn(r, now) for r in reqs], now)]

    def _kp_target(self, now, exclude=()):
        cand = [p for p in self.paused_p if id(p) not in exclude]
        if not cand:
            return None
        return cand[0] if self.s7 == "fifo" else self._kp_order(cand, now)[0]

    def _kp_park(self, r, t, reason, s_i=None):
        self._pause_prefill(r, t)
        r._kp_park_iter, r._kp_reason = self._kp_iter, reason
        self.kc["park_" + reason] += 1
        self.kc["max_parked"] = max(self.kc["max_parked"], len(self.paused_p))
        if reason == "decode":
            self.stats["pause_p_for_decode"] = self.stats.get("pause_p_for_decode", 0) + 1
        self._kp_ev("park", rid=r.request_id, reason=reason, n_parked=len(self.paused_p))

    def _kp_resumed(self, r, position, forced, now):
        kind = "parked" if r._kp_park_iter != self._kp_iter else ("trivial" if position == 0 else "yield")
        self.kc["resume_" + kind] += 1
        if forced:
            self.kc["resume_forced"] += 1
        self._note_resume(r, now, forced)
        self._kp_ev("resume", rid=r.request_id, kind=kind, forced=forced, position=position,
                    n_parked=len(self.paused_p) - 1)
        return kind

    def _kp_refuse(self, r, why, counter):
        self.kc[counter] += 1
        if why is not None:
            self._kp_ev("refuse", rid=r.request_id, why=why)

    # ---- C1 progress invariant + safety (checked for the PREVIOUS iteration at the start of the next one)
    def _kp_iter_start(self, t, waiting, running, chunked, full):
        if self._kp_prev is not None:
            p0, r0, c0, st = self._kp_prev
            if p0 or self.paused_p:                               # parked at the start or at the end of that iteration
                tok = st["tokens"]
                if tok <= 0:
                    self._kp_violate("no progress while parked", st)
            if p0:
                if r0 == 0 and not c0 and not st["admitted"] and st["parked_progress"] <= 0:
                    self._kp_violate("idle admission with parked and nothing running: no parked request progressed", st)
            if self.paused_p:
                self.kp_resv_tok_s += sum(self._resv(p) for p in self.paused_p) * (t - self._kp_t_prev)
        if waiting is None:
            return
        n = len(self.paused_p)
        self.kp_parked_hist[n] = self.kp_parked_hist.get(n, 0) + 1
        if len(running) + (chunked is not None) + n > self.cap:
            self._kp_violate("seats over cap", {"iter": self._kp_iter + 1})
        if self._live(running, chunked, self._held()) > self.kv_total:
            self.kd["kv_over_iters"] += 1                         # decode growth past the ratio-scaled reservation (retraction regime)
        self._kp_prev = (n, len(running), chunked is not None,
                         {"iter": self._kp_iter + 1, "tokens": 0, "admitted": False, "parked_progress": 0,
                          "parked": [p.request_id for p in self.paused_p]})
        self._kp_parked_at_start = {id(p) for p in self.paused_p}
        self._kp_chunked_orig = chunked
        self._kp_t_prev = t
        if self.trace:
            self.kp_trace.append({"t": t, "waiting": sorted(r.request_id for r in waiting),
                                  "running": sorted(r.request_id for r in running),
                                  "parked": [p.request_id for p in self.paused_p],
                                  "chunked": None if chunked is None else chunked.request_id, "full": bool(full),
                                  "kv": self._live(running, chunked, self._held()), "out": ("idle", [])})

    def _kp_note_batch(self, batch):
        st = self._kp_prev[3]
        for r, o, c, last in batch:
            st["tokens"] += c
            if id(r) in self._kp_parked_at_start:
                st["parked_progress"] += c
            elif r is not self._kp_chunked_orig:
                st["admitted"] = True
        if self.trace:
            self.kp_trace[-1]["out"] = ("prefill", [(r.request_id, c) for r, o, c, last in batch])

    def _kp_tokens(self, n):
        self._kp_prev[3]["tokens"] += n
        if self.trace:
            self.kp_trace[-1]["out"] = ("decode", sorted(r for r in self.kp_trace[-1]["running"]))

    def _kp_violate(self, what, st):
        self.kp_viol.append({"what": what, **st})
        if self.strict:
            raise ProgressViolation(f"{what}: {st}")

    def _kp_stuck(self, t, waiting, running, chunked, full):
        st = dict(self._kp_prev[3])
        if self.trace:
            self.kp_trace[-1]["out"] = ("idle", [])
        self.kp_viol.append({"what": "nothing runnable while parked", **st})
        raise ProgressViolation(f"nothing runnable while parked: {st}")

    # ---- small rule methods (one place each; the parity test mutates them to show it can fail)
    def _kp_d1_refuse(self, full, seats):
        """S3 / D1 (a): batch_is_full, or fewer than 2 seats once the parked requests' seats are taken."""
        return full or seats < 2

    def _kp_force_pre(self, full, waiting):
        """(b) forced hand-back before admission: the batch is full or nothing waits (no D5 here, (c))."""
        return full or not waiting

    def _kp_chunk_size(self, rem_chunk, rem_total, left):
        """(d) PrefillAdder.add_chunked_req: min(rem_chunk, int(rem_total)), <= 0 -> rem_chunk.  -> (size, truncated, fallback)"""
        rt = min(rem_chunk, int(rem_total))
        fb = rt <= 0
        if fb:
            rt = rem_chunk
        return min(left, rt), left > rt, fb

    # ---- hook 1: PreemptController.before_admission with the K list
    def _kp_s5_ok(self, r_new, running, chunked, ratio):
        if not self.paused_p:
            return True
        self.kd["s5_checks"] += 1
        A = available_kv(available=self._kp_avail(running, chunked), is_hybrid_ssm=True,
                         running=[(r.max_new, r.out) for r in running], new_token_ratio=ratio, mixed=0)
        return sum(self._resv(p) for p in self.paused_p) + self._resv(r_new) <= A

    def _kp_hook1(self, waiting, running, chunked, full, t, ratio):
        pol = self.policy
        self._kp_iter += 1
        self.kc["iters"] += 1
        self._kp_hold = False
        self._waiting_now, self._running_now, self._chunked_now = waiting, running, chunked
        if pol.gates and running:
            if not (waiting or self.paused_p or chunked is not None):
                self.kd["i_gate_extra_evals"] += 1
            gate = pol.gate_prefill([self.view_fn(r, t) for r in running], t)
            if gate:
                if chunked is not None:
                    self.kd["i_gate_on_with_chunk"] += 1
                    if pol.preempts_prefill and len(self.paused_p) < self.k_park:
                        if self._kp_s5_ok(chunked, running, chunked, ratio):
                            self._kp_park(chunked, t, "decode")
                            chunked = None
                        else:
                            self._kp_refuse(chunked, "infeasible_kv", "refuse_infeasible_kv")
                    elif pol.preempts_prefill:
                        self.kc["refuse_k"] += 1
                if chunked is None:
                    if waiting or self.paused_p:
                        self.kc["gated_iters"] += 1
                    return None, True, False
                self.kc["hold_iters"] += 1
                self._kp_hold = True
                return chunked, True, True
        if pol.preempts_prefill and chunked is not None and waiting:
            vch = self.view_fn(chunked, t)
            dec = pol.preempt_prefill(vch, [self.view_fn(r, t) for r in waiting], t)
            if self.paused_p and dec != pol.preempt_prefill(vch, [self.view_fn(r, t) for r in waiting + self.paused_p], t):
                self.kd["k_cand_differs"] += 1
            if dec:
                seats = self.cap - len(running) - len(self.paused_p)
                if len(self.paused_p) >= self.k_park:
                    self._kp_refuse(chunked, "max_parked", "refuse_k")
                elif self._kp_d1_refuse(full, seats):
                    if full and seats >= 2:
                        self.kd["a_d1_full"] += 1
                    if seats < 2 <= self.cap - len(running):
                        self.kd["a_s3_parked_seats"] += 1
                    self._kp_refuse(chunked, "infeasible", "refuse_infeasible")
                elif not self._kp_s5_ok(chunked, running, chunked, ratio):
                    self._kp_refuse(chunked, "infeasible_kv", "refuse_infeasible_kv")
                else:
                    self._kp_park(chunked, t, "urgent")
                    chunked = None
        if self.paused_p and chunked is None and self._kp_force_pre(full, waiting):
            p = self._kp_target(t)
            self.kd["b_forced_pre"] += 1
            self.kd["b_forced_pre_full" if full else "b_forced_pre_nowait"] += 1
            if not (full and self._kp_full_src == "notoken_cand"):
                self.kd["b_old_would_not"] += 1
            rt = self.kv_total - self._live(running, chunked, self._held()) - sum(self._kp_running_off(r, ratio) for r in running)
            if min(self.kp_chunk, rt) <= 0 and running:
                self.kd["c_old_d5_block"] += 1
            self.paused_p.remove(p)
            p.state, p.holds_slot = "prefilling", False
            p.paused_s += t - p._pause_t0
            self._kp_resumed(p, 0, True, t)
            chunked = p
        return chunked, False, False

    # ---- hooks 2-6 + PrefillAdder
    def _form_prefill(self, waiting, running, chunked, ratio, now, blocked_in=False, hold_new=False):
        if self.policy is None:
            return E.Engine._form_prefill(self, waiting, running, chunked, ratio, now, blocked_in, hold_new)
        if self.paused_d or any(r.recompute for r in waiting):
            raise ValueError("kpark: decode pauses / evictions are not modelled")
        kd = self.kd
        st = {"full": bool(blocked_in), "rc": self.kp_chunk, "ri": self.kp_max_prefill,
              "ot": float(sum(self._kp_running_off(r, ratio) for r in running)), "oc": 0.0}
        avail = self._kp_avail(running, chunked)
        batch, nc = [], [None]

        def rem_total():
            return avail - st["ot"]

        def upd(ext, max_new_term):
            st["ot"] += ext + max_new_term + PAGE
            st["oc"] += ext + PAGE
            st["ri"] -= ext
            st["rc"] -= ext

        def set_full(src):
            if not st["full"]:
                self._kp_full_src = src
            st["full"] = True

        def chunk_size(left):
            return self._kp_chunk_size(st["rc"], rem_total(), left)

        cont = None
        if chunked is not None:                                   # add_chunked_req for the in-progress chunk
            left = self._target(chunked) - chunked.prefilled
            c, trunc, _ = chunk_size(left)
            if c < min(self.kp_chunk, left):
                kd["h_chunk_clipped"] += 1
            batch.append((chunked, chunked.prefilled, c, not trunc))
            upd(c, 0 if trunc else min(chunked.max_new, E.CLIP))
            cont = chunked if trunc else None
        resv = {}
        if not hold_new:                                          # hook 3: D4 / S4 reservation, one share per parked request
            for p in self.paused_p:
                resv[id(p)] = self._resv(p)
                st["ot"] += resv[id(p)]
        resumed = set()

        def add_parked(p, forced):
            if st["rc"] <= 0:
                return "skip"
            if not forced and st["ri"] <= 0:
                return "skip"
            st["ot"] -= resv.pop(id(p), 0)                            # C4: own share only
            rt_raw = min(st["rc"], int(rem_total()))
            if rt_raw <= 0:
                if not forced or running:
                    if forced:
                        kd["d_forced_d5_skip"] += 1
                    elif not running:
                        kd["d_unforced_skip_norun"] += 1
                    resv[id(p)] = self._resv(p)
                    st["ot"] += resv[id(p)]
                    return "skip"
            position = len(batch)
            self._kp_resumed(p, position, forced, now)
            resumed.add(id(p))
            if st["full"]:
                kd["j_resume_under_full"] += 1
            left = self._target(p) - p.prefilled
            c, trunc, fb = chunk_size(left)
            if fb:
                kd["d_resume_fallback"] += 1
            elif c < min(st["rc"], left):
                kd["d_resume_clipped"] += 1
            batch.append((p, p.prefilled, c, not trunc))
            upd(c, 0 if trunc else min(p.max_new, E.CLIP))
            if trunc:
                nc[0] = p
                return "truncated"
            return "done"

        def add_one(r):
            ext = self._extend(r)
            total = ext + min(max(r.max_new - r.out, 0), E.CLIP)
            if total >= rem_total():
                return NO_TOKEN
            if ext >= st["ri"] and batch:
                if ext > st["rc"] > 0:
                    kd["g_rem_input_other"] += 1
                return OTHER
            if ext <= st["rc"]:
                batch.append((r, r.prefilled, ext, True))
                upd(ext, min(r.max_new, E.CLIP))
            else:
                trunc = st["rc"]
                if trunc <= 0:
                    return OTHER
                batch.append((r, r.prefilled, trunc, False))
                nc[0] = r
                upd(trunc, 0)
            if rem_total() <= 0 or avail - st["oc"] <= 0:
                kd["f_post_add_notoken"] += 1
                return NO_TOKEN
            if st["ri"] <= 0 or st["rc"] <= 0:
                return OTHER
            return CONTINUE

        cands = [] if hold_new else self._kp_order(waiting + list(self.paused_p), now)
        for r in cands:                                           # hook 4/5 loop
            if r.state == "paused_p":
                if add_parked(r, False) == "done":
                    continue
                break
            held = sum(1 for p in self.paused_p if id(p) not in resumed)
            if len(batch) >= (self.cap - len(running)) - held:
                if not st["full"]:
                    kd["e_cap_full"] += 1
                set_full("cap")
                self.stats["cap_stops"] += 1
            if st["full"]:
                break
            res = add_one(r)
            if res != CONTINUE:
                if res == NO_TOKEN:
                    set_full("notoken_cand" if not batch or batch[-1][0] is not r else "notoken_after_add")
                    self.stats["no_token_blocks"] += 1
                break
        left_parked = [p for p in self.paused_p if id(p) not in resumed]
        if left_parked and not hold_new and not self.mut_no_after_forced:      # hook 6: D2 / S7 forced resume
            if not batch and nc[0] is None and cont is None:
                add_parked(self._kp_target(now, exclude=resumed), True)
        new_chunked = cont if cont is not None else nc[0]
        if sum(c for _, _, c, _ in batch) > avail:
            kd["kv_over_prefill"] += 1                            # the world's "KV over-commit" (prepare_for_extend) condition
        return batch, new_chunked, st["full"]


# ------------------------------------------------------------------ cost_rule_sim.sim with KEngine (same policy construction, no re-tuning)
def sim(spec, rows, k_park=1, noise=0.0, seed="", bias=1.0, s7="order", strict=True):
    """rows = ((id, arrival, input, output), ...).  -> outcomes, engine, policy.  The policy is built exactly as in
    cost_rule_sim.sim (sealed formula rule, theta as registered); the parking places are k_park (N3: 0)."""
    tpot = PR.COND["tpot_mult"] * R.idle_step(); k = PR.COND["k"]; fl = R.floor_fn(); tmin = R.CFG["slo"]["t_min_s"]
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, k, fl, tmin)
    pc = CR.COEF_POLICY[spec.get("coef", "job2")]; c = pc["prefill"]
    vf = V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], c["c0_s"])
    if spec["arm"] in ("CG", "CP"):
        pol = (CR.CostGate if spec["arm"] == "CG" else CR.CostPause)(c["b1_s_per_tok"], c["b2_s_per_tok2"], tpot, False, spec["tau"])
        pol.th_log = []; pol.pc = pc["decode"]
    else:
        pol = R.make_policy({kk: v for kk, v in spec.items() if kk != "coef"}, tpot); pol.b1, pol.b2 = c["b1_s_per_tok"], c["b2_s_per_tok2"]
    pol.c0 = c["c0_s"]
    kp = 0 if spec["arm"] == "N3" else k_park
    eng = KEngine(R.COEFFS, policy=pol, mixed=False, recompute_mode="on", view_fn=vf, pause_cost=spec.get("pause_cost", PR.PAUSE_COST_S), k_park=kp)
    eng.s7, eng.strict = s7, strict
    eng.noise_sd, eng.rng, eng.bias = noise, random.Random(f"{seed}:{noise}"), bias
    if spec["arm"] in ("CG", "CP"):
        pol.eng = eng; pol.k_park = kp; pol.err = spec.get("err", 1.0); pol.no_pb = spec.get("no_pb", False)
    eng.run(reqs)
    return eng.outcomes(reqs), eng, pol


# ------------------------------------------------------------------ tune-window runner (descriptive; the eval split is refused here)
ARMS = {}
for _K in (1, 2, 4):
    ARMS[f"K{_K}"] = (CR._FP, _K, 0.0, 1.0, "order")
    ARMS[f"K{_K} j3n0.05"] = (dict(CR._FP, coef="job3"), _K, 0.05, 1.0, "order")
for _K in (2, 4):
    ARMS[f"K{_K} s7fifo"] = (CR._FP, _K, 0.0, 1.0, "fifo")
for _a in ("N3", "FN"):                        # comparators under the same engine-semantics admission (rule g changes them too)
    ARMS[f"{_a} kpark"] = (CR.ARMS[_a][0], CR.ARMS[_a][1], 0.0, 1.0, "order")
    ARMS[f"{_a} kpark j3n0.05"] = (dict(CR.ARMS[_a][0], coef="job3"), CR.ARMS[_a][1], 0.05, 1.0, "order")
REF_ARMS = ("FP1", "FP1 j3n0.05", "FP4", "N3", "FN", "N3 j3n0.05", "FN j3n0.05")   # sealed cost_rule_sim arms, same tune windows


def _score(outs, eng):
    r = CR.score(outs)
    tpot = PR.COND["tpot_mult"] * R.idle_step(); fl = R.floor_fn(); k = PR.COND["k"]; tmin = R.CFG["slo"]["t_min_s"]
    r.pop("ttft"); r.pop("maxgap")
    r["class_n"], r["class_ok"] = {c: 0 for c in M.CLASS_NAMES}, {c: 0 for c in M.CLASS_NAMES}
    for q in outs:
        c = M.length_class(q["input_len"]); r["class_n"][c] += 1
        r["class_ok"][c] += q["first_s"] - q["send_s"] <= M.ttft_deadline(q["input_len"], k, fl, tmin) and M.cumulative_ok(q, tpot)
    r["ttft_vals"] = [M.ttft(q) for q in outs]
    r["max_parked"] = getattr(eng, "max_parked_seen", 0)
    return r


def _job(a):
    which, arm, w, rate = a
    rows = R.window(rate, w, 32)
    if which == "ref":
        sp, kp, sd, bias = CR.ARMS[arm]
        outs, e, _ = CR.sim(sp, rows, kp, sd, f"tune:{w}", bias)
        r = _score(outs, e)
        r["cnt"] = dict(e.cnt)
        r["stats"] = {k: e.stats.get(k, 0) for k in ("pause_p", "pause_p_for_decode", "pause_parked", "pause_trivial", "pause_yield", "cap_stops", "no_token_blocks", "retractions")}
        return which, arm, w, r
    sp, kp, sd, bias, s7 = ARMS[arm]
    try:
        outs, e, _ = sim(sp, rows, kp, sd, f"tune:{w}", bias, s7=s7, strict=True)
    except ProgressViolation as ex:
        return which, arm, w, {"crash": f"ProgressViolation: {ex}"[:400]}
    except Exception as ex:  # noqa: BLE001  (reported, not hidden)
        return which, arm, w, {"crash": f"{type(ex).__name__}: {ex}"[:400]}
    r = _score(outs, e)
    r.update(kc=dict(e.kc), kd=dict(e.kd), viol=len(e.kp_viol), parked_hist=dict(e.kp_parked_hist), resv_kv_tok_s=e.kp_resv_tok_s,
             slot_s=sum(q["paused_s"] for q in outs if q["n_pause_p"]),
             stats={k: e.stats.get(k, 0) for k in ("pause_p", "pause_p_for_decode", "cap_stops", "no_token_blocks", "retractions")})
    return which, arm, w, r


def run_tune(rate=PR.COND["rate"], procs=16):
    from multiprocessing import Pool
    jobs = [("ref", a, w, rate) for a in REF_ARMS for w in PR.TUNE] + [("k", a, w, rate) for a in ARMS for w in PR.TUNE]
    res = {}
    with Pool(procs) as p:
        for which, a, w, r in p.imap_unordered(_job, jobs):
            res.setdefault(a, {})[w] = r
    return res


def pooled(pw):
    rs = list(pw.values())
    if any("crash" in r for r in rs):
        return {"crash": [r["crash"] for r in rs if "crash" in r]}
    n = sum(r["n"] for r in rs)
    t = [x for r in rs for x in r["ttft_vals"] if x is not None]
    out = {"n": n, "joint": 100 * sum(r["ok"] for r in rs) / n, "ttft": 100 * sum(r["ok_ttft"] for r in rs) / n,
           "dec": 100 * sum(r["ok_dec"] for r in rs) / n, "ttft_p50": M.percentile(t, 50), "ttft_p95": M.percentile(t, 95),
           "ttft_p99": M.percentile(t, 99), "max_parked": max(r["max_parked"] for r in rs),
           "max_parked_by_window": sorted(r["max_parked"] for r in rs)}
    for key in ("kc", "kd", "parked_hist", "cnt", "stats"):
        if key in rs[0]:
            agg = {}
            for r in rs:
                for k, v in r[key].items():
                    agg[str(k)] = agg.get(str(k), 0) + v
            out[key] = agg
    if "viol" in rs[0]:
        out["viol"] = sum(r["viol"] for r in rs)
        out["resv_kv_tok_s"] = sum(r["resv_kv_tok_s"] for r in rs)
        out["slot_s"] = sum(r["slot_s"] for r in rs)
    return out


def per_window_diff(res, a, b):
    rows = []
    for w in PR.TUNE:
        x, y = res[a][w], res[b][w]
        if "crash" in x or "crash" in y:
            rows.append({"win": w, "crash": True})
            continue
        rows.append({"win": w, "n": x["n"], "d_ok": x["ok"] - y["ok"], "d_ok_ttft": x["ok_ttft"] - y["ok_ttft"], "d_ok_dec": x["ok_dec"] - y["ok_dec"]})
    good = [r for r in rows if "crash" not in r]
    summ = {k: {"sum": sum(r[k] for r in good), "min": min(r[k] for r in good), "max": max(r[k] for r in good),
                "n_windows_nonzero": sum(1 for r in good if r[k] != 0)} for k in ("d_ok", "d_ok_ttft", "d_ok_dec")}
    return {"windows": rows, "summary": summ}


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "tune"
    if split != "tune":
        sys.exit("refused: only the tune windows (PR.TUNE) may be run; the eval windows wait for a registered metric and rule (design sec 5)")
    rate = float(sys.argv[2]) if len(sys.argv) > 2 else PR.COND["rate"]
    res = run_tune(rate)
    S = {a: pooled(v) for a, v in res.items()}
    D = {f"{a} - {b}": per_window_diff(res, a, b) for a, b in (("K1", "FP1"), ("K1 j3n0.05", "FP1 j3n0.05"), ("K2", "K1"), ("K4", "K1"),
                                                              ("K2 j3n0.05", "K1 j3n0.05"), ("K4 j3n0.05", "K1 j3n0.05"), ("K4", "FP4"),
                                                              ("K2 s7fifo", "K2"), ("K4 s7fifo", "K4"), ("FN kpark", "FN"), ("N3 kpark", "N3"),
                                                              ("FN kpark j3n0.05", "FN j3n0.05"), ("K1", "FN kpark"), ("K1 j3n0.05", "FN kpark j3n0.05"))}
    out = {"label": LABEL, "split": "tune", "windows": PR.TUNE, "rate": rate, "arms": S, "per_window": D}
    dst = H / "out_2026-12-18" / f"KPARK_TUNE_{rate}.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True))
    for a, s in S.items():
        if "crash" in s:
            print(f"{a:14s} CRASH {s['crash'][:2]}")
            continue
        print(f"{a:14s} joint={s['joint']:.2f} ttft={s['ttft']:.2f} dec={s['dec']:.2f} p99={s['ttft_p99']:.1f} maxK={s['max_parked']}",
              s.get("viol", ""), s.get("kd", ""))
    for k, v in D.items():
        print(k, v["summary"])
    print("wrote", dst)


if __name__ == "__main__":
    main()
