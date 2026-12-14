#!/usr/bin/env python3
"""Substrate: one SGLang v0.5.10 unified server as Job 3 ran it (Nano, radix ON, fcfs, non-overlap loop).  CPU 재분석·미감사·인용 불가.

Behaviour (engine-porter read-only trace 2026-12-14, sglang_engine_dev; S = managers/scheduler.py, P = managers/schedule_policy.py):
  * one iteration = a prefill batch if one can be formed (decode skipped that iteration, S:2281-2283), else one decode step of every running request (S:2284-2292)
  * an in-progress chunked request is continued every iteration (S:2365-2368, P:599-625) -> decode starves while admissible waiting requests exist
  * admission from the head of the waiting queue in queue order (fcfs = arrival order, P:120-125); the loop stops at the first request that does not fit (S:2484)
  * request cap: len(can_run) >= cap - len(running) stops (S:2446-2448); chunk budget 8192 new tokens per batch, a request larger than the remaining budget is cut
    and becomes the (single) chunked request, closing the batch (P:803, P:815-840); input budget 16384 (P:518-533, P:767/790)
  * radix-ON reservation (P:417-475, 526, 754-844): rem_total = KV_total - live - sum_running min(max_new - out, 4096) * ratio - sum_new (extend + min(max_new, 4096) + 1);
    NO_TOKEN if extend + min(max_new - out, 4096) >= rem_total -> batch full, no prefill until a running request finishes (S:2495, S:2643)
  * new_token_ratio 0.7 -> min 0.098, -0.001003 per decode step, reset to 0.7 when idle
  * retraction when free KV < number of running requests (B:1904-1940) -- counted (expected 0 in Job 3)
  * the last chunk's forward produces the first token (O:180-184); the request decodes from the next decode iteration on
  * radix-OFF variant (ChunkCache + ignore_eos): full reservation path add_one_req_ignore_eos (P:641-726) -- retraction is structurally impossible there (capsep audit)
Service times (fitted on Job 2 only, ps_fit.py): chunk [o, o+c) = F(o+c) - F(o), F(x) = b1 x + b2 x^2; decode step = a0 + a1 b + a2 ctx; c0 = per-request latency
outside the GPU loop, added to every delivered token time.
Prefix-cache hits are NOT modelled (Job 2 measured cached share 0.3-3.1 % of input tokens) -- disclosed simplification.
The engine knows each request's true output length (it stops at max_new_tokens = output_len with ignore_eos): that is the server, not the policy.

Policy hooks (PREREG rev0 sec 3; all [유도], not calibrated -- the gate calibrated the FCFS path only).  With policy=None and mixed=False the engine is the
calibrated FCFS substrate (regression: calib_job3.json must not change).
  * order: the policy orders the admission candidates (waiting + paused prefills) from RequestViews
  * mixed (SGLang enable_mixed_chunk): when a prefill batch runs and running decodes exist, each running request also gets one token in that iteration;
    the chunk budget is reduced by the number of running requests; iteration cost = prefill cost + a1*b + a2*ctx
  * prefill pause at a chunk boundary: the in-progress chunked request is parked (keeps its KV, Mamba slot and its place under the cap), cost 0
  * decode pause: a running request leaves the decode batch (keeps KV, slot), cost 0; resume puts it back
  * evict (recompute): a running request releases slot + KV and returns to waiting; re-admission recomputes input + generated tokens.  Recompute cost mode:
    'on' = measured cache-ON interval (Job 1, 67-114 ms by length, new tokens <= 64), 'mid' = per-length geometric mean of ON and OFF intervals (new tokens <= 64),
    'off' = full prefill of input + generated through F (chunked as usual).  During any recompute iteration every other request waits (prefill iteration).
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

CHUNK = 8192
MAX_PREFILL = 16384
CLIP = 4096
RATIO_INIT, RATIO_MIN = 0.7, 0.7 * 0.14
RATIO_DECAY = (RATIO_INIT - RATIO_MIN) / 600.0

# Job 1 forced retraction, interval to the next token after re-admission (ANALYSIS_PREEMPT_2026-12-04.html table, medians) [측정]
RC_LEN = [1024, 4096, 16384, 32768, 65536, 126976]
RC_ON_S = [0.068, 0.067, 0.072, 0.079, 0.087, 0.114]
RC_OFF_S = [0.165, 0.484, 1.913, 3.922, 8.270, 17.591]
RC_NEW_TOKENS = 64


def _interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x) - 1
    f = (x - xs[i]) / (xs[i + 1] - xs[i])
    return ys[i] + f * (ys[i + 1] - ys[i])


@dataclass
class Req:
    request_id: str
    send_s: float
    input_len: int
    output_len: int            # engine-side only (max_new_tokens actually sent)
    max_new: int               # what the server reserves against (= output_len in Job 3)
    prefilled: int = 0
    out: int = 0
    state: str = "future"      # future | waiting | prefilling | running | paused_p | paused_d | done
    first_gpu_s: float | None = None
    tok_gpu: list = field(default_factory=list)
    end_gpu_s: float | None = None
    entry_s: float | None = None
    n_chunks: int = 0
    deadline_s: float | None = None     # absolute TTFT deadline (cell clock), set by the SLO layer
    recompute: bool = False             # evicted, waiting for recompute
    holds_slot: bool = False            # paused prefill (already counted under the cap)
    n_pause_p: int = 0
    n_pause_d: int = 0
    n_evict: int = 0
    paused_s: float = 0.0
    _pause_t0: float | None = None
    recompute_s: float = 0.0
    rc_target: int = 0                  # tokens to recompute after an eviction (input + generated at eviction)


class Engine:
    def __init__(self, coeffs: dict, cap: int = 58, kv_total: int = 1702371, radix: bool = True, order=None, max_iters: int = 50_000_000,
                 policy=None, mixed: bool = False, recompute_mode: str = "on", view_fn=None):
        p, d = coeffs["prefill"], coeffs["decode"]
        self.b1, self.b2, self.c0 = p["b1_s_per_tok"], p["b2_s_per_tok2"], p["c0_s"]
        self.a0, self.a1, self.a2 = d["a0_s"], d["a1_s_per_req"], d["a2_s_per_tok"]
        self.cap, self.kv_total, self.radix = cap, kv_total, radix
        self.order = order                     # legacy: callable(list[Req], now) -> list[Req]
        self.policy = policy                   # ps_policy.Policy (sees views only) or None
        self.view_fn = view_fn                 # Req -> view (ps_policy.make_view / make_oracle_view)
        self.mixed = mixed
        self.recompute_mode = recompute_mode
        if not radix and policy is not None and getattr(policy, "evicts", False):
            raise ValueError("radix OFF + ignore_eos = full-reservation path: retraction is structurally impossible (capsep audit); no evict disposition")
        self.max_iters = max_iters
        self.stats = {"prefill_iters": 0, "decode_iters": 0, "retractions": 0, "no_token_blocks": 0, "cap_stops": 0, "idle_s": 0.0, "timeline": [],
                      "pause_p": 0, "pause_d": 0, "evict": 0, "recompute_iter_s": 0.0, "stalled_by_recompute_s": 0.0, "mixed_iters": 0}

    # ---- service times
    def F(self, x: float) -> float:
        return self.b1 * x + self.b2 * x * x

    def chunk_cost(self, o: int, c: int) -> float:
        return self.F(o + c) - self.F(o)

    def decode_cost(self, b: int, ctx: int) -> float:
        return self.a0 + self.a1 * b + self.a2 * ctx

    def recompute_cost(self, L: int) -> float:
        if self.recompute_mode == "on":
            return _interp(RC_LEN, RC_ON_S, L)
        if self.recompute_mode == "mid":
            return math.sqrt(_interp(RC_LEN, RC_ON_S, L) * _interp(RC_LEN, RC_OFF_S, L))
        raise ValueError("recompute_mode off uses F")

    # ---- accounting
    def _live(self, running, chunked, extra=()):
        live = sum(r.input_len + r.out for r in running)
        if chunked is not None:
            live += chunked.prefilled
        for r in extra:
            live += r.prefilled if r.state == "paused_p" else r.input_len + r.out
        return live

    def _held(self):
        return list(self.paused_p) + list(self.paused_d)

    # ---- admission (radix ON reservation path)
    def _target(self, r):
        """Prompt length this prefill must reach: input, or input + generated for an 'off'-mode recompute (audit r1 M5)."""
        return r.rc_target if (r.recompute and self.recompute_mode == "off") else r.input_len

    def _extend(self, r):
        if r.recompute and self.recompute_mode != "off":
            return RC_NEW_TOKENS
        return self._target(r) - r.prefilled

    def _form_prefill(self, waiting, running, chunked, ratio, now, blocked_in=False, hold_new=False):
        batch = []                                 # list of (req, offset, n_tokens, completes)
        rem_chunk, rem_input = CHUNK, MAX_PREFILL
        held = self._held() if self.policy is not None else []
        resv = running + [r for r in held if r.state == "paused_d"]
        rem_total = self.kv_total - self._live(running, chunked, held) - sum(min(r.max_new - r.out, CLIP) * ratio for r in resv)
        if self.mixed and running:
            rem_chunk -= len(running)
            rem_input -= len(running)
        new_chunked = None
        if chunked is not None:
            tgt = self._target(chunked)
            c = min(rem_chunk, tgt - chunked.prefilled) if self.mixed else min(CHUNK, tgt - chunked.prefilled)
            last = chunked.prefilled + c >= tgt
            batch.append((chunked, chunked.prefilled, c, last))
            rem_chunk -= c
            rem_input -= c
            rem_total -= c + (min(chunked.max_new, CLIP) + 1 if last else 0)
            new_chunked = None if last else chunked
            if not last:
                return batch, new_chunked, False         # the continuing chunk used the whole chunk budget
        blocked = False
        if blocked_in:
            return batch, new_chunked, True
        if hold_new:                                      # N6/Pd decode gate while a chunk continues: no new admission (audit r1 MINOR 1)
            return batch, new_chunked, False
        if self.policy is not None:
            cands = waiting + list(self.paused_p)
            queue = self.policy.order([self.view_fn(r, now) for r in cands], now)
            byid = {r.request_id: r for r in cands}
            queue = [byid[i] for i in queue]
        else:
            queue = waiting if self.order is None else self.order(waiting, now)
        n_new = 0
        n_slot_held = sum(1 for r in held)
        for r in queue:
            new_slot = not r.holds_slot
            if new_slot and (len(batch) if self.policy is None else n_new + (1 if chunked is not None and batch and batch[0][0] is chunked else 0)) >= self.cap - len(running) - n_slot_held:
                self.stats["cap_stops"] += 1
                break
            if rem_chunk <= 0:
                break
            extend = self._extend(r)
            if extend + min(r.max_new - r.out, CLIP) >= rem_total:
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
                rem_total -= extend + min(r.max_new, CLIP) + 1
                n_new += new_slot
            else:
                batch.append((r, r.prefilled, rem_chunk, False))
                new_chunked = r
                rem_total -= rem_chunk
                rem_chunk = 0
                n_new += new_slot
                break
        return batch, new_chunked, blocked

    # ---- policy actions (only with a policy)
    def _pause_prefill(self, r, t):
        r.state, r.holds_slot = "paused_p", True
        r.n_pause_p += 1
        r._pause_t0 = t
        self.paused_p.append(r)
        self.stats["pause_p"] += 1

    def _apply_decode_actions(self, running, waiting, t):
        if not running:
            return running
        cap_blocked = bool(waiting) and (len(running) + len(self.paused_p) + len(self.paused_d) + (1 if self.chunked is not None else 0)) >= self.cap
        acts = self.policy.decode_actions([self.view_fn(r, t) for r in running], [self.view_fn(r, t) for r in waiting], cap_blocked, t)
        if not acts:
            return running
        byid = {r.request_id: r for r in running}
        keep = []
        act = dict(acts)
        for r in running:
            a = act.get(r.request_id)
            if a == "pause":
                r.state = "paused_d"
                r.n_pause_d += 1
                r._pause_t0 = t
                self.paused_d.append(r)
                self.stats["pause_d"] += 1
            elif a == "evict":
                r.state, r.recompute, r.holds_slot = "waiting", True, False
                r.n_evict += 1
                r.prefilled = 0
                r.rc_target = r.input_len + r.out
                waiting.append(r)
                self.stats["evict"] += 1
            else:
                keep.append(r)
        del byid
        return keep

    def _resume(self, running, waiting, t):
        if self.paused_d:
            ids = set(self.policy.resume_decode([self.view_fn(r, t) for r in self.paused_d], [self.view_fn(r, t) for r in waiting], t))
            if ids:
                still = []
                for r in self.paused_d:
                    if r.request_id in ids:
                        r.state = "running"
                        r.paused_s += t - r._pause_t0
                        running.append(r)
                    else:
                        still.append(r)
                self.paused_d = still
        return running

    # ---- main loop
    def run(self, reqs: list) -> list:
        fut = sorted(reqs, key=lambda r: (r.send_s, r.request_id))
        fi, t, ratio = 0, 0.0, RATIO_INIT
        waiting, running, chunked, blocked = [], [], None, False
        self.paused_p, self.paused_d = [], []
        done = 0
        it = 0
        pol = self.policy
        while done < len(fut):
            it += 1
            if it > self.max_iters:
                raise RuntimeError("iteration limit")
            while fi < len(fut) and fut[fi].send_s <= t:
                fut[fi].state = "waiting"
                waiting.append(fut[fi])
                fi += 1
            gate_hold = False
            if pol is not None:
                self.chunked = chunked
                running = self._resume(running, waiting, t)
                if pol.preempts_prefill and chunked is not None and (waiting or self.paused_p) and pol.preempt_prefill(self.view_fn(chunked, t), [self.view_fn(r, t) for r in waiting + self.paused_p], t):
                    self._pause_prefill(chunked, t)
                    chunked = None
                if pol.acts_on_decode and waiting:
                    running = self._apply_decode_actions(running, waiting, t)
                gate = False
                if pol.gates and running and (waiting or self.paused_p or chunked is not None):
                    gate = pol.gate_prefill([self.view_fn(r, t) for r in running], t)
                    if gate and chunked is not None and pol.preempts_prefill:
                        self._pause_prefill(chunked, t)               # Pd: decode-urgent pause at the chunk boundary
                        chunked = None
                        self.stats["pause_p_for_decode"] = self.stats.get("pause_p_for_decode", 0) + 1
                gate_hold = gate and chunked is not None
                if gate and chunked is None:
                    self.stats["gated_iters"] = self.stats.get("gated_iters", 0) + 1
                    ctx = sum(r.input_len + r.out for r in running)
                    t += self.decode_cost(len(running), ctx)
                    self.stats["decode_iters"] += 1
                    ratio = max(RATIO_MIN, ratio - RATIO_DECAY)
                    keep = []
                    for r in running:
                        r.out += 1
                        r.tok_gpu.append(t)
                        if r.out >= r.output_len:
                            r.state, r.end_gpu_s = "done", t
                            done += 1
                            blocked = False
                        else:
                            keep.append(r)
                    running = keep
                    continue
            batch = []
            have_cand = waiting or (pol is not None and self.paused_p)
            if chunked is not None or (have_cand and not blocked):
                batch, new_chunked, blk = self._form_prefill(waiting, running, chunked, ratio, t, blocked, hold_new=(pol is not None and gate_hold))
                if blk and not batch:
                    blocked = True
            if batch:
                dt, rc_dt = 0.0, 0.0
                for r, o, c, last in batch:
                    cost = self.recompute_cost(r.rc_target) if (r.recompute and self.recompute_mode != "off") else self.chunk_cost(o, c)
                    dt += cost
                    if r.recompute:
                        rc_dt += cost
                        r.recompute_s += cost                     # what is actually charged (audit r1 M5)
                mixed_run = self.mixed and running
                if mixed_run:
                    dt += self.a1 * len(running) + self.a2 * sum(r.input_len + r.out for r in running)
                    self.stats["mixed_iters"] += 1
                for bi, (r, o, c, last) in enumerate(batch):
                    if r.entry_s is None:
                        r.entry_s = t
                    if r in waiting:
                        waiting.remove(r)
                    if r.state == "paused_p":
                        self.paused_p.remove(r)
                        dwell = t - r._pause_t0
                        r.paused_s += dwell
                        r.holds_slot = False
                        kind = "pause_parked" if dwell > 0 else ("pause_trivial" if bi == 0 else "pause_yield")   # audit r1 M2
                        self.stats[kind] = self.stats.get(kind, 0) + 1
                    r.prefilled = (o + c) if not (r.recompute and self.recompute_mode != "off") else r.input_len
                    r.n_chunks += 1
                    r.state = "prefilling"
                if rc_dt:
                    self.stats["recompute_iter_s"] += rc_dt
                    self.stats["stalled_by_recompute_s"] += rc_dt * (len(running) + len(waiting))
                t += dt
                self.stats["prefill_iters"] += 1
                if mixed_run:
                    keep = []
                    for r in running:
                        r.out += 1
                        r.tok_gpu.append(t)
                        if r.out >= r.output_len:
                            r.state, r.end_gpu_s = "done", t
                            done += 1
                            blocked = False
                        else:
                            keep.append(r)
                    running = keep
                for r, o, c, last in batch:
                    if last:
                        if r.recompute:
                            r.recompute = False
                            r.prefilled = r.input_len
                        if r.first_gpu_s is None:
                            r.first_gpu_s = t
                        r.tok_gpu.append(t)
                        r.out += 1
                        if r.out >= r.output_len:
                            r.state, r.end_gpu_s = "done", t
                            done += 1
                            blocked = False
                        else:
                            r.state = "running"
                            running.append(r)
                chunked = new_chunked
                if blk:
                    blocked = True
                continue
            if running:
                live = self._live(running, chunked, self._held() if pol is not None else ())
                if self.kv_total - live < len(running):           # check_decode_mem
                    self.stats["retractions"] += 1
                ctx = sum(r.input_len + r.out for r in running)
                t += self.decode_cost(len(running), ctx)
                self.stats["decode_iters"] += 1
                ratio = max(RATIO_MIN, ratio - RATIO_DECAY)
                keep = []
                for r in running:
                    r.out += 1
                    r.tok_gpu.append(t)
                    if r.out >= r.output_len:
                        r.state, r.end_gpu_s = "done", t
                        done += 1
                        blocked = False
                    else:
                        keep.append(r)
                running = keep
                continue
            # nothing runnable this iteration
            if pol is not None and self.paused_d and not running:
                # paused decodes keep their slots: with nothing running they must resume, waiting or not (audit r1 M4)
                for r in self.paused_d:
                    r.state = "running"
                    r.paused_s += t - r._pause_t0
                    running.append(r)
                self.paused_d = []
                self.stats["forced_resume"] = self.stats.get("forced_resume", 0) + 1
                continue
            if pol is not None and (self.paused_d or self.paused_p) and not waiting:
                # only paused work left: resume everything (a policy may not starve paused requests forever)
                for r in self.paused_d:
                    r.state = "running"
                    r.paused_s += t - r._pause_t0
                    running.append(r)
                self.paused_d = []
                if self.paused_p:
                    r = self.paused_p.pop(0)
                    r.state, r.holds_slot = "waiting", False
                    r.paused_s += t - r._pause_t0
                    waiting.append(r)
                continue
            if pol is not None and self.paused_d and blocked:
                for r in self.paused_d:
                    r.state = "running"
                    r.paused_s += t - r._pause_t0
                    running.append(r)
                self.paused_d = []
                continue
            if fi < len(fut):
                nt = max(t, fut[fi].send_s)
                self.stats["idle_s"] += nt - t
                t = nt
                ratio = RATIO_INIT
                blocked = False
            else:
                raise RuntimeError(f"deadlock: waiting {len(waiting)} chunked {chunked is not None} blocked {blocked}")
        return fut

    def outcomes(self, reqs: list, censor_at: float | None = None) -> list:
        """Outcome dicts compatible with ps_metrics (token times shifted by c0 = latency outside the GPU loop)."""
        out = []
        for r in reqs:
            tok = [x + self.c0 for x in r.tok_gpu]
            q = {"request_id": r.request_id, "input_len": r.input_len, "send_s": r.send_s, "first_s": tok[0] if tok else None,
                 "end_s": tok[-1] if tok else None, "tok_t": tok, "entry_s": r.entry_s, "n_chunks": r.n_chunks,
                 "n_pause_p": r.n_pause_p, "n_pause_d": r.n_pause_d, "n_evict": r.n_evict, "paused_s": r.paused_s, "recompute_s": r.recompute_s}
            if censor_at is not None and q["first_s"] is not None and q["first_s"] > censor_at:
                q["first_s"] = None
                q["end_s"] = censor_at
                q["tok_t"] = [x for x in tok if x <= censor_at]
            out.append(q)
        return out


def from_measured(reqs: list) -> list:
    """Engine requests from loaded measured records (arrival = actual send instant, lengths as sent)."""
    return [Req(request_id=q["request_id"], send_s=q["send_s"], input_len=q["input_len"], output_len=q["output_len"], max_new=q["output_len"]) for q in reqs]
