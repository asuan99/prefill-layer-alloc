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


@dataclass
class Req:
    request_id: str
    send_s: float
    input_len: int
    output_len: int            # engine-side only (max_new_tokens actually sent)
    max_new: int               # what the server reserves against (= output_len in Job 3)
    prefilled: int = 0
    out: int = 0
    state: str = "future"      # future | waiting | prefilling | running | done
    first_gpu_s: float | None = None
    tok_gpu: list = field(default_factory=list)
    end_gpu_s: float | None = None
    entry_s: float | None = None
    n_chunks: int = 0


class Engine:
    def __init__(self, coeffs: dict, cap: int = 58, kv_total: int = 1702371, radix: bool = True, order=None, max_iters: int = 50_000_000):
        p, d = coeffs["prefill"], coeffs["decode"]
        self.b1, self.b2, self.c0 = p["b1_s_per_tok"], p["b2_s_per_tok2"], p["c0_s"]
        self.a0, self.a1, self.a2 = d["a0_s"], d["a1_s_per_req"], d["a2_s_per_tok"]
        self.cap, self.kv_total, self.radix = cap, kv_total, radix
        self.order = order                     # None = fcfs; else callable(list[Req], now) -> list[Req] (the policy layer wraps views)
        self.max_iters = max_iters
        self.stats = {"prefill_iters": 0, "decode_iters": 0, "retractions": 0, "no_token_blocks": 0, "cap_stops": 0, "idle_s": 0.0, "timeline": []}

    # ---- service times
    def F(self, x: float) -> float:
        return self.b1 * x + self.b2 * x * x

    def chunk_cost(self, o: int, c: int) -> float:
        return self.F(o + c) - self.F(o)

    def decode_cost(self, b: int, ctx: int) -> float:
        return self.a0 + self.a1 * b + self.a2 * ctx

    # ---- admission (radix ON reservation path)
    def _live(self, running, chunked):
        live = sum(r.input_len + r.out for r in running)
        if chunked is not None:
            live += chunked.prefilled
        return live

    def _form_prefill(self, waiting, running, chunked, ratio, now, blocked_in=False):
        batch = []                                 # list of (req, offset, n_tokens, completes)
        rem_chunk, rem_input = CHUNK, MAX_PREFILL
        rem_total = self.kv_total - self._live(running, chunked) - sum(min(r.max_new - r.out, CLIP) * ratio for r in running)
        new_chunked = None
        if chunked is not None:
            c = min(CHUNK, chunked.input_len - chunked.prefilled)
            last = chunked.prefilled + c >= chunked.input_len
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
        queue = waiting if self.order is None else self.order(waiting, now)
        for r in queue:
            if len(batch) >= self.cap - len(running):
                self.stats["cap_stops"] += 1
                break
            if rem_chunk <= 0:
                break
            extend = r.input_len - r.prefilled
            if extend + min(r.max_new - r.out, CLIP) >= rem_total:
                self.stats["no_token_blocks"] += 1
                blocked = True
                break
            if batch and extend >= rem_input and extend <= rem_chunk:
                break
            if extend <= rem_chunk:
                batch.append((r, r.prefilled, extend, True))
                rem_chunk -= extend
                rem_input -= extend
                rem_total -= extend + min(r.max_new, CLIP) + 1
            else:
                batch.append((r, r.prefilled, rem_chunk, False))
                new_chunked = r
                rem_total -= rem_chunk
                rem_chunk = 0
                break
        return batch, new_chunked, blocked

    # ---- main loop
    def run(self, reqs: list) -> list:
        fut = sorted(reqs, key=lambda r: (r.send_s, r.request_id))
        fi, t, ratio = 0, 0.0, RATIO_INIT
        waiting, running, chunked, blocked = [], [], None, False
        done = 0
        it = 0
        while done < len(fut):
            it += 1
            if it > self.max_iters:
                raise RuntimeError("iteration limit")
            while fi < len(fut) and fut[fi].send_s <= t:
                fut[fi].state = "waiting"
                waiting.append(fut[fi])
                fi += 1
            batch = []
            if chunked is not None or (waiting and not blocked):
                batch, new_chunked, blk = self._form_prefill(waiting, running, chunked, ratio, t, blocked)
                if blk and not batch:
                    blocked = True
            if batch:
                dt = sum(self.chunk_cost(o, c) for _, o, c, _ in batch)
                for r, o, c, last in batch:
                    if r.entry_s is None:
                        r.entry_s = t
                    if r in waiting:
                        waiting.remove(r)
                    r.prefilled = o + c
                    r.n_chunks += 1
                    r.state = "prefilling"
                t += dt
                self.stats["prefill_iters"] += 1
                for r, o, c, last in batch:
                    if last:
                        r.first_gpu_s = t
                        r.tok_gpu.append(t)
                        r.out = 1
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
                live = self._live(running, chunked)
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
            # idle: nothing runnable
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
                 "end_s": tok[-1] if tok else None, "tok_t": tok, "entry_s": r.entry_s, "n_chunks": r.n_chunks}
            if censor_at is not None and q["first_s"] is not None and q["first_s"] > censor_at:
                q["first_s"] = None
                q["end_s"] = censor_at
                q["tok_t"] = [x for x in tok if x <= censor_at]
            out.append(q)
        return out


def from_measured(reqs: list) -> list:
    """Engine requests from loaded measured records (arrival = actual send instant, lengths as sent)."""
    return [Req(request_id=q["request_id"], send_s=q["send_s"], input_len=q["input_len"], output_len=q["output_len"], max_new=q["output_len"]) for q in reqs]
