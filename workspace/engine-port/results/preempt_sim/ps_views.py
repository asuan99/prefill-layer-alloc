#!/usr/bin/env python3
"""What a scheduling policy is allowed to see.  CPU 재분석·미감사·인용 불가.

The output length of a request is unknown in real serving, so RequestView has NO output-length field (by construction, checked by a test).  The policy-visible
max_tokens is a global constant (user choice 2026-12-14: 2000 = trace-wide maximum output), never the value the client actually sent (in Job 3 that value
equals the true output length because of ignore_eos).  OracleView adds output_len and is used only by the oracle (upper-bound) arm.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestView:
    request_id: str
    arrival_s: float          # when the scheduler could first see it (send instant)
    input_len: int
    prefilled: int            # prompt tokens already computed (chunk progress)
    generated: int            # output tokens produced so far
    max_tokens: int           # policy-visible cap (constant), NOT the true output length
    state: str                # "waiting" | "prefilling" | "running" | "paused" | "evicted"
    ttft_deadline_s: float | None = None   # absolute (cell clock), set by the SLO layer
    first_token_s: float | None = None


@dataclass(frozen=True)
class OracleView(RequestView):
    output_len: int = 0


VIEW_FIELDS = tuple(RequestView.__dataclass_fields__)
assert "output_len" not in VIEW_FIELDS


# ---- factories (engine-facing; the policy module never sees the engine Req)
def make_view_factory(max_tokens: int, c0: float, oracle: bool = False):
    """Return fn(req, now) -> RequestView (or OracleView when oracle=True).  Only here is the engine Req read."""
    def fn(r, now):
        kw = dict(request_id=r.request_id, arrival_s=r.send_s, input_len=r.input_len, prefilled=r.prefilled, generated=r.out, max_tokens=max_tokens,
                  state=r.state, ttft_deadline_s=r.deadline_s, first_token_s=(None if r.first_gpu_s is None else r.first_gpu_s + c0))
        if oracle:
            return OracleView(output_len=r.output_len, **kw)
        return RequestView(**kw)
    return fn
