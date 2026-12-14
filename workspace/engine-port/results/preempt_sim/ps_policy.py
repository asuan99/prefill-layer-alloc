#!/usr/bin/env python3
"""Scheduling policies (PREREG rev0 sec 3).  CPU 재분석·미감사·인용 불가.

Policies see ONLY ps_views.RequestView (no output length).  Only class Oracle reads OracleView.output_len (upper-bound arm, never judged).
This module must not import the engine (ps_engine) or the loader; a test checks that by AST.

Interface (called by ps_engine.Engine):
  order(views, now) -> list of request_id         admission order of waiting + paused-prefill candidates
  preempt_prefill(chunked_view, cand_views, now) -> bool      pause the in-progress chunked request at this chunk boundary
  decode_actions(running_views, waiting_views, cap_blocked, now) -> list of (request_id, "pause" | "evict")
  resume_decode(paused_views, waiting_views, now) -> list of request_id
Flags: mixed (enable_mixed_chunk behaviour), preempts_prefill, acts_on_decode, evicts.

Slack (sec 3.2), shared by every slack arm:
  waiting / prefilling request:  slack = D - now - P_hat, P_hat = F(input) - F(prefilled) (service model coefficients; input length only)
  decoding request with g tokens: slack = first + g * TPOT - now   (time left until its next cumulative token deadline)
"""
from __future__ import annotations

import math

from ps_views import OracleView, RequestView  # noqa: F401  (OracleView only for type clarity in Oracle)

INF = float("inf")


class Policy:
    name = "base"
    mixed = False
    preempts_prefill = False
    acts_on_decode = False
    evicts = False
    gates = False
    c0 = 0.0          # latency outside the GPU loop (service model); delivered token = GPU time + c0 (audit r1 MINOR 2)
    qkey = "slack"    # queue key of slack-family arms: "slack" | "sjf" (audit r1 M1)

    def __init__(self, b1: float, b2: float, tpot: float, mixed: bool = False):
        self.b1, self.b2, self.tpot = b1, b2, tpot
        self.mixed = mixed

    # service-model prefill estimate from the input length only
    def F(self, x: float) -> float:
        return self.b1 * x + self.b2 * x * x

    def p_hat(self, v: RequestView) -> float:
        return self.F(v.input_len) - self.F(v.prefilled)

    def slack(self, v: RequestView, now: float) -> float:
        # a request that already has its first token (running, paused, or evicted and waiting to be recomputed) is judged by its next cumulative
        # token deadline (audit r1 M3: an evicted request must not fall back to its long-passed TTFT deadline)
        if v.first_token_s is not None:
            return v.first_token_s + v.generated * self.tpot - now - self.c0
        d = v.ttft_deadline_s if v.ttft_deadline_s is not None else INF
        return d - now - self.p_hat(v) - self.c0

    def order(self, views, now):
        return [v.request_id for v in sorted(views, key=lambda v: (v.arrival_s, v.request_id))]

    def preempt_prefill(self, chunked, cands, now):
        return False

    def decode_actions(self, running, waiting, cap_blocked, now):
        return []

    def resume_decode(self, paused, waiting, now):
        return [v.request_id for v in paused]

    def gate_prefill(self, running, now):
        """True = run a decode step instead of admitting new prefill work this iteration."""
        return False


class FCFS(Policy):
    name = "F0"


class SJF(Policy):
    name = "N1"

    def order(self, views, now):
        return [v.request_id for v in sorted(views, key=lambda v: (v.input_len - v.prefilled, v.arrival_s, v.request_id))]


class EDF(Policy):
    name = "N2"

    def order(self, views, now):
        return [v.request_id for v in sorted(views, key=lambda v: (v.ttft_deadline_s if v.ttft_deadline_s is not None else INF, v.arrival_s, v.request_id))]


class SlackSort(Policy):
    """N3 (and the queue order of every preemptive slack arm).  Requests whose slack is below -tau are given up on: moved behind the others (arrival order).
    qkey "sjf": the live part is ordered by remaining prompt length instead of slack (N1 with the give-up rule, audit r1 M1)."""
    name = "N3"

    def __init__(self, b1, b2, tpot, mixed=False, tau=INF):
        super().__init__(b1, b2, tpot, mixed)
        self.tau = tau

    def order(self, views, now):
        live, late = [], []
        for v in views:
            s = self.slack(v, now)
            (late if s < -self.tau else live).append((s, v))
        if self.qkey == "sjf":
            live.sort(key=lambda x: (x[1].input_len - x[1].prefilled, x[1].arrival_s, x[1].request_id))
        else:
            live.sort(key=lambda x: (x[0], x[1].arrival_s, x[1].request_id))
        late.sort(key=lambda x: (x[1].arrival_s, x[1].request_id))
        return [v.request_id for _, v in live + late]


class PausePrefill(SlackSort):
    """Pb: pause the in-progress chunked prefill at a chunk boundary when the most urgent candidate j has slack < theta_p and the chunked request i can
    afford to wait for j's prefill: slack_i > P_hat_j (slack_i is already net of i's own remaining prefill; rev1 draft subtracted P_hat_i twice, audit r1
    MINOR 3)."""
    name = "Pb"
    preempts_prefill = True

    def __init__(self, b1, b2, tpot, mixed=False, tau=INF, theta_p=1.0):
        super().__init__(b1, b2, tpot, mixed, tau)
        self.theta_p = theta_p

    def _urgent(self, cands, now, exclude=None):
        best = None
        for v in cands:
            if v.request_id == exclude or v.first_token_s is not None:
                continue                                  # only requests still waiting for their FIRST token trigger a preemption (an evicted request
                                                          # re-enters by queue order; counting it as urgent made evictions ping-pong -- audit r1 M3)
            s = self.slack(v, now)
            if s < -self.tau:
                continue                                  # given up: not worth preempting for
            if best is None or s < best[0]:
                best = (s, v)
        return best

    def preempt_prefill(self, chunked, cands, now):
        u = self._urgent(cands, now, exclude=chunked.request_id)
        if u is None:
            return False
        s_j, j = u
        if s_j >= self.theta_p:
            return False
        return self.slack(chunked, now) > self.p_hat(j)


class DecodeSacrifice(PausePrefill):
    """Pc: Pb + when admission is blocked by the request cap and an urgent waiting request exists, the running decode request with the largest slack
    (>= theta_d) is paused (keeps slot + KV) or evicted (releases slot + KV, recomputed on re-admission).  One victim per iteration.
    Paused decodes resume when their slack falls below one TPOT or nothing is waiting."""
    name = "Pc"
    acts_on_decode = True

    def __init__(self, b1, b2, tpot, mixed=False, tau=INF, theta_p=1.0, theta_d=5.0, disp="evict"):
        super().__init__(b1, b2, tpot, mixed, tau, theta_p)
        self.theta_d, self.disp = theta_d, disp
        self.evicts = disp == "evict"

    def decode_actions(self, running, waiting, cap_blocked, now):
        if not cap_blocked or not running:
            return []
        u = self._urgent(waiting, now)
        if u is None or u[0] >= self.theta_p:
            return []
        s, v = max(((self.slack(r, now), r) for r in running), key=lambda x: (x[0], x[1].request_id))
        return [(v.request_id, self.disp)] if s >= self.theta_d else []

    def resume_decode(self, paused, waiting, now):
        if not waiting:
            return [v.request_id for v in paused]
        return [v.request_id for v in paused if self.slack(v, now) < self.tpot]


class Oracle(PausePrefill):
    """Reference arm, NOT an upper bound (audit r1 MINOR 4; never judged): shortest remaining total work first, using the true output length; Pb-style pause when the urgent candidate's
    remaining total work is smaller than the chunked request's remaining prefill.  step_s = idle decode step (service model)."""
    name = "O"

    def __init__(self, b1, b2, tpot, mixed=False, step_s=0.0138):
        super().__init__(b1, b2, tpot, mixed, INF, INF)
        self.step_s = step_s

    def work(self, v: OracleView) -> float:
        return self.p_hat(v) + (v.output_len - v.generated) * self.step_s

    def order(self, views, now):
        return [v.request_id for v in sorted(views, key=lambda v: (self.work(v), v.arrival_s, v.request_id))]

    def preempt_prefill(self, chunked, cands, now):
        others = [v for v in cands if v.request_id != chunked.request_id]
        if not others:
            return False
        j = min(others, key=self.work)
        return self.work(j) < self.p_hat(chunked) and math.isfinite(self.work(j))


class DecodeGate(SlackSort):
    """N6 (non-preemptive): do not admit NEW prefill work while some running decode request has slack < theta_g (its next cumulative token deadline is
    near); a chunked prefill already in progress is continued (not interrupted).  Queue order = slack sort."""
    name = "N6"
    gates = True

    def __init__(self, b1, b2, tpot, mixed=False, tau=INF, theta_g=0.1):
        super().__init__(b1, b2, tpot, mixed, tau)
        self.theta_g = theta_g

    def gate_prefill(self, running, now):
        return _decode_urgent(self, running, now)


class DecodePreempt(PausePrefill):
    """Pd (preemptive): N6 gate + the in-progress chunked prefill is paused at the chunk boundary when a running decode request's slack < theta_g;
    also the Pb rule (pause for an urgent waiting request) with theta_p."""
    name = "Pd"
    gates = True

    def __init__(self, b1, b2, tpot, mixed=False, tau=INF, theta_p=1.0, theta_g=0.1):
        super().__init__(b1, b2, tpot, mixed, tau, theta_p)
        self.theta_g = theta_g

    def gate_prefill(self, running, now):
        return _decode_urgent(self, running, now)


def _decode_urgent(pol, running, now):
    """Some running request that has not yet missed a cumulative token deadline has 0 <= slack < theta_g.  A request seen with slack < 0 has missed one
    (the metric is all-tokens) and is remembered as lost -- observable history, not the output length."""
    lost = pol.__dict__.setdefault("_lost", set())
    hit = False
    for v in running:
        sl = pol.slack(v, now)
        if sl < 0:
            lost.add(v.request_id)
        elif sl < pol.theta_g and v.request_id not in lost:
            hit = True
    return hit


ARMS = {"F0": FCFS, "N1": SJF, "N2": EDF, "N3": SlackSort, "N4": FCFS, "N5": SlackSort, "N6": DecodeGate, "Pb": PausePrefill, "Pc": DecodeSacrifice, "Pd": DecodePreempt, "O": Oracle}
MIXED_DEFAULT = {"N4": True, "N5": True}
