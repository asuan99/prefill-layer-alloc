#!/usr/bin/env python3
"""Policies modelled on published rules, for PREREG_SLO (approximations from the paper text, not reproductions).  CPU 재분석·미감사·인용 불가.

Like ps_policy.py, this module sees only RequestView (no output length) and must not import the engine or the loader.
  BulletForm    2504.19516 sec 3.3.2: shortest predicted prefill first, unless that order makes a waiting request miss a threshold it would meet in arrival order.
  MuxWiseForm   2504.14489 sec 3.4.2: a waiting request preempts the in-progress prefill when waiting for it would miss the threshold and the victim still
                meets its own; one paused request at a time; the preempting request is never preempted.
  MuxWiseLateLast, MuxWiseShort   MuxWiseForm with a stronger waiting-queue order; the paper does not state the order (audit r1 M1).
  MuxWiseQueue  MuxWiseForm's pause rule with the queue order of the slack arms (descriptive, not a prior-work arm).
Premix (2612.17776) is not implemented: see PREREG_SLO sec 4.3.
"""
from __future__ import annotations

import ps_policy as P


def _arrival(views):
    return sorted(views, key=lambda v: (v.arrival_s, v.request_id))


class BulletForm(P.Policy):
    name = "B"

    def meets(self, order, now):
        """ids predicted to get their first token within the threshold when served one after another in this order."""
        t, ok = now, set()
        for v in order:
            t += self.p_hat(v)
            if t + self.c0 <= v.ttft_deadline_s:
                ok.add(v.request_id)
        return ok

    def order(self, views, now):
        fifo = _arrival(views)
        short = sorted(views, key=lambda v: (self.p_hat(v), v.arrival_s, v.request_id))
        use = short if self.meets(fifo, now) <= self.meets(short, now) else fifo
        return [v.request_id for v in use]


class _MuxPause:
    """Pause rule shared by the two MuxWise-style arms.  `checks` counts boundaries where some waiting request would miss by waiting; `holds` those that paused."""
    preempts_prefill = True

    def _init_pause(self):
        self.preemptor, self.victim = None, None
        self.checks, self.holds = {}, {}

    def _queue(self, views, now):
        raise NotImplementedError

    def preempt_prefill(self, chunked, cands, now):
        if any(v.state == "paused_p" for v in cands) or chunked.request_id == self.preemptor:
            return False                                              # one paused request at a time; no preemption of the preempting request
        rest = self.p_hat(chunked)
        hit = [v for v in self._queue([v for v in cands if v.first_token_s is None], now) if 0 <= self.slack(v, now) < rest]
        if not hit:
            return False
        self.checks[chunked.request_id] = self.checks.get(chunked.request_id, 0) + 1
        for j in hit:
            if self.slack(chunked, now) > self.p_hat(j):
                self.preemptor, self.victim = j.request_id, chunked.request_id
                self.holds[chunked.request_id] = self.holds.get(chunked.request_id, 0) + 1
                return True
        return False


class MuxWiseForm(_MuxPause, P.Policy):
    name = "X"

    def __init__(self, b1, b2, tpot, mixed=False):
        P.Policy.__init__(self, b1, b2, tpot, mixed)
        self._init_pause()

    def _queue(self, views, now):
        return _arrival(views)

    def order(self, views, now):
        ids = [v.request_id for v in self._queue(views, now)]
        head = [i for i in (self.preemptor, self.victim) if i in ids and (i != self.victim or any(v.request_id == i and v.state == "paused_p" for v in views))]
        return head + [i for i in ids if i not in head]


class MuxWiseLateLast(MuxWiseForm):
    """Arrival order, but requests that can no longer meet their threshold go behind the others."""
    name = "XT"

    def _queue(self, views, now):
        return sorted(views, key=lambda v: (self.slack(v, now) < 0, v.arrival_s, v.request_id))


class MuxWiseShort(MuxWiseForm):
    """Shortest remaining predicted prefill first."""
    name = "XS"

    def _queue(self, views, now):
        return sorted(views, key=lambda v: (self.p_hat(v), v.arrival_s, v.request_id))


class MuxWiseQueue(_MuxPause, P.SlackSort):
    name = "XQ"

    def __init__(self, b1, b2, tpot, mixed=False, tau=P.INF):
        P.SlackSort.__init__(self, b1, b2, tpot, mixed, tau)
        self._init_pause()

    def _queue(self, views, now):
        by = {v.request_id: v for v in views}
        return [by[i] for i in P.SlackSort.order(self, views, now)]

    def order(self, views, now):
        ids = P.SlackSort.order(self, views, now)
        return [i for i in ids if i == self.preemptor] + [i for i in ids if i != self.preemptor]
