"""Pb-type chunk-boundary prefill preemption + N6 decode gate for the SGLang v0.5.10 scheduler.

OPT-IN, TWO LEVELS (2026-12-14, engine-porter; user decision DECISION_2026-12-14_engine_start.md item 2)
  build    sync_engine_tree.sh installs this file and applies src/patches/preempt_pb_scheduler.patch ONLY when
           PDMUX_PREEMPT_ENGINE=1.  Unset/0 = the pre-existing tree, ENGINE_DIGEST unchanged.
  runtime  on a patched tree nothing changes unless PDMUX_PREEMPT_PB=1 and/or PDMUX_PREEMPT_GATE=1 is set in the
           server env: maybe_create_preempt_controller returns None and every scheduler hook is one `is None` test.
           Both arms of a Pb-vs-N6 comparison therefore run on the SAME engine bytes; only env differs.

WHAT IT DOES (semantics copied from results/preempt_sim/ps_policy.py; sealed replay simulator, CPU only):
  slack     waiting / prefilling request without a first token:  D - now - P_hat - c0,
            D = arrival + T, T = max(t_min, k * floor(input_len)) or the per-request override,
            P_hat = F(input_len) - F(prefilled), F(x) = b1 x + b2 x^2.
            request with g >= 1 output tokens:  first_token_time + g * tpot - now.
  order     (any mode on) waiting queue sorted by slack; requests with slack < -tau are "given up" and go behind
            the others in arrival order (SlackSort).
  Pb        (PDMUX_PREEMPT_PB=1) at a chunk boundary, the in-progress chunked request i is PARKED when the most
            urgent first-token-pending waiting request j (slack >= -tau) has slack_j < theta_p and
            slack_i > P_hat_j.  The parked request keeps req_pool_idx, mamba_pool_idx, its KV and its radix lock
            (state = exactly what the engine holds for a chunked request between two iterations), keeps its seat
            under the request cap, and re-enters admission at its slack position.  If chunk budget remains after
            the urgent request(s) it continues IN THE SAME ITERATION ("yield").  At most PDMUX_PREEMPT_MAX_PARKED
            (only 0 or 1 supported) requests are parked.
  N6        (PDMUX_PREEMPT_GATE=1) no NEW prefill work is admitted while some running request that has not yet
            missed a cumulative token deadline has 0 <= slack < theta_g; an in-progress chunk continues alone.
            Both flags = Pd (the gate also parks the in-progress chunk, if a parking seat is free).

ENGINE-SAFETY DEVIATIONS FROM THE SIMULATOR (each one only adds progress; listed in the design note):
  D1  a park is refused when it cannot help: running_batch.batch_is_full, or fewer than 2 free request seats
      (the parked request keeps one, the urgent one needs one).
  D2  if admission ends with an empty batch while a request is parked and no gate holds, the parked request is
      resumed at position 0 as the forced continuation (as the engine does with any chunked request).  Without
      this an urgent request that is KV-blocked BY the parked request's own KV would deadlock the server; the
      simulator instead stays "blocked" until a running request finishes.
  D3  arrival = the scheduler's receive time (Req.time_stats.scheduler_recv_time), not the client send time.
  D4  while a request is parked, its remaining need (unprefilled prompt + min(max_new - out, 4096)) is RESERVED in the
      PrefillAdder's rem_total, so requests admitted ahead of it cannot take the KV its later chunks need.  The engine
      continues a chunked request without a reservation check (add_chunked_req), which is safe in the stock loop only
      because nothing else is admitted while a chunk is in flight; parking breaks that, so the reservation restores it
      (a CPU stress test without it over-commits KV).  The simulator reserves nothing for a paused prefill.
  D5  the forced resume of D2 takes min(chunk budget, rem_total) like any resume; only when that is <= 0 AND no request
      is running (so no decode step can free KV and an empty step would trip the idle leak check) does it fall back to
      the engine's own forced continuation (add_chunked_req with the chunk budget).

COST-FORMULA OUTPUT PROTECTION (2026-12-18, engine-porter; DESIGN_costgate_engine_2026-12-18.html rev1, audit r1 B-1..B-5)
  PDMUX_PREEMPT_COST=1      theta_g (and, with PB, theta_p) computed per iteration from the service-time formulas of the
                            sealed rule COST_RULE_RULES_2026-12-17.html sec 2 (results/preempt_sim/cost_rule_sim.py:41-85),
                            margin m = config cost_margin (not settable by env):
                              s   = a0 + a1 b + a2 ctx            (running requests: b, ctx = sum(input + output))
                              B   = uninterruptible prefill time   (cost_block)
                              theta_g = m (B + s + a1 joins + a2 jctx)
                              theta_p = m (B_i + W), W = s max(0, B_j + s - min decode slack) / (tpot - s)
                            Arms: FN = GATE + COST, FP1 = PB + GATE + COST (PB + COST without GATE is refused: no simulator twin).
  PDMUX_PREEMPT_COST_LOG=1  the same values computed and LOGGED for the decisions the arm itself takes with a constant theta
                            (gate if GATE, pause if PB and MAX_PARKED >= 1); decisions keep the constant theta.  An arm with
                            neither (N3) gets counters only.  Exclusive with COST.
  PDMUX_PREEMPT_ITER_SYNC=1 measurement only: GPU synchronize at hook 1, then an iter_sync record (changes timing).
  All three need PB or GATE (refused otherwise).  Unset = this module behaves byte-for-byte as before (no new counter,
  echo key, event or event key).  The formula functions are pure and read no output length (sampling_params).

UNSUPPORTED (fail fast on the first prefill formation): tp/dp/pp > 1 (decisions read a local clock), overlap
schedule, mixed chunk, dynamic chunking, speculative decoding, hierarchical cache, LoRA, priority scheduling,
dLLM, HiSparse, PD disaggregation, --enable-pdmux, schedule policy other than fcfs, mamba extra_buffer,
SGLANG_TEST_RETRACT.

Nothing here is a performance claim.  The GPU correctness gate (design note) has NOT been run.
"""
from __future__ import annotations

import bisect
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

INF = float("inf")
CLIP_MAX_NEW_TOKENS = 4096   # schedule_policy.CLIP_MAX_NEW_TOKENS default (SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION)

ENV_PB = "PDMUX_PREEMPT_PB"
ENV_GATE = "PDMUX_PREEMPT_GATE"
ENV_THETA_P = "PDMUX_PREEMPT_THETA_P"
ENV_TAU = "PDMUX_PREEMPT_TAU"
ENV_MAX_PARKED = "PDMUX_PREEMPT_MAX_PARKED"
ENV_THETA_G = "PDMUX_PREEMPT_THETA_G"
ENV_CONFIG = "PDMUX_PREEMPT_CONFIG"
ENV_LOG = "PDMUX_PREEMPT_LOG"
ENV_COST = "PDMUX_PREEMPT_COST"
ENV_COST_LOG = "PDMUX_PREEMPT_COST_LOG"
ENV_ITER_SYNC = "PDMUX_PREEMPT_ITER_SYNC"
COST_COUNTERS = ("cost_evals", "cost_events", "cost_quiet", "cost_eligible", "cost_pb_evals", "cost_gate_differs",
                 "cost_park_differs", "lost_events", "iter_sync_events", "iter_comp_events", "cost_host_s")
SLO_OVERRIDE_KEY = "pdmux_ttft_slo_s"   # sampling_params.custom_params[...] = relative TTFT SLO in seconds

RESUME_TRIVIAL, RESUME_YIELD, RESUME_PARKED = "trivial", "yield", "parked"


# ------------------------------------------------------------------ configuration
def _flag(env: Dict[str, str], name: str) -> bool:
    v = env.get(name, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{name} must be 0, 1 or unset (got {v!r})")


def _float(env: Dict[str, str], name: str, default: float) -> float:
    v = env.get(name, "").strip()
    if v == "":
        return default
    if v.lower() in ("inf", "+inf", "infinity"):
        return INF
    x = float(v)
    if math.isnan(x):
        raise ValueError(f"{name} is NaN")
    return x


class Floor:
    """No-load TTFT floor(L): piecewise linear through the points, linear extrapolation outside, clamped >= 0 below
    (same rule as results/preempt_sim/ps_metrics.Floor)."""

    def __init__(self, points: Sequence[Tuple[float, float]]):
        pts = sorted((float(a), float(b)) for a, b in points)
        if len(pts) < 2:
            raise ValueError("floor needs >= 2 points")
        self.L = [p[0] for p in pts]
        self.T = [p[1] for p in pts]

    def __call__(self, L: float) -> float:
        xs, ys = self.L, self.T
        if L <= xs[0]:
            a = (ys[1] - ys[0]) / (xs[1] - xs[0])
            return max(0.0, ys[0] + a * (L - xs[0]))
        if L >= xs[-1]:
            a = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            return ys[-1] + a * (L - xs[-1])
        i = bisect.bisect_right(xs, L) - 1
        f = (L - xs[i]) / (xs[i + 1] - xs[i])
        return ys[i] + f * (ys[i + 1] - ys[i])


@dataclass
class PreemptConfig:
    pb: bool
    gate: bool
    theta_p: float
    tau: float
    max_parked: int
    theta_g: float
    b1: float
    b2: float
    c0: float
    tpot: float
    slo_k: float
    slo_t_min: float
    floor: Floor
    log_path: Optional[str] = None
    source: Dict[str, Any] = field(default_factory=dict)
    cost: bool = False            # PDMUX_PREEMPT_COST: formula thresholds decide
    cost_log: bool = False        # PDMUX_PREEMPT_COST_LOG: formula thresholds logged only
    iter_sync: bool = False       # PDMUX_PREEMPT_ITER_SYNC: GPU sync + iter_sync record at hook 1
    a0: float = 0.0               # decode step s = a0 + a1 b + a2 ctx (config decode_model)
    a1: float = 0.0
    a2: float = 0.0
    cost_margin: float = 0.0      # config cost_margin (registered 1.1)
    cost_source: Dict[str, Any] = field(default_factory=dict)

    @property
    def cost_any(self) -> bool:
        return self.cost or self.cost_log or self.iter_sync

    @property
    def mode(self) -> str:
        return {(True, False): "Pb", (False, True): "N6", (True, True): "Pd"}[(self.pb, self.gate)]

    def ttft_slo(self, input_len: int) -> float:
        return max(self.slo_t_min, self.slo_k * self.floor(input_len))

    def F(self, x: float) -> float:
        return self.b1 * x + self.b2 * x * x

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> Optional["PreemptConfig"]:
        env = dict(os.environ if env is None else env)
        pb, gate = _flag(env, ENV_PB), _flag(env, ENV_GATE)
        cost, cost_log, iter_sync = _flag(env, ENV_COST), _flag(env, ENV_COST_LOG), _flag(env, ENV_ITER_SYNC)
        if (cost or cost_log or iter_sync) and not (pb or gate):     # audit r1 B-1: never a silent stock-FCFS run
            raise ValueError(f"{ENV_COST}/{ENV_COST_LOG}/{ENV_ITER_SYNC} set but neither {ENV_PB} nor {ENV_GATE} is: "
                             "the controller would not exist")
        if not (pb or gate):
            return None
        path = env.get(ENV_CONFIG, "").strip()
        if not path:
            raise ValueError(f"{ENV_PB}/{ENV_GATE} set but {ENV_CONFIG} (service model + SLO rule JSON) is not")
        with open(path) as fh:
            js = json.load(fh)
        sm, slo = js["service_model"], js["slo"]
        mp = env.get(ENV_MAX_PARKED, "").strip()
        max_parked = 1 if mp == "" else int(mp)
        if max_parked not in (0, 1):
            raise ValueError(f"{ENV_MAX_PARKED} must be 0 or 1 in this build (got {max_parked}); K > 1 needs a parked list")
        cfg = cls(pb=pb, gate=gate,
                  theta_p=_float(env, ENV_THETA_P, float(js.get("theta_p_s", 4.0))),
                  tau=_float(env, ENV_TAU, float(js.get("tau_s", 0.0))),
                  max_parked=max_parked,
                  theta_g=_float(env, ENV_THETA_G, float(js.get("theta_g_s", 0.1))),
                  b1=float(sm["b1_s_per_tok"]), b2=float(sm["b2_s_per_tok2"]), c0=float(sm["c0_s"]),
                  tpot=float(slo["tpot_s"]), slo_k=float(slo["k"]), slo_t_min=float(slo["t_min_s"]),
                  floor=Floor(slo["floor_points"]),
                  log_path=(env.get(ENV_LOG, "").strip() or None),
                  source={"config_path": path})
        if cfg.tau < 0 or cfg.theta_g < 0 or cfg.tpot <= 0:
            raise ValueError("tau, theta_g must be >= 0 and tpot > 0")
        if cost or cost_log or iter_sync:
            cfg._cost_from(env, js, cost, cost_log, iter_sync)
        return cfg

    def _cost_from(self, env: Dict[str, str], js: Dict[str, Any], cost: bool, cost_log: bool, iter_sync: bool) -> None:
        if cost and cost_log:
            raise ValueError(f"{ENV_COST} and {ENV_COST_LOG} are exclusive (COST already logs its own values)")
        if cost and (env.get(ENV_THETA_G, "").strip() or env.get(ENV_THETA_P, "").strip()):
            raise ValueError(f"{ENV_COST}=1 with {ENV_THETA_G}/{ENV_THETA_P} set: ambiguous threshold")
        if cost and self.pb and not self.gate:
            raise ValueError(f"{ENV_COST}=1 needs {ENV_GATE}=1 (FN = GATE+COST, FP1 = PB+GATE+COST; PB+COST has no simulator twin)")
        if cost and self.pb and self.max_parked != 1:
            raise ValueError(f"{ENV_COST}=1 with {ENV_PB}=1 needs {ENV_MAX_PARKED}=1 (FP1); without parking use GATE+COST (FN)")
        self.cost, self.cost_log, self.iter_sync = cost, cost_log, iter_sync
        if cost or cost_log:
            dm, m = js.get("decode_model"), js.get("cost_margin")
            if not isinstance(dm, dict) or m is None:
                raise ValueError(f"{ENV_COST}/{ENV_COST_LOG} need config keys decode_model and cost_margin")
            self.a0, self.a1, self.a2 = float(dm["a0_s"]), float(dm["a1_s_per_req"]), float(dm["a2_s_per_tok"])
            self.cost_margin = float(m)
            if not (self.cost_margin > 0) or math.isinf(self.cost_margin):
                raise ValueError("cost_margin must be a finite number > 0")
            if min(self.a0, self.a1, self.a2) < 0 or any(math.isnan(x) for x in (self.a0, self.a1, self.a2)):
                raise ValueError("decode_model coefficients must be >= 0")
            self.cost_source = {"coef_source": js.get("_source", {}).get("decode_model", "")}

    def echo(self) -> Dict[str, Any]:
        return {"mode": self.mode, "pb": self.pb, "gate": self.gate, "theta_p": self.theta_p, "tau": self.tau,
                "max_parked": self.max_parked, "theta_g": self.theta_g, "b1": self.b1, "b2": self.b2, "c0": self.c0,
                "tpot": self.tpot, "slo_k": self.slo_k, "slo_t_min": self.slo_t_min,
                "floor_points": list(zip(self.floor.L, self.floor.T)), **self.source,
                **self._cost_echo()}

    def _cost_echo(self) -> Dict[str, Any]:
        """{} when every new flag is off (R1: the boot record is unchanged)."""
        out: Dict[str, Any] = {}
        if self.cost or self.cost_log:
            out["cost"] = {"use": ("cost" if self.cost else "log"), "margin": self.cost_margin, "a0": self.a0, "a1": self.a1,
                           "a2": self.a2, **self.cost_source}
        if self.iter_sync:
            out["iter_sync"] = True
        return out


# ------------------------------------------------------------------ pure decision logic (no engine objects)
@dataclass(frozen=True)
class View:
    rid: str
    arrival: float               # scheduler clock
    input_len: int
    prefilled: int               # prompt tokens already computed (chunk progress; 0 for a waiting request)
    generated: int               # output tokens so far (0 = first token pending)
    deadline: float              # absolute TTFT deadline, scheduler clock
    first_token: Optional[float] = None   # scheduler clock of the first token, if any


def slack(cfg: PreemptConfig, v: View, now: float) -> float:
    if v.generated > 0 and v.first_token is not None:
        return v.first_token + v.generated * cfg.tpot - now
    p_hat = cfg.F(v.input_len) - cfg.F(v.prefilled)
    return v.deadline - now - p_hat - cfg.c0


def p_hat(cfg: PreemptConfig, v: View) -> float:
    return cfg.F(v.input_len) - cfg.F(v.prefilled)


def order(cfg: PreemptConfig, views: Iterable[View], now: float) -> List[str]:
    """SlackSort: live (slack >= -tau) by (slack, arrival, rid), then given-up by (arrival, rid)."""
    live, late = [], []
    for v in views:
        s = slack(cfg, v, now)
        (late if s < -cfg.tau else live).append((s, v))
    live.sort(key=lambda x: (x[0], x[1].arrival, x[1].rid))
    late.sort(key=lambda x: (x[1].arrival, x[1].rid))
    return [v.rid for _, v in live + late]


def urgent(cfg: PreemptConfig, cands: Iterable[View], now: float, exclude: Optional[str] = None):
    best = None
    for v in cands:
        if v.rid == exclude or v.generated > 0:
            continue
        s = slack(cfg, v, now)
        if s < -cfg.tau:
            continue
        if best is None or s < best[0]:
            best = (s, v)
    return best


def should_park(cfg: PreemptConfig, chunked: View, cands: Iterable[View], now: float, theta_p: Optional[float] = None):
    """Return (decision, slack_i, slack_j, j_rid).  theta_p None = cfg.theta_p (the constant)."""
    u = urgent(cfg, cands, now, exclude=chunked.rid)
    if u is None:
        return False, None, None, None
    s_j, j = u
    s_i = slack(cfg, chunked, now)
    if s_j >= (cfg.theta_p if theta_p is None else theta_p):
        return False, s_i, s_j, j.rid
    return s_i > p_hat(cfg, j), s_i, s_j, j.rid


def decode_urgent(cfg: PreemptConfig, running: Iterable[View], now: float, lost: set, theta_g: Optional[float] = None) -> bool:
    """Some running request not yet seen late has 0 <= slack < theta_g.  A request seen with slack < 0 is remembered
    in `lost` (mutated).  No early exit: every request is classified, as in the simulator.  theta_g None = cfg.theta_g."""
    th = cfg.theta_g if theta_g is None else theta_g
    hit = False
    for v in running:
        s = slack(cfg, v, now)
        if s < 0:
            lost.add(v.rid)
        elif s < th and v.rid not in lost:
            hit = True
    return hit


# ---- cost-formula thresholds (sealed rule COST_RULE_RULES_2026-12-17.html sec 2; cost_rule_sim.py:41-85).  Pure: they see
# prompt lengths, progress, batch size and context only -- never an output length (no sampling_params; confound 15).
def cost_step(cfg: PreemptConfig, running: Iterable[Tuple[int, int]]) -> float:
    """Next decode step s = a0 + a1 b + a2 ctx; running = [(input_len, n_output_tokens), ...] (cost_rule_sim.py:43-45)."""
    n, ctx = 0, 0
    for L, g in running:
        n += 1
        ctx += L + g
    return cfg.a0 + cfg.a1 * n + cfg.a2 * ctx


def cost_block(cfg: PreemptConfig, chunked: Optional[Tuple[str, int, int]], ordered: Sequence[Tuple[str, int, int]],
               parked_rid: Optional[str], can_pause: bool, chunk: int) -> Tuple[float, int, int]:
    """B = prefill time that cannot be interrupted once started (cost_rule_sim.py:50-65).  Requests are (rid, input_len,
    prefilled); sequence = [in-progress chunked request] + ordered (waiting + parked in the slack order).  -> (B, joins, jctx)."""
    room, tot, joins, jctx = chunk, 0.0, 0, 0
    seq = ([chunked] if chunked is not None else []) + list(ordered)
    for rid, L, o in seq:
        left = L - o
        if left > room:
            if can_pause or (rid == parked_rid and cfg.pb):
                return tot + (cfg.F(o + room) - cfg.F(o)), joins, jctx
            return tot + (cfg.F(o + left) - cfg.F(o)), joins, jctx
        tot += cfg.F(o + left) - cfg.F(o)
        room -= left
        joins += 1
        jctx += L
        if room <= 0:
            break
    return tot, joins, jctx


def cost_theta_g(cfg: PreemptConfig, B: float, s: float, joins: int, jctx: int) -> float:
    """theta_g = m (B + s + a1 joins + a2 jctx) (cost_rule_sim.py:67-70)."""
    return cfg.cost_margin * (B + s + cfg.a1 * joins + cfg.a2 * jctx)


def cost_theta_p(cfg: PreemptConfig, input_len: int, prefilled: int, chunk: int, s: float, B_j: float,
                 min_slack: Optional[float]) -> Tuple[float, float, float]:
    """theta_p = m (B_i + W), B_i = cc(o_i, min(chunk, left_i)), W = s max(0, B_j + s - min_slack) / (tpot - s), W = 0 when
    no running request has a non-negative slack outside `lost` (cost_rule_sim.py:78-85).  -> (theta_p, B_i, W)."""
    left = min(chunk, input_len - prefilled)
    if min_slack is None:
        w = 0.0
    else:
        den = cfg.tpot - s
        if den <= 0:
            raise RuntimeError(f"PDMUX preempt cost: decode step {s} >= tpot {cfg.tpot} (boot check should have refused)")
        w = s * max(0.0, B_j + s - min_slack) / den
    B_i = cfg.F(prefilled + left) - cfg.F(prefilled)
    return cfg.cost_margin * (B_i + w), B_i, w


# ------------------------------------------------------------------ event sink
class JsonlSink:
    """Line-buffered JSONL writer (one line per park / resume / refusal / gate transition)."""

    def __init__(self, path: str):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.fh = open(path, "a", buffering=1)

    def __call__(self, rec: Dict[str, Any]) -> None:
        self.fh.write(json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n")


# ------------------------------------------------------------------ scheduler glue
class PreemptController:
    """Holds the parked request and the counters.  All engine access is duck-typed so CPU tests can drive it."""

    def __init__(self, cfg: PreemptConfig, clock: Callable[[], float] = time.perf_counter,
                 sink: Optional[Callable[[Dict[str, Any]], None]] = None, wall: Callable[[], float] = time.time):
        self.cfg = cfg
        self.clock, self.wall, self.sink = clock, wall, sink
        self.parked = None
        self._park_t = 0.0
        self._park_iter = -1
        self._park_reason = ""
        self._iter = 0
        self._now = 0.0
        self._hold_new = False
        self._reserved = 0
        self.clip = CLIP_MAX_NEW_TOKENS
        self._gate_was = False
        self._validated = False
        self._first_seen: Dict[str, float] = {}
        self.lost: set = set()
        self.dwell_s: List[float] = []
        self.c = {"park_urgent": 0, "park_decode": 0, "resume_trivial": 0, "resume_yield": 0, "resume_parked": 0,
                  "resume_forced": 0, "refuse_k": 0, "refuse_infeasible": 0, "gated_iters": 0, "hold_iters": 0,
                  "max_parked": 0, "aborted_parked": 0, "iters": 0, "host_s": 0.0}
        self._perf = time.perf_counter     # host-time accounting of the hooks (scheduler CPU overhead), never the decision clock
        self.sync: Optional[Callable[[], float]] = None   # ITER_SYNC: GPU synchronize, then a host clock read
        self._cost_rec: Optional[Dict[str, Any]] = None
        if cfg.cost_any:                   # new counters exist only when a new flag is on (R1: flag-off records unchanged)
            for k in COST_COUNTERS:
                self.c[k] = 0.0 if k.endswith("_s") else 0
            self._lost_logged: set = set()
            self._lost_pending: List[Dict[str, Any]] = []
            self._prev_tg: Optional[float] = None
            self._prev_gate: Optional[bool] = None
            self._boot_extra: Dict[str, Any] = {}
            self._t_sync: Optional[float] = None

    # ---- engine -> view
    def _arrival(self, req) -> float:
        ts = getattr(getattr(req, "time_stats", None), "scheduler_recv_time", 0.0) or 0.0
        if ts > 0:
            return ts
        return self._first_seen.setdefault(req.rid, self._now)

    def deadline(self, req) -> float:
        d = getattr(req, "_pdmux_pb_deadline", None)
        if d is None:
            T = None
            cp = getattr(getattr(req, "sampling_params", None), "custom_params", None)
            if isinstance(cp, dict) and cp.get(SLO_OVERRIDE_KEY) is not None:
                T = float(cp[SLO_OVERRIDE_KEY])
            if T is None:
                T = self.cfg.ttft_slo(len(req.origin_input_ids))
            d = self._arrival(req) + T
            req._pdmux_pb_deadline = d
        return d

    def view(self, req, prefilled: int = 0) -> View:
        g = len(req.output_ids)
        ft = getattr(getattr(req, "time_stats", None), "prefill_finished_time", 0.0) or 0.0
        return View(rid=req.rid, arrival=self._arrival(req), input_len=len(req.origin_input_ids), prefilled=prefilled,
                    generated=g, deadline=self.deadline(req), first_token=(ft if (g > 0 and ft > 0) else None))

    def _prefilled(self, req) -> int:
        return len(req.prefix_indices)

    # ---- side-effect-free view for the cost formulas (audit r1 B-3): no _first_seen entry, no cached deadline, so that
    # COST_LOG cannot move an arrival / deadline that the constant arm's own decisions would set later.
    def _slo_T(self, req) -> float:
        cp = getattr(getattr(req, "sampling_params", None), "custom_params", None)
        if isinstance(cp, dict) and cp.get(SLO_OVERRIDE_KEY) is not None:
            return float(cp[SLO_OVERRIDE_KEY])
        return self.cfg.ttft_slo(len(req.origin_input_ids))

    def _peek_view(self, req, prefilled: int = 0) -> View:
        ts = getattr(getattr(req, "time_stats", None), "scheduler_recv_time", 0.0) or 0.0
        arr = ts if ts > 0 else self._first_seen.get(req.rid, self._now)
        d = getattr(req, "_pdmux_pb_deadline", None)
        if d is None:
            d = arr + self._slo_T(req)
        g = len(req.output_ids)
        ft = getattr(getattr(req, "time_stats", None), "prefill_finished_time", 0.0) or 0.0
        return View(rid=req.rid, arrival=arr, input_len=len(req.origin_input_ids), prefilled=prefilled, generated=g,
                    deadline=d, first_token=(ft if (g > 0 and ft > 0) else None))

    # ---- validation (first use; every attribute exists by then)
    def validate(self, s) -> None:
        if self._validated:
            return
        sa = s.server_args
        bad = []

        def chk(cond, what):
            if cond:
                bad.append(what)

        chk(int(getattr(s, "tp_size", 1) or 1) > 1, "tp_size > 1")
        chk(int(getattr(s, "dp_size", 1) or 1) > 1, "dp_size > 1")
        chk(int(getattr(s, "pp_size", 1) or 1) > 1, "pp_size > 1")
        chk(bool(getattr(s, "enable_overlap", False)), "overlap schedule (use --disable-overlap-schedule)")
        chk(bool(getattr(s, "is_mixed_chunk", False)) and not self._mixed_ok(),
            "--enable-mixed-chunk (allowed only in the order-only measurement mode: PB=1, MAX_PARKED=0, no GATE / COST / COST_LOG)")
        chk(bool(getattr(s, "enable_dynamic_chunking", False)), "dynamic chunking")
        sp = getattr(s, "spec_algorithm", None)
        chk(sp is not None and hasattr(sp, "is_none") and not sp.is_none(), "speculative decoding")
        chk(bool(getattr(s, "enable_hierarchical_cache", False)), "hierarchical cache")
        chk(bool(getattr(s, "enable_lora", False)), "LoRA")
        chk(bool(getattr(s, "enable_priority_scheduling", False)), "priority scheduling")
        chk(bool(getattr(s, "enable_priority_preemption", False)), "priority preemption")
        chk(getattr(s, "dllm_config", None) is not None, "dLLM")
        chk(bool(getattr(s, "enable_hisparse", False)), "HiSparse")
        dm = getattr(s, "disaggregation_mode", None)
        chk(dm is not None and getattr(dm, "name", str(dm)).upper() != "NULL", "PD disaggregation")
        chk(bool(getattr(sa, "enable_pdmux", False)), "--enable-pdmux (green-context loop)")
        chk(str(getattr(sa, "schedule_policy", "fcfs")) != "fcfs", "--schedule-policy other than fcfs")
        chk(str(getattr(sa, "mamba_scheduler_strategy", "no_buffer")) not in ("no_buffer", "auto"),
            "--mamba-scheduler-strategy extra_buffer (parked ping-pong track state not handled)")
        chk(self.cfg.pb and getattr(s, "chunked_prefill_size", None) is None, "Pb needs chunked prefill")
        chk(bool(getattr(s, "_pdmux_test_retract", False)), "SGLANG_TEST_RETRACT")
        if self.cfg.cost_any:
            self._cost_validate(s, chk)
        if bad:
            raise RuntimeError("PDMUX preempt (" + self.cfg.mode + ") unsupported with: " + ", ".join(bad))
        self._validated = True
        conf = self.cfg.echo()
        if self.cfg.cost_any and "cost" in conf:
            conf["cost"].update(self._boot_extra)
        self._emit("boot", config=conf)

    def _mixed_ok(self) -> bool:
        """Mixed chunk (decodes merged into the prefill batch) is allowed only where the controller never parks, gates or prices a batch:
        PB=1 with MAX_PARKED=0 (queue order only).  Gate-PREREG harness audit r1 B-1: the mixed-iteration measurement boot M1."""
        c = self.cfg
        return bool(c.pb and c.max_parked == 0 and not c.gate and not c.cost and not c.cost_log)

    def _cost_validate(self, s, chk) -> None:
        cfg = self.cfg
        chk(cfg.iter_sync and self.sync is None, "ITER_SYNC without a GPU synchronize function")
        if not (cfg.cost or cfg.cost_log):
            return
        ch = getattr(s, "chunked_prefill_size", None)
        mrr, mtt = getattr(s, "max_running_requests", None), getattr(s, "max_total_num_tokens", None)
        chk(ch is None or int(ch) <= 0, "COST/COST_LOG need chunked prefill (chunked_prefill_size)")
        chk(mrr is None or mtt is None, "COST/COST_LOG need scheduler max_running_requests and max_total_num_tokens")
        if ch is None or mrr is None or mtt is None or int(ch) <= 0:
            return
        s_max = cfg.a0 + cfg.a1 * int(mrr) + cfg.a2 * int(mtt)
        chk(not s_max < cfg.tpot, f"COST/COST_LOG: largest decode step {s_max:.6f} s >= tpot {cfg.tpot:.6f} s (W undefined)")
        self._boot_extra = {"chunk": int(ch), "tpot": cfg.tpot, "s_max": s_max, "max_running_requests": int(mrr),
                            "max_total_num_tokens": int(mtt)}

    # ---- events
    def _emit(self, ev: str, **kw) -> None:
        if self.sink is None:
            return
        rec = {"ev": ev, "t": self._now if ev != "boot" else self.clock(), "wall": self.wall(), "iter": self._iter,
               "mode": self.cfg.mode, "c": dict(self.c)}
        rec.update(kw)
        self.sink(rec)

    def _park(self, s, reason: str, s_i=None, s_j=None, j_rid=None) -> None:
        req = s.chunked_req
        self.parked = req
        s.chunked_req = None
        self._park_t, self._park_iter, self._park_reason = self._now, self._iter, reason
        self.c["park_" + reason] += 1
        self.c["max_parked"] = max(self.c["max_parked"], 1)
        self._emit("park", rid=req.rid, reason=reason, slack_i=s_i, slack_j=s_j, urgent_rid=j_rid,
                   prefilled=self._prefilled(req), input_len=len(req.origin_input_ids),
                   req_pool_idx=_intish(getattr(req, "req_pool_idx", None)),
                   mamba_pool_idx=_intish(getattr(req, "mamba_pool_idx", None)))

    def _resumed(self, position: int, forced: bool, chunk_tokens: Optional[int] = None) -> str:
        req = self.parked
        same = self._park_iter == self._iter
        kind = RESUME_PARKED if not same else (RESUME_TRIVIAL if position == 0 else RESUME_YIELD)
        self.c["resume_" + kind] += 1
        if forced:
            self.c["resume_forced"] += 1
        dwell = self._now - self._park_t
        if kind == RESUME_PARKED:
            self.dwell_s.append(dwell)
        self._emit("resume", rid=req.rid, kind=kind, forced=forced, position=position, dwell_s=dwell,
                   dwell_iters=self._iter - self._park_iter, park_reason=self._park_reason,
                   prefilled=self._prefilled(req), **({"chunk_tokens": chunk_tokens} if self.cfg.cost_any else {}))
        self.parked = None
        return kind

    def can_park(self) -> bool:
        return self.cfg.pb and self.cfg.max_parked >= 1 and self.parked is None

    # ---- hook 1: before the early-return of _get_new_batch_prefill_raw.  True -> caller returns None.
    def before_admission(self, s) -> bool:
        t0 = self._perf()
        try:
            r = self._before_admission(s)
            if self.cfg.cost_any:
                self._cost_flush(s)
            return r
        finally:
            self.c["host_s"] += self._perf() - t0

    def _before_admission(self, s) -> bool:
        self.validate(s)
        self._iter += 1
        self.c["iters"] += 1
        if self.cfg.iter_sync:
            self._t_sync = self.sync()                                # measurement only: GPU drained before the clock read
        self._now = self.clock()
        self._hold_new = False
        now = self._now
        running = [r for r in s.running_batch.reqs if not r.finished()]
        waiting = s.waiting_queue
        if self.cfg.cost_any:
            self._cost_begin(s, running, waiting)
        if self.cfg.gate and running:
            views = [self.view(r) for r in running]
            th = self._cost_gate(s, running, waiting, views, now) if (self.cfg.cost or self.cfg.cost_log) else None
            n_lost = len(self.lost)
            gate = decode_urgent(self.cfg, views, now, self.lost, theta_g=(th if self.cfg.cost else None))
            if th is not None:
                self._cost_after_gate(s, views, now, gate, th, n_lost)
            if gate != self._gate_was:
                self._emit("gate", on=gate, n_running=len(running))
                self._gate_was = gate
            if gate:
                if s.chunked_req is not None:
                    if self.can_park():
                        self._park(s, "decode")                       # Pd: decode-urgent pause at the boundary
                    elif self.cfg.pb:
                        self.c["refuse_k"] += 1
                        if self._cost_rec is not None:
                            self._cost_rec["decode_park_refused"] = True
                if s.chunked_req is None:
                    if waiting or self.parked is not None:
                        self.c["gated_iters"] += 1
                    return True                                       # decode step runs instead
                self._hold_new = True                                 # N6: the chunk continues alone
                self.c["hold_iters"] += 1
                return False
        if self.cfg.pb and s.chunked_req is not None and waiting:
            ch = s.chunked_req
            vch = self.view(ch, self._prefilled(ch))
            vw = [self.view(r) for r in waiting]
            tp = None
            if (self.cfg.cost or self.cfg.cost_log) and self.cfg.max_parked >= 1:
                tp = self._cost_pause(s, running, waiting, ch, now)
            dec, s_i, s_j, j_rid = should_park(self.cfg, vch, vw, now, theta_p=(tp if self.cfg.cost else None))
            if tp is not None:
                self._cost_after_pause(vch, vw, now, tp, dec, s_i, s_j, j_rid)
            if dec:
                if not self.can_park():
                    self.c["refuse_k"] += 1
                    self._emit("refuse", rid=ch.rid, why="max_parked", slack_i=s_i, slack_j=s_j, urgent_rid=j_rid)
                elif s.running_batch.batch_is_full or s.get_num_allocatable_reqs(len(s.running_batch.reqs)) < 2:
                    self.c["refuse_infeasible"] += 1                  # D1
                    self._emit("refuse", rid=ch.rid, why="infeasible", slack_i=s_i, slack_j=s_j, urgent_rid=j_rid)
                else:
                    self._park(s, "urgent", s_i, s_j, j_rid)
        if self.parked is not None and s.chunked_req is None and (s.running_batch.batch_is_full or not waiting):
            s.chunked_req = self.parked                               # nothing can go ahead of it: forced continuation
            self._resumed(0, forced=True)
        return False

    # ---- cost formulas (PDMUX_PREEMPT_COST / _COST_LOG / _ITER_SYNC only; never reached with the flags off)
    def _emit_light(self, ev: str, **kw) -> None:
        """Compact record without the counter dict and wall clock (audit r1 B-4: record size)."""
        if self.sink is None:
            return
        rec = {"ev": ev, "t": self._now, "iter": self._iter, "mode": self.cfg.mode}
        rec.update(kw)
        self.sink(rec)

    def _cost_begin(self, s, running, waiting) -> None:
        self._cost_rec = None
        self._cost_views = None
        self._cost_ord = None
        ch, p = s.chunked_req, self.parked
        self._cost_state = (bool(waiting) or p is not None or ch is not None)
        if running and self._cost_state:
            self.c["cost_eligible"] += 1          # iterations where a gate arm evaluates AND records (N3 symmetry, B-2)

    def _cost_ordered(self, waiting, now) -> List[Tuple[str, int, int]]:
        """waiting + parked as (rid, input_len, prefilled) in the slack order; side-effect-free views (B-3)."""
        if self._cost_ord is not None:
            return self._cost_ord
        views, by = [], {}
        for r in waiting:
            v = self._peek_view(r)
            views.append(v)
            by[r.rid] = (r.rid, v.input_len, 0)
        p = self.parked
        if p is not None:
            v = self._peek_view(p, self._prefilled(p))
            views.append(v)
            by[p.rid] = (p.rid, v.input_len, v.prefilled)
        self._cost_ord = [by[i] for i in order(self.cfg, views, now)]
        return self._cost_ord

    def _cost_running(self, running) -> Tuple[float, int, int]:
        n, ctx = 0, 0
        for r in running:
            n += 1
            ctx += len(r.origin_input_ids) + len(r.output_ids)
        return cost_step(self.cfg, [(len(r.origin_input_ids), len(r.output_ids)) for r in running]), n, ctx

    def _cost_gate(self, s, running, waiting, views, now) -> float:
        t0 = self._perf()
        cfg = self.cfg
        chunk = int(s.chunked_prefill_size)
        sval, n, ctx = self._cost_running(running)
        ch, p = s.chunked_req, self.parked
        chq = None if ch is None else (ch.rid, len(ch.origin_input_ids), self._prefilled(ch))
        can_pause = cfg.pb and (1 if p is not None else 0) < cfg.max_parked
        B, joins, jctx = cost_block(cfg, chq, self._cost_ordered(waiting, now), (None if p is None else p.rid), can_pause, chunk)
        tg = cost_theta_g(cfg, B, sval, joins, jctx)
        self._cost_views = views
        self._cost_rec = {"use": ("cost" if cfg.cost else "log"), "B": B, "s": sval, "join_s": cfg.a1 * joins + cfg.a2 * jctx,
                          "joins": joins, "jctx": jctx, "can_pause": can_pause, "theta_g": tg, "n_running": n, "ctx": ctx,
                          "chunk_rid": (None if ch is None else ch.rid), "chunk_left": (None if chq is None else chq[1] - chq[2]),
                          "parked_rid": (None if p is None else p.rid), "decode_park_refused": False}
        self.c["cost_host_s"] += self._perf() - t0
        return tg

    def _cost_after_gate(self, s, views, now, gate: bool, tg: float, n_lost: int) -> None:
        cfg, rec = self.cfg, self._cost_rec
        rec["gate"] = gate
        if cfg.cost_log:                                              # counterfactual: no new `lost` entry (same now, same views)
            gf = decode_urgent(cfg, views, now, self.lost, theta_g=tg)
            rec["gate_f"] = gf
            if gf != gate:
                self.c["cost_gate_differs"] += 1
        if len(self.lost) != n_lost:
            used = tg if cfg.cost else cfg.theta_g
            ch, p = s.chunked_req, self.parked
            for v in views:
                if v.rid in self.lost and v.rid not in self._lost_logged:
                    self._lost_logged.add(v.rid)
                    self._lost_pending.append({"rid": v.rid, "g": v.generated, "slack": slack(cfg, v, now), "theta_g": used,
                                               "theta_g_f": tg, "gate": gate, "prev_theta_g": self._prev_tg,
                                               "prev_gate": self._prev_gate, "parked_rid": (None if p is None else p.rid),
                                               "chunk_rid": (None if ch is None else ch.rid)})
        self._prev_tg, self._prev_gate = (tg if cfg.cost else cfg.theta_g), gate

    def _min_slack(self, views, now) -> Optional[float]:
        m = None
        for v in views:
            if v.rid in self.lost:
                continue
            x = slack(self.cfg, v, now)
            if x >= 0 and (m is None or x < m):
                m = x
        return m

    def _cost_pause(self, s, running, waiting, ch, now) -> float:
        t0 = self._perf()
        cfg = self.cfg
        chunk = int(s.chunked_prefill_size)
        rec = self._cost_rec
        if rec is None:                                               # pause evaluated without a gate evaluation (nothing running)
            sval, n, ctx = self._cost_running(running)
            rec = self._cost_rec = {"use": ("cost" if cfg.cost else "log"), "s": sval, "n_running": n, "ctx": ctx,
                                    "chunk_rid": ch.rid, "chunk_left": len(ch.origin_input_ids) - self._prefilled(ch),
                                    "parked_rid": (None if self.parked is None else self.parked.rid)}
        sval = rec["s"]
        p = self.parked
        can_j = cfg.pb and ((1 if p is not None else 0) + 1) < cfg.max_parked     # the chunked request takes one place
        B_j, _, _ = cost_block(cfg, None, self._cost_ordered(waiting, now), (None if p is None else p.rid), can_j, chunk)
        views = self._cost_views if self._cost_views is not None else [self._peek_view(r) for r in running]
        ms = self._min_slack(views, now)
        tp, B_i, W = cost_theta_p(cfg, len(ch.origin_input_ids), self._prefilled(ch), chunk, sval, B_j, ms)
        rec["min_slack"] = ms
        rec["pb"] = {"B_i": B_i, "B_j": B_j, "W": W, "theta_p": tp}
        self.c["cost_pb_evals"] += 1
        self.c["cost_host_s"] += self._perf() - t0
        return tp

    def _cost_after_pause(self, vch, vw, now, tp, dec, s_i, s_j, j_rid) -> None:
        pb = self._cost_rec["pb"]
        pb.update(s_i=s_i, s_j=s_j, urgent_rid=j_rid, dec=dec,
                  p_hat_j=(None if j_rid is None else next(p_hat(self.cfg, v) for v in vw if v.rid == j_rid)))
        if self.cfg.cost_log:
            df = should_park(self.cfg, vch, vw, now, theta_p=tp)[0]
            pb["dec_f"] = df
            if df != dec:
                self.c["cost_park_differs"] += 1

    def _cost_flush(self, s) -> None:
        t0 = self._perf()
        if self.cfg.iter_sync:
            ch, p = s.chunked_req, self.parked
            self.c["iter_sync_events"] += 1
            self._emit_light("iter_sync", t_sync=self._t_sync, forward_ct=getattr(s, "forward_ct", None), chunk_rid=(None if ch is None else ch.rid),
                             prefilled=(None if ch is None else self._prefilled(ch)), parked_rid=(None if p is None else p.rid),
                             n_running=sum(1 for r in s.running_batch.reqs if not r.finished()), n_waiting=len(s.waiting_queue))
        rec = self._cost_rec
        if rec is not None:
            if "theta_g" in rec:
                self.c["cost_evals"] += 1
            if self._cost_state:                                      # B-4: record only when something waits / is parked / chunked
                if "min_slack" not in rec:
                    rec["min_slack"] = self._min_slack(self._cost_views, self._now) if self._cost_views is not None else None
                if self.cfg.iter_sync:
                    rec["t_sync"] = self._t_sync
                self.c["cost_events"] += 1
                self._emit_light("cost", **rec)
            else:
                self.c["cost_quiet"] += 1
        for lr in self._lost_pending:
            self.c["lost_events"] += 1
            self._emit_light("lost", **lr)
        self._lost_pending.clear()
        self._cost_rec = None
        self.c["cost_host_s"] += self._perf() - t0

    # ---- hook 2: after calc_priority; returns the admission candidate list (waiting queue reordered + parked)
    def admission_candidates(self, s) -> list:
        t0 = self._perf()
        try:
            return self._admission_candidates(s)
        finally:
            self.c["host_s"] += self._perf() - t0

    def _admission_candidates(self, s) -> list:
        if self._hold_new:
            return []
        now = self._now
        byid = {}
        views = []
        for r in s.waiting_queue:
            byid[r.rid] = r
            views.append(self.view(r))
        p = self.parked
        if p is not None:
            byid[p.rid] = p
            views.append(self.view(p, self._prefilled(p)))
        if len(byid) != len(views):
            raise RuntimeError("PDMUX preempt: duplicate rid among waiting + parked")
        ids = order(self.cfg, views, now)
        cands = [byid[i] for i in ids]
        s.waiting_queue = [r for r in cands if r is not p]
        return cands

    # ---- hook 3: before the admission loop -- reserve the parked request's remaining need (D4)
    def reserve(self, adder) -> None:
        self._reserved = 0
        p = self.parked
        if p is None or self._hold_new:
            return
        remaining = len(p.origin_input_ids) + len(p.output_ids) - len(p.prefix_indices)
        out_left = max(p.sampling_params.max_new_tokens - len(p.output_ids), 0)
        self._reserved = max(remaining, 0) + min(out_left, self.clip)
        adder.rem_total_token_offset += self._reserved

    def _unreserve(self, adder) -> None:
        if self._reserved:
            adder.rem_total_token_offset -= self._reserved
            self._reserved = 0

    # ---- hook 4: request seats held outside can_run_list (cap accounting)
    def held_slots(self, adder) -> int:
        p = self.parked
        return 1 if (p is not None and p not in adder.can_run_list) else 0

    def _add_parked(self, adder, s, forced: bool) -> str:
        """Add the parked request through PrefillAdder.add_chunked_req (the engine's own continuation path).
        Returns 'skip' (not added), 'done' (prefill completes in this batch) or 'truncated'."""
        req = self.parked
        rem_chunk = adder.rem_chunk_tokens
        if rem_chunk is None or rem_chunk <= 0:
            return "skip"
        if not forced and adder.rem_input_tokens <= 0:
            return "skip"
        self._unreserve(adder)
        if min(rem_chunk, int(adder.rem_total_tokens)) <= 0:
            running = any(not r.finished() for r in s.running_batch.reqs)
            if not forced or running:                                 # D5: let a decode step free KV first
                self.reserve(adder)
                return "skip"
        req.init_next_round_input()
        position = len(adder.can_run_list)
        truncated = adder.add_chunked_req(req)
        self._resumed(position, forced=forced, chunk_tokens=(_intish(getattr(req, "extend_input_len", None)) if self.cfg.cost_any else None))
        if truncated is not None:
            adder.new_chunked_req = req
            return "truncated"
        return "done"

    # ---- hook 5: inside the admission loop, for the parked request.  True -> continue, False -> break.
    def admit_parked(self, adder, s) -> bool:
        return self._add_parked(adder, s, forced=False) == "done"

    # ---- hook 6: after the admission loop (D2 forced resume when nothing was admitted)
    def after_loop(self, adder, s) -> None:
        try:
            if self.parked is None or self._hold_new:
                return
            if len(adder.can_run_list) == 0 and adder.new_chunked_req is None and s.chunked_req is None:
                self._add_parked(adder, s, forced=True)
            self._unreserve(adder)                                    # the adder is not reused; keep it clean
        finally:
            if self.cfg.iter_sync:                                    # last, on every path: includes a D2 forced resume (re-audit r2 B-1)
                self._iter_comp(adder, s)

    def _iter_comp(self, adder, s) -> None:
        """ITER_SYNC only (measurement, audit r1 M-3 of the gate PREREG): the composition of the batch this iteration forms --
        per member (rid, extend tokens, offset = prefix length) -- plus forward_ct, the running count and whether mixed chunk is on,
        so that a timed iteration can be matched to its chunks without the 40-iteration server log."""
        crl = list(getattr(adder, "can_run_list", None) or ())
        nc = getattr(adder, "new_chunked_req", None)
        self.c["iter_comp_events"] += 1
        self._emit_light("iter_comp", forward_ct=getattr(s, "forward_ct", None),
                         comp=[[r.rid, getattr(r, "extend_input_len", None), len(r.prefix_indices)] for r in crl],
                         new_chunked_rid=(None if nc is None else nc.rid),
                         n_running=sum(1 for r in s.running_batch.reqs if not r.finished()),
                         mixed_chunk=bool(getattr(s, "is_mixed_chunk", False)))

    # ---- hook 7: abort
    def on_abort(self, recv_req) -> None:
        p = self.parked
        if p is None or p.finished():
            return
        if getattr(recv_req, "abort_all", False) or p.rid.startswith(recv_req.rid):
            from sglang.srt.managers.schedule_batch import FINISH_ABORT

            p.to_finish = FINISH_ABORT()   # same as an in-flight chunked request: finishes after its last chunk
            self.c["aborted_parked"] += 1
            self._emit("abort_parked", rid=p.rid)

    def summary(self) -> Dict[str, Any]:
        d = sorted(self.dwell_s)

        def q(p):
            return d[min(len(d) - 1, int(p * len(d)))] if d else None

        return {**self.c, "dwell_n": len(d), "dwell_p50_s": q(0.5), "dwell_p90_s": q(0.9), "dwell_max_s": (d[-1] if d else None)}


def _intish(x):
    try:
        return int(x)
    except Exception:
        return None


def _cuda_sync_clock() -> Callable[[], float]:
    """ITER_SYNC: torch.cuda.synchronize() then a host clock read.  Refuses to start without CUDA (no silent no-op)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PDMUX_PREEMPT_ITER_SYNC=1 needs CUDA")

    def f() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()
    return f


def maybe_create_preempt_controller(scheduler: Any, env: Optional[Dict[str, str]] = None) -> Optional[PreemptController]:
    """None unless PDMUX_PREEMPT_PB=1 or PDMUX_PREEMPT_GATE=1 (runtime opt-in).  Bad values raise at boot."""
    cfg = PreemptConfig.from_env(env)
    if cfg is None:
        return None
    try:
        from sglang.srt.environ import envs  # SGLANG_TEST_RETRACT is read once at scheduler import time

        scheduler._pdmux_test_retract = bool(envs.SGLANG_TEST_RETRACT.get())
    except Exception:
        scheduler._pdmux_test_retract = bool((env or os.environ).get("SGLANG_TEST_RETRACT", "").strip() not in ("", "0", "false", "False"))
    sink = None
    if cfg.log_path:
        path = cfg.log_path
        tp_rank = int(getattr(scheduler, "tp_rank", 0) or 0)
        if tp_rank:
            path = f"{path}.tp{tp_rank}"
        sink = JsonlSink(path)
    ctl = PreemptController(cfg, sink=sink)
    if cfg.iter_sync:
        ctl.sync = _cuda_sync_clock()
    try:
        from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS as _clip

        ctl.clip = int(_clip)
    except Exception:
        pass
    return ctl
