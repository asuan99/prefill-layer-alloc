#!/usr/bin/env python3
"""Judgment code of the layerchunk correctness GPU gate, PREREG_LCGATE rev1.3 (results/layerchunk_gate/PREREG_LCGATE_rev1.3_2026-12-21.html) sec 4-6 + sec 0-rev1.3.
Post-seal condition C1 of the harness audits (AUDIT_lcg_harness_r1_2026-12-21.md F3 / C1, AUDIT_lcg_harness_r2_2026-12-21.md C1 / m2): written and committed BEFORE the Job's
results are fetched, so the verdict rules are fixed in advance.  CPU only.  It reads ONLY the raw tree the sealed harness writes (lcg_runner.py / lcg_job.sh layout):

  raw/PLAN.json  RUN_DONE.json  SHA256SUMS  harness_seal_sha256.txt  substrate_runner.json  boots/<id>.r<n>/{requests.jsonl (incl. stream_events), layerchunk.jsonl (engine records
  boot / cell / chunk_end / summary / abort_inflight / reject_request / refuse_* / stock_fallback with `wall` and counters `c`), server.log, env_registered.json, server_info.json,
  server_args_pinned.json, substrate_boot.json, scene_events.json, result.json (realization ledger), BOOT_SHA256SUMS, DONE}

  lcg_analyze.py --raw RAW --out VERDICT.json [--html SUMMARY.html]          rc 0 = a verdict was written (whatever the GATE label), 2 = unusable input

Realization predicates are RE-DERIVED from the raw records with the sealed runner's own functions (lcg_runner.real_i / real_abort_a / real_abort_b / boot_validity) and ANDed with the
analyzer's extra conditions and with the harness ledger (a realization claimed by only one of them does not count).  Nothing here reads a number into a performance claim.

Labels (registered set only): PASS FAIL NOT_REALIZED NOT_COVERED INVALID VACUOUS UNRESOLVED BASELINE_UNSTABLE; V1 / V2: DETECTED MISSED UNRESOLVED (+ INVALID); G8: EXCLUDED (not judged,
user decision 2026-12-21 6th).  GATE (sec 6): PASS = G0 PASS and G1-G7, G9 PASS and V1, V2 DETECTED; FAIL = any of G1-G7, G9 FAIL (BASELINE_UNSTABLE keeps death / leak / refusal FAILs);
INCOMPLETE otherwise.  FAIL is never erased; FAIL evidence of an INVALID boot counts.  G2 FAIL -> A56-reference judgments of G3-G7, G9 as descriptive values outside the GATE.

CONSERVATIVE READINGS (where the PREREG text leaves a reading open; every one is chosen never to move a label toward PASS; the same list is CONSERVATIVE_READINGS below, a test pins equality)
  C-1  A registered pair whose arm or reference request record is absent -> UNRESOLVED (never PASS).  Every PASS also needs >= 1 judged pair (an empty pair set is UNRESOLVED).
  C-2  "decode batch size 1 confirmed by records" (sec 11 sentence 3; r1 F3) = the sec 3-2 realization (runner.real_i: R1 two chunk_end records before B's first, four chunk_end with
       rids == {B}, the stop on B's k-th chunk, next cell interleaved_before >= 1 and reinit [VR: mut_reinit_skipped rose], interleave_skipped_empty rose = A ended inside the window)
       AND the stop cell has b == l and stop == D AND every chunk_end of the boot has exactly one rid, the rids are only {warm-up, A, B}, chunk_end #2 is {A} AND A's record is complete
       (n_A tokens, no error) AND A's last stream event wall < B's first stream event wall (client receive time: this only narrows; disclosure D-2).
  C-3  G4 batch signature (r1 F3) = per prefill forward (#new-seq, #new-token, #cached-token) of the server.log "Prefill batch" lines (one per chunk, logged at its end) whose ms stamp
       (TZ=UTC, SGLANG_LOG_MS=1) lies in the M call's [t_send - 1 ms, t_end + 1 ms].  On A runtime boots the chunk_end records whose wall lies in that window must agree (same count,
       len(rids) == #new-seq per forward, every rid of this repetition), else the repetition is not paired AND the question cannot PASS (UNRESOLVED: record defect).
       A repetition without any Prefill line in its window is only unpaired.  The per-rid extend length is not separately logged; a pair = same repetition (same prompts) with
       equal signature.  G0 (audit r1 R-1): a U1 / U2 M repetition is a judged pair only when m_signature(U1, rep) and m_signature(U2, rep) are both readable and equal;
       otherwise its outputs are compared descriptively (the mismatch is recorded, it is neither a G0 mismatch nor a block).
  C-4  G9(ii) (r1 F3 / F8): a flush failure counts as the engine refusal only with a refuse_flush record whose ord is an ord of the G9:F request's chunk_end records; an update failure
       only with a refuse_inflight record (req name contains "UpdateWeight") whose ord is a G9:F chunk ord and whose wall >= update_wall; a failure response without that record ->
       NOT_REALIZED.  Update success -> NOT_REALIZED only when there is no refuse_inflight record AND update_wall lies outside every [first cell wall, chunk_end wall] of the boot
       (rev1.3 (b)); any other update success -> FAIL.  Flush success -> FAIL everywhere (rev1.3 (b) is worded for the update only).  flush_wall missing (no cell seen) -> NOT_REALIZED.
  C-5  Server death of a boot (status DEAD or alive_at_end false) -> FAIL in EVERY question that has a scene on that boot (VR / VS: evidence for V1 / V2 only, never a G FAIL).
       BOOT_FAIL "DIED" after the engine's JSONL boot record (validation passed) = death; any other BOOT_FAIL / CONFIG_ABORT / ERROR / TERMINATED = INVALID.
  C-6  Boot validity = harness result.validity.valid AND the analyzer's re-check of the same rule on the raw files AND the env dump (env_registered.json): SGLANG_ENABLE_STRICT_MEM_CHECK_
       DURING_IDLE and _BUSY ABSENT (leak check on, stock default), the registered server env values, the boot's own PDMUX_LAYERCHUNK_* equal to the plan (U / A0: none) AND the boot's
       DONE exists and its BOOT_SHA256SUMS verifies (a record written after the boot closed, e.g. by a request thread that outlived a dead server, makes the boot INVALID).  An invalid
       boot gives no PASS evidence; its FAIL evidence (death, leak, output mismatch, cached divergence, refusal failure) counts.
  C-7  Only G0 = BASELINE_UNSTABLE demotes output-mismatch FAILs to UNRESOLVED (registered); G0 UNRESOLVED (missing U pairs) keeps them.  A mismatch-based V1 / V2 DETECTED needs G0 PASS,
       else UNRESOLVED; a server-error DETECTED stands.
  C-8  Question scopes: G1 = every A0 pair (G6 cold + second, S, signature-matched M); G2 = the same on A56; G3 = S + G6 cold on A3 and A1; G4 = signature-matched M on A0, A56, A3, A1;
       G6 = the second request on A0, A56, A3, A1; G5 = IA1_* / IA3_* incl. retry candidates; G7 = A1 ABORT_A + IAB; G9 = A3 G9 scene.  Request errors count in the question owning the key.
  C-9  G5 coverage = the registered literal items (l = 13 on A1; l = 14; l = 15; l = 42 on A3; k = 3) AND the layer-kind check against lcg_spec.HYBRID_PATTERN; an item is covered only
       by a valid pair on a VALID boot whose A and B outputs are both equal.
  C-10 A mismatch on a realized valid pair of an INVALID boot -> FAIL; a mismatch on an unrealized candidate / not-valid pair -> descriptive (concealment rule (b): still listed).
  C-11 G7 (audit r1 R-2): a cell whose abort was not realized (its `why` non-empty) is NOT_REALIZED and its output comparisons are descriptive ((a) ABA:resend, PA:after;
       (b) I:A, PB:after); request errors of those keys and the boot's server death / leak stay FAIL.  On a realized cell PA / PB / IAB-A mismatch -> FAIL and the resend is judged by
       the registered cached_tokens rule; a resend that is descriptive by that rule (cached > 0 and U1 G6 cold != second) -> G7 UNRESOLVED.  abort (a) realization also needs
       target_ord == (# chunk_end with wall < ABA:abort send) + 1.
  C-12 G9(i): a tokenizer-refused kind with a reject_request record -> UNRESOLVED; sent_after_first_cell false -> that kind NOT_REALIZED (no-error processing still FAIL); a supported
       request whose chunk_end condition fails is descriptive -> UNRESOLVED.  G9(ii)'s supported output is always judged.
  C-13 V1: the judged candidate = the first of VR, VR_c1, VR_c2 that is realized or dead (none -> UNRESOLVED).  Death-path rule with strict inequalities ((3) before = stream wall < ord-2
       chunk_end wall, after = stream wall > stop cell wall; (4) no ord-3 cell record after the stop by file order NOR by wall).  DETECTED on an INVALID boot -> INVALID.  A realized live
       boot whose valid-pair condition (C-2) fails and that shows no server error -> UNRESOLVED.  "Server error" = death or a request error on that boot.
  C-14 V2: a second request without cached_tokens (e.g. error) cannot meet "cached = U1 second" -> UNRESOLVED.
  C-15 Raw integrity (raw SHA256SUMS, PLAN plan_sha, seal digest, RUN_DONE present and not CONFIG_ABORT, one run per boot, no carried boots, same GPU uuid / driver /
       host on every boot): any problem demotes a GATE PASS to INCOMPLETE; FAIL stays.
  C-16 S requests with cached_tokens != 0 (arm or reference) are excluded as registered (sec 3-1), compared descriptively, and the question is at most INVALID.
  C-17 Request error = error field set, HTTP != 200, finish != "length", out_ids / lp missing, length != max_new, or a non-numeric lp.  Equality = equal int id lists and every lp bitwise
       equal as an IEEE-754 double (struct '>d'): -0.0 != 0.0, NaN by bit pattern.
  C-18 Several records with one key on one boot: all are compared; any mismatch is FAIL, PASS needs all equal.
  C-19 G2 FAIL -> A56-reference recomputation of G3, G4, G6 (A56 runs those scenes); G5, G7, G9 have no A56 reference (REF scene only on U boots) -> UNRESOLVED.  Not in the GATE.
  C-20 G6 NOT_REALIZED (U1 second cached not in {8192, 16384}) does not suppress cached / output FAILs (concealment rule (c)).

DISCLOSURES the verdict always carries when the corresponding reading was done: D-1 = the audit r2 m2 sentence (stream wall is client receive time) whenever V1 condition (3) was
read; D-2 = the same fact for C-2's stream-order condition (G5 and V1 alive path).  Always: m-1, m-2, m-3 (audit lcg_analyze r1 MINOR); m-4 only when a boot is INVALID by
a broken BOOT_SHA256SUMS.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import struct
import sys
import time
from calendar import timegm
from pathlib import Path

sys.dont_write_bytecode = True                       # never leave bytecode next to the sealed files
HERE = Path(os.path.abspath(__file__)).parent         # NOT resolve(): results/ may be a symlink to the run volume
sys.path.insert(0, str(HERE))
import lcg_spec as S  # noqa: E402
import lcg_runner as R  # noqa: E402

ANALYZER_VERSION = "lcg_analyze rev1 (PREREG rev1.3)"
PASS, FAIL, NOT_REALIZED, NOT_COVERED, INVALID, VACUOUS, UNRESOLVED, BASELINE_UNSTABLE = (
    "PASS", "FAIL", "NOT_REALIZED", "NOT_COVERED", "INVALID", "VACUOUS", "UNRESOLVED", "BASELINE_UNSTABLE")
DETECTED, MISSED, EXCLUDED = "DETECTED", "MISSED", "EXCLUDED"
G_LABELS = {PASS, FAIL, NOT_REALIZED, NOT_COVERED, INVALID, VACUOUS, UNRESOLVED, BASELINE_UNSTABLE}
V_LABELS = {DETECTED, MISSED, UNRESOLVED, INVALID}
GATE_QS = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G9")
BLOCK_ORDER = (INVALID, NOT_REALIZED, NOT_COVERED, VACUOUS, UNRESOLVED)

CONSERVATIVE_READINGS = tuple(f"C-{i}" for i in range(1, 21))
DISCLOSURE_M2 = ("D-1 (audit r2 m2): `stream_events`의 wall은 클라이언트 수신 시각이다. 엔진 기록 wall과 같은 호스트 시계지만 생성 시각보다 늦다. "
                 "(3)이 거짓으로 서려면 ord 2 chunk_end 전에 생성된 token이 stop cell 기록 뒤에야 수신돼야 한다. "
                 "E2에서는 ord 2 시작부터 stop cell까지 decode가 돌지 않으므로[유도, layerchunk.py:568-578], 그러려면 수신 지연이 B 첫 chunk 시간을 넘어야 한다.")
DISCLOSURE_D2 = ("D-2: G5·V1 유효 짝의 'decode 배치 크기 1' 판독(C-2)에 쓴 A 마지막·B 첫 스트림 사건 순서도 클라이언트 수신 시각이다. "
                 "이 조건은 엔진 기록 조건(interleave_skipped_empty 증가)에 더해 짝을 좁히기만 하고 넓히지 않는다.")

DISCLOSURE_MINOR_M1 = ("m-1: G4·G6 라벨의 서버 사망·누수 FAIL은 등록 §5 G4·G6 FAIL 칸에 없는 analyzer 판독(C-5)이다. "
                      "G4·G6 arm boot는 모두 G1–G3 arm이라 GATE 라벨은 바뀌지 않는다.")
DISCLOSURE_MINOR_M2 = ("m-2: G4 서명은 server.log Prefill 줄의 (#new-seq, #new-token, #cached-token) 열로, 등록 서명(rid 집합·rid별 extend 길이)보다 거칠다. "
                      "runtime boot에서는 chunk_end.rids로 rid 수만 대조했다.")
DISCLOSURE_MINOR_M3 = ("m-3: S 요청에서 cached_tokens ≠ 0인 것은 등록(§3-1)대로 뺐고, 1건이라도 빠지면 그 질문을 PASS로 내지 않았다(INVALID, 등록보다 엄격).")
DISCLOSURE_MINOR_M4 = ("m-4: 봉인(BOOT_SHA256SUMS) 뒤 기록으로 해시가 깨진 boot는 INVALID로 처리했다. "
                      "등록 §2 목록 밖의 analyzer 무결성 판독이며 PASS 쪽으로 움직이지 않는다.")
DISCLOSURES_ALWAYS = (DISCLOSURE_MINOR_M1, DISCLOSURE_MINOR_M2, DISCLOSURE_MINOR_M3)

LEAK_RX = re.compile(r"(?i)memory leak detected|mem leak detected")
PREFILL_RX = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.(\d{1,6}))?[^\]]*\]\s*Prefill batch(?: \[\d+\])?, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)", re.M)
STRICT_MEM_NAMES = ("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE", "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY")
G6_REALIZED_CACHED = (8192, 16384)


# ====================================================================================================================== small helpers
def sha_file(p) -> str:
    return R.sha_file(p)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def read_jsonl(p) -> list:
    out = []
    try:
        for ln in Path(p).read_text(errors="replace").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    out.append({"ev": "__unparsed__", "raw": ln[:200]})
    except OSError:
        pass
    return out


def rid_of(bid: str, key: str) -> str:
    return f"lcg.{bid}.{key}.end"


def base_id(bid: str) -> str:
    return bid.split("_c")[0]


def cand_of(bid: str) -> int:
    m = re.search(r"_c(\d+)$", bid)
    return int(m.group(1)) if m else 0


def expected_boot(bid: str):
    """The registered boot dict for an id (retry candidates through lcg_spec.i_candidate), None when the id is not registered."""
    plan = {b["id"]: b for b in S.make_plan()["boots"]}
    b = plan.get(base_id(bid))
    if b is None:
        return None
    c = cand_of(bid)
    if c == 0:
        return b if bid == b["id"] else None
    if not b.get("ladder") or c >= len(b["ladder"]):
        return None
    return S.i_candidate(b, c)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def lp_bits(x) -> bytes:
    return struct.pack(">d", float(x))


def request_problem(rec) -> str:
    """'' when the request completed as registered, else the reason (C-17)."""
    if rec is None:
        return "record missing"
    if rec.get("error") is not None:
        return f"error: {str(rec['error'])[:120]}"
    if rec.get("http_status") != 200:
        return f"http_status {rec.get('http_status')}"
    if rec.get("finish") != "length":
        return f"finish {rec.get('finish')!r}"
    ids, lp, n = rec.get("out_ids"), rec.get("lp"), rec.get("max_new")
    if not isinstance(ids, list) or not isinstance(lp, list):
        return "out_ids / lp missing"
    if len(ids) != n or len(lp) != n:
        return f"{len(ids)} ids / {len(lp)} lp != max_new {n}"
    if not all(isinstance(t, int) and not isinstance(t, bool) for t in ids):
        return "non-int output id"
    if not all(_is_num(x) for x in lp):
        return "non-numeric logprob"
    return ""


def outputs_equal(a, b):
    """(equal, why) for two complete records (sec 4): token ids equal AND every output-token logprob bitwise equal."""
    if a.get("out_ids") != b.get("out_ids"):
        i = next((j for j, (x, y) in enumerate(zip(a["out_ids"], b["out_ids"])) if x != y), min(len(a["out_ids"]), len(b["out_ids"])))
        return False, f"token ids differ at {i}"
    for j, (x, y) in enumerate(zip(a["lp"], b["lp"])):
        if lp_bits(x) != lp_bits(y):
            return False, f"logprob bits differ at {j}"
    if len(a["lp"]) != len(b["lp"]):
        return False, "logprob lengths differ"
    return True, ""


def parse_log_stamp(day: str, frac) -> float:
    t = timegm(time.strptime(day, "%Y-%m-%d %H:%M:%S"))
    if frac:
        t += int(frac) / (10 ** len(frac))
    return float(t)


# ====================================================================================================================== boot loading
class Boot:
    def __init__(self, bid: str, run: int, d: Path):
        self.id, self.run, self.dir = bid, run, d
        self.result = read_json(d / "result.json", {}) or {}
        self.reqs = read_jsonl(d / "requests.jsonl")
        self.recs = read_jsonl(d / "layerchunk.jsonl")
        self.jsonl_exists = (d / "layerchunk.jsonl").exists()
        try:
            self.log = (d / "server.log").read_text(errors="replace")
        except OSError:
            self.log = ""
        self.env = read_json(d / "env_registered.json", None)
        self.pins = read_json(d / "server_args_pinned.json", {}) or {}
        self.substrate = read_json(d / "substrate_boot.json", []) or []
        self.by_key = {}
        for q in self.reqs:
            self.by_key.setdefault(q.get("key"), []).append(q)
        self.exp = expected_boot(bid)
        st = self.result.get("status")
        self.status = st
        self.has_boot_rec = any(r.get("ev") == "boot" for r in self.recs)
        died_boot = st == "BOOT_FAIL" and str(self.result.get("reason", "")).startswith("DIED") and self.has_boot_rec
        self.dead = st == "DEAD" or died_boot or (self.result.get("alive_at_end") is False and st not in ("BOOT_FAIL", "CONFIG_ABORT", "ERROR", "TERMINATED", None))
        self.leak_hits = len(LEAK_RX.findall(self.log))
        self.problems = self._validity()
        self.valid = not self.problems

    def _validity(self) -> list:
        p = []
        if self.exp is None:
            return [f"boot id {self.id} is not registered"]
        st = self.status
        if st is None:
            p.append("result.json missing or without status")
        elif st in ("BOOT_FAIL", "CONFIG_ABORT", "ERROR", "TERMINATED"):
            p.append(f"status {st}: {str(self.result.get('reason', ''))[:160]}")
        elif st == "INCOMPLETE":
            p.append(f"status INCOMPLETE: {str(self.result.get('reason', ''))[:160]}")
        v = self.result.get("validity")
        if st not in ("BOOT_FAIL", "CONFIG_ABORT", "ERROR", "TERMINATED", None):
            if not isinstance(v, dict):
                p.append("harness validity missing")
            elif not v.get("valid"):
                p += [f"harness: {x}" for x in v.get("problems", [])] or ["harness validity false"]
            # analyzer re-check of the sec 2 rule on the raw files (probe = whatever the harness found: its probe problem, if any, is already in v)
            tree = "/__probe_not_rechecked__"
            again = R.boot_validity(self.exp, self.log, self.recs, tree + "/x", tree, self.dead, self.jsonl_exists)
            p += [f"recheck: {x}" for x in again["problems"] if "sglang.__file__" not in x]
        p += self._env_problems()
        if not (self.dir / "DONE").exists():
            p.append("DONE missing")
        elif R.verify_sums(self.dir, R.BOOT_SUMS):
            p.append("BOOT_SHA256SUMS: " + "; ".join(R.verify_sums(self.dir, R.BOOT_SUMS))[:200])
        return p

    def _env_problems(self) -> list:
        e = self.env
        if self.status in ("BOOT_FAIL", "CONFIG_ABORT", "ERROR", "TERMINATED") and e is None:
            return []
        if not isinstance(e, dict):
            return ["env_registered.json missing"]
        p = [f"env: {n} present (leak check not guaranteed on)" for n in STRICT_MEM_NAMES if n in e]
        for k, v in S.SERVER_ENV_REGISTERED.items():
            if e.get(k) != v:
                p.append(f"env: {k}={e.get(k)!r} != registered {v!r}")
        own = {k: v for k, v in e.items() if k.startswith(S.ENV_PREFIX) or k == S.ENV_ON}
        want = {k: v for k, v in S.boot_server_env(self.exp).items() if k.startswith(S.ENV_PREFIX) or k == S.ENV_ON}
        own.pop(S.ENV_LOG, None)
        if own != want:
            p.append(f"env: boot's own PDMUX_LAYERCHUNK* {sorted(own.items())} != plan {sorted(want.items())}")
        if self.exp["runtime"] is not None and S.ENV_LOG not in e:
            p.append(f"env: {S.ENV_LOG} absent on a runtime boot")
        return p

    # ---- request helpers
    def recs_of(self, key):
        return self.by_key.get(key, [])

    def walls_of_chunks(self):
        """[(first cell wall, chunk_end wall, ord)] of every chunk of the boot."""
        first = {}
        out = []
        for r in self.recs:
            if r.get("ev") == "cell" and r.get("ord") not in first:
                first[r.get("ord")] = r.get("wall")
            if r.get("ev") == "chunk_end":
                out.append((first.get(r.get("ord")), r.get("wall"), r.get("ord")))
        return out

    def max_counter(self, name) -> int:
        return max((int((r.get("c") or {}).get(name, 0) or 0) for r in self.recs if isinstance(r.get("c"), dict)), default=0)

    def any_request_error(self, exempt=()):
        return [(q.get("key"), request_problem(q)) for q in self.reqs if q.get("key") not in exempt and request_problem(q)]


def load_boots(raw: Path):
    """{id: [Boot per run, by run number]}."""
    out = {}
    bd = raw / "boots"
    if bd.is_dir():
        for d in sorted(bd.iterdir()):
            m = re.match(r"^(.+)\.r(\d+)$", d.name)
            if d.is_dir() and m:
                out.setdefault(m.group(1), []).append(Boot(m.group(1), int(m.group(2)), d))
    for v in out.values():
        v.sort(key=lambda b: b.run)
    return out


# ====================================================================================================================== integrity (C-15)
def verify_raw_sums(raw: Path) -> list:
    p = raw / "SHA256SUMS"
    if not p.exists():
        return ["SHA256SUMS missing"]
    bad, listed = [], set()
    for ln in p.read_text().splitlines():
        if not ln.strip():
            continue
        h, _, rel = ln.partition("  ")
        rel = rel[2:] if rel.startswith("./") else rel
        listed.add(rel)
        f = raw / rel
        if not f.is_file():
            bad.append(f"{rel} missing")
        elif sha_file(f) != h:
            bad.append(f"{rel} sha mismatch")
    return bad


def integrity(raw: Path, boots: dict) -> dict:
    prob, notes = [], []
    bad = verify_raw_sums(raw)
    if bad:
        prob.append("raw SHA256SUMS: " + "; ".join(bad[:8]) + (f" (+{len(bad) - 8})" if len(bad) > 8 else ""))
    plan = read_json(raw / "PLAN.json")
    want = S.plan_sha(S.make_plan())
    if not plan or plan.get("plan_sha") != want:
        prob.append(f"PLAN.json plan_sha {(plan or {}).get('plan_sha')} != registered {want}")
    seal = raw / "harness_seal_sha256.txt"
    seal_file = HERE / "LCG_HARNESS_SHA256"
    if not seal.exists():
        prob.append("harness_seal_sha256.txt missing (not a sealed Job)")
    elif not seal_file.exists() or seal.read_text().strip() != sha_file(seal_file):
        prob.append("harness_seal_sha256.txt != sha256 of LCG_HARNESS_SHA256 in this checkout")
    rd = read_json(raw / "RUN_DONE.json")
    if not rd:
        prob.append("RUN_DONE.json missing")
    else:
        if rd.get("status") in ("CONFIG_ABORT", "TERMINATED", "PLAN_CHANGED", "RESUME_MISMATCH"):
            prob.append(f"RUN_DONE status {rd.get('status')}: {rd.get('config_abort')}")
        if rd.get("carried") or rd.get("boots_filter"):
            prob.append("carried-over boots or a boot subset (rev1.3 disclosure #18: labels come from one Job only)")
        if any(r.get("skipped_done") for r in rd.get("boots", [])):
            prob.append("RUN_DONE lists skipped (carried) boots")
    if (raw / "origin_jobs").exists():
        prob.append("origin_jobs/ present: carried boots are ignored by this analyzer")
    for bid, runs in boots.items():
        if len(runs) > 1:
            prob.append(f"boot {bid} has {len(runs)} runs")
        if expected_boot(bid) is None:
            prob.append(f"unregistered boot dir {bid}")
    missing = [b for b in S.EXPECTED_BOOT_IDS if b not in boots]
    if missing:
        prob.append(f"registered boots without a run dir: {missing}")
    subs = set()
    for runs in boots.values():
        for b in runs:
            for row in b.substrate:
                for line in row.get("rows", []) if isinstance(row, dict) else []:
                    f = [x.strip() for x in str(line).split(",")]
                    if len(f) >= 2:
                        subs.add((f[0], f[1], row.get("host")))
    if len({s[0] for s in subs}) > 1 or len({s[1] for s in subs}) > 1 or len({s[2] for s in subs}) > 1:
        prob.append(f"substrate differs across boots (uuid / driver / host): {sorted(subs)[:6]}")
    if not subs:
        prob.append("no substrate rows recorded")
    pins = [(bid, json.dumps((b.pins or {}).get("pins"), sort_keys=True)) for bid, runs in boots.items() for b in runs if b.pins.get("pins") is not None]
    if len({p for _, p in pins}) > 1:
        prob.append("pinned server_args differ across boots")
    envsrc = {(b.env or {}).get("__source") for runs in boots.values() for b in runs if isinstance(b.env, dict)}
    if envsrc - {"proc_environ"}:
        notes.append(f"env dump source(s) {sorted(str(x) for x in envsrc)}: 'passed' = the dict given to the server, not /proc/<pid>/environ")
    return {"ok": not prob, "problems": prob, "notes": notes}


# ====================================================================================================================== question bookkeeping
class Q:
    """Evidence of one question: FAIL items (with a kind so G0 BASELINE_UNSTABLE can demote output mismatches only), non-PASS blocks, judged pairs, descriptive comparisons."""

    def __init__(self, name):
        self.name, self.fails, self.blocks, self.judged, self.descriptive, self.notes = name, [], [], 0, [], []

    def fail(self, kind, detail):
        self.fails.append({"kind": kind, "detail": detail})

    def block(self, label, detail):
        assert label in G_LABELS, label
        self.blocks.append({"label": label, "detail": detail})

    def label(self) -> str:
        if self.fails:
            return FAIL
        for lab in BLOCK_ORDER:
            if any(b["label"] == lab for b in self.blocks):
                return lab
        if self.judged == 0:
            return UNRESOLVED
        return PASS

    def as_dict(self):
        lab = self.label()
        return {"label": lab, "fails": self.fails, "blocks": self.blocks, "n_judged_pairs": self.judged, "descriptive": self.descriptive, "notes": self.notes,
                "why_empty": "no judged pair (C-1)" if (lab == UNRESOLVED and not self.blocks and not self.fails) else None}


class Ctx:
    def __init__(self, raw: Path):
        self.raw = raw
        self.all = load_boots(raw)
        self.boots = {bid: runs[0] for bid, runs in self.all.items()}            # run 1; extra runs are an integrity problem and add FAIL evidence below
        self.disclosures = []

    def b(self, bid):
        return self.boots.get(bid)

    def runs(self, bid):
        return self.all.get(bid, [])


def compare_pair(q: Q, arm: Boot, akey: str, ref: Boot, rkey: str, judged=True, arm_valid=None, kind="mismatch") -> dict:
    """Compare every arm record of akey with the reference record(s) of rkey.  judged=False -> descriptive only.  Returns the comparison entry."""
    ent = {"arm": arm.id if arm else None, "akey": akey, "ref": ref.id if ref else None, "rkey": rkey, "judged": judged}
    if arm is None or ref is None:
        ent["result"] = "missing boot"
        if judged:
            q.block(UNRESOLVED, f"{akey}: boot missing (C-1)")
        else:
            q.descriptive.append(ent)
        return ent
    ars, rrs = arm.recs_of(akey), ref.recs_of(rkey)
    if not ars or not rrs:
        ent["result"] = f"record missing ({'arm' if not ars else 'reference'})"
        if judged:
            q.block(UNRESOLVED, f"{arm.id}:{akey} vs {ref.id}:{rkey}: registered pair missing (C-1)")
        else:
            q.descriptive.append(ent)
        return ent
    rp = [request_problem(r) for r in rrs]
    if any(rp):
        ent["result"] = f"reference request problem: {next(x for x in rp if x)}"
        if judged:
            q.block(UNRESOLVED, f"{ref.id}:{rkey} reference unusable: {next(x for x in rp if x)}")
        else:
            q.descriptive.append(ent)
        return ent
    if any(a.get("prompt_sha") != rrs[0].get("prompt_sha") or a.get("max_new") != rrs[0].get("max_new") for a in ars):
        ent["result"] = "prompt / max_new differ between arm and reference (harness defect)"
        if judged:
            q.block(INVALID, f"{arm.id}:{akey} vs {ref.id}:{rkey}: different prompt")
        else:
            q.descriptive.append(ent)
        return ent
    res = []
    for a in ars:
        ap = request_problem(a)
        if ap:
            res.append(("error", ap))
            continue
        for r in rrs:
            eq, why = outputs_equal(a, r)
            res.append(("equal", "") if eq else ("differ", why))
    ent["results"] = res
    ent["result"] = "equal" if all(x[0] == "equal" for x in res) else ("differ" if any(x[0] == "differ" for x in res) else "error")
    if not judged:
        q.descriptive.append(ent)
        return ent
    for st, why in res:
        if st == "differ":
            q.fail(kind, f"{arm.id}:{akey} vs {ref.id}:{rkey}: {why}" + ("" if arm_valid is not False else " (INVALID boot: FAIL evidence counts)"))
        elif st == "error":
            q.fail("request_error", f"{arm.id}:{akey}: {why}")
    if ent["result"] == "equal":
        if not ref.valid or ref.dead:
            q.block(UNRESOLVED, f"{ref.id}: reference boot {'dead' if ref.dead else 'INVALID'}; equal pair {akey} counts 0")
        elif arm_valid is False:
            q.block(INVALID, f"{arm.id}: boot INVALID, its equal pair {akey} counts 0")
        else:
            q.judged += 1
    return ent


def boot_gate(q: Q, b: Boot, bid: str, why_scene: str):
    """Boot-level evidence shared by every question with a scene on the boot: missing / death / leak / invalid (C-5, C-6)."""
    if b is None:
        q.block(UNRESOLVED, f"{bid}: no run dir ({why_scene})")
        return False
    if b.dead:
        q.fail("death", f"{bid}: server died ({b.status}: {str(b.result.get('reason', ''))[:160]})")
    if b.leak_hits:
        q.fail("leak", f"{bid}: {b.leak_hits} leak error line(s) in server.log")
    if not b.valid:
        q.block(INVALID, f"{bid}: " + "; ".join(b.problems)[:400])
    return b.valid


def extra_run_evidence(ctx: Ctx, q: Q, bid: str):
    """Runs r2.. of a boot (never in a sealed Job): their deaths / leaks still count as FAIL (FAIL is never erased by a re-run)."""
    for b in ctx.runs(bid)[1:]:
        if b.dead:
            q.fail("death", f"{bid}.r{b.run}: server died")
        if b.leak_hits:
            q.fail("leak", f"{bid}.r{b.run}: leak error line(s)")


def request_errors(q: Q, b: Boot, keys, exempt=()):
    for k in keys:
        if k in exempt:
            continue
        for r in b.recs_of(k):
            pr = request_problem(r)
            if pr:
                q.fail("request_error", f"{b.id}:{k}: {pr}")


# ====================================================================================================================== registered keys
def s_keys():
    return [f"S:{L}:{j}" for L in S.S_LENGTHS for j in range(S.S_REPS)] + [f"S:{L}:0" for L in S.S_EXTRA]


def m_keys(rep=None):
    reps = range(S.M_REPS) if rep is None else [rep]
    return [f"M:{r}:{i}" for r in reps for i in range(S.M_SHORT_N + 1)]


def ref_keys():
    return [f"REF:{k}" for k, _, _ in S.u_reference_requests()]


def u_keys():
    return ["G6:cold", "G6:second"] + s_keys() + m_keys() + ref_keys()


# ====================================================================================================================== G4 signature (C-3)
def m_signature(b: Boot, rep: int):
    """(signature tuple, why) of M repetition rep on boot b; signature None when unreadable."""
    rs = [r for k in m_keys(rep) for r in b.recs_of(k)]
    if not rs:
        return None, "no M records"
    t0 = min(r.get("t_send_wall") or math.inf for r in rs)
    t1 = max(r.get("t_end_wall") or -math.inf for r in rs)
    if not (math.isfinite(t0) and math.isfinite(t1)):
        return None, "no client walls"
    lo, hi = t0 - 0.001, t1 + 0.001
    lines = []
    for m in PREFILL_RX.finditer(b.log):
        t = parse_log_stamp(m.group(1), m.group(2))
        if m.group(2) is None:
            return None, "server.log stamp without ms (SGLANG_LOG_MS not applied)"
        if lo <= t <= hi:
            lines.append((int(m.group(3)), int(m.group(4)), int(m.group(5))))
    if not lines:
        return None, "no Prefill batch line in the M window"
    if b.exp and b.exp["runtime"] is not None:
        ces = [r for r in b.recs if r.get("ev") == "chunk_end" and lo <= float(r.get("wall") or -1) <= hi]
        if len(ces) != len(lines) or any(len(c.get("rids") or []) != ln[0] for c, ln in zip(ces, lines)):
            return None, "RECORD DEFECT: " + f"chunk_end records in the window ({[len(c.get('rids') or []) for c in ces]}) disagree with the Prefill lines ({[x[0] for x in lines]})"
        rids = set(rid_of(b.id, k) for k in m_keys(rep))
        if any(not set(c.get("rids") or []) <= rids for c in ces):
            return None, "RECORD DEFECT: a chunk_end in the M window carries a rid outside this repetition"
    return tuple(lines), ""


# ====================================================================================================================== G5 / V1 helpers (C-2)
def i_realization(b: Boot, mutated: bool) -> dict:
    p = b.exp["params"]
    k, l, D = p["k"], p["l"], p["D"]
    force_ord = S.FORCE_ORD0 + k
    brid, arid = rid_of(b.id, "I:B"), rid_of(b.id, "I:A")
    part = R.real_i(b.recs, force_ord, k, brid, mutated=mutated)
    why = list(part["why"])
    stop = next((r for r in b.recs if r.get("ev") == "cell" and r.get("ord") == force_ord and "stop" in r), None)
    if stop is not None and (stop.get("b") != l or stop.get("stop") != D):
        why.append(f"stop cell b={stop.get('b')} stop={stop.get('stop')} != registered l={l} D={D}")
    ledger = ((b.result.get("realization") or {}).get("parts") or {}).get("I") or {}
    if ledger.get("realized") is not True:
        why.append("harness ledger does not record the window as realized")
    realized = not why
    # decode batch size 1 (C-2)
    bw = []
    ces = [r for r in b.recs if r.get("ev") == "chunk_end"]
    if any(len(c.get("rids") or []) != 1 for c in ces):
        bw.append("a chunk_end with != 1 rid")
    others = {x for c in ces for x in (c.get("rids") or [])} - {arid, brid}
    if len(others) > 1 or (len(ces) >= 1 and ces[0].get("rids") and ces[0]["rids"][0] in (arid, brid)):
        bw.append(f"chunk_end rids beyond warm-up, A, B: {sorted(others)[:4]}")
    if len(ces) < 2 or (ces[1].get("rids") or [None])[0] != arid:
        bw.append("chunk_end #2 is not A")
    ar, br = b.recs_of("I:A"), b.recs_of("I:B")
    if len(ar) != 1 or request_problem(ar[0]) or ar[0].get("completion_tokens") != p["nA"]:
        bw.append("A record incomplete")
    if len(br) != 1 or request_problem(br[0]):
        bw.append("B record incomplete")
    if not bw:
        aev, bev = ar[0].get("stream_events") or [], br[0].get("stream_events") or []
        a_last = max((w for w, n in aev if n >= p["nA"]), default=None)
        b_first = min((w for w, n in bev if n >= 1), default=None)
        if a_last is None or b_first is None or not a_last < b_first:
            bw.append("A's last stream event is not before B's first (client receive order)")
    return {"realized": realized, "why": why, "batch1": realized and not bw, "batch1_why": bw, "force_ord": force_ord, "k": k, "l": l, "D": D, "nA": p["nA"]}


def v1_death_path(b: Boot) -> dict:
    """PREREG rev1.3 sec 0-rev1.3 (a), the four conditions (C-13)."""
    p = b.exp["params"]
    assert p["k"] == 1 and S.FORCE_ORD0 == 2, "the registered rule names ord 2 / ord 3 for VR (k = 1)"
    D = p["D"]
    brid, arid = rid_of(b.id, "I:B"), rid_of(b.id, "I:A")
    ces = [r for r in b.recs if r.get("ev") == "chunk_end"]
    pre = R._pre_b_count(b.recs, brid)
    ce2 = next((r for r in ces if r.get("ord") == 2 and set(r.get("rids") or []) == {brid}), None)
    c1 = pre == 2 and ce2 is not None
    stop_i = next((i for i, r in enumerate(b.recs) if r.get("ev") == "cell" and r.get("ord") == 3 and r.get("b") == p["l"] and r.get("stop") == D), None)
    stop = b.recs[stop_i] if stop_i is not None else None
    c2 = stop is not None
    c3 = False
    why3 = ""
    ar = b.recs_of("I:A")
    if c1 and c2 and ar:
        ev = ar[0].get("stream_events") or []
        before = [n for w, n in ev if w < float(ce2["wall"])]
        after = [n for w, n in ev if w > float(stop["wall"])]
        c3 = bool(before) and bool(after) and max(after) > before[-1]
        why3 = f"before={before[-1] if before else None} after_max={max(after) if after else None}"
    elif not ar:
        why3 = "A record missing"
    c4 = False
    if c2:
        later = [r for i, r in enumerate(b.recs) if r.get("ev") == "cell" and r.get("ord") == 3 and (i > stop_i or float(r.get("wall") or 0) > float(stop["wall"]))]
        c4 = not later
    return {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c3_detail": why3, "all": c1 and c2 and c3 and c4}


# ====================================================================================================================== questions
def q_g0(ctx: Ctx) -> Q:
    q = Q("G0")
    u1, u2 = ctx.b("U1"), ctx.b("U2")
    for bid, b in (("U1", u1), ("U2", u2)):
        if b is None:
            q.block(UNRESOLVED, f"{bid} missing")
        else:
            if b.dead:
                q.block(UNRESOLVED, f"{bid}: server died")
            if b.leak_hits:
                q.block(UNRESOLVED, f"{bid}: leak lines")
            if not b.valid:
                q.block(UNRESOLVED, f"{bid}: " + "; ".join(b.problems)[:300])
    mism = []
    if u1 and u2:
        paired_reps = set()
        for rep in range(S.M_REPS):                                                    # R-1: a U1 / U2 M repetition is a pair only with equal readable signatures (C-3)
            s1, w1 = m_signature(u1, rep)
            s2, w2 = m_signature(u2, rep)
            if s1 is not None and s2 is not None and s1 == s2:
                paired_reps.add(rep)
            else:
                q.notes.append(f"M rep {rep}: U1 / U2 signature {'unreadable' if (s1 is None or s2 is None) else 'differ'} ({w1 or w2}); not paired, outputs descriptive (C-3)")
        unpaired_m = {k for rep in range(S.M_REPS) if rep not in paired_reps for k in m_keys(rep)}
        for k in u_keys():
            if k in unpaired_m:
                pu = [request_problem(x) for x in u2.recs_of(k) + u1.recs_of(k)]   # audit r2: a U request error is FAIL evidence even on an unpaired rep (PREREG §4)
                if any(pu):
                    q.block(UNRESOLVED, f"{k}: U request problem {next(x for x in pu if x)} (unpaired rep)")
                compare_pair(q, u2, k, u1, k, judged=False)
                continue
            a, r = u2.recs_of(k), u1.recs_of(k)
            if not a or not r:
                q.block(UNRESOLVED, f"{k}: U1 / U2 record missing (C-1)")
                continue
            pa, pr_ = [request_problem(x) for x in a], [request_problem(x) for x in r]
            if any(pa) or any(pr_):
                q.block(UNRESOLVED, f"{k}: U request problem {next(x for x in pa + pr_ if x)}")
                continue
            ok = True
            for x in a:
                for y in r:
                    eq, why = outputs_equal(x, y)
                    if not eq:
                        ok = False
                        mism.append(f"{k}: {why}")
            if ok:
                q.judged += 1
    q.mismatches = mism
    return q


def g0_label(q: Q) -> str:
    if q.mismatches:
        return BASELINE_UNSTABLE
    if q.blocks or q.judged == 0:
        return UNRESOLVED
    return PASS


def s_scene(q: Q, arm: Boot, ref: Boot, keys):
    """S pairs with the sec 3-1 cached_tokens = 0 exclusion (C-16)."""
    for k in keys:
        ex = [x for x in (arm.recs_of(k) if arm else []) + (ref.recs_of(k) if ref else []) if x.get("cached_tokens") not in (0, None) and k.startswith("S:")]
        if ex:
            q.block(INVALID, f"{k}: cached_tokens != 0 on {sorted({x.get('boot') for x in ex})} -> excluded from S (sec 3-1)")
            compare_pair(q, arm, k, ref, k, judged=False)
            continue
        compare_pair(q, arm, k, ref, k, judged=True, arm_valid=arm.valid if arm else None)


def m_scene(q: Q, arm: Boot, ref: Boot):
    """Signature-matched M pairs (G4 rule, C-3); request errors of the arm's M records are FAIL whatever the signature."""
    if arm is None or ref is None:
        q.block(UNRESOLVED, "M: boot missing")
        return
    request_errors(q, arm, m_keys())
    for rep in range(S.M_REPS):
        sa, wa = m_signature(arm, rep)
        sr, wr = m_signature(ref, rep)
        if sa is None or sr is None:
            q.notes.append(f"{arm.id} M rep {rep}: signature unreadable ({wa or wr}); not paired")
            for w, who in ((wa, arm.id), (wr, ref.id)):
                if w.startswith("RECORD DEFECT"):
                    q.block(UNRESOLVED, f"{who} M rep {rep}: engine records and server.log disagree on the batch signature (C-3): {w[:200]}")
            for k in m_keys(rep):
                compare_pair(q, arm, k, ref, k, judged=False)
            continue
        if sa != sr:
            q.notes.append(f"{arm.id} M rep {rep}: signature {list(sa)} != {ref.id} {list(sr)}; not paired")
            for k in m_keys(rep):
                compare_pair(q, arm, k, ref, k, judged=False)
            continue
        for k in m_keys(rep):
            compare_pair(q, arm, k, ref, k, judged=True, arm_valid=arm.valid)


def q_g123(ctx: Ctx, name: str, arms, ref_id="U1", full=False) -> Q:
    q = Q(name)
    ref = ctx.b(ref_id)
    if ref is None:
        q.block(UNRESOLVED, f"reference {ref_id} missing")
    for bid in arms:
        arm = ctx.b(bid)
        boot_gate(q, arm, bid, name)
        extra_run_evidence(ctx, q, bid)
        if arm is None:
            continue
        request_errors(q, arm, ["G6:cold"] + s_keys() + (["G6:second"] if full else []))
        compare_pair(q, arm, "G6:cold", ref, "G6:cold", arm_valid=arm.valid)
        s_scene(q, arm, ref, s_keys())
        if full:
            compare_pair(q, arm, "G6:second", ref, "G6:second", arm_valid=arm.valid)
            m_scene(q, arm, ref)
    return q


def q_g4(ctx: Ctx, ref_id="U1", arms=("A0", "A56", "A3", "A1")) -> Q:
    q = Q("G4")
    ref = ctx.b(ref_id)
    for bid in arms:
        arm = ctx.b(bid)
        boot_gate(q, arm, bid, "G4")
        extra_run_evidence(ctx, q, bid)
        if arm is None:
            continue
        m_scene(q, arm, ref)
    if q.judged == 0 and not q.fails:
        q.block(NOT_REALIZED, "no signature-matched M pair (sec 3-3: 짝 0 -> INCONCLUSIVE(NOT_REALIZED))")
    return q


def q_g6(ctx: Ctx, ref_id="U1", arms=("A0", "A56", "A3", "A1")) -> Q:
    q = Q("G6")
    ref = ctx.b(ref_id)
    rsec = (ref.recs_of("G6:second") if ref else [])
    rc = rsec[0].get("cached_tokens") if rsec else None
    if ref is None or not rsec:
        q.block(UNRESOLVED, f"{ref_id} G6 second missing")
    elif rc not in G6_REALIZED_CACHED:
        q.block(NOT_REALIZED, f"{ref_id} second cached_tokens {rc} not in {G6_REALIZED_CACHED} (chunk-boundary node not read)")
    for bid in arms:
        arm = ctx.b(bid)
        boot_gate(q, arm, bid, "G6")
        extra_run_evidence(ctx, q, bid)
        if arm is None:
            continue
        request_errors(q, arm, ["G6:second"])
        for a in arm.recs_of("G6:second"):
            if rsec and a.get("cached_tokens") != rc:
                q.fail("cached_divergence", f"{bid}: second cached_tokens {a.get('cached_tokens')} != {ref_id} {rc} (radix content divergence, concealment (c))")
        compare_pair(q, arm, "G6:second", ref, "G6:second", arm_valid=arm.valid)
    return q


def q_g5(ctx: Ctx, v1_missed: bool) -> Q:
    q = Q("G5")
    ref = ctx.b("U1")
    covered = {"l13_A1": False, "l14": False, "l15": False, "l42_A3": False, "k3": False}
    pat = S.HYBRID_PATTERN
    kinds_ok = pat[13] == "M" and pat[14] == "*" and pat[15] != "*"
    rows = []
    for plan_name, cells, prefix in (("every:1", S.I_A1_CELLS, "IA1"), ("14,28,42", S.I_A3_CELLS, "IA3")):
        for k, l in cells:
            bid0 = f"{prefix}_k{k}_l{l}"
            row = {"cell": bid0, "candidates": []}
            for c in range(len(S.I_LADDER)):
                bid = bid0 if c == 0 else f"{bid0}_c{c}"
                b = ctx.b(bid)
                if b is None:
                    q.block(UNRESOLVED, f"{bid}: no run dir" + ("" if c == 0 else " (the previous candidate ran OK and was not realized: the ladder did not finish)"))
                    break
                boot_gate(q, b, bid, "G5")
                extra_run_evidence(ctx, q, bid)
                request_errors(q, b, ["I:A", "I:B"])
                rz = i_realization(b, mutated=False)
                ctx.disclosures.append(DISCLOSURE_D2)                                 # R-3: C-2's stream-order condition was read
                ent = {"boot": bid, "realized": rz["realized"], "why": rz["why"], "batch1": rz["batch1"], "batch1_why": rz["batch1_why"], "valid": b.valid}
                row["candidates"].append(ent)
                judged = rz["realized"] and rz["batch1"]
                n0, f0 = q.judged, len(q.fails)
                ea = compare_pair(q, b, "I:A", ref, f"REF:IA{rz['nA']}", judged=judged, arm_valid=b.valid)
                eb = compare_pair(q, b, "I:B", ref, "REF:IB", judged=judged, arm_valid=b.valid)
                ent["A"], ent["B"] = ea.get("result"), eb.get("result")
                if judged and b.valid and not b.dead and ea.get("result") == "equal" and eb.get("result") == "equal" and len(q.fails) == f0 and kinds_ok:
                    if plan_name == "every:1" and l == 13 and pat[l] == "M":
                        covered["l13_A1"] = True
                    if l == 14 and pat[l] == "*":
                        covered["l14"] = True
                    if l == 15 and pat[l - 1] == "*":
                        covered["l15"] = True
                    if plan_name == "14,28,42" and l == 42 and "*" not in pat[42:56]:
                        covered["l42_A3"] = True
                    if k == S.B_CHUNKS - 1:
                        covered["k3"] = True
                if rz["realized"] or b.dead or b.status != "OK":
                    break                                                  # the ladder stops at a realized / dead / not-OK candidate (runner.next_candidate)
            rows.append(row)
    q.notes.append({"cells": rows, "coverage": covered})
    if q.judged == 0 and not q.fails:
        q.block(NOT_REALIZED, "no valid pair (sec 3-2 conditions + C-2)")
    for item, ok in covered.items():
        if not ok:
            q.block(NOT_COVERED, f"coverage item {item} not met")
    if v1_missed:
        q.block(VACUOUS, "V1 MISSED -> G5 INCONCLUSIVE(VACUOUS)")
    return q


def q_g7(ctx: Ctx) -> Q:
    q = Q("G7")
    ref = ctx.b("U1")
    a1, iab = ctx.b("A1"), ctx.b("IAB")
    # (a)
    boot_gate(q, a1, "A1", "G7(a)")
    extra_run_evidence(ctx, q, "A1")
    if a1 is not None:
        request_errors(q, a1, ["ABA:resend", "PA:after"])
        sr = (a1.result.get("scene_results") or {}).get("ABORT_A") or {}
        rid = rid_of("A1", "ABA:abort")
        part = R.real_abort_a(a1.recs, sr.get("target_ord"), rid, S.n_cells("every:1"))
        why = list(part["why"])
        ab = a1.recs_of("ABA:abort")
        if ab:
            t_send = ab[0].get("t_send_wall")
            n_before = sum(1 for r in a1.recs if r.get("ev") == "chunk_end" and t_send is not None and float(r.get("wall") or 0) < t_send)
            if sr.get("target_ord") != n_before + 1:
                why.append(f"target_ord {sr.get('target_ord')} != chunk_end before the request + 1 = {n_before + 1}")
        else:
            why.append("ABA:abort record missing")
        ledger = ((a1.result.get("realization") or {}).get("parts") or {}).get("ABORT_A") or {}
        if ledger.get("realized") is not True:
            why.append("harness ledger: not realized")
        if why:
            q.block(NOT_REALIZED, "abort (a): " + "; ".join(why)[:300])
        rs = a1.recs_of("ABA:resend")
        cached = rs[0].get("cached_tokens") if rs else None
        realized_a = not why                                                           # R-2: unrealized cell -> its outputs are descriptive (C-11)
        if not realized_a:
            compare_pair(q, a1, "ABA:resend", ref, "REF:ABA", judged=False)
        elif cached == 0:
            compare_pair(q, a1, "ABA:resend", ref, "REF:ABA", arm_valid=a1.valid)
        elif cached is None:
            q.block(UNRESOLVED, "abort (a): resend cached_tokens missing")
        else:
            c = ref.recs_of("G6:cold") if ref else []
            s2 = ref.recs_of("G6:second") if ref else []
            if c and s2 and not request_problem(c[0]) and not request_problem(s2[0]) and outputs_equal(c[0], s2[0])[0]:
                compare_pair(q, a1, "ABA:resend", ref, "REF:ABA", arm_valid=a1.valid)
            else:
                compare_pair(q, a1, "ABA:resend", ref, "REF:ABA", judged=False)
                q.block(UNRESOLVED, "abort (a): resend cached > 0 and U1 G6 cold != second -> descriptive (C-11)")
        compare_pair(q, a1, "PA:after", ref, "REF:PA", judged=realized_a, arm_valid=a1.valid)
    # (b)
    boot_gate(q, iab, "IAB", "G7(b)")
    extra_run_evidence(ctx, q, "IAB")
    if iab is not None:
        request_errors(q, iab, ["I:A", "PB:after"])
        p = iab.exp["params"]
        part = R.real_abort_b(iab.recs, S.FORCE_ORD0 + p["k"], rid_of("IAB", "I:B"))
        why = list(part["why"])
        ledger = ((iab.result.get("realization") or {}).get("parts") or {}).get("ABORT_B") or {}
        if ledger.get("realized") is not True:
            why.append("harness ledger: not realized")
        if why:
            q.block(NOT_REALIZED, "abort (b): " + "; ".join(why)[:300])
        realized_b = not why                                                           # R-2 (C-11)
        compare_pair(q, iab, "I:A", ref, f"REF:IA{p['nA']}", judged=realized_b, arm_valid=iab.valid)
        compare_pair(q, iab, "PB:after", ref, "REF:PB", judged=realized_b, arm_valid=iab.valid)
    return q


def q_g9(ctx: Ctx) -> Q:
    q = Q("G9")
    ref = ctx.b("U1")
    b = ctx.b("A3")
    boot_gate(q, b, "A3", "G9")
    extra_run_evidence(ctx, q, "A3")
    if b is None:
        return q
    sr = (b.result.get("scene_results") or {}).get("G9")
    if not isinstance(sr, dict) or "kinds" not in sr:
        q.block(UNRESOLVED, "G9 scene result missing")
        sr = {"kinds": {}}
    rejects = {r.get("rid") for r in b.recs if r.get("ev") == S.REJECT_EV}
    ces = [r for r in b.recs if r.get("ev") == "chunk_end"]
    for kd in S.G9_KINDS:
        ukey, skey = f"G9:U:{kd}", f"G9:S:{kd}"
        urid, srid = rid_of("A3", ukey), rid_of("A3", skey)
        us = b.recs_of(ukey)
        if not us:
            q.block(UNRESOLVED, f"{ukey}: record missing")
        for u in us:
            errored = u.get("error") is not None or u.get("http_status") != 200
            if not errored:
                q.fail("unsupported_processed", f"{ukey}: processed without error (concealment (e))")
            if not u.get("sent_after_first_cell"):
                q.block(NOT_REALIZED, f"{ukey}: sent without the first cell record seen (#20)")
            if kd in S.G9_ENGINE_KINDS:
                if errored and urid not in rejects:
                    q.block(NOT_REALIZED, f"{ukey}: error response without reject_request record")
            elif urid in rejects:
                q.block(UNRESOLVED, f"{ukey}: tokenizer-refused kind has an engine reject_request record (C-12)")
        mine = [c for c in ces if srid in (c.get("rids") or [])]
        solo = len(mine) == S.B_CHUNKS and all(set(c.get("rids") or []) == {srid} for c in mine)
        request_errors(q, b, [skey])
        if solo:
            compare_pair(q, b, skey, ref, f"REF:G9S_{kd}", arm_valid=b.valid)
        else:
            compare_pair(q, b, skey, ref, f"REF:G9S_{kd}", judged=False)
            q.block(UNRESOLVED, f"{skey}: chunk_end condition (4 x rids == {{rid}}) not met -> descriptive")
    # (ii)
    fu = sr.get("flush_update") or {}
    frid = rid_of("A3", "G9:F")
    f_ords = {c.get("ord") for c in ces if frid in (c.get("rids") or [])}
    request_errors(q, b, ["G9:F"])
    compare_pair(q, b, "G9:F", ref, "REF:G9F", arm_valid=b.valid)
    if not fu or fu.get("flush_wall") is None:
        q.block(NOT_REALIZED, "flush / update: no cell record seen before sending (between_cells false)")
        if fu.get("flush_status") == 200:
            q.fail("flush_ok", "flush_cache succeeded (C-4: FAIL everywhere)")
        if fu.get("update_status") == 200:
            q.block(NOT_REALIZED, "update succeeded with no cell seen")
    else:
        fs = fu.get("flush_status")
        if fs == 200:
            q.fail("flush_ok", "flush_cache succeeded (sec 3-6: FAIL everywhere, C-4)")
        elif not any(r.get("ev") == S.REFUSE_FLUSH_EV and r.get("ord") in f_ords for r in b.recs):
            q.block(NOT_REALIZED, f"flush failure ({fs}) without a refuse_flush record on a G9:F chunk")
        us_, uw = fu.get("update_status"), fu.get("update_wall")
        refuse = [r for r in b.recs if r.get("ev") == S.REFUSE_INFLIGHT_EV]
        tied = [r for r in refuse if "UpdateWeight" in str(r.get("req", "")) and r.get("ord") in f_ords and uw is not None and float(r.get("wall") or 0) >= float(uw)]
        if us_ == 200:
            inside = uw is not None and any(f is not None and f <= uw <= e for f, e, _ in b.walls_of_chunks())
            if not refuse and not inside:
                q.block(NOT_REALIZED, "update succeeded with no refuse_inflight record and no chunk in flight at update_wall (rev1.3 (b))")
            else:
                q.fail("update_ok", "weight update succeeded" + (" while a chunk was in flight" if inside else " with a refuse_inflight record present"))
        elif us_ is None:
            q.block(NOT_REALIZED, "update not sent")
        elif not tied:
            q.block(NOT_REALIZED, f"update failure ({us_}) without a refuse_inflight record tied to the G9:F chunk (C-4)")
    return q


def q_v1(ctx: Ctx, g0_pass: bool):
    ref = ctx.b("U1")
    out = {"label": UNRESOLVED, "why": [], "candidates": [], "death_path": None}
    judged = None
    for c in range(len(S.I_LADDER)):
        bid = "VR" if c == 0 else f"VR_c{c}"
        b = ctx.b(bid)
        if b is None:
            if c == 0:
                out["why"].append("VR: no run dir")
            break
        rz = i_realization(b, mutated=True)
        out["candidates"].append({"boot": bid, "realized": rz["realized"], "why": rz["why"], "batch1": rz["batch1"], "dead": b.dead, "valid": b.valid})
        if rz["realized"] or b.dead:
            judged = (b, rz)
            break
        if b.status != "OK":
            break
    if judged is None:
        out["why"].append("no realized or dead VR candidate")
        return out
    b, rz = judged
    mut = b.max_counter("mut_reinit_skipped")
    errs = b.any_request_error()
    lab, why = UNRESOLVED, []
    if b.dead:
        if mut >= 1:
            lab, why = DETECTED, [f"{b.id}: server died, mut_reinit_skipped {mut} recorded (server error)"]
        else:
            dp = v1_death_path(b)
            out["death_path"] = dp
            ctx.disclosures.append(DISCLOSURE_M2)
            if dp["all"]:
                lab, why = DETECTED, [f"{b.id}: server died, death-path conditions (1)-(4) all hold (rev1.3 (a)) -> DETECTED(server error)"]
            else:
                lab, why = UNRESOLVED, [f"{b.id}: server died, death-path conditions {dp} -> mut_reinit_skipped = 0 -> UNRESOLVED"]
    else:
        if mut < 1:
            lab, why = UNRESOLVED, [f"{b.id}: mut_reinit_skipped = 0"]
        elif errs:
            lab, why = DETECTED, [f"{b.id}: server error {errs[:2]}"]
        elif not rz["batch1"]:
            lab, why = UNRESOLVED, [f"{b.id}: valid-pair condition not met {rz['batch1_why']} (C-13)"]
        else:
            ctx.disclosures.append(DISCLOSURE_D2)
            tmp = Q("V1")
            ea = compare_pair(tmp, b, "I:A", ref, f"REF:IA{rz['nA']}")
            eb = compare_pair(tmp, b, "I:B", ref, "REF:IB")
            out["pairs"] = [ea.get("result"), eb.get("result")]
            if tmp.blocks:
                lab, why = UNRESOLVED, [x["detail"] for x in tmp.blocks]
            elif any(f["kind"] == "mismatch" for f in tmp.fails):
                lab, why = (DETECTED, [f"{b.id}: valid-pair mismatch"]) if g0_pass else (UNRESOLVED, [f"{b.id}: valid-pair mismatch but G0 not PASS (C-7)"])
            elif tmp.fails:
                lab, why = DETECTED, [f"{b.id}: request error"]
            else:
                lab, why = MISSED, [f"{b.id}: mut_reinit_skipped {mut}, valid-pair outputs equal, no server error"]
    if lab == DETECTED and not b.valid:
        lab, why = INVALID, why + [f"{b.id} INVALID: " + "; ".join(b.problems)[:300]]
    out["label"], out["why"] = lab, out["why"] + why
    return out


def q_v2(ctx: Ctx, g0_pass: bool):
    ref = ctx.b("U1")
    b = ctx.b("VS")
    out = {"label": UNRESOLVED, "why": []}
    if b is None:
        out["why"].append("VS: no run dir")
        return out
    mut = b.max_counter("mut_stash")
    rs = ref.recs_of("G6:second") if ref else []
    rc = rs[0].get("cached_tokens") if rs else None
    sec = b.recs_of("G6:second")
    if mut < 1:
        out["why"].append("mut_stash = 0")
        return out
    if rc not in G6_REALIZED_CACHED:
        out["why"].append(f"U1 second cached_tokens {rc} not in {G6_REALIZED_CACHED}")
        return out
    if not sec or any(x.get("cached_tokens") != rc for x in sec):
        out["why"].append(f"VS second cached_tokens {[x.get('cached_tokens') for x in sec]} != U1 {rc} (C-14)")
        return out
    errs = [request_problem(x) for x in sec if request_problem(x)]
    lab = None
    if errs:
        lab, why = DETECTED, [f"second request error: {errs[0]}"]
    else:
        tmp = Q("V2")
        compare_pair(tmp, b, "G6:second", ref, "G6:second")
        if tmp.blocks:
            lab, why = UNRESOLVED, [x["detail"] for x in tmp.blocks]
        elif any(f["kind"] == "mismatch" for f in tmp.fails):
            lab, why = (DETECTED, ["second output differs"]) if g0_pass else (UNRESOLVED, ["second output differs but G0 not PASS (C-7)"])
        else:
            lab, why = MISSED, [f"mut_stash {mut}, cached {rc}, second output equal"]
    if lab == DETECTED and not b.valid:
        lab, why = INVALID, why + ["VS INVALID: " + "; ".join(b.problems)[:300]]
    out["label"], out["why"] = lab, why
    return out


def demote_for_baseline(q: Q):
    """G0 BASELINE_UNSTABLE: only output-mismatch FAILs become UNRESOLVED (registered; death / leak / refusal / cached FAILs stay)."""
    keep = [f for f in q.fails if f["kind"] != "mismatch"]
    for f in q.fails:
        if f["kind"] == "mismatch":
            q.block(UNRESOLVED, "G0 BASELINE_UNSTABLE: output mismatch demoted: " + f["detail"])
    q.fails = keep


# ====================================================================================================================== verdict
def analyze(raw) -> dict:
    raw = Path(raw)
    ctx = Ctx(raw)
    integ = integrity(raw, ctx.all)
    g0 = q_g0(ctx)
    g0l = g0_label(g0)
    g0_pass = g0l == PASS
    v1 = q_v1(ctx, g0_pass)
    v2 = q_v2(ctx, g0_pass)
    qs = {
        "G1": q_g123(ctx, "G1", ["A0"], full=True),
        "G2": q_g123(ctx, "G2", ["A56"], full=True),
        "G3": q_g123(ctx, "G3", ["A3", "A1"]),
        "G4": q_g4(ctx),
        "G5": q_g5(ctx, v1["label"] == MISSED),
        "G6": q_g6(ctx),
        "G7": q_g7(ctx),
        "G9": q_g9(ctx),
    }
    if v2["label"] == MISSED:
        qs["G6"].block(VACUOUS, "V2 MISSED -> G6 INCONCLUSIVE(VACUOUS)")
    if g0l == BASELINE_UNSTABLE:
        for q in qs.values():
            demote_for_baseline(q)
    questions = {"G0": {"label": g0l, "mismatches": g0.mismatches, "blocks": g0.blocks, "n_judged_pairs": g0.judged, "notes": g0.notes, "descriptive": g0.descriptive}}
    questions.update({k: v.as_dict() for k, v in qs.items()})
    questions["G8"] = {"label": EXCLUDED, "why": "rev1.2: excluded from the gate by user decision 2026-12-21 (6th); no label, not in the GATE"}
    questions["V1"] = v1
    questions["V2"] = v2
    labels = {k: questions[k]["label"] for k in GATE_QS}
    gate_why = []
    if any(v == FAIL for v in labels.values()):
        gate = "FAIL"
        gate_why = [f"{k} FAIL" for k, v in labels.items() if v == FAIL]
    elif g0l == PASS and all(v == PASS for v in labels.values()) and v1["label"] == DETECTED and v2["label"] == DETECTED:
        gate = "PASS"
    else:
        gate = "INCOMPLETE"
        gate_why = [f"{k} {v}" for k, v in [("G0", g0l)] + list(labels.items()) + [("V1", v1["label"]), ("V2", v2["label"])] if v not in (PASS, DETECTED)]
    if gate == "PASS" and not integ["ok"]:
        gate = "INCOMPLETE"
        gate_why = ["raw integrity (C-15): " + "; ".join(integ["problems"])[:400]]
    desc = {}
    if labels["G2"] == FAIL:
        d = {"G3": q_g123(ctx, "G3", ["A3", "A1"], ref_id="A56").as_dict(), "G4": q_g4(ctx, ref_id="A56", arms=("A0", "A3", "A1")).as_dict(),
             "G6": q_g6(ctx, ref_id="A56", arms=("A0", "A3", "A1")).as_dict()}
        for k in ("G5", "G7", "G9"):
            d[k] = {"label": UNRESOLVED, "why": "no A56 reference: the REF scene runs only on U boots (C-19)"}
        desc["a56_reference"] = {"note": "G2 FAIL -> A56-reference judgments, descriptive only, NOT in the GATE (sec 5 last line)", "questions": d}
    ctx.disclosures += list(DISCLOSURES_ALWAYS)
    if any(x.startswith("BOOT_SHA256SUMS:") for b in ctx.boots.values() for x in b.problems):
        ctx.disclosures.append(DISCLOSURE_MINOR_M4)
    for k, v in labels.items():
        assert v in G_LABELS, (k, v)
    assert g0l in G_LABELS and v1["label"] in V_LABELS and v2["label"] in V_LABELS
    return {
        "analyzer": {"version": ANALYZER_VERSION, "file": "lcg_analyze.py", "sha256": sha_file(Path(os.path.abspath(__file__))), "conservative_readings": list(CONSERVATIVE_READINGS)},
        "prereg": "PREREG_LCGATE_rev1.3_2026-12-21.html",
        "raw": str(raw),
        "integrity": integ,
        "boots": {bid: {"run": b.run, "status": b.status, "dead": b.dead, "valid": b.valid, "problems": b.problems, "leak_hits": b.leak_hits} for bid, b in sorted(ctx.boots.items())},
        "questions": questions,
        "gate": {"label": gate, "why": gate_why},
        "descriptive": desc,
        "disclosures": sorted(set(ctx.disclosures)),
    }


# ====================================================================================================================== HTML summary (Korean, only computed values)
def prereg_sentences() -> list:
    try:
        t = next(HERE.glob("PREREG_LCGATE_rev1.3_*.html")).read_text()
    except (StopIteration, OSError):
        return []
    m = re.search(r"<h2>11\..*?</h2>(.*?)<h2>", t, re.S)
    if not m:
        return []
    return [html.unescape(re.sub(r"<[^>]+>", "", x)).strip() for x in re.findall(r"<li>(.*?)</li>", m.group(1), re.S)]


def render_html(v: dict) -> str:
    e = html.escape
    rows = []
    for k in ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "V1", "V2"):
        d = v["questions"][k]
        reasons = [f["detail"] for f in d.get("fails", [])] + [f"{b['label']}: {b['detail']}" for b in d.get("blocks", [])] + list(d.get("why", []) if isinstance(d.get("why"), list) else ([d["why"]] if d.get("why") else []))
        reasons += [f"G0 불일치: {x}" for x in d.get("mismatches", [])]
        n = d.get("n_judged_pairs")
        rows.append(f"<tr><td>{e(k)}</td><td><b>{e(d['label'])}</b></td><td>{'' if n is None else e(str(n))}</td><td>{'<br>'.join(e(str(x)) for x in reasons[:12])}"
                    f"{'<br>…' if len(reasons) > 12 else ''}</td></tr>")
    integ = v["integrity"]
    disc = "".join(f"<li>{e(x)}</li>" for x in v["disclosures"]) or "<li>없음(해당 판독을 하지 않음)</li>"
    sent = "".join(f"<li>{e(x)}</li>" for x in prereg_sentences())
    desc = ""
    if v["descriptive"].get("a56_reference"):
        dd = v["descriptive"]["a56_reference"]["questions"]
        desc = "<h2>G2 FAIL에 따른 A56 기준 병기 (기술값, GATE 밖)</h2><ul>" + "".join(f"<li>{e(k)}: {e(x['label'])}</li>" for k, x in dd.items()) + "</ul>"
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>layerchunk 정확성 게이트 판정 요약</title>
<style>body{{font-family:sans-serif;max-width:1100px;margin:2em auto;line-height:1.5}}table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:4px 8px;vertical-align:top}}</style></head><body>
<h1>layerchunk 정확성 게이트 판정 요약</h1>
<p>사전등록 {e(v['prereg'])} §4–§6·§0-rev1.3 규칙을 <code>lcg_analyze.py</code>(sha256 {e(v['analyzer']['sha256'])})가 원자료에서 그대로 적용한 결과다. 이 페이지는 판정 파일(JSON)의 요약이며 새 판정을 더하지 않는다.</p>
<h2>게이트 종합: {e(v['gate']['label'])}</h2>
<p>{'<br>'.join(e(x) for x in v['gate']['why']) or '사유 없음'}</p>
<h2>질문별 라벨</h2>
<table><tr><th>질문</th><th>라벨</th><th>판정한 짝 수</th><th>근거(FAIL 항목·막힌 이유)</th></tr>{''.join(rows)}</table>
<h2>원자료 무결성 (C-15)</h2><p>{'통과' if integ['ok'] else '문제 있음 — GATE PASS는 INCOMPLETE로 내려간다'}</p><ul>{''.join(f'<li>{e(x)}</li>' for x in integ['problems'] + integ['notes'])}</ul>
{desc}
<h2>공시</h2><ul>{disc}</ul>
<h2>결과 문서에 그대로 넣을 문장 (사전등록 §11, 원문 추출)</h2><ol>{sent}</ol>
<p>판독 선택(보수적 읽기) C-1–C-20의 문언은 <code>lcg_analyze.py</code> 머리 주석에 있다. G8은 판정 제외(사용자 결정 2026-12-21 6차).</p>
</body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--html", default="")
    a = ap.parse_args(argv)
    raw = Path(a.raw)
    if not (raw / "boots").is_dir():
        print(f"no boots/ under {raw}", file=sys.stderr)
        return 2
    v = analyze(raw)
    R.dump(v, a.out)
    if a.html:
        Path(a.html).write_text(render_html(v))
    print(json.dumps({"gate": v["gate"]["label"], **{k: v["questions"][k]["label"] for k in ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G9", "V1", "V2")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
