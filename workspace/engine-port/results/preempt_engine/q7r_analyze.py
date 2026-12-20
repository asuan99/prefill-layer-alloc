#!/usr/bin/env python3
"""Analyzer of the Q7 redesign Job (closed programs c1c_fl / c2a_fl), PREREG_Q7_REDESIGN (DRAFT rev0.3 until sealed as rev1; 2026-12-20; design audits r1 / r2, harness audit r1).  Unsealed.  CPU only, stdlib only.
Investment gate, not a serving result: nothing here is a serving gain or a sign of FN / FP1 in serving.

  q7r_analyze.py analyze --raw RAW --out DIR [--g5 CG_RESULT.json]
     DIR/Q7R_RESULT.json   per program: per variant / trial realization counts, contradictions, the combined label; Q7 overall (R4); Q9 (separate label); the PREREG file + sha256; caveats C1-C4 verbatim

Reuses the SEALED G5 analyzer read-only (cg_analyze: Boot / Raw / gate_iterations / q7_gate / rec_times / client_wall_fn / timing helpers): the contradiction rules are q7_gate's, unchanged.
New here (registered sentences of PREREG sec 4 / 5, copied before any code):
  realizing iteration (sec 4), judged on timing_view-level fields only (events, request send times; never output ids / logprobs):
     c1c_fl (FP1): gate = true AND chunk_rid = the trial's FL rid AND can_pause = true AND parked_rid = None
     c2a_fl (FN) : gate = true AND chunk_rid = None AND parked_rid = None AND B >= 0.9 F(L_FL) AND (t of the iteration + boot offset) >= FL send wall
  (R5) a realizing iteration counts only if q7_gate can judge it: the iteration's own time, the next iteration's time and the boot offset all exist (not undeterminable).
  trial realized = >= 1 counted realizing iteration.  Trials with problems are excluded from realization (listed).
  (R1) a q7_gate contradiction in ANY variant / ANY trial -> FAIL (also in a variant that was not realized).  harness audit r1 #2: the contradiction check runs on EVERY trial with its problems cleared,
       trials with problems and trials of a cell that is not DONE (FAILED: its trials.json) included; a cell that is not DONE never short-circuits the combination.
  (R1, harness audit r1 #7) c1c_fl: a realizing iteration with a park event that is not (FL rid, reason "decode") is a contradiction (the engine cannot produce it; a hit = engine defect).
  (R2) PASS only on the FIRST variant in the registered order (V0, V1, V2) with >= 2 of 3 realized trials (reading registered in rev0.3: "first variant with >= 2 realized trials";
       a variant with 1 realized trial is passed over).
  (R3) label = FAIL (contradiction >= 1, all variants) > PASS (selected variant realized, no contradiction) > INCONCLUSIVE(NOT_ENGAGED); computed by ONE function (combine), never overwritten.
  (R4) Q7 overall = G5 Q7 cells C1b, C3_vs_C4, R (from the G5 CG_RESULT.json) combined with the two labels here: any FAIL -> FAIL; all PASS -> PASS; else INCONCLUSIVE.
  descriptive only: FN hold_new iterations (gate = true with chunk_rid = FL rid), realization counts per variant, park events per trial.
  Q9 (harness audit r1 #1): cg_analyze.q9 on this raw dir, reported as its own label (not part of R4).
  Request records are cut to cg_analyze.ALLOWED_REQ_FIELDS before any use (harness audit r1 #9: realization structurally reads timing fields only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, os.environ.get("CG_ANALYZE_DIR", str(HERE)))
import q7r_spec as Q  # noqa: E402
import cg_analyze as A  # noqa: E402

S = Q.S
CR = A.CR
ENG = Q.ENG
LABEL = "투자 관문 · 서빙 이득 인용 금지 · Q7 재설계 (PREREG_Q7_REDESIGN)"


def fl_trials(raw, boot_id: str, program: str):
    """Trials of a closed_fl cell in closed_trials' shape (+ FL send wall, variant) and the cell state.  -> (trials, state); state "DONE", "NOT_DONE" (a FAILED / unverified cell
    whose cell.json exists: its trials are read and every trial gets a problem, so they are contradiction-checked but never realized) or "ABSENT" (no trials)."""
    cell = next((c for c in raw.cells_of("closed_fl") if c["boot"] == boot_id and c["cell"] == program), None)
    state = "DONE"
    if cell is None:
        cd = CR.cell_dir(raw.raw, boot_id, program)
        if not (cd / "cell.json").exists():
            return [], "ABSENT"
        cell = {"dir": cd, "meta": A.read_json(cd / "cell.json")}
        state = "NOT_DONE"
    meta = cell["meta"]
    boot = raw.boot(meta["boot_dir"])
    cw = A.client_wall_fn(meta["wall_ref"])
    trials = A.read_json(cell["dir"] / "trials.json") if (cell["dir"] / "trials.json").exists() else []
    recs = A.read_gz_jsonl(cell["dir"] / "requests.jsonl.gz") if (cell["dir"] / "requests.jsonl.gz").exists() else []
    by_trial = {}
    for r in recs:
        r = {k: r.get(k) for k in A.ALLOWED_REQ_FIELDS}                 # harness audit r1 #9
        by_trial.setdefault((r.get("meta") or {}).get("trial"), []).append(r)
    reg = {t["tid"]: t for t in Q.trials_of(program)}
    out = []
    for tr in trials:
        rr = by_trial.get(tr["tid"], [])
        fl = next((r for r in rr if r.get("name") == "FL"), None)
        send = A.rec_times(fl, cw)[0] if fl is not None else None
        rg = reg.get(tr["tid"])
        probs = list(tr.get("problems") or []) + ([] if rg else ["trial id not in the registered plan"]) + ([] if state == "DONE" else [f"cell not DONE ({meta.get('status')})"])
        out.append({"tid": tr["tid"], "phase": tr["phase"], "problems": probs,
                    "t0": tr.get("t0"), "events": boot.events_in(tr["events_bytes0"], tr["events_bytes1"]), "lines": boot.log_lines(tr["log_bytes0"], tr["log_bytes1"]),
                    "requests": rr, "boot": boot, "variant": rg["variant"] if rg else None, "L_FL": rg["L_FL"] if rg else None,
                    "fl_rid": fl["rid"] if fl is not None else None, "fl_send_wall": send})
    return out, state


def realizing(t: dict, arm: str, cfg: dict) -> dict:
    """Counted realizing iterations of one trial (sec 4 + R5) and the descriptive FN hold_new count."""
    off = t["boot"].offset
    n_real, n_undet, hold = 0, 0, 0
    parks_at = {}
    for e in t["events"]:
        if e.get("ev") == "park":
            parks_at.setdefault(e.get("iter"), []).append((e.get("rid"), e.get("reason")))
    park_mismatch = []
    for k, ta, tb, rec in A.gate_iterations(t["events"]):
        ch, pr = rec.get("chunk_rid"), rec.get("parked_rid")
        if arm == "FP1":
            hit = (t["fl_rid"] is not None and ch == t["fl_rid"] and rec.get("can_pause") is True and pr is None)
        else:
            if t["fl_rid"] is not None and ch == t["fl_rid"]:
                hold += 1
            b = rec.get("B")
            hit = (ch is None and pr is None and b is not None and t["L_FL"] is not None and b >= Q.FN_B_FRACTION * S.F(cfg, t["L_FL"])
                   and ta is not None and off is not None and t["fl_send_wall"] is not None and ta + off >= t["fl_send_wall"])
        if not hit:
            continue
        if arm == "FP1":                                                 # harness audit r1 #7 (registered as a contradiction in rev0.3)
            odd = [p for p in parks_at.get(k, []) if p != (t["fl_rid"], "decode")]
            if odd:
                park_mismatch.append({"tid": t["tid"], "iter": k, "what": "park at a realizing iteration is not (FL rid, decode)", "parks": odd})
        if ta is None or tb is None or off is None:                     # R5
            n_undet += 1
            continue
        n_real += 1
    return {"realizing_iters": n_real, "realizing_undeterminable": n_undet, "hold_new_iters": hold if arm == "FN" else None,
            "parks": sum(1 for e in t["events"] if e.get("ev") == "park"), "park_mismatch": park_mismatch}


def combine(variants: list) -> dict:
    """R1-R3.  variants = registered order [{variant, trials: [{tid, excluded, realized, contradictions}]}] -> {label, selected_variant, why}."""
    contra = [(v["variant"], tr["tid"], c) for v in variants for tr in v["trials"] for c in tr["contradictions"]]
    if contra:
        return {"label": "FAIL", "selected_variant": None, "why": f"{len(contra)} contradiction(s) (R1, every variant counted)", "contradictions": contra}
    for v in variants:
        n = sum(1 for tr in v["trials"] if tr["realized"])
        if n >= Q.REALIZED_TRIALS_MIN:
            return {"label": "PASS", "selected_variant": v["variant"], "why": f"first realized variant in the registered order: {n} of {len(v['trials'])} trials (R2)", "contradictions": []}
    return {"label": "INCONCLUSIVE(NOT_ENGAGED)", "selected_variant": None, "why": "no variant with >= 2 realized trials", "contradictions": []}


def program_result(raw, boot_id: str, cfg: dict) -> dict:
    prog = Q.PROGRAM[boot_id]
    arm = Q.ARM[prog]
    trials, state = fl_trials(raw, boot_id, prog)
    variants = []
    groups = [(v, vname, L) for v, (vname, L) in enumerate(Q.FL_VARIANTS)] + [(None, "unregistered", None)]
    for v, vname, L in groups:
        ts = [x for x in trials if x["variant"] == v]
        if v is None and not ts:
            continue
        rows = []
        for t in ts:
            g = A.q7_gate([dict(t, problems=[])], arm)                   # R1 on every trial, problems cleared (harness audit r1 #2)
            ex = bool(t["problems"])
            rz = realizing(t, arm, cfg)
            contra = list(g["contradictions"]) + rz["park_mismatch"]
            rows.append({"tid": t["tid"], "excluded": ex, "problems": t["problems"], "realized": (not ex) and rz["realizing_iters"] >= 1,
                         **({k: x for k, x in rz.items() if k != "park_mismatch"} if not ex else {"realizing_iters": 0, "realizing_undeterminable": 0, "hold_new_iters": None, "parks": rz["parks"]}),
                         "contradictions": contra, "q7_gate_gate_on_iterations": g["gate_on_iterations"], "q7_gate_undeterminable": g["undeterminable"]})
        variants.append({"variant": v, "name": vname, "L_FL": L, "trials": rows, "realized_trials": sum(1 for r in rows if r["realized"])})
    comb = combine(variants)
    if state != "DONE" and comb["label"] != "FAIL":
        comb = dict(comb, why=comb["why"] + f"; cell {state}")
    return {"program": prog, "arm": arm, "cell_state": state, **comb, "variants": variants}


def q7_overall(labels_here: dict, g5_path) -> dict:
    """R4."""
    g5 = {}
    if g5_path and Path(g5_path).is_file():
        q7 = json.loads(Path(g5_path).read_text()).get("Q7", {})
        g5 = {"C1b": (q7.get("C1b") or {}).get("label"), "C3_vs_C4": (q7.get("C3_vs_C4") or {}).get("label"), "R": (q7.get("R") or {}).get("label")}
    parts = dict(g5, **labels_here)
    labs = [parts.get(k) for k in ("C1b", "C3_vs_C4", "R", "C1c_fl", "C2a_fl")]
    if any(x == "FAIL" for x in labs):
        lab = "FAIL"
    elif all(x == "PASS" for x in labs):
        lab = "PASS"
    else:
        lab = "INCONCLUSIVE"
    return {"label": lab, "parts": parts, "g5_result": str(g5_path) if g5_path else None,
            "g5_result_sha256": hashlib.sha256(Path(g5_path).read_bytes()).hexdigest() if g5_path and Path(g5_path).is_file() else None,
            "sec_8_4": "Q7 조건 해제" if lab == "PASS" else "G6 제출 금지 유지"}


def analyze(raw_dir, out_dir, g5_path=None) -> dict:
    n_rev1 = len(list(ENG.glob(Q.Q7R_SEAL_PREREG_GLOB)))
    if n_rev1 > 1:                                                      # harness audit r2 N-b: never fall back to the DRAFT silently after seal
        raise SystemExit(f"q7r_analyze: {n_rev1} files match {Q.Q7R_SEAL_PREREG_GLOB}; exactly one sealed rev1 is required")
    raw = A.Raw(Path(raw_dir))
    cfg = raw.cfg
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pre = ENG / Q.prereg_path()
    res = {"label_note": LABEL, "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "prereg": Q.prereg_path(),
           "prereg_sha256": hashlib.sha256(pre.read_bytes()).hexdigest() if pre.is_file() else None, "prereg_sealed": Q.prereg_path() != Q.PREREG_DRAFT, "programs": {}}
    for bid in Q.BOOT_ORDER:
        res["programs"][Q.PROGRAM[bid]] = program_result(raw, bid, cfg)
    here = {"C1c_fl": res["programs"]["c1c_fl"]["label"], "C2a_fl": res["programs"]["c2a_fl"]["label"]}
    res["Q7"] = q7_overall(here, g5_path)
    res["Q9"] = A.q9(raw)                                                # harness audit r1 #1: its own label, not part of R4
    res["caveats"] = list(Q.CAVEATS)
    res["disclosures"] = ["C2 boot은 ITER_SYNC 0: FN 진행 중 마지막 덩어리 기술값(hold_new)은 '동기화 없음'.", "C3 대 C4의 c1c 짝은 새 구도로 다시 재지 않았다(G5 옛 구도 PASS 1짝)."]
    res["cells_not_done"] = raw.not_done
    (out / "Q7R_RESULT.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--raw", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--g5", default=str(Q.ENG / Q.G5_RESULT))
    ns = ap.parse_args(argv)
    res = analyze(ns.raw, ns.out, ns.g5 or None)
    print(json.dumps({p: r["label"] for p, r in res["programs"].items()} | {"Q7": res["Q7"]["label"], "Q9": res["Q9"]["label"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
