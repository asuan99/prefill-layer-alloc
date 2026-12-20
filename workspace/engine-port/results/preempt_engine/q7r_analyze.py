#!/usr/bin/env python3
"""Analyzer of the Q7 redesign Job (closed programs c1c_fl / c2a_fl), PREREG_Q7_REDESIGN rev0.2 (2026-12-20; design audits r1 / r2).  DRAFT, unsealed.  CPU only, stdlib only.
Investment gate, not a serving result: nothing here is a serving gain or a sign of FN / FP1 in serving.

  q7r_analyze.py analyze --raw RAW --out DIR [--g5 CG_RESULT.json]
     DIR/Q7R_RESULT.json   per program: per variant / trial realization counts, contradictions, the combined label; Q7 overall (R4); caveats C1-C4 verbatim

Reuses the SEALED G5 analyzer read-only (cg_analyze: Boot / Raw / gate_iterations / q7_gate / rec_times / client_wall_fn / timing helpers): the contradiction rules are q7_gate's, unchanged.
New here (registered sentences of PREREG sec 4 / 5, copied before any code):
  realizing iteration (sec 4), judged on timing_view-level fields only (events, request send times; never output ids / logprobs):
     c1c_fl (FP1): gate = true AND chunk_rid = the trial's FL rid AND can_pause = true AND parked_rid = None
     c2a_fl (FN) : gate = true AND chunk_rid = None AND parked_rid = None AND B >= 0.9 F(L_FL) AND (t of the iteration + boot offset) >= FL send wall
  (R5) a realizing iteration counts only if q7_gate can judge it: the iteration's own time, the next iteration's time and the boot offset all exist (not undeterminable).
  trial realized = >= 1 counted realizing iteration.  Trials with problems are excluded from realization and from the contradiction check (q7_gate's rule) and listed.
  (R1) a q7_gate contradiction in ANY variant / ANY trial -> FAIL (also in a variant that was not realized).
  (R2) PASS only on the FIRST variant in the registered order (V0, V1, V2) with >= 2 of 3 realized trials.
  (R3) label = FAIL (contradiction >= 1, all variants) > PASS (selected variant realized, no contradiction) > INCONCLUSIVE(NOT_ENGAGED); computed by ONE function (combine), never overwritten.
  (R4) Q7 overall = G5 Q7 cells C1b, C3_vs_C4, R (from the G5 CG_RESULT.json) combined with the two labels here: any FAIL -> FAIL; all PASS -> PASS; else INCONCLUSIVE.
  descriptive only: FN hold_new iterations (gate = true with chunk_rid = FL rid), realization counts per variant, park events per trial.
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
LABEL = "투자 관문 · 서빙 이득 인용 금지 · Q7 재설계 (PREREG_Q7_REDESIGN rev0.2)"


def fl_trials(raw, boot_id: str, program: str):
    """Trials of a closed_fl cell in closed_trials' shape (+ FL send wall, variant).  None when the cell is not DONE."""
    cell = next((c for c in raw.cells_of("closed_fl") if c["boot"] == boot_id and c["cell"] == program), None)
    if cell is None:
        return None
    meta = cell["meta"]
    boot = raw.boot(meta["boot_dir"])
    cw = A.client_wall_fn(meta["wall_ref"])
    trials = A.read_json(cell["dir"] / "trials.json") if (cell["dir"] / "trials.json").exists() else []
    recs = A.read_gz_jsonl(cell["dir"] / "requests.jsonl.gz")
    by_trial = {}
    for r in recs:
        by_trial.setdefault((r.get("meta") or {}).get("trial"), []).append(r)
    reg = {t["tid"]: t for t in Q.trials_of(program)}
    out = []
    for tr in trials:
        rr = by_trial.get(tr["tid"], [])
        fl = next((r for r in rr if r.get("name") == "FL"), None)
        send = A.rec_times(fl, cw)[0] if fl is not None else None
        rg = reg.get(tr["tid"])
        out.append({"tid": tr["tid"], "phase": tr["phase"], "problems": list(tr.get("problems") or []) + ([] if rg else ["trial id not in the registered plan"]),
                    "t0": tr.get("t0"), "events": boot.events_in(tr["events_bytes0"], tr["events_bytes1"]), "lines": boot.log_lines(tr["log_bytes0"], tr["log_bytes1"]),
                    "requests": rr, "boot": boot, "variant": rg["variant"] if rg else None, "L_FL": rg["L_FL"] if rg else None,
                    "fl_rid": fl["rid"] if fl is not None else None, "fl_send_wall": send})
    return out


def realizing(t: dict, arm: str, cfg: dict) -> dict:
    """Counted realizing iterations of one trial (sec 4 + R5) and the descriptive FN hold_new count."""
    off = t["boot"].offset
    n_real, n_undet, hold = 0, 0, 0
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
        if ta is None or tb is None or off is None:                     # R5
            n_undet += 1
            continue
        n_real += 1
    return {"realizing_iters": n_real, "realizing_undeterminable": n_undet, "hold_new_iters": hold if arm == "FN" else None,
            "parks": sum(1 for e in t["events"] if e.get("ev") == "park")}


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
    trials = fl_trials(raw, boot_id, prog)
    if trials is None:
        return {"program": prog, "arm": arm, "label": "INCONCLUSIVE(NOT_ENGAGED)", "why": "cell not DONE", "variants": []}
    variants = []
    for v, (vname, L) in enumerate(Q.FL_VARIANTS):
        rows = []
        for t in [x for x in trials if x["variant"] == v]:
            g = A.q7_gate([t], arm)                                      # q7_gate skips a trial with problems; its contradiction list is the registered rule
            ex = bool(t["problems"])
            rz = realizing(t, arm, cfg) if not ex else {"realizing_iters": 0, "realizing_undeterminable": 0, "hold_new_iters": None, "parks": None}
            rows.append({"tid": t["tid"], "excluded": ex, "problems": t["problems"], "realized": (not ex) and rz["realizing_iters"] >= 1, **rz,
                         "contradictions": g["contradictions"], "q7_gate_gate_on_iterations": g["gate_on_iterations"], "q7_gate_undeterminable": g["undeterminable"]})
        variants.append({"variant": v, "name": vname, "L_FL": L, "trials": rows, "realized_trials": sum(1 for r in rows if r["realized"])})
    unknown = [t["tid"] for t in trials if t["variant"] is None]
    if unknown:                                                          # a trial outside the plan: its contradictions still count (R1)
        rows = []
        for t in [x for x in trials if x["variant"] is None]:
            g = A.q7_gate([dict(t, problems=[])], arm)
            rows.append({"tid": t["tid"], "excluded": True, "problems": t["problems"], "realized": False, "contradictions": g["contradictions"]})
        variants.append({"variant": None, "name": "unregistered", "L_FL": None, "trials": rows, "realized_trials": 0})
    comb = combine(variants)
    return {"program": prog, "arm": arm, **comb, "variants": variants}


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
    raw = A.Raw(Path(raw_dir))
    cfg = raw.cfg
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {"label_note": LABEL, "analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "programs": {}}
    for bid in Q.BOOT_ORDER:
        res["programs"][Q.PROGRAM[bid]] = program_result(raw, bid, cfg)
    here = {"C1c_fl": res["programs"]["c1c_fl"]["label"], "C2a_fl": res["programs"]["c2a_fl"]["label"]}
    res["Q7"] = q7_overall(here, g5_path)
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
    print(json.dumps({p: r["label"] for p, r in res["programs"].items()} | {"Q7": res["Q7"]["label"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
