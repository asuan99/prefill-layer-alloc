#!/usr/bin/env python3
"""Judgment code of the G7(a) re-run Job of the layerchunk correctness gate: PREREG_LCGATE_G7a_addendum_rev1_2026-12-21.html (addendum to PREREG_LCGATE rev1.3 sec 5 G7, sec 6).
Written and committed BEFORE the re-run Job's results are fetched (addendum sec 6; same rule as lcg_analyze.py C1).  CPU only.  NOT part of the harness seal (frozen separately, sha recorded in its output).

  lcg_analyze_g7a.py --raw RAW --job3-verdict PATH --out VERDICT.json [--html SUMMARY.html]     rc 0 = a verdict was written, 2 = unusable input

Input = the raw dir of the G7a Job (plan variant g7a: boots U1 + A1 only) and the VERDICT.json of Job 3 (pdmux-layerchunk-gate-0a0800c-20261220190243, frozen analyzer lcg_analyze.py sha 84cc4ac7...).
Output = the G7(a) label (this Job), G7 final = Job 3's (b) + this Job's (a), and the final GATE labels = Job 3's labels with G7 replaced (rev1.3 sec 6 rule, unchanged).

Judgement of (a) is the SAME code path as lcg_analyze.q_g7 (a) (survival / leak / request errors except ABA:abort / resend rule with cached_tokens and U1 G6 cold-second / PA:after / the
target_ord == chunk_ends-before + 1 check / harness-ledger check): q_g7 is imported and run on this Job's boots, with lcg_runner.real_abort_a replaced for the duration of the call by the
addendum-sec-2 realization (lcg_runner.real_abort_a_v2: [기존] OR [정정]).  Nothing of lcg_analyze.py is copied or edited.  The (b) half of q_g7 has no IAB boot here and its single
"IAB: no run dir" block is removed (it is Job 3's (b) that counts).

Reading choices (every one is chosen never to move a label toward PASS; a test pins this list):
  G-1  Job 3's (b) label is read from Job 3's VERDICT.json G7 entry: every FAIL item of Job 3's G7 (either half) stays FAIL (FAIL is never erased by a re-run); the one block that begins
       "abort (a)" (the NOT_REALIZED this addendum re-measures) is superseded; every other Job 3 block stays in the (b) side.  The addendum applies only when that "abort (a)" NOT_REALIZED block
       exists (else rc 2).  (b) PASS needs >= 1 judged pair in Job 3's G7 (the (a) pairs there were descriptive, so the judged pairs are (b)'s).
  G-2  G7 final = FAIL if either half FAIL; else the first of NOT_REALIZED / ... per lcg_analyze.BLOCK_ORDER among both halves; else PASS.
  G-3  Final GATE = rev1.3 sec 6: FAIL if any of G1-G7, G9 FAIL; PASS iff Job 3's G0 PASS, G1-G6, G9 PASS (Job 3), G7 final PASS, V1 and V2 DETECTED (Job 3); INCOMPLETE otherwise.
       A GATE PASS is demoted to INCOMPLETE when the raw integrity of this Job (C-15 with the plan / boot set of the g7a plan) or Job 3's recorded integrity is not ok, or when Job 3's verdict
       was not written by the frozen analyzer sha.  FAIL stays.
  G-4  Job 3's G0 BASELINE_UNSTABLE (not the case in Job 3) would demote (a)'s output-mismatch FAILs to UNRESOLVED as in lcg_analyze (C-7).
  G-5  Comparisons between this Job and Job 3 are not made (they are between Jobs: descriptive at most, addendum sec 4); U1 of THIS Job is (a)'s reference.
  G-6  The realization rests on a client-side send time S against server-side cell / chunk_end walls (same host); it does not record that the scheduler processed the abort inside the chunk, only
       "during prefill" through (3) and (4) (addendum sec 2 last paragraph).  This limitation is printed in every verdict.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(os.path.abspath(__file__)).parent         # NOT resolve(): results/ may be a symlink to the run volume
sys.path.insert(0, str(HERE))
import lcg_analyze as A  # noqa: E402
import lcg_runner as R  # noqa: E402
import lcg_spec as S  # noqa: E402

ANALYZER_VERSION = "lcg_analyze_g7a rev1 (PREREG_LCGATE_G7a_addendum_rev1)"
JOB3_ANALYZER_SHA256 = "84cc4ac75f46f9b504051a3c1ef13ceee237a96d82276b07d77a608bb3e55486"
READING_CHOICES = tuple(f"G-{i}" for i in range(1, 7))
LIMITATION_G6 = ("G-6 (addendum sec 2): S는 클라이언트 쪽 시각이고 cell·chunk_end wall은 서버 쪽 시각이다(같은 호스트·같은 시계라 비교는 가능). "
                 "'scheduler가 그 chunk 도중에 abort를 처리했다'는 직접 기록은 없고, 처리 시점은 (3)·(4)로 'prefill 중'까지만 좁혔다.")
PASS, FAIL, NOT_REALIZED = A.PASS, A.FAIL, A.NOT_REALIZED


def _post_status(a1: "A.Boot", sr: dict):
    """/abort_request status: the scene result's field, else the boot's scene_events.json note (Job 3 and earlier records only have the latter)."""
    if sr.get("abort_post_status") is not None:
        return sr.get("abort_post_status")
    ev = A.read_json(a1.dir / "scene_events.json", []) or []
    for e in ev:
        if isinstance(e, dict) and e.get("post") == "/abort_request":
            return e.get("status")
    return None


def v2_part(a1: "A.Boot") -> dict:
    sr = (a1.result.get("scene_results") or {}).get("ABORT_A") or {}
    return R.real_abort_a_v2(a1.recs, a1.reqs, sr.get("target_ord"), A.rid_of("A1", "ABA:abort"), S.n_cells("every:1"), sr.get("abort_sent_wall"), _post_status(a1, sr))


def q_g7a(ctx: "A.Ctx") -> "A.Q":
    """(a) half of lcg_analyze.q_g7 with the addendum realization (see module docstring)."""
    a1 = ctx.b("A1")
    orig = R.real_abort_a
    if a1 is not None:
        R.real_abort_a = lambda recs, target_ord, rid, n_cells: v2_part(a1)          # same signature q_g7 calls; restored below
    try:
        q = A.q_g7(ctx)
    finally:
        R.real_abort_a = orig
    q.blocks = [b for b in q.blocks if not b["detail"].startswith("IAB:")]            # the (b) half has no boot in this Job
    return q


def g7a_integrity(raw: Path, ctx: "A.Ctx") -> dict:
    integ = A.integrity(raw, ctx.all)
    skip = ("PLAN.json plan_sha", "registered boots without a run dir")             # 19-boot-plan checks, replaced by the g7a ones below
    prob = [x for x in integ["problems"] if not x.startswith(skip)]
    plan = A.read_json(raw / "PLAN.json") or {}
    want = S.plan_sha(S.make_plan_g7a())
    if plan.get("plan_sha") != want or plan.get("plan_variant") != "g7a":
        prob.append(f"PLAN.json plan_sha {plan.get('plan_sha')} / plan_variant {plan.get('plan_variant')!r} != registered g7a plan {want} / 'g7a'")
    rd = A.read_json(raw / "RUN_DONE.json") or {}
    if rd and rd.get("plan_variant") != "g7a":
        prob.append(f"RUN_DONE plan_variant {rd.get('plan_variant')!r} != 'g7a'")
    if set(ctx.all) != set(S.G7A_BOOT_IDS):
        prob.append(f"boot dirs {sorted(ctx.all)} != {sorted(S.G7A_BOOT_IDS)}")
    return {"ok": not prob, "problems": prob, "notes": integ["notes"]}


def _is_a_side(detail: str) -> bool:
    return detail.startswith("abort (a)")


def job3_b_side(job3: dict) -> dict:
    """Job 3's (b) half from its VERDICT.json (reading G-1).  Raises ValueError when the addendum does not apply."""
    g7 = (job3.get("questions") or {}).get("G7")
    if not isinstance(g7, dict):
        raise ValueError("Job 3 verdict has no questions.G7")
    blocks = list(g7.get("blocks") or [])
    a_block = [b for b in blocks if b.get("label") == NOT_REALIZED and _is_a_side(str(b.get("detail", "")))]
    if not a_block:
        raise ValueError("Job 3 G7 has no 'abort (a)' NOT_REALIZED block: the addendum re-measures exactly that")
    fails = list(g7.get("fails") or [])
    rest = [b for b in blocks if not (b.get("label") == NOT_REALIZED and _is_a_side(str(b.get("detail", ""))))]
    n = g7.get("n_judged_pairs") or 0
    if fails:
        lab = FAIL
    else:
        lab = next((x for x in A.BLOCK_ORDER if any(b.get("label") == x for b in rest)), PASS if n >= 1 else A.UNRESOLVED)
    return {"label": lab, "fails": fails, "blocks": rest, "n_judged_pairs": n, "superseded_a_blocks": a_block}


def combine(a_q: dict, b: dict) -> str:
    if a_q["label"] == FAIL or b["label"] == FAIL:
        return FAIL
    for lab in A.BLOCK_ORDER:
        if lab in (a_q["label"], b["label"]):
            return lab
    if a_q["label"] == PASS and b["label"] == PASS:
        return PASS
    return A.UNRESOLVED


def final_gate(job3: dict, g7_final: str, integ_ok: bool, job3_sha_ok: bool) -> dict:
    qs = job3["questions"]
    labels = {k: qs[k]["label"] for k in A.GATE_QS}
    labels["G7"] = g7_final
    g0l, v1, v2 = qs["G0"]["label"], qs["V1"]["label"], qs["V2"]["label"]
    if any(v == FAIL for v in labels.values()):
        return {"label": "FAIL", "why": [f"{k} FAIL" for k, v in labels.items() if v == FAIL], "labels": labels}
    if g0l == PASS and all(v == PASS for v in labels.values()) and v1 == A.DETECTED and v2 == A.DETECTED:
        if not (integ_ok and job3_sha_ok):
            return {"label": "INCOMPLETE", "why": ["raw integrity (C-15) of this Job / Job 3 verdict not from the frozen analyzer: GATE PASS demoted"], "labels": labels}
        return {"label": "PASS", "why": [], "labels": labels}
    return {"label": "INCOMPLETE", "why": [f"{k} {v}" for k, v in [("G0", g0l)] + list(labels.items()) + [("V1", v1), ("V2", v2)] if v not in (PASS, A.DETECTED)], "labels": labels}


def analyze(raw, job3_path) -> dict:
    raw = Path(raw)
    job3 = json.loads(Path(job3_path).read_text())
    b_side = job3_b_side(job3)                                                       # ValueError -> rc 2
    ctx = A.Ctx(raw)
    integ = g7a_integrity(raw, ctx)
    q = q_g7a(ctx)
    if job3["questions"]["G0"]["label"] == A.BASELINE_UNSTABLE:
        A.demote_for_baseline(q)                                                     # G-4
    a_q = q.as_dict()
    a1 = ctx.b("A1")
    part = v2_part(a1) if a1 is not None else {"realized": False, "branch": None, "why": ["A1 boot missing"]}
    g7 = combine(a_q, b_side)
    job3_sha = (job3.get("analyzer") or {}).get("sha256")
    sha_ok = job3_sha == JOB3_ANALYZER_SHA256
    gate = final_gate(job3, g7, integ["ok"], sha_ok)
    questions = json.loads(json.dumps(job3["questions"]))
    questions["G7"] = {"label": g7, "a": {"source": "this Job (G7a addendum)", **a_q}, "b": {"source": "Job 3", **b_side}}
    return {
        "analyzer": {"version": ANALYZER_VERSION, "file": "lcg_analyze_g7a.py", "sha256": A.sha_file(Path(os.path.abspath(__file__))), "imports_lcg_analyze_sha256": A.sha_file(Path(A.__file__)),
                     "reading_choices": list(READING_CHOICES)},
        "prereg": "PREREG_LCGATE_G7a_addendum_rev1_2026-12-21.html (to PREREG_LCGATE_rev1.3_2026-12-21.html)",
        "raw": str(raw),
        "job3_verdict": {"path": str(job3_path), "sha256": A.sha_file(Path(job3_path)), "analyzer_sha256": job3_sha, "analyzer_sha_is_frozen_one": sha_ok,
                         "gate": (job3.get("gate") or {}).get("label"), "integrity_ok": (job3.get("integrity") or {}).get("ok")},
        "integrity": integ,
        "boots": {bid: {"run": b.run, "status": b.status, "dead": b.dead, "valid": b.valid, "problems": b.problems, "leak_hits": b.leak_hits} for bid, b in sorted(ctx.boots.items())},
        "g7a": {"label": a_q["label"], "realization": {k: part.get(k) for k in ("realized", "branch", "why", "why_existing", "why_corrected", "abort_inflight")}, "question": a_q},
        "g7b_job3": b_side,
        "g7": {"label": g7},
        "questions": questions,
        "gate": gate,
        "limitations": [LIMITATION_G6],
    }


def render_html(v: dict) -> str:
    e = html.escape
    a, g = v["g7a"], v["gate"]
    reas = [f["detail"] for f in a["question"]["fails"]] + [f"{b['label']}: {b['detail']}" for b in a["question"]["blocks"]]
    rz = a["realization"]
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>layerchunk G7(a) 재실행 판정 요약</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:2em auto;line-height:1.5}}td,th{{border:1px solid #999;padding:4px 8px}}table{{border-collapse:collapse}}</style></head><body>
<h1>layerchunk G7(a) 재실행 판정 요약</h1>
<p>사전등록 {e(v['prereg'])}를 <code>lcg_analyze_g7a.py</code>(sha256 {e(v['analyzer']['sha256'])})가 원자료에 적용한 결과다. 새 판정을 더하지 않는 요약이다.</p>
<h2>G7(a) = {e(a['label'])}</h2><p>실현: {e(str(rz['realized']))} (분기 {e(str(rz['branch']))})</p><ul>{''.join(f'<li>{e(str(x))}</li>' for x in (rz['why'] or []) + reas)}</ul>
<h2>G7 최종 = {e(v['g7']['label'])} (Job 3의 (b) {e(v['g7b_job3']['label'])} + 이번 (a) {e(a['label'])})</h2>
<h2>게이트 최종 = {e(g['label'])}</h2><table><tr><th>질문</th><th>라벨</th></tr>{''.join(f'<tr><td>{e(k)}</td><td>{e(str(x))}</td></tr>' for k, x in g['labels'].items())}</table>
<p>{'<br>'.join(e(x) for x in g['why']) or '사유 없음'}</p>
<h2>무결성</h2><p>{'통과' if v['integrity']['ok'] else '문제 있음'}</p><ul>{''.join(f'<li>{e(x)}</li>' for x in v['integrity']['problems'])}</ul>
<h2>한계</h2><ul>{''.join(f'<li>{e(x)}</li>' for x in v['limitations'])}</ul></body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--job3-verdict", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--html", default="")
    a = ap.parse_args(argv)
    raw = Path(a.raw)
    if not (raw / "boots").is_dir():
        print(f"no boots/ under {raw}", file=sys.stderr)
        return 2
    try:
        v = analyze(raw, a.job3_verdict)
    except (OSError, ValueError, KeyError) as e:
        print(f"unusable input: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    R.dump(v, a.out)
    if a.html:
        Path(a.html).write_text(render_html(v))
    print(json.dumps({"G7a": v["g7a"]["label"], "G7": v["g7"]["label"], "gate": v["gate"]["label"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
