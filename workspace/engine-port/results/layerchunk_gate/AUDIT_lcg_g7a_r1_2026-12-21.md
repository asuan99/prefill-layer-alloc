# AUDIT lcg G7a addendum r1 (2026-12-21) — claims-auditor, read-only; saved by the main session

Target: commit 25953a43 (diff vs 6a2b1bad): PREREG_LCGATE_G7a_addendum_rev1, lcg_spec/runner/job/mkseal, lcg_analyze_g7a.py (sha f1c6f2b4…), tests.
**Verdict: NO-GO** (r1 of max 2). No reversal-proof death cause in the realization rule itself; repairs small, no engine change.

1. MAJOR — new-Job FAIL evidence ignored: analyzer runs only q_g7 (request errors only for ABA:resend/PA:after, lcg_analyze.py:888); A1 G6/S/M request errors or output differences vs same-Job U1 would not stop GATE PASS (rev1.3 l.159 "요청 오류는 FAIL 증거(뺄 수 없음)"). Repair: register that any FAIL item of the new Job makes final GATE FAIL — A.q_g123(ctx,"G1",("A1",)) + A1-only q_g4, q_g6 + request errors on every U1/A1 key except ABA:abort; implement + test.
2. MAJOR — scope: [정정] does not realize "abort between cells" (rev1.3 §5 l.113; [기존] needs 0<next_cell<n). Job 3 A1: all 8 chunks ran (ord 63–70), n_cells 56 each, aborted_inflight 0, finish abort 1 token after full prefill. Realization near self-fulfilling ((1)(2) built into scene, (3) holds unless last chunk, (4) stock). Repair: tighten (3) (lcg_runner.py:710) to exactly 8 chunk_end with rids={R}, last at ord T+6, each n_cells=n; add caveat verbatim: 「[정정] 분기의 G7(a) PASS는 "비끼움 layerchunk prefill 중 도착한 abort가 stock to_finish 경로로 prefill 완료 뒤 처리돼 상태가 깨끗하다"까지다. 칸 사이 중단(next_cell < n)은 이 장면에서 일어나지 않았고 검사되지 않았다; chunk 중간 teardown은 (b) 끼움 경로로만 검사됐다.」
3. MINOR — G-3 docstring says PASS demoted if Job 3 integrity not ok; final_gate/analyze never read job3["integrity"]["ok"]. Repair: AND it in + test.
4. MINOR — condition (4) cannot tell client abort from internal error abort (lcg_runner.py:713-721). Repair: also require meta.finish_reason.message == "Aborted", err_type None, status_code None; drop `or key == "ABA:abort"` fallback.
5. MINOR — GATE label now spans two Jobs, contradicting rev1.3 #18. Repair: state the exception; record both Jobs' substrate (uuid, driver, host); §5 row "new U1 ≠ Job 3 U1 (descriptive) → cross-node nondeterminism; labels unaffected, disclosed".
6. MINOR — Job 3 VERDICT.json trusted by its self-reported analyzer sha. Repair: pin its file sha256 next to JOB3_ANALYZER_SHA256, demote PASS on mismatch.
7. NOTE — no G0 in the new Job; mismatch leans FAIL not false PASS; disclose.
8. NOTE — S vs cell wall works only because prefill is uninterruptible here (~6 s between POST and last chunk); G-6 limitation adequate once #2 added.
9. NOTE — "재시도 없음" not enforced; register that the first g7a Job recorded in vessl_jobs.tsv counts.
Also: pin plan_sha b44d6ec4 in seal_problems (now only in a unit test, test_lcg_harness.py:1543).

Passed checks: default plan bytes/behaviour unchanged (plan_sha b44d6ec4 = Job 3 PLAN.json), Job 3 attributable via its harness_seal_sha256.txt + commit 0a0800c, sealed refusals intact, unknown variant rc 16, g7a cannot erase FAIL, U1/A1 entries byte-identical, "abort (a)" prefix split correct for Job 3, IAB missing-boot block drop only removes UNRESOLVED, resend rule & request errors reused from q_g7. test_lcg_g7a_analyze 24 OK.
Next: repairs 1–6 + plan_sha pin, addendum text + code together, tests, reseal, diff-only r2 (last).
