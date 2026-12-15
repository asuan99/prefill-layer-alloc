# AUDIT serve harness r2 (claims-auditor, 2026-12-15)

> 감사 원문 그대로. 대상 480950a0 + PREREG_SERVE rev0.3. 대상당 2회 중 2회째(마지막). 시뮬레이터 수치는 [유도]·인용 불가.

ROUND 2 (final) AUDIT: serving-comparison harness, diff 6097fd0b..480950a0 plus PREREG rev0.3 (committed as 6c57d594). Read-only; the repo is unchanged.

## Verdict: seal after listed fixes
- No BLOCKER. 5 MAJOR must be fixed before sealing, because a faulty P can still avoid `FAIL_ENGINE_FAULT`, and a healthy P can be given one.
- M-1, M-2 and M-4 only make the code follow the rules as already written. They can be verified with the acceptance tests below, **without another audit**.
- M-3 and M-5 need a user decision.
- The gain, guardrail and UNRESOLVED rules are implemented correctly.

Paths are under `/home/wonho/Experiments/KISTI/prefill-layer-alloc-preemptsim/workspace/engine-port/results/`. Code is in `preempt_engine/` unless noted. "Line" means the rev0.3 HTML.

## 1. Round 1 findings

| Finding | Status |
|---|---|
| B1 class guardrail | Resolved. Joint loss per class, overall unconditional loss kept, old values still reported, pre-run change disclosed (line 26) |
| M1 P faults count | **Partly.** The basic case works; the escapes are M-1 to M-3 and M-5 below |
| M2 UNRESOLVED | Resolved |
| M3 goodput | Resolved. Descriptive, in the first table, expected drop and forbidden sentence present |
| M4 receive-time text | Resolved |
| M5 tests | Resolved, except one test gap (minor 4) |
| M6 matched simulator values | Resolved. I regenerated `SV_SIM_REFS` and it is byte-identical |
| Minors 1, 2, 4–9 | Resolved. Busy-loop CPU cost is only approximated, which is disclosed |
| Minor 3 timeout | Resolved. 12 of 12 real `timeout` runs stopped the server and wrote `TIMEOUT` |

## 2. MAJOR findings

**M-1. A full hang of P will usually end as a Job timeout, not as P's failure.**
- Where: `preempt/pf_runner.py:323-324`, called from `sv_runner.py:112`; line 103.
- Scenario: P deadlocks mid-window. After the abort, the runner waits 60 s for each outstanding request, one after another. My stub run with 150 stuck requests asked for 9,000 s (150 min) of waiting. The margin under the 190 min cap is about 80 min.
- Result: SIGTERM → `NO_COMPARISON` → the Job can be replaced. Line 103 presents this as a leftover risk, but it is the normal outcome of a full hang. The notes' "cap is > 2x the typical Job" is also wrong (190/110 ≈ 1.7).
- Fix (code): use one shared 60 s deadline for all outstanding requests, in an sv-side replay wrapper. Healthy runs do not change.
- Accept when: 150 stuck requests finish in ≤ 70 s of waiting and the round is `FAIL_ENGINE_FAULT`.

**M-2. The code voids the round before it checks P's fault, so another arm's problem can erase it.**
- Where: `sv_analyze.py:275-299`. Rules: line 83 (apply from the top), 84, 100, 104.

| Synthetic case | Code says | Rule says |
|---|---|---|
| P crash + F0 boot failure | no verdict | `FAIL_ENGINE_FAULT` |
| P crash + N3 boot failure | no verdict | `FAIL_ENGINE_FAULT` |
| P crash + F0 wrong mode | no verdict | `FAIL_ENGINE_FAULT` |
| F0 boot fails twice, rest healthy | round void | drop F0 only (line 104) |
| N3 boot fails twice, rest healthy | round void | drop N3 only |

- Causes: the pool-size comparison includes arms that never booted (`None`), and a failed N3 boot has no boot event, so it is counted as a mode mismatch. F0 and N3 problems also enter the void list before P's fault is considered.
- Fix (code):
  - Compare pool sizes only between arms that became ready.
  - Check mode only when the boot became ready.
  - Decide P's fault first, whenever P itself has a valid window and N6 has no fault.
- Accept when: all five rows match the right-hand column, and P crash + N6 boot failure stays void.

**M-3. Any "Xid" line excuses P, including errors P itself causes.** **[CHANGES A CRITERION, user decision]**
- Where: `sv_analyze.py:247-254, 290-292`; `sv_spec.py` `PLATFORM_EVIDENCE_RX`; `sv_runner.py:202`; lines 84 and 102.
- Scenario: a bad memory access in P's path produces Xid 31. The code then voids the round (reproduced). As I understand NVIDIA's list, Xid 13, 31, 43 and 45 are usually caused by the application.
- Second problem: `dmesg | tail -3` has no time limit, so an old Xid or one from another tenant on a shared node would excuse every P fault in the Job.
- Fix: accept only hardware Xids (suggested 48, 63, 64, 74, 79, 92, 94, 95, 119; check against NVIDIA's list), and only lines that appear after the window started. Record dmesg before and after the window and compare.
- Accept when: Xid 31 → P failure; Xid 79 inside the window → void; Xid 79 from before the window → P failure.

**M-4. One failed `/metrics` read gives a healthy P a permanent `FAIL_ENGINE_FAULT`.**
- Where: `sv_runner.py:114`, `sv_analyze.py:234-235`; line 101.
- Scenario: all requests finish, but a single HTTP read fails or takes over 30 s. Reproduced: `FAIL_ENGINE_FAULT`, which can never be replaced.
- Fix (code): retry the probe, for example 3 tries 10 s apart, and call it a hang only if all fail. Add the retry count to line 101.
- Accept when: one failure then success → no fault; three failures → hang.

**M-5. A P fault recorded before a Job timeout is dropped, and the Job can then be replaced.** **[CRITERION, user decision]**
- Where: `sv_analyze.py:714, 737, 745-754`; lines 91, 100 and 103.
- Scenario: P crashes in round 1 and its record is complete. The Job later times out and is replaced. Reproduced: final label `PASS`. Line 103 allows this; lines 91 and 100 point the other way.
- The same code returns `NO_COMPARISON` when Job A has a P fault and Job B timed out, although A is usable.
- Recommended:
  - Arms that finished before the timeout still count for `FAIL_ENGINE_FAULT`.
  - A P fault in any usable attempt gives that label even if the other Job is missing.
  - The raw checksum must still pass.
- Alternative: keep line 103, but require any such fault to be printed beside the final label.
- Accept when: the scenario gives the chosen outcome.

## 3. MINOR
1. **A cut-off event line crashes the analyzer.** `sv_analyze.py:144`, `sv_spec.read_events`. If P is killed while writing, `compare` raises `JSONDecodeError` and gives no label. Skip and count a bad last line.
2. **Retry text and code differ.** Line 99 says any failure before the window is retried once. `sv_runner.py:236` retries only `BOOT_FAIL` and `DEAD`, not `ERROR`, `FLUSH_FAIL` or `BOOT_INVALID`. Align the text.
3. **Runner exception after the window starts** (`sv_runner.py:190`). Status `ERROR` voids the round even if P's server is dead. I found no likely way P causes this. If server death was recorded, treat it as a window fault.
4. **Two mutations survive:**
   - Removing the `install_term_handler()` call. Add one test running the real script under `timeout`.
   - Counting an unfinished request as joint-met. Add one case: first token on time, unfinished → joint miss.
5. **Section 9 mixes scopes.** The per-class Δ and TTFT p99 rows (lines 125–126) are 16-window values without a label. The four-window class values, P − N6 in pp:

| Class | TTFT | Decode only | Joint |
|---|---|---|---|
| S | +2.9 | −2.1 | 0.0 |
| M | +7.9 | −2.4 | −1.5 |
| L | +3.4 | +2.2 | +2.2 |

6. **The sealed list omits the PREREG rev1 file.** Add it, since it holds the rules.

## 4. Do the new checks wrongly void a healthy Job?
Apart from M-4, I found no such case.
- Four real Job 3 F0 cells (k=0 and k=16, two boots each), pushed through the new checks, gave zero findings. Send lateness was at most 2.3 ms against the 1 s limit.
- All 20 earlier server logs had 0 hits for both the fault strings and the platform-evidence pattern, shutdown lines included.
- The token pool was 1,702,371 in all 19 default boots, so the equality check is safe. The 20th boot had a deliberately small pool.
- The real controller's own boot event passes the full check for every arm.

## 5. Tests and mutations, run independently
- All 112 tests pass (29 + 28 + 55).
- Of 40 mutations, 35 were caught, 2 survived (minor 4), 2 did not finish before my time limit (degenerate limit, t constant), and 1 was malformed on my side.

| Rule | Applied as written? |
|---|---|
| Gain, UNRESOLVED, NO_GAIN | Yes |
| Class and overall limits, n ≥ 100 | Yes |
| Combined label | Yes |
| Degenerate check | By reading only |
| Replacing a valid Job, or one with a recorded P fault | Refused, as required |
| Fault-versus-void order | **No** (M-2) |
| Timeout | As written in line 103; see M-5 |

## 6. Seal list
It covers every project module the runner and analyzer load, plus `sv_sim_refs.py` and its JSON. After the fixes, regenerate it once, last.

## Could not check
- Real N3, N6 or P behaviour under open arrivals.
- Whether dmesg is readable in the VESSL container.
- A real GPU hang, or SIGKILL after the grace period.
- My Xid grouping is from memory, not checked against NVIDIA's document.

## User decisions needed
This was the last allowed audit of this target.
1. **M-3, which Xids excuse P.** Why: otherwise a P bug can excuse itself. Options: hardware Xids within the window only (recommended), or keep any Xid.
2. **M-5, P faults recorded before a timeout.** Why: two written rules conflict. Options: they count (recommended), or they are ignored but printed beside the label.

Scratch scripts are in `/tmp/claude-1000/-home-wonho-Experiments-KISTI/5ffaf095-fe10-4d1a-b358-fa5cee485c6e/scratchpad/`: `esc.py` (fault cases), `hang.py`, `term.py`, `real.py`, `echo.py`, `mut2.py`. `esc.py` and `hang.py` can be turned directly into the acceptance tests.
