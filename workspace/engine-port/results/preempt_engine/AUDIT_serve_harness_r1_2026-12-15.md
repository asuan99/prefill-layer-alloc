# AUDIT serve harness r1 (claims-auditor, 2026-12-15)

> 감사 원문 그대로. 대상 커밋 6097fd0b, PREREG_SERVE rev0.1. 시뮬레이터 수치는 [유도]·인용 불가.

PRE-SEAL AUDIT, round 1 of 2: serving comparison P vs N6, harness commit 6097fd0b. Read-only. Nothing in the repo was changed; mutations ran on a scratch copy.

## Overall verdict: GO after listed fixes
Do not seal as drafted. There is 1 BLOCKER and it is in a judgment rule, not in the code. Arm wiring, windows, deadlines and file formats are sound.

Simulator numbers below are for checking the rules only. They are not serving gains and must not be cited as such.

Rules = `PREREG_SERVE_pb_vs_n6_rev0.1_DRAFT_2026-12-15.html`, code = `sv_*.py`, all under `/home/wonho/Experiments/KISTI/prefill-layer-alloc-preemptsim/workspace/engine-port/results/preempt_engine/`.

---

## BLOCKER

**B1. The per-class decode guardrail will probably fail P even if P behaves exactly as predicted. What it would be penalizing is mostly P's own TTFT gain.**
Where: PREREG lines 67 and 76; `sv_analyze.py:361` (also 234, 376).

I re-ran the project's own re-tuned simulator on the four registered windows (0/8/16/24).

| Case | Δ TTFT | S decode loss | Chance that some eligible class exceeds 3 pp |
|---|---|---|---|
| As in the PREREG | +5.2 pp | 2.1 pp (limit 3) | 31–42% |
| Deadline counted from scheduler receive time, as the engine does | +5.2 pp | 5.0 pp | 95–99% → `FAIL_GUARDRAIL` |

- The chances come from 200 repeats, with 2% noise per iteration and 0.2% or 1% noise per run. That noise level is my assumption.
- The receive-time case is realistic. In Job 3 the delay from client send to scheduler queue was p50 0.02–0.06 s, p90 about 0.6–0.7 s, max about 1.1 s. The simulator reproduces that closely (p90 about 0.66 s, max about 1.2 s).
- Cause: the decode clock starts at each request's own first token.
  - All S requests that lose decode status in P (12 of 12, and 20 of 20 with receive time) got their first token earlier in P and had missed TTFT in N6.
  - N6 serves them too late, then decodes smoothly and "passes". P serves them earlier, they meet prefill stalls, and they "fail".
  - S requests meeting both TTFT and decode: 175 in N6 and 175 in P, in both cases.
- The harm is not zero. 12 of those 20 also finish later in absolute time under P, so the unconditional loss should still be reported.
- The class limit is tight: 3 pp of S (n = 339) is about 10 requests.

Fix **[CHANGES A JUDGMENT CRITERION, user decision]**:
- Recommended: keep the overall unconditional decode loss ≤ 3 pp. For classes, judge the loss on "TTFT met AND cumulative decode deadlines met" ≤ 3 pp. Report the unconditional class loss next to it.
- In the same 200-repeat simulation neither check ever fails falsely. Average joint class losses are S 0.2, M 1.3, L −2.4 pp. The rule can still fail: 14 or more net M requests would trip it.
- Alternative: keep only the overall guardrail and make classes descriptive.
- The PREREG should say the rule was changed before any run, and why.

---

## MAJOR

**M1. A fault caused by P can never count against P.**
Where: PREREG line 79; `sv_analyze.py:155-219, 462-467`.
- Scenario: P hangs, leaks, crashes mid-window, or starves 3 of 217 requests past the drain. The round is voided, there is no verdict, and a rerun can continue until P survives. More than 1% unfinished is itself an outcome of the policy.
- The reverse also happens: a fault in F0 or N3 voids a sound P–N6 pair.

Fix **[CRITERION]**:
- A P-only exception, leak, death, hang or >1% unfinished after the window starts → `FAIL_ENGINE_FAULT`, unless recorded hardware or platform evidence explains it.
- An N6 fault, or a fault in both → void the round.
- An F0 or N3 fault → drop only that arm's descriptive numbers, and define the degenerate check on the remaining F0 rounds.
- Failures before the window (one retry) stay as they are.
- The scoring in note A2 is defensible: denominator = all sent requests, no first token = miss, unfinished = decode miss.

**M2. "Too few rounds to tell" is labelled "no gain", and section 8 then closes the claim.**
Where: PREREG lines 77 and 85; `sv_analyze.py:368-369`.
- Example: deltas of 10/8/1/2 pp average 5.25 pp but give `FAIL_NO_GAIN`.
- With the simulated window deltas (7.8/5.2/3.4/4.4), chance of meeting the gain conditions:

| True mean effect | Extra noise 0.7 pp | 1.5 pp | 2.5 pp |
|---|---|---|---|
| 5.2 pp | 1.00 | 0.85 | 0.60 |
| 3.6 pp | 0.94 | 0.62 | 0.37 |

- In the failing cases the interval usually still contains ≥ 3 pp.

Fix **[CRITERION]**: use `FAIL_NO_GAIN` only if the upper bound is < 3 pp. Otherwise, if the gain conditions are not met, use `UNRESOLVED`, which does not close the claim. Print the power table in the PREREG.

**M3. A PASS can coincide with worse goodput under the project's own definition, and the PREREG does not say so.**
Where: PREREG line 68 (the goodput line) and section 9; project gate 4.
- Simulated goodput (TTFT met AND per-request token-ITL p95 ≤ TPOT) on the four windows: N6 0.767 → P 0.756, or 0.762 → 0.748 with receive time.
- Over 16 windows the mean is −1.9 to −2.1 pp, mostly from L and XL.
- TTFT plus cumulative decode improves by only about +0.5 pp, against +5 pp for TTFT alone.

Fix: add both expected values to section 9, and add this forbidden sentence: "P의 TTFT 달성률 이득을 goodput 이득으로 인용 금지 — 두 지표는 반대 방향일 수 있다". Making goodput a guardrail would be a **[CRITERION]** choice for the user.

**M4. The size of the receive-time difference is understated.**
Where: PREREG line 111, "전달 시간만큼".
- The scheduler takes in requests only between iterations, so the delay reaches one prefill chunk: about 1 s, or twice the 0.5 s S-class deadline.
- I am not reopening the decision to disclose rather than model it.

Fix (text only): state the measured distribution (p50 ~0.02–0.06, p90 ~0.6–0.7, max ~1.1 s) and that its simulated effect falls on the S-class decode loss (2.1 → 5.0 pp), not on Δ TTFT.

**M5. The tests miss the measurement path and most of the thresholds.**
All 29 tests pass. Of 22 mutations I tried on a copy, 5 were caught and 17 survived.
- Survivors in the runner and job script:
  - config env not set
  - flush skipped
  - only 5 requests sent
  - window cut to 60 s
  - mid-window death hidden
  - retry overwriting the first attempt
  - Job script ignoring the runner's return code
- Survivors in the analyzer and constants:
  - rate changed
  - per-class guardrail off
  - class TTFT limit doubled
  - class minimum n of 1 or 119
  - pass limit 5 pp
  - leak, KV over-allocation and pool-equality checks off
  - retry directory ignored
  - theta_p dropped from the expected mode
- Reason: `run_window` is replaced by a stub (`test_sv_serve.py:463`), and the synthetic losses are far from the limits.
- I ran the real `run_job`, replay and `compare` with a stub client, a 100× clock and the real trace. It works for all 16 cells with every round valid, so this is a test gap and not a found bug.

Fix: add that end-to-end test; add cases just either side of 3 pp, n = 100 and 1%; add one test per fault string; add a check that the number sent and `cell_s` / `drain_s` / `rate` in `cell.json` equal the registered values.

**M6. The section 8 transfer check uses the wrong reference.**
Where: PREREG line 86; `sv_spec.py:69`.
- It compares 4 windows with a 16-window mean. The simulator's values for these four windows are F0 0.774, N3 0.824, N6 0.831, P 0.881.
- The numerical error is small (0.5–0.6 pp), but single windows range from 64.8% to 83.9% for F0, so errors can cancel in a pooled ±5 pp check.
- Half of the F0 check is already known: Job 3 measured 0.733 and 0.737 at k=0, and 0.726 twice at k=16.
- The check ignores Δ, which is what the simulator was used for.

Fix **[CRITERION for section 8 only]**: use the matched values per window and pooled, add P and Δ, and report F0 at k=0/16 against Job 3 as a substrate check.

---

## MINOR

1. **PREREG line 54 is inaccurate.** It says the policy sees only the constant 2000. The engine controller never uses 2000. `preempt_pb.py:496-497` reads the true `max_new_tokens` (= the true output length) to reserve KV for a parked request. It does not enter slack, order or park decisions, and KV was at most 46% used in Job 3 at this rate. Fix the sentence.
2. **Failed flush is recorded but not checked** (`sv_runner.py:87`, `sv_analyze.py:155-199`). Job 3's analyzer rejected such cells. Add the check.
3. **Hard-cap timeout** (`sv_job.sh:53-60`, `sv_runner.py:199-201`):
   - Finished arms survive on the volume; the current window's request records are lost.
   - `RUN_DONE.json` is never written, so the analyzer rejects the whole Job and the in-Job check is skipped.
   - The server runs in its own session and may keep writing while checksums are computed.
   - Fix: handle SIGTERM by stopping the server and writing `RUN_DONE` with status TIMEOUT, and write progress after each arm.
4. **No way to accept a rerun round.** `compare` takes exactly two complete Jobs. Define how a replacement round enters before sealing.
5. **Event log is written from the scheduler to the results volume** by N3, N6 and P only. Volume is small (at most hundreds of lines per boot in the gate Job). The ~1 µs per call seen there is dominated by idle loops and is not a busy-loop cost. Write to local disk and copy at stop, and report `host_s` per busy iteration for all three arms.
6. **XL (n = 63) never reaches the 100-request limit**, so the class most likely to be parked has no guardrail. Say so explicitly.
7. **`verify_mode` does not check theta_p / theta_g where unused, nor the service-model and SLO values** (`sv_spec.py:139-143`). The config hash covers this today; comparing the full echo is cheap.
8. **"All 4 rounds Δ > 0" is already implied by the t condition** (note A4 is right). Delete it or mark it redundant **[CRITERION wording, no effect]**.
9. **Windows are fixed, not a random sample**, and k=0 has one of the largest simulated deltas. Add: "t 구간은 이 네 창에 대한 것이며 trace 전체로 일반화하지 않는다".

---

## What I checked and found sound

- **Arm env.** Parsed by the real controller, it gives F0 = no controller, N3 = queue order only, N6 = gate, P = both. P and N6 differ in behaviour only by the PB flag, since theta_p and MAX_PARKED have no effect when PB is off. "정지 규칙" must be read as urgent parks plus gate parks.
- **Deadlines.** Engine, analyzer and simulator deadlines are identical (difference 0.0 over lengths 1–131,072). TPOT is identical.
- **Windows.** All four match the registered hash and count, and match the simulator's arrivals and lengths. 0 exclusions.
- **Serving noise.** Two Job 3 boots of F0 differed by 1 of 217 and 0 of 296 TTFT outcomes. This is F0 only; P's noise is unknown.
- **Order effects.** The order is balanced: the average position of P and N6 is equal and each boot is fresh.
- **False alarms.** The leak/exception pattern had 0 hits in all 20 older server logs, shutdown lines included.
- **Client.** Job 3 send lateness was at most 1.7 ms.
- **Seal list.** It covers every project module that the runner and analyzer load.
- **Runtime.** About 110 min per Job plus setup is consistent with Job 3 and the gate Jobs. The 190 min cap is adequate, including one 900 s boot timeout. Simulated windows end by 632 s, far from the 900 s drain limit.
- **Different hosts for the two Jobs** are acceptable because pairs are inside one Job. Report GPU UUID, driver and power-cap events per Job.

**Rule-stress summary**

| Free choice | Range tried | Label change |
|---|---|---|
| Class decode loss definition | unconditional vs joint with TTFT | Yes: `FAIL_GUARDRAIL` ↔ `PASS` (B1) |
| Deadline origin | send vs receive | Yes: guardrail failure ~31–42% → 95–99% |
| P fault handling | void vs count against P | Yes: no verdict ↔ FAIL (M1) |
| Choice of 4 windows | all 1,820 sets of the 16 | Mostly no: 91% PASS, 9% guardrail failure, 0 no-gain (send-time deadlines, no noise) |
| Class TTFT loss | four windows, with noise | No: P is not worse in any eligible class |

## Could not check
- Real behaviour or run-to-run noise of N3, N6 and P under open arrivals. No such GPU data exists.
- Controller CPU cost in busy iterations, and volume write latency.
- Correctness when a resumed request shares a batch with others.
- The patched tree itself was not rebuilt here. I read the patch and controller against the local unpatched tree and relied on the recorded gate digests.
- The kill-at-timeout path was read, not executed.

**Needs a user decision before sealing:** B1, M1, M2, M6, and whether goodput becomes a guardrail (M3). The rest are code or text fixes. Round 2 should look only at the diff.

Scratch scripts are in `/tmp/claude-1000/-home-wonho-Experiments-KISTI/5ffaf095-fe10-4d1a-b358-fa5cee485c6e/scratchpad/`: `noise.py`, `why.py`, `joint.py`, `gp.py`, `lag.py`, `mut.py`, `e2e.py`.
