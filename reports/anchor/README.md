# `reports/anchor/` — 읽는 순서용 지도

- `axes_map.html` — artifact **"서빙 축 지도"**(https://claude.ai/artifact/9eXREM836RYTxWu9SnNSik, 비공개, 2026-10-15 v5)의 저장소 사본.
  축 11개(E 엔진 6 · M 모델 1 · U 워크로드 1 · H 기판 1 · S 측정 2), 축 간 결합 14개, claim ↔ 축, 트랙 5개, 문서 지도.
  v4부터 축마다 흐름도(축 안의 기전, `axes[].flow`의 노드·간선 데이터)와 관계도(결합 목록에서 자동 생성)를, §3에 전체 관계도를 그린다.

## 지위

- **정본 아님. 새 판정 0건.** 수치·문장은 전부 `PROJECT_STATUS.md`·`reports/CONSENSUS.md`·`COSTMODEL.md`·`reports/paper/`·
  트랙 파일·`workspace/engine-port/results/handoff_review_2026-10-15/`에서 전사했고, 항목마다 근거 `경로:줄`을 달았다. 충돌하면 정본이 이긴다.
- 상위 좌표계는 `COSTMODEL.md:11`의 `비용 = f(E, M, U)`에 기판 H(사각지대 D-8)와 측정층 S를 더한 것이다. 새 축 정의를 만들지 않는다.
- 2026-09-30 "Hybrid PD-mux Anchor"(`reports/system_design_anchor_2026-09-30.md`, 스냅샷 `handoff-report/artifacts_2026-09-30/`)는
  스케줄러 설계 기준선이고, 이 지도는 축·결합·최신본 위치를 보여 준다. 서로 대체하지 않는다.

## 갱신 규칙

1. 흐름도는 `axes[].flow`(`n`: [id, 열, 행, 라벨, 종류 in/mech/out/bad/open], `e`: [출발, 도착, 라벨, hot/open])로 그린다. 노드·간선 라벨은 정본 문장의 요약이므로 새 판정을 넣지 않는다.
2. 데이터는 HTML 안 `<script type="application/json" id="axes-data">` 블록 하나다. 고칠 때는 그 블록만 고친다.
3. 정본이 바뀌면(promote 직후) 블록을 갱신하고 **같은 URL로 재발행**한다. 파일명에 날짜를 붙이지 않는다.
4. 커밋 전: 근거 포인터 존재 검사(아래) + `check_citation_stops.py`.

```bash
python3 workspace/engine-port/scripts/discipline/check_citation_stops.py --file reports/anchor/axes_map.html
```

5. §6b 시스템 동작(2026-10-29, 같은 날 요청 흐름 중심 → 시스템 관점으로 개편)은 데이터 블록 밖의 별도 inline script(`CHG`·`COMP`·`EDGE`·`SC` 배열: 구현 변경, 구성 요소 지도, 시간축 상황)에 있다. 개념도이며 측정값이 아니다. 구현 변경(E1–E4, 예산, 동적, sticky)의 직접·부가 영향 표기는 `impl_defects/` 문서와 감사 r1을 따른다. 코드가 바뀌면 그 배열의 줄 번호·영향 목록을 함께 고친다.

## 검토 이력

- 2026-10-15 v1→v3: doc-steward 읽기 전용 대조 1회. 등급 칩 과장 6건(serving→code/scoped 등), 누락 단서 4건, 포인터 7건 수정.
  `check_citation_stops.py --file` 위반 1건(claim C 크기 문구) 제거 → 0건.
- 2026-10-15 v4: 사용자 요청으로 축별 흐름도·관계도와 전체 관계도 추가. headless Chrome으로 데스크톱 1200px·폰 400px 렌더 확인(흐름도는 폰에서 상자 안 가로 스크롤).
- 2026-10-15 v5: 사용자 요청으로 인용 규율 절(인용 가능 수치·인용 정지·금지 문장)과 날짜·stale 표시를 페이지에서 뺐다. 인용 규율 원문은 `reports/CONSENSUS.md`·`PROJECT_STATUS.md`에 그대로 있다. 날짜 갱신 문제는 에이전트·스킬 수정 논의로 넘김.
- 2026-10-19 v6: 정본 위계 개정(사용자 결정)에 맞춰 claim 근거를 `reports/CONSENSUS.md` §6으로, 문서 지도의 위계·다음 행동 위치를 고쳤다. 이후 이 지도의 갱신은 `promote` 스킬 3절 마지막 단계가 맡는다.
- 2026-10-21 v7: promote 4차 — §0 현재 상태 문단과 트랙 카드(main 상태·결정 대기, multigpu worktree 폐기·main 흡수)만 고쳤다. 새 판정 0, 재발행은 main 세션이 한다.
- 2026-10-22 v8: §6 "코드 실행 흐름과 연구의 개입 지점" 신설(코드 읽기, 새 판정 0, 개입 종류 A–F 칩), E2 흐름 노드 정정(decode 비면 (108,0) 무분할 — 코드 `multiplexing_mixin.py:1151`; 이전 '(0,108) 복귀'는 방향 오기). 재발행 Version 9.
- 2026-10-22 v9: §8 "비용 수식 (고정본)" 신설 — 기호·층별 식·모델 전체·조성 변형 표, `scripts/costmodel/render_formula_tables.py`가 `analytic_terms.py`에서 생성(손편집 금지, <!-- ANALYTIC:BEGIN/END --> 블록). 재발행 Version 10.
- 2026-10-27 v10: promote 5차 — §0 현재 상태·기준일, main·multigpu 트랙 카드, 축 카드 E2·E4·E5·H9·M7 사실/열린 것(비용 항 6 Job 결과 감사 r1 후보), COSTMODEL 줄 포인터 재매핑. 새 판정 0, claim 표 변경 0, 재발행은 main 세션이 한다.
- 2026-10-27 v11: promote 6차 — §0 현재 상태, main 트랙 카드(st·결정 대기 목록), E1 lockstep 열린 항목. 새 판정 0, claim 표 변경 0. 재발행 Version 12.
- 2026-10-31 v12: 사용자 요청으로 §8b "D* 수식 — static decode SM을 식으로"(제안, 결정 61) 신설. `scripts/costmodel/render_dstar_section.py`가 `reports/cost_model/dstar/dstar_result.json`에서 생성(손편집 금지, <!-- DSTAR:BEGIN/END --> 블록, `--check`로 드리프트 검사). 정본 아님·§8 고정본 불변, 사후 재현과 EVAL 사전 예측(봉인 113de504, 결정 60으로 보류)을 구분 표기. 목차에 링크 추가.
- 2026-11-02 v13: 사용자 지적("흐름만 바뀌고 이점이 안 보임")으로 §6b에 기대 효과 층을 더했다: 변경별 판정 칩(이득·동적에서만·이득 아님·손해·미지)과 ms 크기 요약표, 구현 변경 선택 시 "기대 효과" 상자, 상황 탭마다 "그래서 빨라지는 것" 한 줄, 영향 범위 표에 기대 효과 열. 수치는 `results/impl_defects/expected_gain.py`(dstar_model의 T1·T2′·ρ + Phase 0 C1-3·C2-B, [유도])에서 옮겼다. 결론: static D44 기준 지연이 확실히 주는 변경은 E2뿐(B2 구간 TTFT), E1은 static에 손해, E3는 동적에서만, 큰 이득 후보는 미구현 E4.
- 2026-11-02 v14: 사용자 지적(decode가 긴 일반 워크로드에서 B2는 드묾)을 반영해 E2를 '이득'에서 '조건부(prefill-heavy 저부하만)'로 낮췄다. P(decode 빔) ≈ e^−b̄(M/G/∞ 점유)를 expected_gain.py에 더해 N3 shape B 0.52–0.92 대 W1 LO 2×10⁻⁶·W3 λ* 0.0065를 표·상자·탭 문구에 넣고, 정리 문단에 '현재 루프는 prefill SM에 대해 work-conserving이라 늦추는 변경은 손해, 이득은 decode-empty 유휴에서만'을 적었다.
- 2026-11-15: promote 11차 — §0 현재 상태·기준일, main 트랙 카드(st·결정 대기)만. 새 판정 0, claim 표 변경 0, 측정 결과 0.
- 2026-11-23: promote 14차 — §0 현재 상태·기준일, H9 기판 카드(전달 비용 사실·열린 것), main 트랙 카드(st·결정 대기)만. 새 판정 0, claim 표 변경 0. 재발행은 main 세션이 한다.
