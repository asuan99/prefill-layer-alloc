import json
from pathlib import Path
D = Path(__file__).parent / "out_2026-12-16"
S, X, H = (json.loads((D / f).read_text()) for f in ("SEATS.json", "EVICT.json", "EVICT_POSTHOC.json"))
p = lambda v: f"{100*v:.1f}"
d = lambda c: f"{100*c['d_ttft']:+.1f} [{100*c['ci_ttft'][0]:+.1f}, {100*c['ci_ttft'][1]:+.1f}]"
L = lambda l: "원래(약 7%)" if l is None else f"{int(100*l)}%"
a = "".join(f"<tr><td>×{x['out_mult']}</td><td>{L(x['long_share'])}</td><td>{x['rho']:.2f}</td>" + "".join(f"<td>{p(x['arms'][c]['ttft'])} / {p(x['arms'][c]['dec'])}</td>" for c in ("58", "116", "174", "none")) + f"<td>{', '.join(c for c in ('58','116','174') if x['arms'][c]['none_minus']['shortage']) or '없음'}</td></tr>" for x in S["cells"])
b = "".join(f"<tr><td>{L(c['cell'][1])}</td><td>{p(c['arms']['best non-preemptive']['ttft'])}</td><td>{d(c['cmp']['evict+recompute'])}</td><td>{d(c['cmp']['evict+host'])}</td><td>{c['labels']['evict+recompute']} / {c['labels']['evict+host']}</td></tr>" for c in X["cells"])
h = "".join(f"<tr><td>{L(r['cell'][1])}</td><td>{s}</td><td>{p(r[s]['skip']['ttft'])}</td><td>{p(r[s]['no limit']['ttft'])}</td><td>{d(r[s]['evict+recompute - skip'])}</td><td>{d(r[s]['evict+host - skip'])}</td></tr>" for r in H for s in ("seeds 0-5", "seeds 20-27"))
(D / "RESULT_SEATS_EVICT_2026-12-16.html").write_text(f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>자리 부족과 출력 중 요청 축출 결과</title><style>body{{font-family:system-ui,sans-serif;max-width:62rem;margin:2rem auto;padding:0 1rem;line-height:1.55}}table{{border-collapse:collapse;margin:.6rem 0}}td,th{{border:1px solid #bbb;padding:.25rem .5rem}}</style></head><body>
<p><b>CPU 계산 · 미감사 · 인용 불가 · 전부 [유도]. 긴 응답과 동시 58건 초과는 보정 범위 밖이다.</b> 기준: <code>SEAT_RULES_2026-12-16.html</code>(847d0f10), <code>EVICT_RULES_2026-12-16.html</code>(ac2282f5).</p>
<h1>출력 중인 요청의 선점은 등록 기준에서 이득이 없다</h1>
<h2>1. 자리 부족이 남는가</h2><p>칸 = 첫 토큰 기한 / decode 누적 기한 달성률(%). 0.90은 기술값.</p><table><tr><th>응답 길이</th><th>32k 이상 비율</th><th>부하</th><th>상한 58</th><th>116</th><th>174</th><th>제한 없음</th><th>부족한 상한</th></tr>{a}</table>
<p>응답 ×1·×3의 판정 부하에서는 부족이 없다. 응답 ×12에서 긴 프롬프트가 30% 이상이면 상한을 늘려도 남는데, 자리는 거의 차지 않으므로(채운 시간 0–5%) KV가 모자란 것이다.</p>
<h2>2. 축출 (등록 비교, 난수 20–27, 응답 ×12, 부하 0.75)</h2><table><tr><th>32k 이상 비율</th><th>선점 없는 최선</th><th>축출 + 다시 계산</th><th>축출 + 호스트 메모리</th><th>라벨</th></tr>{b}</table>
<h2>3. 시험의 약점 (사후)</h2><p>평가 난수에서는 제한 없는 경우와의 차이가 작아(최대 약 1.4 %p) 축출이 고칠 부족 자체가 거의 없었다. 부족이 보였던 난수 0–5에 같은 설정을 적용한 값을 함께 낸다. 이 난수는 부족을 찾는 데 쓴 것이라 이득이 크게 보이는 쪽으로 치우친다.</p><table><tr><th>32k 이상 비율</th><th>난수</th><th>건너뛰기</th><th>제한 없음</th><th>다시 계산 − 건너뛰기</th><th>호스트 − 건너뛰기</th></tr>{h}</table>
<h2>4. 판단</h2><p>등록 기준에 따라 후보를 접는다. 부족이 실제로 생긴 표본에서는 호스트 메모리로 내보내는 방식이 +4.8 %p였지만, 응답 평균 약 4k이면서 프롬프트 절반이 32k 이상인 조건에서 간헐적으로만 생기고, 전송 속도 25 GB/s는 [가정]이다. 이 조건의 병목은 KV이므로 크기가 고정된 Mamba 상태 때문에 생기는 문제도 아니다.</p></body></html>""")
