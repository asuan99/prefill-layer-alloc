"""선점 시점별 이전 비용 대 재계산 비용 표 (CPU, 측정 아님, 미감사, 인용 불가).

입력은 이미 회수·감사된 전달 시간 Job의 등록 분석 결과(셀별 전달 시간·prefill 시간, 동시 1건)와
정본 수식(analytic_terms.py)의 바이트뿐이다. 새 측정은 없다.

두 선점 시점은 같은 곡선으로 환원된다:
- decode 도중 선점: 옮길 바이트 = s + k*(입력+생성), 대안 = 그 길이 전체 재prefill.
- prefill 도중 선점(chunk 경계): 옮길 바이트 = s + k*(처리한 길이 D), 대안 = 처리한 D를 다시 prefill.
둘 다 "길이 X의 전달 시간 / 길이 X의 prefill 시간"이므로 측정 셀 X = L 을 그대로 쓴다.
(prefill 도중 선점의 D는 chunk 크기의 배수에서만 생긴다.)
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve()
RES = HERE.parents[3]
sys.path.insert(0, str(RES.parent / "scripts" / "costmodel"))
import analytic_terms as t  # noqa: E402

cells = json.loads((RES / "xfer_time/analysis_2026-11-22/ANALYSIS_REGISTERED_LOCAL.json").read_text())["cells"]
arch = {"nano": t.nano9b_v2(), "a31": t.nano9b_v2(31, 0)}


def nbytes(m, L):
    a = arch[m]
    return t.state_bytes_per_request(a) + t.kv_bytes_per_token(a) * L


print("길이 L | 경로 | Nano 바이트 MB, 전달 ms, prefill ms, 비 | a31 바이트 MB, 전달 ms, prefill ms, 비 | a31 비 / Nano 비")
for path in ("tcp", "nvlink"):
    for L in (1024, 2048, 4096, 8192, 16384, 32768, 65536):
        row, ratios = [f"{L:>6}", path], {}
        for m in ("nano", "a31"):
            c = cells.get(f"{m}|{path}|{L}", {})
            if "rep_ms" not in c:
                row.append(f"{nbytes(m, L)/1e6:8.1f} MB  (셀 무효: {c.get('status')})")
                continue
            ratios[m] = c["ratio_xfer_over_prefill"]
            row.append(f"{nbytes(m, L)/1e6:8.1f} MB {c['rep_ms']:8.1f} {c['prefill_ms']:8.1f} {ratios[m]:.4f}")
        row.append(f"{ratios['a31']/ratios['nano']:.2f}" if len(ratios) == 2 else "-")
        print(" | ".join(row))
xs = (t.state_bytes_per_request(arch["nano"]) - t.state_bytes_per_request(arch["a31"])) / (
    t.kv_bytes_per_token(arch["a31"]) - t.kv_bytes_per_token(arch["nano"]))
print(f"바이트가 같아지는 길이 [정본 수식]: {xs:.0f} 토큰")
