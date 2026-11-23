"""봉인 밖 보조 계산 (2026-11-23). a31·TCP 판정 셀(32k·b=16)의 sham 기반 최소 검출 비율이 어디서 커졌는지 보기 위해,
(1) 봉인 분석기와 같은 식(xl_analyze.mde, sham 손실 ms의 모표준편차, 판정 이벤트 수)으로 부팅별 값과,
(2) 배경 전체 멈춤(xl_aux_stalls.py, 4.37 s)이 걸린 에폭(XLOAD_b1_a31_tcp, b=16, epoch 1)의 sham을 뺀 값을 낸다.
라벨을 다시 매기지 않는다 — 등록 라벨은 UNRESOLVED 그대로다."""
import json, sys, statistics as st
from pathlib import Path
here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here))
import xl_analyze as A  # noqa: E402
d = json.loads(Path(sys.argv[1]).read_text())
out = {}
def calc(rows):
    pl = [x for r in rows for x in (r.get("placebo_loss_ms") or [])]
    n = sum(1 for r in rows if r.get("transfer_loss_ms") is not None)
    tms = [r["transfer_ms_window"] for r in rows if r.get("transfer_ms_window")]
    sd = st.pstdev(pl) if len(pl) >= 5 else None
    m = A.mde(sd, n)
    return {"n_sham": len(pl), "n_events": n, "sham_sd_ms": sd, "mde_ms": m, "mde_fraction": (m / st.median(tms)) if (m is not None and tms) else None}
for model in ("a31", "nano"):
    rows_all = []
    for bid, v in d.items():
        if v["model"] != model or v["path"] != "tcp":
            continue
        rows = [r for r in v["events"] if r["b"] == 16 and r["L"] == 32768]
        out[f"{model}|{bid}"] = calc(rows)
        rows_all += [dict(r, _bid=bid) for r in rows]
    out[f"{model}|both_boots_as_sealed"] = calc(rows_all)
    out[f"{model}|both_boots_without_stalled_epoch"] = calc([r for r in rows_all if not (r["_bid"] == "XLOAD_b1_a31_tcp" and r["epoch"] == 1)])
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
