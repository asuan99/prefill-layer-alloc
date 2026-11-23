"""봉인 밖 보조 계산 (2026-11-23). 봉인 분석기 xl_analyze.py를 수정하지 않고 import만 해서
R 이벤트별 기록(r_boot 출력)과 sham 값을 그대로 덤프한다. 판정 입력이 아니다."""
import json, sys, statistics as st
from pathlib import Path
here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here))
import xl_analyze as A  # noqa: E402

raw = Path(sys.argv[1]); out = Path(sys.argv[2])
plan = json.loads((raw / "plan.json").read_text())["plan"]
boots = {}
for b in plan["boots"]:
    p = A.last_ok_attempt(raw / "boots", b["boot_id"])
    if p is not None:
        boots[b["boot_id"]] = A.load_boot(p, b)
tc = A.token_cross_check(boots)
res = {}
for bid, lb in boots.items():
    recs = A.r_boot(lb["events"], A.read_bg(lb["dir"]), lb["rts"], tc["excluded"], bid)
    rows = []
    for r in recs:
        rows.append({k: r.get(k) for k in ("b", "L", "k", "epoch", "xfer_ms", "window_source", "error", "bg_alive_both", "token_mismatch",
                                            "transfer_loss_ms", "transfer_ms_window", "transfer_loss_ms_tc", "placebo_loss_ms", "placebo_transfer",
                                            "join_extra_ms", "join", "placebo_join", "base_step_ms", "base_drift_pct_per_1000_tokens", "w_transfer", "w_join")})
        if rows[-1]["error"]:
            rows[-1]["error"] = str(rows[-1]["error"])[:120]
    res[bid] = {"model": lb["meta"]["model"], "path": lb["meta"]["path"], "events": rows}
def _r(x):   # 4 decimals: the dump is a diagnostic; long float tails trip the citation-stop regex by digit coincidence
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, list):
        return [_r(v) for v in x]
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    return x
out.write_text(json.dumps(_r(res), indent=1, default=str) + "\n")
