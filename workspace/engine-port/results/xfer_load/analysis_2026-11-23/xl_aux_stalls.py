"""봉인 밖 보조 계산 (2026-11-23). 배경 스트림 전체가 동시에 멈춘 구간(모든 스트림의 무수신 > 0.2 s)을
부팅·에폭별로 찾고, 어느 R 이벤트 창(sham 구간 / 전달 창 / 합류 창)에 걸쳤는지 적는다. 판정 입력이 아니다.
봉인 분석기 xl_analyze.py는 import만 한다(수정 없음)."""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here))
import xl_analyze as A  # noqa: E402

raw = Path(sys.argv[1]); out = Path(sys.argv[2]); THR = 0.2
plan = json.loads((raw / "plan.json").read_text())["plan"]
res = []
for b in plan["boots"]:
    p = A.last_ok_attempt(raw / "boots", b["boot_id"])
    if p is None:
        continue
    bg = A.read_bg(p)
    evs = [e for e in A.read_events(p) if e.get("kind") == "R_event"]
    for (bb, ep), recs in sorted(bg.items()):
        curves = [A.curve(r["chunks"]) for r in recs]
        curves = [c for c in curves if len(c[0]) > 1]
        if not curves:
            continue
        gaps_by_stream = []
        for cv in curves:
            t = cv[0]
            gaps_by_stream.append([(x, y) for x, y in zip(t, t[1:]) if y - x > THR])
        # intervals where EVERY stream is silent: intersect the first stream's long gaps with the others
        common = gaps_by_stream[0]
        for g in gaps_by_stream[1:]:
            nxt = []
            for (a0, a1) in common:
                for (c0, c1) in g:
                    lo, hi = max(a0, c0), min(a1, c1)
                    if hi - lo > THR:
                        nxt.append((lo, hi))
            common = nxt
        for (lo, hi) in common:
            near = []
            for e in evs:
                if e["b"] != bb or e.get("epoch") != ep:
                    continue
                ts = e["t_send_ns"] / 1e9
                td0 = (e.get("t_dec_first_ns") or 0) / 1e9
                td1 = (e.get("t_dec_end_ns") or 0) / 1e9
                near.append({"L": e["L"], "k": e["k"], "t_send_minus_stall_start_s": round(ts - lo, 3),
                             "stall_in_join_window": bool(td0 and td1 and lo < td1 and hi > td0), "error": bool(e.get("error"))})
            res.append({"boot": b["boot_id"], "b": bb, "epoch": ep, "stall_start_mono_s": round(lo, 3), "stall_s": round(hi - lo, 3), "n_streams": len(curves),
                        "events_in_epoch": near})
out.write_text(json.dumps(res, indent=1) + "\n")
for r in res:
    hits = [f"L{x['L']}k{x['k']}{'(join)' if x['stall_in_join_window'] else ''}" for x in r["events_in_epoch"] if x["stall_in_join_window"] or 0 < x["t_send_minus_stall_start_s"] < 12]
    print(r["boot"], "b", r["b"], "ep", r["epoch"], "stall", r["stall_s"], "s", hits)
