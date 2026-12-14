#!/usr/bin/env python3
"""CPU 재분석·미감사·인용 불가 — 동시 요청 출력 불일치(선점 없음) 원인 좁히기, 데이터 적재 층.

xfer_grid Job pdmux-xfer-grid-e6ccbb4-20261201104622 원시 자료(저장소 밖 _vessl_fetch)를 읽어 요청 단위 표를 만든다.
기존 봉인 분석 코드(xfer_grid/xg_analyze.py, xfer_load/xl_analyze.py)는 import만 하고 고치지 않는다.

[측정] = 로그·클라이언트 기록에 그대로 있는 값.  [유도] = 로그 순서로 재구성한 값(요청별 decode 묶음 크기, 패딩 graph 크기 등).
"""
from __future__ import annotations

import bisect
import json
import os
import re
import sys
from pathlib import Path

MAIN = Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results")
sys.path.insert(0, str(MAIN / "xfer_grid"))
import xg_analyze as A  # noqa: E402
import xg_spec as G  # noqa: E402
import xl_analyze as XA  # noqa: E402

RUN = "pdmux-xfer-grid-e6ccbb4-20261201104622"
RAW = Path(f"/home/wonho/Experiments/KISTI/_vessl_fetch/{RUN}/results/xfer_grid_runs/{RUN}/raw")
GRAPH_BS = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]          # boot.json captured_cuda_graph_bs (6 boots 동일, 검증은 load_boots)
FORK_PREV = 2254                                               # 출력 본문에서 1317/1455 갈림이 생기는 앞 토큰(관찰값, 아래 fork_positions 참조)

_LINE_T = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?\] ")
_DEC = re.compile(r"Decode batch \[(\d+)\], #running-req: (\d+),.*?cuda graph: (\w+)")
_PRE = re.compile(r"Prefill batch \[(\d+)\], #new-seq: (\d+), #new-token: (\d+)")
_FIN_U = re.compile(r"Req Time Stats\(rid=([^,]+), input len=(\d+), output len=(\d+), type=unified\): queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms, start_time=([\d.]+)")
_FIN_D = re.compile(r"Req Time Stats\(rid=[^,]+, bootstrap_room=(\d+), input len=(\d+), output len=(\d+), type=(decode|prefill)\)")
_START_P = re.compile(r"Req Time Stats\(rid=[^,]+, bootstrap_room=(\d+), input len=\d+, output len=\d+, type=prefill\).*?start=([\d.]+)")


def padded(n: int) -> int:
    i = bisect.bisect_left(GRAPH_BS, n)
    return GRAPH_BS[i] if i < len(GRAPH_BS) else n


def parse_seq(text: str) -> list:
    """서버 로그를 실행 순서대로: ('D', ct, running, graph, wall) / ('P', ct, nseq, ntok, wall) / ('F', key, wall).  F의 key = unified rid 또는 bootstrap_room(int)."""
    out = []
    for ln in text.splitlines():
        m = _LINE_T.match(ln)
        if not m:
            continue
        wall = A._utc_sec(m.group(1)) + (float(m.group(2)) if m.group(2) else 0.0)
        d = _DEC.search(ln)
        if d:
            out.append(("D", int(d.group(1)), int(d.group(2)), d.group(3) == "True", wall))
            continue
        p = _PRE.search(ln)
        if p:
            out.append(("P", int(p.group(1)), int(p.group(2)), int(p.group(3)), wall))
            continue
        f = _FIN_U.search(ln)
        if f:
            out.append(("F", f.group(1), wall))
            continue
        f = _FIN_D.search(ln)
        if f:
            out.append(("F", int(f.group(1)), wall))
    return out


def decode_windows(seq: list, n_steps: int = G.MM_OUT - 1, shift: int = 0) -> dict:
    """[유도] {key: [(running, graph_flag, wall), ...] 길이 n_steps}: 위치 1..15를 만든 decode 한 걸음씩.
    규칙: 요청 종료 줄(Req Time Stats) 직전의 Decode 줄 14개 + 직후의 Decode 줄 1개(마지막 토큰을 만든 걸음은 같은 결과 처리에서 종료 줄 뒤에 찍힌다;
    overlap 스케줄러).  각 Decode 줄 = GPU가 실행한 decode 한 번(같은 ct 번호가 두 번 찍히는 것도 실행 두 번)."""
    dpos = [i for i, r in enumerate(seq) if r[0] == "D"]
    out = {}
    for j, r in enumerate(seq):
        if r[0] != "F":
            continue
        k = bisect.bisect_left(dpos, j)
        npre, npost = n_steps - 1 - shift, 1 + shift          # shift != 0 은 정렬 민감도 점검용(mm_cpu_analyze.alignment_check)
        pre = dpos[max(0, k - npre):k]
        post = dpos[k:k + npost]
        if len(pre) != npre or len(post) != npost:
            continue
        out.setdefault(r[1], [(seq[i][2], seq[i][3], seq[i][4]) for i in pre + post])
    return out


def unified_starts(text: str) -> dict:
    return {m.group(1): float(m.group(6)) for m in _FIN_U.finditer(text)}


def prefill_starts(text: str) -> dict:
    return {int(m.group(1)): float(m.group(2)) for m in _START_P.finditer(text)}


def load_boots() -> dict:
    plan = json.loads((RAW / "plan.json").read_text())["plan"]
    out = {}
    for b in plan["boots"]:
        if b["kind"] not in ("U", "D"):
            continue
        lb = A.load_attempt(RAW, b)
        bj = json.loads((lb["dir"] / "boot.json").read_text())
        assert bj["captured_cuda_graph_bs"] == GRAPH_BS, bj["captured_cuda_graph_bs"]
        out[b["boot_id"]] = lb
    return out


def build_requests(boots: dict, shift: int = 0) -> dict:
    """{boot: {(rep, bundle, i): row}}.  row: out_ids, lp_tok, lp_top [측정]; prefill 묶음(구성원·크기·묶음 안 순서·burst 안 몇 번째 묶음) [유도: 로그 시각 묶기];
    decode 걸음별 running / 패딩 graph 크기 [유도: 로그 순서]."""
    res = {}
    for bid, b in boots.items():
        mode = b["meta"]["mode"]
        reqs = A.mm_requests(b["events"])
        bm = A.batch_membership(reqs, b["dir"], mode)
        if mode == "unified":
            txt = (b["dir"] / "unified.log").read_text(errors="replace")
            seq = parse_seq(txt)
            starts = unified_starts(txt)
            dkey = lambda r: r.get("rid")  # noqa: E731
            pstart = lambda r: starts.get(r.get("rid"))  # noqa: E731
            fwd = {k: v["forward_entry_s"] for k, v in A.parse_unified_stats(txt).items()}
            pfkey = dkey
        else:
            dtxt = (b["dir"] / "decode.log").read_text(errors="replace")
            ptxt = (b["dir"] / "prefill.log").read_text(errors="replace")
            seq = parse_seq(dtxt)
            ps = prefill_starts(ptxt)
            dkey = lambda r: r.get("room")  # noqa: E731
            pstart = lambda r: ps.get(r.get("room"))  # noqa: E731
            fwd = {k: v["forward_entry_s"] for k, v in XA.parse_req_time_stats(ptxt).items()}
            pfkey = dkey
            dstats = XA.parse_decode_stats(dtxt)
        win = decode_windows(seq, shift=shift)
        rows = {}
        # prefill 묶음 순서: burst(rep, bundle) 안에서 forward-entry 시각 순서
        burst_batches = {}
        for k, r in reqs.items():
            mem = bm.get(k)
            if mem is None:
                continue
            burst_batches.setdefault(k[:2], set()).add(mem)
        for k, r in reqs.items():
            mem = bm.get(k)
            row = {"out_ids": r.get("out_ids"), "lp_tok": r.get("lp_tok"), "lp_top": r.get("lp_top"),
                   "t_send_ns": r.get("t_send_ns"), "t_first_ns": r.get("t_first_ns"), "t_end_ns": r.get("t_end_ns")}
            if mem is not None:
                rep, bun = k[0], k[1]
                st_of = {m: pstart(reqs[(rep,) + m]) for m in mem}
                order = sorted(mem, key=lambda m: (st_of[m] if st_of[m] is not None else 1e18, m))
                bl = sorted(burst_batches[k[:2]], key=lambda mm: min(fwd.get(pfkey(reqs[(rep,) + x]), 1e18) for x in mm))
                row.update({"pf_members": list(mem), "pf_n": len(mem), "pf_idx": order.index(k[1:]), "pf_order": [list(x) for x in order],
                            "pf_batch_ordinal": bl.index(mem), "pf_n_batches": len(bl), "pf_sizes_in_burst": [len(x) for x in bl]})
            w = win.get(dkey(r))
            if w is not None:
                row["dec_running"] = [x[0] for x in w]
                row["dec_graph"] = [x[1] for x in w]
                row["dec_padded"] = [padded(x[0]) for x in w]
                row["dec_first_wall"] = w[0][2]
            if mode != "unified":
                ds = dstats.get(r.get("room"))
                if ds is not None:
                    row["dec_seen_mono_s"] = ds["seen_s"]
            row["wall_off"] = None
            rows[k] = row
        # 단조 시계 -> 벽시계 오프셋(burst 이벤트의 wall_ref)
        for e in b["events"]:
            if e.get("kind") == "MM_BURST" and e.get("wall_ref"):
                off = e["wall_ref"]["wall_s"] - e["wall_ref"]["perf_ns"] / 1e9
                for r in e["requests"]:
                    kk = (e["rep"], e["bundle"], r["i"])
                    if kk in rows:
                        rows[kk]["wall_off"] = off
        res[bid] = {"mode": mode, "rows": rows, "n_decode_lines": sum(1 for x in seq if x[0] == "D")}
    return res


def window_checks(reqrows: dict) -> dict:
    """[유도] 창 재구성 점검. unified: 15걸음 모두 running==16 인가(동시 burst).  disagg: decode 쪽이 요청을 본 시각(seen) <= 창 첫 걸음 시각(+5 ms)."""
    out = {}
    for bid, b in reqrows.items():
        c = {"n": 0, "have_window": 0, "seen_le_first": 0, "seen_checked": 0}
        for k, r in b["rows"].items():
            c["n"] += 1
            if "dec_running" not in r:
                continue
            c["have_window"] += 1
            if b["mode"] != "unified" and r.get("dec_seen_mono_s") is not None and r["wall_off"] is not None:
                c["seen_checked"] += 1
                c["seen_le_first"] += (r["dec_seen_mono_s"] + r["wall_off"]) <= r["dec_first_wall"] + 0.005
        out[bid] = c
    return out
