#!/usr/bin/env python3
"""CPU 재분석·미감사·인용 불가 — 보조 자료에 같은 판별(자기 prefill 묶음 크기 등급)을 적용한다.  출력: SECONDARY_2026-12-14.json.

보조 자료는 decode 로그가 매 걸음이 아니어서(기본 간격 40, 1초 시각) decode 경로를 재구성할 수 없다.  prefill 쪽만 본다.
  S1 xfer_load Job pdmux-xfer-load-8469aca-20261122185634, 칸 S 4k x 16 (분리 모드 4 boot: b0/b1 x nvlink/tcp, 반복 5).
  S2 xfer_load probe 2026-11-23 (probe3_raw.tgz, n2.tgz: 분리 모드 3 boot, 4k x 16 반복 2) — /tmp/claude-1000/ 아래에 풀어 읽기만 함.
  S3 preempt Job 1 (pdmux-preempt-7c22f77-20261203052327) control boot 두 개: 같은 boot 안 meas0 vs meas1 (통합 모드, chunked prefill 8192, 512 토큰).
  S4 preempt probe 2026-12-02 (C0: 통합, radix 끔, 8 동시, 1k/8k): 서버 로그의 prefill 묶음 토큰 수 분포만(요청 단위 대응 불가).
[측정] = 출력 토큰·로그 줄 그대로, [유도] = 시각 묶기로 만든 prefill 묶음.
"""
from __future__ import annotations

import collections
import gzip
import itertools
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import mm_cpu_load as M  # noqa: E402

A, XA = M.A, M.XA
XLOAD = Path("/home/wonho/Experiments/KISTI/_vessl_fetch/pdmux-xfer-load-8469aca-20261122185634/results/xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw/boots")
P3 = [Path("/tmp/claude-1000/probe3_extract/out_nvlink/boot"), Path("/tmp/claude-1000/probe3_extract/out_tcp/boot"), Path("/tmp/claude-1000/probe3_n2/out_nvlink2/boot")]
PRE = Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results/preempt_runs/pdmux-preempt-7c22f77-20261203052327/raw/boots")
PROBE = Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results/preempt/probe_2026-12-02")
OUT = HERE / "SECONDARY_2026-12-14.json"


def cls(n):
    return None if n is None else ("4개" if n >= 4 else "1-3개")


def disagg_s_rows(bdir: Path) -> dict:
    """{(rep, i): {out, n}} for S_rep L=4096 n=16 meas."""
    ev = [json.loads(x) for x in (bdir / "events.jsonl").read_text().splitlines()]
    rts = XA.parse_req_time_stats((bdir / "prefill.log").read_text(errors="replace"))
    out = {}
    for e in ev:
        if e.get("kind") != "S_rep" or e.get("L") != 4096 or e.get("n") != 16 or e.get("phase") != "meas":
            continue
        ent = {}
        for r in e["requests"]:
            room = int(r["room"]) if r.get("room") not in (None, "None") else None
            if room in rts:
                ent[int(r["i"])] = rts[room]["forward_entry_s"]
        grp = A.group_batches(ent)
        for r in e["requests"]:
            oi = r["out_ids"]
            oi = json.loads(oi) if isinstance(oi, str) else oi
            i = int(r["i"])
            out[(e["rep"], i)] = {"out": oi, "n": len(grp[i]) if i in grp else None}
    return out


def tally(boots: dict) -> dict:
    t = collections.Counter()
    pos = collections.Counter()
    for (x, rx), (y, ry) in itertools.combinations(sorted(boots.items()), 2):
        for k in sorted(set(rx) & set(ry)):
            a, c = rx[k], ry[k]
            if not a["out"] or not c["out"] or len(a["out"]) < 16 or len(c["out"]) < 16:
                continue
            p = A.first_diff(a["out"], c["out"])
            same = cls(a["n"]) == cls(c["n"])
            t[(same, p is not None)] += 1
            if p is not None:
                pos[(same, p)] += 1
    return {"same_class": {"mismatch": t[(True, True)], "n": t[(True, True)] + t[(True, False)]},
            "diff_class": {"mismatch": t[(False, True)], "n": t[(False, True)] + t[(False, False)]},
            "first_diff_pos_same_class": dict(sorted(collections.Counter(p for (s, p), n in pos.items() for _ in range(n) if s).items())),
            "first_diff_pos_diff_class": dict(sorted(collections.Counter(p for (s, p), n in pos.items() for _ in range(n) if not s).items())),
            "n_hist": {b: dict(collections.Counter(str(v["n"]) for v in r.values())) for b, r in boots.items()}}


def s1():
    boots = {p.name.split(".")[0]: disagg_s_rows(p) for p in sorted(XLOAD.glob("XLOAD_b*_nano_*.attempt0"))}
    t = tally(boots)
    t["mismatch_rate_same_class"] = t["same_class"]["mismatch"] / t["same_class"]["n"]
    t["mismatch_rate_diff_class"] = t["diff_class"]["mismatch"] / t["diff_class"]["n"]
    return {"tag": "[측정] 출력 / [유도] prefill 묶음; 분리 모드 decode 경로는 재구성 불가(로그 간격 40); 판정에 쓰지 않음", "boots": sorted(boots), **t}


TGZ = [Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results/xfer_load/probe_2026-11-23/raw/probe3_raw.tgz"),
       Path("/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results/xfer_load/probe_2026-11-23/raw/n2.tgz")]


def _sha(p: Path):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def s2():
    boots = {}
    for p in P3:
        if (p / "events.jsonl").exists():
            boots[p.parent.name] = disagg_s_rows(p)
    prov = {"source_tgz_sha256": {str(t): _sha(t) for t in TGZ},
            "extract_sha256": {str(p / f): _sha(p / f) for p in P3 for f in ("events.jsonl", "prefill.log")},
            "note": "추출본은 /tmp/claude-1000 아래(git 밖)라 사라질 수 있다 — 재현은 위 tgz 를 빈 디렉터리에 다시 풀어(probe3_raw.tgz -> probe3_extract/, n2.tgz -> probe3_n2/) 같은 sha256 을 확인한 뒤에만. 판정에 쓰지 않음."}
    return {"tag": "[측정] 출력 / [유도] prefill 묶음; /tmp/claude-1000 에 푼 사본, 읽기만", "boots": sorted(boots), "provenance": prov, **tally(boots)}


_PB = re.compile(r"Prefill batch \[\d+\], #new-seq: (\d+), #new-token: (\d+)")


def s3():
    out = {"tag": "[측정] 같은 boot 안 meas0 vs meas1, 512 토큰 비교 / prefill 줄 최대 토큰 수"}
    for b in ("PF_rt_on_control0", "PF_rt_off_control0"):
        d = PRE / f"{b}.attempt0"
        log = (d / "server.log").read_text(errors="replace")
        maxtok = max((int(m.group(2)) for m in _PB.finditer(log)), default=None)
        o = {"max_prefill_batch_tokens_in_log": maxtok}
        for f in sorted((d / "rt").glob("L*.json")):
            L = f.stem
            runs = {}
            for k in (0, 1):
                g = d / "rt" / f"{L}_meas{k}.jsonl.gz"
                if g.exists():
                    rows = [json.loads(x) for x in gzip.open(g)]
                    runs[k] = {int(str(r["request_id"]).split("_")[-1]): (json.loads(r["out_ids"]) if isinstance(r["out_ids"], str) else r["out_ids"]) for r in rows}
            if 0 in runs and 1 in runs:
                diffs = [(i, A.first_diff(runs[0][i], runs[1][i], n=min(len(runs[0][i]), len(runs[1][i])))) for i in sorted(set(runs[0]) & set(runs[1]))]
                o[L] = {"n": len(diffs), "n_diff": sum(1 for _, p in diffs if p is not None), "first_diff": [p for _, p in diffs if p is not None]}
        cfg = json.loads((d / "boot.json").read_text())
        o["chunked_prefill_size"] = cfg["facts"].get("chunked_prefill_size")
        o["disable_radix_cache"] = cfg["facts"].get("disable_radix_cache")
        out[b] = o
    return out


def s4():
    log = (PROBE / "C0" / "server.log").read_text(errors="replace")
    h = collections.Counter(f"seq{m.group(1)}_tok{m.group(2)}" for m in re.finditer(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+)", log))
    return {"tag": "[측정] C0 서버 로그 prefill 줄 분포(요청 대응 없음); 출력 비교는 NOTE.txt/compare_outputs.txt 원문 인용: 1k 0/8, 8k 2/8 (C0 vs C0')",
            "prefill_line_hist": dict(h)}


def main():
    res = {"label": "CPU 재분석·미감사·인용 불가", "use": "S1–S4 는 판정에 쓰지 않는다(감사 r1)", "S1_xfer_load_S4kx16": s1(), "S2_xfer_load_probe3": s2(), "S3_preempt_job1_control": s3(), "S4_preempt_probe_C0": s4()}
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(res, ensure_ascii=False, default=str)[:3000])


if __name__ == "__main__":
    main()
