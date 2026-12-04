"""Cap-separation (capsep) figure: #running-req and KV pool usage over time, cap 174 vs cap 58, part A, seed 2 cells of 0.9 and 1.2 x lambda_sat.
Reads the fetched raw server logs (git-untracked preempt_runs/) and writes figures/capsep_timeseries_2026-12-04.png.  Descriptive only (no verdict)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import json
import pf_logparse as LP  # noqa: E402

RUNS = HERE.parent.parent / "preempt_runs" / "pdmux-preempt-09129c8-20261204063425" / "raw" / "boots"
ARMS = [("PF_n_off_c174_A.attempt0", "상한 174", "#2a78d6"), ("PF_n_off_c58_A.attempt0", "상한 58", "#eb6834")]
CELLS = [("f0.9_s2", "0.9 λsat (seed 2)"), ("f1.2_s2", "1.2 λsat (seed 2)")]


def series(boot: str, cell: str):
    meta = json.loads((RUNS / boot / "cells" / cell / "cell.json").read_text())
    t0 = meta["t_load_start_wall"]
    t1 = min(t0 + meta["cell_s"] + meta["drain_s"] + 5.0, (meta.get("metrics1") or {}).get("wall_s") or 1e18)
    rows = [r for r in LP.parse_stats((RUNS / boot / "server.log").read_text(errors="replace"))["rows"] if t0 <= r["t"] < t1]
    return [r["t"] - t0 for r in rows], [r["running"] for r in rows], [r["token_usage"] for r in rows]


def main():
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]  # same as reports/figures/make_current_figs.py (covers Hangul)
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.2), sharex="col", constrained_layout=True)
    for j, (cell, ctitle) in enumerate(CELLS):
        for boot, name, col in ARMS:
            t, run, kv = series(boot, cell)
            ax[0, j].plot(t, run, color=col, lw=1.4, label=name)
            ax[1, j].plot(t, kv, color=col, lw=1.4, label=name)
        ax[0, j].axhline(58, color="#888", lw=1, ls="--")
        ax[0, j].set_title(ctitle, fontsize=11)
        ax[1, j].axhline(1.0, color="#888", lw=1, ls="--")
        ax[1, j].set_ylim(0, 1.05)
        ax[1, j].set_xlabel("셀 시작 뒤 시간 (s)")
    ax[0, 0].set_ylabel("#running-req")
    ax[1, 0].set_ylabel("KV 풀 사용률 (full token usage)")
    ax[0, 0].legend(frameon=False, loc="upper left")
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#ddd", lw=0.6)
    fig.suptitle("캐시 끔·Mamba 칸 174, part A: 상한 174는 동시 요청 58을 넘고 KV 풀이 1.00까지 찼지만 회수 0건", fontsize=11)
    out = HERE / "capsep_timeseries_2026-12-04.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
