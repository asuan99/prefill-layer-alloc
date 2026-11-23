"""Figures for ANALYSIS_XFER_LOAD_2026-11-23.html (2026-11-23, result-analyst).
Reads only the sealed analyzer output (ANALYSIS_REGISTERED_LOCAL.json) and the outside-seal per-event dump (AUX_R_EVENTS_outside_seal.json, per-boot dots only).
  python3 make_figures.py   (from this directory)"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
A = json.loads((here / "ANALYSIS_REGISTERED_LOCAL.json").read_text())
FIG = here / "figures"
FIG.mkdir(exist_ok=True)
COL = {"nano": "#1b9e9e", "a31": "#e6750a"}

# 1. receiving side: lost fraction per cell (95% cluster bootstrap), fold line, MDE limit
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, pth in zip(axes, ("nvlink", "tcp")):
    xt, xl = [], []
    x = 0
    for L in (4096, 32768):
        for b in (8, 16):
            for j, m in enumerate(("nano", "a31")):
                c = A["R"].get(f"{m}|{pth}|b{b}|L{L}")
                f = c["transfer_loss_fraction"] if c else None
                xx = x + (j - 0.5) * 0.3
                if f and f["point"] is not None:
                    ax.errorbar([xx], [f["point"]], yerr=[[f["point"] - f["lo"]], [f["hi"] - f["point"]]], fmt="o", color=COL[m], ms=5, capsize=3,
                                label=m if (L == 4096 and b == 8) else None)
                    for bid, v in c["loss_fraction_by_boot"].items():
                        if v["loss_fraction_mean"] is not None:
                            ax.plot([xx + 0.08], [v["loss_fraction_mean"]], "_", color="k", ms=7)
                    mde = c.get("mde_loss_fraction")
                    if mde is not None:
                        ax.plot([xx], [min(mde, 0.27)], marker="v" if mde <= 0.27 else "^", color=COL[m], mfc="none", ms=6)
            xt.append(x)
            xl.append(f"{L // 1024}k b={b}" + ("\n(judging)" if (L == 32768 and b == 16) else ""))
            x += 1
    ax.axhline(0.20, color="r", ls="--", lw=1)
    ax.text(-0.45, 0.205, "fold line 0.20 (upper bound must be below)", color="r", fontsize=7)
    ax.axhline(0.10, color="gray", ls=":", lw=1)
    ax.text(-0.45, 0.103, "MDE limit 0.10", color="gray", fontsize=7)
    ax.axvspan(2.5, 3.5, color="#eeeeff")
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylim(-0.06, 0.28)
    ax.set_title(f"{pth.upper()}: lost decode time / transfer time (95% CI); '-' = boot mean; hollow = MDE", fontsize=8)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("transfer_loss_fraction")
axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.93))
axes[1].annotate("a31 MDE 0.181 (> 0.10)\n-> UNRESOLVED", xy=(3.15, 0.27), xytext=(1.3, 0.24), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
fig.tight_layout()
fig.savefig(FIG / "r_loss_fraction_by_cell.png", dpi=130)
plt.close(fig)

# 2. formula check: measured 32k-4k extra step vs analytic prediction
fig, ax = plt.subplots(figsize=(9, 4))
keys = [(m, p, b) for m in ("nano", "a31") for p in ("nvlink", "tcp") for b in (8, 16)]
for i, (m, p, b) in enumerate(keys):
    c = A["JOIN_CHECK"].get(f"{m}|{p}|b{b}")
    if not c:
        continue
    d = c["measured_diff_ms"]
    pt, lo, hi = d["point"], d["lo"], d["hi"]
    ax.errorbar([i], [pt], yerr=[[pt - lo], [hi - pt]], fmt="o", color=COL[m], capsize=3)
    ax.plot([i - 0.3, i + 0.3], [c["predicted"]["diff_ms"]] * 2, color="k", lw=2)
    if d["n_boots"] < 2:
        ax.text(i, hi + 0.3, "1 boot", ha="center", fontsize=7)
    if hi > 6:
        ax.text(i, 5.6, f"{pt:.1f} [{lo:.1f}, {hi:.1f}]\n1 event 46.7 ms", ha="center", fontsize=7, color="#b00")
ax.set_ylim(-1.8, 6.5)
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([f"{m}\n{p} b={b}" for m, p, b in keys], fontsize=8)
ax.set_ylabel("(32k join extra step) - (4k join extra step) [ms]")
ax.set_title("Persisting cost after join: measured (dot, 95% CI) vs analytic (2s+k*c)/BW difference (black bar)", fontsize=9)
ax.axhline(0, color="gray", lw=0.5)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "join_diff_vs_formula.png", dpi=130)
plt.close(fig)

# 3. sending side (descriptive): X-bar / P1 by concurrency n, per boot
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, L in zip(axes, (4096, 32768)):
    for m in ("nano", "a31"):
        for p, ls in (("nvlink", "-"), ("tcp", "--")):
            ns, ys = [], []
            for n in (1, 4, 8, 16):
                c = A["S"].get(f"{m}|{p}|L{L}|n{n}")
                if not c:
                    continue
                for bid, v in c["boots"].items():
                    if v["ratio"] is not None and v["ratio"] > 0:
                        ax.plot([n], [v["ratio"]], "o", color=COL[m], mfc="none" if p == "tcp" else COL[m], ms=4)
                if c["ratio_mean_over_boots"] is not None and c["ratio_mean_over_boots"] > 0:
                    ns.append(n)
                    ys.append(c["ratio_mean_over_boots"])
            if ns:
                ax.plot(ns, ys, ls, color=COL[m], lw=1, label=f"{m} {p}")
    for yv in (0.2, 0.5):
        ax.axhline(yv, color="gray", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16])
    ax.set_xticklabels(["1", "4", "8", "16"])
    ax.set_xlabel("concurrent long requests n")
    ax.set_title(f"S (descriptive, no label): X-bar / P1, L={L} (dotted 0.2/0.5 = reference lines only)", fontsize=8)
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("X-bar / P1 (log)")
axes[0].legend(fontsize=7)
axes[0].text(4, 0.006, "nano tcp 4k n=4: boot1 value negative\n(log_rounded rep) - not plotted", fontsize=6.5, color="#b00")
fig.tight_layout()
fig.savefig(FIG / "s_ratio_by_n.png", dpi=130)
plt.close(fig)
print("figures written:", sorted(p.name for p in FIG.iterdir()))
