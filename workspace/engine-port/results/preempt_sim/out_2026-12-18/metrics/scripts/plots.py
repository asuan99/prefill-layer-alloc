import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B = "/tmp/claude-1000/s/950727573325/scratchpad/metrics/"
O = json.load(open(B + "ANALYSIS.json")); X = json.load(open(B + "EXTRA.json"))
TAG = "CPU replay (investment gate) - not a serving gain, do not cite"
# 1 decomposition
order = ["S:F0", "S:N*", "S:P*", "C:N3"] + [f"C:CN@{t}" for t in (0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0)] + [f"C:CP@{t}" for t in (0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0)] + ["C:FN", "C:FP1", "C:FP4", "SVsim:N6", "SVsim:P", "SV:F0", "SV:N3", "SV:N6", "SV:P"]
d = O["M2_decomp"]; fig, ax = plt.subplots(figsize=(13, 5)); bot = [0] * len(order)
for k, c, lab in (("ok", "#4caf50", "joint OK"), ("ttft_only_fail", "#2196f3", "TTFT-only fail"), ("cum_only_fail", "#ff9800", "cumulative-only fail"), ("both_fail", "#9e9e9e", "both fail")):
    v = [d[o][k] for o in order]; ax.bar(range(len(order)), v, bottom=bot, color=c, label=lab); bot = [a + b for a, b in zip(bot, v)]
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8); ax.set_ylabel("% of requests"); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
ax.set_title("Joint failure decomposition (eval windows 16; SV = 4 serving windows)\n" + TAG, fontsize=9); fig.tight_layout(); fig.savefig(B + "fig1_decomposition.png", dpi=130)
# 2 TPOT cliff
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5)); m = X["mults"]
for a, v in X["tpot_curve"].items(): ax[0].plot(m, v, marker="o", ms=3, label=a)
ax[0].axvline(5, ls="--", c="k", lw=0.8); ax[0].set_xlabel("scoring TPOT multiple of idle step (control uses 5x = 69 ms)"); ax[0].set_ylabel("joint %"); ax[0].legend(fontsize=8)
ax[0].set_title("Joint vs scoring TPOT (rescore, NOT retuned: gate 8)", fontsize=9)
c = X["tpot_curve"]
for (a, b) in (("FP1", "FN"), ("FP4", "FP1"), ("FP1", "N3")): ax[1].plot(m, [x - y for x, y in zip(c[a], c[b])], marker="o", ms=3, label=f"{a}-{b}")
ax[1].axhline(0, c="k", lw=0.5); ax[1].axhline(3, c="r", lw=0.5, ls=":"); ax[1].axvline(5, ls="--", c="k", lw=0.8); ax[1].set_xlabel("scoring TPOT multiple"); ax[1].set_ylabel("joint diff %p"); ax[1].legend(fontsize=8)
ax[1].set_title(TAG, fontsize=8); fig.tight_layout(); fig.savefig(B + "fig2_tpot_cliff.png", dpi=130)
# 3 theta curves
P = O["M3_panel"]; th = [0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0]
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for i, (k, lab) in enumerate((("joint", "joint %"), ("ttft_att", "TTFT attain %"), ("cum_att", "cumulative attain %"), ("goodput", "goodput (gate4) %"))):
    for fam, col in (("CN", "tab:blue"), ("CP", "tab:orange")): ax[i].plot(th, [P[f"C:{fam}@{t}"][k] for t in th], marker="o", c=col, label=f"{fam}@theta")
    for a, col, mk in (("N3", "k", "s"), ("FN", "tab:blue", "*"), ("FP1", "tab:orange", "*"), ("FP4", "tab:red", "*")): ax[i].axhline(P[f"C:{a}"][k], c=col, ls=":", lw=1, label=a)
    ax[i].set_xscale("log"); ax[i].set_xlabel("theta_g (s)"); ax[i].set_title(lab, fontsize=9)
ax[0].legend(fontsize=7); fig.suptitle("Constant-threshold grid vs formula arms (eval windows). " + TAG, fontsize=8); fig.tight_layout(); fig.savefig(B + "fig3_theta_metrics.png", dpi=130)
# 4 sim vs serving
fig, ax = plt.subplots(figsize=(6, 6)); M5 = O["M5"]
for k, col in (("joint", "tab:green"), ("ttft_att", "tab:blue"), ("cum_att", "tab:orange"), ("goodput", "tab:red")):
    xs = [M5[a][k]["sv"] for a in M5]; ys = [M5[a][k]["sim"] for a in M5]; ax.scatter(xs, ys, c=col, label=k)
    for a, x, y in zip(M5, xs, ys): ax.annotate(a, (x, y), fontsize=7)
ax.plot([35, 95], [35, 95], "k--", lw=0.7); ax.set_xlabel("serving (4 windows, %)"); ax.set_ylabel("simulator, same windows/specs (%)"); ax.legend(fontsize=8)
ax.set_title("Sim vs serving per metric (arms F0/N3/N6/P only)\n" + TAG, fontsize=8); fig.tight_layout(); fig.savefig(B + "fig4_sim_vs_serving.png", dpi=130)
print("done")
