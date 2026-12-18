import sys, json, math, random, pickle, gzip, statistics as st
sys.path.insert(0, "/tmp/claude-1000/s/950727573325/scratchpad/metrics")
import lib as Lb
M = Lb.M; pct = Lb.pct; TPOT = Lb.TPOT
D = Lb.load()
SV = pickle.load(gzip.open("/tmp/claude-1000/s/950727573325/scratchpad/metrics/runs/sv.pkl.gz"))
OUT = {}
# features per (fam, arm) -> {w: [feat]}
F = {key: {w: [Lb.req_feats(q) for q in pw[w]] for w in pw} for key, pw in D.items()}
FS = {a: {w: [dict(Lb.req_feats(q[:6]), complete=q[6]) for q in pw[w]] for w in pw} for a, pw in SV.items()}
WIN = sorted(next(iter(F.values())))

def flags(r, **kw):
    t = Lb.ttft_ok(r, kw.get("kmul", 1.0)); c = Lb.cum_ok(r, kw.get("tpot", TPOT), kw.get("allow", 0), kw.get("frac"), kw.get("slack", 0.0))
    return t, c

BOOT_SEED, NB = 20261214, 10000
def boot(da, db, wins, fn):
    """window-paired bootstrap of pooled difference (percentile), as ps_gate.boot_ci. fn(r)->bool."""
    ca = {w: (sum(fn(r) for r in da[w]), len(da[w])) for w in wins}; cb = {w: sum(fn(r) for r in db[w]) for w in wins}
    pt = 100 * (sum(ca[w][0] for w in wins) - sum(cb[w] for w in wins)) / sum(ca[w][1] for w in wins)
    rng = random.Random(BOOT_SEED); ds = []
    for _ in range(NB):
        s = [rng.choice(wins) for _ in wins]; n = sum(ca[w][1] for w in s)
        ds.append(100 * (sum(ca[w][0] for w in s) - sum(cb[w] for w in s)) / n)
    ds.sort()
    return pt, (ds[int(0.025 * NB)], ds[int(0.975 * NB) - 1]), [100 * (ca[w][0] - cb[w]) / ca[w][1] for w in wins]

# ---------------- M1: mechanism of insensitivity
def m1(key):
    rs = [r for w in WIN for r in F[key][w]]
    fail = [r for r in rs if not Lb.cum_ok(r)]
    # first late token index and bank: lateness = t_i - f - i*tpot
    def first_late(r):
        f = r["tok"][0]
        for i, t in enumerate(r["tok"]):
            if t > f + i * TPOT + 1e-9: return i
        return None
    fl = [first_late(r) for r in fail]
    one_chunk = [r for r in rs if 0.5 <= r["maxgap"] <= 1.5]
    return {"n": len(rs), "cum_fail": len(fail), "cum_fail_pct": 100 * len(fail) / len(rs),
            "fail_maxgap_p50": pct([r["maxgap"] for r in fail], 50), "fail_maxgap_p95": pct([r["maxgap"] for r in fail], 95),
            "fail_first_late_idx_p50": pct(fl, 50), "fail_first_late_idx_p90": pct(fl, 90),
            "fail_late_tokens_frac_p50": pct([r["nlate"] / max(1, r["n_out"] - 1) for r in fail], 50),
            "maxgap_p50_all": pct([r["maxgap"] for r in rs], 50), "maxgap_p95_all": pct([r["maxgap"] for r in rs], 95),
            "n_req_one_chunk_maxgap(0.5-1.5s)": len(one_chunk), "one_chunk_cum_fail_pct": 100 * sum(not Lb.cum_ok(r) for r in one_chunk) / max(1, len(one_chunk)),
            "req_maxgap_gt_1.5s_pct": 100 * sum(r["maxgap"] > 1.5 for r in rs) / len(rs),
            "cum_fail_given_maxgap_gt_1.5": 100 * sum((not Lb.cum_ok(r)) for r in rs if r["maxgap"] > 1.5) / max(1, sum(r["maxgap"] > 1.5 for r in rs)),
            "cum_fail_given_maxgap_le_0.5": 100 * sum((not Lb.cum_ok(r)) for r in rs if r["maxgap"] <= 0.5) / max(1, sum(r["maxgap"] <= 0.5 for r in rs)),
            "n_out_p50": pct([r["n_out"] for r in rs], 50)}
OUT["M1"] = {str(k): m1(k) for k in [("S", "F0"), ("S", "N*"), ("S", "P*"), ("C", "N3"), ("C", "FN"), ("C", "FP1"), ("C", "FP4"), ("C", "CP@4.0")]}

# ---------------- M2: decomposition
def decomp(rs_by_w, wins):
    rs = [r for w in wins for r in rs_by_w[w]]; n = len(rs)
    c = {"ok": 0, "ttft_only_fail": 0, "cum_only_fail": 0, "both_fail": 0}
    for r in rs:
        t, cu = flags(r)
        c["ok" if t and cu else ("ttft_only_fail" if cu else ("cum_only_fail" if t else "both_fail"))] += 1
    return {k: 100 * v / n for k, v in c.items()} | {"n": n}
def flipdec(a, b, wins):
    """per-request (same arrival) attribution of joint_a - joint_b"""
    out = {"via_cum": 0, "via_ttft": 0, "via_both": 0, "gain": 0, "loss": 0}
    n = 0
    for w in wins:
        bb = {r["id"]: r for r in b[w]}
        for r in a[w]:
            s = bb[r["id"]]; n += 1
            ta, ca = flags(r); tb, cb = flags(s); ja, jb = ta and ca, tb and cb
            if ja == jb: continue
            d = 1 if ja else -1; out["gain" if d > 0 else "loss"] += 1
            if ta == tb: out["via_cum"] += d
            elif ca == cb: out["via_ttft"] += d
            else: out["via_both"] += d
    return {k: (100 * v / n if k.startswith("via") else v) for k, v in out.items()} | {"d_joint": 100 * (out["gain"] - out["loss"]) / n}
armsC = ["N3", "FN", "FP1", "FP4", "FP1 noPb"] + [f"CN@{g}" for g in (0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0)] + [f"CP@{g}" for g in (0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0)]
OUT["M2_decomp"] = {f"C:{a}": decomp(F[("C", a)], WIN) for a in armsC} | {f"S:{a}": decomp(F[("S", a)], WIN) for a in ("F0", "N*", "P*")}
SVW = [0, 8, 16, 24]
OUT["M2_decomp"] |= {f"SV:{a}": decomp(FS[a], SVW) for a in ("F0", "N3", "N6", "P")}
OUT["M2_decomp"] |= {f"SVsim:{a}": decomp(F[("P", a)], SVW) for a in ("F0", "N3", "N6", "P")}
PAIRS = [("C", "FP1", "C", "FN"), ("C", "FP4", "C", "FP1"), ("C", "FP1", "C", "N3"), ("C", "FN", "C", "N3"), ("C", "CP@4.0", "C", "CN@4.0"), ("S", "P*", "S", "N*"), ("S", "N*", "S", "F0")]
OUT["M2_flips"] = {f"{a}-{c}": flipdec(F[(f1, a)], F[(f2, c)], WIN) for f1, a, f2, c in PAIRS}
# serving flips: match by order within window (ids differ: s{round}r{i} vs w{k}r{i})
def sv_flip(x, y):
    o = {"via_cum": 0, "via_ttft": 0, "via_both": 0, "gain": 0, "loss": 0}; n = 0
    for w in SVW:
        bb = {r["id"]: r for r in FS[y][w]}
        for r in FS[x][w]:
            s = bb[r["id"]]; n += 1
            ta, ca = flags(r); tb, cb = flags(s); ca = ca and r["complete"]; cb = cb and s["complete"]
            ja, jb = ta and ca, tb and cb
            if ja == jb: continue
            d = 1 if ja else -1; o["gain" if d > 0 else "loss"] += 1
            o["via_cum" if ta == tb else ("via_ttft" if ca == cb else "via_both")] += d
    return {k: (100 * v / n if k.startswith("via") else v) for k, v in o.items()} | {"d_joint": 100 * (o["gain"] - o["loss"]) / n}
OUT["M2_flips"] |= {f"SV {x}-{y}": sv_flip(x, y) for x, y in (("P", "N6"), ("P", "N3"), ("N6", "N3"), ("N6", "F0"))}

# ---------------- M3: metric panel
def panel(rs_by_w, wins, complete_key=False):
    rs = [r for w in wins for r in rs_by_w[w]]; n = len(rs)
    tt = [r["ttft"] for r in rs]; mg = [r["maxgap"] for r in rs]
    o = {"joint": 100 * sum(Lb.ttft_ok(r) and Lb.cum_ok(r) and (r.get("complete", True)) for r in rs) / n,
         "ttft_att": 100 * sum(Lb.ttft_ok(r) for r in rs) / n, "cum_att": 100 * sum(Lb.cum_ok(r) and r.get("complete", True) for r in rs) / n,
         "goodput": 100 * sum(Lb.goodput_ok(r) for r in rs) / n,
         "ttft_p50": pct(tt, 50), "ttft_p95": pct(tt, 95), "ttft_p99": pct(tt, 99),
         "maxstall_p50": pct(mg, 50), "maxstall_p95": pct(mg, 95), "maxstall_p99": pct(mg, 99),
         "stalls_gt_tpot_per_req": sum(sum(g > TPOT for g in r["gaps"]) for r in rs) / n,
         "stalls_gt_0.5s_per_req": sum(sum(g > 0.5 for g in r["gaps"]) for r in rs) / n,
         "late_tok_frac_mean": 100 * sum(r["nlate"] for r in rs) / max(1, sum(r["n_out"] - 1 for r in rs)),
         "maxlate_p50": pct([r["maxlate"] for r in rs], 50), "maxlate_p95": pct([r["maxlate"] for r in rs], 95),
         "near_cum_edge_pct(|maxlate|<=TPOT)": 100 * sum(abs(r["maxlate"]) <= TPOT for r in rs) / n,
         "near_ttft_edge_pct(+-10%)": 100 * sum(abs(r["ttft"] / r["T"] - 1) <= 0.1 for r in rs) / n,
         "S_ttft_att": None, "S_ttft_p95": None}
    for c in M.CLASS_NAMES:
        rc = [r for r in rs if r["cls"] == c]
        o[f"{c}_joint"] = 100 * sum(Lb.ttft_ok(r) and Lb.cum_ok(r) and r.get("complete", True) for r in rc) / len(rc)
        o[f"{c}_ttft_att"] = 100 * sum(Lb.ttft_ok(r) for r in rc) / len(rc)
        o[f"{c}_cum_att"] = 100 * sum(Lb.cum_ok(r) for r in rc) / len(rc)
        o[f"{c}_ttft_p95"] = pct([r["ttft"] for r in rc], 95)
    o["S_ttft_att"], o["S_ttft_p95"] = o["S_ttft_att"], o["S_ttft_p95"]
    # throughput: output tokens / sum over windows of (last token - first send)
    dur = sum(max(r["tok"][-1] for r in rs_by_w[w]) - min(r["tok"][0] - r["ttft"] for r in rs_by_w[w]) for w in wins)
    o["tok_per_s"] = sum(r["n_out"] for r in rs) / dur
    o["makespan_s_sum"] = dur
    o["n_complete"] = sum(r.get("complete", True) for r in rs)
    o["e2e_p95"] = pct([r["tok"][-1] - (r["tok"][0] - r["ttft"]) for r in rs], 95)
    return o
OUT["M3_panel"] = {f"C:{a}": panel(F[("C", a)], WIN) for a in armsC + ["FN x1.0", "FP1 x1.0", "FN x0.9", "FP1 x0.9"]} | {f"S:{a}": panel(F[("S", a)], WIN) for a in ("F0", "N*", "P*")}
OUT["M3_panel"] |= {f"SV:{a}": panel(FS[a], SVW) for a in ("F0", "N3", "N6", "P")} | {f"SVsim:{a}": panel(F[("P", a)], SVW) for a in ("F0", "N3", "N6", "P")}
# rank correlation across deterministic cost-rule arms
grid = [f"C:{a}" for a in armsC + ["FN x1.0", "FP1 x1.0", "FN x0.9", "FP1 x0.9"]]
keys = [k for k in OUT["M3_panel"][grid[0]] if k not in ("joint",) and isinstance(OUT["M3_panel"][grid[0]][k], (int, float))]
jv = [OUT["M3_panel"][g]["joint"] for g in grid]
OUT["M3_spearman_vs_joint"] = {k: M.spearman(jv, [OUT["M3_panel"][g][k] for g in grid]) for k in keys}
# within each theta curve
for fam in ("CN", "CP"):
    g2 = [f"C:{fam}@{t}" for t in (0.1, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0)]
    jv2 = [OUT["M3_panel"][g]["joint"] for g in g2]
    OUT[f"M3_spearman_theta_{fam}"] = {k: M.spearman(jv2, [OUT["M3_panel"][g][k] for g in g2]) for k in ("ttft_att", "cum_att", "goodput", "ttft_p99", "maxstall_p95", "S_ttft_att", "S_joint")}

# ---------------- M4: rescoring sensitivity (metric property only; NOT retuning)
SC = {"base": {}}
for m in (3, 4, 5, 6, 7, 8, 10): SC[f"tpot{m}x"] = {"tpot": m * Lb.R.idle_step()}
for km in (0.6, 1.4, 2.0): SC[f"T_k{5*km:g}"] = {"kmul": km}
for a in (1, 2, 5, 10): SC[f"late<={a}"] = {"allow": a}
for fr in (0.01, 0.05, 0.10): SC[f"late<={int(fr*100)}%"] = {"frac": fr}
for sl in (0.1, 0.5, 1.0, 2.0): SC[f"slack+{sl}s"] = {"slack": sl}
CMP = [("FP1", "FN"), ("FP4", "FP1"), ("FP1", "N3"), ("FN", "N3"), ("CP@4.0", "CN@4.0")]
OUT["M4"] = {}
for name, kw in SC.items():
    fn = lambda r, kw=kw: all(flags(r, **kw))
    row = {}
    for a in ("N3", "FN", "FP1", "FP4", "CN@4.0", "CP@4.0"):
        rs = [r for w in WIN for r in F[("C", a)][w]]; row[a] = 100 * sum(fn(r) for r in rs) / len(rs)
    for a, b in CMP:
        pt, ci, pw = boot(F[("C", a)], F[("C", b)], WIN, fn)
        row[f"{a}-{b}"] = {"d": pt, "ci": ci, "win_sd": st.pstdev(pw), "win_min": min(pw), "win_max": max(pw)}
    OUT["M4"][name] = row
# sealed main P*-N* under rescoring (old insensitive arms)
OUT["M4_sealed"] = {}
for name, kw in SC.items():
    fn = lambda r, kw=kw: all(flags(r, **kw))
    pt, ci, pw = boot(F[("S", "P*")], F[("S", "N*")], WIN, fn)
    OUT["M4_sealed"][name] = {"d": pt, "ci": ci}
# concentration of FP1-FN, FP4-FP1, FP1-N3 joint flips
def conc(a, b):
    A_, B_ = F[("C", a)], F[("C", b)]
    pw = []; cls = {c: [0, 0] for c in M.CLASS_NAMES}; outlen = {"gain": [], "loss": []}
    for w in WIN:
        bb = {r["id"]: r for r in B_[w]}; g = l = 0
        for r in A_[w]:
            s = bb[r["id"]]; ja = all(flags(r)); jb = all(flags(s))
            if ja and not jb: g += 1; cls[r["cls"]][0] += 1; outlen["gain"].append(r["n_out"])
            if jb and not ja: l += 1; cls[r["cls"]][1] += 1; outlen["loss"].append(r["n_out"])
        pw.append((w, g, l, g - l))
    net = sum(x[3] for x in pw); srt = sorted(pw, key=lambda x: -x[3])
    return {"gain": sum(x[1] for x in pw), "loss": sum(x[2] for x in pw), "net": net, "top3_window_share_of_net": sum(x[3] for x in srt[:3]) / net if net else None,
            "per_window_net": {x[0]: x[3] for x in pw}, "class_gain_loss": cls, "gain_outlen_p50": pct(outlen["gain"], 50), "loss_outlen_p50": pct(outlen["loss"], 50)}
OUT["M4_concentration"] = {f"{a}-{b}": conc(a, b) for a, b in CMP}

# ---------------- M5: serving vs sim (same 4 windows, same arm specs)
OUT["M5"] = {}
for a in ("F0", "N3", "N6", "P"):
    s, m = OUT["M3_panel"][f"SV:{a}"], OUT["M3_panel"][f"SVsim:{a}"]
    OUT["M5"][a] = {k: {"sv": s[k], "sim": m[k], "sim-sv": m[k] - s[k]} for k in ("joint", "ttft_att", "cum_att", "goodput", "ttft_p50", "ttft_p95", "ttft_p99", "maxstall_p50", "maxstall_p95", "stalls_gt_tpot_per_req", "stalls_gt_0.5s_per_req", "S_ttft_att", "S_joint", "L_cum_att", "XL_cum_att", "late_tok_frac_mean")}
# per-request agreement sim vs serving (matched by index order within window)
agree = {}
for a in ("F0", "N3", "N6", "P"):
    c = {"ttft": [0, 0], "cum": [0, 0], "joint": [0, 0], "len_mismatch": 0}
    for w in SVW:
        ss = sorted(FS[a][w], key=lambda r: int(r["id"].split("r")[-1])); mm = sorted(F[("P", a)][w], key=lambda r: int(r["id"].split("r")[-1]))
        for x, y in zip(ss, mm):
            if x["L"] != y["L"]: c["len_mismatch"] += 1; continue
            tx, cx = flags(x); ty, cy = flags(y); cx = cx and x["complete"]
            for k, u, v in (("ttft", tx, ty), ("cum", cx, cy), ("joint", tx and cx, ty and cy)):
                c[k][0] += u == v; c[k][1] += 1
    agree[a] = {k: (100 * v[0] / v[1] if isinstance(v, list) else v) for k, v in c.items()}
OUT["M5_req_agreement_pct"] = agree
# arm differences sim vs serving
def dpp(src, a, b, key): return OUT["M3_panel"][f"{src}:{a}"][key] - OUT["M3_panel"][f"{src}:{b}"][key]
OUT["M5_diffs"] = {f"{a}-{b} {k}": {"sv": dpp("SV", a, b, k), "sim": dpp("SVsim", a, b, k)} for a, b in (("P", "N6"), ("P", "N3"), ("N6", "N3"), ("N3", "F0")) for k in ("joint", "ttft_att", "cum_att", "goodput", "maxstall_p95")}
json.dump(OUT, open("/tmp/claude-1000/s/950727573325/scratchpad/metrics/ANALYSIS.json", "w"), indent=1, default=str)
print("ok")
