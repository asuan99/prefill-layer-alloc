"""Mooncake conversation trace x existing coefficients: multi-GPU sizing estimate (prefill-dedicated + co-located GPUs).
Formula/model calculation only. NOT a measurement, unaudited, not citable.
usage: python3 -I sizing.py <dir containing conversation_trace.jsonl>
"""
import json, sys
sys.path.insert(0, "/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/scripts/costmodel")
import analytic_terms as at

H = at.nano9b_v2(); T = at.nano9b_v2(31, 0)
BW_HBM = 2.039e12
SLOPE = 0.111e-3      # s/token, CM-2 uncontended floor, Nano, 108 SM, fit range 1k-16k (beyond = extrapolation)
BASE = 9e-3
SIG = {74: 1.342, 54: 1.806}   # prefill slowdown vs 108 SM, span reaggregation 2026-11-16 (Nano, 32k, one cell; 108 SM point under SW power cap)
RHO = 1.19            # co-location decode slowdown upper value (CM-4, total effect)
MEAS = (1.26, 1.95)   # measured step / analytic HBM lower bound, fixed-batch audit 2026-11-17 (AGREE cells, ctx<=... short-ctx grid)
UTIL = 0.7

rows = [json.loads(l) for l in open(sys.argv[1] + "/conversation_trace.jsonl") if l.strip()]
n = len(rows); dur = (max(r["timestamp"] for r in rows) - min(r["timestamp"] for r in rows)) / 1000
lam = n / dur
Ls = [r["input_length"] for r in rows]; Rs = [r["output_length"] for r in rows]
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(len(v) * p))]
print(f"# S1 trace: n={n} dur={dur:.0f}s rate={lam:.3f}/s  input mean={sum(Ls)/n:.0f} p50={q(Ls,.5)} p95={q(Ls,.95)}  output mean={sum(Rs)/n:.0f} p50={q(Rs,.5)} p95={q(Rs,.95)} max={max(Rs)}")

def tpre(L): return BASE + SLOPE * L
work = sum(tpre(L) for L in Ls)
print(f"\n# S2 prefill work at 108 SM (no prefix cache): {work:.0f} GPU-s over {dur:.0f}s = {work/dur:.2f} GPU-equivalents")
for th in (2048, 4096, 8192, 16384, 32768):
    w_long = sum(tpre(L) for L in Ls if L >= th); c = sum(1 for L in Ls if L >= th)
    print(f"  L>={th:6d}: {c/n:.3f} of requests, {w_long/work:.3f} of prefill work = {w_long/dur:.2f} GPU-eq")

# S3 decode
co = at.decode_coefficients(H, BW_HBM)
sR = sum(Rs)
cbar = sum(R * (L + R / 2) for L, R in zip(Ls, Rs)) / sR      # context seen by an average decode step
cfull = sum(R * (L + R) for L, R in zip(Ls, Rs)) / sR         # reserved length of a request present in decode (time-weighted ~ R)
s_h, k_h = at.state_bytes_per_request(H), at.kv_bytes_per_token(H)
print(f"\n# S3 decode: output tokens/s = {sR/dur:.0f}; mean context of a decode step = {cbar:.0f}; a0={co['a0_s']*1e3:.2f}ms b0={co['b0_s_per_req']*1e3:.3f}ms c0={co['c0_s_per_req_token']*1e9:.2f}ns")
print("  G = GPUs hosting decode; N = concurrent decoding requests (fixed point N = out_tok/s * T_step(b=N/G)); m = measured/lower-bound factor; x1.19 = co-located")
for G in (1, 2, 4):
    for m in MEAS:
        for rho in (1.0, RHO):
            N = 1.0
            for _ in range(500):
                b = N / G
                Tst = m * rho * (co["a0_s"] + co["b0_s_per_req"] * b + co["c0_s_per_req_token"] * b * cbar)
                N = 0.5 * N + 0.5 * (sR / dur) * Tst
            mem = N / G * (s_h + k_h * cfull) / 1e9
            print(f"  G={G} m={m} rho={rho}: N={N:6.1f}  per-GPU batch={N/G:5.1f}  step={Tst*1e3:5.1f}ms  per-GPU state+KV={mem:5.1f}GB")
            # divergence note: if slope >= 1 the fixed point does not exist
print(f"  per decoding request memory: state {s_h/1e6:.1f}MB + KV {k_h*cfull/1e6:.1f}MB (reserved length mean {cfull:.0f})")

# S4 service-time threshold: leave co-located GPU when (sigma-1)*T_pre(L) > (s + k L)/BW_transfer
eff = at.prefill_flops(H, 16384)["linear_per_token"] / SLOPE     # effective FLOP/s implied by Nano floor slope
def tpre_arch(a, L):
    f = at.prefill_flops(a, L); return BASE + (f["linear_per_token"] * L + f["quad_coeff"] * L * L) / eff
print(f"\n# S4 threshold by service time only (ignores queueing at the dedicated GPU and decode interference); effective {eff/1e12:.0f} TFLOP/s applied to a31 too [assumption]")
print("  transfer bytes: " + "  ".join(f"L={L}: nano {(s_h+k_h*L)/1e9:.2f}GB a31 {(at.state_bytes_per_request(T)+at.kv_bytes_per_token(T)*L)/1e9:.2f}GB" for L in (4096, 16384, 32768)))
for P, sg in SIG.items():
    for bw in (0.5e9, 1e9, 2e9, 5e9, 10e9, 25e9):
        out = []
        for name, a in (("nano", H), ("a31", T)):
            s, k = at.state_bytes_per_request(a), at.kv_bytes_per_token(a)
            th = None
            for L in range(64, 131072 + 1, 64):
                if (sg - 1) * tpre_arch(a, L) > (s + k * L) / bw: th = L; break
            r32 = ((s + k * 32768) / bw) / tpre_arch(a, 32768)
            out.append(f"{name}: L_th={'none<=128k' if th is None else th}  transfer/prefill@32k={r32:.3f}")
        print(f"  prefill side {P} SM (x{sg}), transfer {bw/1e9:4.1f} GB/s | " + " | ".join(out))

# S5 sizing
print(f"\n# S5 sizing at trace arrival rate, target utilisation {UTIL}, co-located prefill side 74 SM (x{SIG[74]}); decode need from S3")
for th in (2048, 4096, 8192, 16384, 32768):
    w_long = sum(tpre(L) for L in Ls if L >= th) / dur
    w_short = (work / dur - w_long) * SIG[74]
    moved = sum(s_h + k_h * L for L in Ls if L >= th) / dur
    print(f"  L_th={th:6d}: dedicated prefill {w_long/UTIL:.2f} GPUs | co-located prefill side {w_short/UTIL:.2f} GPUs | moved bytes {moved/1e9:.2f} GB/s avg ({sum(1 for L in Ls if L>=th)/dur:.2f} req/s)")
print(f"  all prefill on co-located GPUs (no dedicated): {work/dur*SIG[74]/UTIL:.2f} GPUs;  all prefill dedicated: {work/dur/UTIL:.2f} GPUs")
