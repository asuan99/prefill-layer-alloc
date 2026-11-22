"""Preempt-and-transfer cost of a request by layer composition and context length.
Formula calculation only (analytic-v1 terms). NOT a measurement, unaudited, not citable.
usage: python3 preempt_transfer.py            (writes out.json, prints out.txt content)
Transfer speed v and fixed delay are free parameters here (unmeasured); the prefill-time coefficients below are the
only measured inputs, and they are Nano-only (applied to other compositions as an assumption).
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts", "costmodel"))
import analytic_terms as at

VARIANTS = ((4, 27), (13, 18), (22, 9), (31, 0))
CTX = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
SPEEDS = (0.5e9, 1.3e9, 5e9, 25e9, 100e9)       # B/s, parameter. 1.3e9 = bring-up reference value (TCP loopback, not a measurement)
SLOPE, BASE = 0.111e-3, 9e-3                    # s/token, s : CM-2 uncontended floor, Nano, 108 SM, fit 1k-16k
STEP = 0.020                                    # s, decode step used only for the copy-while-decoding illustration [assumption]

nano = at.nano9b_v2()
EFF = at.prefill_flops(nano, 16384)["linear_per_token"] / SLOPE      # effective FLOP/s implied by the Nano floor slope

def t_re(a, c):          # time to recompute the state of c tokens from scratch (= prefill of c tokens) [a != nano: assumption]
    f = at.prefill_flops(a, c)
    return BASE + (f["linear_per_token"] * c + f["quad_coeff"] * c * c) / EFF

def bytes_x(a, c):       # bytes that must reach the destination for a request stopped at context c
    return at.state_bytes_per_request(a) + at.kv_bytes_per_token(a) * c

out = {"version": at.VERSION, "eff_flop_per_s": EFF, "variants": {}}
P = print
P(f"# {at.VERSION}; formula calculation, not a measurement")
k_A = at.kv_bytes_per_token(at.nano9b_v2(1, 0)); s_M = at.state_bytes_per_request(at.nano9b_v2(0, 1))
P(f"\n# S1 per layer: attention k_A = {k_A} B/token/layer; mamba s_M = {s_M} B/layer "
  f"(ssm {at.ssm_state_bytes_per_layer(nano)} + conv {at.conv_state_bytes_per_layer(nano)}); MLP 0")
P(f"  context where one attention layer sends as much as one mamba layer: s_M/k_A = {s_M / k_A:.0f} tokens")
out["k_A"], out["s_M"], out["c_layer_equal"] = k_A, s_M, s_M / k_A

P("\n# S2 bytes to transfer B(c) = s + k c  [GB]; share of the fixed state in ()")
P("  ctx     " + "".join(f"a{nA:<2d} (nA={nA},nM={nM})      " for nA, nM in VARIANTS))
for c in CTX:
    row = f"  {c:6d}  "
    for nA, nM in VARIANTS:
        a = at.nano9b_v2(nA, nM); b = bytes_x(a, c)
        row += f"{b / 1e9:7.3f} ({at.state_bytes_per_request(a) / b:4.2f})      "
    P(row)
P("  ratio a31/aX of B(c):")
for c in CTX:
    P(f"  {c:6d}  " + "  ".join(f"a{nA}: {bytes_x(at.nano9b_v2(31, 0), c) / bytes_x(at.nano9b_v2(nA, nM), c):5.2f}" for nA, nM in VARIANTS[:3]))

for nA, nM in VARIANTS:
    a = at.nano9b_v2(nA, nM); s, k = at.state_bytes_per_request(a), at.kv_bytes_per_token(a)
    v = {"s": s, "k": k, "L_star": at.L_star(a), "rows": []}
    for c in CTX:
        tr = t_re(a, c); b = bytes_x(a, c)
        v["rows"].append({"ctx": c, "bytes": b, "t_recompute_s": tr, "v_breakeven_Bps": b / tr,
                          "t_transfer_s": {f"{sp / 1e9:g}": b / sp for sp in SPEEDS}})
    out["variants"][f"a{nA}"] = v

P(f"\n# S3 recompute instead of transfer: T_re(c) = {BASE * 1e3:.0f} ms + F_pre(c)/{EFF / 1e12:.0f} TFLOP/s  [s]  (Nano coefficient; other compositions = assumption)")
P("  and the speed above which transfer beats recompute (fixed delay 0): v*(c) = B(c)/T_re(c)  [GB/s]")
for c in CTX:
    P(f"  {c:6d}  " + "  ".join(f"a{nA}: T_re {t_re(at.nano9b_v2(nA, nM), c):6.2f}s v* {bytes_x(at.nano9b_v2(nA, nM), c) / t_re(at.nano9b_v2(nA, nM), c) / 1e9:5.2f}" for nA, nM in VARIANTS))

P("\n# S4 transfer time / recompute time at fixed speeds (fixed delay 0); <1 = transfer is cheaper")
for sp in SPEEDS:
    P(f"  v = {sp / 1e9:g} GB/s")
    for c in CTX:
        P(f"    {c:6d}  " + "  ".join(f"a{nA}: {bytes_x(at.nano9b_v2(nA, nM), c) / sp / t_re(at.nano9b_v2(nA, nM), c):6.3f}" for nA, nM in VARIANTS))

P("\n# S5 preempt in the middle of prefill after x tokens: transfer (s + k x)/v vs discard and redo T_re(x). Ranges of x (64..262144) where transfer is cheaper")
def x_ranges(a, sp):
    rng, start = [], None
    for x in range(64, 262145):
        ok = bytes_x(a, x) / sp < t_re(a, x)
        if ok and start is None: start = x
        if not ok and start is not None: rng.append([start, x - 1]); start = None
    if start is not None: rng.append([start, 262144])
    return rng
out["x_ranges"] = {}
for sp in SPEEDS:
    r = {f"a{nA}": x_ranges(at.nano9b_v2(nA, nM), sp) for nA, nM in VARIANTS}
    out["x_ranges"][f"{sp / 1e9:g}"] = r
    P(f"  v = {sp / 1e9:g} GB/s: " + "  ".join(f"{k_}: {v_ if v_ else 'none'}" for k_, v_ in r.items()))

P(f"\n# S6 move a request that is decoding. Stop-and-copy: pause = B(c)/v.  Copy KV while decoding, then stop: pause bytes = s + k*delta,")
P(f"  delta = tokens generated while the KV of c tokens was being copied = k c/(v t_step - k), t_step = {STEP * 1e3:.0f} ms [assumption]. KV is append-only, the mamba state is rewritten every step.")
for sp in SPEEDS:
    P(f"  v = {sp / 1e9:g} GB/s  pause [ms] stop-and-copy -> copy-while-decoding (floor s/v)")
    for c in (8192, 32768, 131072):
        cells = []
        for nA, nM in VARIANTS:
            a = at.nano9b_v2(nA, nM); s, k = at.state_bytes_per_request(a), at.kv_bytes_per_token(a)
            delta = k * c / (sp * STEP - k)
            cells.append(f"a{nA}: {bytes_x(a, c) / sp * 1e3:8.1f} -> {(s + k * (delta + 1)) / sp * 1e3:7.2f}")
        P(f"    {c:6d}  " + "  ".join(cells))

P("\n# S7 same bytes seen from the decode step: per-request HBM traffic of one step = 2s + k c (formula sec.5); transfer = s + k c at link speed")
bw = 2.039e12
for c in (8192, 32768):
    P(f"  ctx {c}: " + "  ".join(f"a{nA}: step traffic {(2 * at.state_bytes_per_request(at.nano9b_v2(nA, nM)) + at.kv_bytes_per_token(at.nano9b_v2(nA, nM)) * c) / 1e9:.3f} GB" for nA, nM in VARIANTS))
P(f"  => one transfer costs about (HBM {bw / 1e12:.3f} TB/s / v) decode-step shares of that request: v=1.3 GB/s -> {bw / 1.3e9:.0f}x, 25 GB/s -> {bw / 25e9:.0f}x")
json.dump(out, open(os.path.join(HERE, "out.json"), "w"), indent=1)
