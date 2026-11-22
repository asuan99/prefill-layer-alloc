#!/usr/bin/env python3
"""Formula scenarios for moving one request: bytes from analytic_terms (analytic-v1), prefill time = measured representative value of the
xfer_time Job (TCP boots, ANALYSIS_PRELIM.txt), fixed delay 14 ms = measured common TCP intercept.  Speeds other than 1.31 GB/s (measured, same-node
TCP loopback) are PARAMETERS, not measurements.  Formula values, not measurements; unaudited."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "costmodel"))
import analytic_terms as A
PF = {"nano": {1024: 119.3, 2048: 232.0, 4096: 453.9, 8192: 891.2, 16384: 1803.4, 32768: 3724.5, 65536: 7868.0},
      "a31": {1024: 57.5, 2048: 108.5, 4096: 221.0, 8192: 469.6, 16384: 1118.3, 32768: 2997.5, 65536: 9040.2}}
ARCH = {"nano": A.nano9b_v2(4, 27), "a31": A.nano9b_v2(31, 0)}
D0 = 14.0
def B(m, L): return A.state_bytes_per_request(ARCH[m]) + A.kv_bytes_per_token(ARCH[m]) * L
print("bytes [MB]:", {m: {L: round(B(m, L) / 1e6, 1) for L in PF[m]} for m in ARCH})
for v, name in ((1.25, "10GbE upper bound"), (1.31, "measured TCP loopback"), (3.125, "25GbE upper bound"), (12.5, "100GbE upper bound"), (200.0, "NVLink-class")):
    print(f"\nv = {v} GB/s ({name}); transfer ms = {D0} + bytes/v ; ratio = transfer / measured prefill")
    for L in PF["nano"]:
        row = []
        for m in ARCH:
            t = D0 + B(m, L) / (v * 1e9) * 1e3
            row.append(f"{m}: {t:8.1f} ms  ratio {t / PF[m][L]:6.3f}")
        tn = D0 + B('nano', L) / (v * 1e9) * 1e3; ta = D0 + B('a31', L) / (v * 1e9) * 1e3
        print(f"  L={L:6d}  " + "   ".join(row) + f"   a31-nano = {ta - tn:8.1f} ms")
print("\nspeed at which transfer = recompute (measured prefill, delay 14 ms) [GB/s]:")
for L in PF["nano"]:
    print(f"  L={L:6d}  " + "  ".join(f"{m}: {B(m, L) / 1e9 / ((PF[m][L] - D0) / 1e3):6.3f}" for m in ARCH))
