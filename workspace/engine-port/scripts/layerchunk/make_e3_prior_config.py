#!/usr/bin/env python3
"""Write the E3 option (A) coefficient config with [derived] FLOP-prior PLACEHOLDER values (2026-12-21, engine-porter, CPU).

NOT A MEASUREMENT.  Values are the FLOP split of the measured whole-model fit F(x) = b1 x + b2 x^2 across layers
(DESIGN_E3_formula_E4_batch_split_2026-12-20.html sec 2.2: time proportional to FLOPs, a [derived] assumption):
    kappa[t]  = b1 * u_t,  u_t = per-token linear FLOPs of ONE layer of type t / sum over the 56 layers   (analytic_terms.py)
    lambda_A  = b2 / n_A   (all quadratic FLOPs sit in the n_A attention layers, equally)
    eta = 0, omega = 0, rho = 0   (unmeasured: zero is a stated placeholder, not a prior; it makes B_L SMALLER = less
                                   protective than the truth; the coefficient Job replaces them)
so that for ONE cell [0, L) and eta = 0:  G(X; 0, L) = sum_r F(o_r + c_r) - F(o_r)  (the sealed cost_block term).
decode_model / cost_margin / tpot_s are copied from the sealed preempt config (same file the constant arms load).
The output says "_status": "prior"; layerchunk logs a warning at boot for it.  Decisions taken with it are not
measured-coefficient decisions, and no value here may be cited as a cost or a gain (F1-F5 of the scope audit).

usage: make_e3_prior_config.py --preempt-config results/preempt_engine/preempt_config_nano_costgate_2026-12-18.json --out F
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ENG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
import analytic_terms as T  # noqa: E402

PATTERN_NANO9B_V2 = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"   # scripts/compo/make_variant.py:68


def per_layer_linear_flops(a) -> dict:
    return {"*": T.flops_attn_proj_per_token(a),
            "M": T.flops_mamba_proj_per_token(a) + T.flops_mamba_conv_per_token(a) + T.flops_ssd_prefill_per_token(a),
            "-": T.flops_mlp_per_token(a)}


def prior(b1: float, b2: float, pattern: str = PATTERN_NANO9B_V2) -> dict:
    a = T.nano9b_v2()
    if len(pattern) != 56 or pattern.count("*") != a.n_A or pattern.count("M") != a.n_M or pattern.count("-") != a.n_F:
        raise SystemExit("pattern does not match analytic_terms.nano9b_v2")
    lin = per_layer_linear_flops(a)
    LIN = sum(lin[t] for t in pattern)
    if LIN != T.prefill_flops(a, 1000)["linear_per_token"]:
        raise SystemExit("per-layer linear FLOPs do not add up to analytic_terms.prefill_flops")
    n_A = pattern.count("*")
    return {"kappa_s_per_tok": {t: b1 * lin[t] / LIN for t in sorted(set(pattern))},
            "lambda_A_s_per_tok2": b2 / n_A,
            "eta_s": {t: 0.0 for t in sorted(set(pattern))}}


def build(pc: dict, pc_path: str) -> dict:
    sm = pc["service_model"]
    b1, b2 = float(sm["b1_s_per_tok"]), float(sm["b2_s_per_tok2"])
    return {
        "_label": "PARAMETERS, not results. [유도] FLOP-prior PLACEHOLDERS for PDMUX_LAYERCHUNK_E3_CONFIG (E3 option (A), "
                  "DESIGN_E3a_2026-12-21.html). Replace by the coefficient Job's fit; never cite a value here.",
        "_status": "prior",
        "_source": {
            "cell_model": f"[유도] FLOP split of {pc_path} service_model b1/b2 over the layers (analytic_terms.py, "
                          "make_e3_prior_config.py); eta = 0 placeholder",
            "omega_s": "placeholder 0 (unmeasured)", "rho": "placeholder 0 (unmeasured)",
            "q_mode": "bound (LEAD 1: Q = previous cell time; LEAD 0: Q = 0)",
            "decode_model": f"copied from {pc_path} decode_model", "cost_margin": f"copied from {pc_path} cost_margin",
            "tpot_s": f"copied from {pc_path} slo.tpot_s",
            "layer_types": "Nemotron-Nano-9B-v2 hybrid_override_pattern (scripts/compo/make_variant.py:68)"},
        "schema": "layerchunk_e3_config/v1",
        "layer_types": PATTERN_NANO9B_V2,
        "cell_model": prior(b1, b2),
        "omega_s": 0.0,
        "rho": {"r0_s": 0.0, "r1_s_per_prefix_tok": 0.0},
        "q_mode": "bound",
        "decode_model": dict(pc["decode_model"]),
        "cost_margin": float(pc["cost_margin"]),
        "tpot_s": float(pc["slo"]["tpot_s"]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preempt-config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pc = json.loads(Path(a.preempt_config).read_text())
    js = build(pc, a.preempt_config)
    Path(a.out).write_text(json.dumps(js, indent=1, sort_keys=False, ensure_ascii=False) + "\n")
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
