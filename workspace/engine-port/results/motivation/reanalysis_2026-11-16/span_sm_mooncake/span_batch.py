import sys
sys.path.insert(0,"/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/scripts/costmodel")
import analytic_terms as at
a=at.nano9b_v2()
P="M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"
def lf(c,l):
    if c=="M": return at.flops_mamba_proj_per_token(a)+at.flops_mamba_conv_per_token(a)+at.flops_ssd_prefill_per_token(a)
    if c=="-": return at.flops_mlp_per_token(a)
    return at.flops_attn_proj_per_token(a)+at.flops_attn_core_prefill(a,l)/l
for n,l in ((1,512),(4,512),(16,512),(32,512),(4,2048),(8,2048),(1,8192),(2,8192),(1,16384)):
    T=n*l; fc=max(1,65536//T); spans=[P[i:i+fc] for i in range(0,len(P),fc)]
    wa=[s for s in spans if "*" in s]
    sh=[sum(lf(c,l) for c in s if c=="*")/sum(lf(c,l) for c in s) for s in wa]
    print(f"n={n} l={l} batch_tok={T} layers/span={min(fc,56)} spans={len(spans)} with_attn={len(wa)} attn_share_in_attn_spans={min(sh):.2f}-{max(sh):.2f}")
