import sys
sys.path.insert(0,"/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/scripts/costmodel")
import analytic_terms as at
a=at.nano9b_v2()
P="M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"
print(len(P),[i for i,c in enumerate(P) if c=="*"])
def lf(c,L):
    if c=="M": return at.flops_mamba_proj_per_token(a)+at.flops_mamba_conv_per_token(a)+at.flops_ssd_prefill_per_token(a)
    if c=="-": return at.flops_mlp_per_token(a)
    return at.flops_attn_proj_per_token(a)+at.flops_attn_core_prefill(a,L)/L
for L in (512,2048,8192,16384,32768,65536):
    fc=max(1,65536//L); spans=[P[i:i+fc] for i in range(0,len(P),fc)]
    wa=[s for s in spans if "*" in s]
    tot=sum(lf(c,L) for c in P); att=sum(lf(c,L) for c in P if c=="*")
    sh=[sum(lf(c,L) for c in s if c=="*")/sum(lf(c,L) for c in s) for s in wa]
    print(f"L={L} layers/span={fc} spans={len(spans)} with_attn={len(wa)} attn_share_total={att/tot:.3f} attn_share_in_attn_spans={min(sh):.2f}-{max(sh):.2f} attn_layer/mamba_layer={lf('*',L)/lf('M',L):.2f}")
