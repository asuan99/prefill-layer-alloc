import sys
sys.path.insert(0,"/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/scripts/costmodel")
import analytic_terms as at
h=at.nano9b_v2(); t=at.nano9b_v2(31,0)
sh,kh=at.state_bytes_per_request(h),at.kv_bytes_per_token(h); st,kt=at.state_bytes_per_request(t),at.kv_bytes_per_token(t)
print("s_h",sh,"k_h",kh,"s_t",st,"k_t",kt,"k ratio",kt/kh,"break-even L",sh/(kt-kh))
for L in (512,1024,2048,4096,8192,16384,32768,65536,131072):
    bh=sh+kh*L; bt=st+kt*L
    print(f"L={L:6d} hybrid={bh/1e9:.3f}GB attn-only={bt/1e9:.3f}GB ratio={bt/bh:.2f} | @10GB/s: {bh/1e10*1e3:.0f}ms vs {bt/1e10*1e3:.0f}ms | re-prefill@0.111ms/tok={0.111*L/1e3:.2f}s")
