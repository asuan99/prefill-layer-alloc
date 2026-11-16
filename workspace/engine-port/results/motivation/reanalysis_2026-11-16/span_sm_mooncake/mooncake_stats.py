import json, sys
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(len(v)*p))]
for name in ("conversation","toolagent","synthetic"):
    rows=[json.loads(l) for l in open(f"{sys.argv[1]}/{name}_trace.jsonl") if l.strip()]
    L=[r["input_length"] for r in rows]; O=[r["output_length"] for r in rows]
    dur=(max(r["timestamp"] for r in rows)-min(r["timestamp"] for r in rows))/1000
    seen=set(); new=[]
    for r in sorted(rows,key=lambda r:r["timestamp"]):
        h=r["hash_ids"]; hit=0
        for x in h:
            if x in seen: hit+=1
            else: break
        seen.update(h)
        new.append(max(0,r["input_length"]-512*hit))
    tot=sum(L)
    def frac(v,t): return sum(1 for x in v if x>=t)/len(v)
    print(f"## {name}: n={len(rows)} dur={dur:.0f}s rate={len(rows)/dur:.2f}/s")
    print(f" input mean={tot/len(L):.0f} p50={q(L,.5)} p90={q(L,.9)} p95={q(L,.95)} p99={q(L,.99)} max={max(L)}")
    print(f" input>=16k: {frac(L,16384):.3f} of reqs, {sum(x for x in L if x>=16384)/tot:.3f} of input tokens | >=32k: {frac(L,32768):.3f} reqs, {sum(x for x in L if x>=32768)/tot:.3f} tokens | >=64k: {frac(L,65536):.4f}")
    print(f" output mean={sum(O)/len(O):.0f} p50={q(O,.5)} p95={q(O,.95)} max={max(O)}")
    nt=sum(new)
    print(f" ideal prefix cache: reused token share={(1-nt/tot):.3f}; new-prefill mean={nt/len(new):.0f} p50={q(new,.5)} p90={q(new,.9)} p95={q(new,.95)} p99={q(new,.99)}; new>=16k: {frac(new,16384):.3f} reqs, {sum(x for x in new if x>=16384)/max(nt,1):.3f} of new tokens; new>=32k: {frac(new,32768):.3f}")
