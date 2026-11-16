import gzip, json, glob, collections, statistics as st, random
R="/home/wonho/Experiments/KISTI/prefill-layer-alloc-implfix/workspace/engine-port/results/impl_defects_gate/"
P="M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"
ARMS=["off","off_rep","off_rep2","off_rep3","e3","e2k1","e2k2","det_off","slo_drain","slo_handoff"]
random.seed(1)
for job in sorted(glob.glob(R+"*/")):
    D=collections.defaultdict(list); dl=collections.Counter()
    for arm in ARMS:
        for f in glob.glob(job+arm+"/tel.jsonl.gz"):
            for line in gzip.open(f,"rt"):
                if '"prefill_chunk"' not in line: continue
                c=json.loads(line)
                if c["extend_tokens"]!=32768 or c["forward_count"]!=2 or c.get("span_policy_used")!="budget": continue
                comp=P[c["split_index"]:c["split_index"]+2]
                D[(c["prefill_sms"],comp,c["split_index"])].append(c["chunk_gpu_ms"])
                dl[(c["prefill_sms"],c.get("decode_launched"))]+=1
    print("##",job.split("/")[-2], "decode_launched by psm:",dict(dl))
    def pool(psm,pred): return [x for (p,comp,si),v in D.items() if p==psm and pred(comp) for x in v]
    for psm in (108,74,54):
        a=pool(psm,lambda c:"*" in c); n=pool(psm,lambda c:"*" not in c)
        if a and n: print(f" psm={psm}: attn-span med={st.median(a):.1f}ms n={len(a)} | no-attn med={st.median(n):.1f}ms n={len(n)}")
    by=collections.defaultdict(dict)
    for (p,comp,si),v in D.items(): by[(si,comp)][p]=v
    for lo in (74,54):
        ra=[];rn=[]
        for (si,comp),d in sorted(by.items()):
            if 108 in d and lo in d and len(d[108])>=3 and len(d[lo])>=3:
                r=st.median(d[lo])/st.median(d[108]); (ra if "*" in comp else rn).append((si,comp,round(r,3),len(d[108]),len(d[lo])))
        if ra or rn:
            print(f" ratio t({lo})/t(108) ideal={108/lo:.3f}: attn spans {ra}")
            rr=[x[2] for x in rn]; print(f"   no-attn spans n={len(rr)} med={st.median(rr):.3f} min={min(rr):.3f} max={max(rr):.3f}")
            for comp in ("M-","-M","MM"):
                q=[x[2] for x in rn if x[1]==comp]
                if q: print(f"     {comp}: n={len(q)} med={st.median(q):.3f} range={min(q):.3f}-{max(q):.3f}")
