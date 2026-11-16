import gzip, json, glob, collections, statistics as st
R="/home/wonho/Experiments/KISTI/prefill-layer-alloc-implfix/workspace/engine-port/results/impl_defects_gate/"
P="M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"
ARMS=["off","off_rep","off_rep2","off_rep3","e3","e2k1","e2k2","det_off","slo_drain","slo_handoff"]
for job in sorted(glob.glob(R+"pdmux*/")):
    D=collections.defaultdict(list)
    for arm in ARMS:
        for f in glob.glob(job+arm+"/tel.jsonl.gz"):
            for line in gzip.open(f,"rt"):
                if '"prefill_chunk"' not in line: continue
                c=json.loads(line)
                if c["extend_tokens"]!=32768 or c["forward_count"]!=2 or c.get("span_policy_used")!="budget": continue
                D[(c["split_index"],c["prefill_sms"])].append(c["chunk_gpu_ms"])
    print("##",job.split("/")[-2][-22:])
    for si in (0,2,12,14,20,30,38,40,54):
        row=[]
        for p in (108,74,54):
            v=D.get((si,p),[])
            row.append(f"{p}: n={len(v)} med={st.median(v):.1f} iqr={(st.quantiles(v,n=4)[2]-st.quantiles(v,n=4)[0]) if len(v)>3 else float('nan'):.1f}" if v else f"{p}: -")
        print(f" si={si:2d} {P[si:si+2]}  "+" | ".join(row))
