import gzip, json, glob, collections, statistics as st, bisect
R="/home/wonho/Experiments/KISTI/prefill-layer-alloc-implfix/workspace/engine-port/results/impl_defects_gate/"
P="M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"
ARMS=["off","off_rep","off_rep2","off_rep3","e3","det_off","slo_drain","slo_handoff"]
for job in sorted(glob.glob(R+"pdmux*/")):
    C=collections.Counter(); G=collections.defaultdict(list); solo=collections.defaultdict(list); skipped=0
    for arm in ARMS:
        for f in glob.glob(job+arm+"/tel.jsonl.gz"):
            ch=[];dec=[]
            for line in gzip.open(f,"rt"):
                if '"prefill_chunk"' in line: ch.append(json.loads(line))
                elif '"decode_iteration"' in line: dec.append(json.loads(line))
            ch.sort(key=lambda c:c["t_issue_start"])
            iv=[];prev_end=-1
            for c in ch:
                s=max(c["t_issue_start"],prev_end); e=s+c["chunk_gpu_ms"]/1e3; prev_end=e
                if e>c["t_resolved_host"]+0.005: skipped+=1
                if c["extend_tokens"]==32768 and c["forward_count"]==2 and c.get("span_policy_used")=="budget":
                    iv.append((s,e,P[c["split_index"]:c["split_index"]+2],c["split_index"],c["prefill_sms"]))
            iv.sort(); starts=[x[0] for x in iv]
            for d in dec:
                dur=(d["t_sync"]-d["t_launch"])*1e3
                if not d["prefill_in_flight"]:
                    solo[(d["decode_sms"],d["bs"])].append(dur); continue
                i=bisect.bisect_right(starts,d["t_launch"])-1
                if i<0: continue
                s,e,comp,si,psm=iv[i]
                mid=(d["t_launch"]+d["t_sync"])/2
                if s<=mid<=e and psm==d["prefill_sms"]:
                    inside=d["t_launch"]>=s and d["t_sync"]<=e
                    C[(d["decode_sms"],d["bs"])]+=1
                    if not inside: continue
                    G[(d["decode_sms"],d["bs"],comp)].append(dur)
    print("##",job.split("/")[-2][-22:],"timeline_inconsistent_chunks=",skipped,"midpoint-matched by (D,bs):",dict(C))
    for (dsm,bs) in sorted({(k[0],k[1]) for k in G}):
        row=[]
        for comp in ("M-","-M","MM","*-","M*"):
            v=G.get((dsm,bs,comp),[])
            if len(v)>=12: row.append(f"{comp}: n={len(v)} med={st.median(v):.2f} p95={sorted(v)[int(len(v)*.95)]:.2f}")
        so=solo.get((dsm,bs),[]); so108=solo.get((108,bs),[])
        if len(row)>=2: print(f" D={dsm} bs={bs} | "+" | ".join(row)+(f" | solo108 n={len(so108)} med={st.median(so108):.2f}" if len(so108)>=20 else ""))
