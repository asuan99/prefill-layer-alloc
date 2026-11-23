import json,sys
d=json.load(open(sys.argv[1]))
def info(ch):
    # ch: list of chunks (stream) or dict (nonstream)
    if isinstance(ch,dict): ch=[ch]
    rows=[]
    for c in ch:
        m=c["meta_info"]; rows.append((len(c.get("output_ids") or []),len(m.get("output_token_logprobs") or []),len(m.get("output_top_logprobs") or []),m.get("completion_tokens")))
    return rows
def full(ch):
    # reconstruct per-token logprob+top2 from stream by concatenation (if incremental) or last (if cumulative)
    if isinstance(ch,dict): ch=[ch]
    last=ch[-1]["meta_info"]; return last
for k in ("lp_single","lp_conc4"):
    for x in d[k]:
        for role in ("prefill","decode"):
            r=x["raw"].get(role)
            if r is None: continue
            rows=info(r)
            print(k,x["i"],role,"nchunks",len(rows),"first",rows[0],"last",rows[-1], "all-same-as-cumulative:", [r_[1] for r_ in rows][:6])
r=d["lp_single_nonstream"]["raw"]
for role in ("prefill","decode"):
    if r.get(role) is not None: print("nonstream",role,info(r[role]))
