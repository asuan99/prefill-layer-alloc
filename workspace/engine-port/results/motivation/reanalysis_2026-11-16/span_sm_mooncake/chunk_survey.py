import gzip, json, sys, glob, collections, statistics as st
R="/home/wonho/Experiments/KISTI/prefill-layer-alloc-implfix/workspace/engine-port/results/"
files=sorted(glob.glob(R+"impl_defects_gate/*/*/tel.jsonl.gz")+glob.glob(R+"policy_implfix/runs/*/raw/boots/*/tel.jsonl.gz"))
for f in files:
    ch=[]
    with gzip.open(f,"rt") as fh:
        for line in fh:
            if '"prefill_chunk"' not in line: continue
            try: ch.append(json.loads(line))
            except Exception: pass
    if not ch: continue
    multi=[c for c in ch if c["forward_count"]<c["num_layers"]]
    sms=collections.Counter((c["prefill_sms"],c["decode_sms"]) for c in ch)
    nre=collections.Counter(min(c.get("n_reqs",0),9) for c in ch)
    tok=sorted(c["extend_tokens"] for c in ch)
    fcs=collections.Counter(c["forward_count"] for c in multi)
    name="/".join(f.split("/")[-5:-1]) if "policy_implfix" in f else "/".join(f.split("/")[-3:-1])
    print(f"{name[-60:]:60s} chunks={len(ch)} multi={len(multi)} sms={dict(sms.most_common(4))} n_reqs={dict(sorted(nre.items()))} tok p50/p95/max={tok[len(tok)//2]}/{tok[int(len(tok)*.95)]}/{tok[-1]} fc={dict(fcs.most_common(4))}")
