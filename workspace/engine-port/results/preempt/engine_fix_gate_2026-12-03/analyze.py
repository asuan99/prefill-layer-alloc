import json,sys,os,re,glob
D=sys.argv[1]
def load(p):
    return {r["i"]:r for r in json.load(open(p))["results"]}
def first_div(a,b):
    if a is None or b is None: return None
    for k,(x,y) in enumerate(zip(a,b)):
        if x!=y: return k
    return None if len(a)==len(b) else min(len(a),len(b))
def logscan(cell):
    out={}
    for f in glob.glob(f"{D}/{cell}/*.log"):
        if f.endswith("client.log") or "client_p" in f: continue
        t=open(f,errors="replace").read()
        out[os.path.basename(f)]=dict(traceback=t.count("Traceback"),sched_exc=t.count("Scheduler hit an exception"),
          testing=len(re.findall(r"Testing retraction",t)),
          testing_ge1=len([m for m in re.findall(r"#retracted_reqs: (\d+)",t) if int(m)>=1]),
          pool_full=t.count("KV cache pool is full"))
    return out
def summ(path,nout):
    R=load(path); ok=[i for i,r in R.items() if r["status"]=="OK" and len(r.get("out_ids") or [])==nout]
    ret=[i for i,r in R.items() if (r.get("total_retractions") or 0)>=1]
    return R,ok,ret
def cmp(R1,R2,idxs):
    return {i:first_div(R1[i].get("out_ids"),R2[i].get("out_ids")) for i in idxs}
res={}
for c in ["A0","A0p","A1","A1n","A2"]:
    p=f"{D}/{c}/out.json"
    if not os.path.exists(p): print(c,"MISSING"); continue
    R,ok,ret=summ(p,64); res[c]=R
    print(f"{c}: ok {len(ok)}/8 (64 tok), statuses {[R[i]['status'] for i in sorted(R)]}, retracted idx {ret}, total_retractions {[R[i].get('total_retractions') for i in sorted(R)]}")
    print("   logs",json.dumps(logscan(c)))
if "A0" in res and "A0p" in res:
    d=cmp(res["A0"],res["A0p"],range(8)); print("A0 vs A0p first-div idx (None=equal):",d,"differing",sum(v is not None for v in d.values()))
for c in ["A1","A1n","A2"]:
    if c in res and "A0" in res and c!="A2":
        ret=[i for i,r in res[c].items() if (r.get("total_retractions") or 0)>=1]
        d=cmp(res["A0"],res[c],range(8)); print(f"{c} vs A0 all 8 first-div:",d,"differing",sum(v is not None for v in d.values()))
        print(f"   retracted-only:",{i:d[i] for i in ret})
        if "A0p" in res:
            d2=cmp(res["A0p"],res[c],range(8)); print(f"{c} vs A0p all 8 first-div:",d2,"differing",sum(v is not None for v in d2.values()))
for c in ["B0","B1"]:
    print(c,"logs",json.dumps(logscan(c)))
for p in (1,2):
    for L in (1024,8192):
        a=f"{D}/B0/out_p{p}_{L}.json"; b=f"{D}/B1/out_p{p}_{L}.json"
        if not(os.path.exists(a) and os.path.exists(b)): print("B missing",p,L); continue
        R0,ok0,_=summ(a,128); R1,ok1,ret=summ(b,128)
        d=cmp(R0,R1,range(8))
        print(f"B p{p} L{L}: B0 ok {len(ok0)}/8, B1 ok {len(ok1)}/8, B1 retracted idx {ret} totals {[R1[i].get('total_retractions') for i in sorted(R1)]}; B1 vs B0 first-div {d}; retracted differing {[i for i in ret if d[i] is not None]}")
