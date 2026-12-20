import sys,json,random
sys.path.insert(0,'/home/wonho/Experiments/KISTI/prefill-layer-alloc-preemptsim/workspace/engine-port/results/preempt_sim')
import cg_q10_replay as Q
from multiprocessing import Pool
rs=json.load(open(sys.argv[1]))
pool=[x for u in rs['units'] for x in u['r_sim']]
W=Q.WINDOWS
def diff(samp_factory):
    okp=okn=tot=0; neg=0
    for w in W:
        p=Q.run_arm('K1',w,samp_factory(w)); n=Q.fn_result(w)
        okp+=p['ok']; okn+=n['ok']; tot+=n['n']
        if p['ok']<n['ok']: neg+=1
    return round(100*okp/tot-100*okn/tot,3), neg
def job(name):
    if name=='x1': f=lambda w: None
    elif name.startswith('c'): v=float(name[1:]); f=lambda w: (lambda: v)
    elif name.startswith('tail'):
        fr=float(name[4:]); tails=[1.50,1.51,1.82]
        def f(w):
            rng=random.Random(f'tail:{w}')
            return lambda: (rng.choice(tails) if rng.random()<fr else pool[rng.randrange(len(pool))])
    elif name=='pool': f=lambda w: Q.sampler_from(pool,f'20261218:point:{w}')
    return name, diff(f)
names=['x1','pool','c1.013','c1.05','c1.10','c1.20','tail0.03','tail0.094','tail0.2']
with Pool(9) as p:
    for r in p.imap(job,names): print(r, flush=True)
