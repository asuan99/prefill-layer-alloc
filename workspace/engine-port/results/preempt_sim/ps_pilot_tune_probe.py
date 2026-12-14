# PILOT (pre-seal): arm spread on TUNE windows only (odd k); evaluation windows untouched. CPU 재분석·미감사·인용 불가.
import sys,json; sys.path.insert(0,'.')
import ps_run as R
cond={"rate":0.4394,"k":5,"tpot_mult":5,"recompute":"on","n_win":32}
specs=[{"arm":"F0"},{"arm":"N1"},{"arm":"N2"},{"arm":"N3"},{"arm":"N4"},{"arm":"N5"},{"arm":"N6","theta_g":0.2},
 {"arm":"Pb","theta_p":1.0},{"arm":"Pb","theta_p":4.0,"tau":5},{"arm":"Pd","theta_g":0.1},{"arm":"Pd","theta_g":0.2,"theta_p":4.0,"tau":5},
 {"arm":"Pc","theta_p":4.0,"tau":5,"theta_d":5,"disp":"evict"},{"arm":"O"}]
tune=[k for k in range(32) if k%2==1]
res=R.run_many(specs,cond,tune,procs=8)
for key,pw in res.items():
    p=R.pooled(pw); tt=sum(r['attain_ttft']*r['n'] for r in pw.values())/p['n']
    print(key[:70].ljust(70),'prim %.3f ttft %.3f'%(p['attain'],tt),{c:round(v,3) for c,v in p['class'].items()})
