"""usage: evaluate.py <set> ; sets: real | lfrheld | lfrsize | lfrmu. Tuned configs from results/tuned.json (+ library defaults for comparison)."""
import sys,os,json,time,csv,numpy as np,networkit as nk
sys.path.insert(0,os.path.dirname(__file__)); from common import *; from configs import *
from sklearn.metrics import normalized_mutual_info_score as NMI
nk.setNumberOfThreads(1); REPS=7; S=sys.argv[1]; tuned=json.load(open("results/tuned.json"))
names0={"real":instances("real"),"lfrheld":instances("lfrheld"),"lfrsize":instances("lfrsize"),"lfrmu":instances("lfrmu")}[S]
names=[x for x in names0 if len(sys.argv)<3 or x in sys.argv[2:]]
SUF=("_"+sys.argv[2]) if len(sys.argv)>2 else ""
out=csv.DictWriter(open(f"results/raw_{S}{SUF}.csv","w",newline=""),["set","inst","n","m","algo","cfgset","rep","time","Q","k","NMI"]); out.writeheader()
for name in names:
    G,lab=read_inst(name); n,m=G.numberOfNodes(),G.numberOfEdges()
    for algo in GRID:
        for cs,cfg in (("tuned",tuned[algo]),("default",DEFAULT[algo])):
            if cs=="default" and cfg==tuned[algo]: continue
            if algo.endswith("own"):
                if cs=="default": continue
                for r in range(REPS):
                    p="/tmp/own_part.txt"; (_,t,q,k),=run_own(algo,name,1,1000+r,cfg.get("gamma",1.0),p)
                    out.writerow(dict(set=S,inst=name,n=n,m=m,algo=algo,cfgset=cs,rep=r,time=t,Q=q,k=int(k),NMI=NMI(lab,np.loadtxt(p,dtype=int))))
            else:
                make(algo,cfg,G).run()
                for r in range(REPS):
                    nk.setSeed(1000+r,False); a=make(algo,cfg,G); t0=time.perf_counter(); a.run(); t=time.perf_counter()-t0; P=a.getPartition()
                    out.writerow(dict(set=S,inst=name,n=n,m=m,algo=algo,cfgset=cs,rep=r,time=t,Q=nk.community.Modularity().getQuality(P,G),k=P.numberOfSubsets(),NMI=NMI(lab,P.getVector())))
    print("done",name,flush=True)
