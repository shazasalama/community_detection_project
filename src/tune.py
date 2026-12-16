"""Tune on TRAINING instances only (real_amazon_photo, real_ms_cs, lfrtrain_*). Score = mean NMI vs. ground truth; ties -> lower time."""
import sys,os,json,time,numpy as np,pandas as pd,networkit as nk
sys.path.insert(0,os.path.dirname(__file__)); from common import *; from configs import *
from sklearn.metrics import normalized_mutual_info_score as NMI
nk.setNumberOfThreads(1); TRAIN=["real_amazon_photo","real_ms_cs"]+instances("lfrtrain"); rows=[]
for name in TRAIN:
    G,lab=read_inst(name)
    for algo,grid in GRID.items():
        for ci,cfg in enumerate(grid):
            if algo.endswith("own"):
                p=f"/tmp/part_{name}.txt"; r=run_own(algo,name,3,5000,cfg.get("gamma",1.0),p); v=np.loadtxt(p,dtype=int)
                rows.append(dict(inst=name,algo=algo,cfg=json.dumps(cfg),NMI=NMI(lab,v),time=float(np.median([x[1] for x in r]))))
            else:
                T=[];N=[]
                for rep in range(3):
                    nk.setSeed(5000+rep,False); a=make(algo,cfg,G); t=time.perf_counter(); a.run(); T.append(time.perf_counter()-t); N.append(NMI(lab,a.getPartition().getVector()))
                rows.append(dict(inst=name,algo=algo,cfg=json.dumps(cfg),NMI=float(np.median(N)),time=float(np.median(T))))
    print("trained on",name,flush=True)
d=pd.DataFrame(rows); d.to_csv("results/tuning_raw.csv",index=False)
s=d.groupby(["algo","cfg"]).agg(NMI=("NMI","mean"),time=("time","mean")).reset_index().sort_values(["algo","NMI","time"],ascending=[True,False,True])
s.to_csv("results/tuning_summary.csv",index=False)
best={a:json.loads(g.iloc[0].cfg) for a,g in s.groupby("algo")}; json.dump(best,open("results/tuned.json","w"),indent=1); print(json.dumps(best,indent=1))
