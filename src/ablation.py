"""Ablation on HELD-OUT instances: vary one component at a time of the library algorithms (7 reps, medians)."""
import sys,os,time,csv,numpy as np,networkit as nk
sys.path.insert(0,os.path.dirname(__file__)); from common import *
from sklearn.metrics import normalized_mutual_info_score as NMI
nk.setNumberOfThreads(1); names=["real_amazon_computers","real_ms_physics"]+instances("lfrheld_mu03")[:5]
V={"Leiden it=1":lambda G:nk.community.ParallelLeiden(G,randomize=True,iterations=1),"Leiden it=3":lambda G:nk.community.ParallelLeiden(G,randomize=True,iterations=3),"Leiden it=5":lambda G:nk.community.ParallelLeiden(G,randomize=True,iterations=5),
   "Leiden it=3, no randomize":lambda G:nk.community.ParallelLeiden(G,randomize=False,iterations=3),
   "Louvain, no refine":lambda G:nk.community.PLM(G,refine=False,par="none"),"Louvain + refine":lambda G:nk.community.PLM(G,refine=True,par="none")}
rows=[]
for nm in names:
    G,lab=read_inst(nm)
    for v,mk in V.items():
        mk(G).run(); T=[];Q=[];N=[];K=[]
        for r in range(7):
            nk.setSeed(1000+r,False); a=mk(G); t=time.perf_counter(); a.run(); T.append(time.perf_counter()-t); P=a.getPartition(); Q.append(nk.community.Modularity().getQuality(P,G)); N.append(NMI(lab,P.getVector())); K.append(P.numberOfSubsets())
        rows.append((("LFR mu=0.3 (5 graphs)" if nm.startswith("lfr") else {"real_amazon_computers":"Amazon-Computers","real_ms_physics":"MS-Physics"}[nm]),v,np.median(T),np.median(Q),np.median(N),np.median(K)))
import pandas as pd
d=pd.DataFrame(rows,columns=["set","variant","time","Q","NMI","k"]).groupby(["set","variant"],sort=False).median().reset_index(); d.to_csv("results/ablation.csv",index=False)
L=[]
for s,gp in d.groupby("set",sort=False):
    for i,(_,r) in enumerate(gp.iterrows()): L.append(f"{s if i==0 else ''} & {r.variant} & {r.time*1e3:.1f} & {r.Q:.4f} & {r.NMI:.3f} & {int(r.k)} \\\\")
    L.append("\\hline")
open("results/tab_ablation.tex","w").write("\n".join(L)); print(d.round(4).to_string())
