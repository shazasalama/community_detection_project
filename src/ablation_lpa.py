"""Isolate why LPA-own does not collapse: remove the 'keep current label if it is among the maxima' rule (NetworKit-style pure random tie-breaking not guaranteed identical)."""
import sys,os,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(__file__)); from common import *; from configs import run_own
from sklearn.metrics import normalized_mutual_info_score as NMI
rows=[]
for name in instances("lfrheld_mu05")+instances("lfrheld_mu03")[:5]+["real_amazon_computers","real_ms_physics"]:
    G,lab=read_inst(name) if False else (None,np.loadtxt(f"{D}/{name}.labels",dtype=int))
    for algo in ("LabelProp-own","LabelProp-nokeep"):
        for r in range(3):
            p="/tmp/lp.txt"; (_,t,q,k),=run_own(algo,name,1,1000+r,1.0,p); rows.append(dict(inst=name,algo=algo,Q=q,k=k,NMI=NMI(lab,np.loadtxt(p,dtype=int))))
d=pd.DataFrame(rows); d["set"]=np.where(d.inst.str.startswith("lfrheld_mu05"),"LFR mu=0.5 (15 graphs)",np.where(d.inst.str.startswith("lfr"),"LFR mu=0.3 (5 graphs)",d.inst.map({"real_amazon_computers":"Amazon-Computers","real_ms_physics":"MS-Physics"})))
o=d.groupby(["set","algo"],sort=False).agg(Q=("Q","median"),k=("k","median"),NMI=("NMI","median")).reset_index(); o.to_csv("results/ablation_lpa.csv",index=False); print(o.round(4).to_string())
L=[f"{r.set if i%2==0 else ''} & {'keep rule (ours)' if r.algo=='LabelProp-own' else 'no keep rule'} & {r.Q:.3f} & {int(r.k)} & {r.NMI:.3f} \\\\" for i,r in o.iterrows()]
open("results/full_ablation_lpa.tex","w").write("\\begin{tabular}{llrrr}\\toprule\nInstance & LPA variant & $Q$ & $k$ & NMI \\\\\n\\midrule\n"+"\n".join(L)+"\n\\bottomrule\n\\end{tabular}\n")
