import networkit as nk, subprocess, os, numpy as np, itertools
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
GAMMAS=[0.5,1.0,2.0,4.0]
GRID={ # equal tuning effort: 8 configs per library algorithm
 "Louvain":[dict(gamma=g,refine=r) for g in GAMMAS for r in (False,True)],
 "Leiden":[dict(gamma=g,iterations=i) for g in GAMMAS for i in (1,3)],
 "LabelProp":[dict(thr=t,maxit=m) for t in ("default",0) for m in (5,20,50,200)],
 "Louvain-own":[dict(gamma=g) for g in GAMMAS],
 "LabelProp-own":[dict()]}
DEFAULT={"Louvain":dict(gamma=1.0,refine=False),"Leiden":dict(gamma=1.0,iterations=3),"LabelProp":dict(thr="default",maxit=200),"Louvain-own":dict(gamma=1.0),"LabelProp-own":dict()}
def make(algo,cfg,G):
    if algo=="Louvain": return nk.community.PLM(G,refine=cfg["refine"],gamma=cfg["gamma"],par="none")
    if algo=="Leiden": return nk.community.ParallelLeiden(G,randomize=True,iterations=cfg["iterations"],gamma=cfg["gamma"])
    if algo=="LabelProp":
        kw=dict(maxIterations=cfg["maxit"]); 
        if cfg["thr"]!="default": kw["updateThreshold"]=cfg["thr"]
        return nk.community.PLP(G,**kw)
def run_own(algo,name,reps,seed,gamma,partout=None):
    cmd=[os.path.join(ROOT,"community"),{"Louvain-own":"louvain","LabelProp-own":"lpa","LabelProp-nokeep":"lpa_nokeep"}[algo],f"{ROOT}/data/inst/{name}.edges",str(reps),str(seed),str(gamma)]+([partout] if partout else [])
    out=subprocess.check_output(cmd,text=True).strip().splitlines()
    return [tuple(float(x) for x in l.split(",")[1:]) for l in out]  # (rep,time,Q,k)
