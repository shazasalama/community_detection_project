"""Download real graphs (GitHub) and generate all LFR instances with fixed seeds. Idempotent."""
import numpy as np, scipy.sparse as sp, networkit as nk, os, subprocess, sys
sys.path.insert(0,os.path.dirname(__file__)); from common import *
os.makedirs(D,exist_ok=True); R=os.path.join(D,"..","raw"); os.makedirs(R,exist_ok=True)
REAL={"real_amazon_photo":"amazon_electronics_photo","real_amazon_computers":"amazon_electronics_computers","real_ms_cs":"ms_academic_cs","real_ms_physics":"ms_academic_phy"}
for nm,src in REAL.items():
    if os.path.exists(f"{D}/{nm}.edges"): continue
    p=f"{R}/{src}.npz"
    if not os.path.exists(p): subprocess.check_call(["curl","-sL","-o",p,f"https://github.com/shchur/gnn-benchmark/raw/master/data/npz/{src}.npz"])
    z=np.load(p,allow_pickle=True); A=sp.csr_matrix((z['adj_data'],z['adj_indices'],z['adj_indptr']),shape=z['adj_shape']); A=((A+A.T)>0).tocoo(); m=A.row<A.col
    write_inst(nm,A.shape[0],np.c_[A.row[m],A.col[m]],z['labels']); print(nm,flush=True)
def lfr(name,n,mu,seed):
    if os.path.exists(f"{D}/{name}.edges"): return
    nk.setSeed(seed,False); g=nk.generators.LFRGenerator(n); g.generatePowerlawDegreeSequence(15,max(50,n//20) if n<=2000 else 100,-2)
    g.generatePowerlawCommunitySizeSequence(20,max(100,n//10) if n<=2000 else 400,-1); g.setMu(mu); g.run()
    G=g.getGraph(); write_inst(name,n,list(G.iterEdges()),g.getPartition().getVector()); print(name,flush=True)
# training set: n=10000, mu=0.4, 5 independent graphs.  Held-out: n=20000, mu in {0.3,0.5}, 15 independent graphs each.
for s in range(5): lfr(f"lfrtrain_mu04_s{101+s}",10000,0.4,101+s)
for s in range(15): lfr(f"lfrheld_mu03_s{201+s}",20000,0.3,201+s)
for s in range(15): lfr(f"lfrheld_mu05_s{301+s}",20000,0.5,301+s)
# descriptive series (single graph per setting)
for n in [1000,2000,5000,10000,20000,50000,100000,200000]: lfr(f"lfrsize_n{n}",n,0.3,7+n)
for mu in [0.1,0.2,0.3,0.4,0.5,0.6,0.7]: lfr(f"lfrmu_{int(mu*10)}",20000,mu,7+20000)
