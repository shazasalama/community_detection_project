"""Correctness tests run BEFORE any timing. (1) Q of every algorithm == independent NetworkX modularity (1e-9) on 2 real graphs;
(2) own C++ Louvain/LPA partitions cover all nodes and Q agrees with NetworKit-Louvain within 0.01; (3) bridged cliques: all modularity optimisers give 2 communities;
(4) Zachary karate: Louvain-type Q >= 0.38 (optimum 0.4198); (5) brute force on a 10-node graph: Louvain/Leiden Q within 0.02 of the exhaustive optimum;
(6) Leiden communities are connected; (7) LFR ground-truth partition has high Q (generator sanity)."""
import sys,os,itertools,subprocess,numpy as np,networkx as nx,networkit as nk
sys.path.insert(0,os.path.dirname(__file__)); from common import *; from configs import *
from networkx.algorithms.community import modularity
nk.setNumberOfThreads(1); ok=0
def nxq(G,v):
    X=nx.Graph(); X.add_nodes_from(range(G.numberOfNodes())); X.add_edges_from(G.iterEdges()); d={}
    [d.setdefault(c,[]).append(i) for i,c in enumerate(v)]; return modularity(X,list(d.values())),X,d
for name in ["real_amazon_photo","real_ms_cs"]:
    G,lab=read_inst(name)
    for algo in ("Louvain","Leiden","LabelProp"):
        a=make(algo,DEFAULT[algo],G); a.run(); P=a.getPartition(); q,X,d=nxq(G,P.getVector()); assert abs(q-nk.community.Modularity().getQuality(P,G))<1e-9,(name,algo); ok+=1
        if algo=="Leiden": assert all(nx.is_connected(X.subgraph(c)) for c in d.values()),"Leiden: disconnected community"; ok+=1
    for algo in ("Louvain-own","LabelProp-own"):
        p="/tmp/t_part.txt"; (_,t,qo,k),=run_own(algo,name,1,7,1.0,p); v=np.loadtxt(p,dtype=int); assert len(v)==G.numberOfNodes()
        assert abs(nxq(G,v)[0]-qo)<2e-6,(algo,"own Q mismatch"); ok+=1
        if algo=="Louvain-own":
            a=make("Louvain",DEFAULT["Louvain"],G); a.run(); assert abs(nk.community.Modularity().getQuality(a.getPartition(),G)-qo)<0.01; ok+=1
# bridged cliques (own files)
H=nx.disjoint_union(nx.complete_graph(30),nx.complete_graph(30)); H.add_edge(0,30); write_inst("test_cliques",60,list(H.edges()),[0]*30+[1]*30); G2,_=read_inst("test_cliques")
for algo in ("Louvain","Leiden"):
    a=make(algo,DEFAULT[algo],G2); a.run(); assert a.getPartition().numberOfSubsets()==2,algo; ok+=1
p="/tmp/t_part.txt"; run_own("Louvain-own","test_cliques",1,3,1.0,p); assert len(set(np.loadtxt(p,dtype=int)))==2; ok+=1
# karate
K=nx.karate_club_graph(); write_inst("test_karate",34,list(K.edges()),[0]*34); G3,_=read_inst("test_karate")
for algo in ("Louvain","Leiden"):
    a=make(algo,DEFAULT[algo],G3); a.run(); assert nk.community.Modularity().getQuality(a.getPartition(),G3)>=0.38; ok+=1
run_own("Louvain-own","test_karate",1,3,1.0,p); assert nxq(G3,np.loadtxt(p,dtype=int))[0]>=0.38; ok+=1
# brute force optimum on a small random graph (set partitions of 9 nodes, Bell(9)=21147)
R=nx.gnp_random_graph(9,0.4,seed=3); R.remove_nodes_from([x for x in list(R) if R.degree(x)==0]); R=nx.convert_node_labels_to_integers(R); n=R.number_of_nodes()
def parts(lst):
    if not lst: yield []; return
    f,rest=lst[0],lst[1:]
    for p in parts(rest):
        for i in range(len(p)): yield p[:i]+[[f]+p[i]]+p[i+1:]
        yield [[f]]+p
best=max(modularity(R,p) for p in parts(list(range(n)))); write_inst("test_small",n,list(R.edges()),[0]*n); G4,_=read_inst("test_small")
for algo in ("Louvain","Leiden"):
    a=make(algo,DEFAULT[algo],G4); a.run(); q=nk.community.Modularity().getQuality(a.getPartition(),G4); assert q>=best-0.02,(algo,q,best); ok+=1
run_own("Louvain-own","test_small",1,3,1.0,p); assert nxq(G4,np.loadtxt(p,dtype=int))[0]>=best-0.02; ok+=1
# LFR ground truth sanity
G5,l5=read_inst("lfrheld_mu03_s201"); assert nxq(G5,l5)[0]>0.6; ok+=1
for f in ("test_cliques","test_karate","test_small"):
    for ext in ("edges","labels"): os.remove(f"{D}/{f}.{ext}")
print("ALL",ok,"CHECKS PASSED")
