import numpy as np, pandas as pd, networkit as nk, os, scipy.sparse as sp
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","inst")
def write_inst(name,n,edges,labels):
    e=np.asarray(edges,dtype=np.int64); e=e[e[:,0]!=e[:,1]]; e=np.sort(e,axis=1); e=np.unique(e,axis=0)
    with open(f"{D}/{name}.edges","w") as f:
        f.write(f"{n} {len(e)}\n"); np.savetxt(f,e,fmt="%d")
    np.savetxt(f"{D}/{name}.labels",np.asarray(labels),fmt="%d")
def read_inst(name):
    with open(f"{D}/{name}.edges") as f: n,m=map(int,f.readline().split())
    e=pd.read_csv(f"{D}/{name}.edges",sep=" ",header=None,skiprows=1).values
    G=nk.Graph(n)
    for u,v in e: G.addEdge(int(u),int(v))
    return G,np.loadtxt(f"{D}/{name}.labels",dtype=int)
def instances(kind):
    return sorted(x[:-6] for x in os.listdir(D) if x.endswith(".edges") and x.startswith(kind))
