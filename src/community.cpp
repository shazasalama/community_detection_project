// Own (textbook) baselines: Louvain (Blondel et al. 2008) and asynchronous Label Propagation (Raghavan et al. 2007).
// usage: community <louvain|lpa> <edgefile> <reps> <seed> <gamma> [partition_out]
// Timing covers only the algorithm (graph is already in memory); 1 untimed warm-up run first.
#include <bits/stdc++.h>
using namespace std;
typedef long long ll;
struct Graph { int n=0; vector<ll> off; vector<int> adj; vector<double> w, self, deg; double m2=0; };

static Graph build(int n, const vector<array<int,2>>& E) {
  Graph g; g.n=n; g.off.assign(n+1,0); g.self.assign(n,0);
  for (auto&e:E) if (e[0]!=e[1]) { g.off[e[0]+1]++; g.off[e[1]+1]++; }
  for (int i=0;i<n;i++) g.off[i+1]+=g.off[i];
  g.adj.resize(g.off[n]); g.w.assign(g.off[n],1.0); vector<ll> p(g.off.begin(),g.off.end()-1);
  for (auto&e:E) if (e[0]!=e[1]) { g.adj[p[e[0]]++]=e[1]; g.adj[p[e[1]]++]=e[0]; }
  g.deg.assign(n,0); for (int i=0;i<n;i++){ g.deg[i]=g.off[i+1]-g.off[i]; g.m2+=g.deg[i]; }
  return g;
}
static double modularity(const Graph& g, const vector<int>& c, double gamma) {
  int k=*max_element(c.begin(),c.end())+1; vector<double> in(k,0), tot(k,0);
  for (int i=0;i<g.n;i++){ tot[c[i]]+=g.deg[i]; for(ll e=g.off[i];e<g.off[i+1];e++) if(c[g.adj[e]]==c[i]) in[c[i]]+=g.w[e]; }
  double q=0; for(int x=0;x<k;x++) q+=in[x]/g.m2-gamma*(tot[x]/g.m2)*(tot[x]/g.m2); return q;
}
static vector<int> louvain(const Graph& g0, double gamma, mt19937_64& rng) {
  Graph g=g0; vector<int> mem(g0.n); iota(mem.begin(),mem.end(),0);
  while (true) {
    int n=g.n; vector<int> comm(n), order(n); iota(comm.begin(),comm.end(),0); iota(order.begin(),order.end(),0);
    shuffle(order.begin(),order.end(),rng); vector<double> tot(g.deg), wt(n,0); vector<int> touched; bool improved=false;
    for (int pass=0; pass<100; pass++) {
      int moves=0;
      for (int i: order) {
        int ci=comm[i]; double di=g.deg[i]; touched.clear();
        for (ll e=g.off[i];e<g.off[i+1];e++){ int c=comm[g.adj[e]]; if(wt[c]==0) touched.push_back(c); wt[c]+=g.w[e]; }
        tot[ci]-=di; double best=wt[ci]-gamma*tot[ci]*di/g.m2; int bc=ci;
        for (int c: touched){ double gain=wt[c]-gamma*tot[c]*di/g.m2; if(gain>best+1e-12){best=gain;bc=c;} }
        for (int c: touched) wt[c]=0;
        tot[bc]+=di; if(bc!=ci){comm[i]=bc;moves++;}
      }
      if(moves) improved=true; else break;
    }
    if(!improved) break;
    vector<int> id(n,-1); int k=0; for(int i=0;i<n;i++) if(id[comm[i]]<0) id[comm[i]]=k++;
    for(auto& m: mem) m=id[comm[m]];
    vector<vector<int>> members(k); for(int i=0;i<n;i++) members[id[comm[i]]].push_back(i);
    Graph h; h.n=k; h.self.assign(k,0); h.off.assign(k+1,0); h.deg.assign(k,0); h.m2=g.m2; vector<double> acc(k,0); vector<int> tc;
    for(int c=0;c<k;c++){
      tc.clear();
      for(int i: members[c]){ h.self[c]+=g.self[i];
        for(ll e=g.off[i];e<g.off[i+1];e++){ int cj=id[comm[g.adj[e]]]; if(cj==c) h.self[c]+=g.w[e]/2; else { if(acc[cj]==0) tc.push_back(cj); acc[cj]+=g.w[e]; } } }
      for(int cj: tc){ h.adj.push_back(cj); h.w.push_back(acc[cj]); h.deg[c]+=acc[cj]; acc[cj]=0; }
      h.deg[c]+=2*h.self[c]; h.off[c+1]=h.adj.size();
    }
    g=move(h);
    if(g.n==1) break;
  }
  return mem;
}
static vector<int> lpa(const Graph& g, mt19937_64& rng, bool keep=true) {
  int n=g.n; vector<int> lab(n), order(n); iota(lab.begin(),lab.end(),0); iota(order.begin(),order.end(),0);
  vector<double> cnt(n,0); vector<int> t;
  for (int it=0; it<200; it++) {
    shuffle(order.begin(),order.end(),rng); int changes=0;
    for (int i: order) {
      if (g.off[i]==g.off[i+1]) continue; t.clear();
      for(ll e=g.off[i];e<g.off[i+1];e++){ int l=lab[g.adj[e]]; if(cnt[l]==0) t.push_back(l); cnt[l]+=g.w[e]; }
      double mx=0; for(int l:t) mx=max(mx,cnt[l]);
      if (!keep ? (cnt[lab[i]]<=mx) : (cnt[lab[i]]<mx)) { vector<int> c; for(int l:t) if(cnt[l]==mx) c.push_back(l); int nl=c[rng()%c.size()]; if(nl!=lab[i]) changes++; lab[i]=nl; }
      for(int l:t) cnt[l]=0;
    }
    if(!changes) break;
  }
  vector<int> id(n,-1); int k=0; for(int i=0;i<n;i++){ if(id[lab[i]]<0) id[lab[i]]=k++; lab[i]=id[lab[i]]; } return lab;
}
int main(int argc,char**argv){
  if(argc<6){ fprintf(stderr,"usage\n"); return 1; }
  string algo=argv[1]; int reps=atoi(argv[3]); ll seed=atoll(argv[4]); double gamma=atof(argv[5]); string out=argc>6?argv[6]:"";
  FILE*f=fopen(argv[2],"r"); int n; ll m; if(fscanf(f,"%d %lld",&n,&m)!=2) return 2;
  vector<array<int,2>> E(m); for(ll i=0;i<m;i++) if(fscanf(f,"%d %d",&E[i][0],&E[i][1])!=2) return 2; fclose(f);
  Graph g=build(n,E);
  auto run=[&](ll s){ mt19937_64 rng(s); return algo=="louvain"?louvain(g,gamma,rng):lpa(g,rng,algo!="lpa_nokeep"); };
  run(seed+999); // warm-up
  for(int r=0;r<reps;r++){
    auto t0=chrono::steady_clock::now(); vector<int> c=run(seed+r); double dt=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
    printf("%s,%d,%.6f,%.6f,%d\n",algo.c_str(),r,dt,modularity(g,c,1.0),*max_element(c.begin(),c.end())+1);
    if(r==0&&!out.empty()){ FILE*o=fopen(out.c_str(),"w"); for(int x:c) fprintf(o,"%d\n",x); fclose(o); }
  }
}
