"""Tables, Wilcoxon tests (valid unit = independent held-
out LFR graphs, Holm-corrected), scaling fits, figures."""

import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon

rd = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(p))])

R = rd("results/raw_real.csv")
H = rd("results/raw_lfrheld.csv")
Z = rd("results/raw_lfrsize_*.csv")
M = rd("results/raw_lfrmu.csv")

T = R[R.cfgset == "tuned"]
ALG = ["LabelProp", "LabelProp-own", "Louvain", "Louvain-own", "Leiden"]

col = {
    "LabelProp": "tab:green",
    "LabelProp-own": "lightgreen",
    "Louvain": "tab:blue",
    "Louvain-own": "lightskyblue",
    "Leiden": "tab:red"
}

iqr = lambda x: (x.quantile(.25), x.quantile(.75))

# ---- real graphs (train = photo, cs ; held-out = computers, physics)

g = T.groupby(["inst", "algo"]).agg(
    n=("n", "first"),
    m=("m", "first"),
    t=("time", "median"),
    t1=("time", lambda x: x.quantile(.25)),
    t3=("time", lambda x: x.quantile(.75)),
    Q=("Q", "median"),
    k=("k", "median"),
    NMI=("NMI", "median")
).reset_index()

g.round(4).to_csv("results/table_real.csv", index=False)

# ---- Wilcoxon on held-out LFR:
# per-graph median over 7 reps, 15 independent graphs per mu

Hd = H[
    (H.cfgset == "default") &
    (H.algo == "Louvain")
].assign(algo="Louvain-default")

H = pd.concat([H[H.cfgset == "tuned"], Hd])

H["mu"] = (
    H.inst.str.extract(r"mu(\d\d)")[0].astype(int) / 10
)

# First calculate the median for each independent graph.
# Include k here so the LFR summary uses the same per-graph aggregation.

P = H.groupby(["mu", "inst", "algo"])[
    ["time", "Q", "NMI", "k"]
].median().reset_index()

pairs = [
    ("Leiden", "Louvain"),
    ("Leiden", "LabelProp-own"),
    ("Louvain", "LabelProp-own"),
    ("Leiden", "LabelProp"),
    ("Louvain", "LabelProp"),
    ("Louvain-own", "Louvain"),
    ("LabelProp-own", "LabelProp"),
    ("Louvain-own", "Louvain-default")
]

rows = []

for mu in (0.3, 0.5):
    for a, b in pairs:
        for met in ("Q", "NMI", "time"):

            x = P[
                (P.mu == mu) &
                (P.algo == a)
            ].set_index("inst")[met]

            y = P[
                (P.mu == mu) &
                (P.algo == b)
            ].set_index("inst")[met].reindex(x.index)

            d = x - y

            try:
                p = wilcoxon(x, y).pvalue
            except ValueError:
                p = 1.0

            rows.append(dict(
                mu=mu,
                A=a,
                B=b,
                metric=met,
                n_graphs=len(x),
                median_A=x.median(),
                median_B=y.median(),
                median_diff=d.median(),
                winsA=int((d > 0).sum()),
                p=p
            ))

W = pd.DataFrame(rows).sort_values("p")

m = len(W)

W["p_holm"] = np.minimum(
    1,
    np.maximum.accumulate(
        (m - np.arange(m)) * W.p.values
    )
)

W = W.sort_values(["mu", "A", "B", "metric"])

W.to_csv("results/wilcoxon_holm.csv", index=False)

print(
    "tests:", m,
    "significant after Holm (0.05):",
    (W.p_holm < 0.05).sum()
)

# ---- held-out LFR summary
# IMPORTANT: aggregate from P (per-graph medians), not directly from H.

hs = P.groupby(["mu", "algo"]).agg(
    t=("time", "median"),
    Q=("Q", "median"),
    k=("k", "median"),
    NMI=("NMI", "median")
).reset_index()

hs.round(4).to_csv("results/table_lfrheld.csv", index=False)

# ---- tuning effect (library defaults vs tuned) on held-out

Hall = pd.concat([rd("results/raw_lfrheld.csv")])

Hall["mu"] = (
    Hall.inst.str.extract(r"mu(\d\d)")[0].astype(int) / 10
)

te = pd.concat([
    Hall.assign(sc="LFR-heldout mu=" + Hall.mu.astype(str)),
    R.assign(sc=R.inst)
])

te = te[
    ~te.algo.str.endswith("own")
].groupby(
    ["sc", "algo", "cfgset"]
).NMI.median().unstack().reset_index()

te.round(4).to_csv("results/table_tuning_effect.csv", index=False)

# ---- scaling

S = Z[Z.cfgset == "tuned"].groupby(
    ["n", "algo"]
).agg(
    t=("time", "median"),
    m=("m", "first"),
    Q=("Q", "median"),
    NMI=("NMI", "median"),
    k=("k", "median")
).reset_index()

S.to_csv("results/table_scaling.csv", index=False)

fits = {}

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))

for a in ALG:
    d = S[S.algo == a]

    sl, ic = np.polyfit(
        np.log(d.m),
        np.log(d.t),
        1
    )

    fits[a] = round(sl, 3)

    ax[0].loglog(
        d.m,
        d.t,
        "o-",
        c=col[a],
        label=f"{a} (slope {sl:.2f})"
    )

ax[0].loglog(
    S.m.unique(),
    S[S.algo == "LabelProp-own"].t.iloc[0]
    * S.m.unique() / S.m.unique()[0],
    "k--",
    lw=.7,
    label="O(m)"
)

ax[0].set_xlabel("edges m")
ax[0].set_ylabel("median time (s)")
ax[0].legend(fontsize=6)
ax[0].set_title("Scaling, LFR mu=0.3 (1 graph/size)")

Mu = M[M.cfgset == "tuned"].groupby(
    ["inst", "algo"]
).agg(
    NMI=("NMI", "median"),
    Q=("Q", "median")
).reset_index()

Mu["mu"] = Mu.inst.str[-1].astype(int) / 10

for a in ALG:
    d = Mu[Mu.algo == a].sort_values("mu")

    ax[1].plot(
        d.mu, d.NMI, "o-",
        c=col[a], label=a
    )

    ax[2].plot(
        d.mu, d.Q, "o-",
        c=col[a], label=a
    )

ax[1].set_xlabel("mixing parameter mu")
ax[1].set_ylabel("NMI vs planted")
ax[1].set_title("Recovery vs. noise (n=20000)")

ax[2].set_xlabel("mixing parameter mu")
ax[2].set_ylabel("modularity Q")
ax[2].set_title("Modularity vs. noise")

ax[1].legend(fontsize=6)

plt.tight_layout()

plt.savefig("results/fig_scaling_mu.pdf")
plt.savefig("results/fig_scaling_mu.png", dpi=120)

json.dump(
    fits,
    open("results/scaling_slopes.json", "w")
)

# ---- per-graph distributions on held-out LFR

fig, ax = plt.subplots(2, 3, figsize=(12, 6))

for i, mu in enumerate((0.3, 0.5)):
    for j, (met, lab) in enumerate((
        ("NMI", "NMI vs planted"),
        ("Q", "modularity Q"),
        ("time", "time (s)")
    )):

        data = [
            P[
                (P.mu == mu) &
                (P.algo == a)
            ][met].values
            for a in ALG
        ]

        bp = ax[i, j].boxplot(
            data,
            patch_artist=True,
            widths=.6
        )

        for patch, a in zip(bp["boxes"], ALG):
            patch.set_facecolor(col[a])

        ax[i, j].set_xticklabels(
            [a.replace("LabelProp", "LPA") for a in ALG],
            fontsize=7
        )

        ax[i, j].set_title(
            f"mu={mu}: {lab}",
            fontsize=9
        )

        if met == "time":
            ax[i, j].set_yscale("log")

plt.tight_layout()

plt.savefig("results/fig_heldout_boxplots.pdf")
plt.savefig("results/fig_heldout_boxplots.png", dpi=110)

# ---- scaling table

sel = S[S.n.isin([1000, 10000, 50000, 200000])]

L = []

for n in [1000, 10000, 50000, 200000]:
    for a in ALG:

        r = sel[
            (sel.n == n) &
            (sel.algo == a)
        ].iloc[0]

        L.append(
            f"{n if a == ALG[0] else ''} & "
            f"{int(r.m) if a == ALG[0] else ''} & "
            f"{a} & {r.t*1e3:.1f} & "
            f"{r.Q:.3f} & {int(r.k)} & "
            f"{r.NMI:.3f} \\\\"
        )

    L.append("\\hline")

open("results/tab_scaling.tex", "w").write("\n".join(L))

# ---- LaTeX tables

nm = {
    "real_amazon_photo": "Amazon-Photo",
    "real_ms_cs": "MS-CS",
    "real_amazon_computers": "Amazon-Computers",
    "real_ms_physics": "MS-Physics"
}

split = {
    "real_amazon_photo": "train",
    "real_ms_cs": "train",
    "real_amazon_computers": "held-out",
    "real_ms_physics": "held-out"
}

L = []

for k in [
    "real_amazon_computers",
    "real_ms_physics",
    "real_amazon_photo",
    "real_ms_cs"
]:

    d = g[g.inst == k].set_index("algo")

    for i, a in enumerate(ALG):

        r = d.loc[a]

        L.append(
            f"{nm[k]+' ('+split[k]+')' if i == 0 else ''} & "
            f"{a} & "
            f"{r.t*1e3:.1f} [{r.t1*1e3:.1f}--{r.t3*1e3:.1f}] & "
            f"{r.Q:.3f} & {int(r.k)} & {r.NMI:.3f} \\\\"
        )

    L.append("\\hline")

open("results/tab_real.tex", "w").write("\n".join(L))

L = []

for _, r in W.iterrows():

    if r.metric in ("NMI", "Q", "time"):

        p = lambda v: (
            "$<10^{-3}$" if v < 1e-3 else f"{v:.3f}"
        )

        L.append(
            f"{r.mu} & {r.A} vs {r.B} & "
            f"{r.metric} & {r.median_diff:+.4g} & "
            f"{r.winsA}/{r.n_graphs} & "
            f"{p(r.p)} & {p(r.p_holm)} \\\\"
        )

open("results/tab_wilcoxon.tex", "w").write("\n".join(L))
