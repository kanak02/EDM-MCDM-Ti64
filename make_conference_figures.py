#!/usr/bin/env python3
"""
Column-width figures (85 mm) for the conference version of the de-mineralised
water EDM / MCDM study.

Reads the result tables written by dmwater_mcdm_analysis.py, so it must be run
after that script.

Run:   python make_conference_figures.py
Writes: ../figures/conference/Fig1_objective_space.png, Fig2_rank_distribution.png,
        Fig3_smaa_acceptability.png, Fig4_noise_sweep.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "figures", "conference")
os.makedirs(OUT, exist_ok=True)

W = 85 / 25.4  # column width in inches
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

# ---------------------------------------------------------------- Fig. 1
A = pd.read_csv(os.path.join(RES, "T_decision_matrix.csv"))
fig, ax = plt.subplots(figsize=(W, 2.4))
sc = ax.scatter(A.Ra, A.MRR, c=A.TWR, s=18, cmap="plasma", edgecolor="k", lw=0.3, zorder=2)
for _, r in A.iterrows():
    ax.annotate(r.Alt, (r.Ra, r.MRR), fontsize=5, xytext=(2, 2), textcoords="offset points")
nd = A[A.NonDominated]
ax.scatter(nd.Ra, nd.MRR, s=48, facecolor="none", edgecolor="k", lw=0.6, zorder=3)
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("TWR (mg min$^{-1}$)"); cb.ax.tick_params(labelsize=6)
ax.set_xlabel("$R_a$ (µm)"); ax.set_ylabel("MRR (mg min$^{-1}$)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig1_objective_space.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. 2
R1 = pd.read_csv(os.path.join(RES, "T_ranks_all.csv")).set_index("Alt")
fig, ax = plt.subplots(figsize=(W, 2.0))
order = R1.median(axis=1).sort_values(kind="stable").index
ax.boxplot([R1.loc[a].values for a in order], widths=0.55, patch_artist=True,
           medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5, facecolor="#9DB4D6"),
           whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5), flierprops=dict(markersize=1.5))
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order, rotation=90, fontsize=5.5)
ax.invert_yaxis(); ax.set_ylabel("Rank")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig2_rank_distribution.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. 3
sm2 = pd.read_csv(os.path.join(RES, "T_smaa_acceptability.csv"))
scen = list(dict.fromkeys(sm2.Scenario))
lbl = {scen[0]: "Weights only", scen[1]: "Low noise", scen[2]: "High noise"}
g = sm2.groupby(["Scenario", "Alt"]).a1.mean().unstack(0)[scen]
g = g.loc[g.mean(axis=1).sort_values(ascending=False).index[:8]]
fig, ax = plt.subplots(figsize=(W, 1.9))
xx = np.arange(len(g)); wd = 0.27
for i, s in enumerate(scen):
    ax.bar(xx + (i - 1) * wd, g[s], wd, label=lbl[s], color=["#4C72B0", "#8172B3", "#DD8452"][i])
ax.set_xticks(xx); ax.set_xticklabels(g.index); ax.set_ylabel("First-rank acceptability $a^1$")
ax.legend(frameon=False, fontsize=6); fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig3_smaa_acceptability.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4
sw = pd.read_csv(os.path.join(RES, "T_noise_sweep_topsis.csv"))
lead = list(sm2[sm2.Scenario == scen[0]].groupby("Alt").a1.mean().sort_values(ascending=False).index[:4])
fig, ax = plt.subplots(figsize=(W, 1.9))
for a in lead:
    s = sw[sw.Alt == a]; ax.plot(s.CV * 100, s.a1, marker="o", ms=2.5, lw=0.9, label=a)
ax.set_xlabel("Common response CV (%)"); ax.set_ylabel("$a^1$ (TOPSIS, random weights)")
ax.legend(frameon=False, fontsize=6, ncol=2); fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig4_noise_sweep.png")); plt.close(fig)
print("Conference figures written to", OUT)
