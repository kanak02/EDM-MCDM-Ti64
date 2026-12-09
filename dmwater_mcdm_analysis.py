#!/usr/bin/env python3
"""
  "Robust multi-criteria selection of EDM parameters for Ti-6Al-4V in
   de-mineralised water under measurement uncertainty"

Run:   python dmwater_mcdm_analysis.py      
Needs: numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib
Outputs: ../results/*.csv, ../figures/*.png (600 dpi)

Units: Ton, Toff in microseconds.
All random procedures are seeded (SEED).
"""
import itertools, os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import RepeatedKFold, LeaveOneOut
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

warnings.filterwarnings("ignore")
SEED = 2024; rng = np.random.default_rng(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results"); FIG = os.path.join(HERE, "..", "figures")
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 600})

FACT = ["I", "Ton", "Toff"]; RESP = ["MRR", "TWR", "Ra"]
LEVELS = {"I": [3, 8, 12], "Ton": [5, 10, 30], "Toff": [7, 10, 25]}
BENEFIT = np.array([True, False, False])          # MRR max, TWR min, Ra min
raw = pd.read_csv(os.path.join(HERE, "..", "data", "edm_water_20runs.csv"))
assert len(raw) == 20
coded = lambda d: pd.DataFrame({k: np.interp(d[k], LEVELS[k], [-1, 0, 1]) for k in FACT}, index=d.index)

# =============================================================================
# 1. Data diagnostics: duplicate pair, influence / outlier screening
# =============================================================================
dup = raw[raw.duplicated(FACT, keep=False)]
rep_rows = []
for r in RESP:
    v = dup[r].values
    rep_rows.append({"Response": r, "values": "; ".join(f"{x:.4g}" for x in v),
                     "CV_%": 100 * np.std(v, ddof=1) / np.mean(v)})
pd.DataFrame(rep_rows).to_csv(os.path.join(RES, "T_duplicate_pair.csv"), index=False)

Xc = coded(raw)
diag = raw[["Run"] + FACT + RESP].copy()
for r in RESP:
    m = sm.OLS(raw[r], sm.add_constant(Xc)).fit(); inf = m.get_influence()
    diag[f"{r}_ext_stud"] = inf.resid_studentized_external
    diag[f"{r}_CookD"] = inf.cooks_distance[0]
    # Bonferroni-adjusted outlier test (two-sided, n tests)
    df_t = m.df_resid - 1
    diag[f"{r}_p_bonf"] = np.minimum(1, len(raw) * 2 * stats.t.sf(np.abs(inf.resid_studentized_external), df_t))
diag.to_csv(os.path.join(RES, "T_outlier_diagnostics.csv"), index=False)
flag = diag[(diag[[f"{r}_p_bonf" for r in RESP]] < 0.05).any(axis=1)]
print("Flagged runs (Bonferroni p<0.05):\n", flag[["Run"] + FACT + [f"{r}_ext_stud" for r in RESP] + [f"{r}_p_bonf" for r in RESP]].round(4))


# =============================================================================
# 2. Factor effects (first-order models) and predictability (nested CV)
# =============================================================================
class Lin(BaseEstimator, RegressorMixin):
    def __init__(self, quad=False): self.quad = quad
    def _d(self, X):
        X = pd.DataFrame(np.asarray(X), columns=FACT)
        if self.quad:
            for a, b in itertools.combinations(FACT, 2): X[a + "*" + b] = X[a] * X[b]
            for a in FACT: X[a + "^2"] = X[a] ** 2
        return sm.add_constant(X, has_constant="add")
    def fit(self, X, y): self.m_ = sm.OLS(np.asarray(y), self._d(X)).fit(); return self
    def predict(self, X): return self.m_.predict(self._d(X))


def learners():
    k = C(1.0, (1e-2, 1e2)) * RBF([1.0] * 3, (0.1, 100)) + WhiteKernel(0.1, (1e-5, 10))
    return {"Mean baseline": DummyRegressor(), "Linear OLS": Lin(False), "Quadratic OLS": Lin(True),
            "GPR (ARD-RBF)": GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=SEED),
            "Random forest": RandomForestRegressor(300, min_samples_leaf=2, random_state=SEED)}


def q2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2)


eff_rows, cv_rows = [], []
X = Xc.values
for r in RESP:
    y = raw[r].values
    m = sm.OLS(y, sm.add_constant(pd.DataFrame(X, columns=FACT))).fit()
    row = {"Response": r, "R2": m.rsquared, "p_model": m.f_pvalue}
    for k in FACT: row[f"b_{k}"] = m.params[k]; row[f"p_{k}"] = m.pvalues[k]
    eff_rows.append(row)
    for name, L in learners().items():
        sc = []
        for rep_i, (tr, te) in enumerate(RepeatedKFold(n_splits=5, n_repeats=20, random_state=SEED).split(X)):
            if rep_i % 5 == 0: oof = np.empty(len(y))
            oof[te] = clone(L).fit(X[tr], y[tr]).predict(X[te])
            if rep_i % 5 == 4: sc.append(q2(y, oof))
        loo = np.array([clone(L).fit(X[tr], y[tr]).predict(X[te])[0] for tr, te in LeaveOneOut().split(X)])
        cv_rows.append({"Response": r, "Model": name, "Q2_5fold_mean": np.mean(sc),
                        "Q2_5fold_sd": np.std(sc, ddof=1), "Q2_LOO": q2(y, loo)})
pd.DataFrame(eff_rows).to_csv(os.path.join(RES, "T_linear_effects.csv"), index=False)
cvdf = pd.DataFrame(cv_rows); cvdf.to_csv(os.path.join(RES, "T_model_benchmark.csv"), index=False)
print(cvdf.pivot_table(index="Model", columns="Response", values="Q2_5fold_mean").round(3))

# =============================================================================
# 3. Decision matrix: 19 distinct settings (duplicate pair averaged)
# =============================================================================
A = raw.groupby(FACT, sort=False)[RESP].mean().reset_index()
A.insert(0, "Alt", [f"S{i + 1}" for i in range(len(A))])
M = A[RESP].values.astype(float); nA = len(A)


def dominated(Mx):
    """True where an alternative is Pareto-dominated (MRR max, TWR and Ra min)."""
    G = np.where(BENEFIT, Mx, -Mx); out = np.zeros(len(Mx), bool)
    for i in range(len(Mx)):
        out[i] = any(np.all(G[k] >= G[i]) and np.any(G[k] > G[i]) for k in range(len(Mx)) if k != i)
    return out


A["NonDominated"] = ~dominated(M)
A.to_csv(os.path.join(RES, "T_decision_matrix.csv"), index=False)


# ---------------- weighting methods
def w_equal(M): return np.ones(M.shape[1]) / M.shape[1]


def w_entropy(M):
    P = M / M.sum(0); E = -(P * np.log(P)).sum(0) / np.log(len(M)); d = 1 - E; return d / d.sum()


def minmax(M):
    N = (M - M.min(0)) / (M.max(0) - M.min(0))
    N[:, ~BENEFIT] = 1 - N[:, ~BENEFIT]; return N


def w_sd(M):
    s = minmax(M).std(0, ddof=1); return s / s.sum()


def w_critic(M):
    N = minmax(M); s = N.std(0, ddof=1); R = np.corrcoef(N.T); c = s * (1 - R).sum(0); return c / c.sum()


WEIGHTS = {"Equal": w_equal, "Entropy": w_entropy, "SD": w_sd, "CRITIC": w_critic}


# ---------------- MCDM methods: each returns a score where HIGHER = better
def topsis(M, w):
    V = w * M / np.sqrt((M ** 2).sum(0))
    best = np.where(BENEFIT, V.max(0), V.min(0)); worst = np.where(BENEFIT, V.min(0), V.max(0))
    dp = np.sqrt(((V - best) ** 2).sum(1)); dn = np.sqrt(((V - worst) ** 2).sum(1)); return dn / (dp + dn)


def gra(M, w, zeta=0.5):
    N = minmax(M); D = np.abs(1 - N); xi = (D.min() + zeta * D.max()) / (D + zeta * D.max()); return (xi * w).sum(1)


def moora(M, w):
    N = w * M / np.sqrt((M ** 2).sum(0)); return N[:, BENEFIT].sum(1) - N[:, ~BENEFIT].sum(1)


def edas(M, w):
    av = M.mean(0)
    pda = np.where(BENEFIT, np.maximum(0, M - av), np.maximum(0, av - M)) / av
    nda = np.where(BENEFIT, np.maximum(0, av - M), np.maximum(0, M - av)) / av
    sp, sn = (pda * w).sum(1), (nda * w).sum(1)
    nsp = sp / sp.max() if sp.max() > 0 else sp; nsn = 1 - sn / sn.max() if sn.max() > 0 else 1 - sn
    return 0.5 * (nsp + nsn)


def vikor(M, w, v=0.5):
    fb = np.where(BENEFIT, M.max(0), M.min(0)); fw = np.where(BENEFIT, M.min(0), M.max(0))
    d = w * (fb - M) / (fb - fw); S, R = d.sum(1), d.max(1)
    Q = v * (S - S.min()) / (S.max() - S.min() + 1e-12) + (1 - v) * (R - R.min()) / (R.max() - R.min() + 1e-12)
    return -Q


METHODS = {"TOPSIS": topsis, "GRA": gra, "MOORA": moora, "EDAS": edas, "VIKOR": vikor}


def rank(score): return stats.rankdata(-score, method="min").astype(int)


# =============================================================================
# 4. Deterministic ranking: 5 methods x 4 weightings
# =============================================================================
wt = pd.DataFrame({k: f(M) for k, f in WEIGHTS.items()}, index=RESP).T
wt.to_csv(os.path.join(RES, "T_weights.csv"))
print(wt.round(4))
R = pd.DataFrame(index=A.Alt)
for (mn, mf), (wn, wf) in itertools.product(METHODS.items(), WEIGHTS.items()):
    R[f"{mn}|{wn}"] = rank(mf(M, wf(M)))
R.to_csv(os.path.join(RES, "T_ranks_all.csv"))
rho = R.corr(method="spearman")
# Kendall's W across the 20 rankings
m_, n_ = R.shape[1], R.shape[0]; Rs = R.sum(1); S = ((Rs - Rs.mean()) ** 2).sum()
W_all = 12 * S / (m_ ** 2 * (n_ ** 3 - n_)); chi = m_ * (n_ - 1) * W_all; pW = stats.chi2.sf(chi, n_ - 1)
top = R.apply(lambda c: R.index[c == 1][0]).value_counts()
summary = pd.DataFrame({"Kendall_W": [W_all], "chi2": [chi], "p": [pW],
                        "min_spearman": [rho.values[np.triu_indices(m_, 1)].min()],
                        "median_spearman": [np.median(rho.values[np.triu_indices(m_, 1)])]})
summary.to_csv(os.path.join(RES, "T_concordance.csv"), index=False)
top.to_csv(os.path.join(RES, "T_top_choice_counts.csv"))
print(summary.round(4)); print(top)



def pairs_reversed(a, b):
    return int(sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i in range(len(a)) for j in range(i + 1, len(a))))


# Rank reversal: remove each alternative in turn (weights recomputed), compare the
# order of the remaining 18 alternatives with their order in the full ranking.
rr = []
for k in range(nA):
    keep = np.arange(nA) != k; Mk = M[keep]
    for (mn, mf), (wn, wf) in itertools.product(METHODS.items(), WEIGHTS.items()):
        col = f"{mn}|{wn}"; full = R[col].values; a_ = full[keep]; b_ = rank(mf(Mk, wf(Mk)))
        lead_full = A.Alt[np.argmin(full)]; lead_k = A.Alt[keep].values[np.argmin(b_)]
        rr.append({"Removed": A.Alt[k], "Method": mn, "Weighting": wn, "Combination": col,
                   "pairs_reversed": pairs_reversed(a_, b_), "Spearman": stats.spearmanr(a_, b_)[0],
                   "leader_removed": lead_full == A.Alt[k],
                   "leader_changed": (lead_full != A.Alt[k]) and (lead_k != lead_full)})
rr = pd.DataFrame(rr); rr.to_csv(os.path.join(RES, "T_rank_reversal_loo.csv"), index=False)
rrs = rr.groupby(["Method", "Weighting"], sort=False).agg(mean_pairs=("pairs_reversed", "mean"),
                                                          max_pairs=("pairs_reversed", "max"),
                                                          min_spearman=("Spearman", "min"),
                                                          leader_changes=("leader_changed", "sum")).reset_index()
rrs.to_csv(os.path.join(RES, "T_rank_reversal_summary.csv"), index=False)
print(rrs.round(2))

# Ranking restricted to the Pareto non-dominated alternatives (weights recomputed)
ND = A.NonDominated.values; Mn = M[ND]
Rn = pd.DataFrame(index=A.Alt[ND])
for (mn, mf), (wn, wf) in itertools.product(METHODS.items(), WEIGHTS.items()):
    Rn[f"{mn}|{wn}"] = rank(mf(Mn, wf(Mn)))
Rn.to_csv(os.path.join(RES, "T_ranks_nondominated.csv"))
nd_rows = []
for col in R.columns:
    a_ = stats.rankdata(R[col].values[ND]); b_ = Rn[col].values
    nd_rows.append({"Combination": col, "pairs_reversed": pairs_reversed(a_, b_),
                    "leader_full": A.Alt[np.argmin(R[col].values)], "leader_nd": Rn.index[np.argmin(b_)]})
pd.DataFrame(nd_rows).to_csv(os.path.join(RES, "T_nondominated_reversal.csv"), index=False)
print(pd.DataFrame(nd_rows))

# =============================================================================
# 5. Stochastic multicriteria acceptability analysis (SMAA-2 style)
#    weights ~ U(simplex);  responses ~ y * exp(N(0, sigma_r^2))
# =============================================================================
NSIM = 4000


def smaa(Mbase, sigma, method, nsim=NSIM, fixed_w=None, seed=SEED):
    g = np.random.default_rng(seed); n = len(Mbase); acc = np.zeros((n, n))
    for _ in range(nsim):
        w = g.dirichlet(np.ones(3)) if fixed_w is None else fixed_w
        Mi = Mbase * np.exp(g.normal(0, 1, Mbase.shape) * sigma)
        r = rank(method(Mi, w)); acc[np.arange(n), r - 1] += 1
    return acc / nsim


# noise scenarios (CV ~ sigma for lognormal). Low noise: duplicate pair (results/T_duplicate_pair.csv).
# High noise: CVs of the three SiC-PMEDM centre runs on the same set-up (data/pmedm_centre_replicates.csv).
dpv = pd.read_csv(os.path.join(RES, "T_duplicate_pair.csv")).set_index("Response")["CV_%"] / 100
LOW = f"Low noise (duplicate pair: {dpv.MRR:.0%}/{dpv.TWR:.0%}/{dpv.Ra:.0%})"
SCEN = {"Weights only (no noise)": np.array([0, 0, 0]),
        LOW: dpv[RESP].values.astype(float),
        "High noise (PMEDM centre runs: 46/46/3 %)": np.array([0.46, 0.46, 0.028])}
sm_rows = []
for sname, sig in SCEN.items():
    for mn, mf in METHODS.items():
        acc = smaa(M, sig, mf)
        for i in range(nA):
            sm_rows.append({"Scenario": sname, "Method": mn, "Alt": A.Alt[i], "a1": acc[i, 0],
                            "a_top3": acc[i, :3].sum(), "expected_rank": (acc[i] * np.arange(1, nA + 1)).sum()})
smdf = pd.DataFrame(sm_rows); smdf.to_csv(os.path.join(RES, "T_smaa_acceptability.csv"), index=False)
piv = smdf.pivot_table(index="Alt", columns=["Scenario", "Method"], values="a1")
print(smdf.groupby(["Scenario", "Alt"]).a1.mean().unstack(0).round(3).sort_values(list(SCEN)[0], ascending=False).head(8))

# Ordinal-preference SMAA (low-noise scenario):
#   productivity priority  w_MRR >= w_Ra >= w_TWR ;  finish priority  w_Ra >= w_MRR >= w_TWR
def smaa_ordinal(Mbase, sigma, method, order, nsim=NSIM, seed=SEED):
    g = np.random.default_rng(seed); n = len(Mbase); acc = np.zeros((n, n))
    for _ in range(nsim):
        w = np.sort(g.dirichlet(np.ones(3)))[::-1]; ww = np.empty(3); ww[order] = w
        Mi = Mbase * np.exp(g.normal(0, 1, Mbase.shape) * sigma)
        r = rank(method(Mi, ww)); acc[np.arange(n), r - 1] += 1
    return acc / nsim
ordr = []
for pname, order in {"Productivity priority (w_MRR>=w_Ra>=w_TWR)": [0, 2, 1],
                     "Finish priority (w_Ra>=w_MRR>=w_TWR)": [2, 0, 1]}.items():
    for mn, mf in METHODS.items():
        acc = smaa_ordinal(M, SCEN[LOW], mf, order)
        for i in range(nA):
            ordr.append({"Preference": pname, "Method": mn, "Alt": A.Alt[i], "a1": acc[i, 0],
                         "a_top3": acc[i, :3].sum(), "expected_rank": (acc[i] * np.arange(1, nA + 1)).sum()})
ordr = pd.DataFrame(ordr); ordr.to_csv(os.path.join(RES, "T_smaa_ordinal_preferences.csv"), index=False)
print(ordr.groupby(["Preference", "Alt"])[["a1", "a_top3", "expected_rank"]].mean().round(3).sort_values("a1", ascending=False).groupby(level=0).head(4))

# Noise sweep (TOPSIS, random weights): a1 of leading alternatives vs CV
sweep = []
lead = list(smdf[smdf.Scenario == list(SCEN)[0]].groupby("Alt").a1.mean().sort_values(ascending=False).index[:4])
for cv in [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
    acc = smaa(M, np.array([cv, cv, cv]), topsis, nsim=3000)
    for i, a in enumerate(A.Alt):
        sweep.append({"CV": cv, "Alt": a, "a1": acc[i, 0], "a_top3": acc[i, :3].sum()})
sweep = pd.DataFrame(sweep); sweep.to_csv(os.path.join(RES, "T_noise_sweep_topsis.csv"), index=False)

# =============================================================================
# 6. Figures
# =============================================================================
lab = {"I": "I (A)", "Ton": r"$T_{on}$ (µs)", "Toff": r"$T_{off}$ (µs)", "MRR": "MRR (mg/min)",
       "TWR": "TWR (mg/min)", "Ra": r"$R_a$ (µm)"}
# Fig 2 main effects
fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.0), sharex="col")
for i, r in enumerate(RESP):
    for j, k in enumerate(FACT):
        ax = axes[i, j]; g = raw.groupby(k)[r]; mu = g.mean(); se = g.std(ddof=1) / np.sqrt(g.count())
        ax.scatter(raw[k], raw[r], s=7, color="0.6", zorder=1)
        ax.errorbar(mu.index, mu.values, yerr=se.values, marker="o", ms=3.5, lw=1, capsize=2, color="#4C72B0", zorder=2)
        ax.set_xticks(LEVELS[k])
        if j == 0: ax.set_ylabel(lab[r])
        if i == 2: ax.set_xlabel(lab[k])
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig2_main_effects.png")); plt.close(fig)

# Fig 3 Spearman heatmap of 20 rankings
fig, ax = plt.subplots(figsize=(5.6, 4.8))
im = ax.imshow(rho.values, vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(m_)); ax.set_yticks(range(m_))
ax.set_xticklabels(rho.columns, rotation=90, fontsize=6); ax.set_yticklabels(rho.columns, fontsize=6)
fig.colorbar(im, ax=ax, fraction=0.046, label="Spearman ρ"); fig.tight_layout()
fig.savefig(os.path.join(FIG, "Fig3_rank_correlation.png")); plt.close(fig)

# Fig 4 rank distribution of each alternative over the 20 combinations
fig, ax = plt.subplots(figsize=(7.2, 3.0))
order = R.median(axis=1).sort_values(kind="stable").index
ax.boxplot([R.loc[a].values for a in order], widths=0.6, flierprops=dict(markersize=2))
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order, rotation=90, fontsize=7)
ax.invert_yaxis(); ax.set_ylabel("Rank across 20 method–weight combinations")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig4_rank_boxplots.png")); plt.close(fig)

# Fig 5 SMAA rank-1 acceptability (mean over methods) per scenario
fig, ax = plt.subplots(figsize=(7.0, 2.8))
g = smdf.groupby(["Scenario", "Alt"]).a1.mean().unstack(0)[list(SCEN)]
g = g.loc[g.mean(axis=1).sort_values(ascending=False).index[:8]]
xx = np.arange(len(g)); wdt = 0.27
for s_i, sname in enumerate(SCEN):
    ax.bar(xx + (s_i - 1) * wdt, g[sname], wdt, label=sname)
ax.set_xticks(xx); ax.set_xticklabels(g.index); ax.set_ylabel("Rank-1 acceptability $a^1$")
ax.legend(frameon=False, fontsize=6.5); fig.tight_layout()
fig.savefig(os.path.join(FIG, "Fig5_smaa_acceptability.png")); plt.close(fig)

# Fig 6 noise sweep
fig, ax = plt.subplots(figsize=(3.6, 2.8))
for a in lead:
    s_ = sweep[sweep.Alt == a]; ax.plot(s_.CV * 100, s_.a1, marker="o", ms=3, label=a)
ax.set_xlabel("Assumed response CV (%)"); ax.set_ylabel("$a^1$ (TOPSIS, random weights)")
ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig6_noise_sweep.png")); plt.close(fig)

# Fig 7 leave-one-alternative-out rank reversal (pairs reversed, of 153)
H_ = rr.pivot_table(index="Combination", columns="Removed", values="pairs_reversed", sort=False)[list(A.Alt)]
fig, ax = plt.subplots(figsize=(7.0, 4.6))
im = ax.imshow(H_.values, cmap="magma_r", aspect="auto")
ax.set_xticks(range(nA)); ax.set_xticklabels(H_.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(H_))); ax.set_yticklabels(H_.index, fontsize=6.5)
ax.set_xlabel("Setting removed"); fig.colorbar(im, ax=ax, label="Pairwise orders reversed (of 153)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig7_rank_reversal_loo.png")); plt.close(fig)

# Fig 1 decision matrix in objective space
fig, ax = plt.subplots(figsize=(3.8, 3.0))
sc = ax.scatter(A.Ra, A.MRR, c=A.TWR, s=30, cmap="plasma", edgecolor="k", lw=0.3)
for _, rr_ in A.iterrows(): ax.annotate(rr_.Alt, (rr_.Ra, rr_.MRR), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
fig.colorbar(sc, label="TWR (mg/min)"); ax.set_xlabel(lab["Ra"]); ax.set_ylabel(lab["MRR"])
fig.tight_layout(); fig.savefig(os.path.join(FIG, "Fig1_objective_space.png")); plt.close(fig)
print("done")
