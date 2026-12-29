"""
FIN7030 — AI & Trading
Data: DJ30.csv (25 DJ30 stocks, 2015-2023, module dataset)
Author: Ajay Mohan
StudtendID: 40495807
EmailID: amohan05@qub.ac.uk
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance   import squareform
from scipy.stats              import norm
from sklearn.metrics          import silhouette_score
from sklearn.linear_model     import Ridge
from sklearn.ensemble         import RandomForestRegressor
from sklearn.preprocessing    import StandardScaler

DATA_FILE    = "/Users/Ajay/Library/CloudStorage/OneDrive-Queen'sUniversityBelfast/Term2/FIN7030-AI & Trading/Assignment/DJ30.csv"
OUTDIR       = "/Users/Ajay/Library/CloudStorage/OneDrive-Queen'sUniversityBelfast/Term2/FIN7030-AI & Trading/Assignment/"
TRAIN_WINDOW = 504
STEP_DAYS    = 21
HOLD_DAYS    = 21
LONG_FRAC    = 0.20
SHORT_FRAC   = 0.20
K_MIN, K_MAX = 2, 10
RF_TREES     = 200
RF_DEPTH     = 4
SEED         = 42

# ═══════════════════════════════════════════════════════════════
# STEP 2 — LOAD & EXPLORE DATA
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 2 — Load & Explore Data")
print("="*60)

df = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
asset_cols = [c for c in df.columns if c != "SPX"]
prices  = df[asset_cols]
spx     = df["SPX"]

ret     = prices.pct_change().dropna()
ret_mkt = spx.pct_change().reindex(ret.index).fillna(0)
dates   = ret.index

R         = ret.values
R_mkt_arr = ret_mkt.values.flatten()
T, N      = R.shape

print(f"  Stocks : {N}  ({', '.join(asset_cols[:5])} ... KO included: {'KO' in asset_cols})")
print(f"  Rows   : {T} trading days")
print(f"  Period : {dates[0].date()} → {dates[-1].date()}")
print(f"  Missing: {ret.isna().sum().sum()} values")

# ── Summary stats ──────────────────────────────────────────────
ann_ret = ret.mean() * 252 * 100
ann_vol = ret.std(ddof=1) * np.sqrt(252) * 100
sharpe  = ann_ret / ann_vol
stats_df = pd.DataFrame({"Ann Return (%)": ann_ret.round(2),
                          "Ann Vol (%)":    ann_vol.round(2),
                          "Sharpe":         sharpe.round(3)})
print(f"\n  Top 5 by Sharpe:\n{stats_df.nlargest(5,'Sharpe').to_string()}")
print(f"  KO stats:\n{stats_df.loc[['KO']].to_string()}")

# Figure 1 — cumulative returns of all stocks
fig, ax = plt.subplots(figsize=(12, 5))
for col in asset_cols:
    cum = (1 + ret[col]).cumprod()
    color = "#E24B4A" if col == "KO" else "lightgray"
    lw    = 2.5 if col == "KO" else 0.6
    zord  = 5   if col == "KO" else 1
    ax.plot(dates, cum, color=color, lw=lw, zorder=zord,
            label="KO (Coca-Cola)" if col == "KO" else None)
spx_cum = (1 + ret_mkt).cumprod()
ax.plot(dates, spx_cum, color="#185FA5", lw=2, linestyle="--", label="SPX Index", zorder=4)
ax.set_title("DJ30 Cumulative Returns (2015–2023) — KO highlighted", fontsize=12)
ax.set_xlabel("Date"); ax.set_ylabel("Growth of $1")
ax.legend(); plt.tight_layout()
plt.savefig(f"{OUTDIR}fig01_cumulative_all.png", dpi=150); plt.close()
print("\n  → fig01_cumulative_all.png")

# ═══════════════════════════════════════════════════════════════
# STEP 3 — DENOISE CORRELATION MATRIX
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 3 — Denoise Correlation Matrix (Marchenko-Pastur)")
print("="*60)

def cov2corr(cov):
    std = np.sqrt(np.diag(cov)); std[std==0] = 1e-10
    return np.clip(cov / np.outer(std,std), -1, 1), std

def getPCA(M):
    w, V = np.linalg.eigh(M); idx = w.argsort()[::-1]
    return w[idx], V[:,idx]

def denoise_mp(C, T_obs):
    N2 = C.shape[0]; q = T_obs / float(N2)
    if q <= 1: return C
    lp = (1 + np.sqrt(1/q))**2
    w, V = getPCA(C)
    mask = w <= lp
    if mask.all() or (~mask).all(): return C
    wd = w.copy(); wd[mask] = w[mask].mean()
    Cd = (V * wd) @ V.T
    Cd = 0.5*(Cd+Cd.T)
    d = np.sqrt(np.maximum(np.diag(Cd), 1e-12))
    Cd = np.clip(Cd / np.outer(d,d), -1, 1)
    np.fill_diagonal(Cd, 1.0)
    return Cd

Rd       = R - R.mean(axis=0)
Sigma    = (Rd.T @ Rd) / (T-1)
Corr_raw, std_v = cov2corr(Sigma)
Corr_den = denoise_mp(Corr_raw, T)

q_r      = T / N
lp       = (1 + np.sqrt(1/q_r))**2
evals, _ = getPCA(Corr_raw)
n_sig    = int((evals > lp).sum())

print(f"  q = T/N = {q_r:.1f}  |  λ+ = {lp:.3f}")
print(f"  Signal eigenvalues : {n_sig} / {N}")
print(f"  Noise  eigenvalues : {N - n_sig} / {N}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(evals, "o", ms=5, color="#185FA5", label="Raw eigenvalues")
axes[0].axhline(lp, color="#E24B4A", lw=1.8, linestyle="--", label=f"MP bound λ+ = {lp:.2f}")
axes[0].set_title("Eigenvalue Spectrum — DJ30 Correlation Matrix")
axes[0].set_xlabel("Index (sorted desc)"); axes[0].set_ylabel("Eigenvalue")
axes[0].legend()

im = axes[1].imshow(Corr_den, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
axes[1].set_title("Denoised Correlation Matrix")
axes[1].set_xticks(range(N)); axes[1].set_xticklabels(asset_cols, rotation=90, fontsize=7)
axes[1].set_yticks(range(N)); axes[1].set_yticklabels(asset_cols, fontsize=7)
plt.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.savefig(f"{OUTDIR}fig02_denoising.png", dpi=150); plt.close()
print("  → fig02_denoising.png")

# ═══════════════════════════════════════════════════════════════
# STEP 4 — DISTANCE METRICS
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 4 — Distance Metrics (López de Prado)")
print("="*60)

def corr_to_dist(C):
    C = np.clip(C, -1, 1)
    D = np.sqrt(np.maximum((1-C)/2, 0))
    np.fill_diagonal(D, 0)
    return 0.5*(D+D.T)

Dist = corr_to_dist(Corr_den)
print(f"  Distance matrix: {Dist.shape}  range [{Dist.min():.3f}, {Dist.max():.3f}]")
print(f"  Formula: d_ij = sqrt((1 - ρ_ij) / 2)  — López de Prado (2020)")

# Top 5 most similar pairs to KO
ko_i = asset_cols.index("KO")
ko_dists = pd.Series(Dist[ko_i], index=asset_cols).drop("KO").sort_values()
print(f"\n  Stocks most similar to KO (smallest distance):")
for tkr, d in ko_dists.head(5).items():
    print(f"    {tkr}: d = {d:.4f}  (corr ≈ {1 - 2*d**2:.3f})")

# ═══════════════════════════════════════════════════════════════
# STEP 5 — CLUSTERING
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 5 — Hierarchical Clustering (Silhouette ONC)")
print("="*60)

def best_k_sil(dist, Z, kmin=2, kmax=10):
    sil = {}
    for k in range(kmin, kmax+1):
        lb = fcluster(Z, t=k, criterion="maxclust")
        if len(np.unique(lb)) < 2: continue
        sil[k] = silhouette_score(dist, lb, metric="precomputed")
    s = pd.Series(sil)
    return int(s.idxmax()), s

d_cond  = squareform(Dist, checks=False)
Z_link  = linkage(d_cond, method="average")
best_k, sil_s = best_k_sil(Dist, Z_link, K_MIN, K_MAX)
labels  = fcluster(Z_link, t=best_k, criterion="maxclust")
clust_s = pd.Series(labels, index=asset_cols, name="cluster")

print(f"  Optimal K = {best_k}  (silhouette = {sil_s[best_k]:.4f})")
print(f"\n  Cluster membership:")
for k in sorted(clust_s.unique()):
    members = clust_s[clust_s==k].index.tolist()
    ko_flag = " ← KO here" if "KO" in members else ""
    print(f"    Cluster {k} ({len(members)} stocks): {', '.join(members)}{ko_flag}")

ko_cluster = clust_s["KO"]
peers = [t for t in clust_s[clust_s==ko_cluster].index if t != "KO"]
print(f"\n  KO peers in Cluster {ko_cluster}: {peers}")

# Figures
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sil_s.plot(ax=axes[0], marker="o", color="#185FA5")
axes[0].axvline(best_k, color="#E24B4A", lw=1.8, linestyle="--", label=f"Best K={best_k}")
axes[0].set_title("Silhouette Score vs K"); axes[0].set_xlabel("K")
axes[0].set_ylabel("Silhouette"); axes[0].legend()

dendrogram(Z_link, labels=asset_cols, ax=axes[1], leaf_rotation=90,
           leaf_font_size=8, color_threshold=0.7*max(Z_link[:,2]))
axes[1].set_title(f"Hierarchical Dendrogram (K={best_k})")
axes[1].set_ylabel("Distance")
plt.tight_layout()
plt.savefig(f"{OUTDIR}fig03_clustering.png", dpi=150, bbox_inches="tight"); plt.close()
print("  → fig03_clustering.png")

# Reordered correlation heatmap
order     = np.argsort(labels)
C_reord   = Corr_den[np.ix_(order, order)]
tord      = [asset_cols[i] for i in order]
fig, ax   = plt.subplots(figsize=(8, 7))
im = ax.imshow(C_reord, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_title(f"Denoised Correlation — Reordered by {best_k} Clusters")
ax.set_xticks(range(N)); ax.set_xticklabels(tord, rotation=90, fontsize=7)
ax.set_yticks(range(N)); ax.set_yticklabels(tord, fontsize=7)
plt.colorbar(im, ax=ax); plt.tight_layout()
plt.savefig(f"{OUTDIR}fig04_corr_reordered.png", dpi=150, bbox_inches="tight"); plt.close()
print("  → fig04_corr_reordered.png")

# ═══════════════════════════════════════════════════════════════
# STEP 6 — WALK-FORWARD BACKTEST
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 6 — Walk-Forward: Linear vs Random Forest")
print("="*60)

def compute_betas(Rw, mkt):
    mc = mkt - mkt.mean(); mv = float(mc@mc)
    if mv < 1e-12: return np.zeros(Rw.shape[1])
    return (Rw - Rw.mean(axis=0)).T @ mc / mv

def build_features(Rw, mkt):
    T2, N2 = Rw.shape
    f1 = Rw[-min(21,T2):].mean(axis=0)
    f2 = Rw[-min(252,T2):-min(21,T2)].mean(axis=0) if T2>=42 else np.zeros(N2)
    f3 = Rw[-min(63,T2):].std(axis=0, ddof=1)
    f4 = -Rw[-min(5,T2):].mean(axis=0)
    f5 = compute_betas(Rw, mkt)
    return np.column_stack([f1,f2,f3,f4,f5])

def ls_ret(pred, actual, lf, sf):
    nl = max(1,int(len(pred)*lf)); ns = max(1,int(len(pred)*sf))
    rk = np.argsort(pred)
    return float(actual[rk[-nl:]].mean() - actual[rk[:ns]].mean())

ret_lin, ret_rf = [], []
oos_dates_list  = []
r2_lin, r2_rf   = [], []
fi_list         = []

t0 = TRAIN_WINDOW
print(f"  Training: {TRAIN_WINDOW}d rolling | Step: {STEP_DAYS}d | Hold: {HOLD_DAYS}d")
n_periods = 0

while t0 + HOLD_DAYS <= T:
    ts      = max(0, t0-TRAIN_WINDOW)
    Rtr     = R[ts:t0];      mtr = R_mkt_arr[ts:t0]
    Rte     = R[t0:t0+HOLD_DAYS]
    y_act   = Rte.mean(axis=0)
    Xtr     = build_features(Rtr, mtr)
    ytr     = Rtr[-HOLD_DAYS:].mean(axis=0)
    Xpred   = build_features(R[ts:t0], R_mkt_arr[ts:t0])
    sc      = StandardScaler()
    Xt      = sc.fit_transform(Xtr)
    Xp      = sc.transform(Xpred)

    lin     = Ridge(alpha=1.0).fit(Xt, ytr)
    rf      = RandomForestRegressor(n_estimators=RF_TREES, max_depth=RF_DEPTH,
                                     random_state=SEED, n_jobs=-1).fit(Xt, ytr)
    yl, yr  = lin.predict(Xp), rf.predict(Xp)

    ret_lin.append(ls_ret(yl, y_act, LONG_FRAC, SHORT_FRAC))
    ret_rf.append( ls_ret(yr, y_act, LONG_FRAC, SHORT_FRAC))
    oos_dates_list.append(dates[t0+HOLD_DAYS-1])
    fi_list.append(rf.feature_importances_)

    ss = np.sum((y_act-y_act.mean())**2)
    r2_lin.append(1-np.sum((y_act-yl)**2)/ss if ss>0 else np.nan)
    r2_rf.append( 1-np.sum((y_act-yr)**2)/ss if ss>0 else np.nan)

    t0 += STEP_DAYS; n_periods += 1

rl = np.array(ret_lin); rr = np.array(ret_rf)
oos_d = pd.DatetimeIndex(oos_dates_list)
print(f"  Walk-forward complete | Periods: {n_periods}")

# ═══════════════════════════════════════════════════════════════
# STEP 7 — EVALUATION
# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 7 — Performance Evaluation")
print("="*60)

def ann_stats(r, freq=12):
    r = r[~np.isnan(r)]; mu=r.mean()*freq; sg=r.std(ddof=1)*np.sqrt(freq)
    return {"ann_mean":mu,"ann_vol":sg,"sharpe":mu/sg if sg>0 else np.nan}

def mdd(r):
    c=np.cumprod(1+r); p=np.maximum.accumulate(c)
    return float(((c-p)/p).min())

def hit(r): return float((r>0).mean())

def psr(r, freq=12):
    r=r[~np.isnan(r)]; n=len(r)
    if n<4: return {"PSR":np.nan,"DSR":np.nan}
    sp=r.mean()/(r.std(ddof=1)+1e-12)
    sk=float(pd.Series(r).skew()); ku=float(pd.Series(r).kurt()+3)
    den=np.sqrt(max(1-sk*sp+(ku-1)/4*sp**2,1e-10))
    z=( sp-0)*np.sqrt(n-1)/den
    psr_v=float(norm.cdf(z))
    e=((1-0.5772)/np.sqrt(2)+0.5772/np.sqrt(2)*(np.log(1)+0.5*np.log(np.log(2))))/np.sqrt(n)
    dsr_v=float(norm.cdf((sp-e)*np.sqrt(n-1)/den))
    return {"SR_ann":sp*np.sqrt(freq),"PSR":psr_v,"DSR":dsr_v}

rows = []
for name, r, r2list in [("Linear (Ridge)", rl, r2_lin),
                         ("Random Forest",  rr, r2_rf)]:
    s=ann_stats(r); p=psr(r)
    rows.append({"Model":name,
                 "Ann Return (%)":round(s["ann_mean"]*100,2),
                 "Ann Vol (%)":   round(s["ann_vol"]*100,2),
                 "Sharpe":        round(s["sharpe"],3),
                 "Max Drawdown":  round(mdd(r),3),
                 "Hit Rate":      round(hit(r),3),
                 "OOS R²":        round(float(np.nanmean(r2list)),4),
                 "PSR(SR*=0)":    round(p["PSR"],3),
                 "DSR":           round(p["DSR"],3)})

res = pd.DataFrame(rows).set_index("Model")
print("\n=== Out-of-Sample Performance ===")
print(res.to_string())
res.to_csv(f"{OUTDIR}results_summary.csv")

# ── Excel export ────────────────────────────────────────────────
xlsx_path = f"{OUTDIR}results_summary.xlsx"
with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
    # Sheet 1 — performance summary
    res.to_excel(writer, sheet_name="Performance Summary")

    # Sheet 2 — per-period returns
    oos_ret_df = pd.DataFrame({
        "Date":          oos_dates_list,
        "Linear (Ridge)": ret_lin,
        "Random Forest":  ret_rf,
    })
    oos_ret_df.to_excel(writer, sheet_name="Period Returns", index=False)

    # Sheet 3 — OOS R²
    r2_df = pd.DataFrame({
        "Date":           oos_dates_list,
        "Linear OOS R²":  r2_lin,
        "RF OOS R²":      r2_rf,
    })
    r2_df.to_excel(writer, sheet_name="OOS R2", index=False)

    # Sheet 4 — feature importance
    feat_names = ["1m Mom", "12-1m Mom", "Volatility", "Reversal", "Beta"]
    fi_df = pd.DataFrame(fi_list, columns=feat_names,
                         index=pd.Index(oos_dates_list, name="Date"))
    fi_df.loc["Mean"] = fi_df.mean()
    fi_df.to_excel(writer, sheet_name="Feature Importance")

    # Sheet 5 — cluster membership
    clust_df = clust_s.reset_index()
    clust_df.columns = ["Ticker", "Cluster"]
    clust_df.to_excel(writer, sheet_name="Clusters", index=False)

print(f"  → results_summary.xlsx  (5 sheets)")

# ── PDF export ──────────────────────────────────────────────────
from matplotlib.backends.backend_pdf import PdfPages

pdf_path = f"{OUTDIR}results_summary.pdf"
with PdfPages(pdf_path) as pdf:
    # Page 1 — Performance summary table
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.axis("off")
    tbl = ax.table(
        cellText=res.round(4).values,
        rowLabels=res.index.tolist(),
        colLabels=res.columns.tolist(),
        cellLoc="center", loc="center"
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    tbl.auto_set_column_width(col=list(range(len(res.columns))))
    ax.set_title("Out-of-Sample Performance Summary", fontsize=13, pad=20, fontweight="bold")
    plt.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # Page 2 — Cumulative returns
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(oos_d, np.cumprod(1+rl), lw=2, label="Linear (Ridge)", color="#185FA5")
    ax.plot(oos_d, np.cumprod(1+rr), lw=2, label="Random Forest",  color="#E24B4A")
    ax.axhline(1, color="black", lw=0.8, linestyle="--")
    ax.set_title("OOS Cumulative Returns — Long-Short DJ30"); ax.legend()
    ax.set_xlabel("Date"); ax.set_ylabel("Growth of $1")
    plt.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # Page 3 — Feature importance
    feat_names_pdf = ["1m Mom", "12-1m Mom", "Volatility", "Reversal", "Beta"]
    avg_fi_pdf = np.array(fi_list).mean(axis=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(feat_names_pdf, avg_fi_pdf, color="#185FA5", edgecolor="black", alpha=0.85)
    for b, v in zip(bars, avg_fi_pdf):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_title("RF Average Feature Importance (OOS periods)"); ax.set_ylabel("Importance")
    plt.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close()

    # Page 4 — Cluster membership table
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.axis("off")
    clust_tbl_data = [[t, int(c)] for t, c in clust_s.items()]
    tbl2 = ax.table(cellText=clust_tbl_data, colLabels=["Ticker", "Cluster"],
                    cellLoc="center", loc="center")
    tbl2.auto_set_font_size(False); tbl2.set_fontsize(9)
    tbl2.auto_set_column_width([0, 1])
    ax.set_title(f"Cluster Membership (K={best_k})", fontsize=12, pad=20, fontweight="bold")
    plt.tight_layout(); pdf.savefig(fig, bbox_inches="tight"); plt.close()

print(f"  → results_summary.pdf   (4 pages)")

# ═══════════════════════════════════════════════════════════════
# FIGURES 5-9
# ═══════════════════════════════════════════════════════════════
# Fig 5 — Cumulative returns
cum_l = np.cumprod(1+rl); cum_r = np.cumprod(1+rr)
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(oos_d, cum_l, lw=2, label="Linear (Ridge)", color="#185FA5")
ax.plot(oos_d, cum_r, lw=2, label="Random Forest",  color="#E24B4A")
ax.axhline(1, color="black", lw=0.8, linestyle="--")
ax.set_title("OOS Cumulative Returns — Long-Short DJ30 (2015–2023)")
ax.set_xlabel("Date"); ax.set_ylabel("Growth of $1"); ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTDIR}fig05_cumulative_ls.png", dpi=150); plt.close()
print("\n  → fig05_cumulative_ls.png")

# Fig 6 — Rolling Sharpe
def roll_sr(r, w=12):
    out=[]
    for i in range(w, len(r)+1):
        c=r[i-w:i]; mu=c.mean()*12; sg=c.std(ddof=1)*np.sqrt(12)
        out.append(mu/sg if sg>0 else np.nan)
    return np.array(out)

rs_l = roll_sr(rl,12); rs_r = roll_sr(rr,12)
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(oos_d[11:], rs_l, lw=1.8, label="Linear (Ridge)", color="#185FA5")
ax.plot(oos_d[11:], rs_r, lw=1.8, label="Random Forest",  color="#E24B4A")
ax.axhline(0, color="black", lw=0.8, linestyle="--")
ax.set_title("Rolling 12-Month Sharpe Ratio — DJ30 Long-Short")
ax.set_xlabel("Date"); ax.set_ylabel("Sharpe"); ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTDIR}fig06_rolling_sharpe.png", dpi=150); plt.close()
print("  → fig06_rolling_sharpe.png")

# Fig 7 — OOS R²
fig, ax = plt.subplots(figsize=(12, 3))
x = np.arange(len(r2_lin))
ax.bar(x-0.2, r2_lin, width=0.4, alpha=0.7, label="Linear R²",  color="#185FA5")
ax.bar(x+0.2, r2_rf,  width=0.4, alpha=0.7, label="RF R²",      color="#E24B4A")
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Cross-Sectional OOS R² per Walk-Forward Period")
ax.set_xlabel("Period"); ax.set_ylabel("OOS R²"); ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTDIR}fig07_oos_r2.png", dpi=150); plt.close()
print("  → fig07_oos_r2.png")

# Fig 8 — Feature importance
feat_names = ["1m Mom","12-1m Mom","Volatility","Reversal","Beta"]
avg_fi = np.array(fi_list).mean(axis=0)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(feat_names, avg_fi, color="#185FA5", edgecolor="black", alpha=0.85)
ax.set_title("RF Average Feature Importance (OOS periods)")
ax.set_ylabel("Importance")
for b, v in zip(bars, avg_fi):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003,
            f"{v:.3f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTDIR}fig08_feature_importance.png", dpi=150); plt.close()
print("  → fig08_feature_importance.png")

# Fig 9 — Returns by cluster
oos_start = TRAIN_WINDOW
R_oos = R[oos_start:]
n_mo  = R_oos.shape[0] // HOLD_DAYS
cperf = {}
for k in sorted(clust_s.unique()):
    idx = [i for i,t in enumerate(asset_cols) if clust_s[t]==k]
    mo  = [R_oos[i*HOLD_DAYS:(i+1)*HOLD_DAYS,:][:,idx].mean() for i in range(n_mo)]
    cperf[k] = np.mean(mo) * 252 * 100

lbl = [f"C{k}\n({', '.join(clust_s[clust_s==k].index[:3])}{'...' if len(clust_s[clust_s==k])>3 else ''})"
       for k in sorted(clust_s.unique())]
fig, ax = plt.subplots(figsize=(9, 4))
colors_c = ["#1D9E75" if v>0 else "#E24B4A" for v in cperf.values()]
ax.bar(range(best_k), list(cperf.values()), color=colors_c, edgecolor="black", alpha=0.85)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(range(best_k)); ax.set_xticklabels(lbl, fontsize=8)
ax.set_ylabel("Ann. Mean Return (%)"); ax.set_title(f"Avg OOS Return by Cluster (K={best_k})")
plt.tight_layout()
plt.savefig(f"{OUTDIR}fig09_cluster_returns.png", dpi=150, bbox_inches="tight"); plt.close()
print("  → fig09_cluster_returns.png")

# ═══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"""
Dataset    : {N} DJ30 stocks | 2015-01-02 → 2023-12-29 | {T} days
Denoising  : {n_sig}/{N} signal eigenvalues (λ+ = {lp:.2f})
Clusters   : K = {best_k} | KO in Cluster {ko_cluster} with {peers}
Periods    : {n_periods} walk-forward windows

{res.to_string()}

Key Discussion Points:
  • OOS R² mean Linear={np.nanmean(r2_lin):.4f} | RF={np.nanmean(r2_rf):.4f}
  • Does RF beat Linear on Sharpe? {res.loc['Random Forest','Sharpe'] > res.loc['Linear (Ridge)','Sharpe']}
  • RF PSR={res.loc['Random Forest','PSR(SR*=0)']:.3f} | Linear PSR={res.loc['Linear (Ridge)','PSR(SR*=0)']:.3f}
  • Saved: results_summary.csv + 9 figures
""")
