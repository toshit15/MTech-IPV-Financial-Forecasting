# Robustness checks for the IPV thesis (run AFTER ipv_thesis_master_v4.py)
# Inputs : predictions_seed42_v4.npz (written by the main script) and the four price CSVs
# Outputs: dm_tests_v4.csv (autocorrelation-robust paired tests), regime_wise_mape_v4.csv (error by previous-day HMM regime)
# Colab: !python robustness_analysis_v4.py   (set IPV_DATA_DIR and IPV_OUT_DIR as for the main script)
import os, numpy as np, pandas as pd
from scipy import stats
import ipv_thesis_master_v4 as m            # reuses load_prices() and regime_features()

OUT = m.OUT_DIR
z = np.load(os.path.join(OUT, "predictions_seed42_v4.npz"))
A = m.TICKERS
rng = np.random.RandomState(0)               # bootstrap seed

def nw_lrv(d, L):                            # Newey-West (Bartlett) long-run variance
    d = d - d.mean(); T = len(d); g = [np.dot(d[k:], d[:T - k]) / T for k in range(L + 1)]
    return g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))

def circular_block_bootstrap_ci(d, B=5000, blk=10):   # 5,000 replications, block length 10 days
    T = len(d); nb = int(np.ceil(T / blk)); out = np.empty(B)
    for b in range(B):
        st = rng.randint(0, T, nb); idx = (st[:, None] + np.arange(blk)[None, :]).ravel()[:T] % T
        out[b] = d[idx].mean()
    return np.percentile(out, [2.5, 97.5])

rows = []
for a in A:
    y = z[f"{a}|actual"]; ape = lambda k: np.abs((y - z[f"{a}|{k}"]) / y) * 100
    T = len(y); L = int(np.floor(T ** (1 / 3)))                 # HAC lag = floor(T^(1/3))
    for p, q in [("ModernTCN", "Naive"), ("GRU", "Naive"), ("ModernTCN", "GRU"), ("TFT+HMM", "TFT (no regime)")]:
        d = ape(p) - ape(q)
        dm = d.mean() / np.sqrt(nw_lrv(d, L) / T) * np.sqrt((T - 1) / T)   # small-sample scaling
        pv = 2 * (1 - stats.t.cdf(abs(dm), T - 1)); lo, hi = circular_block_bootstrap_ci(d)
        rows.append(dict(asset=a, A=p, B=q, meanAPE_A=ape(p).mean(), meanAPE_B=ape(q).mean(), mean_diff=d.mean(),
                         DM_stat=dm, p_HAC=pv, boot_CI_lo=lo, boot_CI_hi=hi, share_days_A_better=(d < 0).mean() * 100))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "dm_tests_v4.csv"), index=False)

reg = []
for a in A:
    prices, _ = m.load_prices(a); n = len(prices); ts = int(n * m.TRAIN_RATIO)
    _, info = m.regime_features(prices, ts, a); st = info["state"]
    ante = st[ts - 2:n - 2]                                      # state of the PREVIOUS day (known when forecasting)
    y = z[f"{a}|actual"]
    for k, lab in [(0, "Low"), (1, "Medium"), (2, "High")]:
        mask = ante == k; row = dict(asset=a, regime=lab, days=int(mask.sum()))
        if mask.sum() >= 15:                                      # omit regimes with fewer than 15 test days
            for mod in ["Naive", "ModernTCN", "GRU", "TFT (no regime)", "TFT+HMM"]:
                row[mod] = float(np.mean(np.abs((y[mask] - z[f"{a}|{mod}"][mask]) / y[mask])) * 100)
        reg.append(row)
pd.DataFrame(reg).to_csv(os.path.join(OUT, "regime_wise_mape_v4.csv"), index=False)
print("done")
