# %% [markdown]
# # Objective 2 - Sliding-window (walk-forward) price forecasting and volatility forecasting
# Toshit Andola - M.Tech CSE (Data Science), PDPM IIITDM Jabalpur. Guide: Dr. Shivansh Mishra
#
# Part A (price): Naive, ARIMA(5,1,0), LSTM, GRU, ModernTCN, each retrained on a sliding 3-year window
#                 (walk-forward), plus GRU/ModernTCN trained once ("fixed") for comparison.
# Part B (volatility): next-day Garman-Klass volatility with Naive, GARCH(1,1), HAR-RV, LSTM, GRU,
#                 GARCH-LSTM, ModernTCN and the proposed regime-aware GARCH-ModernTCN (RA-GARCH-ModernTCN-SW).
# Test period 2018-2025 includes the COVID crash (2020) and the 2022 rate shock.
#
# Colab:
#   !pip install -q yfinance arch hmmlearn statsmodels scikit-learn scipy pandas numpy torch
#   put this file and ipv_thesis_master_v4.py in the same folder, then
#   !python objective2_sliding_window_volatility.py
# The run is resumable: if Colab disconnects, run the same command again.
# Settings (environment variables, optional):
#   OBJ2_DIR     output folder   (default /content/drive/MyDrive/IPV_Thesis_Results/obj2)
#   OBJ2_STEP    retrain every N trading days (default 60; 20 = finer but ~3x slower)
#   OBJ2_EPOCHS  training epochs per window   (default 20)

# %% STEP 1: imports and configuration
import os, sys, json, time, pickle, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from hmmlearn.hmm import GaussianHMM
from arch import arch_model
from arch.bootstrap import MCS
from scipy import stats
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
import ipv_thesis_master_v4 as M            # reuses RNNModel, ModernTCN, causal_filter, asset_filters

OUT   = os.environ.get("OBJ2_DIR", "/content/drive/MyDrive/IPV_Thesis_Results/obj2")
DATA  = os.path.join(OUT, "data"); os.makedirs(DATA, exist_ok=True)
SYMBOLS = {"SPY": "SPY", "TLT": "TLT", "GLD": "GLD", "NSEI": "^NSEI"}
START, END_EXCL, TEST_START = "2010-01-01", "2026-01-01", "2018-01-01"
WIN    = int(os.environ.get("OBJ2_WIN", 756))       # training window = 3 years of trading days
STEP   = int(os.environ.get("OBJ2_STEP", 60))       # retrain frequency (trading days)
EPOCHS = int(os.environ.get("OBJ2_EPOCHS", 20))
SEED, BATCH, LR = 42, 64, 1e-3
L_PRICE, L_VOL = 60, 22                             # input window lengths (price: Objective-1 median choice; vol: one month)
STRESS = {"COVID crash (19 Feb - 30 Jun 2020)": ("2020-02-19", "2020-06-30"),
          "2022 rate shock (Jan - Dec 2022)":   ("2022-01-01", "2022-12-31")}
torch.set_num_threads(max(1, os.cpu_count() or 1))

CKPT = os.path.join(OUT, "obj2_ckpt.pkl")
CACHE = pickle.load(open(CKPT, "rb")) if os.path.exists(CKPT) else {}
_last_save = [time.time()]
def cached(key, fn):
    if key in CACHE: return CACHE[key]
    CACHE[key] = fn()
    if time.time() - _last_save[0] > 30:              # save at most every 30 s (and at the end)
        pickle.dump(CACHE, open(CKPT, "wb")); _last_save[0] = time.time()
    return CACHE[key]
def save_cache(): pickle.dump(CACHE, open(CKPT, "wb"))

T0 = time.time()
def log(s): print(f"[{time.time()-T0:7.0f}s] {s}", flush=True)

# %% STEP 2: data (daily OHLC, dividend-adjusted) and Garman-Klass volatility
def load_ohlc(name):
    f = os.path.join(DATA, f"{name}_ohlc.csv")
    if not os.path.exists(f):
        import yfinance as yf
        d = yf.download(SYMBOLS[name], start=START, end=END_EXCL, auto_adjust=True, progress=False)
        if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
        d = d[["Open", "High", "Low", "Close"]].dropna(); d.index.name = "date"; d.to_csv(f)
        log(f"  downloaded {name}: {len(d)} rows -> {f}")
    d = pd.read_csv(f, parse_dates=["date"], index_col="date").sort_index()
    d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    d = d[~d.index.duplicated()]
    return d

def garman_klass(d):
    """Daily Garman-Klass volatility in %, plus a data-quality count. Zero-range days are floored."""
    o, h, l, c = (d[k].values.astype(float) for k in ["Open", "High", "Low", "Close"])
    h2, l2 = np.maximum.reduce([h, o, c]), np.minimum.reduce([l, o, c])      # repair H/L that do not bracket O/C
    var = 0.5 * np.log(h2 / l2) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    bad = (var <= 0) | (h2 <= l2)
    floor = np.quantile(var[~bad], 0.01) if (~bad).any() else 1e-8
    var = np.where(bad, floor, var)
    return 100 * np.sqrt(var), int(bad.sum())

# %% STEP 3: helpers - windows, training, HMM regimes, GARCH
def windows(feat, target, L, tr_lo, tr_hi, ev_lo, ev_hi):
    """Row t of X = feat[t-L:t] (information up to day t-1); y = target[t]."""
    W = np.lib.stride_tricks.sliding_window_view(feat, (L, feat.shape[1]))[:, 0]   # W[k] = feat[k:k+L]
    Xtr, ytr = W[tr_lo - L:tr_hi - L].astype(np.float32), target[tr_lo:tr_hi].astype(np.float32)
    Xev = W[ev_lo - L:ev_hi - L].astype(np.float32)
    return Xtr, ytr, Xev

def fit_predict(build, Xtr, ytr, Xev, seed=SEED):
    torch.manual_seed(seed); np.random.seed(seed)
    model = build(); opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=BATCH, shuffle=True, generator=g)
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
    model.eval()
    with torch.no_grad(): return model(torch.tensor(Xev)).numpy()

def hmm_probs(r, lo, s, e):
    """3-state Gaussian HMM fitted on returns r[lo:s] only; causal (filtered) probabilities for days lo..e-1,
    ordered low / medium / high volatility. probs[j] uses returns up to day lo+j."""
    rtr = r[lo + 1:s].reshape(-1, 1)                 # r[t] = return from t-1 to t; r[lo] uses day lo-1
    best, best_ll = None, -np.inf
    for k in range(3):
        try:
            h = GaussianHMM(n_components=3, covariance_type="full", n_iter=300, random_state=42 + k).fit(rtr)
            ll = h.score(rtr)
            if ll > best_ll: best, best_ll = h, ll
        except Exception: pass
    order = np.argsort(best.covars_.reshape(-1))
    p = M.causal_filter(best, r[lo + 1:e].reshape(-1, 1))[:, order]
    return np.vstack([p[:1], p])                     # row 0 (day lo) copies day lo+1 -> shape (e-lo, 3)

def garch_path(r, lo, s, e):
    """GARCH(1,1) fitted on r[lo+1:s]; returns one-step conditional volatility (%) for days lo..e-1,
    where value at day t uses returns up to t-1 only."""
    rr = r[lo + 1:s]
    res = arch_model(rr, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off")
    mu, om, a, b = (res.params[k] for k in ["mu", "omega", "alpha[1]", "beta[1]"])
    sig2 = np.empty(e - lo); sig2[0] = sig2[1] = np.var(rr)
    for j in range(2, e - lo):
        t = lo + j
        sig2[j] = om + a * (r[t - 1] - mu) ** 2 + b * sig2[j - 1]
    return np.sqrt(np.maximum(sig2, 1e-10))

# %% STEP 4: metrics and tests
def nw_lrv(d, L):
    d = d - d.mean(); T = len(d); g = [np.dot(d[k:], d[:T - k]) / T for k in range(L + 1)]
    return g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
def dm_test(loss_a, loss_b):
    """HAC Diebold-Mariano on loss differences a-b; negative stat = A better. Returns (stat, p)."""
    d = loss_a - loss_b; T = len(d); L = int(np.floor(T ** (1 / 3)))
    v = nw_lrv(d, L)
    if v <= 0: return 0.0, 1.0
    st = d.mean() / np.sqrt(v / T) * np.sqrt((T - 1) / T)
    return float(st), float(2 * (1 - stats.t.cdf(abs(st), T - 1)))
def price_metrics(y, p, prev):
    e = y - p; en = y - prev
    return dict(MAPE=float(np.mean(np.abs(e / y)) * 100), sMAPE=float(np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p))) * 100),
                MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                OOS_R2_vs_Naive=float(1 - np.sum(e ** 2) / np.sum(en ** 2)),
                DirAcc=float(np.mean(np.sign(y - prev) == np.sign(p - prev)) * 100))
def qlike_loss(v, f):                                 # v, f: volatility in %; QLIKE on variances
    x = (v ** 2) / (f ** 2); return x - np.log(x) - 1
def vol_metrics(v, f):
    e = v - f
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                QLIKE=float(np.mean(qlike_loss(v, f))), R2=float(1 - np.sum(e ** 2) / np.sum((v - v.mean()) ** 2)))

# %% STEP 5: walk-forward engine for one asset
PRICE_MODELS = ["Naive", "ARIMA(5,1,0)", "LSTM-SW", "GRU-SW", "ModernTCN-SW", "GRU (fixed)", "ModernTCN (fixed)"]
VOL_MODELS = ["Naive", "GARCH(1,1)", "HAR-RV", "LSTM", "GRU", "GARCH-LSTM", "ModernTCN", "RA-GARCH-ModernTCN-SW (Proposed)"]

def run_asset(name):
    d = load_ohlc(name); dates = d.index; n = len(d)
    close = d["Close"].values.astype(float); vol, nbad = garman_klass(d)
    r = np.r_[0.0, 100 * np.diff(np.log(close))]     # r[t] = % return from t-1 to t
    t0 = int(np.searchsorted(dates, pd.Timestamp(TEST_START)))
    assert t0 >= WIN + 1, f"{name}: not enough history before {TEST_START}"
    blocks = [(s, min(s + STEP, n)) for s in range(t0, n, STEP)]
    log(f"== {name}: {n} days {dates[0].date()}..{dates[-1].date()}, test from {dates[t0].date()} "
        f"({n - t0} days, {len(blocks)} retraining windows), zero-range days floored: {nbad}")
    f_, k_ = M.asset_filters(name)
    P = {m: np.full(n, np.nan) for m in PRICE_MODELS}; V = {m: np.full(n, np.nan) for m in VOL_MODELS}
    state = np.full(n, -1)
    lvol = np.log(vol)

    for bi, (s, e) in enumerate(blocks):
        lo = s - WIN
        # ---------- regimes (shared) ----------
        pr = cached((name, "hmm", s), lambda: hmm_probs(r, lo, s, e))
        state[s:e] = pr[s - lo - 1:e - lo - 1].argmax(1)          # regime known at end of day t-1
        # ---------- Part A: price ----------
        P["Naive"][s:e] = close[s - 1:e - 1]
        def arima_job():
            try:
                res = ARIMA(close[lo:s], order=(5, 1, 0)).fit()
                return res.apply(close[lo:e]).get_prediction(start=WIN, end=e - lo - 1, dynamic=False).predicted_mean
            except Exception:
                return close[s - 1:e - 1]
        P["ARIMA(5,1,0)"][s:e] = cached((name, "price", "ARIMA", s), arima_job)
        sc = StandardScaler().fit(close[lo:s].reshape(-1, 1)); z = sc.transform(close.reshape(-1, 1)).ravel()
        Xtr, ytr, Xev = windows(z[:, None], z, L_PRICE, lo + L_PRICE, s, s, e)
        builders = {"LSTM-SW": lambda: M.RNNModel(1, [64, 32], "LSTM"), "GRU-SW": lambda: M.RNNModel(1, [64, 32], "GRU"),
                    "ModernTCN-SW": lambda: M.ModernTCN(1, f_, k_)}
        for m, b in builders.items():
            p = cached((name, "price", m, s), lambda: fit_predict(b, Xtr, ytr, Xev))
            P[m][s:e] = sc.inverse_transform(p.reshape(-1, 1)).ravel()
        # ---------- Part B: volatility ----------
        V["Naive"][s:e] = vol[s - 1:e - 1]
        gv = cached((name, "garch", s), lambda: garch_path(r, lo, s, e))     # index j <-> day lo+j
        # GARCH measures close-to-close volatility; calibrate linearly to the Garman-Klass scale on the training window
        tr = np.arange(lo + 2, s); A = np.c_[np.ones(len(tr)), gv[tr - lo]]
        coef = np.linalg.lstsq(A, vol[tr], rcond=None)[0]
        V["GARCH(1,1)"][s:e] = np.maximum(coef[0] + coef[1] * gv[s - lo:e - lo], 1e-3)
        # HAR-RV on volatility: daily, weekly (5), monthly (22) averages of past volatility
        def har_x(t_idx):
            return np.c_[np.ones(len(t_idx)), vol[t_idx - 1],
                         [vol[t - 5:t].mean() for t in t_idx], [vol[t - 22:t].mean() for t in t_idx]]
        tr = np.arange(lo + 22, s); beta = np.linalg.lstsq(har_x(tr), vol[tr], rcond=None)[0]
        V["HAR-RV"][s:e] = np.maximum(har_x(np.arange(s, e)) @ beta, 1e-3)
        # neural volatility models on log volatility; features scaled on the training window
        rows = np.arange(lo, e)
        F_lv = lvol[rows][:, None]
        F_g = np.log(np.r_[gv[1:], gv[-1]])[:, None]   # row j = GARCH forecast for day j+1, known at end of day j
        F_r = pr
        feats = {"LSTM": F_lv, "GRU": F_lv, "GARCH-LSTM": np.hstack([F_lv, F_g]), "ModernTCN": F_lv,
                 "RA-GARCH-ModernTCN-SW (Proposed)": np.hstack([F_lv, F_g, F_r])}
        vb = {"LSTM": lambda d_: M.RNNModel(d_, [64, 32], "LSTM"), "GRU": lambda d_: M.RNNModel(d_, [64, 32], "GRU"),
              "GARCH-LSTM": lambda d_: M.RNNModel(d_, [64, 32], "LSTM"),
              "ModernTCN": lambda d_: M.ModernTCN(d_, [32, 64, 32], 3),
              "RA-GARCH-ModernTCN-SW (Proposed)": lambda d_: M.ModernTCN(d_, [32, 64, 32], 3)}
        ysc = StandardScaler().fit(lvol[lo + 2:s].reshape(-1, 1)); yz = ysc.transform(lvol[rows].reshape(-1, 1)).ravel()
        for m, F in feats.items():
            fsc = StandardScaler().fit(F[2:s - lo]); Fz = fsc.transform(F)
            Xtr, ytr, Xev = windows(Fz, yz, L_VOL, 2 + L_VOL, s - lo, s - lo, e - lo)
            p = cached((name, "vol", m, s), lambda: fit_predict(lambda: vb[m](Fz.shape[1]), Xtr, ytr, Xev))
            V[m][s:e] = np.exp(ysc.inverse_transform(p.reshape(-1, 1)).ravel())
        if bi % 5 == 0 or bi == len(blocks) - 1:
            log(f"  {name}: window {bi + 1}/{len(blocks)} done (test block starts {dates[s].date()})")
            save_cache()

    # ---------- fixed (train once) price variants, for comparison with Objective 1 ----------
    lo = t0 - WIN
    sc = StandardScaler().fit(close[lo:t0].reshape(-1, 1)); z = sc.transform(close.reshape(-1, 1)).ravel()
    Xtr, ytr, Xev = windows(z[:, None], z, L_PRICE, lo + L_PRICE, t0, t0, n)
    for m, b in {"GRU (fixed)": lambda: M.RNNModel(1, [64, 32], "GRU"), "ModernTCN (fixed)": lambda: M.ModernTCN(1, f_, k_)}.items():
        p = cached((name, "price", m, t0), lambda: fit_predict(b, Xtr, ytr, Xev))
        P[m][t0:] = sc.inverse_transform(p.reshape(-1, 1)).ravel()
    save_cache()
    return dict(dates=dates[t0:], close=close[t0:], prev=close[t0 - 1:n - 1], vol=vol[t0:], state=state[t0:],
                P={m: v[t0:] for m, v in P.items()}, V={m: v[t0:] for m, v in V.items()})

# %% STEP 6: run, evaluate and save
def period_masks(dates):
    m = {"Full test (2018-2025)": np.ones(len(dates), bool)}
    stress_any = np.zeros(len(dates), bool)
    for k, (a, b) in STRESS.items():
        mk = (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b)); m[k] = mk; stress_any |= mk
    m["Calm (outside stress periods)"] = ~stress_any
    return m

def main():
    log(f"Objective 2: WIN={WIN}, STEP={STEP}, EPOCHS={EPOCHS}, output -> {OUT}")
    res = {a: run_asset(a) for a in SYMBOLS}
    pr_rows, pr_dm, vo_rows, vo_dm, per_rows, reg_rows, mcs_rows, store = [], [], [], [], [], [], [], {}
    for a, R in res.items():
        y, prev, v, dates = R["close"], R["prev"], R["vol"], R["dates"]
        store[f"{a}|dates"] = dates.strftime("%Y-%m-%d").values; store[f"{a}|close"] = y; store[f"{a}|vol"] = v
        ape = lambda p: np.abs((y - p) / y) * 100
        for m, p in R["P"].items():
            pr_rows.append(dict(asset=a, model=m, **price_metrics(y, p, prev))); store[f"{a}|price|{m}"] = p
            if m != "Naive":
                st, pv = dm_test(ape(p), ape(R["P"]["Naive"]))
                pr_dm.append(dict(asset=a, model=m, vs="Naive", loss="APE", DM_stat=st, p_value=pv,
                                  result="better" if (st < 0 and pv < 0.05) else ("worse" if (st > 0 and pv < 0.05) else "tie")))
        for m, f in R["V"].items():
            vo_rows.append(dict(asset=a, model=m, **vol_metrics(v, f))); store[f"{a}|vol|{m}"] = f
            if m != "HAR-RV":
                st, pv = dm_test(qlike_loss(v, f), qlike_loss(v, R["V"]["HAR-RV"]))
                vo_dm.append(dict(asset=a, model=m, vs="HAR-RV", loss="QLIKE", DM_stat=st, p_value=pv,
                                  result="better" if (st < 0 and pv < 0.05) else ("worse" if (st > 0 and pv < 0.05) else "tie")))
        losses = pd.DataFrame({m: qlike_loss(v, f) for m, f in R["V"].items()})
        try:
            mc = MCS(losses, size=0.10, block_size=10, method="R", reps=1000, seed=0); mc.compute()
            inc = set(mc.included)
        except Exception as ex:
            log(f"  MCS failed for {a}: {ex}"); inc = set()
        for m in R["V"]: mcs_rows.append(dict(asset=a, model=m, in_MCS_90=m in inc))
        for pname, mk in period_masks(dates).items():
            if mk.sum() < 20: continue
            for m, p in R["P"].items():
                per_rows.append(dict(asset=a, part="price", period=pname, days=int(mk.sum()), model=m, MAPE=float(ape(p)[mk].mean())))
            for m, f in R["V"].items():
                per_rows.append(dict(asset=a, part="volatility", period=pname, days=int(mk.sum()), model=m, QLIKE=float(qlike_loss(v, f)[mk].mean())))
        for k, lab in enumerate(["Low", "Medium", "High"]):
            mk = R["state"] == k
            row = dict(asset=a, regime=lab, days=int(mk.sum()))
            if mk.sum() >= 20:
                for m, p in R["P"].items(): row[f"price MAPE | {m}"] = float(ape(p)[mk].mean())
                for m, f in R["V"].items(): row[f"vol QLIKE | {m}"] = float(qlike_loss(v, f)[mk].mean())
            reg_rows.append(row)

    W = lambda df, f: df.to_csv(os.path.join(OUT, f), index=False)
    prd, vod = pd.DataFrame(pr_rows), pd.DataFrame(vo_rows)
    W(prd, "obj2_price_results.csv"); W(pd.DataFrame(pr_dm), "obj2_price_dm_vs_naive.csv")
    W(vod, "obj2_vol_results.csv"); W(pd.DataFrame(vo_dm), "obj2_vol_dm_vs_har.csv")
    W(pd.DataFrame(mcs_rows), "obj2_vol_mcs.csv"); W(pd.DataFrame(per_rows), "obj2_by_period.csv"); W(pd.DataFrame(reg_rows), "obj2_by_regime.csv")
    np.savez(os.path.join(OUT, "obj2_predictions.npz"), **store)
    # summary tables in the seminar format (average over the four assets)
    dm_p = pd.DataFrame(pr_dm); dm_v = pd.DataFrame(vo_dm); mcs = pd.DataFrame(mcs_rows)
    ps = prd.groupby("model", sort=False)[["MAPE", "sMAPE", "R2", "OOS_R2_vs_Naive", "DirAcc"]].mean()
    ps["DM vs Naive (better/tie/worse)"] = [("-" if m == "Naive" else
        "/".join(str(int((dm_p[(dm_p.model == m)].result == k).sum())) for k in ["better", "tie", "worse"])) for m in ps.index]
    vs = vod.groupby("model", sort=False)[["RMSE", "MAE", "QLIKE", "R2"]].mean()
    vs["DM vs HAR-RV (better/tie/worse)"] = [("-" if m == "HAR-RV" else
        "/".join(str(int((dm_v[(dm_v.model == m)].result == k).sum())) for k in ["better", "tie", "worse"])) for m in vs.index]
    vs["assets in 90% MCS"] = [int(mcs[mcs.model == m].in_MCS_90.sum()) for m in vs.index]
    ps.round(4).to_csv(os.path.join(OUT, "obj2_price_summary.csv")); vs.round(4).to_csv(os.path.join(OUT, "obj2_vol_summary.csv"))
    print("\n=== PRICE (walk-forward, average of 4 assets) ===\n" + ps.round(3).to_string())
    print("\n=== VOLATILITY (average of 4 assets) ===\n" + vs.round(4).to_string())
    log("Objective 2 finished. Files written to " + OUT)

if __name__ == "__main__":
    main()
