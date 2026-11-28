# %% [markdown]
# # IPV Thesis - Master Code v4 (corrected)
# Toshit Andola - M.Tech CSE (Data Science), PDPM IIITDM Jabalpur
#
# What changed compared with v3 (and why):
# 1. ARIMA(5,1,0) is fitted on TRAINING data only and evaluated with one-step-ahead forecasts
#    (v3 fitted on all data and forecast beyond the sample end -> invalid).
# 2. A naive "tomorrow = today" baseline is added.
# 3. All models predict exactly the same test days (test windows may use the tail of the training period).
# 4. HMM is fitted on training returns only; regimes for every day are obtained by CAUSAL filtering
#    (v3 silently fell back to RANDOM regimes). States are ordered by variance: low / medium / high volatility.
# 5. TFT-style model now really has LSTM encoder + 4-head attention + gating; a no-regime ablation is added.
# 6. ModernTCN uses depthwise convolution + LayerNorm + inverted-bottleneck (as described in the thesis).
# 7. Hyper-parameters (sequence length, hidden units) are chosen on a validation split inside the training period.
# 8. Three seeds (42, 123, 777); mean and std reported.
# 9. SHAP lag index fixed: lag 1 = most recent day (v3 had it reversed). 30 test windows, 50 background windows.
# 10. Directional accuracy follows thesis Eq. 3.8 (prediction direction relative to previous actual price).

# %% STEP 0: install (Colab)
# !pip install -q yfinance statsmodels scikit-learn scipy pandas numpy torch hmmlearn shap

# %% STEP 1: imports and configuration
import os, json, time, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy import stats
warnings.filterwarnings("ignore")

DATA_DIR = os.environ.get("IPV_DATA_DIR", "/content/drive/MyDrive/IPV_Thesis_Results/raw_data")
OUT_DIR  = os.environ.get("IPV_OUT_DIR",  "/content/drive/MyDrive/IPV_Thesis_Results/v4")
os.makedirs(OUT_DIR, exist_ok=True)

TICKERS    = ["SPY", "TLT", "GLD", "NSEI"]          # NSEI file = ^NSEI
TRAIN_RATIO= 0.8
SEQ_LENS   = [30, 60, 90]
HIDDEN_GRID= [[64, 32], [128, 64]]
SEEDS      = [42, 123, 777]
EPOCHS     = int(os.environ.get("IPV_EPOCHS", 30))
BATCH      = 64
LR         = 1e-3
DROPOUT    = 0.2
VAL_FRAC   = 0.15                                   # last 15% of training period used for model selection
torch.set_num_threads(max(1, os.cpu_count() or 1))

# --- checkpointing: every training result is cached on disk, so a run can be stopped and resumed -----------
import pickle, sys
CKPT = os.path.join(OUT_DIR, "ckpt.pkl")
CACHE = pickle.load(open(CKPT, "rb")) if os.path.exists(CKPT) else {}
DEADLINE = time.time() + float(os.environ.get("IPV_MAX_SECONDS", 1e12))   # soft time limit per invocation (Colab: leave unset)
def cached(key, fn):
    if key in CACHE: return CACHE[key]
    if time.time() > DEADLINE:
        print("PAUSED (time limit) - run again to resume", flush=True); sys.exit(3)
    CACHE[key] = fn(); pickle.dump(CACHE, open(CKPT, "wb")); return CACHE[key]

# %% STEP 2: data and windows
def load_prices(t):
    df = pd.read_csv(os.path.join(DATA_DIR, f"{t}.csv"), parse_dates=["date"], index_col="date").sort_index()
    return df["price"].dropna().values.astype(np.float64), df.index

def causal_filter(h, r):
    """Forward (filtering) state probabilities: uses only returns up to day t."""
    logB = h._compute_log_likelihood(r)
    logA = np.log(h.transmat_ + 1e-300); logpi = np.log(h.startprob_ + 1e-300)
    T, K = logB.shape; alpha = np.zeros((T, K))
    a = logpi + logB[0]; alpha[0] = a - logsumexp(a)
    for t in range(1, T):
        a = logsumexp(alpha[t-1][:, None] + logA, axis=0) + logB[t]
        alpha[t] = a - logsumexp(a)
    return np.exp(alpha)

_HMM_CACHE = {}
def regime_features(prices, train_end, key, n_states=3, n_init=5):
    """HMM fitted on returns of prices[:train_end] only; states ordered by variance (0=low vol, 2=high vol)."""
    if (key, train_end) in _HMM_CACHE: return _HMM_CACHE[(key, train_end)]
    lr = np.diff(np.log(prices)).reshape(-1, 1)      # lr[i] = return of day i+1
    rtr = lr[:train_end - 1]
    best, best_ll = None, -np.inf
    for s in range(n_init):
        h = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=500, random_state=42 + s)
        h.fit(rtr); ll = h.score(rtr)
        if ll > best_ll: best, best_ll = h, ll
    order = np.argsort(best.covars_.reshape(-1))
    probs = causal_filter(best, lr)[:, order]
    state = probs.argmax(1)
    onehot = np.eye(n_states)[state]
    onehot = np.vstack([onehot[:1], onehot])         # day 0 copies day 1 -> shape (n, K)
    info = dict(state=state, train_end=train_end, order=order, hmm=best,
                mean=best.means_.reshape(-1)[order], std=np.sqrt(best.covars_.reshape(-1)[order]))
    _HMM_CACHE[(key, train_end)] = (onehot, info)
    return onehot, info

def build_xy(prices, L, train_end, ev_start, ev_end, regime=None):
    """Scaler (and HMM) use prices[:train_end] only. Targets: train t in [L, train_end), eval t in [ev_start, ev_end)."""
    sc = StandardScaler().fit(prices[:train_end].reshape(-1, 1))
    s = sc.transform(prices.reshape(-1, 1)).ravel()
    feat = s[:, None] if regime is None else np.hstack([s[:, None], regime])
    W = np.lib.stride_tricks.sliding_window_view(feat, (L, feat.shape[1]))[:, 0]   # window k covers [k, k+L)
    Xtr, ytr = W[0:train_end - L].astype(np.float32), s[L:train_end].astype(np.float32)
    Xev = W[ev_start - L:ev_end - L].astype(np.float32)
    return Xtr, ytr, Xev, sc

# %% STEP 3: models
class RNNModel(nn.Module):
    def __init__(self, in_dim, hidden, kind="GRU", dropout=DROPOUT):
        super().__init__()
        cell = nn.LSTM if kind == "LSTM" else nn.GRU
        self.r1 = cell(in_dim, hidden[0], batch_first=True); self.r2 = cell(hidden[0], hidden[1], batch_first=True)
        self.drop = nn.Dropout(dropout); self.fc = nn.Linear(hidden[1], 1)
    def forward(self, x):
        o, _ = self.r1(x); o, _ = self.r2(o)
        return self.fc(self.drop(o[:, -1])).squeeze(-1)

class MTBlock(nn.Module):
    """ModernTCN-style block: depthwise conv -> LayerNorm -> inverted bottleneck (expand x2) + residual."""
    def __init__(self, cin, cout, k, expand=2, drop=0.1):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin)
        self.ln = nn.LayerNorm(cin)
        self.p1 = nn.Linear(cin, expand * cout); self.p2 = nn.Linear(expand * cout, cout)
        self.res = nn.Linear(cin, cout) if cin != cout else nn.Identity(); self.drop = nn.Dropout(drop)
    def forward(self, x):                              # x: (N, L, C)
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        h = self.p2(self.drop(F.gelu(self.p1(self.ln(h)))))
        return self.res(x) + h

class ModernTCN(nn.Module):
    def __init__(self, in_dim, filters, k):
        super().__init__()
        self.stem = nn.Linear(in_dim, filters[0])
        chans = [filters[0]] + list(filters)
        self.blocks = nn.Sequential(*[MTBlock(chans[i], chans[i + 1], k) for i in range(3)])
        self.fc = nn.Linear(filters[-1], 1)
    def forward(self, x):
        return self.fc(self.blocks(self.stem(x))[:, -1]).squeeze(-1)

class TFTLite(nn.Module):
    """TFT-style: input projection -> LSTM encoder -> gated skip -> 4-head self-attention -> output."""
    def __init__(self, in_dim, h=64, heads=4, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, h); self.lstm = nn.LSTM(h, h, batch_first=True)
        self.gate = nn.Linear(h, 2 * h); self.ln1 = nn.LayerNorm(h)
        self.attn = nn.MultiheadAttention(h, heads, dropout=drop, batch_first=True); self.ln2 = nn.LayerNorm(h)
        self.fc = nn.Linear(h, 1)
    def forward(self, x):
        z = self.inp(x); o, _ = self.lstm(z)
        o = self.ln1(z + F.glu(self.gate(o), dim=-1))
        a, _ = self.attn(o, o, o)
        return self.fc(self.ln2(o + a)[:, -1]).squeeze(-1)

def fit_predict(build, Xtr, ytr, Xev, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = build(); opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=BATCH, shuffle=True, generator=g)
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
    model.eval()
    with torch.no_grad(): p = model(torch.tensor(Xev)).numpy()
    return p, model

# %% STEP 4: metrics
def mape(y, p):  return float(np.mean(np.abs((y - p) / y)) * 100)
def mae(y, p):   return float(np.mean(np.abs(y - p)))
def rmse(y, p):  return float(np.sqrt(np.mean((y - p) ** 2)))
def smape(y, p): return float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p))) * 100)
def dir_acc(y, p, prev):          # thesis Eq. 3.8: sign(y_i - y_{i-1}) == sign(p_i - y_{i-1})
    return float(np.mean(np.sign(y - prev) == np.sign(p - prev)) * 100)
def metrics(y, p, prev):
    return dict(MAPE=mape(y, p), MAE=mae(y, p), RMSE=rmse(y, p), sMAPE=smape(y, p), DirAcc=dir_acc(y, p, prev))

# %% STEP 5: model registry and selection on a validation split
def asset_filters(tk):  return ([64, 128, 64], 5) if tk in ("SPY", "TLT") else ([32, 64, 32], 3)

def registry(tk):
    f, k = asset_filters(tk)
    return {
        "LSTM":      dict(grid=[dict(L=L, H=H) for L in SEQ_LENS for H in HIDDEN_GRID], regime=False,
                          build=lambda c, d: RNNModel(d, c["H"], "LSTM")),
        "GRU":       dict(grid=[dict(L=L, H=H) for L in SEQ_LENS for H in HIDDEN_GRID], regime=False,
                          build=lambda c, d: RNNModel(d, c["H"], "GRU")),
        "ModernTCN": dict(grid=[dict(L=L) for L in SEQ_LENS], regime=False,
                          build=lambda c, d: ModernTCN(d, f, k)),
        "TFT (no regime)": dict(grid=[dict(L=L) for L in SEQ_LENS], regime=False,
                          build=lambda c, d: TFTLite(d)),
        "TFT+HMM":   dict(grid=[dict(L=L) for L in SEQ_LENS], regime=True,
                          build=lambda c, d: TFTLite(d)),
    }

def run_selection(tk, prices, name, spec, ts, log):
    fit_end = int(ts * (1 - VAL_FRAC)); best = None
    for cfg in spec["grid"]:
        def job():
            reg = regime_features(prices, fit_end, tk)[0] if spec["regime"] else None
            Xtr, ytr, Xv, sc = build_xy(prices, cfg["L"], fit_end, fit_end, ts, reg)
            p, _ = fit_predict(lambda: spec["build"](cfg, Xtr.shape[2]), Xtr, ytr, Xv, 42)
            return mape(prices[fit_end:ts], sc.inverse_transform(p.reshape(-1, 1)).ravel())
        m = cached(("sel", tk, name, json.dumps(cfg)), job)
        log(f"    select {cfg}: val MAPE {m:.3f}")
        if best is None or m < best[0]: best = (m, cfg)
    return best[1], best[0]

# %% STEP 6: main experiment (Papers 1-3)
def run_all():
    t0 = time.time()
    def log(s): print(f"[{time.time()-t0:7.0f}s] {s}", flush=True)
    rows, sel_rows, reg_rows, pred_store, chosen = [], [], [], {}, {}
    for tk in TICKERS:
        prices, dates = load_prices(tk); n = len(prices); ts = int(n * TRAIN_RATIO)
        y = prices[ts:]; prev = prices[ts - 1:n - 1]
        log(f"== {tk}: n={n}, train={ts}, test={n-ts} ({dates[ts].date()} to {dates[-1].date()})")
        pred_store[f"{tk}|actual"] = y; pred_store[f"{tk}|prev"] = prev
        # baselines
        rows.append(dict(asset=tk, model="Naive (last value)", seed=-1, **metrics(y, prev, prev))); pred_store[f"{tk}|Naive"] = prev
        res = ARIMA(prices[:ts], order=(5, 1, 0)).fit()
        pa = res.apply(prices).get_prediction(start=ts, end=n - 1, dynamic=False).predicted_mean
        rows.append(dict(asset=tk, model="ARIMA(5,1,0)", seed=-1, **metrics(y, pa, prev))); pred_store[f"{tk}|ARIMA"] = pa
        log(f"  Naive MAPE {mape(y, prev):.3f} | ARIMA MAPE {mape(y, pa):.3f}")
        # regimes (final model: HMM fitted on full training period)
        oh, info = regime_features(prices, ts, tk)
        st = info["state"]
        for k in range(3):
            reg_rows.append(dict(asset=tk, state=k, label=["Low vol", "Medium vol", "High vol"][k],
                train_pct=100 * np.mean(st[:ts - 1] == k), test_pct=100 * np.mean(st[ts - 1:] == k),
                mean_daily_ret_pct=100 * info["mean"][k], daily_vol_pct=100 * info["std"][k]))
        # neural models
        for name, spec in registry(tk).items():
            cfg, vm = run_selection(tk, prices, name, spec, ts, log)
            sel_rows.append(dict(asset=tk, model=name, cfg=json.dumps(cfg), val_MAPE=vm)); chosen[f"{tk}|{name}"] = cfg
            reg = oh if spec["regime"] else None
            for sd in SEEDS:
                def job():
                    Xtr, ytr, Xte, sc = build_xy(prices, cfg["L"], ts, ts, n, reg)
                    p, _ = fit_predict(lambda: spec["build"](cfg, Xtr.shape[2]), Xtr, ytr, Xte, sd)
                    return sc.inverse_transform(p.reshape(-1, 1)).ravel()
                pr = cached(("fin", tk, name, sd), job)
                rows.append(dict(asset=tk, model=name, seed=sd, **metrics(y, pr, prev)))
                if sd == SEEDS[0]: pred_store[f"{tk}|{name}"] = pr
            m = [r["MAPE"] for r in rows if r["asset"] == tk and r["model"] == name]
            log(f"  {name} cfg={cfg}: test MAPE {np.mean(m):.3f} +/- {np.std(m):.3f}")
        pd.DataFrame(rows).to_csv(f"{OUT_DIR}/results_per_seed_v4.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/results_per_seed_v4.csv", index=False)
    agg = df.groupby(["asset", "model"], sort=False).agg(
        MAPE=("MAPE", "mean"), MAPE_std=("MAPE", "std"), MAE=("MAE", "mean"), RMSE=("RMSE", "mean"),
        sMAPE=("sMAPE", "mean"), DirAcc=("DirAcc", "mean")).reset_index()
    agg.to_csv(f"{OUT_DIR}/results_main_v4.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(f"{OUT_DIR}/selected_configs_v4.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(f"{OUT_DIR}/regime_distribution_v4.csv", index=False)
    np.savez(f"{OUT_DIR}/predictions_seed42_v4.npz", **pred_store)
    # paired tests on daily absolute percentage errors (seed 42 predictions)
    pt = []
    for tk in TICKERS:
        y = pred_store[f"{tk}|actual"]; ape = lambda k: np.abs((y - pred_store[f"{tk}|{k}"]) / y) * 100
        for a, b in [("ModernTCN", "Naive"), ("GRU", "Naive"), ("ModernTCN", "GRU"), ("TFT+HMM", "TFT (no regime)")]:
            d = ape(a) - ape(b); t, p = stats.ttest_1samp(d, 0.0)
            pt.append(dict(asset=tk, A=a, B=b, meanAPE_A=ape(a).mean(), meanAPE_B=ape(b).mean(), t=t, p_value=p))
    pd.DataFrame(pt).to_csv(f"{OUT_DIR}/paired_tests_v4.csv", index=False)
    json.dump(chosen, open(f"{OUT_DIR}/chosen_cfg.json", "w"))
    log("Papers 1-3 finished")
    return agg

# %% STEP 7: Paper 4 - SHAP and Basel III mapping (lag 1 = most recent day)
def pillar(lag):
    if lag <= 5:   return "Pillar 1 - Market Risk"
    if lag <= 10:  return "Pillar 1 - VaR/CVaR"
    if lag <= 20:  return "Pillar 2 - ICAAP"
    if lag <= 30:  return "Pillar 3 - Disclosure"
    return "Pillar 2 - Stress Testing"

def _shap_for(shap, tk, prices, ts, n, cfg, L, Xtr, ytr, Xte):
    _, model = fit_predict(lambda: RNNModel(1, cfg["H"], "GRU"), Xtr, ytr, Xte, 42)
    def f(x):
        with torch.no_grad(): return model(torch.tensor(np.asarray(x, dtype=np.float32)).unsqueeze(-1)).numpy()
    rng = np.random.RandomState(42)
    bg = Xtr[:, :, 0][rng.choice(len(Xtr), 50, replace=False)]
    idx = np.linspace(0, len(Xte) - 1, 30).astype(int); ex = Xte[idx][:, :, 0]
    return np.abs(np.array(shap.KernelExplainer(f, bg).shap_values(ex, nsamples=100, silent=True))).mean(0)

def run_shap():
    import shap
    chosen = json.load(open(f"{OUT_DIR}/chosen_cfg.json")); out, lagrows = [], []
    for tk in TICKERS:
        prices, _ = load_prices(tk); n = len(prices); ts = int(n * TRAIN_RATIO)
        cfg = chosen[f"{tk}|GRU"]; L = cfg["L"]
        Xtr, ytr, Xte, sc = build_xy(prices, L, ts, ts, n)
        def shap_job():
            return _shap_for(shap, tk, prices, ts, n, cfg, L, Xtr, ytr, Xte)
        sv = cached(("shap", tk), shap_job)
        pil = {}
        for i, v in enumerate(sv):
            lag = L - i                                   # i = 0 is the oldest day -> lag L ; i = L-1 -> lag 1
            pil[pillar(lag)] = pil.get(pillar(lag), 0.0) + float(v); lagrows.append(dict(asset=tk, lag=lag, mean_abs_shap=float(v)))
        tot = sum(pil.values()); out.append(dict(asset=tk, seq_len=L, **{k: 100 * v / tot for k, v in pil.items()}))
        print(tk, {k: round(100 * v / tot, 2) for k, v in pil.items()}, flush=True)
    pd.DataFrame(out).fillna(0).to_csv(f"{OUT_DIR}/shap_basel_v4.csv", index=False)
    pd.DataFrame(lagrows).to_csv(f"{OUT_DIR}/shap_per_lag_v4.csv", index=False)

# %% STEP 8: run everything
if __name__ == "__main__":
    print(run_all().round(3).to_string())
    run_shap()
