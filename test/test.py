# %%
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd().parent))
import pandas as pd
import numpy as np
import yfinance as yf
from src.simulation import GBMParams, SimulationConfig,estimate_parameters,simulate_paths
import matplotlib.pyplot as plt
from dataclasses import replace
import matplotlib.ticker as mticker

# %%
raw = yf.download("ETH-USD", start="2024-12-13",end='2025-12-14' ,interval="1d", auto_adjust=True)
clean = raw[["Close"]].reset_index()
clean.columns = ["date", "close"]
clean["date"] = clean["date"].dt.strftime("%Y-%m-%d")
clean

# %%
clean.plot('date','close',figsize=(12,5))
plt.show()

# %%


# %%
eth_params = estimate_parameters(clean['close'],zero_drift=True)
config = SimulationConfig
eth_paths = simulate_paths(eth_params,config,skewed_t=False)

# %%
print(eth_paths)

# %%
plt.figure(figsize=(10, 5))
plt.plot(eth_paths[:, :100], alpha=0.2, linewidth=0.8)  # Plots first 100 paths
plt.show()

# %%
hist_raw = yf.download("ETH-USD", start="2025-12-13",interval="1d", auto_adjust=True)
hist_clean = hist_raw[["Close"]].reset_index()
hist_clean.columns = ["date", "close"]
hist_clean["date"] = hist_clean["date"].dt.strftime("%Y-%m-%d")
hist_clean

# %%
df = hist_clean.iloc[:366]
df

# %%
dates = pd.to_datetime(df['date'])

plt.figure(figsize=(12, 6))
plt.plot(dates, eth_paths[:,:100], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.show()


# %%
dates = pd.to_datetime(df['date'])

plt.figure(figsize=(12, 6))
plt.plot(dates, eth_paths[:,:100], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.ylim(0, 15000)
plt.show()

# %%
paths_df = pd.DataFrame(eth_paths).add_prefix('path_')
paths_df

# %%
vol_series = np.log(paths_df / paths_df.shift(1)).std() * np.sqrt(365)

# %%
print(vol_series.describe())

# %%
print(np.log(df.close/df.close.shift(1)).std()*np.sqrt(365))

# %%
raw_2024 = yf.download("ETH-USD", start="2024-12-14",end='2025-12-14' ,interval="1d", auto_adjust=True)
clean_2024 = raw_2024[["Close"]].reset_index()
clean_2024.columns = ["date", "close"]
clean_2024["date"] = clean_2024["date"].dt.strftime("%Y-%m-%d")
clean_2024

# %%
print(np.log(clean_2024.close/clean_2024.close.shift(1)).std()*np.sqrt(365))

# %%
eth_params = estimate_parameters(clean["close"], zero_drift=True)

paths_normal = simulate_paths(eth_params, config, skewed_t=False)
paths_skewt = simulate_paths(eth_params, config, skewed_t=True)


# %%


plt.figure(figsize=(12, 6))
plt.plot(dates, eth_paths[:,:1000], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.show()

dates = pd.to_datetime(df['date'])
plt.figure(figsize=(12, 6))
plt.plot(dates, paths_skewt[:,:1000], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.show()

# %%
sym_fat_params = replace(eth_params, eta=4.0, lam=0.0)     # Symmetric fat-tailed Student-t
sym_fat_paths = simulate_paths(sym_fat_params, config, skewed_t=True)
plt.figure(figsize=(12, 6))
plt.plot(dates, sym_fat_paths[:,:1000], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.show()

dates = pd.to_datetime(df['date'])

# %%
crash_params = replace(eth_params, eta=3.5, lam=-0.3)     # Symmetric fat-tailed Student-t
crash_paths = simulate_paths(crash_params, config, skewed_t=True)
plt.figure(figsize=(12, 6))
plt.plot(dates, crash_paths[:,:1000], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.show()

dates = pd.to_datetime(df['date'])

# %%
from arch.univariate import SkewStudent

# Assumes `eth_params` (zero_drift=True) and `config` already exist in your notebook
rng = np.random.default_rng(config.seed)
shape = (config.days, config.paths)

def stats_row(name: str, shocks: np.ndarray, use_exp: bool = True) -> dict:
    if use_exp:
        log_inc = eth_params.log_drift + eth_params.sigma * shocks
        terminal_log = log_inc.sum(axis=0)
        terminal_price = eth_params.s0 * np.exp(terminal_log)
    else:
        # Non-compounding linear walk (removes exp() completely to isolate its effect)
        cum_ret = (eth_params.sigma * shocks).sum(axis=0)
        terminal_log = cum_ret
        terminal_price = eth_params.s0 * np.maximum(1.0 + cum_ret, 0.0)

    daily_skew = pd.Series(shocks.ravel()).skew()
    ann_skew = pd.Series(terminal_log).skew()
    return {
        "Model": name,
        "Daily Skew": round(daily_skew, 2),
        "1Y Sum Skew": round(ann_skew, 2),
        "Mean": round(terminal_price.mean(), 0),
        "P10": round(np.percentile(terminal_price, 10), 0),
        "P50 (Med)": round(np.percentile(terminal_price, 50), 0),
        "P90": round(np.percentile(terminal_price, 90), 0),
        "P99": round(np.percentile(terminal_price, 99), 0),
        "Max": round(terminal_price.max(), 0),
    }

# 1. Standard Normal (baseline)
z_norm = rng.standard_normal(shape)

# 2. Hansen Skewed-t pushed near its legal boundary (lam = -0.95)
dist = SkewStudent()
u = rng.uniform(1e-6, 1.0 - 1e-6, size=shape)
z_skewt_ext = dist.ppf(u, parameters=np.array([4.5, -0.95], dtype=float))

# 3. Shifted Negative Exponential: Z = 1 - Exp(1)  (exact mean=0, var=1, skew=-2.0, hard cap at +1 sigma/day)
z_negexp = 1.0 - rng.exponential(scale=1.0, size=shape)

# 4. Extreme Crash Bernoulli (exact mean=0, var=1, skew=-9.85!)
#    99% small positive day (+0.1005), 1% brutal crash day (-9.95, ~3.65 crashes/yr)
p = 0.01
a = np.sqrt(p / (1.0 - p))      # +0.1005
b = np.sqrt((1.0 - p) / p)      #  9.9499
z_crash = np.where(rng.random(shape) < p, -b, a)

rows = [
    stats_row("Normal GBM (exp)", z_norm, use_exp=True),
    stats_row("Normal Linear (no exp)", z_norm, use_exp=False),
    stats_row("Skewed-t lam=-0.95 (exp)", z_skewt_ext, use_exp=True),
    stats_row("Neg Exponential (exp)", z_negexp, use_exp=True),
    stats_row("Crash Bernoulli p=1% (exp)", z_crash, use_exp=True),
]
pd.DataFrame(rows)

# %%
def bernoulli_shock(shocks:np.ndarray):
        log_inc = eth_params.log_drift + eth_params.sigma * shocks
        log_paths = np.zeros((config.days + 1, config.paths))
        np.cumsum(log_inc,axis=0,out=log_paths[1:])
        return eth_params.s0 * np.exp(log_paths)

extreme_shock_paths=bernoulli_shock(z_crash)
extreme_shock_paths

dates = pd.to_datetime(df['date'])
plt.figure(figsize=(12, 6))
plt.plot(dates, extreme_shock_paths[:,:1000], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.show()

dates = pd.to_datetime(df['date'])

# %%
def normal_linear(shocks:np.ndarray):
        cum_ret = (eth_params.sigma * shocks)
        log_paths = np.zeros((config.days + 1, config.paths))
        np.cumsum(cum_ret,axis=0,out=log_paths[1:])
        return eth_params.s0 * np.maximum(1.0 + log_paths, 0.0)

normal_linear_paths=normal_linear(z_norm)
dates = pd.to_datetime(df['date'])
plt.figure(figsize=(12, 6))
plt.plot(dates, normal_linear_paths[:,:1000], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.legend()
plt.show()



# %%


# %%
plt.figure(figsize=(12, 6))
plt.plot(dates, eth_paths[:,:1000], alpha=0.15)
plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
plt.yscale('log')
plt.legend()
plt.show()

# %%
p10, p50, p90 = np.percentile(eth_paths, [10, 50, 90], axis=1)

plt.figure(figsize=(12, 6))

# Optional faint background paths (single muted color so bands stay crisp)
plt.plot(dates, eth_paths[:, ::100], color="steelblue", alpha=0.05, linewidth=0.7, zorder=1)

# P10–P90 shaded band and dashed edges
plt.fill_between(dates, p10, p90, color="steelblue", alpha=0.22, label="P10–P90 Band", zorder=2)
plt.plot(dates, p10, color="steelblue", linestyle="--", linewidth=1, alpha=0.8, zorder=3)
plt.plot(dates, p90, color="steelblue", linestyle="--", linewidth=1, alpha=0.8, zorder=3)

# Median (P50) and Actual Close on top
plt.plot(dates, p50, color="tab:blue", linewidth=2, label="Median (P50)", zorder=4)
plt.plot(dates, df["close"], color="black", linewidth=2, label="Actual Close", zorder=5)

plt.yscale("log")
plt.gca().yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
plt.ylabel("ETH Price (USD, log scale)")
plt.legend()
plt.tight_layout()
plt.show()


