# %%
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd().parent))
import pandas as pd
import numpy as np
import json
from src.simulation import SimulationConfig,estimate_parameters,simulate_paths, compute_rolling_vol_paths
from src.chart import percentile_chart, paths_chart
import matplotlib.pyplot as plt
from config import DATA_PROCESSED, SIMULATION_RESULTS, PPO_RESULTS, PPO_MODEL
from __future__ import annotations
from sandbox.RL_model import run_sandbox_check, SkyLendingEnv


# %%
try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:  # Allows running the pure-math sandbox without gymnasium installed
    gym = None
    spaces = None
    _HAS_GYM = False
    
assert _HAS_GYM==True
from gymnasium.utils.env_checker import check_env
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# %%
# DATA LOADING
with np.load(SIMULATION_RESULTS/ "mc_gbm_normal.npz") as data:
    # Check what array names are inside
    print("Available arrays:", data.files)
    
    # Unpack all of them into a standard dict
    arrays = {name: data[name] for name in data.files}

# Use any array later in your code
price_paths = arrays["price_paths"]
vol_paths_10d = arrays["vol_paths"]
vol_paths_30d = arrays["vol_paths_30d"]

with open(SIMULATION_RESULTS / "mc_gbm_normal.json", "r") as f:
    config = json.load(f)

assert price_paths.shape==vol_paths_10d.shape==(10000,366)    
assert price_paths.dtype == vol_paths_10d.dtype =="float32"
assert price_paths[0,0] == config['s0']
assert np.all(np.isfinite(price_paths)) and np.all(price_paths > 0)
assert np.all(np.isfinite(vol_paths_10d)) and np.all(vol_paths_10d >= 0)
assert np.all(np.isfinite(vol_paths_30d)) and np.all(vol_paths_30d >= 0)
    


# %%
# SLICING TRAIN/VALID/TEST
def array_slice(arr, train_end,oos_end):
    train_array = arr[0:train_end,:]
    oos_array = arr[train_end:oos_end,:]
    return train_array,oos_array

train_eth,test_eth = array_slice(price_paths,7500,10000)
train_vol_10d,test_vol_10d = array_slice(vol_paths_10d,7500,10000)
train_vol_30d,test_vol_30d = array_slice(vol_paths_30d,7500,10000)

assert train_eth.shape == train_vol_10d.shape == train_vol_30d.shape == (7500,366)
assert test_eth.shape == test_vol_10d.shape == test_vol_30d.shape == (2500,366)

# %%
def create_long_df(price,vol_10d,vol_30d):
    arrays = {
        "train_eth": price,
        "train_vol_10d": vol_10d,
        "train_vol_30d": vol_30d
    }

    frames = []
    for name, arr in arrays.items():
        df = pd.DataFrame(arr)
        df.columns = [f"t_{i}" for i in range(arr.shape[1])]
        df.insert(0, "path_id", np.arange(arr.shape[0]))
        df.insert(0, "array_name", name)
        frames.append(df)
    long_df = pd.concat(frames, ignore_index=True)
    return long_df

train_df = create_long_df(train_eth,train_vol_10d,train_vol_30d)
test_df = create_long_df(test_eth,test_vol_10d,test_vol_30d)

train_df.to_parquet(DATA_PROCESSED/'train_sample.parquet')
test_df.to_parquet(DATA_PROCESSED/'test_sample.parquet')

# %%
run_sandbox_check()

# %%
env = SkyLendingEnv(price_paths=train_eth, vol_paths=train_vol_10d,seed=42)
check_env(env)

# %%
eval_eth,oos_eth = array_slice(test_eth, 500,2500)
eval_vol_10d,oos_vol_10d = array_slice(test_vol_10d, 500,2500)
eval_vol_30d,oos_vol_30d = array_slice(test_vol_30d, 500,2500)

eval_df = create_long_df(eval_eth,eval_vol_10d,eval_vol_30d)
oos_df = create_long_df(oos_eth,oos_vol_10d,oos_vol_30d)

# %%
train_env = VecNormalize(DummyVecEnv([lambda:SkyLendingEnv(price_paths=train_eth,vol_paths=train_vol_10d)]),
                         norm_obs=True, norm_reward=True, training=True)
eval_env = VecNormalize(DummyVecEnv([lambda:SkyLendingEnv(price_paths=eval_eth,vol_paths=eval_vol_10d)]),
                         norm_obs=True, norm_reward=True, training=True)

eval_cb = EvalCallback(eval_env, eval_freq=10_000, deterministic=True,n_eval_episodes=20)
model = PPO("MlpPolicy", train_env, seed=42, verbose=1)
model.learn(total_timesteps=200_000, callback=eval_cb)

model.save(PPO_MODEL/"PPO_model")
train_env.save(PPO_MODEL/"PPO_norm.pkl")

# %%
# Piece 1
oos_env = SkyLendingEnv(price_paths=oos_eth,vol_paths=oos_vol_10d)

model = PPO.load(PPO_MODEL/"PPO_model")
scaler = VecNormalize.load(PPO_MODEL/"PPO_norm.pkl", DummyVecEnv([lambda: SkyLendingEnv(price_paths=oos_eth,vol_paths=oos_vol_10d)]))
scaler.training, scaler.norm_reward = False, False

# Piece 2
obs, _ = oos_env.reset(options={"path_idx": 0})
done, total_r = False, 0.0
STATIC_ACTIONS = {
    "Static_1.30": [-1.0],
    "Static_1.50": [-3/7],
    "Static_1.65": [0.0],
    "Static_1.80": [3/7],
    "Static_2.00": [1.0],
}

lr_record = []
while not done:
    # action = model.predict(scaler.normalize_obs(obs), deterministic=True)[0] # or constant number
    action = STATIC_ACTIONS["Static_2.00"]
    obs, r, term, trunc, info = oos_env.step(action)
    total_r += r
    done = term or trunc
    lr_record.append(info['lr'])
display(total_r)
display(term)
display(min(lr_record))
display(max(lr_record))
display(info)


# %%
N_PATHS = len(oos_eth)  # bump to len(oos_eth) for the full holdout test
STATIC_ACTIONS = {
    "Static_1.30": [-1.0],
    "Static_1.50": [-3/7],
    "Static_1.65": [0.0],
    "Static_1.80": [3/7],
    "Static_2.00": [1.0],
}
SUM_KEYS = [
    "fee_inc", "penalty_captured", "liquidated_debt", "bad_debt",
    "yield_rew", "liq_pen", "e_pen", "bad_d_pen", "churn_pen",
]

def eval_policy(const_action=None):
    rows = []
    for i in range(N_PATHS):
        obs, _ = oos_env.reset(options={"path_idx": i})
        done, total_r = False, 0.0
        sums = {k: 0.0 for k in SUM_KEYS}
        lrs = []
        while not done:
            action = (
                model.predict(scaler.normalize_obs(obs), deterministic=True)[0]
                if const_action is None else const_action
            )
            obs, r, term, trunc, info = oos_env.step(action)
            total_r += r
            for k in SUM_KEYS:
                sums[k] += info[k]
            lrs.append(info["lr"])
            done = term or trunc
        rows.append({
            "r": total_r, "insolvent": float(term), "days": len(lrs),
            "mean_lr": float(np.mean(lrs)), "end_buf": float(info["buffer"]), **sums,
        })
    df = pd.DataFrame(rows)
    return {
        "mean_r": df["r"].mean(),
        "p10_r": df["r"].quantile(0.10),
        "insolv_%": 100.0 * df["insolvent"].mean(),
        "mean_days": df["days"].mean(),
        "mean_lr": df["mean_lr"].mean(),
        "yield_rew": df["yield_rew"].mean(),
        "liq_pen": df["liq_pen"].mean(),
        "e_pen": df["e_pen"].mean(),
        "bad_d_pen": df["bad_d_pen"].mean(),
        "churn_pen": df["churn_pen"].mean(),
        "fee_inc": df["fee_inc"].mean(),
        "liq_debt": df["liquidated_debt"].mean(),
        "bad_debt": df["bad_debt"].mean(),
        "pen_cap": df["penalty_captured"].mean(),
        "end_buf": df["end_buf"].mean(),
    }

results = {"PPO": eval_policy()}
for name, act in STATIC_ACTIONS.items():
    results[name] = eval_policy(const_action=act)

summary = pd.DataFrame(results).T.round(3)
display(summary)

# %%
days_price = range(len(oos_eth[0]))
days_lr = range(1, len(lr_record) + 1)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# Top: ETH price path
ax1.plot(days_price, oos_eth[0], color="black", linewidth=1.5)
ax1.set_ylabel("ETH Price ($)")
ax1.set_title("Path 0: ETH Price vs. PPO Liquidation Ratio (LR)")
ax1.grid(alpha=0.3)

# Bottom: PPO LR vs. flat 1.50 baseline
ax2.plot(days_lr, lr_record, color="tab:blue", linewidth=1.5, label="PPO LR")
ax2.axhline(1.50, color="tab:red", linestyle="--", linewidth=1.2, label="Static 1.50")
ax2.set_ylabel("Liquidation Ratio (LR)")
ax2.set_xlabel("Day")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# %%



