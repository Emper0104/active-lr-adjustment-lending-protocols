# Sky Protocol RL Environment — Module & Flowchart Specification

This document defines both the step-by-step daily transition logic ($t \to t+1$) of the Sky Protocol Liquidation Ratio ($\text{LR}_t$) reinforcement learning environment **and** the exact Python module contract for generating standalone `.py` files (without creating a full notebook).

---

## 1. Deliverables & File Creation Rules (For Coding Agent)

Generate **only** the following standalone Python modules (do **not** generate Jupyter notebooks, plotting scripts, or full Monte Carlo generators):

1. **`src/sky_env.py`**: Contains the custom Gymnasium environment class `SkyLendingEnv(gym.Env)` implementing the exact flowchart logic below.
2. **`src/rl_agent.py`**: Contains reusable helper functions for training, saving/loading, and evaluating a PPO agent (`stable-baselines3`) against `SkyLendingEnv`.
3. **`sandbox_sky_rl.py`** *(optional verification)*: A self-contained sanity-check script testing `reset()`, `step()`, and a synthetic ETH crash scenario without requiring the full 10,000-path archive.

### Integration Contract with Existing Notebook (`.npz` Archive)
* **Input Data:** A compressed NumPy archive (e.g., `mc_gbm_normal.npz` or `mc_gjr_fhs.npz`) containing:
  * **`price_paths`**: shape `(10000, 366)`, `float32` — column `0` is **`s0` (Day 0)**, columns `1..365` are the **365 simulated daily ETH prices** covering **2025-12-19 to 2026-12-19**.
  * **`vol_paths`** *(optional but recommended)*: shape `(10000, 366)`, `float32` — annualized trailing rolling volatility ($\sigma_{10\text{d}}$) precomputed with a strictly causal historical burn-in before `s0`.
* **Episode Transitions:** Because `price_paths` has `366` columns (including `s0`), set **`max_steps = price_paths.shape[1] - 1` (`365`)** so step `t` transitions cleanly from `t` to `t + 1` (`t = 0 -> 1`, ..., `t = 364 -> 365`) with zero `IndexError`.
* **Precision Rule:** Keep disk arrays in `float32`, but cast the active price, debt, interest accrual, and buffer accounting inside `SkyLendingEnv` to Python `float` / `np.float64` to avoid daily compounding drift.
* **Logging Output:** Expose an `info` dict on every `step()` containing `lr`, `fee_inc`, `liq_pen`, `e_pen`, `bad_d_pen`, `buffer`, `total_debt`, `liquidated_debt`, `penalty_captured`, and `bad_debt`.

---

## 2. Flowchart Logic Specification

### 2.1 Input State ($s_t$)

At the beginning of day $t$, the environment returns the normalized state vector to the PPO policy $\pi(a_t \mid s_t)$:
* Trailing 1-day ETH log-return $\ln(P_t / P_{t-1})$ (`0.0` at $t = 0$).
* $\sigma_t$: Trailing rolling ETH volatility (`vol_paths[ep, t]` if supplied, otherwise computed causally from the path history).
* Minimum safety margin across active cohorts: $\min_i \left(\frac{\text{CR}_{i,t}}{\text{LR}_{t-1}} - 1\right)$.
* System leverage ratio: $\frac{\sum D_{i,t-1}}{\sum C_{i,t} P_t}$.
* Surplus Buffer ratio: $\frac{B_t}{\text{TVL}_0}$.
* $\text{LR}_{t-1}$: Active Liquidation Ratio from the previous day.

### 2.2 Control Action & Borrower Debt Dynamics

1. **RL Control Action ($\text{LR}_t$):**
   The PPO agent outputs a continuous action $a_t \in [-1, 1]$, which is rescaled to the target Liquidation Ratio range $[1.30, 2.00]$ and clipped to a maximum daily change of $\pm 0.03$:
   $$\text{LR}_t = \text{clip}\!\left(1.65 + 0.35\,a_t,\; \text{LR}_{t-1} - 0.03,\; \text{LR}_{t-1} + 0.03\right)$$

2. **Borrower Target Debt ($D_{i,t}^{\text{target}}$):**
   Each borrower cohort $i$ (holding ETH collateral $C_{i,t}$ and maintaining a personal safety cushion $k_i$) calculates its desired USDS debt at price $P_t$:
   $$D_{i,t}^{\text{target}} = \frac{C_{i,t} \cdot P_t}{k_i \cdot \text{LR}_t}$$

3. **Realistic Debt Update ($D_{i,t}$):**
   Because borrowers cannot adjust $100\%$ of their debt position overnight, actual debt moves gradually toward the target at daily adjustment speed $\alpha = 0.25$:
   $$D_{i,t} = (1 - \alpha)\,D_{i,t-1} + \alpha\,D_{i,t}^{\text{target}}$$

### 2.3 Parallel Daily Branches ($1\text{ Day}: P_t \to P_{t+1}$)

From $D_{i,t}$, the simulation splits into two parallel accounting paths over the daily step $P_t \to P_{t+1}$:

#### Branch A: Protocol Fee Income & Yield Reward
1. **Protocol Stability Fee Income ($\text{Fee\_inc}$):**
   $$\text{Fee\_inc} = \sum_{i} D_{i,t} \cdot \frac{r_b}{365}$$
2. **Yield Reward ($\text{yield\_rew}$):**
   $$\text{yield\_rew} = 100 \cdot \frac{\text{Fee\_inc}}{\text{TVL}_0}$$

#### Branch B: Debt Drift & Liquidation Cascade
1. **Debt Drift (Interest Accrual):**
   $$D_{i,t+1}^- = D_{i,t}\!\left(1 + \frac{r_b}{365}\right)$$

2. **Liquidation Trigger Check:**
   $$\frac{C_{i,t} \cdot P_{t+1}}{D_{i,t+1}^-} < \text{LR}_t \text{ ?}$$
   * **False (Survives):** $D_{i,t+1} = D_{i,t+1}^-$ and routes directly to End-of-Day Settlement.
   * **True (Liquidated):**
     Compute dynamic DEX auction slippage $\delta_{\text{slip}} = \min\!\left(0.50,\; \frac{\Delta C_{\text{liq}} \cdot P_{t+1}}{L_{\text{DEX}}}\right)$ and recovered USD value:
     $$V_{\text{rec}} = C_{i,t} \cdot P_{t+1} \cdot (1 - \delta_{\text{slip}})$$

3. **Three Liquidation Outcomes (Cascade):**
   * **Check 1:** $V_{\text{rec}} \ge (1 + \lambda_{\text{liq}})\,D_{i,t+1}^-$ ?
     * **True — Clean Liquidation:**
       $$\Pi_{i,t+1} = \lambda_{\text{liq}}\,D_{i,t+1}^-, \qquad \text{liq\_pen} = 5 \cdot \frac{D_{i,t+1}^-}{\text{TVL}_0}$$
     * **False:** Proceed to Check 2.
   * **Check 2:** $V_{\text{rec}} \ge D_{i,t+1}^-$ ?
     * **True — Penalty Erosion:**
       $$\Pi_{i,t+1} = V_{\text{rec}} - D_{i,t+1}^-, \qquad \text{E\_pen} = 10 \cdot \frac{D_{i,t+1}^-}{\text{TVL}_0}$$
     * **False — Bad Debt Breach:**
       $$\text{BD}_{i,t+1} = D_{i,t+1}^- - V_{\text{rec}}, \qquad \text{bad\_D\_pen} = 50 \cdot \frac{\text{BD}_{i,t+1}}{\text{TVL}_0}$$

4. **Post-Liquidation Cohort Refill (Optional Safeguard):**
   Liquidated cohorts drop to $C_{i,t+1} = 0,\; D_{i,t+1} = 0$. To prevent early crashes from permanently emptying the pool, optionally refill lost ETH at a slow daily rate (e.g., `refill_rate = 0.05`):
   $$C_{i,t+1} = C_{i,t} + \text{refill\_rate} \cdot (C_{i,0} - C_{i,t})$$

### 2.4 End-of-Day Settlement & Solvency Loop

1. **RL Step Score ($r_t$):**
   $$r_t = \text{yield\_rew} - (\text{liq\_pen} + \text{E\_pen} + \text{bad\_D\_pen}) - 0.05\,|\text{LR}_t - \text{LR}_{t-1}|$$

2. **Surplus Buffer Update ($B_{t+1}$):**
   $$B_{t+1} = B_t + \text{Fee\_inc} + \sum \Pi_{i,t+1} - \sum \max\!\left(0,\; D_{i,t+1}^- - V_{\text{rec}}\right)$$

3. **Solvency Check ($B_{t+1} < 0$ ?):**
   * **True (Insolvent — Terminate):** Apply $r_t \leftarrow r_t - 10.0$, set `terminated = True`, log episode score, and allow `env.reset()` to start the next episode.
   * **False (Solvent — Continue):** Update state variables and advance to day $t+1$ (set `truncated = True` when `t + 1 == max_steps`).

---

## 3. Required Python Interfaces

### File 1: `src/sky_env.py`
```python
class SkyLendingEnv(gym.Env):
    def __init__(
        self,
        price_paths: np.ndarray,                # shape (N, 366), col 0 = s0
        vol_paths: np.ndarray | None = None,    # shape (N, 366), trailing sigma_10d
        lr_min: float = 1.30,
        lr_max: float = 2.00,
        lr_0: float = 1.50,
        lr_step_max: float = 0.03,
        r_b: float = 0.05,                      # Annual Stability Fee (5%)
        lambda_liq: float = 0.13,               # Liquidation penalty (13%)
        alpha: float = 0.25,                    # Daily borrower debt adjustment speed
        initial_buffer_ratio: float = 0.02,
        dex_liquidity_ratio: float = 0.80,
        refill_rate: float = 0.05,              # Daily ETH refill for liquidated cohorts
        seed: int | None = None,
    ): ...

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]: ...
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]: ...
```

### File 2: `src/rl_agent.py`
```python
def make_env(
    price_paths: np.ndarray,
    vol_paths: np.ndarray | None = None,
    **env_kwargs,
) -> SkyLendingEnv: ...

def train_ppo(
    price_paths: np.ndarray,
    vol_paths: np.ndarray | None = None,
    total_timesteps: int = 200_000,
    save_path: str | None = "models/ppo_sky_lr",
    ppo_kwargs: dict | None = None,
    env_kwargs: dict | None = None,
): ...

def evaluate_policy(
    model,
    price_paths: np.ndarray,
    vol_paths: np.ndarray | None = None,
    n_episodes: int = 50,
    env_kwargs: dict | None = None,
) -> dict: ...
```

### Notebook Usage Example (Reference Only — Do Not Generate a Notebook)
```python
import numpy as np
from src.rl_agent import train_ppo, evaluate_policy

with np.load("simulation_results/mc_gbm_normal.npz", allow_pickle=False) as data:
    price_paths = data["price_paths"]  # (10000, 366), float32
    vol_paths = data["vol_paths"]      # (10000, 366), float32

train_P, eval_P = price_paths[:8000], price_paths[8000:]
train_V, eval_V = vol_paths[:8000], vol_paths[8000:]

model = train_ppo(train_P, vol_paths=train_V, total_timesteps=200_000)
metrics = evaluate_policy(model, eval_P, vol_paths=eval_V, n_episodes=100)
```