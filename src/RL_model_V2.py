"""
Sky Protocol LR-only RL Environment — V2 (Realistic Market Physics).

Leaves V1 (`sandbox/RL_model.py`) frozen for before-vs-after comparison.

Upgrades over V1:
1. Convex (quadratic) DEX liquidation slippage:
       u = (C_liq * P_next) / (dex_liquidity_ratio * TVL_0)
       delta_slip = min(max_slippage, slip_linear * u + slip_quad * u**2)
   With defaults (L_DEX = 1.0 * TVL_0, 0.05*u + 1.00*u^2):
   - 10% TVL routine liq -> 1.5% slippage
   - 20% TVL Cohort 2    -> 5.0% slippage (vs. 25% in V1)
   - 60% TVL stress      -> 39.0% slippage
   - 70%+ TVL cascade    -> capped at 50.0%
2. Transparent capital-efficiency opportunity cost anchored at Sky ETH-A (`lr_ref = 1.50`):
       idle_cap = max(0, total_collat_val / lr_ref - total_collat_val / lr_t)
       idle_cap_cost = idle_cap * (r_opp / 365)
   Not deducted from Surplus Buffer (opportunity cost, not cash outflow).
3. All reward terms expressed in real `% of TVL_0` units:
       r_t = fee_rew - lambda_bd * bd_pen - lambda_cap * cap_pen
             - lambda_liq * liq_pen - lambda_churn * |lr_t - lr_prev|
   Keep reward strictly for training; evaluate PPO vs Static on raw DeFi metrics.
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:
    gym = None
    spaces = None
    _HAS_GYM = False


_BaseEnv = gym.Env if _HAS_GYM else object


class SkyLendingEnvV2(_BaseEnv):
    """Single-lever (Liquidation Ratio) Sky Protocol CDP environment (V2)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        price_paths: np.ndarray,
        vol_paths: np.ndarray | None = None,
        zero_liq_pen:bool=False,
        # Action / LR bounds
        lr_min: float = 1.30,
        lr_max: float = 2.00,
        lr_0: float = 1.50,
        lr_ref: float = 1.50,           # Sky ETH-A capital-efficiency benchmark
        lr_step_max: float = 0.03,
        # Protocol & borrower parameters
        r_b: float = 0.05,
        r_opp: float = 0.05,            # Opportunity cost rate on locked mint capacity
        lambda_liq: float = 0.13,
        alpha: float = 0.25,
        initial_buffer_ratio: float = 0.02,
        refill_rate: float = 0.05,
        c_total_0: float = 10_000.0,
        cohort_splits: tuple[float, ...] = (0.40, 0.40, 0.20),
        cohort_k: tuple[float, ...] = (1.45, 1.20, 1.06),
        # V2 convex DEX slippage parameters
        dex_liquidity_ratio: float = 1.00,
        slip_linear: float = 0.05,
        slip_quad: float = 1.00,
        max_slippage: float = 0.50,
        # V2 `% of TVL_0` reward weights (training loss only)
        lambda_bd: float = 5.0,
        lambda_cap: float = 1.0,
        lambda_liq_pen: float = 0.01,
        lambda_churn: float = 0.05,
        insolvency_penalty: float = 5.0,
        seed: int | None = None,
    ) -> None:
        if _HAS_GYM:
            super().__init__()

        self.price_paths = np.asarray(price_paths, dtype=np.float32)
        if self.price_paths.ndim != 2 or self.price_paths.shape[1] < 2:
            raise ValueError(
                f"price_paths must have shape (n_paths, n_cols>=2), got {self.price_paths.shape}"
            )
        if not np.all(np.isfinite(self.price_paths)) or not np.all(self.price_paths > 0):
            raise ValueError("price_paths must be strictly positive and finite.")

        self.n_paths, self.n_cols = self.price_paths.shape
        self.max_steps = self.n_cols - 1

        if vol_paths is not None:
            self.vol_paths = np.asarray(vol_paths, dtype=np.float32)
            if self.vol_paths.shape != self.price_paths.shape:
                raise ValueError(
                    f"vol_paths shape {self.vol_paths.shape} must match price_paths {self.price_paths.shape}"
                )
            if not np.all(np.isfinite(self.vol_paths)) or not np.all(self.vol_paths >= 0):
                raise ValueError("vol_paths must be finite and non-negative.")
        else:
            self.vol_paths = None

        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)
        self.lr_mid = 0.5 * (self.lr_min + self.lr_max)
        self.lr_half = 0.5 * (self.lr_max - self.lr_min)
        self.lr_0 = float(np.clip(lr_0, self.lr_min, self.lr_max))
        self.lr_ref = float(lr_ref)
        self.lr_step_max = float(lr_step_max)

        self.r_b = float(r_b)
        self.daily_r_b = self.r_b / 365.0
        self.r_opp = float(r_opp)
        self.daily_r_opp = self.r_opp / 365.0
        self.lambda_liq = float(lambda_liq)
        self.alpha = float(alpha)
        self.initial_buffer_ratio = float(initial_buffer_ratio)
        self.refill_rate = float(refill_rate)

        self.dex_liquidity_ratio = float(dex_liquidity_ratio)
        self.slip_linear = float(slip_linear)
        self.slip_quad = float(slip_quad)
        self.max_slippage = float(max_slippage)

        self.lambda_bd = float(lambda_bd)
        self.lambda_cap = float(lambda_cap)
        if zero_liq_pen:
            self.lambda_liq_pen:float = 0
        else:
            self.lambda_liq_pen = float(lambda_liq_pen)
        self.lambda_churn = float(lambda_churn)
        self.insolvency_penalty = float(insolvency_penalty)

        self.c_init = np.array(cohort_splits, dtype=np.float64) * float(c_total_0)
        self.cohort_k = np.array(cohort_k, dtype=np.float64)
        if not np.isclose(np.sum(cohort_splits), 1.0):
            raise ValueError("cohort_splits must sum to 1.0")
        if len(self.c_init) != len(self.cohort_k):
            raise ValueError("cohort_splits and cohort_k must have the same length")

        self.rng = np.random.default_rng(seed)

        if _HAS_GYM:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
            # Same 6D obs as V1: [log_ret_1d, sigma_t, min_margin, sys_leverage, buffer_ratio, lr_prev]
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
            )

        self.ep_idx = 0
        self.t = 0
        self.tvl_0 = 1.0
        self.l_dex = 1.0
        self.buffer = 0.0
        self.lr_prev = self.lr_0
        self.collateral = self.c_init.copy()
        self.debt = np.zeros_like(self.c_init)

    def _current_vol(self) -> float:
        if self.vol_paths is not None:
            return float(self.vol_paths[self.ep_idx, self.t])
        start = max(0, self.t - 10)
        segment = self.price_paths[self.ep_idx, start : self.t + 1].astype(np.float64)
        if len(segment) < 3:
            return 0.50
        rets = np.diff(np.log(segment))
        return float(np.std(rets, ddof=1) * np.sqrt(365.0))

    def _get_obs(self) -> np.ndarray:
        p_t = float(self.price_paths[self.ep_idx, self.t])
        if self.t == 0:
            log_ret_1d = 0.0
        else:
            p_prev = float(self.price_paths[self.ep_idx, self.t - 1])
            log_ret_1d = float(np.log(p_t / p_prev))

        sigma_t = self._current_vol()

        active = (self.collateral > 0.0) & (self.debt > 0.0)
        if np.any(active):
            cr_active = (self.collateral[active] * p_t) / self.debt[active]
            min_margin = float(np.min(cr_active / self.lr_prev - 1.0))
        else:
            min_margin = 1.0

        total_collat_val = float(np.sum(self.collateral) * p_t)
        total_debt = float(np.sum(self.debt))
        sys_leverage = (total_debt / total_collat_val) if total_collat_val > 0.0 else 0.0
        buffer_ratio = self.buffer / self.tvl_0

        return np.array(
            [log_ret_1d, sigma_t, min_margin, sys_leverage, buffer_ratio, self.lr_prev],
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        if _HAS_GYM:
            super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if options and "path_idx" in options:
            self.ep_idx = int(options["path_idx"]) % self.n_paths
        else:
            self.ep_idx = int(self.rng.integers(0, self.n_paths))

        self.t = 0
        p_0 = float(self.price_paths[self.ep_idx, 0])
        self.collateral = self.c_init.copy()
        self.tvl_0 = float(np.sum(self.collateral) * p_0)
        self.l_dex = self.dex_liquidity_ratio * self.tvl_0
        self.buffer = self.initial_buffer_ratio * self.tvl_0
        self.lr_prev = self.lr_0
        self.debt = (self.collateral * p_0) / (self.cohort_k * self.lr_0)

        return self._get_obs(), {"path_idx": self.ep_idx, "tvl_0": self.tvl_0}

    def step(self, action: np.ndarray | float, zero_liq_pen=False) -> tuple[np.ndarray, float, bool, bool, dict]:
        a_val = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))

        # 1. RL Control Action + daily rate limiter
        lr_target = self.lr_mid + self.lr_half * a_val
        lr_t = float(
            np.clip(lr_target, self.lr_prev - self.lr_step_max, self.lr_prev + self.lr_step_max)
        )
        lr_t = float(np.clip(lr_t, self.lr_min, self.lr_max))

        p_t = float(self.price_paths[self.ep_idx, self.t])
        p_next = float(self.price_paths[self.ep_idx, self.t + 1])
        sigma_t = self._current_vol()

        # 2. Borrower Target Debt & gradual adjustment
        active_collat = self.collateral > 0.0
        d_target = np.zeros_like(self.debt)
        d_target[active_collat] = (self.collateral[active_collat] * p_t) / (
            self.cohort_k[active_collat] * lr_t
        )
        debt_t = (1.0 - self.alpha) * self.debt + self.alpha * d_target
        total_debt_t = float(np.sum(debt_t))

        # 3A. Fee income & ETH-A capital-efficiency opportunity cost
        fee_inc = float(total_debt_t * self.daily_r_b)
        total_collat_val_t = float(np.sum(self.collateral) * p_t)
        d_cap_ref = total_collat_val_t / self.lr_ref
        d_cap_t = total_collat_val_t / lr_t
        idle_cap = max(0.0, d_cap_ref - d_cap_t)
        idle_cap_cost = idle_cap * self.daily_r_opp
        cap_util = (total_debt_t / d_cap_ref) if d_cap_ref > 0.0 else 0.0

        # 3B. Debt drift & liquidation check
        debt_minus = debt_t * (1.0 + self.daily_r_b)
        liq_mask = np.zeros(len(self.collateral), dtype=bool)
        for i in range(len(self.collateral)):
            if debt_minus[i] > 0.0 and self.collateral[i] > 0.0:
                if (self.collateral[i] * p_next) / debt_minus[i] < lr_t:
                    liq_mask[i] = True

        total_collat_liq = float(np.sum(self.collateral[liq_mask]))
        liquidated_debt = float(np.sum(debt_minus[liq_mask]))
        penalty_captured = 0.0
        bad_debt = 0.0
        delta_slip = 0.0

        if np.any(liq_mask):
            # V2 convex quadratic DEX slippage
            u = (total_collat_liq * p_next) / self.l_dex
            delta_slip = float(min(self.max_slippage, self.slip_linear * u + self.slip_quad * (u**2)))
            for i in np.where(liq_mask)[0]:
                v_rec = self.collateral[i] * p_next * (1.0 - delta_slip)
                d_owed = debt_minus[i]
                if v_rec >= (1.0 + self.lambda_liq) * d_owed:
                    penalty_captured += self.lambda_liq * d_owed
                elif v_rec >= d_owed:
                    penalty_captured += v_rec - d_owed
                else:
                    bad_debt += d_owed - v_rec

                self.collateral[i] = 0.0
                self.debt[i] = 0.0

        survive_mask = ~liq_mask
        self.debt[survive_mask] = debt_minus[survive_mask]

        if self.refill_rate > 0.0:
            self.collateral = self.collateral + self.refill_rate * (self.c_init - self.collateral)

        # 4. Real cash-flow Surplus Buffer update (opportunity cost is NOT deducted from cash!)
        self.buffer = self.buffer + fee_inc + penalty_captured - bad_debt

        # 5. Unified `% of TVL_0` reward
        scale = 100.0 / self.tvl_0
        fee_rew = scale * fee_inc
        bd_pen = self.lambda_bd * scale * bad_debt
        cap_pen = self.lambda_cap * scale * idle_cap_cost
        liq_pen = self.lambda_liq_pen * scale * liquidated_debt
        churn_pen = self.lambda_churn * abs(lr_t - self.lr_prev)
        reward = fee_rew - bd_pen - cap_pen - liq_pen - churn_pen

        self.lr_prev = lr_t
        self.t += 1

        terminated = False
        truncated = False
        if self.buffer < 0.0:
            reward -= self.insolvency_penalty
            terminated = True
        elif self.t >= self.max_steps:
            truncated = True

        obs = self._get_obs()
        info = {
            "lr": lr_t,
            "sigma_t": sigma_t,
            "delta_slip": delta_slip,
            "fee_inc": fee_inc,
            "idle_cap_cost": idle_cap_cost,
            "cap_util": cap_util,
            "penalty_captured": penalty_captured,
            "bad_debt": bad_debt,
            "liquidated_debt": liquidated_debt,
            "fee_rew": fee_rew,
            "bd_pen": bd_pen,
            "cap_pen": cap_pen,
            "liq_pen": liq_pen,
            "churn_pen": churn_pen,
            "buffer": self.buffer,
            "total_debt": float(np.sum(self.debt)),
        }
        return obs, float(reward), terminated, truncated, info


def run_sandbox_check_v2() -> None:
    """Quick deterministic sanity check on the same synthetic -35% ETH crash as V1."""
    prices = np.full((1, 366), 3000.0, dtype=np.float32)
    prices[0, 10:15] = [2700.0, 2350.0, 1950.0, 1900.0, 2100.0]
    prices[0, 15:] = 2200.0

    env = SkyLendingEnvV2(price_paths=prices, seed=42)
    obs, info = env.reset(options={"path_idx": 0})
    print(f"[V2 RESET] tvl_0=${info['tvl_0']:,.0f}, initial_obs={np.round(obs, 4)}")

    total_r = 0.0
    for day in range(25):
        obs, r, term, trunc, s = env.step(action=-3 / 7)  # Static 1.50
        total_r += r
        if day in (0, 9, 10, 11, 12, 13, 24) or term:
            print(
                f"Day {day + 1:2d} | P=${prices[0, day + 1]:6.0f} | LR={s['lr']:.3f} "
                f"| slip={s['delta_slip']:.1%} | LiqDebt=${s['liquidated_debt']:10,.0f} "
                f"| BadDebt=${s['bad_debt']:9,.0f} | Buffer=${s['buffer']:10,.0f} | r={r:+.4f}"
            )
        if term or trunc:
            print(f"Ended early (terminated={term}, truncated={trunc})")
            break
    print(f"[V2 DONE] 25-day cumulative reward = {total_r:+.4f}")


if __name__ == "__main__":
    run_sandbox_check_v2()
