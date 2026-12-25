"""
Self-contained sandbox for testing the Sky Protocol LR-only RL environment
matching `sky_flowchart_spec_en.md` / `sky_flowchart_spec_vi.md`.

Features:
- Expects `price_paths` of shape (n_paths, 366) where col 0 is s0 (Day 0)
  and cols 1..365 are the 365 daily simulated ETH prices (`max_steps = 365`).
- Accepts optional `vol_paths` of shape (n_paths, 366); falls back to causal
  trailing 10-day rolling volatility if omitted.
- Keeps all internal vault accounting in float64 to prevent rounding drift.
- Includes a runnable sanity check in `__main__` with a synthetic -35% ETH crash.
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:  # Allows running the pure-math sandbox without gymnasium installed
    gym = None
    spaces = None
    _HAS_GYM = False


_BaseEnv = gym.Env if _HAS_GYM else object


class SkyLendingEnv(_BaseEnv):
    """Single-lever (Liquidation Ratio) Sky Protocol CDP environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        price_paths: np.ndarray,
        vol_paths: np.ndarray | None = None,
        lr_min: float = 1.30,
        lr_max: float = 2.00,
        lr_0: float = 1.50,
        lr_step_max: float = 0.03,
        r_b: float = 0.05,
        lambda_liq: float = 0.13,
        alpha: float = 0.25,
        initial_buffer_ratio: float = 0.02,
        dex_liquidity_ratio: float = 0.80,
        max_slippage: float = 0.50,
        refill_rate: float = 0.05,
        c_total_0: float = 10_000.0,
        cohort_splits: tuple[float, ...] = (0.40, 0.40, 0.20),
        cohort_k: tuple[float, ...] = (1.45, 1.20, 1.06),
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
        self.max_steps = self.n_cols - 1  # 365 transitions for 366-column array

        if vol_paths is not None:
            self.vol_paths = np.asarray(vol_paths, dtype=np.float32)
            if self.vol_paths.shape != self.price_paths.shape:
                raise ValueError(
                    f"vol_paths shape {self.vol_paths.shape} must match price_paths {self.price_paths.shape}"
                )
        else:
            self.vol_paths = None

        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)
        self.lr_mid = 0.5 * (self.lr_min + self.lr_max)
        self.lr_half = 0.5 * (self.lr_max - self.lr_min)
        self.lr_0 = float(np.clip(lr_0, self.lr_min, self.lr_max))
        self.lr_step_max = float(lr_step_max)

        self.r_b = float(r_b)
        self.daily_r_b = self.r_b / 365.0
        self.lambda_liq = float(lambda_liq)
        self.alpha = float(alpha)
        self.initial_buffer_ratio = float(initial_buffer_ratio)
        self.dex_liquidity_ratio = float(dex_liquidity_ratio)
        self.max_slippage = float(max_slippage)
        self.refill_rate = float(refill_rate)

        self.c_init = np.array(cohort_splits, dtype=np.float64) * float(c_total_0)
        self.cohort_k = np.array(cohort_k, dtype=np.float64)
        if not np.isclose(np.sum(cohort_splits), 1.0):
            raise ValueError("cohort_splits must sum to 1.0")
        if len(self.c_init) != len(self.cohort_k):
            raise ValueError("cohort_splits and cohort_k must have the same length")

        self.rng = np.random.default_rng(seed)

        if _HAS_GYM:
            # Continuous action a_t in [-1, 1] -> rescaled to [lr_min, lr_max]
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
            # 6D observation: [log_ret_1d, sigma_t, min_margin, sys_leverage, buffer_ratio, lr_prev]
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
            )

        # Runtime state placeholders (float64)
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
        # Fallback: causal trailing 10-day rolling annualized vol from current path
        start = max(0, self.t - 10)
        segment = self.price_paths[self.ep_idx, start : self.t + 1].astype(np.float64)
        if len(segment) < 3:
            return 0.50  # neutral fallback before enough days accumulate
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

        # Initial debt at cohort equilibrium target for (p_0, lr_0)
        self.debt = (self.collateral * p_0) / (self.cohort_k * self.lr_0)

        return self._get_obs(), {"path_idx": self.ep_idx, "tvl_0": self.tvl_0}

    def step(self, action: np.ndarray | float) -> tuple[np.ndarray, float, bool, bool, dict]:
        a_val = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))

        # 1. RL Control Action (rescaled + daily rate limiter)
        lr_target = self.lr_mid + self.lr_half * a_val
        lr_t = float(
            np.clip(lr_target, self.lr_prev - self.lr_step_max, self.lr_prev + self.lr_step_max)
        )
        lr_t = float(np.clip(lr_t, self.lr_min, self.lr_max))

        p_t = float(self.price_paths[self.ep_idx, self.t])
        p_next = float(self.price_paths[self.ep_idx, self.t + 1])

        # 2. Borrower Target Debt & Realistic Gradual Adjustment (alpha)
        active_collat = self.collateral > 0.0
        d_target = np.zeros_like(self.debt)
        d_target[active_collat] = (self.collateral[active_collat] * p_t) / (
            self.cohort_k[active_collat] * lr_t
        )
        debt_t = (1.0 - self.alpha) * self.debt + self.alpha * d_target

        # 3A. Branch A: Protocol Stability Fee Income & Yield Reward
        fee_inc = float(np.sum(debt_t) * self.daily_r_b)
        yield_rew = 100.0 * (fee_inc / self.tvl_0)

        # 3B. Branch B: Debt Drift & Liquidation Check
        debt_minus = debt_t * (1.0 + self.daily_r_b)
        liq_mask = np.zeros(len(self.collateral), dtype=bool)
        for i in range(len(self.collateral)):
            if debt_minus[i] > 0.0 and self.collateral[i] > 0.0:
                cr_next = (self.collateral[i] * p_next) / debt_minus[i]
                if cr_next < lr_t:
                    liq_mask[i] = True

        total_collat_liq = float(np.sum(self.collateral[liq_mask]))
        liquidated_debt = float(np.sum(debt_minus[liq_mask]))
        liq_pen = 0.0
        e_pen = 0.0
        bad_d_pen = 0.0
        penalty_captured = 0.0
        bad_debt = 0.0

        if np.any(liq_mask):
            delta_slip = min(self.max_slippage, (total_collat_liq * p_next) / self.l_dex)
            for i in np.where(liq_mask)[0]:
                v_rec = self.collateral[i] * p_next * (1.0 - delta_slip)
                d_owed = debt_minus[i]

                if v_rec >= (1.0 + self.lambda_liq) * d_owed:
                    # Clean Liquidation
                    penalty_captured += self.lambda_liq * d_owed
                    liq_pen += 5.0 * (d_owed / self.tvl_0)
                elif v_rec >= d_owed:
                    # Penalty Erosion
                    penalty_captured += v_rec - d_owed
                    e_pen += 10.0 * (d_owed / self.tvl_0)
                else:
                    # Bad Debt Breach
                    bd_i = d_owed - v_rec
                    bad_debt += bd_i
                    bad_d_pen += 50.0 * (bd_i / self.tvl_0)

                # Close liquidated cohort
                self.collateral[i] = 0.0
                self.debt[i] = 0.0

        # Surviving cohorts keep their collateral & accrued debt
        survive_mask = ~liq_mask
        self.debt[survive_mask] = debt_minus[survive_mask]

        # Optional post-liquidation refill toward initial cohort ETH
        if self.refill_rate > 0.0:
            self.collateral = self.collateral + self.refill_rate * (self.c_init - self.collateral)

        # 4. End-of-Day Settlement
        churn_pen = 0.05 * abs(lr_t - self.lr_prev)
        reward = yield_rew - (liq_pen + e_pen + bad_d_pen) - churn_pen
        self.buffer = self.buffer + fee_inc + penalty_captured - bad_debt

        self.lr_prev = lr_t
        self.t += 1

        terminated = False
        truncated = False
        if self.buffer < 0.0:
            reward -= 10.0
            terminated = True
        elif self.t >= self.max_steps:
            truncated = True

        obs = self._get_obs()
        info = {
            "lr": lr_t,
            "fee_inc": fee_inc,
            "yield_rew": yield_rew,
            "liq_pen": liq_pen,
            "e_pen": e_pen,
            "bad_d_pen": bad_d_pen,
            "churn_pen": churn_pen,
            "penalty_captured": penalty_captured,
            "bad_debt": bad_debt,
            "liquidated_debt": liquidated_debt,
            "buffer": self.buffer,
            "total_debt": float(np.sum(self.debt)),
        }
        return obs, float(reward), terminated, truncated, info


def run_sandbox_check() -> None:
    """Quick deterministic sanity test: calm 10 days -> sudden -35% ETH crash -> recovery."""
    prices = np.full((1, 366), 3000.0, dtype=np.float32)
    prices[0, 10:15] = [2700.0, 2350.0, 1950.0, 1900.0, 2100.0]  # sharp crash
    prices[0, 15:] = 2200.0

    env = SkyLendingEnv(price_paths=prices, seed=42)
    obs, info = env.reset(options={"path_idx": 0})
    print(f"[RESET] tvl_0=${info['tvl_0']:,.0f}, initial_obs={np.round(obs, 4)}")

    total_reward = 0.0
    for day in range(25):
        # Test a static loose action (a = -0.5 -> targets LR ~ 1.475)
        obs, r, terminated, truncated, step_info = env.step(action=-0.5)
        total_reward += r
        if day in (0, 9, 10, 11, 12, 13, 24) or terminated:
            print(
                f"Day {day + 1:2d} | P=${prices[0, day + 1]:6.0f} | LR={step_info['lr']:.3f} "
                f"| LiqDebt=${step_info['liquidated_debt']:10,.0f} | BadDebt=${step_info['bad_debt']:9,.0f} "
                f"| Buffer=${step_info['buffer']:10,.0f} | r={r:+.4f}"
            )
        if terminated or truncated:
            print(f"Episode ended early (terminated={terminated}, truncated={truncated})")
            break

    print(f"[DONE] 25-day cumulative reward = {total_reward:+.4f}")


if __name__ == "__main__":
    run_sandbox_check()