"""GJR-GARCH(1,1) with optional Skewed-t, FHS, and Merton Jump-Diffusion.

Mirrors ``src/simulation.py`` conventions:
- 365-day crypto annualization (``TRADING_DAYS_PER_YEAR``)
- Zero-drift martingale option for QRM stress simulation
- Output arrays shaped ``(days + 1, paths)`` with Day 0 = ``s0`` (and causal
  1-step-ahead conditional volatility forecast at Day 0)
- Pure module: zero plotting and zero file I/O
"""

from __future__ import annotations

from dataclasses import dataclass


import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import SkewStudent

from src.simulation import SimulationConfig, TRADING_DAYS_PER_YEAR

_SCALE = 100.0  # Scale daily log returns by 100 for stable MLE in `arch`


@dataclass(frozen=True)
class GJRGARCHParams:
    """Daily GJR-GARCH(1,1) parameters in decimal return space."""

    s0: float
    mu_daily: float           # 0.0 when zero_drift=True
    omega: float              # Decimal variance intercept
    alpha: float              # Symmetric ARCH shock coefficient
    gamma: float              # Asymmetric negative-shock leverage coefficient
    beta: float               # Variance persistence coefficient
    eta: float                # Skewed-t degrees of freedom
    lam: float                # Skewed-t skewness in (-1, 1)
    var_next: float           # Causal 1-step-ahead variance forecast for Day 1
    std_resid: np.ndarray     # Historical standardized residuals z_t = r_t / sigma_t
    zero_drift: bool = True
    convergence_flag: int = 0

    @property
    def persistence(self) -> float:
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def unconditional_annual_vol(self) -> float:
        if self.persistence >= 1.0 or self.omega <= 0.0:
            return float("nan")
        uncond_var = self.omega / (1.0 - self.persistence)
        return float(np.sqrt(uncond_var * TRADING_DAYS_PER_YEAR))

    @property
    def initial_annual_vol(self) -> float:
        return float(np.sqrt(max(self.var_next, 1e-12) * TRADING_DAYS_PER_YEAR))

    def summary_dict(self) -> dict[str, float | int | bool]:
        return {
            "s0": self.s0,
            "mu_daily": self.mu_daily,
            "omega": self.omega,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "beta": self.beta,
            "persistence": self.persistence,
            "eta": self.eta,
            "lam": self.lam,
            "initial_annual_vol": self.initial_annual_vol,
            "unconditional_annual_vol": self.unconditional_annual_vol,
            "n_std_resid": int(len(self.std_resid)),
            "zero_drift": self.zero_drift,
            "convergence_flag": self.convergence_flag,
        }


@dataclass(frozen=True)
class JumpParams:
    """Daily Merton compound-Poisson jump parameters in decimal log-return space."""

    lam_daily: float          # Expected jumps per day
    mu_j: float               # Mean jump log-return size
    sigma_j: float            # Std dev of jump log-return size
    z_threshold: float = 3.5  # |z_t| threshold used to identify jumps

    @property
    def lam_annual(self) -> float:
        return self.lam_daily * TRADING_DAYS_PER_YEAR

    @property
    def kappa(self) -> float:
        """Exact jump compensator E[exp(J) - 1]."""
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0)

    def summary_dict(self) -> dict[str, float]:
        return {
            "lam_daily": self.lam_daily,
            "lam_annual": self.lam_annual,
            "mu_j": self.mu_j,
            "sigma_j": self.sigma_j,
            "z_threshold": self.z_threshold,
            "kappa": self.kappa,
        }


def _clean_prices(prices: pd.Series | np.ndarray) -> np.ndarray:
    values = pd.Series(prices).dropna().astype(float).to_numpy()
    if len(values) < 10:
        raise ValueError("Need at least 10 closing prices to fit GJR-GARCH(1,1)")
    if (values <= 0).any() or not np.all(np.isfinite(values)):
        raise ValueError("Prices must be finite and strictly positive")
    return values


def estimate_gjr_garch(
    prices: pd.Series | np.ndarray,
    zero_drift: bool = True,
) -> GJRGARCHParams:
    """Fit GJR-GARCH(1,1) with Skewed-t errors strictly on training closes."""
    values = _clean_prices(prices)
    log_rets = np.diff(np.log(values))

    if zero_drift:
        mu_daily = 0.0
    else:
        mu_daily = float(log_rets.mean() + 0.5 * log_rets.var(ddof=1))

    am = arch_model(
        log_rets * _SCALE,
        mean="Zero",
        vol="GARCH",
        p=1,
        o=1,
        q=1,
        dist="skewt",
    )
    res = am.fit(disp="off")

    omega = float(res.params["omega"]) / (_SCALE**2)
    alpha = float(res.params["alpha[1]"])
    gamma = float(res.params["gamma[1]"])
    beta = float(res.params["beta[1]"])
    eta = float(res.params["eta"])
    lam = float(res.params["lambda"])

    # Causal 1-step-ahead conditional variance forecast for Day 1 (end of train -> Day 1)
    cond_vol_train = np.asarray(res.conditional_volatility, dtype=np.float64) / _SCALE
    eps_last = float(log_rets[-1])
    var_last = float(cond_vol_train[-1] ** 2)
    ind_last = 1.0 if eps_last < 0.0 else 0.0
    var_next = omega + (alpha + gamma * ind_last) * (eps_last**2) + beta * var_last
    var_next = float(max(var_next, 1e-12))

    std_resid = np.asarray(res.std_resid, dtype=np.float64)
    std_resid = std_resid[np.isfinite(std_resid)]

    return GJRGARCHParams(
        s0=float(values[-1]),
        mu_daily=mu_daily,
        omega=omega,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        eta=eta,
        lam=lam,
        var_next=var_next,
        std_resid=std_resid,
        zero_drift=zero_drift,
        convergence_flag=int(res.convergence_flag),
    )


def estimate_jump_params(
    prices: pd.Series | np.ndarray,
    gjr_params: GJRGARCHParams,
    z_threshold: float = 3.5,
) -> JumpParams:
    """Estimate Merton jump intensity and size from GJR-GARCH standardized shocks."""
    values = _clean_prices(prices)
    log_rets = np.diff(np.log(values))
    z = gjr_params.std_resid

    if len(z) != len(log_rets):
        # Fallback alignment if arch dropped leading non-finite entries
        n = min(len(z), len(log_rets))
        z = z[-n:]
        log_rets = log_rets[-n:]

    mask = np.abs(z) > z_threshold
    n_jumps = int(mask.sum())
    lam_daily = n_jumps / len(z)

    if n_jumps >= 2:
        jump_rets = log_rets[mask]
        mu_j = float(jump_rets.mean())
        sigma_j = float(jump_rets.std(ddof=1))
    elif n_jumps == 1:
        mu_j = float(log_rets[mask][0])
        sigma_j = float(log_rets.std(ddof=1))
    else:
        mu_j = 0.0
        sigma_j = 0.0

    return JumpParams(
        lam_daily=float(lam_daily),
        mu_j=mu_j,
        sigma_j=max(sigma_j, 0.0),
        z_threshold=float(z_threshold),
    )


def simulate_gjr_garch_paths(
    params: GJRGARCHParams,
    config: SimulationConfig,
    shock_type: str = "fhs",
    jump_params: JumpParams | None = None,
    feed_jumps_into_vol: bool = False,
    remove_jumps_from_fhs: bool = True,
    vol_annual_cap: float = 3.0,
    max_abs_daily_log_ret: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate GJR-GARCH(1,1) (+ optional Merton jumps) price and vol paths.

    Parameters
    ----------
    shock_type : {"fhs", "skewt", "normal"}
        Innovation distribution for the continuous diffusion shock.
        ``"fhs"`` centers the empirical standardized residuals to zero mean and
        unit variance so zero-drift simulations do not inherit historical bull drift.
    jump_params : JumpParams | None
        Optional compound-Poisson Merton jumps layered on top of GJR-GARCH.
    feed_jumps_into_vol : bool
        If False (default), GJR-GARCH variance updates from the continuous shock
        only so rare jumps do not pin simulated volatility at extreme levels.
    remove_jumps_from_fhs : bool
        When ``shock_type="fhs"`` and ``jump_params`` is supplied, strips days
        with ``|z| > z_threshold`` from the bootstrap pool to avoid double-counting.

    Returns
    -------
    price_paths : np.ndarray, shape ``(days + 1, paths)``, dtype float64
        Row 0 equals ``params.s0``.
    cond_vol_paths : np.ndarray, shape ``(days + 1, paths)``, dtype float64
        Annualized causal conditional volatility known at Day t (before Day t+1).
    """
    config.validate()
    if shock_type not in {"fhs", "skewt", "normal"}:
        raise ValueError("shock_type must be one of {'fhs', 'skewt', 'normal'}")

    days, n_paths = config.days, config.paths
    rng = np.random.default_rng(config.seed)

    # Pre-draw all standardized shocks upfront (much faster than looping per day)
    if shock_type == "normal":
        shocks = rng.standard_normal((days, n_paths))
    elif shock_type == "skewt":
        dist = SkewStudent()
        u = rng.uniform(1e-5, 1.0 - 1e-5, size=(days, n_paths))
        shocks = dist.ppf(u, parameters=np.array([params.eta, params.lam], dtype=float))
    else:  # "fhs"
        z_pool = params.std_resid.copy()
        if jump_params is not None and remove_jumps_from_fhs:
            filtered = z_pool[np.abs(z_pool) <= jump_params.z_threshold]
            if len(filtered) >= 30:
                z_pool = filtered
        # Remove historical bull drift & standardize variance for clean GJR scaling
        z_pool = z_pool - z_pool.mean()
        z_std = float(z_pool.std(ddof=1))
        if z_std > 0:
            z_pool = z_pool / z_std
        shocks = rng.choice(z_pool, size=(days, n_paths), replace=True)

    # Pre-draw optional Merton jumps
    use_jumps = jump_params is not None and jump_params.lam_daily > 0.0
    if use_jumps:
        k_mat = rng.poisson(jump_params.lam_daily, size=(days, n_paths))
        j_mat = np.zeros((days, n_paths), dtype=np.float64)
        nz = k_mat > 0
        if np.any(nz):
            k_nz = k_mat[nz]
            j_mat[nz] = rng.normal(
                k_nz * jump_params.mu_j,
                np.sqrt(k_nz) * jump_params.sigma_j,
            )
        jump_comp = jump_params.lam_daily * jump_params.kappa
    else:
        j_mat = None
        jump_comp = 0.0

    # Variance bounds (prevent float overflow / degeneracy)
    var_min = 1e-12
    var_max = (vol_annual_cap**2) / TRADING_DAYS_PER_YEAR

    log_paths = np.zeros((days + 1, n_paths), dtype=np.float64)
    cond_vols = np.zeros((days + 1, n_paths), dtype=np.float64)

    var_t = np.full(n_paths, float(np.clip(params.var_next, var_min, var_max)), dtype=np.float64)
    cond_vols[0] = np.sqrt(var_t * TRADING_DAYS_PER_YEAR)

    omega, alpha, gamma, beta = params.omega, params.alpha, params.gamma, params.beta
    mu_daily = params.mu_daily

    for t in range(days):
        sigma_t = np.sqrt(var_t)
        eps_diff = sigma_t * shocks[t]

        if use_jumps:
            j_t = j_mat[t]
            log_inc = (mu_daily - 0.5 * var_t - jump_comp) + eps_diff + j_t
            eps_for_vol = (eps_diff + j_t) if feed_jumps_into_vol else eps_diff
        else:
            log_inc = (mu_daily - 0.5 * var_t) + eps_diff
            eps_for_vol = eps_diff

        log_inc = np.clip(log_inc, -max_abs_daily_log_ret, max_abs_daily_log_ret)
        log_paths[t + 1] = log_paths[t] + log_inc

        # Causal update -> forecast of variance for Day t+1 -> t+2
        neg_ind = (eps_for_vol < 0.0).astype(np.float64)
        var_t = omega + (alpha + gamma * neg_ind) * (eps_for_vol**2) + beta * var_t
        var_t = np.clip(var_t, var_min, var_max)
        cond_vols[t + 1] = np.sqrt(var_t * TRADING_DAYS_PER_YEAR)

    price_paths = params.s0 * np.exp(log_paths)
    return price_paths, cond_vols


def filter_realized_cond_vol(
    params: GJRGARCHParams,
    prices_with_s0: pd.Series | np.ndarray,
    vol_annual_cap: float = 3.0,
) -> np.ndarray:
    """Filter an out-of-sample close series (starting at s0) with frozen GJR params.

    Returns causal annualized conditional vol aligned to ``prices_with_s0``
    (same length, ready to feed directly into RL replay on ``eth_test.parquet``).
    """
    values = _clean_prices(prices_with_s0)
    log_rets = np.diff(np.log(values))

    var_min = 1e-12
    var_max = (vol_annual_cap**2) / TRADING_DAYS_PER_YEAR

    cond_vols = np.empty(len(values), dtype=np.float32)
    var_t = float(np.clip(params.var_next, var_min, var_max))
    cond_vols[0] = np.sqrt(var_t * TRADING_DAYS_PER_YEAR)

    omega, alpha, gamma, beta = params.omega, params.alpha, params.gamma, params.beta
    for t, r_next in enumerate(log_rets):
        ind = 1.0 if r_next < 0.0 else 0.0
        var_t = float(np.clip(omega + (alpha + gamma * ind) * (r_next**2) + beta * var_t, var_min, var_max))
        cond_vols[t + 1] = np.sqrt(var_t * TRADING_DAYS_PER_YEAR)

    return cond_vols
