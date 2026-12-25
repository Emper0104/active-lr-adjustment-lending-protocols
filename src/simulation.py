"""Geometric Brownian motion: parameter estimation and vectorized path simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import SkewStudent
TRADING_DAYS_PER_YEAR = 365


@dataclass(frozen=True)
class GBMParams:
    """Daily GBM parameters.

    ``mu`` is the arithmetic drift (expected simple return per day) and ``sigma`` the
    daily volatility. Log returns are normal with mean ``mu - sigma**2 / 2`` and
    standard deviation ``sigma``.
    """

    s0: float
    mu: float
    sigma: float
    eta: float = 5.0
    lam: float = 0

    @property
    def log_drift(self) -> float:
        return self.mu - 0.5 * self.sigma**2

    @property
    def annual_mu(self) -> float:
        return self.mu * TRADING_DAYS_PER_YEAR

    @property
    def annual_sigma(self) -> float:
        return self.sigma * np.sqrt(TRADING_DAYS_PER_YEAR)

    @classmethod
    def from_annual(cls, 
                    s0: float, 
                    annual_mu: float, 
                    annual_sigma: float, 
                    eta: float = 5.0,
                    lam: float = 0.0) -> GBMParams:
        return cls(s0=s0,
            mu=annual_mu / TRADING_DAYS_PER_YEAR,
            sigma=annual_sigma / np.sqrt(TRADING_DAYS_PER_YEAR),
            eta=eta,
            lam=lam
        )


@dataclass(frozen=True)
class SimulationConfig:
    days: int = 365
    paths: int = 10_000
    seed: int | None = 42

    def validate(self) -> None:
        if self.days <= 0:
            raise ValueError("days must be positive")
        if self.paths <= 0:
            raise ValueError("paths must be positive")


def estimate_parameters(prices: pd.Series | np.ndarray, zero_drift=False ) -> GBMParams:
    """Estimate daily GBM drift and volatility from a series of closing prices.

    Volatility is the sample standard deviation of daily log returns. The mean log
    return estimates ``mu - sigma**2 / 2``, so the arithmetic drift adds the
    variance term back.
    """
    values = pd.Series(prices).dropna().astype(float).to_numpy()
    if len(values) < 3:
        raise ValueError("at least three prices are required")
    if (values <= 0).any():
        raise ValueError("prices must be positive")

    log_returns = np.diff(np.log(values))
    sigma = float(log_returns.std(ddof=1))
    if sigma <= 0:
        raise ValueError("historical returns must have non-zero volatility")
    if zero_drift == False:    
        mu = float(log_returns.mean()) + 0.5 * sigma**2
    else:
        mu = 0.0
        
    skewt_fit = arch_model(
    log_returns * 100.0, mean="Constant", vol="Constant", dist="skewt"
    ).fit(disp="off")
    eta = float(skewt_fit.params["eta"])
    lam = float(skewt_fit.params["lambda"])
    return GBMParams(s0=float(values[-1]), 
                     mu=mu, 
                     sigma=sigma,
                     eta=eta,
                     lam=lam)


def simulate_paths(params: GBMParams, config: SimulationConfig,skewed_t:bool= False) -> np.ndarray:
    """Simulate GBM price paths.

    Returns an array of shape ``(days + 1, paths)``; row 0 is the starting price.
    The whole simulation is one draw of standard normals, a cumulative sum of log
    increments and one ``exp``, with no Python loop over days or paths.
    """
    config.validate()
    if params.s0 <= 0:
        raise ValueError("starting price must be positive")
    if params.sigma < 0:
        raise ValueError("volatility must be non-negative")

    rng = np.random.default_rng(config.seed)
    # shocks = rng.standard_normal((config.days, config.paths)) #create a matrix of shocks
    if skewed_t:
        dist = SkewStudent()
        u = rng.uniform(1e-6, 1.0 - 1e-6, size=(config.days, config.paths))
        shocks = dist.ppf(u, parameters=np.array([params.eta, params.lam], dtype=float))
    else:
        shocks = rng.standard_normal((config.days, config.paths))
    
    log_increments = params.log_drift + params.sigma * shocks #log_increments here doing math with a matrix, making it a matrix by itself

    log_paths = np.zeros((config.days + 1, config.paths)) #create a matrix of zeros
    np.cumsum(log_increments, axis=0, out=log_paths[1:]) #calculate cumsum to skip the for loop needed to calculate log return
    return params.s0 * np.exp(log_paths)


def compute_rolling_vol_paths(
    train_close: pd.Series,
    sim_prices: np.ndarray,   # shape: (n_days, n_paths), WITHOUT row 0 (s0)
    window: int = 10,         # 10 matches RL state sigma_10d; use 30 for regime vol
    days_per_year: int = 365,
) -> np.ndarray:
    """Return annualized trailing rolling vol of shape (n_paths, n_days) in float32."""
    if len(train_close) < window:
        raise ValueError(f"Need at least {window} rows in train_close for burn-in")
    _, n_paths = sim_prices.shape

    burn_in = np.broadcast_to(
        train_close.iloc[-(window+1):].to_numpy(dtype=np.float64)[:, None],
        (window+1, n_paths),
    )
    # Combined: (window + n_days, n_paths) -> log_rets: (window + n_days - 1, n_paths)
    combined = np.vstack([burn_in, sim_prices.astype(np.float64)])
    log_rets = np.diff(np.log(combined), axis=0)

    # Sliding window view: (n_days, n_paths, window)
    # Index 0 = (window - 1) historical returns + Day 1 simulated return (strictly causal)
    windows = np.lib.stride_tricks.sliding_window_view(
        log_rets, window_shape=window, axis=0
    )
    rolling_vol = windows.std(axis=-1, ddof=1) * np.sqrt(days_per_year)
    return rolling_vol.T.astype(np.float32)  # (n_paths, n_days)
