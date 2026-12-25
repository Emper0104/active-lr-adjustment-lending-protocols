import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace
import matplotlib.ticker as mticker

def percentile_chart(path, df, dates,log=False):
    p10, p50, p90 = np.percentile(path, [10, 50, 90], axis=1)
    
    fig = plt.figure(figsize=(12, 6))

    # Optional faint background paths (single muted color so bands stay crisp)
    plt.plot(dates, path[:, ::100], color="steelblue", alpha=0.05, linewidth=0.7, zorder=1)

    # P10–P90 shaded band and dashed edges
    plt.fill_between(dates, p10, p90, color="steelblue", alpha=0.22, label="P10–P90 Band", zorder=2)
    plt.plot(dates, p10, color="steelblue", linestyle="--", linewidth=1, alpha=0.8, zorder=3)
    plt.plot(dates, p90, color="steelblue", linestyle="--", linewidth=1, alpha=0.8, zorder=3)

    # Median (P50) and Actual Close on top
    plt.plot(dates, p50, color="tab:blue", linewidth=2, label="Median (P50)", zorder=4)
    plt.plot(dates, df["close"], color="black", linewidth=2, label="Actual Close", zorder=5)

    if log:    
        plt.yscale("log")
    plt.gca().yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    plt.ylabel("ETH Price (USD, log scale)")
    plt.legend()
    plt.tight_layout()
    return fig

def paths_chart(path,df,dates,log=False):
    fig = plt.figure(figsize=(12, 6))
    plt.plot(dates, path[:,:1000], alpha=0.15)
    plt.plot(dates, df['close'], color='black', linewidth=2, label='Actual Close')
    if log:
        plt.yscale('log')
    plt.legend()
    return fig
    
