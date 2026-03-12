"""
ml/features.py
--------------
Feature engineering for next-tick price direction prediction.

Input  : list of metric dicts (from MetricsEngine.to_records() or CSV)
Output : (X DataFrame, y Series)  ready for XGBoost

Features built
--------------
Raw                 : ofi, spread_bps, depth_imbalance, realized_vol,
                      kyle_lambda, last_slippage_bps,
                      bid_ask_vol_ratio, vol_imbalance

Lagged (t-1, t-2)   : ofi, spread_bps, depth_imbalance, ofi_delta

Rolling (5-tick)    : ofi_mean, spread_mean, di_mean, ofi_std

Momentum            : mid_return_1, mid_return_3, mid_return_5

Label               : direction  {+1=Up, 0=Neutral, -1=Down}
                      based on next-tick mid-price change vs threshold
"""

import numpy as np
import pandas as pd
from typing import List


# ── Labelling threshold ──────────────────────────────────────────────
# A move is "Up" / "Down" only if it exceeds this fraction of mid price
DIRECTION_THRESHOLD = 0.0002   # 2 bps — tunable


def engineer(records: List[dict], threshold: float = DIRECTION_THRESHOLD) -> pd.DataFrame:
    """
    Takes raw metric records, returns a DataFrame with features + label.
    Rows with NaN (due to lags/rolling) are dropped automatically.
    """
    df = pd.DataFrame(records).copy()

    # ── Guard: drop zero mid-price rows ─────────────────────────────
    df = df[df["mid_price"] > 0].reset_index(drop=True)

    # ── Raw features ─────────────────────────────────────────────────
    df["bid_ask_vol_ratio"] = (
        df["total_bid_vol"] / (df["total_ask_vol"] + 1e-9)
    )
    df["vol_imbalance"] = (
        (df["total_bid_vol"] - df["total_ask_vol"]) /
        (df["total_bid_vol"] + df["total_ask_vol"] + 1e-9)
    )
    df["spread_x_ofi"] = df["spread_bps"] * df["ofi"]   # interaction term

    # ── Mid-price returns ────────────────────────────────────────────
    df["mid_return_1"] = df["mid_price"].pct_change(1)
    df["mid_return_3"] = df["mid_price"].pct_change(3)
    df["mid_return_5"] = df["mid_price"].pct_change(5)

    # ── Lagged features ──────────────────────────────────────────────
    for col in ["ofi", "spread_bps", "depth_imbalance", "realized_vol"]:
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag2"] = df[col].shift(2)

    df["ofi_delta"]      = df["ofi"] - df["ofi"].shift(1)
    df["spread_delta"]   = df["spread_bps"] - df["spread_bps"].shift(1)

    # ── Rolling statistics (5-tick window) ───────────────────────────
    for col in ["ofi", "spread_bps", "depth_imbalance"]:
        df[f"{col}_roll5_mean"] = df[col].rolling(5).mean()
        df[f"{col}_roll5_std"]  = df[col].rolling(5).std()

    df["vol_roll5_mean"] = df["realized_vol"].rolling(5).mean()

    # ── Label: next-tick direction ───────────────────────────────────
    next_mid    = df["mid_price"].shift(-1)
    ret_next    = (next_mid - df["mid_price"]) / df["mid_price"]

    df["direction"] = 0   # Neutral default
    df.loc[ret_next >  threshold, "direction"] =  1   # Up
    df.loc[ret_next < -threshold, "direction"] = -1   # Down

    # ── Drop NaN rows (from lags, rolling, label shift) ──────────────
    df = df.dropna().reset_index(drop=True)

    return df


# Column groups for convenience
FEATURE_COLS = [
    # raw
    "ofi", "spread_bps", "depth_imbalance", "realized_vol",
    "kyle_lambda", "last_slippage_bps",
    "bid_ask_vol_ratio", "vol_imbalance", "spread_x_ofi",
    # returns
    "mid_return_1", "mid_return_3", "mid_return_5",
    # lags
    "ofi_lag1", "ofi_lag2",
    "spread_bps_lag1", "spread_bps_lag2",
    "depth_imbalance_lag1", "depth_imbalance_lag2",
    "realized_vol_lag1", "realized_vol_lag2",
    "ofi_delta", "spread_delta",
    # rolling
    "ofi_roll5_mean", "ofi_roll5_std",
    "spread_bps_roll5_mean", "spread_bps_roll5_std",
    "depth_imbalance_roll5_mean", "depth_imbalance_roll5_std",
    "vol_roll5_mean",
]

LABEL_COL = "direction"
LABEL_MAP = {-1: "Down", 0: "Neutral", 1: "Up"}
LABEL_COLORS = {-1: "#ff4d4d", 0: "#e3b341", 1: "#39d353"}