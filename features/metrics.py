"""
features/metrics.py

OFI, spread_bps, depth_imbalance, realized vol, Kyle's lambda

--------------------
Computes real-time quant microstructure metrics from LOB snapshots.

Metrics
-------
  mid_price         : (best_bid + best_ask) / 2
  spread            : best_ask - best_bid
  spread_bps        : spread / mid_price * 10_000
  total_bid_vol     : sum of all bid-side qty
  total_ask_vol     : sum of all ask-side qty
  depth_imbalance   : (bid_depth - ask_depth) / (bid_depth + ask_depth)
  ofi               : Order Flow Imbalance (delta bid vol - delta ask vol)
  realized_vol      : rolling std of mid-price returns
  kyle_lambda       : price impact per unit volume (Kyle's lambda estimate)
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from collections import deque
import numpy as np

from engine.order_book import LimitOrderBook


@dataclass
class TickMetrics:
    timestamp:       int
    mid_price:       float
    best_bid:        float
    best_ask:        float
    spread:          float
    spread_bps:      float
    total_bid_vol:   float
    total_ask_vol:   float
    depth_imbalance: float
    ofi:             float          # signed: positive = buy pressure
    realized_vol:    float          # rolling std of returns
    kyle_lambda:     float          # price impact estimate
    last_slippage_bps: float        # from most recent market order

    def to_dict(self) -> dict:
        return asdict(self)


class MetricsEngine:
    """
    Maintains state across ticks to compute running metrics.
    Call .compute() at the end of each simulation tick.
    """

    def __init__(self, vol_window: int = 20, impact_window: int = 50):
        self._vol_window    = vol_window
        self._impact_window = impact_window

        # Rolling histories
        self._mid_history:   deque[float] = deque(maxlen=vol_window + 1)
        self._bid_vol_hist:  deque[float] = deque(maxlen=2)
        self._ask_vol_hist:  deque[float] = deque(maxlen=2)

        # For Kyle's lambda: (Δprice, signed_volume) pairs
        self._impact_pairs:  deque[tuple[float, float]] = deque(maxlen=impact_window)

        self._last_slippage_bps: float = 0.0
        self._history: list[TickMetrics] = []

    # ------------------------------------------------------------------ #

    def record_slippage(self, slippage_bps: float) -> None:
        """Call this right after each market order execution."""
        self._last_slippage_bps = slippage_bps

    def record_impact(self, delta_price: float, signed_volume: float) -> None:
        """
        Record one (price change, net volume) pair for Kyle's lambda.
        signed_volume: positive = buy, negative = sell.
        """
        self._impact_pairs.append((delta_price, signed_volume))

    # ------------------------------------------------------------------ #

    def compute(self, timestamp: int, lob: LimitOrderBook) -> TickMetrics:
        snap = lob.snapshot(levels=10)

        mid   = snap["mid_price"] or 0.0
        bb    = lob.best_bid()    or 0.0
        ba    = lob.best_ask()    or 0.0
        sprd  = snap["spread"]    or 0.0
        sprd_bps = (sprd / mid * 10_000) if mid > 0 else 0.0

        bid_vol = snap["total_bid_vol"]
        ask_vol = snap["total_ask_vol"]
        di      = snap["depth_imbalance"]

        # OFI: Δbid_vol − Δask_vol
        self._bid_vol_hist.append(bid_vol)
        self._ask_vol_hist.append(ask_vol)
        if len(self._bid_vol_hist) == 2:
            ofi = (self._bid_vol_hist[-1] - self._bid_vol_hist[-2]) \
                - (self._ask_vol_hist[-1] - self._ask_vol_hist[-2])
        else:
            ofi = 0.0

        # Realized volatility (annualised-ish, but raw std is more useful here)
        self._mid_history.append(mid)
        if len(self._mid_history) >= 2:
            hist = np.array(list(self._mid_history))
            safe = np.where(hist > 0, hist, np.nan)
            returns = np.diff(safe) / safe[:-1]
            valid = returns[~np.isnan(returns)]
            realized_vol = float(np.std(valid)) if len(valid) > 1 else 0.0
        else:
            realized_vol = 0.0

        # Kyle's lambda: OLS slope of Δprice ~ signed_volume
        kyle_lambda = self._estimate_kyle_lambda()

        m = TickMetrics(
            timestamp       = timestamp,
            mid_price       = round(mid, 6),
            best_bid        = round(bb, 6),
            best_ask        = round(ba, 6),
            spread          = round(sprd, 6),
            spread_bps      = round(sprd_bps, 4),
            total_bid_vol   = round(bid_vol, 4),
            total_ask_vol   = round(ask_vol, 4),
            depth_imbalance = round(di, 6),
            ofi             = round(ofi, 4),
            realized_vol    = round(realized_vol, 8),
            kyle_lambda     = round(kyle_lambda, 8),
            last_slippage_bps = round(self._last_slippage_bps, 4),
        )
        self._history.append(m)
        self._last_slippage_bps = 0.0   # reset until next market order
        return m

    # ------------------------------------------------------------------ #

    def _estimate_kyle_lambda(self) -> float:
        """
        Kyle's lambda ≈ OLS coefficient from regressing Δprice on net volume.
        Returns 0.0 if insufficient data.
        """
        if len(self._impact_pairs) < 10:
            return 0.0
        pairs  = np.array(self._impact_pairs)
        dp     = pairs[:, 0]    # Δprice
        vol    = pairs[:, 1]    # signed volume
        var_v  = np.var(vol)
        if var_v < 1e-12:
            return 0.0
        return float(np.cov(dp, vol)[0, 1] / var_v)

    # ------------------------------------------------------------------ #

    def history(self) -> list[TickMetrics]:
        return list(self._history)

    def to_records(self) -> list[dict]:
        return [m.to_dict() for m in self._history]