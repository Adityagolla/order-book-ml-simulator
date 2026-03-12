"""
ml/prediction_engine.py

The 3 model Orchestrator
-----------------------
Three-model prediction engine:

  Model 1  (existing)  : Direction classifier  Up / Neutral / Down
  Model 2  (NEW)       : Short-Term Return regressor  → next-tick Δprice %
  Model 3  (NEW)       : OFI forecaster  → next-tick signed order flow

  Monte Carlo          : N scenario paths of future mid-price using
                         GBM + Hawkes arrival process + rolling vol

  Rolling retraining   : models retrain on a sliding window of the last
                         W ticks so they adapt to regime changes

All models share the same feature matrix from ml/features.py.
"""

import numpy as np
import pandas as pd
from typing import List, Optional
from dataclasses import dataclass, field

from sklearn.linear_model  import Ridge
from sklearn.ensemble      import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline      import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics       import mean_absolute_error, r2_score

try:
    import xgboost as xgb
    _XGB = True
except ImportError:
    _XGB = False

from ml.features import engineer, FEATURE_COLS
from ml.hawkes   import AdaptiveHawkes, HawkesParams


#----------------------
#  RETURN REGRESSOR  (Model 2)
#----------------------

class ReturnModel:
    """
    Predicts next-tick mid-price percentage return.
    Uses Ridge regression as base + XGBoost as enhancement.
    Returns ensemble average.
    """

    def __init__(self, window: int = 200):
        self.window  = window
        self.trained = False
        self.ridge   = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=1.0)),
        ])
        if _XGB:
            self.xgb = xgb.XGBRegressor(
                n_estimators=80, max_depth=3,
                learning_rate=0.08, subsample=0.8,
                verbosity=0, random_state=42,
            )
        else:
            self.xgb = GradientBoostingRegressor(
                n_estimators=80, max_depth=3,
                learning_rate=0.08, subsample=0.8,
                random_state=42,
            )
        self.meta: dict = {}

    def train(self, records: List[dict]) -> dict:
        # Rolling window
        window_records = records[-self.window:] if len(records) > self.window else records
        df = engineer(window_records)
        if len(df) < 40:
            return {"error": "insufficient data"}

        # Target: next-tick return (already encoded as mid_return_1 shifted)
        X   = df[FEATURE_COLS].values
        y   = df["mid_return_1"].shift(-1).dropna().values
        X   = X[:len(y)]

        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        self.ridge.fit(X_tr, y_tr)
        self.xgb.fit(X_tr, y_tr)
        self.trained = True

        # Ensemble on validation
        pred_r = self.ridge.predict(X_val)
        pred_x = self.xgb.predict(X_val)
        pred   = 0.4 * pred_r + 0.6 * pred_x

        mae = mean_absolute_error(y_val, pred)
        r2  = r2_score(y_val, pred)
        self.meta = dict(mae=round(mae, 6), r2=round(r2, 4),
                         n=len(X_tr), window=self.window)
        return self.meta

    def predict(self, records: List[dict]) -> dict:
        """Returns predicted next-tick return and direction signal."""
        if not self.trained or len(records) < 8:
            return {"return_pct": 0.0, "signal": "—", "confidence": 0.0}

        df = engineer(records[-self.window:])
        if df.empty:
            return {"return_pct": 0.0, "signal": "—", "confidence": 0.0}

        x = df.iloc[[-1]][FEATURE_COLS].values
        r = float(self.ridge.predict(x)[0])
        g = float(self.xgb.predict(x)[0])
        ret = 0.4 * r + 0.6 * g

        signal = "▲ Up" if ret > 1e-5 else ("▼ Down" if ret < -1e-5 else "◆ Flat")

        # Pseudo-confidence: how far from zero relative to recent volatility
        recent = engineer(records[-30:]) if len(records) >= 30 else engineer(records)
        vol    = recent["mid_return_1"].std() if not recent.empty else 1e-4
        conf   = min(abs(ret) / (vol + 1e-9) / 3.0, 1.0)

        return {
            "return_pct": round(ret * 100, 5),   # as percentage
            "signal":     signal,
            "confidence": round(conf, 3),
            "ridge":      round(r * 100, 5),
            "xgb":        round(g * 100, 5),
        }


#----------------------
#  OFI FORECASTER  (Model 3)
#----------------------

class OFIModel:
    """
    Predicts next-tick OFI (Order Flow Imbalance).
    OFI > 0 → buy pressure incoming
    OFI < 0 → sell pressure incoming

    Uses a GBM regressor.  OFI is the most forward-looking signal
    in the LOB because it leads price by 1-3 ticks.
    """

    def __init__(self, window: int = 200):
        self.window  = window
        self.trained = False
        if _XGB:
            self.model = xgb.XGBRegressor(
                n_estimators=100, max_depth=4,
                learning_rate=0.07, subsample=0.8,
                verbosity=0, random_state=0,
            )
        else:
            self.model = GradientBoostingRegressor(
                n_estimators=100, max_depth=4,
                learning_rate=0.07, subsample=0.8,
                random_state=0,
            )
        self.scaler = StandardScaler()
        self.meta: dict = {}

    def train(self, records: List[dict]) -> dict:
        window_records = records[-self.window:] if len(records) > self.window else records
        df = engineer(window_records)
        if len(df) < 40:
            return {"error": "insufficient data"}

        X   = df[FEATURE_COLS].values
        # Target: next-tick OFI
        y   = df["ofi"].shift(-1).dropna().values
        X   = X[:len(y)]

        X_s = self.scaler.fit_transform(X)
        X_tr, X_val, y_tr, y_val = train_test_split(X_s, y, test_size=0.2, random_state=0)

        self.model.fit(X_tr, y_tr)
        self.trained = True

        pred = self.model.predict(X_val)
        mae  = mean_absolute_error(y_val, pred)
        r2   = r2_score(y_val, pred)
        self.meta = dict(mae=round(mae, 2), r2=round(r2, 4), n=len(X_tr))
        return self.meta

    def predict(self, records: List[dict]) -> dict:
        """Returns predicted next-tick OFI and pressure signal."""
        if not self.trained or len(records) < 8:
            return {"ofi_pred": 0.0, "pressure": "—", "magnitude": "low"}

        df = engineer(records[-self.window:])
        if df.empty:
            return {"ofi_pred": 0.0, "pressure": "—", "magnitude": "low"}

        x     = df.iloc[[-1]][FEATURE_COLS].values
        x_s   = self.scaler.transform(x)
        pred  = float(self.model.predict(x_s)[0])

        # Classify pressure
        recent_ofi_std = df["ofi"].std() if not df.empty else 100
        mag_thresh     = recent_ofi_std * 0.5

        pressure  = "BUY" if pred > 0 else "SELL"
        magnitude = "high" if abs(pred) > mag_thresh else "low"

        return {
            "ofi_pred":  round(pred, 2),
            "pressure":  pressure,
            "magnitude": magnitude,
            "pct_of_std": round(abs(pred) / (recent_ofi_std + 1e-9), 2),
        }


#----------------------
#  MONTE CARLO SCENARIO ENGINE
#----------------------

@dataclass
class MCConfig:
    n_paths:    int   = 200      # number of scenario paths
    horizon:    int   = 30       # ticks ahead to simulate
    vol_window: int   = 20       # ticks for rolling vol estimate
    seed:       int   = 99


class MonteCarloEngine:
    """
    Generates N price paths forward using:
      - GBM with rolling realized volatility
      - Hawkes-modulated jump arrivals (order clustering)
      - Regime-conditional drift (OFI-informed)

    Output: price matrix (n_paths × horizon) + percentile bands
    """

    def __init__(self, cfg: MCConfig = None):
        self.cfg    = cfg or MCConfig()
        self.hawkes = AdaptiveHawkes(HawkesParams(mu=3.0, alpha=0.5, beta=1.4))

    def run(self, records: List[dict]) -> dict:
        """
        records: recent metric dicts
        Returns dict with paths, bands, stats
        """
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)

        if len(records) < cfg.vol_window:
            return {}

        # Extract current state
        recent = [r for r in records if r.get("mid_price", 0) > 0]
        if not recent:
            return {}

        current_mid = recent[-1]["mid_price"]

        # Rolling vol from recent returns
        mids    = np.array([r["mid_price"] for r in recent[-cfg.vol_window:]
                            if r["mid_price"] > 0])
        if len(mids) < 3:
            return {}
        returns = np.diff(mids) / mids[:-1]
        vol     = float(np.std(returns))
        vol     = max(vol, 0.0002)   # floor

        # OFI-informed drift — capped so it doesn't overwhelm vol
        recent_ofi  = np.mean([r.get("ofi", 0) for r in recent[-5:]])
        ofi_drift   = np.sign(recent_ofi) * min(abs(recent_ofi) / 50000, vol * 0.4)

        # Update Hawkes OFI
        self.hawkes.update_ofi(recent_ofi)

        # ── Simulate paths ────────────────────────────────────────────
        paths = np.zeros((cfg.n_paths, cfg.horizon))
        paths[:, 0] = current_mid

        for t in range(1, cfg.horizon):
            # GBM base shocks
            gbm_shocks = rng.normal(ofi_drift, vol, cfg.n_paths)

            # Hawkes-modulated jump component
            n_arrivals  = self.hawkes.sample_tick(rng)
            if n_arrivals > 0:
                # Jump impact: random direction, magnitude proportional to arrivals
                jump_paths = rng.choice(cfg.n_paths,
                                        size=min(n_arrivals * 5, cfg.n_paths),
                                        replace=False)
                jump_mag   = rng.normal(0, vol * 1.5, len(jump_paths))
                gbm_shocks[jump_paths] += jump_mag

            paths[:, t] = paths[:, t-1] * (1 + gbm_shocks)
            # Floor at tick size
            paths[:, t] = np.maximum(paths[:, t], 0.01)

        # ── Compute percentile bands ──────────────────────────────────
        p5   = np.percentile(paths, 5,  axis=0)
        p25  = np.percentile(paths, 25, axis=0)
        p50  = np.percentile(paths, 50, axis=0)
        p75  = np.percentile(paths, 75, axis=0)
        p95  = np.percentile(paths, 95, axis=0)

        # Expected range at horizon end
        final = paths[:, -1]
        bull_prob  = float(np.mean(final > current_mid))
        bear_prob  = float(np.mean(final < current_mid))
        exp_return = float(np.mean((final - current_mid) / current_mid) * 100)

        return {
            "paths":       paths,          # (n_paths × horizon)
            "p5":          p5,
            "p25":         p25,
            "p50":         p50,
            "p75":         p75,
            "p95":         p95,
            "current_mid": current_mid,
            "vol":         round(vol, 6),
            "drift":       round(ofi_drift, 6),
            "bull_prob":   round(bull_prob, 3),
            "bear_prob":   round(bear_prob, 3),
            "exp_return":  round(exp_return, 4),
            "horizon":     cfg.horizon,
            "n_paths":     cfg.n_paths,
        }


#----------------------
#  ROLLING RETRAIN ORCHESTRATOR
#----------------------

@dataclass
class PredictionEngineConfig:
    retrain_every: int = 50      # ticks between retrains
    window:        int = 200     # rolling window for training
    mc_paths:      int = 200
    mc_horizon:    int = 30

class PredictionEngine:
    """
    Orchestrates all three models + Monte Carlo.
    Call .update(records) every tick — it handles retraining automatically.
    """

    def __init__(self, cfg: PredictionEngineConfig = None):
        self.cfg            = cfg or PredictionEngineConfig()
        self.return_model   = ReturnModel(window=self.cfg.window)
        self.ofi_model      = OFIModel(window=self.cfg.window)
        self.mc_engine      = MonteCarloEngine(
            MCConfig(n_paths=self.cfg.mc_paths, horizon=self.cfg.mc_horizon)
        )
        self._last_trained  = 0
        self._tick          = 0
        self.trained        = False

        # Latest results
        self.return_pred:   dict = {}
        self.ofi_pred:      dict = {}
        self.mc_result:     dict = {}
        self.train_meta:    dict = {}

    # ── Public API ────────────────────────────────────────────────────

    def update(self, records: List[dict], tick: int) -> bool:
        """
        Call once per tick. Returns True if models were retrained.
        """
        self._tick = tick
        retrained  = False

        should_train = (
            len(records) >= 80 and
            tick - self._last_trained >= self.cfg.retrain_every
        )

        if should_train:
            self._train(records)
            retrained = True

        if self.trained:
            self.return_pred = self.return_model.predict(records)
            self.ofi_pred    = self.ofi_model.predict(records)

        # MC runs every tick (fast numpy ops)
        if len(records) >= 10:
            self.mc_result = self.mc_engine.run(records)

        return retrained

    def _train(self, records: List[dict]):
        r_meta = self.return_model.train(records)
        o_meta = self.ofi_model.train(records)
        self._last_trained = self._tick
        self.trained       = True
        self.train_meta    = {"return": r_meta, "ofi": o_meta,
                              "tick": self._tick}