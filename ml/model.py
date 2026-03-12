"""
ml/model.py
-----------
XGBoost classifier for next-tick price direction.

Workflow
--------
1. train(records)   — builds and fits the model, returns metrics
2. predict(record)  — single-tick live prediction → (label, confidence, probs)
3. save / load      — persist trained model to disk

The model is intentionally lightweight (100 trees, shallow depth) so it
can retrain live inside Streamlit without blocking the UI for more than
~0.5s on a 500-row warm-up dataset.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional

from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import LabelEncoder
from sklearn.metrics         import (classification_report,
                                     confusion_matrix,
                                     accuracy_score)
try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False

from sklearn.ensemble import GradientBoostingClassifier   # fallback

from ml.features import engineer, FEATURE_COLS, LABEL_COL, LABEL_MAP


# ── Model paths ──────────────────────────────────────────────────────
MODEL_DIR  = Path(__file__).parent / "saved"
MODEL_PATH = MODEL_DIR / "direction_model.pkl"
META_PATH  = MODEL_DIR / "model_meta.json"


class DirectionModel:
    """
    Wraps XGBoost (or sklearn GBM as fallback) for price-direction
    classification.  Labels: -1=Down, 0=Neutral, +1=Up.
    """

    def __init__(self):
        self.model      = None
        self.trained    = False
        self.classes_   = [-1, 0, 1]
        self.meta: dict = {}
        self._le        = LabelEncoder()

    # ── Training ─────────────────────────────────────────────────────

    def train(self, records: List[dict], min_rows: int = 80) -> dict:
        """
        Train on a list of metric dicts.
        Returns a dict of evaluation metrics.
        """
        df = engineer(records)

        # Need enough labelled rows
        if len(df) < min_rows:
            return {"error": f"Only {len(df)} usable rows — need {min_rows}+"}

        X = df[FEATURE_COLS].values
        y_raw = df[LABEL_COL].values

        # Encode labels to 0,1,2 for XGBoost
        self._le.fit([-1, 0, 1])
        y = self._le.transform(y_raw)

        # Use stratified split only if every class has ≥ 2 samples
        from collections import Counter
        class_counts = Counter(y)
        can_stratify = all(c >= 2 for c in class_counts.values())

        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.20, random_state=42,
            stratify=y if can_stratify else None
        )

        if _XGB_AVAILABLE:
            self.model = xgb.XGBClassifier(
                n_estimators     = 120,
                max_depth        = 4,
                learning_rate    = 0.08,
                subsample        = 0.8,
                colsample_bytree = 0.8,
                use_label_encoder= False,
                eval_metric      = "mlogloss",
                verbosity        = 0,
                random_state     = 42,
                n_jobs           = -1,
            )
        else:
            # sklearn fallback (no xgboost installed)
            self.model = GradientBoostingClassifier(
                n_estimators = 120,
                max_depth    = 4,
                learning_rate= 0.08,
                subsample    = 0.8,
                random_state = 42,
            )

        self.model.fit(X_tr, y_tr)
        self.trained = True

        # Evaluation
        y_pred  = self.model.predict(X_val)
        acc     = accuracy_score(y_val, y_pred)
        report  = classification_report(
            y_val, y_pred,
            labels=[0, 1, 2],                  # always include all 3 classes
            target_names=["Down", "Neutral", "Up"],
            output_dict=True,
            zero_division=0,                   # suppress warnings for missing classes
        )
        cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2]).tolist()

        # Feature importances
        if hasattr(self.model, "feature_importances_"):
            imp = dict(zip(FEATURE_COLS,
                           self.model.feature_importances_.tolist()))
            top5 = sorted(imp.items(), key=lambda x: -x[1])[:5]
        else:
            top5 = []

        class_dist = {
            LABEL_MAP[k]: int(np.sum(y_raw == k))
            for k in [-1, 0, 1]
        }

        self.meta = dict(
            accuracy       = round(acc, 4),
            n_train        = len(X_tr),
            n_val          = len(X_val),
            n_features     = len(FEATURE_COLS),
            class_dist     = class_dist,
            top5_features  = top5,
            confusion_matrix = cm,
            report         = report,
            backend        = "xgboost" if _XGB_AVAILABLE else "sklearn_gbm",
        )
        return self.meta

    # ── Live prediction ───────────────────────────────────────────────

    def predict(self, recent_records: List[dict]) -> dict:
        """
        Predict next-tick direction from the last N metric records.
        Needs at least 8 records for lags/rolling to be valid.

        Returns:
            {
              label      : "Up" | "Down" | "Neutral"
              direction  : +1 | -1 | 0
              confidence : float  (max class probability)
              probs      : {"Up": float, "Down": float, "Neutral": float}
              features   : dict of the feature vector used
            }
        """
        if not self.trained or self.model is None:
            return {"label": "—", "direction": 0,
                    "confidence": 0.0, "probs": {}, "features": {}}

        if len(recent_records) < 8:
            return {"label": "—", "direction": 0,
                    "confidence": 0.0, "probs": {}, "features": {}}

        df = engineer(recent_records)
        if df.empty:
            return {"label": "—", "direction": 0,
                    "confidence": 0.0, "probs": {}, "features": {}}

        # Use only the last row (most recent tick)
        row = df.iloc[[-1]][FEATURE_COLS]
        x   = row.values

        proba    = self.model.predict_proba(x)[0]   # shape (3,)
        pred_enc = int(np.argmax(proba))
        pred_raw = int(self._le.inverse_transform([pred_enc])[0])

        prob_map = {
            LABEL_MAP[int(self._le.inverse_transform([i])[0])]: float(p)
            for i, p in enumerate(proba)
        }

        return {
            "label"      : LABEL_MAP[pred_raw],
            "direction"  : pred_raw,
            "confidence" : float(np.max(proba)),
            "probs"      : prob_map,
            "features"   : row.iloc[0].to_dict(),
        }

    # ── Feature importance ────────────────────────────────────────────

    def feature_importance_df(self) -> Optional[pd.DataFrame]:
        if not self.trained or not hasattr(self.model, "feature_importances_"):
            return None
        imp = self.model.feature_importances_
        df  = pd.DataFrame({"feature": FEATURE_COLS, "importance": imp})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    # ── Persistence ───────────────────────────────────────────────────

    def save(self):
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": self.model, "le": self._le,
                         "trained": self.trained, "meta": self.meta}, f)
        with open(META_PATH, "w") as f:
            json.dump(self.meta, f, indent=2)

    def load(self) -> bool:
        if not MODEL_PATH.exists():
            return False
        try:
            with open(MODEL_PATH, "rb") as f:
                data = pickle.load(f)
            self.model   = data["model"]
            self._le     = data["le"]
            self.trained = data["trained"]
            self.meta    = data.get("meta", {})
            return True
        except Exception:
            return False