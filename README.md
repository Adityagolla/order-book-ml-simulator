# 📊 3D Order Book Liquidity Engine

> A live **market microstructure simulation** + **ML prediction dashboard** built in Python and Streamlit. Simulates a synthetic limit order book (LOB) driven by a Hawkes process, streams live microstructure signals, and runs a 3-model ML pipeline to forecast returns, OFI pressure, and Monte Carlo price scenarios in real time.

---

## 🖥️ Dashboard 1 — 3D Order Book Visualization

```bash
streamlit run app.py
```

<img src="docs/liquidity order book.png" width="800">

This is the main dashboard. It renders a live **3D glowing bid/ask surface** built from the order book's depth history. As the simulation runs, you watch liquidity build and collapse across price levels and time, with each surface lit in neon green (bids) and neon red (asks). A rotating camera gives it a real-time cinematic feel.

**What's on this tab:**
- **3D Surface / Ladder toggle** — switch between the full volumetric view and a real DOM (Depth of Market) horizontal bar ladder
- **5 Metric Cards** — Mid Price, Spread (bps), OFI, Slippage, Depth Imbalance — all updating live
- **ML Prediction card** — direction signal (▲ Up / ▼ Down / ◆ Neutral) with confidence % and probability bars for all 3 classes
- **Signal History chart** — scatter plot of every ML prediction over time, colored by direction
- **Mid Price / OFI / Spread charts** — rolling microstructure charts in the bottom row

**Sidebar controls:** Volatility, Order Arrival Rate, Max Order Size, Speed, Agent Mix weights, View Mode, ML retrain frequency.

---

### 🤖 ML Prediction Panel (inside Tab 1)

<img src="docs/Screenshot 2026-03-12 233452.png" width="800">

This is the live ML prediction block embedded at the bottom of Tab 1. It shows the XGBoost direction classifier (`ml/model.py` → `DirectionModel`) running in real time. The large card on the left shows the **predicted next-tick direction** (`◆ NEUTRAL` in the example above) with confidence percentage and a probability breakdown bar for each of the 3 classes — Up, Neutral, and Down. The **ML Signal History** scatter chart on the right logs every prediction over time, with dot size proportional to confidence, so you instantly see when the model starts committing to strong directional bets. Below are the rolling **Mid Price**, **Spread (bps)**, and **Order Flow Imbalance** charts from `features/metrics.py`.

---

### ⚙️ ML Sidebar Controls

<img src="docs/Screenshot 2026-03-12 233525.png" width="300">

The sidebar ML panel (bottom of the left sidebar in `app.py`) gives you live control over the `DirectionModel`. The **"Enable live prediction"** checkbox toggles whether the model runs predictions every refresh cycle. **"Retrain every N ticks"** is the `ml_train_every` session state variable — the model will automatically retrain on a rolling window of recent metrics every 50 ticks (configurable from 30–200). The **"⚡ Train Now"** button triggers an immediate manual retrain via `train_model()`. After each train, the sidebar shows the **Last accuracy** score from the validation split (e.g. 89.8%).



## 🧠 Dashboard 2 — ML Prediction Engine

```bash
streamlit run prediction_dashboard.py
```

<img src="docs/prediction engine.png" width="800">

A standalone self-contained simulation panel focused entirely on the ML pipeline. It runs its own internal simulation (independent of `app.py`) so it can be launched on its own without any shared state.

**What's on this panel:**
- **Summary Cards** — Short-Term Return forecast, OFI Pressure forecast, Monte Carlo Bull/Bear probability
- **Short-Term Return Forecast chart** — predicted % return (Ridge + XGBoost ensemble) vs actual return each tick
- **OFI Pressure chart** — predicted OFI vs actual OFI, with buy/sell pressure signal markers
- **Monte Carlo Fan chart** — 200 forward price paths with p5/p25/p50/p75/p95 percentile bands and bull/bear annotation
- **Hawkes Intensity λ(t) trace** — live plot of order arrival rate, with spike markers for clustering events
- **Retrain log** — shows last retrain tick, Return model MAE + R², OFI model MAE + R²

**Models:**

| # | Task | Architecture |
|---|---|---|
| Model 1 | Direction: Up / Neutral / Down | XGBoost classifier (120 trees, depth 4) |
| Model 2 | Next-tick return (%) | Ridge + XGBoost 40/60 ensemble |
| Model 3 | Next-tick OFI (order flow pressure) | XGBoost regressor |

All models retrain on a rolling 200-tick window and auto-retrain every 50 ticks.

---

## 🏗️ Architecture

```
Order Book Liquidity Engine
├── app.py                      # Main dashboard (3D surface + ML tab)
├── prediction_dashboard.py     # Standalone prediction panel
│
├── engine/
│   ├── order_book.py           # Limit Order Book (price-time priority)
│   └── matching_engine.py      # Order matching: limit & market orders, slippage
│
├── simulations/
│   ├── order_flow.py           # 4-agent stochastic simulation
│   └── runner.py               # Headless batch runner
│
├── features/
│   └── metrics.py              # Live microstructure metrics (OFI, spread, vol)
│
└── ml/
    ├── features.py             # Feature engineering (lags, rolling stats)
    ├── hawkes.py               # Hawkes process + AdaptiveHawkes
    ├── model.py                # Model 1: direction classifier
    └── prediction_engine.py    # Models 2 & 3 + Monte Carlo orchestrator
```

---

## 🔬 How It Works

### Simulation — 4 Agent Types

| Agent | Strategy |
|---|---|
| **Market Maker** | Places symmetric bid/ask ladders around mid; high arrival rate |
| **Retail Trader** | Random direction, random size, Poisson arrivals |
| **Momentum Trader** | Chases recent price trends aggressively |
| **Arbitrageur** | Tightens spreads with inside limit orders when spread is wide |

### Hawkes Process

Order arrivals are modulated by an **Adaptive Hawkes Process** — a self-exciting point process:

```
λ(t) = μ + Σ α·exp(-β·(t − tᵢ))   for all past events tᵢ < t
```

`AdaptiveHawkes` dynamically scales `α` based on recent OFI magnitude — high OFI boosts self-excitation, capturing the burst dynamics of real markets.

### Monte Carlo

Generates N forward paths using GBM + Hawkes-modulated jumps + OFI-informed drift. Outputs p5–p95 bands, bull/bear probabilities, and expected return.

---

## ⚙️ Setup

```bash
git clone https://github.com/YOUR_USERNAME/order-book-liquidity.git
cd order-book-liquidity

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

---

## 🛠️ Known Issues & Fixes

These are bugs that were encountered and fixed during development:

### 1. `ValueError: Number of classes, 2, does not match size of target_names, 3`
**Where:** `ml/model.py` → `classification_report()`  
**Cause:** Early in the simulation, not all 3 direction labels (Up/Neutral/Down) appear in the validation split, so sklearn's `classification_report` gets a mismatch between the number of predicted classes and the 3 `target_names`.  
**Fix:** Explicitly pass `labels=[0, 1, 2]` and `zero_division=0` to force the report to always include all 3 classes:
```python
report = classification_report(
    y_val, y_pred,
    labels=[0, 1, 2],
    target_names=["Down", "Neutral", "Up"],
    output_dict=True,
    zero_division=0,
)
```

---

### 2. `StreamlitDuplicateElementId: There are multiple plotly_chart elements with the same auto-generated ID`
**Where:** `prediction_dashboard.py` → `_render()` function  
**Cause:** Streamlit auto-generates element IDs based on chart content/type. When `_render()` is called repeatedly inside the simulation loop, charts with matching data produce the same ID and clash.  
**Fix:** Add a unique `key=` argument to each `plotly_chart` call:
```python
mc_ph.plotly_chart(fig_mc, use_container_width=True, key="pred_mc_fan")
ret_ph.plotly_chart(fig_r,  use_container_width=True, key="pred_return_forecast")
ofi_ph.plotly_chart(fig_o,  use_container_width=True, key="pred_ofi_forecast")
hawkes_ph.plotly_chart(fig_h, use_container_width=True, key="pred_hawkes_intensity")
---

### 3. `StreamlitDuplicateElementKey: multiple elements with the same key='pred_hawkes_intensity'`
**Where:** `prediction_dashboard.py` → `_render()` function  
**Cause:** After adding static `key=` strings to fix issue #2, `_render()` is called **twice** in the same Streamlit script run — once on the initial static render and again inside the 350-tick simulation loop. Identical string keys clash across both calls.  
**Fix:** Use a mutable closure counter so every call to `_render()` generates a unique key suffix:
```python
_render_count = [0]   # defined outside _render(), shared across calls

def _render():
    _render_count[0] += 1
    rc = _render_count[0]
    ...
    mc_ph.plotly_chart(fig_mc, key=f"pred_mc_fan_{rc}")
    ret_ph.plotly_chart(fig_r,  key=f"pred_return_forecast_{rc}")
    ofi_ph.plotly_chart(fig_o,  key=f"pred_ofi_forecast_{rc}")
    hawkes_ph.plotly_chart(fig_h, key=f"pred_hawkes_intensity_{rc}")
```

---

### 4. `TypeError: unsupported operand type(s) for +: 'int' and 'str'`
**Where:** `app.py` → `build_ladder()` → `fig.add_hline()`  
**Cause:** The `y` argument was passed a formatted string `f"{mid:.4f}"`. Plotly's internal `_mean()` helper tries to do `sum(x)` arithmetic on it, which fails with `int + str`.  
**Fix:** Pass `y=mid` directly as a float — Plotly handles the categorical y-axis mapping internally:
```python
# Before (broken):
fig.add_hline(y=f"{mid:.4f}" if f"{mid:.4f}" in labels else labels[len(labels)//2], ...)

# After (fixed):
fig.add_hline(y=mid, ...)
```

---

## 🎛️ Configuration

| Parameter | Description | Default |
|---|---|---|
| Volatility (σ/tick) | Per-tick GBM price shock | 0.002 |
| Arrival Rate (λ) | Mean orders per tick | 5.0 |
| Max Order Size | Max single order qty | 50 |
| Speed | Ticks/second in the UI | 8 |
| Agent Mix | Weight of each agent type | 35/35/20/10% |
| ML Retrain Every | Ticks between model retrains | 50 |
| MC Paths | Monte Carlo paths | 200 |
| MC Horizon | Ticks ahead to project | 30 |

---

## 🧪 Tech Stack

| Layer | Library |
|---|---|
| UI & Dashboard | `streamlit` |
| Charts | `plotly` |
| ML Models | `xgboost`, `scikit-learn` |
| Numerics | `numpy`, `pandas` |
| Order Book | Custom (price-time priority) |

---

## 📄 License

MIT License — free to use, modify, and distribute.
