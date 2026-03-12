"""
prediction_dashboard.py
-----------------------
Standalone prediction simulation panel.

Runs its OWN internal simulation so it is completely self-contained
and can be launched separately or alongside app.py.

Panels:
  ① Short-Term Return forecast  (Model 2 — Ridge + XGBoost ensemble)
  ② OFI Pressure forecast       (Model 3 — XGBoost regressor)
  ③ Monte Carlo fan chart        (200 paths, Hawkes + GBM)
  ④ Hawkes intensity trace       (live order-arrival rate)
  ⑤ Rolling retrain log          (when models retrained + accuracy)

Run standalone:
  streamlit run prediction_dashboard.py

Or import build_prediction_section() into app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import time
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from collections import deque

from engine.order_book      import LimitOrderBook, Order
from engine.matching_engine import MatchingEngine
from simulations.order_flow  import OrderFlowGenerator, SimConfig, AgentMix
from features.metrics       import MetricsEngine
from ml.prediction_engine   import PredictionEngine, PredictionEngineConfig
from ml.hawkes              import AdaptiveHawkes, HawkesParams

#----------------------
#  THEME
#----------------------
BG     = "#0d1117"
PANEL  = "#161b22"
BORDER = "#30363d"
TEXT   = "#e6edf3"
DIM    = "#8b949e"
BLUE   = "#58a6ff"
GREEN  = "#39d353"
RED    = "#ff4d4d"
YELLOW = "#e3b341"
PURPLE = "#bc8cff"
CYAN   = "#79c0ff"

def _rgba(hex_color, alpha):
    """Convert hex color + alpha (0-255 int or 0x hex) to rgba string for Plotly."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha/255:.3f})"

#----------------------
#  STANDALONE PAGE CONFIG  (only applied when run directly)
#----------------------
def _setup_page():
    st.set_page_config(
        page_title="Prediction Engine — LOB",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(f"""
    <style>
      .stApp {{ background:{BG}; color:{TEXT}; }}
      section[data-testid="stSidebar"] {{ background:{PANEL}; }}
      #MainMenu,footer,header {{ visibility:hidden; }}
      .stSlider label {{ color:{DIM}!important; font-size:12px!important; }}
    </style>""", unsafe_allow_html=True)

#----------------------
#  SIMULATION HELPERS  (own sim, independent of app.py)
#----------------------
def _build_sim(vol=0.002, arr=5.0, qty=50.0, seed=42):
    cfg = SimConfig(seed=seed, n_steps=99999, base_price=100.0,
                    volatility=vol, arrival_rate=arr, max_order_size=qty,
                    spread_target=0.10)
    lob = LimitOrderBook()
    fg  = OrderFlowGenerator(cfg)
    fg.seed_book(lob)
    return dict(lob=lob, engine=MatchingEngine(lob), flow_gen=fg,
                metrics=MetricsEngine(vol_window=20), cfg=cfg,
                rng=np.random.default_rng(seed+7),
                mid=cfg.base_price, price_hist=[], pending=[], t=0)


def _run_tick(sim, hawkes: AdaptiveHawkes):
    lob, eng, fg = sim["lob"], sim["engine"], sim["flow_gen"]
    met, cfg, rng = sim["metrics"], sim["cfg"], sim["rng"]
    t = sim["t"] + 1; sim["t"] = t

    # GBM
    shock = rng.normal(0, cfg.volatility)
    sim["mid"] = max(sim["mid"] * (1 + shock), cfg.tick_size)
    sim["price_hist"].append(sim["mid"])

    # Re-seed if crossed
    if (lob.spread() or 0) <= 0:
        fg.seed_book_at(lob, sim["mid"])

    # Prune stale orders
    alive = []
    for (pa, oid) in sim["pending"]:
        if t - pa >= 30 and rng.random() < 0.8:
            lob.cancel_order(oid)
        else:
            alive.append((pa, oid))
    sim["pending"] = alive

    # Hawkes-modulated order arrivals
    n_orders = hawkes.sample_tick(rng)
    for _ in range(n_orders):
        agents = fg._agents
        agent  = rng.choice(agents, p=fg._weights)
        orders = agent.generate(t, lob, sim["mid"], sim["price_hist"], cfg, rng)
        for o in orders:
            eng.place_limit_order(o)
            sim["pending"].append((t, o.order_id))

    # Random market order
    slip = 0.0
    if rng.random() < 0.30:
        side = rng.choice(["bid", "ask"])
        qty  = rng.uniform(1, cfg.max_order_size * 0.5)
        o    = Order(side, 0.0, qty, t, "market")
        rep  = eng.execute_market_buy(o) if side == "ask" else eng.execute_market_sell(o)
        slip = rep.slippage_bps
        if len(sim["price_hist"]) >= 2:
            dp = sim["price_hist"][-1] - sim["price_hist"][-2]
            met.record_impact(dp, qty if side == "ask" else -qty)

    met.record_slippage(slip)
    m = met.compute(t, lob)
    hawkes.update_ofi(m.ofi)
    return m


#----------------------
#  CHART BUILDERS
#----------------------

def chart_mc_fan(mc: dict, price_history: list) -> go.Figure:
    """Monte Carlo fan chart with percentile bands + sample paths."""
    if not mc or "p50" not in mc:
        return None

    horizon = mc["horizon"]
    ticks   = list(range(horizon))
    p5, p25, p50, p75, p95 = mc["p5"], mc["p25"], mc["p50"], mc["p75"], mc["p95"]
    paths   = mc["paths"]

    fig = go.Figure()

    # ── 95% confidence band ──────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=ticks + ticks[::-1],
        y=list(p95) + list(p5[::-1]),
        fill="toself",
        fillcolor=_rgba(BLUE, 0x0d),
        line=dict(color="rgba(0,0,0,0)"),
        name="95% band",
        showlegend=True,
        hoverinfo="skip",
    ))

    # ── 50% confidence band ──────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=ticks + ticks[::-1],
        y=list(p75) + list(p25[::-1]),
        fill="toself",
        fillcolor=_rgba(BLUE, 0x22),
        line=dict(color="rgba(0,0,0,0)"),
        name="50% band",
        showlegend=True,
        hoverinfo="skip",
    ))

    # ── Sample paths (20 random paths — not all 200) ─────────────────
    n_show = min(20, paths.shape[0])
    idx    = np.linspace(0, paths.shape[0]-1, n_show, dtype=int)
    for i in idx:
        fig.add_trace(go.Scatter(
            x=ticks, y=paths[i],
            line=dict(color=_rgba(CYAN, 0x28), width=0.8),
            showlegend=False, hoverinfo="skip",
        ))

    # ── Median path ──────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=ticks, y=p50,
        line=dict(color=BLUE, width=2.5),
        name="Median path",
    ))

    # ── Bull / bear probability annotation ──────────────────────────
    bull = mc["bull_prob"]
    bear = mc["bear_prob"]
    exp_r = mc["exp_return"]
    fig.add_annotation(
        x=horizon * 0.98, y=p95[-1],
        text=(f"<b>Bull {bull:.0%}</b>  Bear {bear:.0%}<br>"
              f"E[return] = {exp_r:+.3f}%"),
        showarrow=False,
        font=dict(color=TEXT, size=10),
        bgcolor=PANEL,
        bordercolor=BORDER,
        xanchor="right",
    )

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=320, margin=dict(l=50, r=20, t=40, b=40),
        xaxis=dict(title="Ticks ahead", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9)),
        yaxis=dict(title="Price", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9)),
        title=dict(
            text=(f"<b style='color:{TEXT}'>Monte Carlo Scenarios</b>"
                  f"  <span style='color:{DIM}'>{mc['n_paths']} paths · "
                  f"{mc['horizon']}-tick horizon · "
                  f"vol={mc['vol']:.4f}</span>"),
            font=dict(size=13, color=TEXT), x=0.01,
        ),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER,
                    font=dict(color=TEXT, size=10),
                    orientation="h", y=1.12, x=0.5, xanchor="center"),
        hovermode="x unified",
    )
    return fig


def chart_return_forecast(return_history: list) -> go.Figure:
    """
    Rolling chart of predicted vs 'realised' short-term returns.
    return_history: list of (tick, predicted_pct, actual_pct)
    """
    if len(return_history) < 3:
        return None

    hist   = list(return_history)
    ticks  = [h[0] for h in hist]
    pred   = [h[1] for h in hist]
    actual = [h[2] for h in hist]

    fig = go.Figure()

    # Actual return (shaded area)
    fig.add_trace(go.Scatter(
        x=ticks, y=actual,
        fill="tozeroy",
        fillcolor=_rgba(GREEN, 0x15) if sum(actual) >= 0 else _rgba(RED, 0x15),
        line=dict(color=DIM, width=1),
        name="Actual return",
    ))

    # Predicted return
    pred_colors = [GREEN if p >= 0 else RED for p in pred]
    fig.add_trace(go.Scatter(
        x=ticks, y=pred,
        mode="lines+markers",
        line=dict(color=YELLOW, width=2),
        marker=dict(color=pred_colors, size=4),
        name="Predicted return",
    ))

    # Zero line
    fig.add_hline(y=0, line=dict(color=BORDER, width=1, dash="dot"))

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=230, margin=dict(l=50, r=20, t=38, b=35),
        xaxis=dict(title="Tick", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9)),
        yaxis=dict(title="Return %", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9),
                   zeroline=True, zerolinecolor=BORDER),
        title=dict(
            text=f"<b style='color:{TEXT}'>Short-Term Return Forecast</b>"
                 f"  <span style='color:{DIM}'>Ridge + XGBoost ensemble</span>",
            font=dict(size=13, color=TEXT), x=0.01,
        ),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER,
                    font=dict(color=TEXT, size=10),
                    orientation="h", y=1.15),
        hovermode="x unified",
    )
    return fig


def chart_ofi_forecast(ofi_history: list) -> go.Figure:
    """
    Predicted OFI vs actual OFI over time.
    ofi_history: list of (tick, predicted_ofi, actual_ofi)
    """
    if len(ofi_history) < 3:
        return None

    hist   = list(ofi_history)
    ticks  = [h[0] for h in hist]
    pred   = [h[1] for h in hist]
    actual = [h[2] for h in hist]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Actual OFI bars
    bar_colors = [GREEN if a >= 0 else RED for a in actual]
    fig.add_trace(go.Bar(
        x=ticks, y=actual,
        marker_color=bar_colors, opacity=0.55,
        name="Actual OFI",
    ), secondary_y=False)

    # Predicted OFI line
    fig.add_trace(go.Scatter(
        x=ticks, y=pred,
        line=dict(color=PURPLE, width=2.5),
        name="Predicted OFI",
    ), secondary_y=False)

    # Pressure signal dots
    pressure_y = [15 if p >= 0 else -15 for p in pred]
    pressure_c = [GREEN if p >= 0 else RED for p in pred]
    fig.add_trace(go.Scatter(
        x=ticks, y=pressure_y,
        mode="markers",
        marker=dict(color=pressure_c, size=5, symbol="diamond"),
        name="Pressure signal",
    ), secondary_y=True)

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=230, margin=dict(l=50, r=50, t=38, b=35),
        xaxis=dict(title="Tick", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9)),
        yaxis=dict(title="OFI", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9),
                   zeroline=True, zerolinecolor=BORDER),
        yaxis2=dict(title="Pressure", tickfont=dict(color=DIM, size=8),
                    range=[-50, 50], showgrid=False),
        title=dict(
            text=f"<b style='color:{TEXT}'>OFI Pressure Forecast</b>"
                 f"  <span style='color:{DIM}'>XGBoost regressor</span>",
            font=dict(size=13, color=TEXT), x=0.01,
        ),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER,
                    font=dict(color=TEXT, size=10),
                    orientation="h", y=1.15),
        barmode="overlay",
        hovermode="x unified",
    )
    return fig


def chart_hawkes_intensity(intensity_history: list) -> go.Figure:
    """Shows live Hawkes intensity λ(t) — order arrival rate over time."""
    if len(intensity_history) < 3:
        return None

    n      = len(intensity_history)
    ticks  = list(range(n))
    lam    = list(intensity_history)
    mu_line = [3.0] * n   # baseline

    fig = go.Figure()

    # Intensity fill
    fig.add_trace(go.Scatter(
        x=ticks, y=lam,
        fill="tozeroy",
        fillcolor=_rgba(CYAN, 0x1a),
        line=dict(color=CYAN, width=2),
        name="λ(t) intensity",
    ))

    # Baseline
    fig.add_trace(go.Scatter(
        x=ticks, y=mu_line,
        line=dict(color=DIM, width=1, dash="dot"),
        name="μ baseline",
        showlegend=True,
    ))

    # Highlight spikes (self-exciting events)
    spike_thresh = np.mean(lam) + np.std(lam)
    spike_x = [t for t, l in zip(ticks, lam) if l > spike_thresh]
    spike_y = [l for l in lam if l > spike_thresh]
    if spike_x:
        fig.add_trace(go.Scatter(
            x=spike_x, y=spike_y,
            mode="markers",
            marker=dict(color=RED, size=6, symbol="circle",
                        line=dict(color=_rgba(RED, 0x88), width=1)),
            name="Order cluster",
            showlegend=True,
        ))

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=200, margin=dict(l=50, r=20, t=38, b=35),
        xaxis=dict(title="Tick", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9)),
        yaxis=dict(title="λ(t)", gridcolor=BORDER,
                   tickfont=dict(color=DIM, size=9)),
        title=dict(
            text=f"<b style='color:{TEXT}'>Hawkes Process Intensity λ(t)</b>"
                 f"  <span style='color:{DIM}'>self-exciting order arrivals</span>",
            font=dict(size=13, color=TEXT), x=0.01,
        ),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER,
                    font=dict(color=TEXT, size=10),
                    orientation="h", y=1.15),
        hovermode="x unified",
    )
    return fig


#----------------------
#  PREDICTION PANEL CARDS
#----------------------

def _card(label, value, sub, color, glow=False):
    shadow = f"box-shadow:0 0 20px {color}33;" if glow else ""
    return f"""
    <div style="background:{PANEL};border:1px solid {color};border-radius:10px;
                padding:16px;text-align:center;{shadow}position:relative;overflow:hidden;">
      <div style="position:absolute;top:0;left:0;right:0;height:2px;
                  background:linear-gradient(90deg,transparent,{color},transparent)"></div>
      <div style="font-size:10px;font-weight:700;letter-spacing:1.5px;
                  text-transform:uppercase;color:{DIM};margin-bottom:4px">{label}</div>
      <div style="font-size:28px;font-weight:900;font-family:'Courier New',monospace;
                  color:{color};text-shadow:0 0 12px {color}88">{value}</div>
      <div style="font-size:10px;color:{DIM};margin-top:3px">{sub}</div>
    </div>"""


def render_prediction_cards(ret_pred: dict, ofi_pred: dict, mc: dict):
    """Render the top summary cards for the prediction panel."""
    # Return card
    ret_pct = ret_pred.get("return_pct", 0.0)
    ret_sig = ret_pred.get("signal", "—")
    ret_col = GREEN if ret_pct > 0 else (RED if ret_pct < 0 else YELLOW)
    ret_html = _card("Short-Term Return",
                     f"{ret_pct:+.4f}%",
                     ret_sig,
                     ret_col,
                     glow=abs(ret_pct) > 0.01)

    # OFI card
    ofi_p    = ofi_pred.get("ofi_pred", 0.0)
    pressure = ofi_pred.get("pressure", "—")
    mag      = ofi_pred.get("magnitude", "low")
    ofi_col  = GREEN if ofi_p > 0 else (RED if ofi_p < 0 else YELLOW)
    ofi_html = _card("OFI Forecast",
                     f"{ofi_p:+.1f}",
                     f"{pressure} pressure · {mag}",
                     ofi_col,
                     glow=(mag == "high"))

    # Monte Carlo card
    if mc:
        bull  = mc.get("bull_prob", 0.5)
        bear  = mc.get("bear_prob", 0.5)
        exp_r = mc.get("exp_return", 0.0)
        mc_col = GREEN if bull > 0.55 else (RED if bear > 0.55 else YELLOW)
        mc_html = _card("MC Bull/Bear",
                        f"{'🐂' if bull>bear else '🐻'} {max(bull,bear):.0%}",
                        f"E[ret]={exp_r:+.3f}%  ·  {mc.get('n_paths',0)} paths",
                        mc_col,
                        glow=abs(bull - bear) > 0.2)
    else:
        mc_html = _card("Monte Carlo", "—", "warming up...", DIM)

    return f"""
    <div style="display:grid;grid-template-columns:repeat(3,1fr);
                gap:12px;margin-bottom:16px">
      {ret_html}{ofi_html}{mc_html}
    </div>"""


#----------------------
#  PREDICTION ENGINE HEADER UI
#----------------------

def prediction_engine_ui():
    """Premium-looking header block for the prediction engine description."""
    st.markdown(
        """
        <style>
        .engine-container {
            background-color: #0e1117;
            border: 1px solid #30363d;
            border-left: 5px solid #ff4b4b;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.3);
            margin-bottom: 24px;
        }
        .engine-title {
            color: #ffffff;
            font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
        }
        .engine-description {
            color: #8b949e;
            font-size: 16px;
            line-height: 1.6;
            margin-bottom: 18px;
        }
        .pill-container {
            margin-top: 4px;
        }
        .tech-pill {
            display: inline-block;
            background: rgba(255, 75, 75, 0.08);
            color: #ff4b4b;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            margin-right: 8px;
            margin-bottom: 6px;
            border: 1px solid rgba(255, 75, 75, 0.3);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            white-space: nowrap;
        }
        .highlight {
            color: #58a6ff;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="engine-container">
            <div class="engine-title">
                🧠 Prediction Simulation Engine
            </div>
            <div class="engine-description">
                This engine runs a synthetic limit order book simulation powered by a
                <span class="highlight">Hawkes process</span> that models clustered order arrivals —
                the self-exciting bursts observed in high-volatility markets.
                It streams live microstructure features (OFI, spread, depth imbalance)
                into an <span class="highlight">ML prediction pipeline</span> to forecast returns,
                order-flow pressure, and Monte Carlo price scenarios, while retraining on a
                rolling window so the regime adapts as the simulated market evolves.
                The simulation is designed to preserve latency, slippage, and liquidity
                constraints consistent with high-frequency trading environments.
            </div>
            <div class="pill-container">
                <span class="tech-pill">Hawkes Process</span>
                <span class="tech-pill">OFI Pressure</span>
                <span class="tech-pill">Monte Carlo</span>
                <span class="tech-pill">Rolling Window</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


#----------------------
#  MAIN SECTION  (called from app.py OR run standalone)
#----------------------

def build_prediction_section(standalone: bool = False):
    """
    Renders the full prediction simulation section.
    Call this from app.py to embed, or run standalone.
    """
    if standalone:
        _setup_page()

    prediction_engine_ui()

    # ── Session state ─────────────────────────────────────────────────
    prefix = "pred_"   # namespace to avoid collision with main sim
    defaults = dict(
        running=False,
        sim=None,
        engine=None,
        hawkes=None,
        metrics_hist=deque(maxlen=500),
        return_hist=deque(maxlen=150),   # (tick, pred_pct, actual_pct)
        ofi_hist=deque(maxlen=150),      # (tick, pred_ofi, actual_ofi)
        mc_result={},
        last_ret_pred={},
        last_ofi_pred={},
        tick=0,
    )
    for k, v in defaults.items():
        key = prefix + k
        if key not in st.session_state:
            st.session_state[key] = v

    def gs(k): return st.session_state[prefix + k]
    def ss(k, v): st.session_state[prefix + k] = v

    # ── Controls ──────────────────────────────────────────────────────
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)
    with ctrl_col1:
        p_vol   = st.slider("Volatility", 0.0005, 0.050, 0.005, 0.0005,
                            key="p_vol",
                            help="Per-tick price shock magnitude. Higher = wilder price swings. 0.005 is moderate.")
    with ctrl_col2:
        p_speed = st.slider("Speed", 1, 15, 6, key="p_speed",
                            help="Simulation ticks per second. Higher = faster animation but heavier CPU load.")
    with ctrl_col3:
        p_paths = st.slider("MC Paths", 50, 200, 100, 5, key="p_paths",
                            help="Number of Monte Carlo simulation paths. More paths = smoother probability bands.")
    with ctrl_col4:
        p_horizon = st.slider("MC Horizon", 10, 150, 25, 5, key="p_horizon",
                              help="How many ticks ahead to project. Longer horizon = wider uncertainty bands.")

    b1, b2, b3 = st.columns(3)
    p_start = b1.button("▶ Start Prediction Sim", use_container_width=True, key="p_start")
    p_stop  = b2.button("⏹ Stop",                use_container_width=True, key="p_stop")
    p_reset = b3.button("↺ Reset",               use_container_width=True, key="p_reset")

    # ── Init / Reset ──────────────────────────────────────────────────
    if p_reset or gs("sim") is None:
        sim = _build_sim(vol=p_vol, seed=int(time.time()) % 999)
        hw  = AdaptiveHawkes(HawkesParams(mu=3.0, alpha=0.5, beta=1.4))
        eng = PredictionEngine(PredictionEngineConfig(
            retrain_every=50,
            window=200,
            mc_paths=p_paths,
            mc_horizon=p_horizon,
        ))
        ss("sim",    sim)
        ss("hawkes", hw)
        ss("engine", eng)
        ss("running", False)
        ss("tick", 0)
        ss("metrics_hist", deque(maxlen=500))
        ss("return_hist",  deque(maxlen=150))
        ss("ofi_hist",     deque(maxlen=150))
        ss("mc_result",    {})
        ss("last_ret_pred", {})
        ss("last_ofi_pred", {})

    if p_start: ss("running", True)
    if p_stop:  ss("running", False)

    # ── Placeholders ──────────────────────────────────────────────────
    cards_ph    = st.empty()
    retrain_ph  = st.empty()

    mc_ph       = st.empty()

    row2_l, row2_r = st.columns(2)
    with row2_l:
        ret_ph  = st.empty()
    with row2_r:
        ofi_ph  = st.empty()

    hawkes_ph   = st.empty()
    p_status_ph = st.empty()

    # ── Static render ─────────────────────────────────────────────────
    _render_count = [0]   # mutable counter — increments each call for unique keys

    def _render():
        _render_count[0] += 1
        rc = _render_count[0]   # unique suffix per call within this Streamlit run

        eng = gs("engine")
        cards_ph.markdown(
            render_prediction_cards(
                gs("last_ret_pred"), gs("last_ofi_pred"), gs("mc_result")
            ),
            unsafe_allow_html=True,
        )

        fig_mc = chart_mc_fan(gs("mc_result"), [])
        if fig_mc: mc_ph.plotly_chart(fig_mc, use_container_width=True,
                                      config={"displayModeBar": False},
                                      key=f"pred_mc_fan_{rc}")

        fig_r = chart_return_forecast(list(gs("return_hist")))
        if fig_r: ret_ph.plotly_chart(fig_r, use_container_width=True,
                                      config={"displayModeBar": False},
                                      key=f"pred_return_forecast_{rc}")

        fig_o = chart_ofi_forecast(list(gs("ofi_hist")))
        if fig_o: ofi_ph.plotly_chart(fig_o, use_container_width=True,
                                      config={"displayModeBar": False},
                                      key=f"pred_ofi_forecast_{rc}")

        hw = gs("hawkes")
        if hw:
            fig_h = chart_hawkes_intensity(hw.intensity_history[-150:])
            if fig_h: hawkes_ph.plotly_chart(fig_h, use_container_width=True,
                                             config={"displayModeBar": False},
                                             key=f"pred_hawkes_intensity_{rc}")

        if eng and eng.trained:
            m = eng.train_meta
            retrain_ph.markdown(
                f"<p style='color:{DIM};font-size:11px'>"
                f"Last retrain @ tick {m.get('tick','—')} &nbsp;|&nbsp; "
                f"Return model MAE={m.get('return',{}).get('mae','—')} "
                f"R²={m.get('return',{}).get('r2','—')} &nbsp;|&nbsp; "
                f"OFI model MAE={m.get('ofi',{}).get('mae','—')} "
                f"R²={m.get('ofi',{}).get('r2','—')}"
                f"</p>",
                unsafe_allow_html=True,
            )

    _render()


    # ── Live loop ─────────────────────────────────────────────────────
    if gs("running"):
        sim    = gs("sim")
        hw     = gs("hawkes")
        eng    = gs("engine")
        mh     = gs("metrics_hist")
        ret_h  = gs("return_hist")
        ofi_h  = gs("ofi_hist")
        delay  = 1.0 / p_speed
        refresh_every = max(1, 15 - p_speed)

        for _ in range(350):
            if not gs("running"):
                break

            m = _run_tick(sim, hw)
            mh.append(m.to_dict())
            tick = sim["t"]
            ss("tick", tick)

            # Update prediction engine
            records = list(mh)
            retrained = eng.update(records, tick)

            # Store predictions alongside actuals for chart
            ret_pred = eng.return_pred
            ofi_pred = eng.ofi_pred
            mc_res   = eng.mc_result

            ss("last_ret_pred", ret_pred)
            ss("last_ofi_pred", ofi_pred)
            ss("mc_result",     mc_res)

            # Actual values for comparison (current tick)
            prev_mid = records[-2]["mid_price"] if len(records) > 1 else 0
            if prev_mid > 0:
                actual_ret = m.mid_price / prev_mid - 1
            else:
                actual_ret = 0.0
            actual_ret_pct = actual_ret * 100

            if ret_pred:
                ret_h.append((tick,
                               ret_pred.get("return_pct", 0.0),
                               round(actual_ret_pct, 5)))
            if ofi_pred:
                ofi_h.append((tick,
                               ofi_pred.get("ofi_pred", 0.0),
                               m.ofi))

            if tick % refresh_every == 0:
                _render()
                p_status_ph.markdown(
                    f"<p style='color:{DIM};font-size:11px'>"
                    f"● PRED SIM &nbsp;|&nbsp; Tick {tick} "
                    f"&nbsp;|&nbsp; λ(t)={hw.current_intensity:.2f} "
                    f"&nbsp;|&nbsp; Branching ratio={hw.branching_ratio():.2f} "
                    f"{'&nbsp;|&nbsp; 🔄 Retrained' if retrained else ''}"
                    f"</p>",
                    unsafe_allow_html=True,
                )

            time.sleep(delay / refresh_every)

        if gs("running"):
            st.rerun()

    else:
        p_status_ph.markdown(
            f"<p style='color:{DIM};font-size:11px'>"
            f"⏸ Paused — press ▶ Start Prediction Sim</p>",
            unsafe_allow_html=True,
        )


#----------------------
#  STANDALONE ENTRY POINT
#----------------------
if __name__ == "__main__":
    build_prediction_section(standalone=True)