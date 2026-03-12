"""
app.py  —  3D Order Book Liquidity Engine  (Visual Edition)
-----------------------------------------------------------
Upgrades over v1:
  • Glow gradient colorscales on bid/ask surfaces (neon green / neon red)
  • Floor projection contours cast shadows under each surface
  • Auto-rotating camera when idle (JS postMessage trick via Plotly frames)
  • Zoom-triggered detail mode: wide view → zoomed → switches to
    a 2D horizontal bar "ladder" view showing individual price levels
  • Subtle mid-price vertical plane slicing the surface
  • Particle-like scatter dots on peak liquidity points

Run:
  streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import time
import math
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from collections import deque

from engine.order_book      import LimitOrderBook, Order
from engine.matching_engine import MatchingEngine
from simulations.order_flow  import OrderFlowGenerator, SimConfig, AgentMix
from features.metrics       import MetricsEngine
from ml.model               import DirectionModel
from ml.features            import LABEL_COLORS

#----------------------
#  PAGE CONFIG
#----------------------
st.set_page_config(
    page_title="3D Order Book Liquidity Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

#----------------------
#  GLOBAL THEME  (GitHub dark + neon accents)
#----------------------
BG       = "#0d1117"
PANEL    = "#161b22"
BORDER   = "#30363d"
TEXT_DIM = "#8b949e"
TEXT     = "#e6edf3"
BLUE     = "#58a6ff"
GREEN    = "#39d353"   # neon green
RED      = "#ff4d4d"   # neon red
YELLOW   = "#e3b341"

def _rgba(hex_color, alpha):
    """Convert hex color + alpha (0-255) to rgba() for Plotly."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha/255:.3f})"

st.markdown(f"""
<style>
  .stApp {{ background:{BG}; color:{TEXT}; }}
  section[data-testid="stSidebar"] {{ background:{PANEL}; }}
  div[data-testid="stSidebarContent"] * {{ color:{TEXT_DIM}; }}

  /* ── Metric cards ── */
  .mc {{
    background:{PANEL};
    border:1px solid {BORDER};
    border-radius:10px;
    padding:14px 18px;
    text-align:center;
    position:relative;
    overflow:hidden;
  }}
  .mc::before {{
    content:"";
    position:absolute; top:0; left:0; right:0; height:2px;
  }}
  .mc.blue::before  {{ background:linear-gradient(90deg,transparent,{BLUE},transparent); }}
  .mc.green::before {{ background:linear-gradient(90deg,transparent,{GREEN},transparent); }}
  .mc.red::before   {{ background:linear-gradient(90deg,transparent,{RED},transparent); }}
  .mc.yellow::before{{ background:linear-gradient(90deg,transparent,{YELLOW},transparent); }}

  .mc-lbl {{
    font-size:10px; font-weight:700; letter-spacing:1.5px;
    text-transform:uppercase; color:{TEXT_DIM}; margin-bottom:4px;
  }}
  .mc-val {{
    font-size:26px; font-weight:800;
    font-family:'Courier New',monospace;
  }}
  .mc-val.blue   {{ color:{BLUE}; }}
  .mc-val.green  {{ color:{GREEN}; text-shadow:0 0 12px {GREEN}88; }}
  .mc-val.red    {{ color:{RED};   text-shadow:0 0 12px {RED}88; }}
  .mc-val.yellow {{ color:{YELLOW}; }}

  .mc-sub {{
    font-size:10px; color:{TEXT_DIM}; margin-top:3px;
  }}

  /* ── Section headers ── */
  .sh {{
    font-size:10px; font-weight:700; letter-spacing:2px;
    text-transform:uppercase; color:{TEXT_DIM};
    border-bottom:1px solid {BORDER};
    padding-bottom:5px; margin-bottom:10px; margin-top:4px;
  }}

  /* ── View mode toggle ── */
  .view-badge {{
    display:inline-block;
    background:{PANEL};
    border:1px solid {BORDER};
    border-radius:20px;
    padding:4px 14px;
    font-size:11px;
    color:{TEXT_DIM};
    margin-bottom:8px;
  }}
  .view-badge span {{ color:{BLUE}; font-weight:700; }}

  /* Hide streamlit chrome */
  #MainMenu,footer,header {{ visibility:hidden; }}
  .stSlider label {{ color:{TEXT_DIM} !important; font-size:12px !important; }}

  /* ── ML Prediction panel ── */
  .pred-card {{
    background:{PANEL};
    border:1px solid {BORDER};
    border-radius:12px;
    padding:18px 20px;
    position:relative;
    overflow:hidden;
  }}
  .pred-card.up    {{ border-color:{GREEN}; box-shadow:0 0 18px {GREEN}22; }}
  .pred-card.down  {{ border-color:{RED};   box-shadow:0 0 18px {RED}22; }}
  .pred-card.neutral {{ border-color:{YELLOW}; }}
  .pred-dir {{
    font-size:40px; font-weight:900;
    font-family:'Courier New',monospace;
    letter-spacing:2px;
  }}
  .pred-dir.up      {{ color:{GREEN}; text-shadow:0 0 20px {GREEN}; }}
  .pred-dir.down    {{ color:{RED};   text-shadow:0 0 20px {RED}; }}
  .pred-dir.neutral {{ color:{YELLOW}; }}
  .pred-conf {{
    font-size:13px; color:{TEXT_DIM}; margin-top:4px;
  }}
  .prob-bar-wrap {{
    margin-top:10px;
  }}
  .prob-row {{
    display:flex; align-items:center; gap:8px;
    margin-bottom:5px; font-size:11px;
  }}
  .prob-label {{ color:{TEXT_DIM}; width:52px; }}
  .prob-bar-bg {{
    flex:1; background:#21262d; border-radius:4px; height:8px; overflow:hidden;
  }}
  .prob-bar-fill {{ height:100%; border-radius:4px; }}
  .prob-pct {{ color:{TEXT_DIM}; width:36px; text-align:right; }}

  .signal-dot {{
    display:inline-block;
    width:8px; height:8px;
    border-radius:50%;
    margin-right:5px;
  }}
</style>
""", unsafe_allow_html=True)

#----------------------
#  SESSION STATE
#----------------------
def _init():
    defaults = dict(
        running=False, tick=0, sim=None,
        metrics_history=deque(maxlen=300),
        depth_history=deque(maxlen=80),
        cam_angle=0.0,
        view_mode="surface",
        zoom_level=1.0,
        # ML state
        ml_model=None,
        ml_trained=False,
        ml_prediction=None,          # latest prediction dict
        ml_signal_history=deque(maxlen=120),  # (tick, direction, confidence)
        ml_train_every=50,           # retrain every N ticks
        ml_last_trained_at=0,
        ml_accuracy=None,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
_init()

#----------------------
#  SIDEBAR
#----------------------
with st.sidebar:
    st.markdown(f"<div style='color:{TEXT};font-size:16px;font-weight:700;"
                f"margin-bottom:12px'>⚙️ Simulation Controls</div>",
                unsafe_allow_html=True)

    volatility   = st.slider("Volatility (σ/tick)",   0.001, 0.010, 0.002, 0.001)
    arrival_rate = st.slider("Order Arrival Rate (λ)", 1.0,   15.0,  5.0,   0.5)
    max_qty      = st.slider("Max Order Size",         10.0,  150.0, 50.0,  5.0)
    speed        = st.slider("Simulation Speed",       1,     20,    8)

    st.markdown("---")
    st.markdown(f"<div style='color:{TEXT_DIM};font-size:12px;font-weight:700;"
                f"letter-spacing:1px'>🤖 AGENT MIX</div>", unsafe_allow_html=True)
    mm_w = st.slider("Market Maker",    0.10, 0.70, 0.35, 0.05)
    rt_w = st.slider("Retail Trader",   0.10, 0.70, 0.35, 0.05)
    mo_w = st.slider("Momentum",        0.05, 0.50, 0.20, 0.05)
    arb_w = max(0.01, round(1.0 - mm_w - rt_w - mo_w, 4))
    st.markdown(f"<small style='color:{TEXT_DIM}'>Arbitrageur: "
                f"<b style='color:{BLUE}'>{arb_w:.0%}</b> (auto)</small>",
                unsafe_allow_html=True)
    total = mm_w + rt_w + mo_w + arb_w
    mm_w, rt_w, mo_w, arb_w = mm_w/total, rt_w/total, mo_w/total, arb_w/total

    st.markdown("---")
    st.markdown(f"<div style='color:{TEXT_DIM};font-size:12px;font-weight:700;"
                f"letter-spacing:1px'>🔭 VIEW MODE</div>", unsafe_allow_html=True)
    view_mode = st.radio(
        "Select view",
        ["🌐  3D Surface", "📊  Ladder (Zoom Detail)"],
        label_visibility="collapsed",
    )
    st.session_state.view_mode = "ladder" if "Ladder" in view_mode else "surface"

    st.markdown("---")
    c1, c2 = st.columns(2)
    start_btn = c1.button("▶ Start",  use_container_width=True)
    stop_btn  = c2.button("⏹ Stop",   use_container_width=True)
    reset_btn = st.button("↺ Reset",  use_container_width=True)

    st.markdown("---")
    st.markdown(f"<div style='color:{TEXT_DIM};font-size:12px;font-weight:700;"
                f"letter-spacing:1px'>🧠 ML MODEL</div>", unsafe_allow_html=True)
    ml_enabled    = st.checkbox("Enable live prediction", value=True)
    ml_train_every = st.slider("Retrain every N ticks", 30, 200, 50, 10)
    st.session_state.ml_train_every = ml_train_every

    train_now_btn = st.button("⚡ Train Now", use_container_width=True)

    if st.session_state.ml_accuracy is not None:
        st.markdown(
            f"<div style='color:{TEXT_DIM};font-size:11px;margin-top:4px'>"
            f"Last accuracy: <b style='color:{GREEN}'>"
            f"{st.session_state.ml_accuracy:.1%}</b></div>",
            unsafe_allow_html=True,
        )

#----------------------
#  SIMULATOR FACTORY
#----------------------
def build_sim(vol, arr, qty, mm, rt, mo, arb):
    mix = AgentMix(market_maker=mm, retail_trader=rt,
                   momentum_trader=mo, arbitrageur=arb)
    cfg = SimConfig(seed=int(time.time())%9999, n_steps=99999,
                    base_price=100.0, volatility=vol,
                    arrival_rate=arr, max_order_size=qty,
                    spread_target=0.10, agent_mix=mix)
    lob = LimitOrderBook()
    fg  = OrderFlowGenerator(cfg)
    fg.seed_book(lob)
    eng = MatchingEngine(lob)
    return dict(lob=lob, engine=eng, flow_gen=fg,
                metrics=MetricsEngine(vol_window=20), cfg=cfg,
                rng=np.random.default_rng(cfg.seed+1),
                mid=cfg.base_price, price_hist=[], pending=[], t=0)

if reset_btn or st.session_state.sim is None:
    st.session_state.sim = build_sim(volatility,arrival_rate,max_qty,
                                     mm_w,rt_w,mo_w,arb_w)
    st.session_state.metrics_history.clear()
    st.session_state.depth_history.clear()
    st.session_state.tick = 0
    st.session_state.running = False
    st.session_state.cam_angle = 0.0
    st.session_state.ml_prediction = None
    st.session_state.ml_signal_history.clear()
    st.session_state.ml_trained = False
    st.session_state.ml_last_trained_at = 0

if start_btn: st.session_state.running = True
if stop_btn:  st.session_state.running = False



#----------------------
#  SIMULATION TICK
#----------------------
def run_tick(sim):
    lob,eng,fg = sim["lob"],sim["engine"],sim["flow_gen"]
    met,cfg,rng = sim["metrics"],sim["cfg"],sim["rng"]
    t = sim["t"] + 1; sim["t"] = t

    shock = rng.normal(0, cfg.volatility)
    sim["mid"] = max(sim["mid"]*(1+shock), cfg.tick_size)
    sim["price_hist"].append(sim["mid"])

    if (lob.spread() or 0) <= 0:
        fg.seed_book_at(lob, sim["mid"])

    if rng.random() < 0.01:
        _shock(lob, rng)
    _prune(lob, sim["pending"], t, rng)

    for o in fg.step(t, lob, sim["mid"], sim["price_hist"]):
        eng.place_limit_order(o)
        sim["pending"].append((t, o.order_id))

    slip = 0.0
    if rng.random() < 0.30:
        side = rng.choice(["bid","ask"])
        qty  = rng.uniform(1, cfg.max_order_size*0.5)
        o    = Order(side, 0.0, qty, t, "market")
        rep  = eng.execute_market_buy(o) if side=="ask" else eng.execute_market_sell(o)
        slip = rep.slippage_bps
        if len(sim["price_hist"]) >= 2:
            met.record_impact(sim["price_hist"][-1]-sim["price_hist"][-2],
                              qty if side=="ask" else -qty)

    met.record_slippage(slip)
    return met.compute(t, lob), lob

def _shock(lob, rng):
    side  = rng.choice(["bid","ask"])
    book  = lob._bids if side=="bid" else lob._asks
    if not book: return
    ids   = [o.order_id for q in book.values() for o in q]
    n     = int(len(ids)*rng.uniform(0.3,0.7))
    for oid in rng.choice(ids, size=n, replace=False):
        lob.cancel_order(int(oid))

def _prune(lob, pending, t, rng):
    alive = [(pa,oid) for pa,oid in pending
             if not (t-pa>=30 and rng.random()<0.8 and lob.cancel_order(oid))]
    pending.clear(); pending.extend(alive)

#----------------------
#  CHART BUILDERS
#----------------------

def _scene_axes():
    ax = dict(gridcolor="#1c2128", tickfont=dict(color=TEXT_DIM,size=9),
              backgroundcolor=BG, showbackground=True, zeroline=False)
    return ax

def build_surface_3d(depth_history, cam_angle=0.0):
    """
    Glowing bid/ask surfaces with:
      • Multi-stop neon colorscales
      • Floor projection contours (shadow effect)
      • Rotating camera
      • Mid-price vertical curtain
      • Peak-liquidity scatter dots
    """
    if len(depth_history) < 4:
        return None

    hist   = list(depth_history)
    times  = np.array([h[0] for h in hist])

    all_prices = sorted({p for _,bids,asks in hist for p,_ in bids+asks})
    if len(all_prices) < 2:
        return None

    pidx = {p:i for i,p in enumerate(all_prices)}
    prices = np.array(all_prices)
    T, P   = len(times), len(prices)

    bid_mat = np.zeros((T, P))
    ask_mat = np.zeros((T, P))
    for ti,(_, bids, asks) in enumerate(hist):
        for px,vol in bids:
            if px in pidx: bid_mat[ti, pidx[px]] = vol
        for px,vol in asks:
            if px in pidx: ask_mat[ti, pidx[px]] = vol

    fig = go.Figure()

    # ── BID surface  (neon green glow) ──────────────────────────────
    fig.add_trace(go.Surface(
        x=prices, y=times, z=bid_mat,
        colorscale=[
            [0.00, "rgba(0,0,0,0)"],
            [0.15, f"rgba(0,80,30,0.3)"],
            [0.50, f"rgba(20,180,80,0.65)"],
            [0.80, f"rgba(57,211,83,0.88)"],
            [1.00, f"rgba(100,255,130,1.0)"],
        ],
        showscale=False, name="Bids", opacity=0.88,
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.6,
                      roughness=0.3, fresnel=0.8),
        lightposition=dict(x=1, y=2, z=3),
        contours=dict(
            x=dict(show=False),
            y=dict(show=False),
            z=dict(show=True, usecolormap=True,
                   highlightcolor="#39d353",
                   project=dict(z=True),   # floor shadow ✓
                   width=1.5),
        ),
        hovertemplate="<b>BID</b><br>Price: %{x:.4f}<br>Tick: %{y}<br>Vol: %{z:.1f}<extra></extra>",
    ))

    # ── ASK surface  (neon red glow) ────────────────────────────────
    fig.add_trace(go.Surface(
        x=prices, y=times, z=ask_mat,
        colorscale=[
            [0.00, "rgba(0,0,0,0)"],
            [0.15, f"rgba(80,10,10,0.3)"],
            [0.50, f"rgba(200,50,50,0.65)"],
            [0.80, f"rgba(255,77,77,0.88)"],
            [1.00, f"rgba(255,140,140,1.0)"],
        ],
        showscale=False, name="Asks", opacity=0.88,
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.6,
                      roughness=0.3, fresnel=0.8),
        lightposition=dict(x=-1, y=2, z=3),
        contours=dict(
            x=dict(show=False),
            y=dict(show=False),
            z=dict(show=True, usecolormap=True,
                   highlightcolor="#ff4d4d",
                   project=dict(z=True),
                   width=1.5),
        ),
        hovertemplate="<b>ASK</b><br>Price: %{x:.4f}<br>Tick: %{y}<br>Vol: %{z:.1f}<extra></extra>",
    ))

    # ── Peak liquidity scatter dots ──────────────────────────────────
    # Find top-5% volume points on each side and mark them
    for mat, color, name in [
        (bid_mat, "#39d353", "Bid Peak"),
        (ask_mat, "#ff4d4d", "Ask Peak"),
    ]:
        thresh = np.percentile(mat[mat>0], 92) if mat.max()>0 else 1e9
        ti_idx, pi_idx = np.where(mat >= thresh)
        if len(ti_idx) > 0:
            fig.add_trace(go.Scatter3d(
                x=prices[pi_idx],
                y=times[ti_idx],
                z=mat[ti_idx, pi_idx],
                mode="markers",
                marker=dict(size=3.5, color=color,
                            opacity=0.9,
                            line=dict(width=0)),
                name=name,
                showlegend=False,
                hovertemplate=f"<b>{name}</b><br>Vol: %{{z:.1f}}<extra></extra>",
            ))

    # ── Mid-price vertical curtain ───────────────────────────────────
    if len(hist) > 1:
        mid_prices = []
        for _,bids,asks in hist:
            if bids and asks:
                mid_prices.append((bids[0][0] + asks[0][0]) / 2)
            elif mid_prices:
                mid_prices.append(mid_prices[-1])
            else:
                mid_prices.append(prices[len(prices)//2])

        z_top = max(bid_mat.max(), ask_mat.max()) * 1.05
        for i in range(len(times)-1):
            fig.add_trace(go.Scatter3d(
                x=[mid_prices[i], mid_prices[i+1]],
                y=[times[i], times[i+1]],
                z=[z_top*0.05, z_top*0.05],
                mode="lines",
                line=dict(color=BLUE, width=2),
                showlegend=False, hoverinfo="skip",
            ))

    # ── Rotating camera ──────────────────────────────────────────────
    r   = 1.9
    eye_x = r * math.cos(math.radians(cam_angle))
    eye_y = r * math.sin(math.radians(cam_angle))
    eye_z = 0.75

    ax = _scene_axes()
    fig.update_layout(
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        margin=dict(l=0, r=0, t=36, b=0),
        height=520,
        scene=dict(
            bgcolor=BG,
            xaxis=dict(**ax, title=dict(text="Price", font=dict(color=TEXT_DIM, size=10))),
            yaxis=dict(**ax, title=dict(text="Tick",  font=dict(color=TEXT_DIM, size=10))),
            zaxis=dict(**ax, title=dict(text="Volume",font=dict(color=TEXT_DIM, size=10))),
            camera=dict(
                eye=dict(x=eye_x, y=eye_y, z=eye_z),
                up=dict(x=0, y=0, z=1),
            ),
            aspectratio=dict(x=1.4, y=1.0, z=0.65),
        ),
        title=dict(
            text=(f"<b style='color:{TEXT}'>Liquidity Surface</b>"
                  f"  <span style='color:{GREEN}'>▮ Bids</span>"
                  f"  <span style='color:{RED}'>▮ Asks</span>"
                  f"  <span style='color:{BLUE}'>— Mid</span>"),
            font=dict(size=13, color=TEXT), x=0.01,
        ),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER,
                    font=dict(color=TEXT, size=10)),
    )
    return fig


def build_ladder(lob, last_trade_price=None):
    """
    Zoom-detail view: horizontal bar ladder showing individual price levels.
    Bids = green bars going left, Asks = red bars going right.
    Looks like a real exchange DOM (Depth of Market).
    """
    bids = lob.bid_levels(16)
    asks = lob.ask_levels(16)
    if not bids or not asks:
        return None

    # Combine and sort all levels
    bid_prices = [b[0] for b in bids]
    bid_vols   = [b[1] for b in bids]
    ask_prices = [a[0] for a in asks]
    ask_vols   = [a[1] for a in asks]

    all_levels = sorted(set(bid_prices + ask_prices), reverse=True)

    bid_map = dict(bids)
    ask_map = dict(asks)

    bid_vals, ask_vals, labels, bar_colors = [], [], [], []
    for px in all_levels:
        bv = bid_map.get(px, 0)
        av = ask_map.get(px, 0)
        bid_vals.append(-bv)    # negative = left
        ask_vals.append(av)
        labels.append(f"{px:.4f}")
        if bv > 0 and av > 0:
            bar_colors.append(YELLOW)   # spread level
        elif bv > 0:
            bar_colors.append(GREEN)
        else:
            bar_colors.append(RED)

    fig = go.Figure()

    # Ask bars (right, red)
    fig.add_trace(go.Bar(
        y=labels, x=ask_vals,
        orientation="h",
        name="Asks",
        marker=dict(
            color=[RED]*len(ask_vals),
            opacity=0.85,
            line=dict(width=0),
        ),
        hovertemplate="Ask %{y}: %{x:.1f}<extra></extra>",
    ))

    # Bid bars (left, green — negative x)
    fig.add_trace(go.Bar(
        y=labels, x=bid_vals,
        orientation="h",
        name="Bids",
        marker=dict(
            color=[GREEN]*len(bid_vals),
            opacity=0.85,
            line=dict(width=0),
        ),
        hovertemplate="Bid %{y}: %{customdata:.1f}<extra></extra>",
        customdata=[-v for v in bid_vals],
    ))

    # Mid-price line
    if bids and asks:
        mid = (bids[0][0] + asks[0][0]) / 2
        mid_label = f"{mid:.4f}"
        # For categorical y-axis, use add_shape with yref="paper" to draw a horizontal line
        # and add_annotation for the label
        fig.add_hline(
            y=mid,
            line=dict(color=BLUE, width=1.5, dash="dot"),
            annotation_text=f"  mid {mid_label}",
            annotation_font=dict(color=BLUE, size=10),
        )


    # Cumulative depth overlay
    cum_bids = np.cumsum([abs(v) for v in bid_vals])
    cum_asks = np.cumsum(ask_vals)
    max_cum  = max(cum_bids.max(), cum_asks.max(), 1)

    fig.add_trace(go.Scatter(
        y=labels, x=[-v/max_cum * max(ask_vals+[1])*0.4 for v in cum_bids],
        mode="lines", name="Cum. Bid Depth",
        line=dict(color=_rgba(GREEN, 0x88), width=1.5, dash="dot"),
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        y=labels, x=[v/max_cum * max(ask_vals+[1])*0.4 for v in cum_asks],
        mode="lines", name="Cum. Ask Depth",
        line=dict(color=_rgba(RED, 0x88), width=1.5, dash="dot"),
        hoverinfo="skip",
    ))

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        barmode="overlay",
        height=520,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(
            title="Volume", gridcolor=BORDER,
            tickfont=dict(color=TEXT_DIM, size=10),
            zeroline=True, zerolinecolor=BORDER, zerolinewidth=2,
        ),
        yaxis=dict(
            title="Price Level", gridcolor=BORDER,
            tickfont=dict(color=TEXT_DIM, size=10),
            autorange=True,
        ),
        title=dict(
            text=(f"<b style='color:{TEXT}'>Order Book Ladder</b>"
                  f"  <span style='color:{GREEN}'>▮ Bids</span>"
                  f"  <span style='color:{RED}'>▮ Asks</span>"
                  f"  <span style='color:{TEXT_DIM}'>— Cumulative depth</span>"),
            font=dict(size=13, color=TEXT), x=0.01,
        ),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER, font=dict(color=TEXT, size=10)),
        font=dict(color=TEXT_DIM),
    )
    return fig


def build_price_chart(m_hist):
    if len(m_hist) < 2: return None
    hist  = list(m_hist)
    times = [m["timestamp"] for m in hist]
    mids  = [m["mid_price"]  for m in hist]
    bids  = [m["best_bid"]   for m in hist]
    asks  = [m["best_ask"]   for m in hist]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=asks, fill=None,
        line=dict(color=_rgba(RED, 0x55), width=1), name="Ask", showlegend=False))
    fig.add_trace(go.Scatter(x=times, y=bids,
        fill="tonexty", fillcolor=_rgba(BLUE, 0x0d),
        line=dict(color=_rgba(GREEN, 0x55), width=1), name="Bid", showlegend=False))
    fig.add_trace(go.Scatter(x=times, y=mids,
        line=dict(color=BLUE, width=2),
        name="Mid",
        fill="tozeroy", fillcolor=_rgba(BLUE, 0x08)))

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=200, margin=dict(l=40,r=8,t=30,b=30),
        xaxis=dict(title="Tick", gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9)),
        yaxis=dict(title="Price", gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9)),
        title=dict(text="Mid Price", font=dict(color=TEXT,size=12), x=0.01),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER, font=dict(color=TEXT,size=9)),
        showlegend=False,
    )
    return fig


def build_ofi_chart(m_hist):
    if len(m_hist) < 2: return None
    hist   = list(m_hist)[-80:]
    times  = [m["timestamp"] for m in hist]
    ofis   = [m["ofi"] for m in hist]
    colors = [GREEN if o >= 0 else RED for o in ofis]

    fig = go.Figure(go.Bar(x=times, y=ofis, marker_color=colors,
                           marker_opacity=0.80, name="OFI"))
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=170, margin=dict(l=40,r=8,t=30,b=30),
        xaxis=dict(title="Tick", gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9)),
        yaxis=dict(gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9),
                   zeroline=True, zerolinecolor=BORDER),
        title=dict(text="Order Flow Imbalance", font=dict(color=TEXT,size=12), x=0.01),
    )
    return fig


def build_spread_chart(m_hist):
    if len(m_hist) < 2: return None
    hist   = list(m_hist)
    times  = [m["timestamp"]  for m in hist]
    spread = [m["spread_bps"] for m in hist]
    cols   = [YELLOW if s > 20 else GREEN for s in spread]

    fig = go.Figure(go.Scatter(
        x=times, y=spread,
        fill="tozeroy", fillcolor=_rgba(YELLOW, 0x18),
        line=dict(color=YELLOW, width=1.5),
    ))
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=170, margin=dict(l=40,r=8,t=30,b=30),
        xaxis=dict(title="Tick", gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9)),
        yaxis=dict(title="bps", gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9)),
        title=dict(text="Spread (bps)", font=dict(color=TEXT,size=12), x=0.01),
    )
    return fig


#----------------------
#  METRIC CARD HTML
#----------------------
def mc(label, value, color="blue", sub=""):
    return (f'<div class="mc {color}">'
            f'<div class="mc-lbl">{label}</div>'
            f'<div class="mc-val {color}">{value}</div>'
            f'<div class="mc-sub">{sub}</div>'
            f'</div>')


#----------------------
#  ML HELPERS
#----------------------

def _ensure_model():
    if st.session_state.ml_model is None:
        m = DirectionModel()
        m.load()   # load from disk if exists, else untrained
        st.session_state.ml_model = m
    return st.session_state.ml_model


def train_model():
    """Train/retrain on current metrics history. Called inline."""
    mh = list(st.session_state.metrics_history)
    if len(mh) < 80:
        return
    model = _ensure_model()
    result = model.train(mh)
    if "error" not in result:
        st.session_state.ml_trained = True
        st.session_state.ml_accuracy = result.get("accuracy")
        st.session_state.ml_last_trained_at = st.session_state.tick
        model.save()

# Manual train trigger (must be after train_model is defined)
if train_now_btn:
    with st.spinner("Training model..."):
        train_model()
    st.success(f"✅ Trained! Accuracy: {st.session_state.ml_accuracy:.1%}"
               if st.session_state.ml_accuracy else "⚠️ Need more data (80+ ticks)")


def predict_tick():
    """Run prediction on latest window. Updates ml_prediction in state."""
    mh = list(st.session_state.metrics_history)
    if len(mh) < 8:
        return
    model = _ensure_model()
    if not model.trained:
        return
    pred = model.predict(mh)
    st.session_state.ml_prediction = pred
    st.session_state.ml_signal_history.append((
        st.session_state.tick,
        pred["direction"],
        pred["confidence"],
        pred["label"],
    ))


def build_prediction_card(pred: dict) -> str:
    """Returns HTML for the big prediction card."""
    if not pred or pred.get("label") == "—":
        return (f'<div class="pred-card neutral">'
                f'<div class="mc-lbl">ML PREDICTION</div>'
                f'<div class="pred-dir neutral">—</div>'
                f'<div class="pred-conf">Waiting for model to train...</div>'
                f'</div>')

    label     = pred["label"]
    conf      = pred["confidence"]
    probs     = pred.get("probs", {})
    css_class = label.lower()

    arrow = {"Up": "▲", "Down": "▼", "Neutral": "◆"}[label]

    # Probability bars
    prob_bars = ""
    for lbl, color in [("Up", GREEN), ("Neutral", YELLOW), ("Down", RED)]:
        p   = probs.get(lbl, 0.0)
        pct = int(p * 100)
        prob_bars += (
            f'<div class="prob-row">'
            f'<div class="prob-label">{lbl}</div>'
            f'<div class="prob-bar-bg">'
            f'<div class="prob-bar-fill" style="width:{pct}%;background:{color}"></div>'
            f'</div>'
            f'<div class="prob-pct">{pct}%</div>'
            f'</div>'
        )

    return (
        f'<div class="pred-card {css_class}">'
        f'<div class="mc-lbl">🧠 ML PREDICTION — NEXT TICK</div>'
        f'<div class="pred-dir {css_class}">{arrow} {label.upper()}</div>'
        f'<div class="pred-conf">Confidence: <b>{conf:.1%}</b></div>'
        f'<div class="prob-bar-wrap">{prob_bars}</div>'
        f'</div>'
    )


def build_signal_history_chart(signal_history):
    """Scatter chart of Up/Down/Neutral signals over time."""
    if len(signal_history) < 3:
        return None

    hist   = list(signal_history)
    ticks  = [h[0] for h in hist]
    dirs   = [h[1] for h in hist]
    confs  = [h[2] for h in hist]
    labels = [h[3] for h in hist]

    color_map = {"Up": GREEN, "Down": RED, "Neutral": YELLOW}
    colors    = [color_map.get(l, BLUE) for l in labels]
    sizes     = [6 + int(c * 10) for c in confs]

    fig = go.Figure()

    # Background confidence band
    fig.add_trace(go.Scatter(
        x=ticks, y=confs,
        fill="tozeroy", fillcolor=_rgba(BLUE, 0x0a),
        line=dict(color=_rgba(BLUE, 0x33), width=1),
        name="Confidence", yaxis="y2",
        hoverinfo="skip",
    ))

    # Signal dots
    for direction, label, color in [(1,"Up",GREEN),(-1,"Down",RED),(0,"Neutral",YELLOW)]:
        idx = [i for i,d in enumerate(dirs) if d == direction]
        if not idx: continue
        fig.add_trace(go.Scatter(
            x=[ticks[i] for i in idx],
            y=[dirs[i]  for i in idx],
            mode="markers",
            marker=dict(
                color=color, size=[sizes[i] for i in idx],
                opacity=0.85,
                line=dict(color=_rgba(color, 0x44), width=1),
            ),
            name=label,
            hovertemplate=f"<b>{label}</b> | Tick %{{x}} | Conf %{{customdata:.0%}}<extra></extra>",
            customdata=[confs[i] for i in idx],
        ))

    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=PANEL,
        height=180, margin=dict(l=40,r=40,t=32,b=30),
        xaxis=dict(title="Tick", gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9)),
        yaxis=dict(
            tickvals=[-1,0,1], ticktext=["Down","Neutral","Up"],
            gridcolor=BORDER, tickfont=dict(color=TEXT_DIM,size=9),
            range=[-1.8, 1.8],
        ),
        yaxis2=dict(overlaying="y", side="right", range=[0,1.2],
                    showgrid=False, tickfont=dict(color=_rgba(BLUE, 0x88),size=8),
                    title=dict(text="conf", font=dict(color=_rgba(BLUE, 0x88),size=9))),
        title=dict(text="ML Signal History", font=dict(color=TEXT,size=12), x=0.01),
        legend=dict(bgcolor=PANEL, bordercolor=BORDER, font=dict(color=TEXT,size=10),
                    orientation="h", y=1.12, x=0.5, xanchor="center"),
        hovermode="x unified",
    )
    return fig


#----------------------
#  MAIN LAYOUT — TABBED UI
#----------------------
st.markdown(
    f"<h2 style='color:{TEXT};font-weight:800;margin-bottom:2px'>"
    f"📊 Order Book Liquidity Engine</h2>"
    f"<p style='color:{TEXT_DIM};font-size:12px;margin:0 0 12px'>Live market microstructure simulation & ML prediction</p>",
    unsafe_allow_html=True,
)

tab_3d, tab_ml = st.tabs(["📊  3D Visualization", "🧠  ML Predictions"])

#----------------------
#  TAB 1: 3D ORDER BOOK VISUALIZATION
#----------------------
with tab_3d:
    cards_ph   = st.empty()
    view_ph    = st.empty()
    main_ph    = st.empty()

    # ML prediction row (between surface and bottom charts)
    st.markdown(f"<div class='sh'>🧠 ML PREDICTION ENGINE</div>", unsafe_allow_html=True)
    ml_col_pred, ml_col_signal = st.columns([1, 2])
    with ml_col_pred:
        ml_pred_ph = st.empty()
    with ml_col_signal:
        ml_signal_ph = st.empty()

    col_l, col_r = st.columns(2)
    with col_l:
        price_ph  = st.empty()
        ofi_ph    = st.empty()
    with col_r:
        spread_ph = st.empty()

    status_ph  = st.empty()


# ── Static render helper ──────────────────────────────────────────────
def render(m=None, lob=None):
    mh = list(st.session_state.metrics_history)
    if m is None and mh:
        m = type("M", (), mh[-1])()   # dict → obj-like for compat
        m = mh[-1]

    # Cards
    if m:
        mid_v  = m["mid_price"] if isinstance(m, dict) else m.mid_price
        spd_v  = m["spread_bps"] if isinstance(m, dict) else m.spread_bps
        ofi_v  = m["ofi"] if isinstance(m, dict) else m.ofi
        slip_v = m["last_slippage_bps"] if isinstance(m, dict) else m.last_slippage_bps
        di_v   = m["depth_imbalance"] if isinstance(m, dict) else m.depth_imbalance

        ofi_color  = "green" if ofi_v >= 0 else "red"
        slip_color = "yellow" if abs(slip_v) > 5 else "blue"
        di_color   = "green" if di_v >= 0 else "red"

        cards_ph.markdown(
            f'<div style="display:grid;grid-template-columns:repeat(5,1fr);'
            f'gap:10px;margin-bottom:14px">'
            f'{mc("Mid Price", f"{mid_v:.4f}", "blue")}'
            f'{mc("Spread", f"{spd_v:.1f} bps", "yellow")}'
            f'{mc("OFI", f"{ofi_v:+.0f}", ofi_color, "buy" if ofi_v>=0 else "sell" )}'
            f'{mc("Slippage", f"{slip_v:.1f} bps", slip_color)}'
            f'{mc("Depth Imbal.", f"{di_v:+.3f}", di_color)}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # View badge
    vm = st.session_state.view_mode
    view_ph.markdown(
        f'<div class="view-badge">View: <span>{"3D Surface" if vm=="surface" else "Ladder"}</span>'
        f' &nbsp;|&nbsp; Tick {st.session_state.tick}</div>',
        unsafe_allow_html=True,
    )

    # Main chart
    if vm == "surface":
        fig = build_surface_3d(st.session_state.depth_history,
                               st.session_state.cam_angle)
        if fig:
            main_ph.plotly_chart(fig, use_container_width=True,
                                 config={"displayModeBar": True,
                                         "displaylogo": False})
    else:
        if lob is None and st.session_state.sim:
            lob = st.session_state.sim["lob"]
        if lob:
            fig = build_ladder(lob)
            if fig:
                main_ph.plotly_chart(fig, use_container_width=True,
                                     config={"displayModeBar": False})

    # Bottom charts
    if mh:
        fp = build_price_chart(mh)
        if fp: price_ph.plotly_chart(fp, use_container_width=True,
                                     config={"displayModeBar":False})
        fo = build_ofi_chart(mh)
        if fo: ofi_ph.plotly_chart(fo, use_container_width=True,
                                   config={"displayModeBar":False})
        fs = build_spread_chart(mh)
        if fs: spread_ph.plotly_chart(fs, use_container_width=True,
                                      config={"displayModeBar":False})

    # ML panel
    pred = st.session_state.ml_prediction
    ml_pred_ph.markdown(build_prediction_card(pred or {}), unsafe_allow_html=True)

    sig_hist = st.session_state.ml_signal_history
    if sig_hist:
        fig_sig = build_signal_history_chart(sig_hist)
        if fig_sig:
            ml_signal_ph.plotly_chart(fig_sig, use_container_width=True,
                                      config={"displayModeBar": False})


render()

#----------------------
#  LIVE LOOP
#----------------------
DEPTH_LEVELS = 10
CAM_STEP     = 0.8    # degrees per tick — slow rotation

if st.session_state.running:
    sim    = st.session_state.sim
    mh     = st.session_state.metrics_history
    dh     = st.session_state.depth_history
    delay  = 1.0 / speed

    refresh_every = max(1, 18 - speed)

    for _ in range(400):
        if not st.session_state.running:
            break

        m, lob = run_tick(sim)
        mh.append(m.to_dict())
        st.session_state.tick = sim["t"]

        # Advance camera
        st.session_state.cam_angle = (
            st.session_state.cam_angle + CAM_STEP
        ) % 360

        if lob.best_bid() and lob.best_ask():
            dh.append((sim["t"],
                       lob.bid_levels(DEPTH_LEVELS),
                       lob.ask_levels(DEPTH_LEVELS)))

        if sim["t"] % refresh_every == 0:
            # Auto-train every N ticks if enabled
            if (ml_enabled and
                len(st.session_state.metrics_history) >= 80 and
                sim["t"] - st.session_state.ml_last_trained_at >= st.session_state.ml_train_every):
                train_model()

            # Predict every refresh cycle
            if ml_enabled and st.session_state.ml_trained:
                predict_tick()

            render(m.to_dict(), lob)
            status_ph.markdown(
                f"<p style='color:{TEXT_DIM};font-size:11px'>"
                f"● LIVE &nbsp;|&nbsp; Tick {sim['t']} "
                f"&nbsp;|&nbsp; Mid {m.mid_price:.4f} "
                f"&nbsp;|&nbsp; Spread {m.spread_bps:.1f}bps "
                f"&nbsp;|&nbsp; Vol(20) {m.realized_vol:.5f}"
                f"</p>", unsafe_allow_html=True,
            )

        time.sleep(delay / refresh_every)

    if st.session_state.running:
        st.rerun()

else:
    status_ph.markdown(
        f"<p style='color:{TEXT_DIM};font-size:11px'>"
        f"⏸ Paused — press ▶ Start to run simulation</p>",
        unsafe_allow_html=True,
    )

#----------------------
#  TAB 2: ML PREDICTIONS DASHBOARD
#----------------------
with tab_ml:
    from prediction_dashboard import build_prediction_section
    build_prediction_section(standalone=False)