"""
simulations/order_flow.py

4 agents (MarketMaker, Retail, Momentum, Arb) with configurable mix via AgentMix

------------------------
Stochastic order flow with four configurable agent types.

Agent Types
-----------
MarketMaker   : places symmetric bid/ask around mid; high arrival rate
RetailTrader  : random direction, random size, Poisson arrivals
MomentumTrader: buys when price trending up, sells when down
Arbitrageur   : tightens spread by placing aggressive limit orders

Each agent returns an Order object (or None if it decides to sit out).
The AgentMix controls the relative weight of each agent.
"""

import numpy as np
from dataclasses import dataclass
from engine.order_book import Order, LimitOrderBook


# ------------------------------------------------------------------ #
#  Agent Configuration                                                #
# ------------------------------------------------------------------ #

@dataclass
class AgentMix:
    market_maker:    float = 0.35   # fraction of orders from each agent type
    retail_trader:   float = 0.35
    momentum_trader: float = 0.20
    arbitrageur:     float = 0.10

    def __post_init__(self):
        total = (self.market_maker + self.retail_trader
                 + self.momentum_trader + self.arbitrageur)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"AgentMix weights must sum to 1.0, got {total:.4f}")

    # The above values can change , if we change the values in the CL, using the main.py
    def as_array(self) -> np.ndarray:
        return np.array([
            self.market_maker,
            self.retail_trader,
            self.momentum_trader,
            self.arbitrageur,
        ])


@dataclass
class SimConfig:
    """Top-level knobs for the simulation."""
    seed:              int   = 42
    n_steps:           int   = 500         # total simulation ticks
    base_price:        float = 100.0       # starting mid-price
    tick_size:         float = 0.01
    volatility:        float = 0.002        # σ per step for mid-price drift
    arrival_rate:      float = 5.0         # mean orders per tick (Poisson λ)
    max_order_size:    float = 50.0        # max qty per single order
    spread_target:     float = 0.10        # market maker target half-spread
    depth_levels:      int   = 15          # how many price levels to seed
    mm_qty_per_level:  float = 20.0        # qty market maker places per level
    agent_mix:         AgentMix = None

    def __post_init__(self):
        if self.agent_mix is None:
            self.agent_mix = AgentMix()


# ------------------------------------------------------------------ #
#  Individual Agent Logic                                             #
# ------------------------------------------------------------------ #

class _BaseAgent:
    name: str = "base"

    def generate(
        self,
        timestamp: int,
        lob: LimitOrderBook,
        mid_price: float,
        price_history: list[float],
        cfg: SimConfig,
        rng: np.random.Generator,
    ) -> list[Order]:
        raise NotImplementedError


class MarketMakerAgent(_BaseAgent):
    name = "market_maker"

    def generate(self, timestamp, lob, mid_price, price_history, cfg, rng):
        orders = []
        spread = cfg.spread_target
        n = max(1, rng.poisson(3))          # place n levels on each side

        for i in range(1, n + 1):
            # Bid side
            bid_px = self._round(mid_price - i * spread, cfg.tick_size)
            qty    = rng.uniform(cfg.mm_qty_per_level * 0.5, cfg.mm_qty_per_level * 1.5)
            orders.append(Order("bid", bid_px, qty, timestamp, self.name))

            # Ask side
            ask_px = self._round(mid_price + i * spread, cfg.tick_size)
            orders.append(Order("ask", ask_px, qty, timestamp, self.name))

        return orders

    @staticmethod
    def _round(price, tick):
        return round(round(price / tick) * tick, 10)


class RetailTraderAgent(_BaseAgent):
    name = "retail_trader"

    def generate(self, timestamp, lob, mid_price, price_history, cfg, rng):
        orders = []
        n = rng.poisson(1)
        for _ in range(n):
            side  = rng.choice(["bid", "ask"])
            # Retail places limit orders randomly around mid
            offset = rng.uniform(0, cfg.spread_target * 3)
            if side == "bid":
                price = mid_price - offset
            else:
                price = mid_price + offset
            price = max(price, cfg.tick_size)
            qty   = rng.uniform(1, cfg.max_order_size * 0.4)
            orders.append(Order(side, round(price, 4), qty, timestamp, self.name))
        return orders


class MomentumTraderAgent(_BaseAgent):
    name = "momentum_trader"

    def __init__(self, lookback: int = 10):
        self.lookback = lookback

    def generate(self, timestamp, lob, mid_price, price_history, cfg, rng):
        if len(price_history) < self.lookback:
            return []

        recent = price_history[-self.lookback:]
        trend  = recent[-1] - recent[0]            # simple momentum signal
        if abs(trend) < cfg.tick_size:
            return []                               # no clear trend

        # Place aggressive limit orders in trend direction
        side  = "bid" if trend > 0 else "ask"
        qty   = rng.uniform(cfg.max_order_size * 0.3, cfg.max_order_size)
        # Momentum traders chase — price slightly inside spread
        offset = cfg.spread_target * 0.5
        if side == "bid":
            price = mid_price - offset * rng.uniform(0, 1)
        else:
            price = mid_price + offset * rng.uniform(0, 1)

        return [Order(side, round(price, 4), qty, timestamp, self.name)]


class ArbitrageurAgent(_BaseAgent):
    name = "arbitrageur"

    def generate(self, timestamp, lob, mid_price, price_history, cfg, rng):
        spread = lob.spread()
        if spread is None or spread <= cfg.spread_target * 1.5:
            return []                               # spread not wide enough to arb

        orders = []
        # Tighten the spread with inside limit orders
        half   = spread / 2
        bid_px = round(mid_price - half * 0.4, 4)
        ask_px = round(mid_price + half * 0.4, 4)
        qty    = rng.uniform(5, cfg.max_order_size * 0.3)

        orders.append(Order("bid", bid_px, qty, timestamp, self.name))
        orders.append(Order("ask", ask_px, qty, timestamp, self.name))
        return orders


# ------------------------------------------------------------------ #
#  Order Flow Generator                                               #
# ------------------------------------------------------------------ #

class OrderFlowGenerator:
    """
    Drives the simulation tick by tick.
    Returns orders to be placed each step.
    """

    _AGENT_CLASSES = [
        MarketMakerAgent,
        RetailTraderAgent,
        MomentumTraderAgent,
        ArbitrageurAgent,
    ]

    def __init__(self, cfg: SimConfig):
        self.cfg    = cfg
        self.rng    = np.random.default_rng(cfg.seed)
        self._agents = [
            MarketMakerAgent(),
            RetailTraderAgent(),
            MomentumTraderAgent(lookback=10),
            ArbitrageurAgent(),
        ]
        self._weights = cfg.agent_mix.as_array()

    # ------------------------------------------------------------------ #

    def seed_book(self, lob: LimitOrderBook) -> None:
        """Place initial limit orders to bootstrap the LOB."""
        cfg = self.cfg
        mid = cfg.base_price

        for i in range(1, cfg.depth_levels + 1):
            bid_px = round(mid - i * cfg.tick_size * 5, 4)
            ask_px = round(mid + i * cfg.tick_size * 5, 4)
            qty    = cfg.mm_qty_per_level * (1 + self.rng.exponential(0.5))

            lob.add_limit_order(Order("bid", bid_px, qty, 0, "seed"))
            lob.add_limit_order(Order("ask", ask_px, qty, 0, "seed"))

    # ------------------------------------------------------------------ #

    def seed_book_at(self, lob: LimitOrderBook, mid_price: float) -> None:
        """Re-seed the LOB around a given mid-price (used to fix crossed books)."""
        cfg = self.cfg
        for i in range(1, cfg.depth_levels + 1):
            bid_px = round(mid_price - i * cfg.tick_size * 5, 4)
            ask_px = round(mid_price + i * cfg.tick_size * 5, 4)
            qty    = cfg.mm_qty_per_level * (1 + self.rng.exponential(0.3))
            lob.add_limit_order(Order("bid", bid_px, qty, 0, "reseed"))
            lob.add_limit_order(Order("ask", ask_px, qty, 0, "reseed"))

    def step(
        self,
        timestamp: int,
        lob: LimitOrderBook,
        mid_price: float,
        price_history: list[float],
    ) -> list[Order]:
        """Generate all orders for one simulation tick."""
        cfg = self.cfg

        # Number of orders this tick (Poisson)
        n_orders = self.rng.poisson(cfg.arrival_rate)
        if n_orders == 0:
            return []

        # Pick agents for each order slot
        chosen_agents = self.rng.choice(
            self._agents,
            size=n_orders,
            p=self._weights,
        )

        orders = []
        for agent in chosen_agents:
            generated = agent.generate(
                timestamp, lob, mid_price, price_history, cfg, self.rng
            )
            orders.extend(generated)

        return orders

    def market_order(self, side: str, qty: float, timestamp: int) -> Order:
        """Convenience: create a market order (no price, consumed immediately)."""
        return Order(side, price=0.0, quantity=qty, timestamp=timestamp, agent="external")