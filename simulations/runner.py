"""
simulations/runner.py

Sim loop: GBM drift → agents → market orders → liquidity shocks → pruning

--------------------
Ties together: LOB + MatchingEngine + OrderFlowGenerator + MetricsEngine.

At each tick:
  1. Drift mid-price (GBM-like)
  2. Optionally trigger a liquidity shock
  3. Agents generate limit orders → placed in LOB
  4. Random market order arrives (configurable probability)
  5. Metrics computed and appended to history
  6. Old stale orders pruned (cancellations)

            Price drift
                 ↓
            Liquidity shock (rare)
                 ↓
            Agents place limit orders
                 ↓
            Market orders arrive
                 ↓
            Metrics computed
                 ↓
            Old orders cancelled

            Outputs a CSV with one row per tick.
"""

import csv
import os
import numpy as np
from pathlib import Path

from engine.order_book import LimitOrderBook, Order
from engine.matching_engine import MatchingEngine
from simulations.order_flow import OrderFlowGenerator, SimConfig
from features.metrics import MetricsEngine


class Simulator:

    # Builds the market components
    # Runs the synthetic trading simulation
    # Tracks prices and metrics
    # Saves output data

    def __init__(self, cfg: SimConfig, output_dir: str = "data"):
        self.cfg         = cfg
        self.lob         = LimitOrderBook()
        self.engine      = MatchingEngine(self.lob)
        self.flow_gen    = OrderFlowGenerator(cfg)
        self.metrics_eng = MetricsEngine(vol_window=20)
        self.output_dir  = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.rng          = np.random.default_rng(cfg.seed + 1)
        self._price_hist: list[float] = []
        self._mid_price   = cfg.base_price

        # Cancellation tracking: (timestamp_added, order_id) per agent
        self._pending_orders: list[tuple[int, int]] = []

    # ------------------------------------------------------------------ #
    #  Public                                                              #
    # ------------------------------------------------------------------ #
    # the main function that actually runs the market simulation.
    # It starts the simulation, runs it step-by-step, prints progress, and saves the results to a CSV file.

    # This is the main entry point.  ==> Public API (run())

    def run(self, output_filename: str = "lob_simulation.csv") -> Path:
        cfg = self.cfg
        print(f"[Simulator] Starting. Steps={cfg.n_steps}, Base price={cfg.base_price}")

        # Seed the book with initial orders
        self.flow_gen.seed_book(self.lob)

        for t in range(1, cfg.n_steps + 1):
            self._step(t)                   # This performs one simulation step.

            # Inside _step() typically happens:

            # generate new orders
            # add orders to book
            # match orders
            # update price
            # update metrics           
            # cancel orders

            if t % 50 == 0:             # This prints status updates every 50 steps.
                m = self.metrics_eng.history()[-1]
                print(
                    f"  t={t:4d} | mid={m.mid_price:.4f} | "
                    f"spread={m.spread_bps:.2f}bps | "
                    f"OFI={m.ofi:+.1f} | "
                    f"DI={m.depth_imbalance:+.3f}"
                )

        out_path = self.output_dir / output_filename
        self._write_csv(out_path)
        print(f"\n[Simulator] Done. Output → {out_path}")
        return out_path

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #
    # These methods are not meant to be called outside the class. They are helper functions used only by the class itself.

    def _step(self, t: int) -> None:            # One market tick
        cfg = self.cfg

        # 1. Update mid-price with GBM drift
        self._mid_price = self._drift_price(self._mid_price, cfg.volatility)
        self._price_hist.append(self._mid_price)

        # 2. Re-seed if book is empty or crossed
        sprd = self.lob.spread()
        if sprd is None or sprd <= 0:
            self.flow_gen.seed_book_at(self.lob, self._mid_price)

        # 3. Liquidity shock (rare event — 1% chance per tick)
        if self.rng.random() < 0.01:
            self._trigger_liquidity_shock(t)

        # 4. Prune stale limit orders (simulate cancellations)
        self._prune_old_orders(t, max_age=30)

        # 5. Generate and place agent limit orders
        new_orders = self.flow_gen.step(t, self.lob, self._mid_price, self._price_hist)
        for order in new_orders:
            self.engine.place_limit_order(order)
            self._pending_orders.append((t, order.order_id))

        # 6. Random market order (30% chance each tick)
        slippage_bps = 0.0
        if self.rng.random() < 0.30:
            slippage_bps = self._execute_random_market_order(t)

        # 7. Record metrics
        self.metrics_eng.record_slippage(slippage_bps)
        self.metrics_eng.compute(t, self.lob)

    def _drift_price(self, price: float, volatility: float) -> float:
        """Geometric Brownian Motion step."""
        shock = self.rng.normal(0, volatility)
        return max(price * (1 + shock), self.cfg.tick_size)

    def _execute_random_market_order(self, t: int) -> float:
        """Execute a random-sized market buy or sell. Returns slippage in bps."""
        cfg = self.cfg
        side = self.rng.choice(["bid", "ask"])
        qty  = self.rng.uniform(1, cfg.max_order_size * 0.5)
        order = Order(side, 0.0, qty, t, "market_participant")

        if side == "ask":   # buy order consumes asks
            report = self.engine.execute_market_buy(order)
        else:               # sell order consumes bids
            report = self.engine.execute_market_sell(order)

        # Record price impact for Kyle's lambda
        if len(self._price_hist) >= 2:
            dp = self._price_hist[-1] - self._price_hist[-2]
            signed_vol = qty if side == "ask" else -qty
            self.metrics_eng.record_impact(dp, signed_vol)

        return report.slippage_bps

    def _trigger_liquidity_shock(self, t: int) -> None:
        """
        Simulate a liquidity collapse:
        Cancel a random fraction (30-70%) of orders on one side.
        """
        side      = self.rng.choice(["bid", "ask"])
        frac      = self.rng.uniform(0.3, 0.7)
        book_side = self.lob._bids if side == "bid" else self.lob._asks

        if not book_side:
            return

        # Collect all order IDs from that side
        all_ids = [
            o.order_id
            for q in book_side.values()
            for o in q
        ]
        n_cancel = int(len(all_ids) * frac)
        to_cancel = self.rng.choice(all_ids, size=n_cancel, replace=False)
        for oid in to_cancel:
            self.lob.cancel_order(int(oid))

    def _prune_old_orders(self, t: int, max_age: int) -> None:
        """Cancel limit orders older than max_age ticks (simulate cancellations)."""
        still_alive = []
        for (placed_at, oid) in self._pending_orders:
            if t - placed_at >= max_age:
                # 80% chance of cancellation per aged order
                if self.rng.random() < 0.8:
                    self.lob.cancel_order(oid)
                    continue
            still_alive.append((placed_at, oid))
        self._pending_orders = still_alive

    def _write_csv(self, path: Path) -> None:
        records = self.metrics_eng.to_records()
        if not records:
            print("[Simulator] No records to write.")
            return

        fieldnames = list(records[0].keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        print(f"[Simulator] Wrote {len(records)} rows, {len(fieldnames)} columns.")


                    # run()
                    #    ↓
                    # seed order book
                    #    ↓
                    # for each tick
                    #    ↓
                    #     update price
                    #     remove stale orders
                    #     generate new orders
                    #     execute trades
                    #     trigger shocks
                    #     compute metrics
                    #    ↓
                    # save results

"""
The file defines a Simulator class that runs a synthetic financial market simulation using a limit order book (LOB).
It initializes the main components: LimitOrderBook, MatchingEngine, OrderFlowGenerator, and MetricsEngine.
The run() method executes the simulation for a number of time steps (ticks), calling _step() each tick and periodically printing market statistics.
In each _step() the simulator updates the price (GBM drift), generates agent limit orders, executes random market orders, simulates liquidity shocks, cancels stale orders, and records metrics.
Metrics like mid-price, spread, order flow imbalance, and depth imbalance are collected at every tick.
After the simulation finishes, the results are saved to a CSV file with one row per tick.

✅ In one sentence:
This code simulates a simplified electronic financial market with a limit order book, generating orders, executing trades, tracking market metrics, and exporting the results.
"""