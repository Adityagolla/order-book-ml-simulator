"""
engine/matching_engine.py

Market order execution, slippage calculation, execution reports

--------------------------
Processes market orders against the LOB.
Returns execution reports including slippage metrics.
"""

from dataclasses import dataclass, field
from engine.order_book import LimitOrderBook, Order


@dataclass
# Store the results of a single market order execution.
class ExecutionReport:
    order_id:        int
    side:            str           # 'buy' | 'sell'
    requested_qty:   float
    filled_qty:      float          # How many actually got executed, like if there are 6 nd 10 for req , only 6 got executed 
    avg_price:       float
    arrival_price:   float         # mid-price at time of order
    slippage_bps:    float         # slippage in basis points   ==> slippage = (avg_execution_price - arrival_price) / arrival_price
    # converted to bps ==> basis points, a common unit of measure in finance used to describe small percentage changes, specifically for interest rates, bond yields, and financial fees
    fills:           list[tuple[float, float]] = field(default_factory=list)
    partial:         bool = False


    # Calculates the remaining qty 
    @property
    def unfilled_qty(self) -> float:
        return self.requested_qty - self.filled_qty


class MatchingEngine:
    """
    Handles market order execution.
    Also supports limit order placement (delegates to LOB).
    """

    def __init__(self, lob: LimitOrderBook):
        self.lob = lob
        self._exec_reports: list[ExecutionReport] = []

    # ------------------------------------------------------------------ #
    #  Market Orders  ==> Buy / Sell at the market price                 #
    # ------------------------------------------------------------------ #

    def execute_market_buy(self, order: Order) -> ExecutionReport:
        arrival_price = self.lob.mid_price() or 0.0
        fills = self.lob.consume_ask_volume(order.quantity)
        return self._build_report(order, "buy", fills, arrival_price)

    def execute_market_sell(self, order: Order) -> ExecutionReport:
        arrival_price = self.lob.mid_price() or 0.0
        fills = self.lob.consume_bid_volume(order.quantity)
        return self._build_report(order, "sell", fills, arrival_price)

    # ------------------------------------------------------------------ #
    #  Limit Orders (passive placement only — no crossing check)          #
    # ------------------------------------------------------------------ #

    def place_limit_order(self, order: Order) -> None:
        self.lob.add_limit_order(order)

    def cancel_limit_order(self, order_id: int) -> bool:
        return self.lob.cancel_order(order_id)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _build_report(          # _ indicates it’s meant for internal use    ==> Functions used only by the class internally.
        self,
        order: Order,
        side: str,
        fills: list[tuple[float, float]],       # each fill touple ==> (price, quantity)
        arrival_price: float,
    ) -> ExecutionReport:           # -> = type hint for the return value of a function.
        filled_qty = sum(qty for _, qty in fills)
        if filled_qty == 0:
            avg_price = arrival_price
            slippage_bps = 0.0
        else:
            avg_price = sum(p * q for p, q in fills) / filled_qty
            # Slippage = (avg_exec - arrival) / arrival  (buy: positive is worse)
            if arrival_price > 0:
                if side == "buy":
                    slippage_bps = (avg_price - arrival_price) / arrival_price * 10_000
                else:
                    slippage_bps = (arrival_price - avg_price) / arrival_price * 10_000
            else:
                slippage_bps = 0.0

        report = ExecutionReport(
            order_id=order.order_id,
            side=side,
            requested_qty=order.quantity,
            filled_qty=filled_qty,
            avg_price=avg_price,
            arrival_price=arrival_price,
            slippage_bps=slippage_bps,
            fills=fills,
            partial=(filled_qty < order.quantity and filled_qty > 0),
        )
        self._exec_reports.append(report)       # This saves the report inside the matching engine.
        return report

    # This returns all past execution reports.
    #    [
    # report1,
    # report2,
    # report3
    # ]
    def execution_history(self) -> list[ExecutionReport]:
        return list(self._exec_reports)