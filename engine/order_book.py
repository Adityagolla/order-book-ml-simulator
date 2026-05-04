"""
order_book.py

Price-time priority LOB with crossing guard, SortedDict on stdlib only

--------------------
Limit Order Book with price-time priority (FIFO).

Structure:
  bids: {price -> deque of (timestamp, order_id, quantity)}   (descending)
  asks: {price -> deque of (timestamp, order_id, quantity)}   (ascending)
"""

from collections import deque
import bisect
import itertools


# Using sorted dict cause it can be used in any environemt , nd we do not need any further installations
class SortedDict:
    """
    Minimal sorted-key dict backed by a sorted list of keys.
    Supports: __setitem__, __getitem__, __delitem__, __contains__,
              __iter__, items(), peekitem(0), keys().
    """

    def __init__(self):
        self._keys: list = []   #sorted list of keys
        self._map:  dict = {}   #actual key → value storage

    # If key doesn't exist, insert into _keys in sorted order using bisect.insort.
    # Store value in dictionary.
    def __setitem__(self, key, value):
        if key not in self._map:
            bisect.insort(self._keys, key)      # inserts while keeping the list sorted 
        self._map[key] = value

    # O(1) average lookup time
    def __getitem__(self, key):
        return self._map[key]

    # Remove from dictionary
    # Find key index in sorted list using bisect_left ==> remove from keys
    def __delitem__(self, key):
        self._map.pop(key)
        idx = bisect.bisect_left(self._keys, key)
        if idx < len(self._keys) and self._keys[idx] == key:
            self._keys.pop(idx)

    # O(1) lookup
    def __contains__(self, key):
        return key in self._map

    def __iter__(self):
        return iter(self._keys)

    def __bool__(self):
        return bool(self._keys)

    def __len__(self):
        return len(self._keys)

    def items(self):
        for k in self._keys:
            yield k, self._map[k]       # better form of return , nd dosent stop the function like return nd continues where it left off

    def keys(self):
        return list(self._keys)

    def values(self):
        for k in self._keys:
            yield self._map[k]

    # returns items by index
    def peekitem(self, idx: int):
        key = self._keys[idx]
        return key, self._map[key]


# Represents a single Order in the Book
class Order:
    _id_counter = itertools.count(1)    # auto increment order id  , it a gloabl counter,   generates numbers for ever 

    # Runs whenever an order is created 
    def __init__(self, side: str, price: float, quantity: float, timestamp: int, agent: str = "unknown"):
        self.order_id   = next(Order._id_counter)
        # next(...): This pulls the "next" value from that shared counter. Every time you create a new order, this function is called, the counter increments by 1, and the new number is handed to that specific instance.
        self.side       = side          # 'bid' | 'ask'
        self.price      = price
        self.quantity   = quantity
        self.timestamp  = timestamp
        self.agent      = agent

    # When an object is created:
    # o = Order("bid",100,10,1,"A")
    # so when we use self , python internally calls 
    # Order.__init__(o, "bid", 100, 10, 1, "A")
    # so , self = 0

    # When 2 or more objs are created ==> self ensures each object stores its own values.
    
    # How the obj prints in the console 
    def __repr__(self):
        return (f"Order(id={self.order_id}, {self.side}, "
                f"px={self.price:.4f}, qty={self.quantity:.2f}, agent={self.agent})")


class LimitOrderBook:
    """
    Price-time priority LOB.

    bids: SortedDict with negated keys so highest bid is first.
    asks: SortedDict with normal keys so lowest ask is first.
    """

    def __init__(self):
        # key = -price for bids (so peekitem(0) gives best bid)
        self._bids: SortedDict = SortedDict()                           # sorts ins ascending order
        # key = price for asks (so peekitem(0) gives best ask)
        self._asks: SortedDict = SortedDict()

        self._order_map: dict[int, Order] = {}   # order_id -> Order (for cancellations)

    # ------------------------------------------------------------------ #
    #  Add / Cancel                                                        #
    # ------------------------------------------------------------------ #

    def add_limit_order(self, order: Order) -> None:
        """Insert a limit order into the book (no matching — pure passive).
        
        Guards against crossed-book conditions:
        - Bids must be strictly below best ask
        - Asks must be strictly above best bid

        match happens when bid >= ask, hence trade exectute, nd then it should not remain in the book , so 
        if it is remaining it should be the orderes that have not matched yet 

        """
        if order.side == "bid":
            ba = self.best_ask()
            if ba is not None and order.price >= ba:
                return  # would cross — discard
            key = -order.price          # negating the prices , so that the best ask is at the top 
            book = self._bids
        else:
            bb = self.best_bid()
            if bb is not None and order.price <= bb:
                return  # would cross — discard
            key = order.price
            book = self._asks

        if key not in book:
            book[key] = deque()
        book[key].append(order)
        self._order_map[order.order_id] = order

    def cancel_order(self, order_id: int) -> bool:
        """Remove an order by ID. Returns True if found and cancelled."""
        order = self._order_map.pop(order_id, None)
        if order is None:
            return False

        if order.side == "bid":
            key, book = -order.price, self._bids
        else:
            key, book = order.price, self._asks

        if key in book:
            try:
                book[key].remove(order)
            except ValueError:
                pass
            if not book[key]:
                del book[key]
        return True

    # ------------------------------------------------------------------ #
    #  Market Microstructure Accessors                                     #
    # ------------------------------------------------------------------ #

    # These functions are read-only accessors that extract useful market microstructure information from the order book.
    # They don't modify the book — they summarize its state.

    def best_bid(self) -> float | None:
        if not self._bids:
            return None
        neg_price, _ = self._bids.peekitem(0)
        return -neg_price

    def best_ask(self) -> float | None:
        if not self._asks:
            return None
        price, _ = self._asks.peekitem(0)
        return price

    def mid_price(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2.0

    def spread(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return ba - bb

    # Returns the top N bid price levels with total quantity.

    # Iterate over bid price levels
    # Sum quantities of orders at that price
    # Convert negative price → real price
    def bid_levels(self, n: int = 10) -> list[tuple[float, float]]:
        """Top-n bid levels: [(price, total_qty), ...]"""
        result = []
        for neg_price, q in self._bids.items():
            if len(result) >= n:
                break
            total = sum(o.quantity for o in q)
            result.append((-neg_price, total))
        return result

    # Returns the top N ask price levels with total quantity.
    def ask_levels(self, n: int = 10) -> list[tuple[float, float]]:
        """Top-n ask levels: [(price, total_qty), ...]"""
        result = []
        for price, q in self._asks.items():
            if len(result) >= n:
                break
            total = sum(o.quantity for o in q)
            result.append((price, total))
        return result

    def total_bid_volume(self) -> float:
        return sum(o.quantity for q in self._bids.values() for o in q)

    def total_ask_volume(self) -> float:
        return sum(o.quantity for q in self._asks.values() for o in q)

    # Measures buy vs sell pressure near the top of the book.
    # calculates price based on the N levels of the book
    def depth_imbalance(self, levels: int = 5) -> float:
        """
        Depth Imbalance = (bid_depth - ask_depth) / (bid_depth + ask_depth)
        Range: [-1, 1]. Positive = more bid-side pressure.
        """
        bid_depth = sum(qty for _, qty in self.bid_levels(levels))
        ask_depth = sum(qty for _, qty in self.ask_levels(levels))
        total = bid_depth + ask_depth
        if total == 0:
            return 0.0
        return (bid_depth - ask_depth) / total

    # ------------------------------------------------------------------ #
    #  Consume levels (used by matching engine)                            #
    # ------------------------------------------------------------------ #

    def consume_ask_volume(self, quantity: float) -> list[tuple[float, float]]:
        """
        Walk up the ask side and fill `quantity`.
        Returns list of (price, qty_filled) — the execution trace.
        Mutates the book in-place.
        """
        return self._consume(self._asks, quantity, side="ask")

    def consume_bid_volume(self, quantity: float) -> list[tuple[float, float]]:
        """Walk down the bid side and fill `quantity`."""
        return self._consume(self._bids, quantity, side="bid")

    def _consume(self, book: SortedDict, quantity: float, side: str) -> list[tuple[float, float]]:
        fills = []
        remaining = quantity

        keys_to_delete = []
        for key, q in book.items():
            if remaining <= 0:
                break
            price = -key if side == "bid" else key
            while q and remaining > 0:
                order = q[0]
                filled = min(order.quantity, remaining)
                fills.append((price, filled))
                remaining -= filled
                order.quantity -= filled
                if order.quantity <= 1e-9:
                    q.popleft()
                    self._order_map.pop(order.order_id, None)
            if not q:
                keys_to_delete.append(key)

        for k in keys_to_delete:
            if k in book:
                del book[k]

        return fills

    # returns a dictionary containing the "current order book state".
    def snapshot(self, levels: int = 10) -> dict:
        return {
            "bids": self.bid_levels(levels),
            "asks": self.ask_levels(levels),
            "mid_price": self.mid_price(),
            "spread": self.spread(),
            "total_bid_vol": self.total_bid_volume(),
            "total_ask_vol": self.total_ask_volume(),
            "depth_imbalance": self.depth_imbalance(),
        }

        # Returned structure:
        
        # {
        #     "bids": ...,
        #     "asks": ...,
        #     "mid_price": ...,
        #     "spread": ...,
        #     "total_bid_vol": ...,
        #     "total_ask_vol": ...,
        #     "depth_imbalance": ...
        # }
        
        # The values come from calling other methods like:
        
        # self.bid_levels()
        # self.ask_levels()
        # self.mid_price()
        # self.spread()

    def __repr__(self):
        return (f"LOB(best_bid={self.best_bid()}, best_ask={self.best_ask()}, "
                f"spread={self.spread():.5f})" if self.spread() else "LOB(empty)")