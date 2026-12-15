"""Pump.fun 6H paper-trading bot: short-horizon buy-flow momentum with hard exits.

Wire protocol agent-fun/replay/v2, implemented directly (stdlib only):
hello / batch / done JSON lines on stdin, one reply line per batch on stdout.

Idea, in one paragraph: the round-trip drag on this template is roughly
125 bps of protocol+creator fee on each side plus a fixed ~0.000105 SOL
transaction fee per order, so a trade has to move several percent just to
break even. The only coins that reliably move that far inside a few minutes
are ones with one-sided buy flow right now. So this bot only buys a coin
when the last ~60 seconds show heavy, broad buying that has already lifted
the curve price, sizes the order well above the 0.01 SOL guardrail minimum
(so the fixed fee is negligible) but inside the 1%-of-real-reserve cap, and
then exits mechanically: take-profit, trailing stop off the peak, hard
stop-loss, and a time stop so no position rides a dead coin to the flatten.
It never re-buys a mint it has already traded, which both spreads the
20-distinct-mints guardrail across fresh flow and stops fee churn on one
coin. If the distinct-mint count is still short late in the window the
entry bar is lowered in steps, because missing the guardrail ranks below
every entry that meets it.
"""

import json
import sys
from collections import deque

LAMPORTS = 1_000_000_000

# --- entry bar (normal regime) ---
FAST_WINDOW = 150          # slots, ~60 s: the buy-flow window
SLOW_WINDOW = 900          # slots, ~6 min: peak / context window
MIN_REAL_QUOTE = 3 * LAMPORTS      # real SOL in curve; cap is 1% of this
MIN_BUY_VOL_FAST = 15 * LAMPORTS // 10   # 1.5 SOL of buys in FAST_WINDOW
MIN_BUY_SELL_RATIO = 2.5
MIN_BUY_TRADES_FAST = 6
MIN_MOMENTUM = 0.08        # price up at least 8% across FAST_WINDOW
MAX_MOMENTUM = 1.20        # ...but not already parabolic
MAX_PULLBACK_FROM_PEAK = 0.15
MAX_AGE_SLOTS = 30_000     # ignore stale coins for fresh entries
MIN_AGE_SLOTS = 15         # let the first prints settle

# --- sizing / exits ---
TARGET_SIZE = 35 * LAMPORTS // 100       # 0.35 SOL per position (cap-bound)
MIN_SIZE = 2 * LAMPORTS // 100           # 0.02 SOL, 2x the guardrail floor
# Exit widths chosen by local dev-window grading: both much wider exits
# (let runners run) and much tighter scalps scored worse than these.
TAKE_PROFIT = 0.28
TRAIL_ARM = 0.14           # trailing stop arms once up 14%
TRAIL_DROP = 0.10          # ...and fires 10% below the peak value
STOP_LOSS = -0.12
TIME_STOP_SLOTS = 900      # ~6 min: leave if it has not worked
TIME_STOP_MIN_GAIN = 0.05
HARD_TIME_SLOTS = 2_400    # ~16 min: leave regardless
BUY_SLIPPAGE_BPS = 1_500
SELL_SLIPPAGE_BPS = 2_500

# --- guardrail pacing ---
DISTINCT_TARGET = 26       # buffer above the 20-mint minimum
RELAX_AFTER_SLOTS = 18_000     # ~2 h in: start lowering the bar if short
RELAX_HARD_AFTER_SLOTS = 36_000  # ~4 h in: take almost any liquid flow


class Coin:
    __slots__ = (
        "mint", "created_slot", "last_slot", "complete",
        "v_quote", "v_token", "real_quote",
        "trades", "prices", "peak_price_slow",
    )

    def __init__(self, mint, slot):
        self.mint = mint
        self.created_slot = slot
        self.last_slot = slot
        self.complete = False
        self.v_quote = 0
        self.v_token = 0
        self.real_quote = 0
        # (slot, is_buy, sol_lamports) inside SLOW_WINDOW
        self.trades = deque()
        # (slot, price) samples inside SLOW_WINDOW, one per trade at most
        self.prices = deque()
        self.peak_price_slow = 0.0

    def price(self):
        if self.v_token <= 0:
            return 0.0
        return self.v_quote / self.v_token

    def observe_trade(self, slot, is_buy, sol_lamports):
        self.last_slot = slot
        self.trades.append((slot, is_buy, sol_lamports))
        p = self.price()
        if p > 0:
            self.prices.append((slot, p))
        cutoff = slot - SLOW_WINDOW
        while self.trades and self.trades[0][0] < cutoff:
            self.trades.popleft()
        while self.prices and self.prices[0][0] < cutoff:
            self.prices.popleft()
        # running peak (never decays inside the window: a stricter
        # pullback test, and O(1) per trade on hot coins)
        if p > self.peak_price_slow:
            self.peak_price_slow = p

    def fast_flow(self, slot):
        """Buy/sell volume and buy count inside FAST_WINDOW."""
        cutoff = slot - FAST_WINDOW
        buy_vol = sell_vol = buy_count = biggest_buy = 0
        for s, is_buy, amt in reversed(self.trades):
            if s < cutoff:
                break
            if is_buy:
                buy_vol += amt
                buy_count += 1
                if amt > biggest_buy:
                    biggest_buy = amt
            else:
                sell_vol += amt
        return buy_vol, sell_vol, buy_count, biggest_buy

    def momentum(self, slot):
        """Price change from the oldest sample at/before FAST_WINDOW ago."""
        if not self.prices:
            return 0.0
        now = self.prices[-1][1]
        target = slot - FAST_WINDOW
        base = None
        for s, p in self.prices:
            if s <= target:
                base = p
            else:
                break
        if base is None:
            base = self.prices[0][1]
        if base <= 0:
            return 0.0
        return now / base - 1.0


class Bot:
    def __init__(self, hello):
        self.caps = hello["caps"]
        self.cash = int(hello["capital"]["lamports"])
        self.coins = {}
        self.positions = {}       # mint -> (token_amount, cost_lamports)
        self.entry_slot = {}      # mint -> slot the buy was decided
        self.peak_value_ratio = {}  # mint -> best value/cost seen
        self.pending_buy = set()
        self.pending_sell = set()
        self.traded = set()       # mints with a filled buy >= guardrail floor
        self.attempted = set()    # mints we have ever sent a buy for
        self.first_slot = None
        self.seq = -1
        self.next_id = 1

    # -- state updates -------------------------------------------------
    def coin(self, mint, slot):
        c = self.coins.get(mint)
        if c is None:
            c = Coin(mint, slot)
            self.coins[mint] = c
        return c

    def apply_batch(self, batch):
        slot = batch["slot"]
        if self.first_slot is None:
            self.first_slot = slot
        for f in batch["fills"]:
            mint = f["mint"]
            if f["side"] == "buy":
                self.pending_buy.discard(mint)
                if f["status"] == "filled" and int(f["quote_lamports"]) >= 10_000_000:
                    self.traded.add(mint)
            else:
                self.pending_sell.discard(mint)
        account = batch["account"]
        self.cash = int(account["cash_lamports"])
        self.positions = {}
        for p in account["positions"]:
            tokens = int(p["token_amount"])
            if tokens > 0:
                self.positions[p["mint"]] = (tokens, int(p["cost_lamports"]))
        for m in batch["marks"]:
            c = self.coin(m["mint"], m["slot"])
            c.v_quote = int(m["virtual_quote_reserves"])
            c.v_token = int(m["virtual_token_reserves"])
            c.real_quote = int(m["real_quote_reserves"])
        touched = []
        for e in batch["events"]:
            kind = e["event"]
            mint = e["mint"]
            eslot = int(e.get("slot", slot))
            if kind == "CreateEvent":
                c = self.coin(mint, eslot)
                c.created_slot = eslot
                c.v_quote = int(e["virtual_quote_reserves"])
                c.v_token = int(e["virtual_token_reserves"])
                c.real_quote = 0
            elif kind == "TradeEvent":
                c = self.coin(mint, eslot)
                c.v_quote = int(e["virtual_quote_reserves"])
                c.v_token = int(e["virtual_token_reserves"])
                c.real_quote = int(e["real_quote_reserves"])
                c.observe_trade(eslot, bool(e["is_buy"]), int(e["sol_amount"]))
                touched.append(mint)
            else:  # CompleteEvent
                self.coin(mint, eslot).complete = True
        return touched

    # -- decisions -----------------------------------------------------
    def client_id(self):
        cid = "b%d" % self.next_id
        self.next_id += 1
        return cid

    def exit_orders(self, slot):
        orders = []
        for mint, (tokens, cost) in list(self.positions.items()):
            if mint in self.pending_sell or cost <= 0:
                continue
            c = self.coins.get(mint)
            if c is None or c.v_token <= 0:
                continue
            value = tokens * c.v_quote // c.v_token
            ratio = value / cost
            peak = self.peak_value_ratio.get(mint, ratio)
            if ratio > peak:
                peak = ratio
                self.peak_value_ratio[mint] = peak
            held = slot - self.entry_slot.get(mint, slot)
            gain = ratio - 1.0
            reason = (
                gain >= TAKE_PROFIT
                or gain <= STOP_LOSS
                or (peak - 1.0 >= TRAIL_ARM and ratio <= peak * (1.0 - TRAIL_DROP))
                or (held >= TIME_STOP_SLOTS and gain < TIME_STOP_MIN_GAIN)
                or held >= HARD_TIME_SLOTS
                or c.complete
            )
            if reason:
                orders.append({
                    "side": "sell",
                    "client_id": self.client_id(),
                    "mint": mint,
                    "token_amount": str(tokens),
                    "max_slippage_bps": SELL_SLIPPAGE_BPS,
                })
                self.pending_sell.add(mint)
        return orders

    def entry_bar(self, slot):
        """(min_real, min_buy_vol, min_ratio, min_buys, min_momentum) now."""
        elapsed = slot - (self.first_slot or slot)
        if len(self.traded) + len(self.pending_buy) >= DISTINCT_TARGET:
            return None  # guardrail secured; only exits from here
        if elapsed >= RELAX_HARD_AFTER_SLOTS:
            return (15 * LAMPORTS // 10, 3 * LAMPORTS // 10, 1.2, 3, 0.0)
        if elapsed >= RELAX_AFTER_SLOTS:
            return (2 * LAMPORTS, 8 * LAMPORTS // 10, 1.8, 4, 0.03)
        return (MIN_REAL_QUOTE, MIN_BUY_VOL_FAST, MIN_BUY_SELL_RATIO,
                MIN_BUY_TRADES_FAST, MIN_MOMENTUM)

    def entry_orders(self, slot, touched, budget):
        bar = self.entry_bar(slot)
        if bar is None or budget <= 0:
            return []
        min_real, min_buy_vol, min_ratio, min_buys, min_mom = bar
        max_positions = int(self.caps["max_open_positions"])
        committed = len(set(self.positions) | self.pending_buy)
        if committed >= max_positions:
            return []
        scored = []
        seen = set()
        for mint in touched:
            if mint in seen:
                continue
            seen.add(mint)
            if (mint in self.positions or mint in self.pending_buy
                    or mint in self.attempted):
                continue
            c = self.coins[mint]
            if c.complete or c.real_quote < min_real:
                continue
            age = slot - c.created_slot
            if age < MIN_AGE_SLOTS or age > MAX_AGE_SLOTS:
                continue
            if slot - c.last_slot > 40:
                continue
            buy_vol, sell_vol, buy_count, biggest = c.fast_flow(slot)
            if buy_vol < min_buy_vol or buy_count < min_buys:
                continue
            if sell_vol > 0 and buy_vol < min_ratio * sell_vol:
                continue
            if biggest > 0.65 * buy_vol:
                continue  # one wallet is the whole "flow"
            mom = c.momentum(slot)
            if mom < min_mom or mom > MAX_MOMENTUM:
                continue
            price = c.price()
            if c.peak_price_slow > 0 and price < c.peak_price_slow * (1.0 - MAX_PULLBACK_FROM_PEAK):
                continue
            # score: flow strength first, then momentum
            scored.append((buy_vol / LAMPORTS + 4.0 * mom, mint))
        scored.sort(reverse=True)
        orders = []
        for _, mint in scored:
            if len(orders) >= budget or committed >= max_positions:
                break
            c = self.coins[mint]
            cap = c.real_quote * int(self.caps["max_order_bps_of_real_reserve"]) // 10_000
            size = min(TARGET_SIZE, cap * 9 // 10)
            if size < MIN_SIZE:
                continue
            if size > self.cash // 2:
                size = self.cash // 2
            if size < MIN_SIZE:
                continue
            orders.append({
                "side": "buy",
                "client_id": self.client_id(),
                "mint": mint,
                "quote_lamports": str(size),
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })
            self.pending_buy.add(mint)
            self.attempted.add(mint)
            self.entry_slot[mint] = slot
            self.peak_value_ratio[mint] = 1.0
            committed += 1
        return orders

    def on_batch(self, batch):
        slot = batch["slot"]
        touched = self.apply_batch(batch)
        max_orders = int(self.caps["max_orders_per_batch"])
        orders = self.exit_orders(slot)
        if len(orders) < max_orders:
            orders += self.entry_orders(slot, touched, max_orders - len(orders))
        return orders[:max_orders]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg)
            out.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
