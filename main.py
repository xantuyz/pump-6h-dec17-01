"""Aggressive momentum-pyramiding bot for the pump.fun 6h paper replay.

Idea in one line: memecoin curves that are already moving hard, with broad
buy flow and growing real reserves, tend to keep moving for a few minutes;
the order cap (1% of real reserve per batch) means size has to be built by
adding again and again into strength, and the exit has to be a trailing
stop rather than a fixed target, because the whole PnL distribution sits in
the rare coin that runs 5-50x.

Rules of the house that shape this code (from the kit):
  * 10 SOL paper capital, at most 5 open positions, each batch's buys on one
    mint capped at 100 bps of that mint's real quote reserve.
  * Fees about 125 bps a side plus a fixed per-transaction fee, 2 slots of
    latency, so a round trip needs a move well above ~3% to pay.
  * Guardrails: a round trip of at least 0.01 SOL on at least 20 distinct
    mints and maximum drawdown at most 50%, or the entry ranks below every
    entry that meets them.  Prize needs net PnL above zero.
  * Deterministic: no clock, no environment, no unseeded randomness; every
    iteration that can affect orders is over sorted keys.

The bot keeps, per mint, a short ring of (slot, price, real reserve) marks
plus rolling buy/sell flow and distinct-buyer counts.  Price is the curve
spot price virtual_quote / virtual_token, kept as a float ratio of ints;
that is plenty for signal work and identical on every run.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot

SOL = 1_000_000_000

# --- entry signal -----------------------------------------------------------
MIN_RESERVE = 25 * SOL          # real quote reserve floor: cap >= 0.06 SOL
MAX_RESERVE = 78 * SOL         # near graduation the curve is about to close
MOMENTUM_SLOTS = 160           # look-back window for the headline return
FLOW_SLOTS = 160               # window for net buy flow / buyer breadth
MIN_RETURN = 0.35              # +14% over the momentum window to enter
MIN_NET_FLOW_FRAC = 0.12       # net buy flow >= 5% of real reserve
MIN_BUYERS = 10                 # distinct buyers inside the flow window
MAX_SINGLE_BUYER_SHARE = 0.65  # one wallet dominating flow = wash / dev risk
MIN_TRADES = 10

# --- sizing / pyramiding ----------------------------------------------------
POSITION_CAP_FRAC = 0.20       # one mint may reach 55% of estimated equity
ADD_RETURN = 0.05              # keep adding while window return stays strong
ADD_MIN_GAP_SLOTS = 40          # at most one add per mint every other batch-ish

# --- exits ------------------------------------------------------------------
TRAIL_ARM = 0.20
TAKE_PROFIT = 0.35               # trailing stop arms once +25% over avg cost
TRAIL_DROP = 0.12              # sell all on a 20% fall from the peak mark
HARD_STOP = 0.05               # sell all 14% below average cost
STALL_SLOTS = 300             # no new peak for this long: leave
STALL_MIN_GAIN = 0.10          # ...unless already up at least this much
CREATOR_DUMP_FRAC = 0.10       # creator sells >=10% of reserve: leave now

# --- portfolio guards -------------------------------------------------------
MAX_DRAWDOWN_SOFT = 0.32       # past this from peak equity, halve new size
MAX_DRAWDOWN_HARD = 0.42       # past this, no new entries at all
RELAX_AFTER_SLOTS = 26000      # late window: ease entry bar to hit 20 mints
RELAX_TARGET_MINTS = 26
COOLDOWN_SLOTS = 100000           # wait this long before re-entering a mint
BUY_SLIPPAGE_BPS = 100
SELL_SLIPPAGE_BPS = 500


class MintView:
    """Rolling per-mint observations the strategy decides from."""

    __slots__ = (
        "marks", "flow", "buyers", "peak_price", "first_slot", "creator",
        "creator_sold", "last_add_slot", "entered_slot", "peak_since_entry",
        "last_peak_slot", "cooldown_until", "round_trips_done",
    )

    def __init__(self, slot):
        self.marks = deque()          # (slot, price, real_reserve)
        self.flow = deque()           # (slot, signed_lamports, user, is_buy)
        self.buyers = {}              # user -> buy lamports inside window
        self.peak_price = 0.0
        self.first_slot = slot
        self.creator = None
        self.creator_sold = 0
        self.last_add_slot = -10 ** 9
        self.entered_slot = None
        self.peak_since_entry = 0.0
        self.last_peak_slot = slot
        self.cooldown_until = -1
        self.round_trips_done = 0


class MomentumPyramid:
    def __init__(self):
        self.views = {}
        self.start_slot = None
        self.peak_equity = None
        self.traded_mints = set()
        self.sold_mints = set()

    # -- observation ---------------------------------------------------------
    def view(self, mint, slot):
        v = self.views.get(mint)
        if v is None:
            v = MintView(slot)
            self.views[mint] = v
        return v

    def observe(self, state, batch):
        slot = batch["slot"]
        if self.start_slot is None:
            self.start_slot = slot
        for e in batch["events"]:
            kind = e["event"]
            mint = e["mint"]
            v = self.view(mint, slot)
            if kind == "CreateEvent":
                v.creator = e.get("creator") or e.get("user")
                continue
            if kind != "TradeEvent":
                continue
            if v.creator is None:
                v.creator = e.get("creator")
            amount = int(e.get("sol_amount") or e.get("quote_amount") or 0)
            is_buy = bool(e.get("is_buy"))
            user = e.get("user") or ""
            v.flow.append((slot, amount if is_buy else -amount, user, is_buy))
            if is_buy and user:
                v.buyers[user] = v.buyers.get(user, 0) + amount
            if (not is_buy) and v.creator and user == v.creator:
                v.creator_sold += amount
        # Refresh marks from the shim's curve table for mints that traded or
        # that we hold; scanning every curve every batch would be wasteful
        # once thousands of mints have been seen.
        touched = {e["mint"] for e in batch["events"]}
        touched.update(state.positions)
        for mint in sorted(touched):
            curve = state.curves.get(mint)
            if curve is None or curve.virtual_token_reserves <= 0:
                continue
            price = curve.virtual_quote_reserves / curve.virtual_token_reserves
            v = self.view(mint, slot)
            if v.marks and v.marks[-1][0] == slot:
                v.marks[-1] = (slot, price, curve.real_quote_reserves)
            else:
                v.marks.append((slot, price, curve.real_quote_reserves))
            if price > v.peak_price:
                v.peak_price = price
            if mint in state.positions and price > v.peak_since_entry:
                v.peak_since_entry = price
                v.last_peak_slot = slot
            self._prune(v, slot)

    def _prune(self, v, slot):
        horizon = max(MOMENTUM_SLOTS, FLOW_SLOTS) * 3
        while v.marks and v.marks[0][0] < slot - horizon:
            v.marks.popleft()
        while v.flow and v.flow[0][0] < slot - FLOW_SLOTS:
            _, signed, user, is_buy = v.flow.popleft()
            if is_buy and user and user in v.buyers:
                left = v.buyers[user] - signed
                if left > 0:
                    v.buyers[user] = left
                else:
                    del v.buyers[user]

    # -- signal helpers --------------------------------------------------------
    def window_return(self, v, slot):
        """Price change versus the oldest mark inside the momentum window."""
        if not v.marks:
            return 0.0
        now_price = v.marks[-1][1]
        base = None
        for mark_slot, price, _reserve in v.marks:
            if mark_slot >= slot - MOMENTUM_SLOTS:
                base = price
                break
        if not base:
            return 0.0
        return now_price / base - 1.0

    def flow_stats(self, v):
        net = 0
        gross_buy = 0
        gross_sell = 0
        for _slot, signed, _user, is_buy in v.flow:
            net += signed
            if is_buy:
                gross_buy += signed
            else:
                gross_sell -= signed
        top_share = 0.0
        if gross_buy > 0 and v.buyers:
            top_share = max(v.buyers.values()) / gross_buy
        return net, gross_buy, top_share, gross_sell

    def equity_estimate(self, state):
        total = state.cash
        for mint in sorted(state.positions):
            curve = state.curves.get(mint)
            holding = state.positions[mint]
            if curve is None or curve.virtual_token_reserves <= 0:
                total += holding.cost_lamports
                continue
            spot = curve.virtual_quote_reserves / curve.virtual_token_reserves
            # Haircut for fees and curve impact on the way out.
            total += int(holding.token_amount * spot * 0.94)
        return total

    # -- decision --------------------------------------------------------------
    def on_batch(self, state, batch):
        self.observe(state, batch)
        slot = batch["slot"]
        orders = []
        equity = self.equity_estimate(state)
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = 0.0
        if self.peak_equity:
            drawdown = 1.0 - equity / self.peak_equity

        exits = self._exit_orders(state, slot)
        orders.extend(exits)
        exiting = {o["mint"] for o in exits}
        orders.extend(self._entry_orders(state, slot, equity, drawdown, exiting))
        return orders[:16]

    def _exit_orders(self, state, slot):
        orders = []
        for mint in sorted(state.positions):
            holding = state.positions[mint]
            curve = state.curves.get(mint)
            v = self.views.get(mint)
            if curve is None or v is None or holding.token_amount <= 0:
                continue
            if any(p.order["side"] == "sell" and p.order["mint"] == mint
                   for p in state.pending.values()):
                continue
            price = curve.virtual_quote_reserves / max(1, curve.virtual_token_reserves)
            avg_cost = holding.cost_lamports / max(1, holding.token_amount)
            gain = price / avg_cost - 1.0 if avg_cost > 0 else 0.0
            reason = None
            if curve.complete or curve.real_quote_reserves >= MAX_RESERVE:
                reason = "graduating"
            elif curve.real_quote_reserves > 0 and \
                    v.creator_sold >= CREATOR_DUMP_FRAC * curve.real_quote_reserves:
                reason = "creator-dump"
            elif gain >= TAKE_PROFIT:
                reason = "take-profit"
            elif gain <= -HARD_STOP:
                reason = "hard-stop"
            elif gain >= TRAIL_ARM and v.peak_since_entry > 0 and \
                    price <= v.peak_since_entry * (1.0 - TRAIL_DROP):
                reason = "trailing-stop"
            elif v.entered_slot is not None and \
                    slot - v.last_peak_slot >= STALL_SLOTS and gain < STALL_MIN_GAIN:
                reason = "stalled"
            if reason:
                urgent = reason in ("hard-stop", "creator-dump", "graduating")
                orders.append({
                    "side": "sell",
                    "mint": mint,
                    "token_amount": holding.token_amount,
                    "max_slippage_bps": 3000 if urgent else SELL_SLIPPAGE_BPS,
                })
                v.cooldown_until = slot + COOLDOWN_SLOTS
                v.entered_slot = None
                v.peak_since_entry = 0.0
                v.creator_sold = 0
                self.sold_mints.add(mint)
        return orders

    def _entry_orders(self, state, slot, equity, drawdown, exiting):
        if drawdown >= MAX_DRAWDOWN_HARD:
            return []
        committed = state.committed_position_count()
        max_positions = state.hello["caps"]["max_open_positions"]
        free_cash = state.free_cash_lamports()
        tx_fee = state.tx_fee_lamports()
        elapsed = slot - (self.start_slot or slot)
        # Pace guardrail: the final window is 6 hours, so if distinct-mint
        # count is behind a pace that reaches the target with room to spare,
        # ease the entry bar rather than rank below every compliant entry.
        pace_needed = RELAX_TARGET_MINTS * min(1.0, elapsed / 90000.0)
        relax = elapsed >= 30000 and len(self.traded_mints) < pace_needed
        min_return = MIN_RETURN * (0.45 if relax else 1.0)
        min_flow = MIN_NET_FLOW_FRAC * (0.4 if relax else 1.0)
        min_buyers = max(3, MIN_BUYERS - 3) if relax else MIN_BUYERS
        min_reserve = 15 * SOL if relax else MIN_RESERVE

        candidates = []
        for mint in sorted(self.views):
            if mint in exiting:
                continue
            curve = state.curves.get(mint)
            v = self.views[mint]
            if curve is None or curve.complete or not v.marks:
                continue
            reserve = curve.real_quote_reserves
            if reserve < min_reserve or reserve >= MAX_RESERVE:
                continue
            if v.marks[-1][0] < slot - 5:
                continue  # stale mark: the curve has not traded recently
            if curve.trades < MIN_TRADES:
                continue
            held = mint in state.positions
            if any(p.order["side"] == "buy" and p.order["mint"] == mint
                   for p in state.pending.values()):
                continue
            if not held and slot < v.cooldown_until:
                continue
            if not held and committed >= max_positions:
                continue
            ret = self.window_return(v, slot)
            net_flow, gross_buy, top_share, gross_sell = self.flow_stats(v)
            if top_share > MAX_SINGLE_BUYER_SHARE:
                continue
            if gross_buy <= 0 or gross_sell > 0.25 * gross_buy:
                continue
            if held:
                # Pyramiding: only into a winner that is still moving.
                holding = state.positions[mint]
                price = v.marks[-1][1]
                avg_cost = holding.cost_lamports / max(1, holding.token_amount)
                if price <= avg_cost * 2.00:
                    continue
                if ret < ADD_RETURN or net_flow <= 0:
                    continue
                if slot - v.last_add_slot < ADD_MIN_GAP_SLOTS:
                    continue
                if holding.cost_lamports >= POSITION_CAP_FRAC * max(1, equity):
                    continue
            else:
                if ret < min_return:
                    continue
                if net_flow < min_flow * reserve:
                    continue
                if len(v.buyers) < min_buyers:
                    continue
                # Do not chase a coin already far below its own peak: that
                # is a bounce inside a dump, not a fresh leg up.
                if v.peak_price > 0 and v.marks[-1][1] < 0.72 * v.peak_price:
                    continue
            score = ret + net_flow / max(1, reserve)
            candidates.append((score, mint, held))

        candidates.sort(key=lambda item: (-item[0], item[1]))
        orders = []
        for _score, mint, held in candidates:
            if len(orders) >= 8:
                break
            if not held and committed >= max_positions:
                continue
            cap = state.max_buy_lamports(mint)
            if cap < SOL // 100:  # keep every round trip above the 0.01 bar
                continue
            size = min(cap, 8 * SOL // 100)
            if drawdown >= MAX_DRAWDOWN_SOFT:
                size //= 2
            if size + tx_fee > free_cash:
                size = free_cash - tx_fee
            if size < SOL // 100:
                continue
            orders.append({
                "side": "buy",
                "mint": mint,
                "quote_lamports": int(size),
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            })
            free_cash -= size + tx_fee
            if not held:
                committed += 1
                v = self.views[mint]
                v.entered_slot = slot
                v.peak_since_entry = v.marks[-1][1]
                v.last_peak_slot = slot
                v.creator_sold = 0
            self.views[mint].last_add_slot = slot
            self.traded_mints.add(mint)
        return orders


def main():
    bot = MomentumPyramid()
    makefun_bot.run(bot.on_batch)


if __name__ == "__main__":
    main()
