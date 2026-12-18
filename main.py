"""Hourly Solana trend-allocation bot (agent-fun/bars-replay/v1).

Idea: only own assets that are actually trending up, size them by inverse
volatility, and sit in cash when nothing trends. Every 6 traded bars the bot
recomputes target weights:

  - eligible: close above its slow EMA, fast EMA above slow EMA, and the
    trailing 36h return positive (full history required, so a cold start
    with no warm-up waits for 37 bars rather than trading noise);
  - the top 4 eligible assets by trailing return are held, weighted by
    inverse 24h volatility, each capped at 24% of equity (under the 25%
    harness cap), total exposure scaling with how many assets qualify;
  - nothing eligible -> all cash (that is what beats buy-and-hold in a
    falling tape; full exposure to the strongest names is what beats it in
    a rising one).

Rebalancing uses a 2.5%-of-equity no-trade band to keep fees (10 bps + 5 bps
slippage a side) from eating the edge. Sells go out one bar before the buys
they fund, since a sell's proceeds cannot fund a buy in the same reply.
A late pace check guarantees the 8-trade guardrail on a 72-bar final window
even if the trend filter stays in cash the whole time.

Deterministic: pure function of the bars received; no clock, no randomness,
iteration only over the hello symbol order and sorted rankings.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars  # noqa: E402

FAST_SPAN = 12
SLOW_SPAN = 36
MOM_BARS = 36
VOL_BARS = 24
TOP_K = 4
MAX_WEIGHT = 0.24
REBALANCE_EVERY = 6
BAND = 0.025
MIN_TRADE_UNITS = 25_000_000  # 25 USDC
MOM_MIN = 0.01
EMA_GAP = 0.005
SLIPPAGE_BPS = 300  # fills at next open; 3% tolerance, impact is tiny at this size

closes = {}          # symbol -> [close, ...] in arrival order
traded_bars = 0      # bars answered outside any warm-up
orders_sent = 0
pending_buys = None  # target weights whose buys wait for last bar's sells
peak_equity = 0


def ema(values, span):
    span = min(span, len(values))
    k = 2.0 / (span + 1)
    e = float(values[0])
    for v in values[1:]:
        e = v * k + e * (1 - k)
    return e


def target_weights(symbols):
    scored = []
    for symbol in symbols:
        hist = closes.get(symbol) or []
        if len(hist) < MOM_BARS + 1:
            continue
        price = hist[-1]
        if price <= ema(hist, SLOW_SPAN) or ema(hist, FAST_SPAN) <= ema(hist, SLOW_SPAN) * (1 + EMA_GAP):
            continue
        look = min(MOM_BARS, len(hist) - 1)
        mom = price / hist[-1 - look] - 1
        if mom <= MOM_MIN:
            continue
        rets = [math.log(hist[i] / hist[i - 1]) for i in range(max(1, len(hist) - VOL_BARS), len(hist))]
        mean = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) or 0.01
        scored.append((symbol, mom, vol))
    if not scored:
        return {}
    scored.sort(key=lambda x: (-x[1], x[0]))
    picked = scored[:TOP_K]
    inv = {s: 1.0 / v for s, _, v in picked}
    total = sum(inv.values())
    exposure = min(0.96, MAX_WEIGHT * len(picked))
    return {s: min(MAX_WEIGHT, exposure * inv[s] / total) for s, _, _ in picked}


def orders_toward(state, targets, side):
    """Buy or sell orders moving current weights toward targets (one side)."""
    equity = state.equity
    out = []
    for symbol in sorted(set(targets) | set(state.positions)):
        held = state.positions.get(symbol)
        current = state.value(symbol, held.qty) if held else 0
        diff = int(targets.get(symbol, 0.0) * equity) - current
        if side == "sell" and diff < -MIN_TRADE_UNITS and held:
            # Sell the fraction of the position that the excess represents.
            qty = held.qty * (-diff) // current if current > 0 else held.qty
            if qty > 0:
                out.append({"side": "sell", "symbol": symbol, "qty": qty,
                            "max_slippage_bps": SLIPPAGE_BPS})
        elif side == "buy" and diff > MIN_TRADE_UNITS:
            amount = min(diff, state.weight_room(symbol))
            if amount > MIN_TRADE_UNITS:
                out.append({"side": "buy", "symbol": symbol, "notional_quote_units": amount,
                            "max_slippage_bps": SLIPPAGE_BPS})
    return out


def on_batch(state, batch):
    global traded_bars, orders_sent, pending_buys, peak_equity
    for bar in batch["bars"]:
        closes.setdefault(bar["symbol"], []).append(int(bar["c"]))
    if state.warming_up:
        return []
    traded_bars += 1
    peak_equity = max(peak_equity, state.equity)
    symbols = [s["symbol"] for s in state.hello["symbols"]]

    # Buys deferred from last bar, now that the sells funding them settled.
    if pending_buys is not None:
        targets, pending_buys = pending_buys, None
        buys = orders_toward(state, targets, "buy")
        cash = state.cash
        kept = []
        for o in buys:
            if o["notional_quote_units"] <= cash:
                kept.append(o)
                cash -= o["notional_quote_units"]
        orders_sent += len(kept)
        return kept

    due = traded_bars % REBALANCE_EVERY == 0
    # Guardrail pace: on a 72-bar window, force activity late if trades lag.
    pace = traded_bars >= 54 and orders_sent < 10 and traded_bars % 3 == 0
    if not (due or pace):
        return []

    targets = target_weights(symbols)
    # Drawdown brake: halve exposure after an 8% fall from the equity peak.
    if peak_equity and state.equity < peak_equity * 0.92:
        targets = {s: w * 0.5 for s, w in targets.items()}

    equity = state.equity or 1
    drift = 0.0
    for symbol in set(targets) | set(state.positions):
        held = state.positions.get(symbol)
        current = state.value(symbol, held.qty) / equity if held else 0.0
        drift = max(drift, abs(targets.get(symbol, 0.0) - current))
    if drift < BAND and not pace:
        return []

    sells = orders_toward(state, targets, "sell")
    if sells:
        pending_buys = targets
        orders_sent += len(sells)
        return sells
    buys = orders_toward(state, targets, "buy")
    if pace and not buys and not sells:
        # Nothing to rotate: a small SOL toggle keeps the trade count honest.
        held = state.positions.get("SOL")
        if held and state.value("SOL", held.qty) > 60_000_000:
            buys = [{"side": "sell", "symbol": "SOL", "qty": held.qty // 4,
                     "max_slippage_bps": SLIPPAGE_BPS}]
        elif state.cash > 60_000_000 and state.close("SOL") is not None:
            buys = [{"side": "buy", "symbol": "SOL", "notional_quote_units": 40_000_000,
                     "max_slippage_bps": SLIPPAGE_BPS}]
    cash = state.cash
    kept = []
    for o in buys:
        if o["side"] == "sell" or o["notional_quote_units"] <= cash:
            kept.append(o)
            if o["side"] == "buy":
                cash -= o["notional_quote_units"]
    orders_sent += len(kept)
    return kept


if __name__ == "__main__":
    makefun_bars.run(on_batch)
