"""Round 2 cash referee, with daily T+1 and integer orders. No entrant code is loaded here.

All internal balances, marks, fees, and notional values are integer fen. Simulation
rules (lot size, price bands, fees and the corporate-action proxy) are specific to
the contest. A callback passed to replay must be a trusted transport adapter.
"""
from decimal import Decimal, ROUND_HALF_UP
from numbers import Integral
from pathlib import Path
import math

import numpy as np
import pandas as pd

from arena import KEYS, WINDOW, Tape, stream, export as export_curves

INITIAL_FEN = 10_000_000
LOT = 100
MAX_NAMES = 30
MAX_ORDERS = 60
MAX_SIZE = 10_000_000


def _integer(z):
    return isinstance(z, Integral) and not isinstance(z, (bool, np.bool_))


def _fen(v):
    if not math.isfinite(v) or v <= 0:
        return 0
    return int((Decimal(str(v)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def _fees(notional, selling):
    if not notional:
        return 0, 0
    commission = max(500, (notional * 8 + 5000) // 10000)
    tax = (notional * 5 + 5000) // 10000 if selling else 0
    return commission, tax


def _affordable(lots, lot_cost, cash):
    # The commission floor makes a proportional allocation inaccurate.
    lo, hi = 0, min(lots, cash // lot_cost)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        amount = mid * lot_cost
        if amount + _fees(amount, False)[0] <= cash:
            lo = mid
        else:
            hi = mid - 1
    return lo


def validate_orders(result, n, account):
    """Validate the signal against the previous close, before viewing the new bar."""
    if type(result) is not dict or len(result) > MAX_ORDERS:
        raise ValueError("expected a plain dict of at most 60 orders")
    clean = {}
    for col, qty in result.items():
        if not _integer(col) or not 0 <= col < n:
            raise ValueError("unknown column")
        if not _integer(qty) or not 0 < abs(int(qty)) <= MAX_SIZE:
            raise ValueError("expected a nonzero integer share delta within the size limit")
        i, q = int(col), int(qty)
        if q > 0:
            if q % LOT:
                raise ValueError("buys require whole lots")
        else:
            available = int(account["sellable"][i])
            if -q > available or ((-q) % LOT and -q != available):
                raise ValueError("sell exceeds available shares or violates lot size")
        clean[i] = q
    return clean


def _readonly(a):
    # Immutable buffer without sharing state with the book.
    return np.frombuffer(a.tobytes(), dtype=a.dtype)


class CashBook:
    def __init__(self):
        self._cash = INITIAL_FEN
        self._cost = 0
        self._shares = np.zeros(0, dtype=np.int64)
        self._mark = np.zeros(0, dtype=np.int64)
        self._last = None
        self.peak = 1.
        self.mdd = self.turn = 0.
        self.log, self.orders, self.holdings, self.adjustments = [], [], [], []

    @property
    def cash(self):
        return self._cash / 100

    @property
    def cost(self):
        return self._cost / 100

    @property
    def _value(self):
        return self._cash + sum(int(self._shares[i]) * int(self._mark[i])
                                for i in np.flatnonzero(self._shares))

    @property
    def equity(self):
        return self._value / 100

    @property
    def nav(self):
        return self._value / INITIAL_FEN

    def account(self, n):
        """At close T, sellable is stock available at the next open (T+1)."""
        if n < len(self._shares):
            raise ValueError("universe cannot shrink")
        pad = (0, n - len(self._shares))
        qty = np.pad(self._shares, pad)
        marks = np.pad(self._mark, pad) / 100.
        return dict(cash=self.cash, equity=self.equity, shares=_readonly(qty),
                    sellable=_readonly(qty), mark=_readonly(marks))

    def settle(self, day, bar, orders):
        """Exactly one open per day. Commit only after valid closing marks are known."""
        if not _integer(day) or (self._last is not None and day <= self._last):
            raise ValueError("trading days must increase strictly")
        day = int(day)
        if bar.ndim != 2 or bar.shape[0] < 5:
            raise ValueError("expected a market tape bar")
        n = bar.shape[1]
        account = self.account(n)
        requested = validate_orders(orders, n, account)
        prior = self._value
        before = account["shares"]
        qty = before.copy()
        mark = np.pad(self._mark, (0, n-len(self._shares)))
        cash = self._cash
        spent = sales = commissions = taxes = adjustment = frozen = 0
        quotes, events, fills, holdings = {}, [], [], []
        watch = set(map(int, np.flatnonzero(qty))).union(requested)
        for i in sorted(watch):
            op, pc = _fen(bar[0, i]), _fen(bar[4, i])
            if op <= 0 or pc <= 0:
                continue
            quotes[i] = op, pc
            if qty[i] and mark[i] != pc:
                # Value-neutral proxy where only ex-rights reference prices exist.
                old = int(qty[i]) * int(mark[i])
                new, residual = divmod(old, pc)
                events.append(dict(day=day, column=i, old_shares=int(qty[i]),
                                   old_mark=int(mark[i])/100, pre_close=pc/100,
                                   new_shares=new, cash_credit=residual/100))
                qty[i], mark[i] = new, pc if new else 0
                adjustment += residual
                cash += residual

        # Sell only overnight stock. Each column has one net order, with no later
        # sell phase, and another settlement for the same day is forbidden.
        names = int(np.count_nonzero(qty))
        for i in sorted(requested, key=lambda j: (requested[j] > 0, j)):
            q = requested[i]
            selling = q < 0
            owned = int(qty[i])
            close_out = selling and -q == int(before[i])
            intended = -owned if close_out else q
            op, pc = quotes.get(i, (0, 0))
            filled = 0
            reason = "fill"
            if not op:
                reason = "no_quote"
            elif (selling and op*1000 <= pc*905) or (not selling and op*1000 >= pc*1095):
                reason = "gap_block"
            elif selling:
                filled = -owned if close_out else -min(-q, owned // LOT * LOT)
                if filled != intended or not filled:
                    reason = "adjusted_size"
                sale = -filled*op
                if cash + sale < sum(_fees(sale, True)):
                    filled, reason = 0, "cash"
            elif not owned and names >= MAX_NAMES:
                reason = "name_limit"
            else:
                room = max(0, prior // (10*op) - owned) // LOT
                capped = min(q // LOT, room)
                lots = _affordable(capped, op*LOT, cash)
                filled = lots * LOT
                if lots < capped:
                    reason = "cash"
                elif filled < q:
                    reason = "weight_limit"

            amount = abs(filled) * op
            comm, tax = _fees(amount, selling)
            cash_before = cash
            cash -= filled * op + comm + tax
            if selling:
                sales += amount
            else:
                spent += amount
            commissions += comm
            taxes += tax
            qty[i] = owned + filled
            names += int(qty[i] > 0) - int(owned > 0)
            if not qty[i]:
                mark[i] = 0
            if cash < 0 or qty[i] < 0 or names > MAX_NAMES:
                raise ArithmeticError("cash or position invariant")
            fills.append(dict(day=day, column=i, side="sell" if selling else "buy",
                              requested=q, adjusted_request=intended, filled=filled,
                              cancelled=intended-filled, reason=reason,
                              open=op/100 if op else None, pre_close=pc/100 if pc else None,
                              shares_before=owned, shares_after=int(qty[i]),
                              amount=amount/100, commission=comm/100, tax=tax/100,
                              cash_before=cash_before/100, cash_after=cash/100))

        # Closing data are consulted only after all opening fills have been decided.
        value = cash
        for raw in np.flatnonzero(qty):
            i = int(raw)
            if i in quotes:
                close = _fen(bar[3, i])
                if close <= 0:
                    raise ValueError("invalid closing mark")
                mark[i] = close
            mv = int(qty[i]) * int(mark[i])
            value += mv
            if i not in quotes:
                frozen += mv
            holdings.append(dict(day=day, column=i, shares=int(qty[i]),
                                 mark=int(mark[i])/100, value=mv/100, frozen=i not in quotes))

        fee = commissions + taxes
        if cash != self._cash + adjustment + sales - spent - fee:
            raise ArithmeticError("cash reconciliation")
        nav = value / INITIAL_FEN
        peak = max(self.peak, nav)
        drawdown = 1 - nav / peak
        turn = self.turn + (sales + spent)/prior
        self._cash, self._shares, self._mark = cash, qty, mark
        self._last = day
        self.peak, self.mdd, self.turn = peak, max(self.mdd, drawdown), turn
        self._cost += fee
        self.orders.extend(fills)
        self.adjustments.extend(events)
        self.holdings.extend(holdings)
        self.log.append(dict(day=day, nav=nav, equity=value/100, cash=cash/100,
                             drawdown=drawdown, turn=turn, cost=self.cost,
                             frozen=frozen/100, positions=names, cash_open=account["cash"],
                             adjusted_cash_credit=adjustment/100, sold=sales/100,
                             bought=spent/100, commission=commissions/100, tax=taxes/100))

    def score(self):
        return (-round(self.nav, 6), self.mdd, self.turn)


def replay(feed, first_day, responders):
    """Each callback sees data through the preceding close only."""
    tape = Tape()
    books = {key: CashBook() for key in responders}
    for day, frame in feed:
        if day < first_day:
            tape.push(day, frame)
            continue
        x = tape.view()
        n = len(tape.index)
        decisions = {}
        for key, callback in responders.items():
            b = books[key]
            a = b.account(n)
            result = callback(x.copy(), a.copy(), len(b.log))
            decisions[key] = validate_orders(result, n, a)
        current = tape.push(day, frame)
        for key, book in books.items():
            book.settle(day, current, decisions[key])
    return books


def export(books, out):
    out = Path(out)
    export_curves(books, out)
    for seat, b in books.items():
        pd.DataFrame(b.holdings).to_csv(out/(seat+"_holdings.csv"), index=False)
        pd.DataFrame(b.adjustments).to_csv(out/(seat+"_adjustments.csv"), index=False)
