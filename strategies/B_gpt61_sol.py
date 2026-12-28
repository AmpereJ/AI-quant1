# 自适应广度趋势与分散动量策略
# 当市场持续急速反转、强势股同步崩跌或历史量价关系失去延续性时，本策略可能失效。
import numpy as np


def _mean(a, axis=0):
    valid = np.isfinite(a)
    count = np.sum(valid, axis=axis)
    total = np.sum(np.where(valid, a, 0.0), axis=axis)
    return total / np.maximum(count, 1)


def _rank(v, mask):
    result = np.zeros(v.shape[0], dtype=np.float64)
    ids = np.flatnonzero(mask & np.isfinite(v))
    if ids.size == 0:
        return result
    order = np.argsort(v[ids], kind="mergesort")
    sorted_ids = ids[order]
    values = v[sorted_ids]
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    ends = np.r_[starts[1:], ids.size]
    ranks = 0.5 * (starts + ends - 1) / max(ids.size - 1, 1)
    result[sorted_ids] = np.repeat(ranks, ends - starts)
    return result


def select(x, account, step):
    p = x["price"]
    n = p.shape[1]
    if n == 0:
        return {}

    equity = float(account["equity"])
    if not np.isfinite(equity) or equity <= 0.0:
        return {}

    close = x["close"]
    raw_ret = x["ret"]
    amount = x["amount"]
    px = close[-1]
    shares = account["shares"]
    sellable = account["sellable"]
    mark = account["mark"]
    held = shares > 0

    valid_px = np.isfinite(px) & (px > 0.0)
    valid_last = (
        valid_px
        & np.isfinite(p[-1])
        & (p[-1] > 0.0)
        & np.isfinite(x["pre_close"][-1])
        & (x["pre_close"][-1] > 0.0)
    )
    frozen = held & (~valid_last | (sellable <= 0))
    marked = np.where(
        valid_px,
        px,
        np.where(np.isfinite(mark) & (mark > 0.0), mark, 0.0),
    )
    frozen_value = float(np.sum(np.where(frozen, shares * marked, 0.0)))

    r = np.where(np.isfinite(raw_ret), np.clip(raw_ret, -0.30, 0.30), np.nan)
    count20 = np.sum(np.isfinite(r[-20:]), axis=0)
    count60 = np.sum(np.isfinite(r[-60:]), axis=0)
    count120 = np.sum(np.isfinite(p), axis=0)

    ma20 = _mean(p[-20:])
    ma60 = _mean(p[-60:])
    mean20 = _mean(r[-20:])
    mean60 = _mean(r[-60:])
    var20 = np.maximum(_mean(r[-20:] * r[-20:]) - mean20 * mean20, 0.0)
    var60 = np.maximum(_mean(r[-60:] * r[-60:]) - mean60 * mean60, 0.0)
    vol20 = np.sqrt(var20)
    vol60 = np.sqrt(var60)
    downside = np.sqrt(_mean(np.minimum(r[-20:], 0.0) ** 2))
    peak20 = np.max(np.where(np.isfinite(p[-20:]), p[-20:], 0.0), axis=0)
    peak60 = np.max(np.where(np.isfinite(p[-60:]), p[-60:], 0.0), axis=0)

    safe_p = np.where(np.isfinite(p) & (p > 0.0), p, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        m5 = np.log(safe_p[-1] / safe_p[-6])
        m20 = np.log(safe_p[-1] / safe_p[-21])
        m60 = np.log(safe_p[-6] / safe_p[-66])
        m120 = np.log(safe_p[-6] / safe_p[0])
        trend = np.log(safe_p[-1] / ma20) + 0.5 * np.log(ma20 / ma60)
        draw20 = safe_p[-1] / np.maximum(peak20, 1e-12) - 1.0
        draw60 = safe_p[-1] / np.maximum(peak60, 1e-12) - 1.0

    history = (
        valid_last
        & (count20 >= 19)
        & (count60 >= 57)
        & (count120 >= 112)
        & np.isfinite(m5)
        & np.isfinite(m20)
        & np.isfinite(m60)
        & np.isfinite(m120)
        & (ma20 > 0.0)
        & (ma60 > 0.0)
    )

    market_valid = np.isfinite(raw_ret) & np.isfinite(close) & (close > 0.0)
    market_count = np.sum(market_valid, axis=1)
    market_ret = np.sum(
        np.where(market_valid, np.clip(raw_ret, -0.08, 0.08), 0.0),
        axis=1,
    ) / np.maximum(market_count, 1)
    market_ret = np.where(market_count >= 20, market_ret, 0.0)

    market20 = float(np.expm1(np.sum(np.log1p(market_ret[-20:]))))
    market60 = float(np.expm1(np.sum(np.log1p(market_ret[-60:]))))
    breadth_mask = history
    breadth_count = int(np.sum(breadth_mask))
    if breadth_count > 0:
        breadth20 = float(np.sum(breadth_mask & (p[-1] > ma20))) / breadth_count
        breadth60 = float(np.sum(breadth_mask & (p[-1] > ma60))) / breadth_count
    else:
        breadth20 = 0.5
        breadth60 = 0.5

    market_path = np.cumsum(np.log1p(market_ret[-60:]))
    market_draw = float(np.expm1(market_path[-1] - np.max(market_path)))
    exposure = float(np.clip(
        0.70
        + 3.5 * market20
        + 1.3 * market60
        + 0.60 * (breadth20 - 0.5)
        + 0.30 * (breadth60 - 0.5),
        0.0,
        0.95,
    ))
    if market_draw < -0.10:
        exposure *= float(np.clip((market_draw + 0.22) / 0.12, 0.0, 1.0))
    if market20 < -0.08 and breadth20 < 0.25:
        exposure = min(exposure, 0.15)

    a20 = _mean(amount[-20:])
    a5 = _mean(amount[-5:])
    liquid = (
        np.isfinite(a20)
        & (a20 >= 15000.0)
        & np.isfinite(a5)
        & (a5 >= 10000.0)
    )
    sound = (
        history
        & liquid
        & (vol20 >= 0.003)
        & (vol60 <= 0.065)
        & (p[-1] >= ma60 * 0.97)
        & (p[-1] >= ma20 * 0.95)
        & (ma20 >= ma60 * 0.97)
        & (m60 > -0.04)
        & (m20 > -0.08)
        & (m20 < 0.55)
        & (m5 > -0.10)
        & (draw20 > -np.clip(5.0 * vol20, 0.09, 0.18))
        & (draw60 > -0.26)
    )

    risk_adjusted = m60 / np.maximum(vol60 * np.sqrt(60.0), 0.025)
    efficiency = mean20 / np.maximum(_mean(np.abs(r[-20:])), 0.003)
    momentum_weight = float(np.clip(0.5 + 3.0 * market20, 0.15, 0.85))
    score = (
        0.23 * _rank(m60, sound)
        + 0.16 * _rank(m120, sound)
        + (0.08 + 0.08 * momentum_weight) * _rank(m20, sound)
        + 0.14 * _rank(risk_adjusted, sound)
        + 0.12 * _rank(-downside, sound)
        + 0.09 * _rank(efficiency, sound)
        + 0.06 * _rank(trend, sound)
        + (0.12 - 0.08 * momentum_weight) * _rank(-m5, sound)
    )

    investable = max(0.0, exposure * equity - frozen_value)
    frozen_count = int(np.sum(frozen))
    slots = min(16, max(0, 30 - frozen_count))
    if investable < equity * 0.035:
        slots = 0
    elif slots > 0:
        slots = min(slots, max(1, int(np.ceil(investable / (0.060 * equity)))))

    selected = np.empty(0, dtype=np.int64)
    target = np.zeros(n, dtype=np.int64)
    goal = np.zeros(n, dtype=np.float64)

    if slots > 0:
        max_lot_value = min(0.068 * equity, 1.45 * investable / slots)
        buy_ok = (
            valid_last
            & (px >= 2.5)
            & (100.0 * px <= max_lot_value)
            & np.isfinite(raw_ret[-1])
            & (raw_ret[-1] < 0.094)
            & (raw_ret[-1] > -0.085)
            & np.isfinite(amount[-1])
            & (amount[-1] >= 6000.0)
        )
        eligible = sound & ~frozen & (buy_ok | held)
        adjusted_score = score + 0.065 * held
        candidates = np.flatnonzero(eligible)

        if candidates.size > 0:
            order = np.argsort(-adjusted_score[candidates], kind="mergesort")
            candidates = candidates[order[:160]]
            rr = r[-60:, candidates]
            rr = np.where(np.isfinite(rr), rr, 0.0)
            rr = rr - np.mean(rr, axis=0)
            norms = np.sqrt(np.sum(rr * rr, axis=0))
            rr = rr / np.maximum(norms, 1e-10)
            correlations = np.clip(rr.T @ rr, -1.0, 1.0)
            available = np.ones(candidates.size, dtype=bool)
            max_corr = np.zeros(candidates.size, dtype=np.float64)
            chosen = []
            for _ in range(min(slots, candidates.size)):
                merit = (
                    adjusted_score[candidates]
                    - 0.20 * np.maximum(max_corr - 0.35, 0.0)
                )
                merit = np.where(available, merit, -np.inf)
                j = int(np.argmax(merit))
                chosen.append(int(candidates[j]))
                available[j] = False
                max_corr = np.maximum(max_corr, correlations[:, j])
            selected = np.array(chosen, dtype=np.int64)

            weights = 1.0 / np.maximum(vol20[selected], 0.012)
            weights = np.clip(weights / np.mean(weights), 0.80, 1.20)
            weights /= np.sum(weights)
            goals = np.minimum(investable * weights, 0.087 * equity)
            goal[selected] = goals
            lots = np.floor(goals / (100.0 * px[selected])).astype(np.int64)
            lots = np.maximum(lots, 0)
            values = lots * 100.0 * px[selected]
            remaining = investable - float(np.sum(values))
            lot_values = 100.0 * px[selected]

            for _ in range(3 * selected.size):
                permitted = (
                    (lot_values <= remaining)
                    & (values + lot_values <= 0.087 * equity)
                )
                if not np.any(permitted):
                    break
                merit = (goals - values) / np.maximum(goals, 1.0)
                merit += 0.02 * score[selected]
                merit = np.where(permitted, merit, -np.inf)
                j = int(np.argmax(merit))
                lots[j] += 1
                values[j] += lot_values[j]
                remaining -= lot_values[j]

            target[selected] = lots * 100

    orders = {}
    cash_available = max(0.0, float(account["cash"]))
    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[selected] = True

    for i in np.flatnonzero(held & ~frozen):
        i = int(i)
        available_shares = int(sellable[i])
        current_shares = int(shares[i])
        desired = int(target[i])
        quantity = 0

        if not selected_mask[i] or desired == 0:
            quantity = min(current_shares, available_shares)
            if quantity < current_shares:
                quantity = (quantity // 100) * 100
        elif current_shares > desired:
            reduction = current_shares - desired
            reduction_value = reduction * px[i]
            threshold = max(0.012 * equity, 0.20 * goal[i])
            if reduction_value >= threshold:
                quantity = min(reduction // 100 * 100, available_shares // 100 * 100)

        if quantity > 0:
            if quantity > 10000000:
                quantity = 10000000
            orders[i] = -int(quantity)
            conservative_proceeds = quantity * px[i] * 0.90
            cash_available += max(
                0.0,
                conservative_proceeds
                - max(5.0, conservative_proceeds * 0.0008)
                - conservative_proceeds * 0.0005,
            )

    cash_available = max(0.0, cash_available - max(100.0, 0.003 * equity))
    buy_ids = []
    buy_quantities = []
    buy_prices = []

    for i in selected:
        i = int(i)
        if i in orders or not valid_last[i]:
            continue
        difference = int(target[i]) - int(shares[i])
        quantity = min(10000000, max(0, difference // 100 * 100))
        if quantity <= 0:
            continue
        if held[i] and quantity * px[i] < max(0.010 * equity, 0.18 * goal[i]):
            continue
        buy_ids.append(i)
        buy_quantities.append(quantity)
        buy_prices.append(float(px[i]) * 1.10)

    if buy_ids:
        ids = np.array(buy_ids, dtype=np.int64)
        quantities = np.array(buy_quantities, dtype=np.int64)
        prices = np.array(buy_prices, dtype=np.float64)
        costs = quantities * prices
        estimated_cost = float(np.sum(costs + np.maximum(5.0, 0.0008 * costs)))

        if estimated_cost > cash_available:
            scale = cash_available / max(estimated_cost, 1.0)
            quantities = (np.floor(quantities * scale / 100.0) * 100).astype(np.int64)

        costs = quantities * prices
        fees = np.where(quantities > 0, np.maximum(5.0, costs * 0.0008), 0.0)
        remaining = cash_available - float(np.sum(costs + fees))
        priority = np.argsort(-score[ids], kind="mergesort")

        for j in priority:
            if quantities[j] >= buy_quantities[j]:
                continue
            old_value = quantities[j] * prices[j]
            new_value = (quantities[j] + 100) * prices[j]
            old_fee = max(5.0, old_value * 0.0008) if quantities[j] else 0.0
            new_fee = max(5.0, new_value * 0.0008)
            incremental_cost = new_value - old_value + new_fee - old_fee
            if incremental_cost <= remaining:
                quantities[j] += 100
                remaining -= incremental_cost

        projected_count = int(np.sum(held))
        for i, quantity in orders.items():
            if quantity < 0 and -quantity == int(shares[i]):
                projected_count -= 1

        for j in priority:
            i = int(ids[j])
            quantity = int(quantities[j])
            if quantity <= 0:
                continue
            if not held[i]:
                if projected_count >= 30:
                    continue
                projected_count += 1
            orders[i] = quantity

    return orders
