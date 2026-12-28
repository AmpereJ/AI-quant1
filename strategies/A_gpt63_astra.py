# 潮汐双轮：低流动性弹性与行业强势回踩轮动
# 当小盘股流动性持续枯竭、强势行业快速反转且市场宽度信号滞后时，策略可能出现连续亏损。
import numpy as np


def _rank(a, mask):
    b = np.sort(a[mask])
    if b.size == 0:
        return np.full(a.shape, 0.5)
    left = np.searchsorted(b, a, side="left")
    right = np.searchsorted(b, a, side="right")
    return (left + right) * (0.5 / b.size)


def _clip(a):
    return np.clip(a, 0.0, 1.0)


def _mean_valid(a, valid):
    return np.sum(np.where(valid, a, 0.0), axis=0) / np.maximum(
        1, np.sum(valid, axis=0)
    )


def _top(score, mask, count):
    idx = np.flatnonzero(mask)
    if idx.size <= count:
        return idx
    return idx[np.argsort(-score[idx], kind="stable")[:count]]


def select(x, account, step):
    close = x["close"]
    n = close.shape[1]
    equity = float(account["equity"])
    cash = float(account["cash"])

    if n == 0 or equity <= 0.0 or not np.isfinite(equity):
        return {}

    shares = account["shares"]
    sellable = account["sellable"]
    mark = account["mark"]
    held = shares > 0

    pre = x["pre_close"]
    op = x["open"]
    high = x["high"]
    low = x["low"]
    volume = x["vol"]
    amount = x["amount"]
    rawret = x["ret"]

    valid = (
        np.isfinite(rawret)
        & np.isfinite(close)
        & np.isfinite(pre)
        & np.isfinite(op)
        & np.isfinite(high)
        & np.isfinite(low)
        & np.isfinite(volume)
        & np.isfinite(amount)
        & (close > 0.0)
        & (pre > 0.0)
        & (op > 0.0)
        & (low > 0.0)
        & (high >= low)
        & (amount > 0.0)
        & (volume > 0.0)
    )

    if not np.any(valid[-1]):
        return {}

    history = valid.sum(axis=0)
    mature = history >= 103
    universe = (
        mature
        & valid[-1]
        & (valid[-25:].sum(axis=0) >= 23)
    )

    if not np.any(universe):
        return {}

    ref = np.where(valid, pre, 1.0)
    px = np.where(valid[-1], close[-1], 0.0)
    r = np.where(valid, np.clip(rawret, -0.28, 0.28), 0.0)
    lr = np.log1p(r)
    lp = np.cumsum(lr, axis=0)
    last = lp[-1]

    la = np.log(np.where(valid, np.maximum(amount, 1.0), 1.0))
    lv = np.log(np.where(valid, np.maximum(volume, 1.0), 1.0))
    spread = np.where(
        valid, np.clip((high - low) / ref, 0.0, 0.35), 0.0
    )
    gap = np.log(
        np.where(valid, np.clip(op / ref, 0.7, 1.3), 1.0)
    )
    intraday = lr - gap

    market_mask = valid & mature[None, :]
    market = np.sum(
        np.where(market_mask, np.clip(lr, -0.065, 0.065), 0.0),
        axis=1
    ) / np.maximum(1, market_mask.sum(axis=1))

    m = market[-85:]
    centered = m - m.mean()
    beta = np.clip(
        np.sum(lr[-85:] * centered[:, None], axis=0)
        / (np.dot(centered, centered) + 0.00025),
        0.25,
        2.4
    )
    resid = np.where(
        valid[-85:],
        lr[-85:] - m[:, None] * beta[None, :],
        0.0
    )
    sigma = np.maximum(
        0.010,
        np.sqrt(_mean_valid(resid[-45:] ** 2, valid[-45:]))
    )

    def rank(a):
        return _rank(a, universe)

    def change(days):
        return last - lp[-days - 1]

    def excess(days):
        return change(days) - beta * market[-days:].sum()

    ma5 = lp[-5:].mean(axis=0)
    ma10 = lp[-10:].mean(axis=0)
    ma20 = lp[-20:].mean(axis=0)
    ma40 = lp[-40:].mean(axis=0)
    ma60 = lp[-60:].mean(axis=0)

    d3 = change(3)
    d5 = change(5)
    d10 = change(10)
    d20 = change(20)
    d60 = change(60)
    dd10 = last - np.max(lp[-10:], axis=0)
    dd30 = last - np.max(lp[-30:], axis=0)
    dd60 = last - np.max(lp[-60:], axis=0)

    breadth20 = 0.0
    breadth55 = 0.0
    for offset in range(3):
        end = lp.shape[0] - offset
        current = lp[end - 1]
        breadth20 += np.mean(
            current[universe] > lp[end - 20:end, universe].mean(axis=0)
        ) / 3.0
        breadth55 += np.mean(
            current[universe] > lp[end - 55:end, universe].mean(axis=0)
        ) / 3.0

    downside = np.mean(r[-3:, universe] < -0.065)
    recent_market = float(market[-5:].sum())
    medium_market = float(market[-20:].sum())

    base_amount = _mean_valid(la[-85:-8], valid[-85:-8])
    base_volume = _mean_valid(lv[-85:-8], valid[-85:-8])
    base_range = _mean_valid(spread[-85:-8], valid[-85:-8])

    def style_result(days):
        past = lp[-days - 3] - lp[-days - 38]
        liquid = _mean_valid(
            la[-days - 50:-days - 2],
            valid[-days - 50:-days - 2]
        )
        members = (
            universe
            & valid[-days]
            & valid[-days - 3]
            & valid[-days - 38]
        )
        if members.sum() < 40:
            return 0.0, 0.0
        realized = np.clip(
            last - lp[-days - 1] - gap[-days],
            -0.23,
            0.28
        )
        prior_rank = _rank(past, members)
        amount_rank = _rank(liquid, members)
        winners = members & (prior_rank >= 0.88)
        small = members & (amount_rank <= 0.18)
        benchmark = np.mean(realized[members])
        momentum_edge = (
            np.mean(realized[winners]) - benchmark
            if np.any(winners) else 0.0
        )
        size_edge = (
            np.mean(realized[small]) - benchmark
            if np.any(small) else 0.0
        )
        return momentum_edge, size_edge

    mom5, size5 = style_result(5)
    mom12, size12 = style_result(12)
    mom23, size23 = style_result(23)

    mom_edge = 0.30 * mom5 + 0.45 * mom12 + 0.25 * mom23
    size_edge = 0.30 * size5 + 0.45 * size12 + 0.25 * size23

    momentum_share = np.clip(
        0.42
        + 0.32 * np.tanh(mom_edge / 0.023)
        - 0.22 * np.tanh(size_edge / 0.019),
        0.10,
        0.90
    )

    stress = (
        0.39 * _clip((0.45 - breadth20) / 0.29)
        + 0.32 * _clip((0.43 - breadth55) / 0.29)
        + 0.13 * _clip((-medium_market - 0.035) / 0.075)
        + 0.13 * _clip((downside - 0.025) / 0.12)
    )
    if recent_market > 0.018 and breadth20 > 0.36:
        stress *= 0.52
    if mom_edge > 0.025 and recent_market > -0.018:
        stress *= 0.78

    exposure = float(np.clip(1.0 - stress, 0.12, 1.0))
    slots = int(np.clip(np.floor(11.0 * exposure + 0.5), 1, 11))
    trend_slots = int(np.floor(slots * momentum_share + 0.5))

    near_five = (
        valid[-65:]
        & (np.abs(np.abs(r[-65:]) - 0.05) * ref[-65:] <= 0.0052)
        & (
            ((r[-65:] > 0.0) & (close[-65:] >= high[-65:] - 0.001))
            | ((r[-65:] < 0.0) & (close[-65:] <= low[-65:] + 0.001))
        )
    )
    suspected_st = (
        (near_five[-20:].sum(axis=0) >= 1)
        | (near_five.sum(axis=0) >= 2)
    )
    suspected_st &= np.max(np.abs(r[-20:]), axis=0) < 0.058

    amount20 = _mean_valid(la[-21:-1], valid[-21:-1])
    amount5 = _mean_valid(la[-5:], valid[-5:])
    amount3 = _mean_valid(la[-3:], valid[-3:])
    range5 = _mean_valid(spread[-5:], valid[-5:])
    range25 = _mean_valid(spread[-30:-5], valid[-30:-5])
    vol_noise = np.sqrt(
        _mean_valid(
            (la[-21:-1] - amount20[None, :]) ** 2,
            valid[-21:-1]
        )
    )

    location = np.where(
        valid[-1],
        (close[-1] - low[-1]) / np.maximum(high[-1] - low[-1], 0.01),
        0.5
    )
    distribution = (
        (r[-1] < -0.042)
        & (la[-1] - amount20 > 0.65)
        & (location < 0.30)
    )
    collapse = (
        (d3 < -0.155)
        | (dd10 < -0.205)
        | ((r[-1] < -0.085) & (last < ma20))
        | distribution
    )

    quality = (
        universe
        & ~suspected_st
        & (px >= 2.8)
        & (base_amount > np.log(5500.0))
        & (amount5 > np.log(6000.0))
        & (base_range > 0.011)
        & (base_range < 0.115)
        & (np.max(np.abs(r[-30:]), axis=0) < 0.265)
        & ~collapse
    )
    affordable = (px * 100.0 <= equity * 0.0985) | held
    new_ok = (
        (r[-1] < 0.078)
        & (r[-1] > -0.065)
        & (d3 > -0.115)
        & (d5 < 0.205)
        & (la[-1] - amount20 < 1.50)
        & (valid[-10:].sum(axis=0) >= 9)
    )
    common = quality & affordable & (new_ok | held)

    impact = np.log(np.maximum(base_range, 0.004)) - 0.60 * base_amount
    smallness = (
        0.39 * rank(-base_amount) ** 3
        + 0.48 * rank(impact) ** 3
        + 0.13 * rank(-base_volume) ** 2
    )

    dry = (
        0.45 * rank(amount20 - amount3)
        + 0.25 * rank(-vol_noise)
        + 0.30 * rank(-range5 / np.maximum(range25, 0.008))
    )

    pullback = (
        0.50 * rank(-excess(3) / sigma)
        + 0.30 * rank(-excess(6) / sigma)
        + 0.20 * rank(-resid[-1] / sigma)
    )

    prior15 = lp[-3] - lp[-19]
    prior40 = lp[-3] - lp[-44]
    prior85 = lp[-5] - lp[-90]
    fast = rank(prior15)
    middle = rank(prior40)
    slow = rank(prior85)

    strength = (
        0.32 * fast
        + 0.34 * middle
        + 0.18 * slow
        + 0.16 * rank((ma10 - ma40) / sigma)
    )

    upside = np.sqrt(
        _mean_valid(np.maximum(resid[-70:-5], 0.0) ** 2, valid[-70:-5])
    )
    downside_vol = np.sqrt(
        _mean_valid(np.minimum(resid[-70:-5], 0.0) ** 2, valid[-70:-5])
    )
    elasticity = (
        0.38 * rank(beta)
        + 0.35 * rank(upside / np.maximum(downside_vol, 0.006))
        + 0.27 * rank(np.max(r[-70:-5], axis=0))
    )

    inside = rank(
        np.sum(np.clip(intraday[-25:-2], -0.08, 0.08), axis=0)
        / sigma
    )
    prior_high = np.max(lp[-63:-3], axis=0)
    proximity = rank((lp[-4] - prior_high) / sigma)
    smooth = rank((ma10 - ma60) / sigma)
    extension = (last - ma20) / sigma

    small_score = (
        2.62 * smallness
        + 0.79 * dry
        + 0.66 * pullback
        + 0.53 * strength
        + 0.48 * elasticity
        + 0.24 * inside
        + 0.18 * proximity
        - 0.24 * _clip((-dd30 - 0.095) / 0.095)
        - 0.30 * _clip((extension - 3.0) / 2.0)
    )

    trend_score = (
        1.08 * fast ** 3
        + 1.12 * middle ** 3
        + 0.53 * slow ** 2
        + 0.48 * smooth
        + 0.35 * inside
        + 0.31 * proximity
        + 0.68 * dry
        + 0.53 * pullback
        + 0.25 * elasticity
        - 0.48 * _clip((extension - 3.4) / 2.6)
        - 0.36 * _clip((-dd10 - 0.075) / 0.085)
    )

    healthy_winner = (
        (last > ma10)
        & (ma10 > ma20)
        & (ma20 > ma40)
        & (d20 > 0.045)
        & (dd10 > -0.08)
    )
    small_score += held * (
        0.46 + 0.23 * healthy_winner.astype(float)
    )
    trend_score += held * (
        0.54 + 0.57 * healthy_winner.astype(float)
    )

    small_pool = (
        common
        & (rank(base_amount) < 0.46)
        & (d60 > -0.19)
        & (d20 > -0.115)
        & (dd30 > -0.175)
        & (last > ma60 - 0.115)
    )
    trend_pool = (
        common
        & (middle > 0.67)
        & (strength > 0.63)
        & (ma10 > ma40)
        & (last > ma60)
        & (last > ma20 - 0.85 * sigma)
        & (dd10 > -0.145)
        & (dd30 > -0.185)
        & ((d20 > 0.025) | (excess(20) > 0.075))
        & ((extension < 5.5) | held)
    )

    candidates = np.union1d(
        _top(small_score, small_pool, 125),
        _top(trend_score, trend_pool, 175)
    )
    candidates = np.union1d(
        candidates,
        np.flatnonzero(held & (small_pool | trend_pool))
    )

    selected = []

    if candidates.size > 0:
        peer_idx = np.flatnonzero(universe)
        z = np.clip(resid[-80:-6], -0.095, 0.095)
        z = z - z.mean(axis=0, keepdims=True)
        z /= np.maximum(
            np.sqrt(np.sum(z * z, axis=0, keepdims=True)), 1e-8
        )

        zc = np.ascontiguousarray(z[:, candidates].T)
        corr_selected = np.clip(zc @ zc.T, -1.0, 1.0)
        peer_effect = np.zeros(candidates.size)

        if peer_idx.size >= 16:
            zp = np.ascontiguousarray(z[:, peer_idx])
            peer_signal = (
                0.48 * rank(excess(22))
                + 0.32 * rank(excess(7))
                + 0.20 * rank(excess(3))
            )[peer_idx] - 0.5

            k = min(16, peer_idx.size - 1)
            for start in range(0, candidates.size, 64):
                end = min(start + 64, candidates.size)
                corr = zc[start:end] @ zp
                own = np.searchsorted(peer_idx, candidates[start:end])
                corr[np.arange(end - start), own] = -2.0
                nearest = np.argpartition(
                    corr, corr.shape[1] - k, axis=1
                )[:, -k:]
                similarity = np.take_along_axis(corr, nearest, axis=1)
                weights = np.maximum(similarity - 0.19, 0.0) ** 2
                peer_effect[start:end] = (
                    np.sum(weights * peer_signal[nearest], axis=1)
                    / (np.sum(weights, axis=1) + 0.10)
                )

        ts = trend_score[candidates] + 1.85 * peer_effect
        ss = small_score[candidates] + 0.68 * peer_effect
        tm = trend_pool[candidates]
        sm = small_pool[candidates]

        used = np.zeros(candidates.size, dtype=bool)
        penalty = np.zeros(candidates.size)
        related = np.zeros(candidates.size, dtype=np.int64)

        for j in range(slots):
            prefer_trend = (
                (j + 1) * trend_slots // slots
                > j * trend_slots // slots
            )
            choices = ((ts, tm), (ss, sm)) if prefer_trend else (
                (ss, sm), (ts, tm)
            )
            pick = -1
            for score, allowed in choices:
                eligible = allowed & ~used & (related < 2)
                if np.any(eligible):
                    adjusted = np.where(
                        eligible, score - penalty, -np.inf
                    )
                    pick = int(np.argmax(adjusted))
                    break
            if pick < 0:
                break

            selected.append(int(candidates[pick]))
            used[pick] = True
            similarity = corr_selected[pick]
            penalty += 0.58 * _clip((similarity - 0.34) / 0.35)
            related += (similarity > 0.52).astype(np.int64)

    wanted = np.zeros(n, dtype=bool)
    if selected:
        wanted[np.array(selected, dtype=np.int64)] = True

    orders = {}
    available = max(0.0, cash)
    retained_value = 0.0
    remaining_positions = 0

    for idx in np.flatnonzero(held):
        i = int(idx)
        qty = int(shares[i])
        allowed = min(qty, max(0, int(sellable[i])))
        price = float(mark[i])
        if not np.isfinite(price) or price <= 0.0:
            price = float(px[i])
        value = qty * price
        sell = 0

        if not wanted[i]:
            sell = allowed
            if sell < qty:
                sell = (sell // 100) * 100
        elif value > 0.165 * equity and price > 0.0:
            trim = int((value - 0.115 * equity) / (100.0 * price))
            sell = min(allowed // 100, max(0, trim)) * 100

        if sell > 10000000:
            sell = 10000000

        if sell > 0:
            orders[i] = -int(sell)

        likely_sale = (
            sell > 0
            and valid[-1, i]
            and r[-1, i] > -0.094
            and price > 0.0
        )
        if likely_sale:
            gross = sell * price * 0.985
            available += max(
                0.0, gross - max(5.0, gross * 0.0008) - gross * 0.0005 - 0.02
            )
            retained_value += (qty - sell) * price
            if qty > sell:
                remaining_positions += 1
        else:
            retained_value += value
            remaining_positions += 1

    target_value = equity * min(0.997, slots * 0.096)
    budget = min(
        max(0.0, available - 8.0),
        max(0.0, target_value - retained_value)
    )

    pending = [i for i in selected if not held[i]]
    pending.sort(key=lambda i: -float(px[i]))

    for j, i in enumerate(pending):
        if budget < 100.0 or remaining_positions >= 30:
            break
        price = float(px[i])
        if price <= 0.0:
            continue

        estimate = float(np.ceil(price * 101.2) / 100.0)
        lot = estimate * 100.0
        left = len(pending) - j
        allocation = min(
            equity * 0.0995,
            budget,
            max(budget / max(1, left) * 1.055, min(lot + 5.1, budget))
        )
        lots = min(100000, int(allocation / lot))

        while lots > 0:
            gross = lots * lot
            cost = gross + max(5.0, gross * 0.0008) + 0.02
            if cost <= budget and gross <= equity * 0.0995:
                break
            lots -= 1

        if lots <= 0:
            continue

        orders[i] = int(lots * 100)
        budget -= cost
        remaining_positions += 1

    if budget >= equity * 0.022:
        for i in selected:
            if not held[i] or i in orders or not valid[-1, i]:
                continue
            value = float(shares[i]) * float(px[i])
            if value >= equity * 0.068 or r[-1, i] >= 0.075:
                continue
            if last[i] < ma20[i] - 0.5 * sigma[i]:
                continue

            estimate = float(np.ceil(px[i] * 101.2) / 100.0)
            if estimate <= 0.0:
                continue

            room = equity * 0.0995 - float(shares[i]) * estimate
            lot = estimate * 100.0
            lots = min(
                100000,
                int(max(0.0, min(room, budget - 5.1)) / lot)
            )
            if lots <= 0:
                continue

            gross = lots * lot
            cost = gross + max(5.0, gross * 0.0008) + 0.02
            if cost <= budget and gross >= min(2600.0, equity * 0.025):
                orders[i] = int(lots * 100)
                budget -= cost

    return orders