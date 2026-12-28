# 澄明动量轮动
# 我只在信号居前时买入，弱势先减仓
# 震荡反转时会吃亏
import numpy as np


def _rank(v):
    v = np.asarray(v, dtype=np.float64)
    out = np.full(v.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(v)
    n = int(np.count_nonzero(ok))
    if n == 0:
        return out
    idx = np.flatnonzero(ok)
    vals = v[idx]
    _, inv, cnt = np.unique(vals, return_inverse=True, return_counts=True)
    starts = np.cumsum(cnt) - cnt
    out[idx] = (starts[inv] + 0.5 * (cnt[inv] - 1.0) + 0.5) / n
    return out


def _nanmean(a):
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    cnt = np.sum(ok, axis=0)
    total = np.sum(np.where(ok, a, 0.0), axis=0)
    out = np.full(a.shape[1], np.nan, dtype=np.float64)
    np.divide(total, cnt, out=out, where=cnt > 0)
    return out


def _nanstd(a):
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    cnt = np.sum(ok, axis=0)
    total = np.sum(np.where(ok, a, 0.0), axis=0)
    mean = np.full(a.shape[1], np.nan, dtype=np.float64)
    np.divide(total, cnt, out=mean, where=cnt > 0)
    d = np.where(ok, a - mean[None, :], 0.0)
    var = np.sum(d * d, axis=0)
    out = np.full(a.shape[1], np.nan, dtype=np.float64)
    np.divide(var, cnt, out=out, where=cnt > 0)
    return np.sqrt(np.maximum(out, 0.0))


def _ratio(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    np.divide(a, b, out=out, where=ok)
    return out


def _median(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    return float(np.median(v))


def select(x, account, step):
    p = np.asarray(x["price"], dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 80 or p.shape[1] < 3:
        return {}
    n = p.shape[1]

    close_a = np.asarray(x["close"], dtype=np.float64)
    open_a = np.asarray(x["open"], dtype=np.float64)
    high_a = np.asarray(x["high"], dtype=np.float64)
    low_a = np.asarray(x["low"], dtype=np.float64)
    pre_a = np.asarray(x["pre_close"], dtype=np.float64)
    vol_a = np.asarray(x["vol"], dtype=np.float64)
    amt_a = np.asarray(x["amount"], dtype=np.float64)
    ret_a = np.asarray(x["ret"], dtype=np.float64)

    close = close_a[-1]
    open_last = open_a[-1]
    high_last = high_a[-1]
    low_last = low_a[-1]
    pre_last = pre_a[-1]
    vol_last = vol_a[-1]
    amt_last = amt_a[-1]
    last_ret = ret_a[-1]

    valid_p = np.isfinite(p) & (p > 0)
    rows = np.arange(p.shape[0], dtype=np.int64)[:, None]
    last = np.where(valid_p, rows, -1)
    last = np.maximum.accumulate(last, axis=0)
    safe = np.maximum(last, 0)
    pff = p[safe, np.arange(n, dtype=np.int64)[None, :]].copy()
    pff[last < 0] = np.nan

    hist_count = np.sum(valid_p, axis=0)
    recent_count = np.sum(valid_p[-10:], axis=0)

    base = (
        (hist_count >= 80)
        & (recent_count >= 7)
        & valid_p[-1]
        & np.isfinite(close)
        & (close > 2.0)
        & np.isfinite(open_last)
        & (open_last > 0)
        & np.isfinite(high_last)
        & (high_last > 0)
        & np.isfinite(low_last)
        & (low_last > 0)
        & np.isfinite(pre_last)
        & (pre_last > 0)
        & np.isfinite(vol_last)
        & (vol_last > 0)
        & np.isfinite(amt_last)
        & (amt_last > 0)
        & np.isfinite(last_ret)
    )

    m5 = _ratio(pff[-1], pff[-6]) - 1.0
    m20 = _ratio(pff[-1], pff[-21]) - 1.0
    m20_ex5 = _ratio(pff[-6], pff[-26]) - 1.0
    m60_ex5 = _ratio(pff[-6], pff[-66]) - 1.0
    r20 = _ratio(pff[-1], pff[-21]) - 1.0
    r60 = _ratio(pff[-1], pff[-61]) - 1.0

    ma20 = _nanmean(pff[-20:])
    ma60 = _nanmean(pff[-60:])
    max60 = np.max(pff[-60:], axis=0)
    breakout = _ratio(pff[-1], max60) - 1.0

    q = pff[-60:]
    runmax = np.maximum.accumulate(q, axis=0)
    dd = _ratio(q, runmax) - 1.0
    ddmin = np.min(dd, axis=0)

    ret_clean = np.where(np.isfinite(ret_a), ret_a, np.nan)
    vol20 = _nanstd(ret_clean[-20:])

    amt_ok = np.isfinite(amt_a) & (amt_a > 0)
    amt_safe = np.where(amt_ok, amt_a, 1.0)
    la = np.where(amt_ok, np.log1p(amt_safe), np.nan)
    liq = _nanmean(la[-20:])
    amt_clean = np.where(amt_ok, amt_a, np.nan)
    a5 = _nanmean(amt_clean[-5:])
    a20 = _nanmean(amt_clean[-20:])
    vr = _ratio(a5, a20)

    span = high_last - low_last
    intra = np.full(n, 0.5, dtype=np.float64)
    intra_ok = (
        np.isfinite(close)
        & np.isfinite(high_last)
        & np.isfinite(low_last)
        & (span > 0)
    )
    np.divide(close - low_last, span, out=intra, where=intra_ok)
    intra = np.clip(intra, 0.0, 1.0)

    liq_rank = _rank(liq)
    core = (
        base
        & np.isfinite(m5)
        & np.isfinite(m20)
        & np.isfinite(m20_ex5)
        & np.isfinite(m60_ex5)
        & np.isfinite(vol20)
        & np.isfinite(ddmin)
        & np.isfinite(liq)
        & np.isfinite(breakout)
        & np.isfinite(intra)
    )

    market_ok = (
        (hist_count >= 80)
        & np.isfinite(close)
        & (close > 0)
        & np.isfinite(pff[-1])
        & np.isfinite(pff[-21])
        & np.isfinite(pff[-61])
        & np.isfinite(ma20)
        & np.isfinite(ma60)
    )
    n_market = int(np.count_nonzero(market_ok))
    if n_market > 0:
        b20 = np.count_nonzero((pff[-1] > ma20) & market_ok) / n_market
        b60 = np.count_nonzero((pff[-1] > ma60) & market_ok) / n_market
        med20 = _median(r20[market_ok])
        med60 = _median(r60[market_ok])
        volmed = _median(vol20[market_ok])
        g = (
            0.5
            + 1.1 * (0.5 * (b20 + b60) - 0.5)
            + 0.18 * np.tanh(10.0 * med20)
            + 0.12 * np.tanh(6.0 * med60)
            - 0.12 * np.clip((volmed - 0.035) / 0.03, 0.0, 1.0)
        )
        g = float(np.clip(g, 0.0, 1.0))
    else:
        g = 0.5

    gross = 0.35 + 0.60 * g

    r_rev5 = _rank(-m5)
    r_rev20 = _rank(-m20)
    r_m20 = _rank(m20_ex5)
    r_m60 = _rank(m60_ex5)
    rv = _rank(-vol20)
    rd = _rank(ddmin)
    r_low = 0.6 * np.where(np.isfinite(rv), rv, 0.5) + 0.4 * np.where(
        np.isfinite(rd), rd, 0.5
    )
    r_break = _rank(breakout)
    r_risk = _rank(_ratio(m20_ex5, vol20 + 0.01))
    r_intra = _rank(intra)
    r_vr = _rank(vr)

    score = np.zeros(n, dtype=np.float64)
    wsum = 0.0
    for r, w in (
        (r_rev5, 0.20 - 0.10 * g),
        (r_rev20, 0.12 - 0.08 * g),
        (r_m20, 0.14 + 0.20 * g),
        (r_m60, 0.10 + 0.12 * g),
        (r_low, 0.16 - 0.04 * g),
        (r_break, 0.06 + 0.10 * g),
        (liq_rank, 0.07),
        (r_risk, 0.06),
        (r_intra, 0.03),
        (r_vr, 0.04),
    ):
        score += w * np.where(np.isfinite(r), r, 0.5)
        wsum += w
    score /= wsum
    score[~core] = np.nan

    eligible = core & (liq_rank >= 0.2)
    if np.count_nonzero(eligible) < 3:
        eligible = core
    n_el = int(np.count_nonzero(eligible))
    if n_el < 3:
        return {}
    if float(np.std(score[eligible])) < 1e-12:
        return {}

    cash = float(account["cash"])
    if not np.isfinite(cash):
        cash = 0.0
    shares = np.asarray(account["shares"], dtype=np.int64)
    sellable = np.asarray(account["sellable"], dtype=np.int64)
    mark = np.asarray(account["mark"], dtype=np.float64)
    equity = float(account["equity"])
    if not np.isfinite(equity) or equity <= 0:
        equity = cash + float(np.nansum(shares.astype(np.float64) * mark))
    equity = max(equity, 1.0)

    tradable_now = np.isfinite(close) & (close > 0)
    cur_px = np.where(tradable_now, close, mark)
    cur_px = np.where(np.isfinite(cur_px) & (cur_px > 0), cur_px, np.nan)
    cur_val = np.where(
        np.isfinite(cur_px), shares.astype(np.float64) * cur_px, 0.0
    )
    held = shares > 0
    current_count = int(np.count_nonzero(held))
    score_rank = _rank(score)

    if g < 0.35:
        n_target = 8
    elif g < 0.65:
        n_target = 10
    else:
        n_target = 12
    n_target = min(n_target, n_el)
    target_value = min(0.082 * equity, gross * equity / max(n_target, 1))

    keep_frac = max(
        0.12 + 0.08 * g, min(0.60, 2.0 * n_target / max(n_el, 1))
    )
    held_valid = held & eligible & np.isfinite(score_rank)
    keep_idx = np.flatnonzero(held_valid & (score_rank <= keep_frac))
    if keep_idx.size > n_target:
        order = np.argsort(-score[keep_idx], kind="stable")
        keep_idx = keep_idx[order[:n_target]]

    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[keep_idx] = True
    unsellable = held & (sellable <= 0)
    keep_mask[unsellable] = True

    can_sell = (
        held
        & (sellable > 0)
        & tradable_now
        & np.isfinite(last_ret)
        & (last_ret > -0.095)
    )
    locked = held & (
        (sellable <= 0)
        | ~tradable_now
        | ~np.isfinite(last_ret)
        | (last_ret <= -0.095)
    )

    limit_value = max(0.105 * equity, 1.35 * target_value)
    over = keep_mask & can_sell & (cur_val > limit_value)
    keep_mask[over] = False

    for _ in range(32):
        projected_mask = keep_mask | locked
        projected_value = float(np.sum(cur_val[projected_mask]))
        if projected_value <= 1.15 * gross * equity:
            break
        cand = np.flatnonzero(keep_mask & can_sell & np.isfinite(score))
        if cand.size == 0:
            break
        worst = cand[np.argmin(score[cand])]
        keep_mask[worst] = False

    projected_mask = keep_mask | locked
    projected_value = float(np.sum(cur_val[projected_mask]))
    n_kept = int(np.count_nonzero(keep_mask))

    buy_ok = np.isfinite(last_ret) & (np.abs(last_ret) < 0.095)
    new_pool = eligible & ~held & np.isfinite(score) & buy_ok
    new_idx = np.flatnonzero(new_pool)
    if new_idx.size > 0:
        order = np.argsort(-score[new_idx], kind="stable")
        new_idx = new_idx[order]

    if target_value > 0:
        value_room = int(
            np.floor(max(gross * equity - projected_value, 0.0) / target_value)
        )
    else:
        value_room = 0
    n_new = min(
        max(n_target - n_kept, 0),
        value_room,
        max(30 - current_count, 0),
        int(new_idx.size),
    )

    target_mask = keep_mask.copy()
    if n_new > 0:
        target_mask[new_idx[:n_new]] = True

    orders = {}
    full_sell = held & ~keep_mask
    for i in np.flatnonzero(full_sell):
        q = min(int(sellable[i]), 10000000)
        if q > 0:
            orders[int(i)] = -q

    buy_qty = np.zeros(n, dtype=np.int64)
    for i in np.flatnonzero(target_mask):
        px = cur_px[i]
        if not tradable_now[i] or not np.isfinite(px) or px <= 0:
            continue
        if held[i]:
            if sellable[i] <= 0 or not buy_ok[i] or not np.isfinite(score[i]):
                continue
            if cur_val[i] >= 0.55 * target_value:
                continue
            desired = int(np.floor(target_value / px / 100.0)) * 100
            q = desired - int(shares[i])
        else:
            if not buy_ok[i]:
                continue
            desired = int(np.floor(target_value / px / 100.0)) * 100
            q = desired
        q = min(max(q, 0), 10000000)
        q = (q // 100) * 100
        if q >= 100:
            buy_qty[i] = q

    sell_qty = np.zeros(n, dtype=np.int64)
    for i, q in orders.items():
        if q < 0:
            sell_qty[i] = -q
    sell_ok = can_sell & (sell_qty > 0)
    sell_px = np.where(tradable_now, close, np.nan)
    sell_vals = np.where(
        sell_ok, sell_qty.astype(np.float64) * sell_px, 0.0
    )
    sell_fees = np.where(
        sell_ok,
        np.maximum(5.0, 0.0008 * sell_vals) + 0.0005 * sell_vals,
        0.0,
    )
    net_sell = max(float(np.sum(sell_vals - sell_fees)), 0.0)

    cash_budget = max(cash + net_sell, 0.0)
    invest_budget = max(gross * equity - projected_value, 0.0)
    budget = min(cash_budget, invest_budget) * 0.985
    if not np.isfinite(budget):
        budget = 0.0

    if budget > 0:
        bq = buy_qty.astype(np.float64)
        total = 0.0
        for _ in range(4):
            okb = (buy_qty >= 100) & np.isfinite(cur_px) & (cur_px > 0)
            bvals = np.where(okb, bq * cur_px, 0.0)
            bcost = np.where(
                okb, bvals + np.maximum(5.0, 0.0008 * bvals), 0.0
            )
            total = float(np.sum(bcost))
            if total <= budget or total <= 0:
                break
            scale = budget / total
            buy_qty = (
                np.floor(buy_qty.astype(np.float64) * scale / 100.0).astype(
                    np.int64
                )
                * 100
            )
            bq = buy_qty.astype(np.float64)
        if total > budget:
            buy_qty[:] = 0
    else:
        buy_qty[:] = 0

    for i in np.flatnonzero(buy_qty >= 100):
        orders[int(i)] = int(min(buy_qty[i], 10000000))

    if len(orders) > 60:
        items = list(orders.items())
        items.sort(key=lambda z: (0 if z[1] < 0 else 1, z[0]))
        orders = dict(items[:60])

    return orders