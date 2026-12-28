# 挖坑捞金十二仓轮动
# 我在升势挖坑时买入，反弹3%即卖
# 单边急跌或阴跌行情会吃亏
import numpy as np


def _safe_ratio(a, b, n):
    out = np.full(n, np.nan)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0.0)
    if ok.any():
        np.divide(a, b, out=out, where=ok)
    return out


def select(x, account, step):
    cl = x['close']
    pr = x['price']
    amt = x['amount']
    rt = x['ret']
    shares = account['shares']
    sellable = account['sellable']
    equity = float(account['equity'])
    cash = float(account['cash'])

    n = int(cl.shape[1])
    if n <= 0 or (not np.isfinite(equity)) or equity <= 1000.0:
        return {}

    max_slots = 12
    pos_frac = 0.088

    fin = np.isfinite(pr)
    valid_now = fin[-1] & np.isfinite(cl[-1]) & (cl[-1] > 0.0)

    mom5 = _safe_ratio(pr[-1], pr[-6], n) - 1.0
    mom20 = _safe_ratio(pr[-1], pr[-21], n) - 1.0
    mom60 = _safe_ratio(pr[-1], pr[-61], n) - 1.0

    pm = pr[-60:]
    hi60 = np.where(np.isfinite(pm), pm, -np.inf).max(axis=0)
    dd60 = np.full(n, np.nan)
    okd = valid_now & np.isfinite(hi60) & (hi60 > 0.0)
    if okd.any():
        np.divide(pr[-1], hi60, out=dd60, where=okd)
    dd60 = dd60 - 1.0

    c6 = fin[-6:].sum(axis=0)
    c61 = fin[-61:].sum(axis=0)
    amtw = amt[-5:]
    amt5 = np.where(np.isfinite(amtw), amtw, 0.0).sum(axis=0)

    r0 = rt[-1]

    base = valid_now & (c6 >= 6) & (c61 >= 55)
    base &= (cl[-1] >= 2.0)
    base &= (amt5 >= 30000.0)
    base &= np.isfinite(r0) & (r0 > -0.055) & (r0 < 0.07)
    base &= (cl[-1] <= 0.00095 * equity)

    broad = valid_now & (c6 >= 6) & (amt5 >= 15000.0)

    held = shares > 0
    sell_mask = held & valid_now & (
        (mom5 >= 0.03)
        | (mom60 <= 0.01)
        | (mom5 <= -0.13)
        | (mom20 <= -0.08)
        | (c6 < 6)
        | (cl[-1] < 1.5)
    )

    orders = {}
    sell_ids = np.flatnonzero(sell_mask)
    for i in sell_ids:
        q = int(sellable[i])
        if q > 0:
            orders[int(i)] = -q

    cand = base & (~held)
    cand &= (mom60 > 0.04) & (mom5 >= -0.08) & (mom5 <= 0.01)
    cand &= (mom20 > -0.06) & (dd60 >= -0.15)

    gate = True
    liqv = mom5[broad & np.isfinite(mom5)]
    if liqv.size >= 50:
        if float(np.median(liqv)) < -0.045:
            gate = False

    slots = max_slots - (int(held.sum()) - int(sell_ids.size))
    if slots > 0 and gate:
        score = mom60 - 0.5 * np.clip(mom5, -0.08, 0.01)
        score = np.where(cand & np.isfinite(score), score, -np.inf)
        idx = np.flatnonzero(score > -np.inf)
        if idx.size > 0:
            k = int(min(slots, idx.size))
            if idx.size > k:
                part = np.argpartition(score[idx], idx.size - k)
                top = idx[part[(idx.size - k):]]
            else:
                top = idx
            top = top[np.argsort(-score[top])]
            proceeds = 0.0
            for i in sell_ids:
                proceeds += float(sellable[i]) * float(cl[-1, i])
            avail = cash + 0.97 * proceeds - 0.001 * equity
            if avail > 0.0:
                for j in top:
                    est = float(cl[-1, j]) * 1.01
                    lot_val = 100.0 * est
                    lots_cap = int((pos_frac * equity) // lot_val)
                    lots_cash = int(avail // (lot_val * 1.0009))
                    lots = lots_cap if lots_cap < lots_cash else lots_cash
                    if lots < 1:
                        continue
                    q = lots * 100
                    if q * est < 4000.0:
                        continue
                    orders[int(j)] = int(q)
                    avail -= q * est * 1.0009
    return orders