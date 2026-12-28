# 回调动量多因子稳健组合
# 当横截面收益排序失去延续性、涨跌停导致开盘无法成交或成交长期清淡时，本策略会失效。
import numpy as np

def _rank01(a, mask):
    n = a.shape[0]
    out = np.zeros(n, dtype=np.float64)
    idx = np.flatnonzero(mask)
    m = idx.size
    if m == 0:
        return out
    v = np.asarray(a[idx], dtype=np.float64)
    finite = np.isfinite(v)
    if not finite.all():
        if finite.any():
            rep = np.median(v[finite])
        else:
            rep = 0.0
        v = np.where(finite, v, rep)
    uniq, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    starts = np.cumsum(cnt) - cnt
    den = max(m - 1, 1)
    ur = (starts.astype(np.float64) + (cnt.astype(np.float64) - 1.0) * 0.5) / den
    out[idx] = ur[inv]
    return out

def _rank_no(s, mask):
    n = s.shape[0]
    out = np.full(n, 1000000000, dtype=np.int64)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out
    v = np.asarray(s[idx], dtype=np.float64)
    v = np.where(np.isfinite(v), v, -1e100)
    ord_ = np.argsort(-v, kind="mergesort")
    out[idx[ord_]] = np.arange(idx.size, dtype=np.int64)
    return out

def _reduce_order(cur, sellable, desired):
    cur = int(cur)
    s = int(sellable)
    desired = int(desired)
    if cur <= 0 or s <= 0 or desired >= cur:
        return 0
    q = cur - desired
    if q <= 0:
        return 0
    q = (q // 100) * 100
    if q <= 0:
        return 0
    q = min(q, s, 10000000)
    if q <= 0:
        return 0
    if q == s:
        return int(q)
    q = int((q // 100) * 100)
    if q <= 0:
        return 0
    if q < s and s - q < 100 and s <= 10000000:
        return int(s)
    return q

def _clear_orders(shares, sellable):
    out = {}
    for i in np.flatnonzero(shares > 0):
        if len(out) >= 60:
            break
        s = int(sellable[i])
        if s <= 0:
            continue
        q = int(min(s, 10000000))
        if q < s and q % 100 != 0:
            q = int((q // 100) * 100)
        if q > 0:
            out[int(i)] = -int(q)
    return out

def _sale_net(q, px):
    q = float(q)
    px = float(px)
    if q <= 0:
        return 0.0
    gross = q * px
    if gross <= 0:
        return -5.0
    comm = max(5.0, gross * 0.0008)
    tax = gross * 0.0005
    return gross - comm - tax

def _buy_cost(q, px):
    q = float(q)
    px = float(px)
    if q <= 0:
        return 0.0
    if px <= 0:
        return 1e300
    gross = q * px
    return gross + max(5.0, gross * 0.0008)

def select(x, account, step):
    close = x["close"]
    if close.ndim != 2:
        return {}
    n = close.shape[1]
    if n <= 0:
        return {}
    cash = float(account["cash"])
    if not np.isfinite(cash):
        cash = 0.0
    equity = float(account["equity"])
    if not np.isfinite(equity) or equity <= 0:
        equity = max(cash, 0.0)
    shares = np.asarray(account["shares"], dtype=np.int64)
    sellable = np.asarray(account["sellable"], dtype=np.int64)
    mark = np.asarray(account["mark"], dtype=np.float64)
    if shares.shape[0] != n or sellable.shape[0] != n or mark.shape[0] != n:
        return {}

    with np.errstate(all="ignore"):
        ret_raw = x["ret"]
        rf = np.isfinite(ret_raw)
        rr = np.where(rf, np.clip(ret_raw, -0.45, 0.45), 0.0)
        g = 1.0 + rr
        cnt121 = np.sum(rf, axis=0)
        cnt60 = np.sum(rf[-60:, :], axis=0)
        cnt20 = np.sum(rf[-20:, :], axis=0)

        def _prod(k):
            return np.prod(g[-k:, :], axis=0) - 1.0

        r1 = rr[-1, :]
        r5 = _prod(5)
        r20 = _prod(20)
        r40 = _prod(40)
        r60 = _prod(60)

        prel = np.cumprod(g, axis=0)
        lastp = prel[-1, :]
        ma20 = np.mean(prel[-20:, :], axis=0)
        ma60 = np.mean(prel[-60:, :], axis=0)
        mx20 = np.max(prel[-20:, :], axis=0)
        mx60 = np.max(prel[-60:, :], axis=0)
        trend20 = lastp / np.where(ma20 > 0, ma20, 1.0) - 1.0
        trend60 = lastp / np.where(ma60 > 0, ma60, 1.0) - 1.0
        dd20 = lastp / np.where(mx20 > 0, mx20, 1.0) - 1.0
        dd60 = lastp / np.where(mx60 > 0, mx60, 1.0) - 1.0
        vol20 = np.std(rr[-20:, :], axis=0)

        amt_raw = x["amount"]
        af = np.isfinite(amt_raw)
        amt = np.where(af, np.maximum(amt_raw, 0.0), 0.0)
        avg5 = np.mean(amt[-5:, :], axis=0)
        avg20a = np.mean(amt[-20:, :], axis=0)
        avg60 = np.mean(amt[-60:, :], axis=0)
        liq = np.log1p(np.maximum(avg20a, 0.0))
        amt_ratio = np.log((avg5 + 500.0) / (avg20a + 500.0))

        o = x["open"]
        h = x["high"]
        l = x["low"]
        pc = x["pre_close"]
        pcont = x["price"]
        c0 = close[-1, :]
        o0 = o[-1, :]
        h0 = h[-1, :]
        l0 = l[-1, :]
        pc0 = pc[-1, :]
        plast = pcont[-1, :]
        pcs = np.where(pc > 0, pc, 1.0)
        rng_arr = np.where(np.isfinite(h) & np.isfinite(l) & np.isfinite(pc) & (pc > 0), (h - l) / pcs, 0.0)
        rng_arr = np.clip(np.where(np.isfinite(rng_arr), rng_arr, 0.0), 0.0, 0.5)
        arange20 = np.mean(rng_arr[-20:, :], axis=0)

        base = np.isfinite(c0) & (c0 > 2.0) & (c0 < 1000.0)
        base &= np.isfinite(o0) & (o0 > 0) & np.isfinite(pc0) & (pc0 > 0)
        base &= np.isfinite(h0) & np.isfinite(l0) & (h0 >= l0) & (h0 > 0) & (l0 > 0)
        base &= np.isfinite(plast) & (plast > 0) & rf[-1, :]
        base &= (cnt121 >= 70) & (cnt60 >= 45) & (cnt20 >= 15)
        base &= (avg20a > 3500.0) & (avg60 > 2500.0) & (amt[-1, :] > 800.0)
        base &= (vol20 > 0.003) & (vol20 < 0.12)
        base &= (r1 > -0.088) & (r1 < 0.23)
        base &= (r20 > -0.70) & (r20 < 2.5) & (r60 > -0.85) & (r60 < 4.0)

    idx_base = np.flatnonzero(base)
    if idx_base.size == 0:
        return _clear_orders(shares, sellable)

    med60 = float(np.median(r60[idx_base]))
    b60 = float(np.mean(r60[idx_base] > -0.02))
    b20 = float(np.mean(trend20[idx_base] > -0.02))
    breadth = 0.55 * b60 + 0.45 * b20
    scale = 0.75 + 0.8 * (breadth - 0.45) + 0.8 * float(np.clip(med60, -0.15, 0.15))
    scale = float(np.clip(scale, 0.40, 1.0))
    exposure = 0.88 * scale
    wmin = min(0.075, 6500.0 / max(equity, 1.0))
    wmin = max(wmin, 0.03)
    max_pos = int(np.clip(np.floor(exposure / wmin), 4, 11))
    w = min(0.086, exposure / max_pos)

    def _rk(v, rev=False):
        p = _rank01(v, base)
        return 1.0 - p if rev else p

    s = np.zeros(n, dtype=np.float64)
    s += 1.20 * _rk(r60)
    s += 0.75 * _rk(r40)
    s += 0.55 * _rk(r20)
    s += 0.35 * _rk(trend20)
    s += 0.20 * _rk(trend60)
    s += 0.65 * _rk(r5, True)
    s += 0.25 * _rk(r1, True)
    s += 0.60 * _rk(vol20, True)
    s += 0.25 * _rk(arange20, True)
    s += 0.25 * _rk(dd20)
    s += 0.10 * _rk(dd60)
    s += 0.12 * _rk(liq)
    s += 0.10 * _rk(amt_ratio)
    over = np.maximum(r20 - 0.60, 0.0) + 0.5 * np.maximum(r60 - 1.20, 0.0)
    s -= 0.45 * _rk(over)
    score = np.where(base, s, -1e18)
    rank_no = _rank_no(score, base)

    cpos = np.where(np.isfinite(c0) & (c0 > 0), c0, 0.0)
    cap_sh = np.floor((0.0995 * equity) / (np.where(cpos > 0, cpos, np.inf) * 1.095 * 100.0)) * 100.0
    cap_sh = np.where(np.isfinite(cap_sh), cap_sh, 0.0)
    cap_sh = np.maximum(cap_sh, 0.0).astype(np.int64)
    tgt = np.floor((w * equity) / (np.where(cpos > 0, cpos, np.inf) * 100.0)) * 100.0
    tgt = np.where(np.isfinite(tgt), tgt, 0.0)
    tgt = np.minimum(np.maximum(tgt, 0.0), cap_sh)
    tgt = np.where(base, tgt, 0).astype(np.int64)

    keep_band = int(np.clip(4 * max_pos + 10, 24, 60))
    keep_band = int(min(keep_band, max(1, idx_base.size - 1)))
    hard_ok = base & (rank_no <= keep_band) & (r1 > -0.095) & (r20 > -0.35) & (dd60 > -0.45)

    held_idx = np.flatnonzero(shares > 0)
    if held_idx.size:
        held_sorted = held_idx[np.argsort(rank_no[held_idx], kind="mergesort")]
    else:
        held_sorted = held_idx
    keep_list = []
    for i in held_sorted:
        if len(keep_list) < max_pos and hard_ok[i]:
            keep_list.append(int(i))
    keep_mask = np.zeros(n, dtype=bool)
    if keep_list:
        keep_mask[np.asarray(keep_list, dtype=np.int64)] = True

    orders = {}
    sell_cash = 0.0
    proj_hold = (shares > 0).copy()

    for i in held_sorted:
        if len(orders) >= 60:
            break
        if keep_mask[i]:
            continue
        s = int(sellable[i])
        cur = int(shares[i])
        if s <= 0:
            continue
        q = int(min(s, 10000000))
        if q < s and q % 100 != 0:
            q = int((q // 100) * 100)
        if q <= 0:
            continue
        px = float(cpos[i])
        if px <= 0:
            mv = float(mark[i])
            if np.isfinite(mv) and mv > 0:
                px = mv
        sell_cash += _sale_net(q, px)
        orders[int(i)] = -int(q)
        if q >= s and s >= cur:
            proj_hold[i] = False

    buy_list = []
    for i in keep_list:
        if len(orders) >= 60:
            break
        cur = int(shares[i])
        s = int(sellable[i])
        desired = int(tgt[i])
        cap_i = int(cap_sh[i])
        if cur > cap_i or cur > int(desired * 1.25):
            red = min(desired, cap_i) if cap_i > 0 else desired
            q = _reduce_order(cur, s, red)
            if q > 0:
                px = float(cpos[i])
                if px <= 0:
                    mv = float(mark[i])
                    if np.isfinite(mv) and mv > 0:
                        px = mv
                sell_cash += _sale_net(q, px)
                orders[int(i)] = -int(q)
                if q >= s and s >= cur:
                    proj_hold[i] = False
                continue
        if cur < int(desired * 0.65):
            q = int(((desired - cur) // 100) * 100)
            q = int(min(q, max(0, cap_i - cur), 10000000))
            if q >= 100:
                buy_list.append((int(i), q))

    slots = max_pos - int(np.count_nonzero(proj_hold))
    if slots > 0:
        cand = np.flatnonzero(base & (tgt > 0) & (~proj_hold) & (cap_sh > 0))
        if cand.size:
            cand = cand[np.argsort(rank_no[cand], kind="mergesort")]
            cnt = 0
            for i in cand:
                ii = int(i)
                if ii in orders:
                    continue
                q = int(tgt[ii])
                if q < 100:
                    continue
                q = int(min(q, 10000000))
                buy_list.append((ii, q))
                cnt += 1
                if cnt >= slots:
                    break

    if buy_list:
        buy_list.sort(key=lambda z: z[0])
        usable = cash + sell_cash - max(200.0, 0.008 * equity)
        if usable > 0:
            for i, q in buy_list:
                if len(orders) >= 60:
                    break
                if i in orders:
                    continue
                px = float(cpos[i])
                if px <= 0:
                    continue
                q = int(min(q, 10000000))
                if q < 100:
                    continue
                cst = _buy_cost(q, px)
                if cst > usable:
                    q2 = int(np.floor(usable / (px * 1.0008 * 100.0)) * 100.0)
                    q2 = int(min(q, q2, 10000000))
                    if q2 >= 100:
                        cst2 = _buy_cost(q2, px)
                        while cst2 > usable and q2 >= 100:
                            q2 -= 100
                            cst2 = _buy_cost(q2, px)
                        q = q2
                        cst = cst2
                    else:
                        q = 0
                        cst = 0.0
                    if q < 100 or cst > usable:
                        continue
                q = int((q // 100) * 100)
                if q < 100 or q > 10000000:
                    continue
                cst = _buy_cost(q, px)
                if cst > usable:
                    continue
                orders[int(i)] = int(q)
                usable -= cst

    return orders