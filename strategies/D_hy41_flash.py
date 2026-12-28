# MomentumPullbackCashManaged
# 当市场长期处于无趋势高波动或流动性骤降时，动量与流动性筛选会失效。
import numpy as np

def _round2(v):
    return np.floor(float(v) * 100.0 + 0.5) / 100.0

def _col_mean_std(arr):
    mask = np.isfinite(arr)
    cnt = np.sum(mask, axis=0).astype(np.float64)
    s = np.sum(np.where(mask, arr, 0.0), axis=0)
    mean0 = np.where(cnt > 0.0, s / np.maximum(cnt, 1.0), 0.0)
    mean = np.where(cnt > 0.0, mean0, np.nan)
    diff = np.where(mask, arr - mean0[None, :], 0.0)
    ss = np.sum(diff * diff, axis=0)
    std = np.where(cnt > 1.0, np.sqrt(ss / np.maximum(cnt - 1.0, 1.0)), np.nan)
    return mean, std, cnt

def _row_mean(arr):
    mask = np.isfinite(arr)
    cnt = np.sum(mask, axis=1).astype(np.float64)
    s = np.sum(np.where(mask, arr, 0.0), axis=1)
    return np.where(cnt > 0.0, s / np.maximum(cnt, 1.0), 0.0)

def _safe_ratio(num, den):
    a, b = np.broadcast_arrays(np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64))
    out = np.full(a.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0.0)
    np.divide(a, b, out=out, where=ok)
    out[ok] -= 1.0
    return out

def _zscore(a, mask):
    arr = np.asarray(a, dtype=np.float64)
    ok = mask & np.isfinite(arr)
    z = np.zeros(arr.shape, dtype=np.float64)
    if np.any(ok):
        vals = arr[ok]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        if sd > 1e-12:
            z[ok] = np.clip((vals - mu) / sd, -3.0, 3.0)
    return z

def _cap_weights(w, total, cap):
    w = np.asarray(w, dtype=np.float64).copy()
    if w.size == 0:
        return w
    sw = float(np.sum(w))
    if sw <= 0.0:
        return np.zeros_like(w)
    w = w / sw * total
    for _ in range(6):
        over = w > cap
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - cap))
        w[over] = cap
        under = ~over
        su = float(np.sum(w[under]))
        if su <= 1e-12:
            break
        w[under] += excess * w[under] / su
    return w

def _buy_cost(qty, price):
    amt = float(qty) * float(price)
    fee = _round2(max(amt * 0.0008, 5.0))
    return amt + fee

def _sell_net(qty, price):
    amt = float(qty) * float(price)
    fee1 = _round2(max(amt * 0.0008, 5.0))
    fee2 = _round2(amt * 0.0005)
    return amt - fee1 - fee2

def select(x, account, step):
    C = np.asarray(x['close'], dtype=np.float64)
    O = np.asarray(x['open'], dtype=np.float64)
    H = np.asarray(x['high'], dtype=np.float64)
    L = np.asarray(x['low'], dtype=np.float64)
    PC = np.asarray(x['pre_close'], dtype=np.float64)
    V = np.asarray(x['vol'], dtype=np.float64)
    A = np.asarray(x['amount'], dtype=np.float64)
    R = np.asarray(x['ret'], dtype=np.float64)
    P = np.asarray(x['price'], dtype=np.float64)

    shares = np.asarray(account['shares'])
    sellable = np.asarray(account['sellable'])
    mark = np.asarray(account['mark'], dtype=np.float64)
    cash = float(account['cash'])
    eq = float(account['equity'])
    if not np.isfinite(eq) or eq <= 0.0:
        eq = max(cash, 1.0)

    with np.errstate(invalid='ignore', divide='ignore', over='ignore', under='ignore'):
        T, N = C.shape

        valid_c = np.isfinite(C) & (C > 0.0)
        valid_o = np.isfinite(O) & (O > 0.0)
        valid_pc = np.isfinite(PC) & (PC > 0.0)
        valid_v = np.isfinite(V) & (V > 0.0)
        valid_a = np.isfinite(A) & (A > 0.0)
        valid_r = np.isfinite(R)
        valid_p = np.isfinite(P) & (P > 0.0)

        lastC = C[-1]
        lastO = O[-1]
        lastPC = PC[-1]
        lastA = A[-1]
        lastV = V[-1]
        lastR = R[-1]

        count_p = np.sum(valid_p, axis=0)
        count_c10 = np.sum(valid_c[-10:], axis=0)
        count_r10 = np.sum(valid_r[-10:], axis=0)

        Apos = np.where(np.isfinite(A) & (A > 0.0), A, np.nan)
        Vpos = np.where(np.isfinite(V) & (V > 0.0), V, np.nan)
        meanA20, _, _ = _col_mean_std(Apos[-20:])

        base = (
            valid_p[-1] & valid_c[-1] & valid_pc[-1] & valid_o[-1] &
            valid_v[-1] & valid_a[-1] & valid_r[-1] &
            (count_p >= 70) & (count_c10 >= 8) & (count_r10 >= 8) &
            (lastC >= 2.0) & (lastC <= 500.0) &
            (lastR > -0.095) & (lastR < 0.095) &
            (lastA > 300.0) & (meanA20 > 800.0) &
            (lastC * 100.0 <= eq * 0.095)
        )

        Rclip60 = np.clip(R[-60:], -0.11, 0.11)
        mkt_daily = _row_mean(Rclip60)
        idx = np.cumprod(1.0 + mkt_daily)
        mkt5 = float(np.prod(1.0 + mkt_daily[-5:]) - 1.0)
        mkt20 = float(np.prod(1.0 + mkt_daily[-20:]) - 1.0)
        mkt60 = float(idx[-1] - 1.0)
        mkt_ma20 = float(np.mean(idx[-20:]))
        trend_mkt = float(idx[-1] / max(mkt_ma20, 1e-9) - 1.0)
        mkt_vol = float(np.std(mkt_daily[-20:]) * np.sqrt(252.0))
        if not np.isfinite(mkt_vol):
            mkt_vol = 0.35

        cnt_r_today = max(int(np.sum(valid_r[-1])), 1)
        breadth = float(np.sum((lastR > 0.0) & valid_r[-1])) / cnt_r_today
        valid_r5 = valid_r[-5:]
        cnt_r5 = max(int(np.sum(valid_r5)), 1)
        breadth5 = float(np.sum((R[-5:] > 0.0) & valid_r5)) / cnt_r5

        regime = (
            0.35 * np.tanh(mkt20 / 0.06) +
            0.25 * np.tanh(mkt60 / 0.12) +
            0.25 * np.tanh((breadth5 - 0.5) / 0.18) +
            0.15 * np.tanh(trend_mkt / 0.04) -
            0.20 * np.tanh(max(0.0, mkt_vol - 0.20) / 0.25)
        )
        if not np.isfinite(regime):
            regime = 0.0
        target_exp = 0.68 + 0.30 * float(regime)
        if mkt5 < -0.06:
            target_exp -= min(0.15, (-mkt5 - 0.06) * 1.2)
        target_exp = float(np.clip(target_exp, 0.25, 0.98))

        r5 = _safe_ratio(P[-1], P[-6])
        r20 = _safe_ratio(P[-1], P[-21])
        r60 = _safe_ratio(P[-1], P[-61])
        r20s = _safe_ratio(P[-4], P[-21])
        r60s = _safe_ratio(P[-6], P[-61])

        meanC20, _, cntC20 = _col_mean_std(C[-20:])
        meanC60, _, cntC60 = _col_mean_std(C[-60:])
        trend = _safe_ratio(meanC20, meanC60)

        Hwin = np.where(np.isfinite(H[-60:]) & (H[-60:] > 0.0), H[-60:], -np.inf)
        Cwin = np.where(np.isfinite(C[-60:]) & (C[-60:] > 0.0), C[-60:], -np.inf)
        hval = np.where(np.isfinite(np.max(Hwin, axis=0)), np.max(Hwin, axis=0), -np.inf)
        cval = np.where(np.isfinite(np.max(Cwin, axis=0)), np.max(Cwin, axis=0), -np.inf)
        high60 = np.maximum(hval, cval)
        high60 = np.where(np.isfinite(high60), high60, np.nan)
        dd60 = _safe_ratio(lastC, high60)

        R60clip = np.clip(R[-60:], -0.15, 0.15)
        _, vol60, _ = _col_mean_std(R60clip)
        vol60 = vol60 * np.sqrt(252.0)

        meanV5, _, _ = _col_mean_std(Vpos[-5:])
        meanV20, _, _ = _col_mean_std(Vpos[-20:])
        vratio = np.where(np.isfinite(meanV20) & (meanV20 > 0.0), meanV5 / meanV20, np.nan)
        vratio_log = np.where(
            np.isfinite(vratio) & (vratio > 0.0),
            np.log(np.clip(vratio, 0.05, 20.0)),
            np.nan
        )

        maskR20 = np.isfinite(R[-20:])
        cntU = np.sum(maskR20, axis=0)
        posU = np.sum((R[-20:] > 0.0) & maskR20, axis=0)
        up20 = np.where(cntU >= 10, posU / np.maximum(cntU, 1.0), np.nan)

        maxR20 = np.max(np.where(np.isfinite(R[-20:]), R[-20:], -np.inf), axis=0)
        maxR20 = np.where(np.isfinite(maxR20), maxR20, np.nan)

        intraday = _safe_ratio(lastC, lastO)
        gap = _safe_ratio(lastO, lastPC)
        short_neutral = -np.abs(r5 - 0.005)

        base_score_mask = (
            base &
            np.isfinite(r5) & np.isfinite(r20) & np.isfinite(r60s) &
            np.isfinite(r20s) & np.isfinite(trend) & np.isfinite(vol60) &
            np.isfinite(dd60) & np.isfinite(short_neutral) &
            np.isfinite(up20) & np.isfinite(maxR20)
        )

        strict = (
            base_score_mask &
            (r5 > -0.15) & (r5 < 0.22) &
            (r20 > -0.20) & (r20 < 0.65) &
            (vol60 < 0.95) & (dd60 > -0.25) &
            (trend > -0.04) & (maxR20 < 0.30) &
            np.isfinite(vratio) & (vratio < 5.0) &
            np.isfinite(intraday) & (intraday < 0.07) &
            np.isfinite(gap) & (gap < 0.07) &
            (lastR > -0.075) & (lastR < 0.075)
        )

        z_mom60 = _zscore(r60s, base_score_mask)
        z_mom20 = _zscore(r20s, base_score_mask)
        z_trend = _zscore(trend, base_score_mask)
        z_rel = _zscore(r60s - mkt60, base_score_mask)
        z_lowvol = _zscore(-vol60, base_score_mask)
        z_short = _zscore(short_neutral, base_score_mask)
        z_dd = _zscore(dd60, base_score_mask)
        z_up = _zscore(up20, base_score_mask)
        z_vol = _zscore(np.clip(vratio_log, -1.0, 1.0), base_score_mask)
        z_max = _zscore(maxR20, base_score_mask)

        score = (
            0.25 * z_mom60 +
            0.15 * z_mom20 +
            0.15 * z_trend +
            0.12 * z_rel +
            0.10 * z_lowvol +
            0.10 * z_short +
            0.06 * z_dd +
            0.04 * z_up +
            0.03 * z_vol -
            0.12 * z_max
        )

        score -= np.where(base & (lastR > 0.05), 0.35, 0.0)
        score -= np.where(base & (lastR < -0.05), 0.35, 0.0)
        score -= np.where(base & np.isfinite(r5) & (r5 > 0.18), 0.40, 0.0)
        score -= np.where(base & np.isfinite(r20) & (r20 > 0.55), 0.30, 0.0)
        score -= np.where(base & np.isfinite(vol60) & (vol60 > 0.75), 0.35, 0.0)
        score -= np.where(base & np.isfinite(dd60) & (dd60 < -0.22), 0.45, 0.0)
        score -= np.where(base & np.isfinite(vratio) & (vratio > 4.0) & (lastR < 0.0), 0.30, 0.0)
        score -= np.where(base & np.isfinite(intraday) & (intraday > 0.06), 0.25, 0.0)
        score -= np.where(base & np.isfinite(gap) & (gap > 0.06), 0.20, 0.0)
        score = np.where(base_score_mask, score, -1e9)

        K = 12 if target_exp >= 0.5 else 10
        if int(np.sum(strict)) >= K:
            pool = strict.copy()
        elif int(np.sum(base_score_mask)) >= K:
            pool = base_score_mask.copy()
        else:
            pool = base.copy()

        cand_idx = np.flatnonzero(pool)
        if cand_idx.size == 0:
            return {}

        r5_fill = np.where(np.isfinite(r5), r5, 0.0)
        r20_fill = np.where(np.isfinite(r20), r20, 0.0)
        vol_fill = np.where(np.isfinite(vol60), vol60, 1.0)
        fallback = -np.abs(r5_fill) + 0.25 * r20_fill - 0.60 * vol_fill
        score_use = np.where(np.isfinite(score) & (score > -1e8), score, fallback)
        adj_score = score_use + np.where(shares > 0, 0.10, 0.0)

        order = np.argsort(-adj_score[cand_idx], kind='mergesort')[:K]
        selected = cand_idx[order]

        if selected.size == 1:
            weights = np.array([1.0], dtype=np.float64)
        else:
            weights = np.linspace(1.25, 0.75, selected.size)
        weights = _cap_weights(weights, target_exp, 0.10)

        tsh = np.zeros(N, dtype=np.float64)
        sel_ok = np.isfinite(lastC[selected]) & (lastC[selected] > 0.0)
        if np.any(sel_ok):
            sel_good = selected[sel_ok]
            w_good = weights[sel_ok]
            px_est = lastC[sel_good] * 1.005
            tsh[sel_good] = np.floor((eq * w_good) / np.maximum(px_est, 1e-9) / 100.0 + 1e-9) * 100.0

        target_map = {int(i): int(tsh[i]) for i in selected if tsh[i] > 0.0}
        target_set = set(target_map.keys())

        orders = {}
        planned_proceeds = 0.0
        full_sell_count = 0
        hold_idx = np.flatnonzero(shares > 0)

        def _record_sell(i, q, full_flag):
            nonlocal planned_proceeds, full_sell_count
            q = int(q)
            if q <= 0:
                return
            if q > 10000000:
                q = 10000000
                full_flag = False
            orders[int(i)] = -q
            if full_flag:
                full_sell_count += 1
            if valid_c[-1][i]:
                p = float(lastC[i]) * 0.985
                r = float(lastR[i]) if np.isfinite(lastR[i]) else 0.0
                factor = 0.55 if r < -0.075 else 1.0
                planned_proceeds += _sell_net(q, p) * factor

        for i_np in hold_idx:
            i = int(i_np)
            sel_i = int(sellable[i])
            if sel_i <= 0:
                continue
            held_i = int(shares[i])

            if i not in target_set:
                _record_sell(i, sel_i, True)
                continue

            tsh_i = target_map.get(i, 0)
            if tsh_i <= 0:
                _record_sell(i, sel_i, True)
                continue

            if held_i > tsh_i:
                sell_q = held_i - tsh_i
                px_ref = float(lastC[i]) if valid_c[-1][i] else (float(mark[i]) if np.isfinite(mark[i]) and mark[i] > 0.0 else 0.0)
                sell_val = sell_q * px_ref
                band = max(3000.0, 0.018 * eq)
                if sell_val >= band or tsh_i < 100:
                    if sell_q >= sel_i * 0.97 or tsh_i < 100:
                        _record_sell(i, sel_i, True)
                    else:
                        q = (int(sell_q) // 100) * 100
                        q = min(q, sel_i)
                        if q >= 100:
                            _record_sell(i, q, q >= sel_i)

        if len(orders) > 60:
            orders = dict(list(orders.items())[:60])

        buffer = max(300.0, 0.012 * eq)
        avail_buy = max(0.0, cash + planned_proceeds - buffer)
        remaining_names = max(0, 30 - max(0, len(hold_idx) - full_sell_count))
        held_set = set(int(i) for i in hold_idx.tolist())

        buy_list = []
        new_name_count = 0
        for rank_pos, i_np in enumerate(selected):
            i = int(i_np)
            if i in orders:
                continue
            tsh_i = target_map.get(i, 0)
            held_i = int(shares[i])
            if tsh_i <= held_i:
                continue
            if i not in held_set:
                if new_name_count >= remaining_names:
                    continue
                new_name_count += 1

            delta = tsh_i - held_i
            if delta < 100:
                continue
            q = (int(delta) // 100) * 100
            p = float(lastC[i])
            if q <= 0 or not np.isfinite(p) or p <= 0.0:
                continue

            if q * p < 1000.0:
                continue
            if held_i > 0 and q * p < max(2500.0, 0.015 * eq):
                continue

            max_shares = int(np.floor((eq * 0.10) / (p * 1.005) / 100.0) * 100.0)
            allowed = (max_shares - held_i) // 100 * 100
            if allowed < q:
                q = allowed
            if q < 100 or q > 10000000:
                continue

            buy_list.append([i, q, p, rank_pos])

        total_cost = 0.0
        for item in buy_list:
            total_cost += _buy_cost(item[1], item[2] * 1.005)

        if total_cost > avail_buy and total_cost > 0.0:
            scale = max(0.0, avail_buy / total_cost) * 0.995
            scaled = []
            for item in buy_list:
                q = int(np.floor(item[1] * scale / 100.0) * 100.0)
                if q >= 100:
                    item[1] = q
                    scaled.append(item)
            buy_list = scaled

        for i, q, p, rank_pos in buy_list:
            if len(orders) >= 60:
                break
            if i in orders:
                continue
            if q >= 100 and q <= 10000000:
                orders[i] = int(q)

        return orders