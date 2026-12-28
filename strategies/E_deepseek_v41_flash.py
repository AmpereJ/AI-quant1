# 策略名：趋势回调与市场状态风控
# 失效条件：当市场长期单边下行、风格持续转向高波动亏损标的，或中期趋势与短期反转关系失效时，策略将显著回撤。
import numpy as np

def _rank01(a):
    m = int(a.shape[0])
    if m <= 1:
        return np.zeros(m, dtype=np.float64)
    if float(np.max(a) - np.min(a)) <= 1e-15:
        return np.zeros(m, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(m, dtype=np.float64)
    r[order] = np.arange(m, dtype=np.float64)
    return r / float(m - 1)

def select(x, account, step):
    with np.errstate(all="ignore"):
        close = np.asarray(x["close"])
        if close.ndim != 2 or close.shape[1] == 0:
            return {}

        n = int(close.shape[1])
        mrows = int(close.shape[0])
        opn = np.asarray(x["open"])
        vol = np.asarray(x["vol"])
        amt = np.asarray(x["amount"])
        R = np.asarray(x["ret"])
        adj = np.asarray(x["price"])

        cash = float(account["cash"])
        eq = float(account["equity"])
        if not np.isfinite(cash) or cash < 0.0:
            cash = 0.0
        if not np.isfinite(eq) or eq <= 0.0:
            eq = cash if cash > 0.0 else 1.0

        sh_raw = np.asarray(account["shares"], dtype=np.int64).reshape(-1)
        sell_raw = np.asarray(account["sellable"], dtype=np.int64).reshape(-1)
        mark_raw = np.asarray(account["mark"], dtype=np.float64).reshape(-1)

        shares = np.zeros(n, dtype=np.int64)
        sellable = np.zeros(n, dtype=np.int64)
        mark = np.zeros(n, dtype=np.float64)

        lim = min(n, int(sh_raw.shape[0]))
        if lim > 0:
            shares[:lim] = sh_raw[:lim]
        lim = min(n, int(sell_raw.shape[0]))
        if lim > 0:
            sellable[:lim] = sell_raw[:lim]
        lim = min(n, int(mark_raw.shape[0]))
        if lim > 0:
            mark[:lim] = mark_raw[:lim]

        lc = close[-1]
        lo = opn[-1]
        lv = vol[-1]
        la = amt[-1]

        last_ok = (
            np.isfinite(lc) & (lc > 0.0)
            & np.isfinite(lo) & (lo > 0.0)
            & np.isfinite(lv) & (lv > 0.0)
            & np.isfinite(la) & (la > 0.0)
        )

        finite_R = np.isfinite(R)
        r = np.where(finite_R, R, 0.0)
        r = np.clip(r, -0.2, 0.2)

        cnt_hist = np.sum(finite_R[-120:], axis=0)
        cnt20 = np.sum(finite_R[-20:], axis=0)
        cnt60 = np.sum(finite_R[-60:], axis=0)

        r5 = np.sum(r[-5:], axis=0)
        r10 = np.sum(r[-10:], axis=0)
        r20 = np.sum(r[-20:], axis=0)
        trend_prev = np.sum(r[-90:-5], axis=0)

        r60 = r[-60:]
        sumsq60 = np.sum(r60 * r60, axis=0)
        vol60 = np.sqrt(sumsq60 / np.maximum(cnt60, 1))

        pcur = adj[-1]

        pwin = adj[-90:]
        pvwin = np.isfinite(pwin) & (pwin > 0.0)
        pmax = np.max(np.where(pvwin, pwin, -np.inf), axis=0)
        phigh = pcur / pmax

        p60 = adj[-60:]
        pv60 = np.isfinite(p60) & (p60 > 0.0)
        p60cnt = np.sum(pv60, axis=0)
        p60sum = np.sum(np.where(pv60, p60, 0.0), axis=0)
        pma = p60sum / np.maximum(p60cnt, 1)
        ma_rel = pcur / pma

        a20w = amt[-20:]
        av20 = np.isfinite(a20w) & (a20w > 0.0)
        a20cnt = np.sum(av20, axis=0)
        a20 = np.sum(np.where(av20, a20w, 0.0), axis=0) / np.maximum(a20cnt, 1)

        a60w = amt[-60:]
        av60 = np.isfinite(a60w) & (a60w > 0.0)
        a60cnt = np.sum(av60, axis=0)
        a60 = np.sum(np.where(av60, a60w, 0.0), axis=0) / np.maximum(a60cnt, 1)

        a5w = amt[-5:]
        av5 = np.isfinite(a5w) & (a5w > 0.0)
        a5cnt = np.sum(av5, axis=0)
        a5 = np.sum(np.where(av5, a5w, 0.0), axis=0) / np.maximum(a5cnt, 1)

        turn = a5 / a60

        score_mask = (
            last_ok
            & (cnt_hist >= 100)
            & (cnt20 >= 15)
            & (cnt60 >= 35)
            & np.isfinite(pcur) & (pcur > 0.0)
            & (p60cnt >= 35)
            & np.isfinite(pma) & (pma > 0.0)
            & np.isfinite(ma_rel)
            & np.isfinite(phigh)
            & np.isfinite(vol60)
            & (a60 > 0.0)
            & np.isfinite(trend_prev)
        )

        score_idx = np.flatnonzero(score_mask)
        if score_idx.size == 0:
            return {}

        rowcnt = np.sum(finite_R, axis=1).astype(np.float64)
        rowsum = np.sum(r, axis=1)
        mret = rowsum / np.maximum(rowcnt, 1.0)
        mkt = np.cumprod(1.0 + mret)

        last_mkt = float(mkt[-1])
        ma_mkt60 = float(np.mean(mkt[-60:]))
        mr5 = float(np.sum(mret[-5:]))
        mr20 = float(np.sum(mret[-20:]))
        mr60 = float(np.sum(mret[-60:]))
        br20 = float(np.mean(r20[score_idx] > 0.0))

        crash = (mr5 < -0.06) or (br20 < 0.18 and mr20 < -0.055)

        if crash:
            k = 0
        elif last_mkt >= ma_mkt60 and mr20 > -0.025 and br20 >= 0.40:
            k = 10
        elif last_mkt >= ma_mkt60 * 0.96 and mr20 > -0.055 and br20 >= 0.30:
            k = 7
        elif last_mkt >= ma_mkt60 * 0.92 and mr60 > -0.09:
            k = 4
        elif last_mkt <= ma_mkt60 * 0.85 or mr60 < -0.15:
            k = 0
        else:
            k = 2

        tp_s = trend_prev[score_idx]
        ph_s = phigh[score_idx]
        ma_s = ma_rel[score_idx]
        vv_s = -vol60[score_idx]

        rt = _rank01(tp_s)
        rh = _rank01(ph_s)
        rm = _rank01(ma_s)
        rv = _rank01(vv_s)

        trend_score_s = 0.45 * rt + 0.23 * rh + 0.17 * rm + 0.15 * rv

        rr5 = _rank01(-r5[score_idx])
        rr10 = _rank01(-r10[score_idx])
        ts = np.minimum(np.maximum(turn[score_idx], 0.0), 10.0)
        rturn = _rank01(-ts)

        entry_score_s = (
            0.55 * trend_score_s
            + 0.30 * rr5
            + 0.10 * rr10
            + 0.05 * rturn
        )

        mscore = int(score_idx.shape[0])
        if mscore <= 1 or float(np.max(trend_score_s) - np.min(trend_score_s)) <= 1e-15:
            trend_best = np.zeros(mscore, dtype=np.int64)
        else:
            asc = np.argsort(trend_score_s, kind="mergesort")
            ar = np.empty(mscore, dtype=np.int64)
            ar[asc] = np.arange(mscore, dtype=np.int64)
            trend_best = (mscore - 1) - ar

        trend_rank_all = np.full(n, n + 1000, dtype=np.int64)
        trend_rank_all[score_idx] = trend_best

        entry_all = np.full(n, -np.inf, dtype=np.float64)
        entry_all[score_idx] = entry_score_s

        retain_cut = min(mscore, max(60, 15 * k))
        buy_trend_cut = min(retain_cut, max(1, int(retain_cut * 0.75)))

        last_orig = R[-1]
        buy_mask = (
            score_mask
            & (trend_rank_all <= buy_trend_cut)
            & (lc >= 2.0) & (lc <= 80.0)
            & (a20 > 10000.0)
            & np.isfinite(last_orig)
            & (last_orig > -0.08) & (last_orig < 0.08)
            & (trend_prev > -0.03)
            & (ma_rel > 0.97)
            & (phigh > 0.72)
            & (r5 > -0.12) & (r5 < 0.08)
            & (vol60 > 0.002) & (vol60 < 0.08)
            & (turn > 0.2) & (turn < 3.5)
        )

        def _full_sell_q(i):
            s0 = int(shares[i])
            a0 = int(sellable[i])
            if s0 <= 0 or a0 <= 0:
                return 0
            if a0 >= s0:
                return s0
            return (a0 // 100) * 100

        orders = {}
        kept_value = 0.0
        kept_count = 0
        candidate_keep = []
        kept_topup = []

        held_idx = np.flatnonzero(shares > 0)

        for ii0 in held_idx:
            i = int(ii0)
            s = int(shares[i])
            a = int(sellable[i])

            if a <= 0 or not bool(last_ok[i]):
                if bool(last_ok[i]) and np.isfinite(lc[i]) and lc[i] > 0.0:
                    pv = float(lc[i])
                elif np.isfinite(mark[i]) and mark[i] > 0.0:
                    pv = float(mark[i])
                else:
                    pv = 0.0
                kept_value += float(s) * pv
                kept_count += 1
                continue

            bad_hold = (
                (not bool(score_mask[i]))
                or (r5[i] < -0.13)
                or (ma_rel[i] < 0.90)
                or (phigh[i] < 0.55)
                or (trend_rank_all[i] > retain_cut)
            )

            if bad_hold:
                q = _full_sell_q(i)
                if q > 0:
                    orders[i] = -int(q)
                    rem = s - q
                else:
                    rem = s
                if rem > 0:
                    pv = float(lc[i]) if np.isfinite(lc[i]) and lc[i] > 0.0 else 0.0
                    kept_value += float(rem) * pv
                    kept_count += 1
                continue

            candidate_keep.append((int(trend_rank_all[i]), i))

        target_exp = eq * 0.10 * float(k)
        soft_target = target_exp * 1.05
        min_trade_value = max(1000.0, eq * 0.002)
        min_keep_value = max(600.0, eq * 0.004)
        max_hold = 0 if k <= 0 else min(30, k + 5)

        candidate_keep.sort()

        for tr0, ii0 in candidate_keep:
            i = int(ii0)
            s = int(shares[i])
            a = int(sellable[i])
            px = float(lc[i])
            v = float(s) * px

            if kept_count >= max_hold:
                q = _full_sell_q(i)
                if q > 0:
                    orders[i] = -int(q)
                    rem = s - q
                else:
                    rem = s
                if rem > 0:
                    kept_value += float(rem) * px
                    kept_count += 1
                continue

            if kept_value + v <= soft_target:
                kept_value += v
                kept_count += 1
                kept_topup.append(i)
                continue

            excess = kept_value + v - soft_target
            if excess < min_trade_value:
                kept_value += v
                kept_count += 1
                kept_topup.append(i)
                continue

            allowed = soft_target - kept_value
            if allowed <= 0.0:
                q = _full_sell_q(i)
                if q > 0:
                    orders[i] = -int(q)
                    rem = s - q
                else:
                    rem = s
                if rem > 0:
                    kept_value += float(rem) * px
                    kept_count += 1
                continue

            q = int(np.ceil((v - allowed) / (px * 100.0))) * 100

            if q < s and (s - q) * px < min_keep_value and a >= s:
                q = s

            if q >= s:
                if a >= s:
                    q = s
                else:
                    q = (a // 100) * 100
            elif q > a:
                q = (a // 100) * 100

            if q <= 0:
                kept_value += v
                kept_count += 1
                continue

            if q >= s:
                orders[i] = -int(s)
            else:
                orders[i] = -int(q)
                rem = s - q
                if rem > 0:
                    kept_value += float(rem) * px
                    kept_count += 1

        est_sell = 0.0
        for oi, dv in orders.items():
            if dv < 0:
                q = -int(dv)
                p_est = 0.0
                if np.isfinite(lc[oi]) and lc[oi] > 0.0:
                    p_est = float(lc[oi])
                elif np.isfinite(mark[oi]) and mark[oi] > 0.0:
                    p_est = float(mark[oi])
                if p_est > 0.0:
                    est_sell += float(q) * p_est * 0.95 * (1.0 - 0.0015)

        reserve = max(300.0, eq * 0.004)
        cash_budget = max(0.0, cash + est_sell - reserve)
        exp_room = max(0.0, target_exp - kept_value)

        remaining_cash = cash_budget
        remaining_exp = exp_room
        cap_amount = eq * 0.10
        planned_new = 0

        buy_indices = np.flatnonzero(buy_mask & (shares == 0))
        if buy_indices.size > 1:
            buy_indices = buy_indices[
                np.argsort(-entry_all[buy_indices], kind="mergesort")
            ]

        for ii0 in buy_indices:
            i = int(ii0)

            if kept_count + planned_new >= max_hold:
                break
            if kept_count + planned_new >= 30:
                break
            if remaining_exp < min_trade_value or remaining_cash < min_trade_value:
                break

            px = float(lc[i])
            if not np.isfinite(px) or px <= 0.0:
                continue

            alloc = min(cap_amount, remaining_exp, remaining_cash)
            if alloc < min_trade_value:
                break

            q = int(alloc / (px * 100.0)) * 100
            if q < 100:
                continue

            val = float(q) * px
            if val < min_trade_value:
                continue

            orders[i] = int(q)
            remaining_exp -= val
            remaining_cash -= val
            planned_new += 1

        kept_topup.sort(key=lambda z: int(trend_rank_all[z]))

        for i0 in kept_topup:
            i = int(i0)

            if remaining_exp < min_trade_value or remaining_cash < min_trade_value:
                break

            px = float(lc[i])
            if not np.isfinite(px) or px <= 0.0:
                continue

            cur_val = float(shares[i]) * px
            stock_room = cap_amount - cur_val
            alloc = min(stock_room, remaining_exp, remaining_cash)

            if alloc < min_trade_value:
                continue

            q = int(alloc / (px * 100.0)) * 100
            if q < 100:
                continue

            val = float(q) * px
            if val < min_trade_value:
                continue

            orders[i] = int(q)
            remaining_exp -= val
            remaining_cash -= val

        out = {}
        for oi, dv in orders.items():
            iv = int(dv)
            if iv != 0:
                out[int(oi)] = iv
        return out