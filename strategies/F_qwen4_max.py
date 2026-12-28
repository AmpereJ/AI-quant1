# 体制过滤动量回踩轮动
# 失效于V型急反转或持仓连续一字跌停：趋势与止损信号滞后且卖单无法成交。
import numpy as np

def select(x, account, step):
    with np.errstate(all='ignore'):
        c = x['close']; p = x['price']; r = x['ret']
        h = x['high']; amt = x['amount']
        n = c.shape[1]
        if n == 0:
            return {}
        eq = float(account['equity']); cash = float(account['cash'])
        if eq <= 0.0:
            return {}
        shares = account['shares']; sellable = account['sellable']
        c1 = c[-1]; p1 = p[-1]
        p5 = p[-6]; p20 = p[-21]; p25 = p[-26]; p65 = p[-66]
        fin1 = np.isfinite(c1) & np.isfinite(p1) & (c1 > 0.0)
        hc = np.isfinite(p).sum(axis=0)
        r20 = r[-20:]
        rc = np.isfinite(r20).sum(axis=0)
        rs = np.nansum(r20, axis=0)
        rs2 = np.nansum(r20 * r20, axis=0)
        rm = rs / np.maximum(rc, 1)
        rv = np.maximum(rs2 / np.maximum(rc, 1) - rm * rm, 0.0)
        vol = np.where(rc >= 15, np.sqrt(rv), np.nan)
        a20 = amt[-20:]
        ac = np.isfinite(a20).sum(axis=0)
        liq = np.nansum(a20, axis=0) / np.maximum(ac, 1)
        anch = np.isfinite(p5) & np.isfinite(p20) & np.isfinite(p25) & np.isfinite(p65)
        mom60 = np.clip(p5 / p65 - 1.0, -0.5, 1.0)
        mom20 = np.clip(p5 / p25 - 1.0, -0.3, 0.6)
        raw5 = p1 / p5 - 1.0
        rev5 = np.clip(raw5, -0.15, 0.15)
        score = (0.55 * mom60 + 0.45 * mom20 - 0.6 * rev5) / (vol + 0.02)
        hh = np.where(np.isfinite(h[-20:]), h[-20:], -np.inf)
        maxh = hh.max(axis=0)
        stop = fin1 & (c1 < 0.88 * maxh)
        maxpx = 0.095 * eq / 100.0
        elig = (fin1 & (hc >= 70) & anch & np.isfinite(vol) & (vol <= 0.06)
                & (liq >= 15000.0) & (c1 >= 2.0) & (c1 <= maxpx)
                & (raw5 > -0.18) & (~stop) & np.isfinite(score))
        mv = np.isfinite(p1) & np.isfinite(p20)
        mc = int(mv.sum())
        if mc >= 50:
            mkt20 = float(np.clip(p1 / p20 - 1.0, -0.4, 0.4)[mv].mean())
            pc20 = np.isfinite(p[-20:]).sum(axis=0)
            ma20 = np.nansum(p[-20:], axis=0) / np.maximum(pc20, 1)
            breadth = float((mv & (p1 > ma20)).sum()) / mc
            e = 0.5 + 0.9 * (breadth - 0.45) + 6.0 * mkt20
            e = float(np.clip(e, 0.0, 1.0))
        else:
            e = 0.5
        mv3 = np.isfinite(p1) & np.isfinite(p[-4])
        mkt3 = float(np.clip(p1 / p[-4] - 1.0, -0.3, 0.3)[mv3].mean()) if int(mv3.sum()) >= 50 else 0.0
        crash = mkt3 < -0.045
        if crash:
            e = min(e, 0.10)
        k = int(e * 12.0 + 0.5)
        if k > 12:
            k = 12
        held = np.where(shares > 0)[0]
        orders = {}
        if crash or k == 0:
            for i in held:
                si = int(sellable[i])
                if si > 0 and np.isfinite(c1[i]):
                    orders[int(i)] = -si
            return orders
        for i in held:
            if stop[i] and int(sellable[i]) > 0:
                orders[int(i)] = -int(sellable[i])
        if step % 5 != 0:
            return orders
        idx = np.where(elig)[0]
        if idx.size == 0:
            return orders
        rank = idx[np.argsort(-score[idx], kind='stable')]
        buf = set(int(v) for v in rank[:2 * k + 3])
        held_set = set(int(v) for v in held)
        keep = []
        for i in held:
            ii = int(i)
            if ii in orders:
                continue
            if not np.isfinite(c1[i]):
                continue
            if elig[i] and ii in buf:
                keep.append(ii)
            else:
                si = int(sellable[i])
                if si > 0:
                    orders[ii] = -si
        if len(keep) > k:
            keep.sort(key=lambda i: (-float(score[i]), i))
            for ii in keep[k:]:
                si = int(sellable[ii])
                if si > 0:
                    orders[ii] = -si
            keep = keep[:k]
        desired = list(keep)
        for v in rank:
            if len(desired) >= k:
                break
            vv = int(v)
            if vv not in held_set:
                desired.append(vv)
        w = min(0.095, 0.96 * e / max(k, 1))
        tgt = w * eq
        sell_gross = 0.0
        for ii, sh in orders.items():
            if sh < 0:
                sell_gross += (-sh) * float(c1[ii])
        buys = []
        for ii in desired:
            px = float(c1[ii])
            sh = int(shares[ii])
            dv = tgt - sh * px
            if dv > 0.0:
                room = 0.095 * eq - sh * px
                if room <= 0.0:
                    continue
                b = int(dv / (px * 1.001) // 100) * 100
                cap = int(room / px // 100) * 100
                if cap < b:
                    b = cap
                if b >= 100 and b * px >= 2000.0:
                    buys.append((ii, b, px))
            elif dv < 0.0 and -dv > 2000.0:
                si = int(sellable[ii])
                t = int((-dv) / px // 100) * 100
                if t > si:
                    t = si // 100 * 100
                if t >= 100:
                    if (sh - t) * px < 1500.0:
                        orders[ii] = -si
                        sell_gross += si * px
                    else:
                        orders[ii] = -t
                        sell_gross += t * px
        budget = cash + 0.995 * sell_gross
        tot = 0.0
        for _, b, px in buys:
            tot += b * px * 1.001
        if tot > budget and tot > 0.0:
            f = budget / tot
            nb = []
            for ii, b, px in buys:
                b2 = int(b * f // 100) * 100
                if b2 >= 100:
                    nb.append((ii, b2, px))
            buys = nb
        room_n = 30 - len(held)
        if room_n < 0:
            room_n = 0
        if len(buys) > room_n:
            buys = buys[:room_n]
        for ii, b, px in buys:
            if ii not in orders:
                orders[ii] = int(b)
        if len(orders) > 60:
            items = sorted(orders.items(), key=lambda kv: (kv[1] > 0, kv[0]))
            orders = dict(items[:60])
        return orders