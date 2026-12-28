"""Synthetic tests only. No competition assets or submissions are read."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from arena_v2 import CashBook, KEYS, validate_orders, replay, export


def bar(op=10., close=None, pc=None, n=1):
    if pc is None:
        pc = op
    if close is None:
        close = op
    return np.array([np.broadcast_to(v, (n,)) for v in
                     (op, np.nan, np.nan, close, pc, np.nan, np.nan)], dtype=float)


def frame(names=('X',), op=10., close=None, pc=None):
    return pd.DataFrame(bar(op, close, pc, n=len(names)).T, index=names, columns=KEYS[:7])


class Simulation(unittest.TestCase):
    def setUp(self):
        self.b = CashBook()

    def test_account(self):
        a = self.b.account(2)
        self.assertEqual(set(a), {'cash','equity','shares','sellable','mark'})
        self.assertEqual((a['cash'],a['equity']), (100000.,100000.))
        for key in ('shares','sellable','mark'):
            self.assertEqual(a[key].shape, (2,))
            self.assertEqual(a[key].dtype, np.float64 if key=='mark' else np.int64)
            self.assertFalse(a[key].any())
            with self.assertRaises(ValueError):
                a[key][0]=1
            with self.assertRaises(ValueError):
                a[key].flags.writeable = True
        self.b.settle(1, bar(), {0:100})
        self.assertFalse(a['shares'].any())
        self.assertEqual(self.b.account(2)['mark'].tolist(), [10.,0.])

    def test_validate_orders(self):
        a = self.b.account(70)
        bad = [{0:0},{0:-100},{0:99},{0:100.},{0:np.nan},{0:True},{True:100},
               {0:np.bool_(1)},{-1:100},{70:100},{0:"100"},{0:10_000_100},
               {i:100 for i in range(61)},[],{0:np.uint64(2**64-1)}]
        for result in bad:
            with self.subTest(result=result), self.assertRaises(ValueError):
                validate_orders(result,70,a)
        self.assertEqual(validate_orders({np.int64(1):np.int32(100)},70,a), {1:100})
        self.assertEqual(len(validate_orders({i:100 for i in range(60)},70,a)), 60)
        self.assertEqual(validate_orders({0:10_000_000},70,a), {0:10_000_000})

    def test_t1_no_short_no_repeat(self):
        self.b.settle(1, bar(), {0:100})
        self.assertEqual(self.b.account(1)['sellable'].tolist(), [100])
        for day, q in [(1,-100),(0,-100),(2,-200),(2,-50)]:
            with self.assertRaises(ValueError):
                self.b.settle(day,bar(),{0:q})
        self.assertEqual(self.b.cash,98995)
        self.b.settle(2, bar(), {0:-100})
        self.assertEqual(self.b.cash,99989.5)
        self.assertEqual(self.b.cost,10.5)
        self.assertEqual(self.b.account(1)['mark'][0],0)
        self.assertEqual(self.b.log[-1]['positions'],0)

    def test_price_limit_exact(self):
        self.b.settle(1, bar(10.95,12,10), {0:100})
        self.b.settle(2, bar(10.94,10,10), {0:100})
        self.b.settle(3, bar(9.05,10,10), {0:-100})
        self.b.settle(4, bar(9.06,10,10), {0:-100})
        self.assertEqual([o['reason'] for o in self.b.orders],
                         ['gap_block','fill','gap_block','fill'])
        self.assertEqual([o['filled'] for o in self.b.orders],[0,100,0,-100])

    def test_opposite_direction_allowed(self):
        self.b.settle(1,bar(8.,10.,10.),{0:100})
        self.b.settle(2,bar(12.,10.,10.),{0:-100})
        self.assertEqual(self.b.cash,100389.4)

    def test_round_lots_and_weight(self):
        self.b.settle(1, bar([101,11,10],n=3), {2:5000,1:1000,0:100})
        self.assertEqual([r['filled'] for r in self.b.orders], [0,900,1000])
        self.assertEqual(self.b.orders[1]['commission'],7.92)
        self.assertEqual(self.b.orders[2]['commission'],8.)
        self.b.settle(2,bar([101,11,10.5],pc=[101,11,10],n=3),{2:100})
        self.assertEqual(self.b.orders[-1]['filled'],0)
        self.assertEqual(self.b.account(3)['shares'][2],1000)

    def test_cash_priority_sell_then_buy(self):
        self.b.settle(1,bar(n=11),{j:1000 for j in reversed(range(11))})
        self.assertEqual(self.b.account(11)['shares'].tolist(),[1000]*9+[900,0])
        self.assertEqual(self.b.orders[-1]['reason'],'cash')
        self.assertAlmostEqual(self.b.cash,920.8)
        self.b.settle(2,bar(n=11),{10:1000,8:-1000})
        self.assertEqual([o['filled'] for o in self.b.orders[-2:]],[-1000,900])
        self.assertEqual(self.b.cash,1900.60)
        self.assertGreaterEqual(self.b.cash,0)

    def test_names(self):
        self.b.settle(1,bar(1,n=32),{j:100 for j in range(31)})
        self.assertEqual(self.b.log[-1]['positions'],30)
        self.assertEqual(self.b.orders[-1]['reason'],'name_limit')
        self.b.settle(2,bar(1,n=32),{31:100,29:-100,1:100})
        self.assertEqual(self.b.log[-1]['positions'],30)
        self.assertEqual(self.b.account(32)['shares'][31],100)

    def test_no_quote_cancel(self):
        self.b.settle(1,bar(),{0:100})
        for t, o, pc in [(2,np.nan,10),(3,10,0),(4,0,10),(5,10,np.inf)]:
            self.b.settle(t,bar(o,999,pc),{0:-100})
            self.assertEqual(self.b.log[-1]['frozen'],1000.)
            self.assertEqual(self.b.orders[-1]['reason'],'no_quote')
        self.b.settle(6,bar(10,11),{})
        self.assertEqual(len(self.b.orders),5)
        self.assertEqual(self.b.equity,100095)
        self.assertEqual(self.b.cost,5)

    def test_adjust_fractional_odd_lot(self):
        self.b.settle(1,bar(),{0:100})
        self.b.settle(2,bar(6.),{})
        self.assertEqual(self.b.account(1)['shares'][0],166)
        self.assertEqual(self.b.equity,99995.)
        self.assertEqual(self.b.adjustments[0]['cash_credit'],4)
        self.assertEqual(self.b.log[-1]['adjusted_cash_credit'],4)
        with self.assertRaises(ValueError):
            self.b.settle(3,bar(6.),{0:-66})
        self.b.settle(3,bar(6.),{0:-100})
        self.b.settle(4,bar(6.),{0:-66})
        self.assertEqual(self.b.cash,99984.5)

    def test_adjust_full_exit(self):
        self.b.settle(1,bar(),{0:100})
        self.b.settle(2,bar(5.),{0:-100})
        self.assertEqual(self.b.orders[-1]['adjusted_request'],-200)
        self.assertEqual(self.b.orders[-1]['filled'],-200)
        self.assertEqual(self.b.cash,99989.5)

    def test_reverse_split_clamps_partial_exit(self):
        self.b.settle(1,bar(),{0:400})
        self.b.settle(2,bar(30.),{0:-300})
        self.assertEqual(self.b.orders[-1]['filled'],-100)
        self.assertEqual(self.b.orders[-1]['reason'],'adjusted_size')
        self.assertEqual(self.b.account(1)['shares'][0],33)

    def test_half_up_tax(self):
        self.b.settle(1,bar(10.10),{0:100})
        self.b.settle(2,bar(10.10),{0:-100})
        self.assertEqual(self.b.orders[-1]['tax'],.51)
        self.assertEqual(self.b.cost,10.51)

    def test_cash_cannot_cover_small_sale_fee(self):
        # Only 0.10 yuan remains after the first auction. The tiny position
        # would produce less cash than the minimum fee at the next auction.
        # 4 * (9992 + 7.99) + 6 * (9991 + 7.99) = 99993.90.
        prices=[99.92]*4 + [99.91]*6 + [.01]
        self.b.settle(1,bar(prices,n=11),{i:100 for i in range(11)})
        self.assertEqual(self.b.cash,.10)
        self.b.settle(2,bar(prices,n=11),{10:-100})
        self.assertEqual(self.b.orders[-1]['reason'],'cash')
        self.assertEqual(self.b.orders[-1]['commission'],0.)
        self.assertEqual(self.b.cash,.10)
        self.assertEqual(self.b.account(11)['shares'][10],100)

    def test_price_and_commission_round_half_up(self):
        self.b.settle(1,bar(91.195),{0:100})
        self.assertEqual(self.b.orders[0]['open'],91.20)
        self.assertEqual(self.b.orders[0]['commission'],7.30)
        self.assertEqual(self.b.cash,90872.7)

    def test_halted_sale_cannot_fund_buy(self):
        self.b.settle(1,bar(n=11),{i:1000 for i in range(10)})
        self.b.settle(2,bar([np.nan]+[10.]*10,pc=10.,n=11),{0:-1000,10:100})
        self.assertEqual([o['reason'] for o in self.b.orders[-2:]],['no_quote','cash'])
        self.assertEqual(self.b.account(11)['shares'][10],0)
        self.assertEqual(self.b.log[-1]['sold'],0.)

    def test_bad_close_atomic(self):
        self.b.settle(1,bar(),{0:100})
        with self.assertRaises(ValueError):
            self.b.settle(2,bar(5.,np.nan,5.),{0:100})
        self.assertEqual((self.b.cash,len(self.b.log),len(self.b.orders)),(98995,1,1))
        self.assertFalse(self.b.adjustments)
        self.b.settle(2,bar(),{0:-100})
        self.assertEqual(self.b.account(1)['shares'][0],0)

    def test_nav_turnover(self):
        self.b.settle(1,bar(10.,12.),{0:100})
        self.b.settle(2,bar(12.,9.,12.),{})
        self.assertAlmostEqual(self.b.mdd,1-99895/100195)
        self.assertAlmostEqual(self.b.turn,.01)
        self.assertEqual(self.b.score(),(-.99895,self.b.mdd,.01))

    def test_no_lookahead_universe_and_export(self):
        seen=[]
        def feed(close):
            for t in range(1,122):
                yield t,frame()
            yield 122,frame(('X','Y'),10.,close)
            yield 123,frame(('X','Y'),close,close,close)
        def check(x,account,step):
            self.assertFalse(x['close'].flags.writeable)
            self.assertEqual(x['price'].shape,(121,1+step))
            if not step:
                self.assertEqual(account['cash'],100000)
                seen.append(x['close'].copy())
                return {0:100}
            self.assertTrue(np.isnan(x['price'][-2,1]))
            self.assertEqual(account['sellable'].tolist(),[100,0])
            return {0:-100}
        books1=replay(feed(11),122,{'A':check,'B':lambda *_:{}})
        books2=replay(feed(9),122,{'A':check})
        np.testing.assert_array_equal(*seen)
        self.assertEqual(books1['A'].orders[0],books2['A'].orders[0])
        self.assertEqual(books1['B'].nav,1)
        self.assertGreater(books1['A'].nav,books2['A'].nav)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'replay'
            export(books1,out)
            curves=json.loads((out/'replay.json').read_text())
            self.assertEqual(curves['days'],[122,123])
            self.assertEqual(curves['series']['B'],[1.,1.])
            self.assertTrue((out/'A_orders.csv').exists())
            self.assertTrue((out/'A_adjustments.csv').exists())
            self.assertEqual(pd.read_csv(out/'A_holdings.csv').shares.tolist(),[100])

    def test_random_reconciliation(self):
        rng=np.random.default_rng(51)
        n=43
        pc=np.full(n,12.5)
        for day in range(1,151):
            a=self.b.account(n)
            requested={}
            for j in range(n):
                if a['shares'][j] and rng.random()<.4:
                    requested[j]=-int(a['shares'][j])
                elif rng.random()<.5:
                    requested[j]=int(rng.integers(1,25))*100
            op=np.round(pc*rng.uniform(.88,1.12,n),2)
            cl=np.round(op*rng.uniform(.94,1.06,n),2)
            op[rng.random(n)<.1]=np.nan
            self.b.settle(day,bar(op,cl,pc,n),requested)
            pc=cl
            z=self.b.log[-1]
            self.assertGreaterEqual(z['cash'],0.)
            self.assertLessEqual(z['positions'],30)
            self.assertAlmostEqual(z['cash'],a['cash']+z['adjusted_cash_credit']+
                                  z['sold']-z['bought']-z['commission']-z['tax'])
            b=self.b.account(n)
            self.assertTrue(np.all(b['shares']>=0))
            self.assertAlmostEqual(b['equity'],b['cash']+np.dot(b['shares'],b['mark']))


if __name__=='__main__':
    unittest.main(verbosity=2)
