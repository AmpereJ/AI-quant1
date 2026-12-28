"""Market data windows and exports used by the cash simulator."""
from collections import deque
import json, math, gzip
from numbers import Integral,Real
from pathlib import Path
import numpy as np
import pandas as pd
WINDOW=121
KEYS='open high low close pre_close vol amount ret price'.split()
def stream(paths):
    """Read one market day at a time. File names, future dates and future listings stay in the referee."""
    fields=['sid','trade_date','open','high','low','close','pre_close','vol','amount']
    prev=0
    for path in paths:
        tail=None
        with pd.read_csv(path,usecols=fields,chunksize=180000,compression='gzip') as rdr:
            for block in rdr:
                if tail is not None: block=pd.concat([tail,block],ignore_index=True)
                boundary=block.trade_date.iat[-1]
                tail=block[block.trade_date==boundary].copy()
                for day,frame in block[block.trade_date!=boundary].groupby('trade_date',sort=False):
                    if not prev<day: raise ValueError('day sequence')
                    prev=day
                    yield int(day),frame.set_index('sid')[KEYS[:7]]
            if tail is not None:
                if not prev<boundary: raise ValueError('last day sequence')
                prev=boundary
                yield int(boundary),tail.set_index('sid')[KEYS[:7]]

class Tape:
    """Only symbols already seen receive an index. No back-fill or lookahead."""
    def __init__(self):
        self.index={};self.days=deque(maxlen=WINDOW);self.price=np.ones(0);self.day=0
    def push(self,day,frame):
        if day<=self.day or frame.index.has_duplicates: raise ValueError('sequence')
        self.day=day
        cols=np.array([self.index.setdefault(s,len(self.index)) for s in frame.index],dtype=int)
        n=len(self.index)
        self.price=np.pad(self.price,(0,n-len(self.price)),constant_values=1.)
        row=np.full((len(KEYS),n),np.nan)
        data=frame[KEYS[:7]].to_numpy(dtype=float).T
        ok=(np.isfinite(data[[0,4]]) & (data[[0,4]]>0)).all(axis=0)
        # Never veto an opening trade using a later high, low or close. Corrupt closing marks halt valuation.
        if not (np.isfinite(data[3,ok]) & (data[3,ok]>0)).all():raise ValueError('invalid close')
        cols=cols[ok];data=data[:,ok]
        row[:7,cols]=data
        row[7,cols]=data[3]/data[4]-1
        self.price[cols]*=1+row[7,cols]
        row[8,cols]=self.price[cols]
        self.days.append(row)
        return row
    def view(self):
        if len(self.days)!=WINDOW: raise ValueError('warmup')
        buf=np.full((len(KEYS),WINDOW,len(self.index)),np.nan)
        for i,row in enumerate(self.days):buf[:,i,:row.shape[1]]=row
        buf.flags.writeable=False
        return dict(zip(KEYS,buf))
def export(books,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for seat,b in books.items():
        pd.DataFrame(b.log).to_csv(out/(seat+'.csv'),index=False)
        pd.DataFrame(b.orders).to_csv(out/(seat+'_orders.csv'),index=False)
    payload=dict(days=[r['day'] for r in next(iter(books.values())).log],series={key:[r['nav'] for r in b.log] for key,b in books.items()},turn={key:[r['turn'] for r in b.log] for key,b in books.items()})
    (out/'replay.json').write_text(json.dumps(payload,allow_nan=False),encoding='utf8')
