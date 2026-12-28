"""Bounded worker protocol for the bundled, reviewed entries only. Not a sandbox."""
import builtins, sys, os, json, warnings, hashlib
import numpy as np
import numpy.ma
import numpy._core._methods
np.median([1,2,3])
from numbers import Integral
from pathlib import Path
root=Path(__file__).resolve().parent
def emit(obj):
    sys.stdout.buffer.write(json.dumps(obj,allow_nan=False,separators=(',',':')).encode()+b'\n')
    sys.stdout.buffer.flush()
def read(n):
    raw=sys.stdin.buffer.read(n)
    if len(raw)!=n:
        raise EOFError()
    return raw
def array(n,dtype):
    return np.frombuffer(read(n*8),dtype=dtype)
def numeric_import(name,*args):
    if name=='numpy._core._methods':
        return builtins.__import__(name,*args)
    if name!='numpy':
        raise ImportError(name)
    return np
def guard(event,args):
    if event=='open':
        p,mode,flags=args
        if not isinstance(p,(str,bytes)) or flags & (os.O_CREAT|os.O_RDWR|os.O_WRONLY|os.O_TRUNC):
            raise PermissionError('file')
        path=os.path.normcase(os.path.abspath(os.fsdecode(p)))
        if not path.startswith(prefix):
            raise PermissionError('outside')
    if event.startswith(('socket.','subprocess.','os.system','os.startfile','os.spawn','ctypes.dlopen','os.exec','os.remove','os.rename','os.mkdir','os.link','os.symlink','os.listdir','os.scandir')):
        raise PermissionError(event)
def run():
    global prefix
    emit({'ready':True,'numpy':np.__version__})
    line=sys.stdin.buffer.readline()
    if not line:return
    meta=json.loads(line)
    raw=read(meta['bytes'])
    assert hashlib.sha256(raw).hexdigest()==meta['sha256']
    policy={s:getattr(builtins,s) for s in 'int float bool dict len list range min max enumerate set sorted'.split()}
    policy['__import__']=numeric_import
    warnings.simplefilter('ignore',RuntimeWarning)
    prefix=os.path.normcase(str(root))+os.sep
    sys.addaudithook(guard)
    code=compile(raw,'strategy.py','exec')
    ns={'__builtins__':policy}
    exec(code,ns)
    choose=ns['select']
    emit({'source':meta['sha256']})
    window=None
    keys='open high low close pre_close vol amount ret price'.split()
    for line in sys.stdin.buffer:
        h=json.loads(line)
        n=h['n']
        if h['full']:
            window=array(9*121*n,'<f8').reshape(9,121,n).copy()
        else:
            if n>window.shape[2]:
                window=np.pad(window,((0,0),(0,0),(0,n-window.shape[2])),constant_values=np.nan)
            # Move rows in-place with overlap-safe assignment.
            window[:,:-1,:]=window[:,1:,:]
            window[:,-1,:]=array(9*n,'<f8').reshape(9,n)
        window.flags.writeable=False
        x=dict(zip(keys,window))
        account=dict(cash=h['cash'],equity=h['equity'],shares=array(n,'<i8'),sellable=array(n,'<i8'),mark=array(n,'<f8'))
        y=choose(x,account,h['step'])
        if type(y) is not dict or len(y)>60:raise ValueError('result must be ordinary dict of <=60')
        pairs=[]
        for k,q in y.items():
            if any(not isinstance(z,Integral) or isinstance(z,(bool,np.bool_)) for z in (k,q)):raise ValueError('order type')
            pairs.append((int(k),int(q)))
        window.flags.writeable=True
        emit({'step':h['step'],'orders':pairs})
try:
    run()
except BaseException as e:
    tb=e.__traceback__
    where=[]
    while tb:
        where.append((os.path.basename(tb.tb_frame.f_code.co_filename),tb.tb_lineno))
        tb=tb.tb_next
    emit({'error':type(e).__name__,'detail':str(e)[:140],'locations':where[-5:]})
    sys.exit(2)
