
import sys,glob,os,importlib.util,warnings,numpy as np,pandas as pd; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
R=r'research'
sp=importlib.util.spec_from_file_location('cf',R+r'\04_Manuscripts\v12_confirm.py'); cf=importlib.util.module_from_spec(sp); sys.dont_write_bytecode=True; sp.loader.exec_module(cf)
def load(f):
    d=pd.read_csv(f,usecols=['exchange','symbol','timestamp','local_timestamp','price','amount'],compression='gzip')
    day=pd.Timestamp(int(d.local_timestamp.iloc[len(d)//2]),unit='us').normalize(); t0=int(day.timestamp())*1_000_000
    d=d[d.timestamp>=t0-5_000_000]; t=(d.timestamp.values-t0)/1e3; r=(d.local_timestamp.values-t0)/1e3; o=np.argsort(t,kind='stable')
    return (d.exchange.iloc[0],d.symbol.iloc[0],str(day.date())),dict(t=t[o],r=r[o],p=d.price.values[o],q=d.amount.values[o])
P={'Binance':(('binance','BTCUSDT'),('binance','ETHUSDT')),'BTC cross':(('binance','BTCUSDT'),('coinbase','BTC-USD')),'ETH cross':(('binance','ETHUSDT'),('coinbase','ETH-USD')),'Coinbase':(('coinbase','BTC-USD'),('coinbase','ETH-USD'))}
RU=(('q90','size',0),('q99','size',1),('m1','move',1),('m2','move',2))
def job(a):
    pn,day,fa,fb,tha,thb=a; ka,A=load(fa); kb,B=load(fb); AA=[A,B]; L=1000; n=cf.DAY//L; end=(np.arange(n)+1)*L+cf.W; rows=[]; hr=np.arange(n)//3600
    TR={rn:[cf.trig(s,L,kind,th[x] if kind=='size' else x) for s,th in zip(AA,(tha,thb))] for rn,kind,x in RU}
    for m in ('real','iid','iid_sorted','iid_hold','shift'):
        for sd in range(1 if m=='real' else 20):
            rng=np.random.default_rng([12,sd])
            if m in ('real','iid'): rr=cf.model(AA,m,rng)
            elif m=='shift': rr=cf.model(AA,'joint_shift',rng)
            else:
                rr=cf.model(AA,'iid',rng); rr=[np.sort(r) if m=='iid_sorted' else np.maximum.accumulate(r) for r in rr]
            med=[float(np.median(r-s['t'])) for r,s in zip(rr,AA)]; q99=[float(np.quantile(r-s['t'],.99)) for r,s in zip(rr,AA)]
            for rn,_,_ in RU:
                E=[];V=[];F=[]
                for s,(i,w),r in zip(AA,TR[rn],rr):
                    te=s['t'][i];ar=r[i];k=ar<=end[w];E.append(cf.fm(w,te,n));V.append(cf.fm(w[k],te[k],n));F.append(cf.fm(w[k],ar[k],n))
                Y,v,f=cf.lead(*E),cf.lead(*V),cf.lead(*F); c=(f!=v)&(Y!=9)&(v!=9)
                rows.append((pn,day,rn,m,sd,int(c.sum()),int(((f==9)&c).sum()),int(((Y==1)|(Y==2)).sum()),med[0],med[1],q99[0],q99[1],' '.join(map(str,np.bincount(hr,weights=c,minlength=24).astype(int)))))
    return rows
if __name__=='__main__':
    fs=glob.glob(R+r'\07_Binance\raw\*.csv')+glob.glob(R+r'\07_Binance\raw\tardis-*.csv.gz'); K={}; th={}
    for f in fs:
        k,s=load(f); K[k]=f; th[k]=np.quantile(s['q'],[.9,.99])
    first={}
    for k in sorted(K,key=lambda k:k[2]): first.setdefault(k[:2],th[k])
    J=[(pn,d,K[a+(d,)],K[b+(d,)],first[a],first[b]) for pn,(a,b) in P.items() for d in sorted({k[2] for k in K}) if a+(d,) in K and b+(d,) in K]
    print(len(K),'files',len(J),'jobs',flush=True)
    with ProcessPoolExecutor(5) as ex: out=[r for x in ex.map(job,J) for r in x]
    pd.DataFrame(out,columns='pair day rule model seed changed reltie dec med_a med_b q99_a q99_b hours'.split()).to_csv(sys.argv[1],index=False)
