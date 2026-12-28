"""Confirmation run, rules fixed before the new files were seen (26.12.2026).
Usage: python confirm.py FOLDER OUT.csv   (any Tardis trades *.csv.gz, any names: exchange, symbol and day are read from the file)"""
import sys,glob,itertools,os,numpy as np,pandas as pd
DAY=86400000; SEEDS=20; W=250
def load(f):
    d=pd.read_csv(f,usecols=['exchange','symbol','timestamp','local_timestamp','price','amount'])
    day=pd.Timestamp(int(d.local_timestamp.iloc[len(d)//2]),unit='us').normalize(); t0=day.value//1000
    d=d[d.timestamp>=t0-5_000_000]; t=(d.timestamp.values-t0)/1e3; r=(d.local_timestamp.values-t0)/1e3
    o=np.argsort(t,kind='stable')            # event order; ties keep arrival order
    return (d.exchange.iloc[0],d.symbol.iloc[0],str(day.date())),dict(t=t[o],r=r[o],p=d.price.values[o],q=d.amount.values[o],swaps=int((np.diff(t)<0).sum()))
def trig(s,L,kind,x):
    n=DAY//L; w=np.floor(s['t']/L).astype(int); ok=(w>=0)&(w<n)
    if kind=='move':
        st=np.searchsorted(s['t'],np.arange(n)*L,side='left'); op=s['p'][np.maximum(st-1,0)]
        tr=ok.copy(); tr[ok]=np.abs(s['p'][ok]/op[w[ok]]-1)*1e4>=x
    else: tr=ok&(s['q']>=x)
    i=np.flatnonzero(tr); return i,w[i]
def fm(w,v,n): o=np.full(n,np.inf); np.minimum.at(o,w,v); return o
def lead(a,b): return np.where(np.isinf(a)&np.isinf(b),0,np.where(a<b,1,np.where(b<a,2,9)))
def model(A,name,rng):
    off=rng.uniform(1,23)*3.6e6; out=[]
    for s in A:
        t=s['t']; l=s['r']-t
        if name=='real': r=s['r']
        elif name=='iid': r=t+rng.permutation(l)
        else: r=np.maximum.accumulate(t+l[np.searchsorted(t,(t+off)%DAY).clip(0,len(t)-1)])
        out.append(r)
    return out
def later_slower(A,TRs,n,rr):
    e=[];o=[]
    for s,(i,w),r in zip(A,TRs,rr):
        u,k=np.unique(w,return_index=True); x=np.full(n,np.inf); y=x.copy(); x[u]=s['t'][i[k]]; y[u]=r[i[k]]; e.append(x);o.append(y)
    k=np.isfinite(e[0])&np.isfinite(e[1]); g=(e[1]-e[0])[k]; df=((o[0]-e[0][:])[k])-((o[1]-e[1])[k])
    c=(np.abs(g)<=20)&(g!=0)&(np.abs(df)>5); d=np.where(g>0,-df,df)[c]; return int(c.sum()),(100*(d>0).mean() if c.any() else np.nan)
if __name__=='__main__':
    S={}
    for f in sorted(glob.glob(os.path.join(sys.argv[1],'*.csv.gz'))):
        k,v=load(f); S[k]=v; print(k,len(v['t']),'median delay %.1f ms'%np.median(v['r']-v['t']),'negative %.2f%%'%(100*(v['r']<v['t']).mean()),'in-stream swaps',v['swaps'],flush=True)
    first={}                                 # size thresholds: earliest day available for that instrument
    for k in sorted(S,key=lambda k:k[2]): first.setdefault(k[:2],np.quantile(S[k]['q'],[.9,.99]))
    rows=[]
    for day in sorted({k[2] for k in S}):
        ks=sorted(k for k in S if k[2]==day)
        for a,b in itertools.combinations(ks,2):
            if not (a[0]==b[0] or a[1][:3]==b[1][:3]): continue   # same exchange, or same asset on two exchanges
            A=[S[a],S[b]]
            for L in (1000,60000):
                n=DAY//L; end=(np.arange(n)+1)*L+W
                t=np.r_[A[0]['t'],A[1]['t']]; r=np.r_[A[0]['r'],A[1]['r']]; ok=(t>=0)&(t<DAY); t,r=t[ok],r[ok]; w=(t//L).astype(int); o=np.lexsort((r,w)); tt,ww=t[o],w[o]
                dis=100*len(np.unique(ww[1:][(np.diff(tt)<0)&(np.diff(ww)==0)]))/n
                for rn,kind,x in (('q90','size',0),('q99','size',1),('m1','move',1),('m2','move',2)):
                    TRs=[trig(s,L,kind,first[k[:2]][x] if kind=='size' else x) for s,k in zip(A,(a,b))]
                    for m in ('real','joint_shift','iid'):
                        C=[];Q=[]
                        for sd in range(1 if m=='real' else SEEDS):
                            rr=model(A,m,np.random.default_rng([12,sd])); E=[];V=[];F=[]
                            for s,(i,w),r in zip(A,TRs,rr):
                                te=s['t'][i]; ar=r[i]; k=ar<=end[w]; E.append(fm(w,te,n)); V.append(fm(w[k],te[k],n)); F.append(fm(w[k],ar[k],n))
                            Y,v,f=lead(*E),lead(*V),lead(*F); mm=(Y!=9)&(v!=9); C.append(int((f!=v)[mm].sum()))
                            if L==1000: Q.append(later_slower(A,TRs,n,rr))
                        rows.append(dict(day=day,a='/'.join(a[:2]),b='/'.join(b[:2]),L=L//1000,rule=rn,model=m,decisions=int(((Y==1)|(Y==2)).sum()),disorder=round(dis,2),changed=np.mean(C),lo=min(C),hi=max(C),
                            late=int((v!=Y)[mm].sum()),pairs=np.mean([q[0] for q in Q]) if Q else np.nan,later_slower=np.nanmean([q[1] for q in Q]) if Q else np.nan))
    pd.DataFrame(rows).to_csv(sys.argv[2],index=False)
