"""Повторна перевірка чисел статті (v15), код написано заново.
Запуск: python v15_check.py ТЕКА_raw input.json.gz
ТЕКА_raw - 07_Binance/raw; input.json.gz - data/ з архіву Article1_Order_Replay_v0.3.zip.
Потрібні numpy і pandas. Результати друкуються на екран."""
import sys,os,tempfile
RAW_DIR=os.path.join(sys.argv[1],''); INPUT=sys.argv[2]
os.environ['CS_WORKDIR']=tempfile.mkdtemp()
import time,pickle,glob,json,gzip,collections,numpy as np,pandas as pd

print("\n===== Таблиці 10, 11 і підрозділ 5.6")
import gzip,json,numpy as np,collections
D=json.load(gzip.open(INPUT,'rt'))
ks=list(D); print(len(ks), ks[:3], ks[-3:]); v,t,*_=D[ks[0]]; print(len(v),len(t),v[:8],t[:8])
G=collections.defaultdict(list)
for k in ks: ds,b,r,p=k.split('/'); G[ds,p].append((b,r,np.array(D[k][0],float),np.array(D[k][1],float)))
for g in G: 
    dl=np.concatenate([x[3]-900*np.arange(len(x[3])) for x in G[g]]); print(g,len(G[g]),'share delayed %.3f max %.0f min>0 %.0f'%((dl>0).mean(),dl.max(),dl[dl>0].min()), 'blocks',len({x[0] for x in G[g]}))
# value segments used in windows (indices 650..1449)
a=np.stack([x[2] for x in G[[g for g in G if g[0]=='E1'][0]]]); print('value ranges by 200:',[(a[:,s:s+200].min(),a[:,s:s+200].max()) for s in range(650,1450,200)], a.shape)
def cross(vals,th,ok):      # vals: (N,4) already in processing order, ok mask same order; compress invalid
    out=np.zeros(len(vals),int)
    prev=np.full(len(vals),np.nan)
    for c in range(vals.shape[1]):
        x=vals[:,c]; m=ok[:,c]
        out|=(m & ~np.isnan(prev) & (prev<th) & (x>=th)).astype(int)
        prev=np.where(m,x,prev)
    return out
I=np.arange(653,1450); J=I[:,None]+np.arange(-3,1)
def fo(V,key,ok,th):
    k=np.where(ok,key,np.inf); o=np.argsort(k,1,kind='stable'); r=np.arange(len(V))[:,None]; return cross(V[r,o],th,ok[r,o])
R={}
for g,L in G.items():
    th=10 if g[0]=='E1' else 10000
    for W in (900,1800):
        for B in (0,900,1800):
            rows=[]
            for b,r,v,t in L:
                V=v[J];A=t[J];E=J*900.;d=(I*900+W)[:,None]
                rel=np.maximum(A,E+B)
                e=cross(V,th,np.ones_like(V,bool)); y2=cross(V,th,A<=d); y3=cross(V,th,rel<=d)
                key=rel+E*1e-9            # ties released in event order
                y4=fo(V,key,rel<=d,th)
                rows.append([ (y2!=e).mean(),(y3!=e).mean(),(y4!=e).mean(),((e==1)&(y4==0)).mean(),((e==0)&(y4==1)).mean(),(y4!=y3).mean(),e.mean(),(~(rel<=d)).all(1).mean(),(y4!=y3).sum(),e.sum()])
            x=np.array(rows); R[g,W,B]=x; m=100*x.mean(0)
            print(g,W//60,B,'D4 %.2f | nondel %.2f hold %.2f order %.2f | miss %.2f false %.2f | changed %.3f pos %.2f noans %.3f | n changed %d pos %d'%(m[2],m[0],m[1]-m[0],m[2]-m[1],m[3],m[4],m[5],m[6],m[7],x[:,8].sum(),x[:,9].sum()))
for p in {g for g in G if g[0]=='E1'}:
    for W in (900,1800):
        a,b=R[p,W,0][:,2],R[p,W,1800][:,2]; print(p,W,'none 5-95%%: %.1f-%.1f  b1800 %.1f-%.1f  worse %d tie %d better %d'%(*np.percentile(100*a,[5,95]),*np.percentile(100*b,[5,95]),(b>a).sum(),(b==a).sum(),(b<a).sum()))
# watermark and speculation
for g,L in G.items():
    if g[0]!='E1': continue
    for dl in (900,1800,2700):
        o=[]
        for b,r,v,t in L:
            V=v[J];A=t[J];tau=I*900
            # watermark passes tau when first record with event time >= tau+delta arrives
            suf=np.minimum.accumulate(t[::-1])[::-1]; tf=suf[np.ceil((tau+dl)/900).astype(int)]
            ok=A<=tf[:,None]; e=cross(V,10,np.ones_like(ok)); s=cross(V,10,ok); a=fo(V,A,ok,10); o.append([(tf-tau).mean()/60,100*(s!=e).mean(),100*(a!=e).mean(),100*(~ok).any(1).mean()])
        print(g,'WM',dl//60,np.round(np.mean(o,0),3))
    o=[];dur=[];sw=[0,0]
    for b,r,v,t in L:
        V=v[J];A=t[J];tau=(I*900)[:,None]; e=cross(V,10,np.ones_like(V,bool))
        times=np.sort(np.maximum(A,tau),1); times=np.c_[tau,times]
        S=[cross(V,10,A<=times[:,[c]]) for c in range(5)]; H=[fo(V,A,A<=times[:,[c]],10) for c in range(5)]
        w=sum((S[c]!=e)*(times[:,c+1]-times[:,c]) for c in range(4)); wrong=(w>0); dur+=list(w[wrong]/60)
        ch=np.any([S[c]!=S[c+1] for c in range(4)],0); chH=np.any([H[c]!=H[c+1] for c in range(4)],0)
        flip=np.any([(S[c]==e)&(S[c+1]!=e) for c in range(4)],0)
        o.append([100*(S[0]!=e).mean(),100*(H[0]!=e).mean(),100*(S[4]!=e).mean(),100*(H[4]!=e).mean(),100*ch.mean(),100*chH.mean(),100*wrong.mean(),100*(A>tau).any(1).mean(),100*flip.mean()])
    print(g,'SPEC first sorted/arrival, last sorted/arrival, corrected sorted/arrival, everwrong, incomplete, right->wrong',np.round(np.mean(o,0),2),'mean wrong min %.1f'%np.mean(dur))

print("\n===== Таблиця 5")
import os,re,glob,time,numpy as np,pandas as pd,pickle
T0=time.time(); RAW=RAW_DIR
S={};swap={};total=0
for f in sorted(glob.glob(RAW+'*.csv')+glob.glob(RAW+'tardis*.csv.gz')):
    d=pd.read_csv(f,compression='gzip',usecols=['exchange','symbol','timestamp','local_timestamp','price','amount'])
    total+=len(d); ex,sy=d.exchange[0],d.symbol[0]
    day=str(pd.to_datetime(d.local_timestamp.median(),unit='us').date()); base=int(pd.Timestamp(day).timestamp()*1e6)
    ts=d.timestamp.to_numpy()-base; lo=d.local_timestamp.to_numpy()-base       # integers, microseconds
    inv=int((np.diff(ts)<0).sum()); o=np.argsort(ts,kind='stable')
    S[day,ex,sy]=dict(t=ts[o],r=lo[o],p=d.price.to_numpy()[o],q=d.amount.to_numpy()[o]); swap[day,ex,sy]=inv/len(d)
    l=(lo-ts)/1e3; print(day,ex,sy,len(d),'median %.1f p99 %.1f max %.0f neg %d swaps %.5f%% subms %s before-day %d'%(np.median(l),np.quantile(l,.99),l.max(),(l<0).sum(),100*inv/len(d),bool((ts%1000).any()),(ts<0).sum()))
print('total',total,time.time()-T0)
thr={}
for (day,ex,sy) in sorted(S):
    if (ex,sy) not in thr: thr[ex,sy]=np.quantile(S[day,ex,sy]['q'],[.9,.99]); print('thr from',day,ex,sy,thr[ex,sy])
DAYUS=86_400_000_000
def firsts(s,Lus,rule,x,k):
    """index of triggering trades, own route: pandas groupby on window number"""
    w=s['t']//Lus; inside=(s['t']>=0)&(s['t']<DAYUS)
    if rule=='q': hit=inside&(s['q']>=x)
    else:
        # last price before each window: walk through changes of window number
        first=np.r_[True,w[1:]!=w[:-1]]; prev=np.r_[s['p'][0],s['p'][:-1]]
        ref=pd.Series(np.where(first,prev,np.nan)).ffill().to_numpy(); hit=inside&(abs(s['p']/ref-1)>=x*(1-1e-12))
    i=np.flatnonzero(hit); return i,w[i]
def decide(ws,ks,n):
    """who is first: smallest key per window for each stream; 0 none,1 A,2 B,9 tie"""
    M=[]
    for w,k in zip(ws,ks):
        z=pd.Series(k).groupby(w).min().reindex(range(n)).to_numpy(float); M.append(np.where(np.isnan(z),np.inf,z))
    a,b=M; return np.where(np.isinf(a)&np.isinf(b),0,np.where(a==b,9,np.where(a<b,1,2)))
days=sorted({k[0] for k in S}); PAIRS={'Bin':(('binance','BTCUSDT'),('binance','ETHUSDT')),'xBTC':(('binance','BTCUSDT'),('coinbase','BTC-USD')),'xETH':(('binance','ETHUSDT'),('coinbase','ETH-USD')),'CB':(('coinbase','BTC-USD'),('coinbase','ETH-USD'))}
RU={'q90':('q',0),'q99':('q',1),'m1':('m',1e-4),'m2':('m',2e-4)}
def TR(day,st,L,ru):
    k,x=RU[ru]; return firsts(S[(day,)+st],L*1_000_000,k,thr[st][x] if k=='q' else x,ru)
out=[]
for day in days:
    for pn,(a,b) in PAIRS.items():
        if (day,)+a not in S or (day,)+b not in S: continue
        A,B=S[(day,)+a],S[(day,)+b]
        for L in (1,60):
            n=86400//L; Lu=L*1_000_000
            tt=np.r_[A['t'],B['t']]; rr=np.r_[A['r'],B['r']]; m=(tt>=0)&(tt<DAYUS); tt=tt[m]; rr=rr[m]; o=np.argsort(rr,kind='stable'); tt=tt[o]; w=tt//Lu
            cm=pd.Series(tt).groupby(w).cummax().to_numpy(); dis=100*len(np.unique(w[tt<cm]))/n     # an event older than one already seen in its window
            for ru in RU:
                q=[TR(day,z,L,ru) for z in (a,b)]; T=[X['t'][i] for X,(i,_) in zip((A,B),q)]; Rr=[X['r'][i] for X,(i,_) in zip((A,B),q)]; ws=[z[1] for z in q]
                ok=[r<=(w_+1)*Lu+250_000 for r,w_ in zip(Rr,ws)]
                ref=decide(ws,T,n); av=decide([w_[k] for w_,k in zip(ws,ok)],[x[k] for x,k in zip(T,ok)],n); ac=decide([w_[k] for w_,k in zip(ws,ok)],[x[k] for x,k in zip(Rr,ok)],n)
                g=(ref!=9)&(av!=9); out.append((day,pn,L,ru,dis,int(np.isin(ref,(1,2)).sum()),int((ref==9).sum()),int(((ac!=av)&g).sum()),int(((av!=ref)&g).sum()),int(((ac==9)&g).sum())))
O=pd.DataFrame(out,columns='day pair L rule dis dec tie chg late rtie'.split()); O['pct']=100*O.chg/O.dec
os.makedirs(os.environ['CS_WORKDIR']+'/.cache',exist_ok=True); O.to_csv(os.environ['CS_WORKDIR']+'/.cache/recheck_real.csv',index=False)
g=O.groupby(['L','rule','pair']); print(g.agg(chg=('chg','sum'),dec=('dec','sum'),lo=('pct','min'),hi=('pct','max'),dlo=('dis','min'),dhi=('dis','max'),tie=('tie','sum'),rtie=('rtie','sum'),late=('late','sum')).round(2).to_string())
N=O[~O.day.isin(('2024-01-01','2024-02-01'))]; print(N[N.L==1].groupby(['rule','pair'])[['chg','dec']].sum().assign(p=lambda d:(100*d.chg/d.dec).round(3)).to_string())
print('max tie share %',(100*O.tie/(O.dec+O.tie)).max().round(2)); print(O.sort_values('pct').tail(4).to_string()); print(O[(O.L==60)&(O.rule=='m1')&(O.pair=='xBTC')].to_string())
print(time.time()-T0)

print("\n===== Таблиці 6, 7")
T0=time.time()
new=['2024-03-01','2024-06-01','2024-09-01','2024-12-01']; pr=[(d,p) for d in new for p in PAIRS]+[(d,'Bin') for d in ('2024-01-01','2024-02-01')]
Lu=1_000_000; n=86400; REP=20
Q={(d,p,ru):[TR(d,z,1,ru) for z in PAIRS[p]] for d,p in pr for ru in RU}
def answers(X,q,R_):
    T=[x['t'][i] for x,(i,_) in zip(X,q)]; A=[r[i] for r,(i,_) in zip(R_,q)]; ws=[z[1] for z in q]; ok=[r<=(w+1)*Lu+250_000 for r,w in zip(A,ws)]
    def f(ks,sel):
        M=[]
        for w,k,s_ in zip(ws,ks,sel):
            z=np.full(n,np.inf); w,k=w[s_],k[s_]
            if len(w): o=np.lexsort((k,w)); w,k=w[o],k[o]; h=np.r_[True,w[1:]!=w[:-1]]; z[w[h]]=k[h]
            M.append(z)
        a,b=M; return np.where(np.isinf(a)&np.isinf(b),0,np.where(a==b,9,np.where(a<b,1,2))),a,b
    al=[np.ones(len(w),bool) for w in ws]; e,ea,eb=f(T,al); v,_,_=f(T,ok); c,_,_=f(A,ok); return e,ea,eb,v,c,(c!=v)&(e!=9)&(v!=9)
def hour(ch): return ch.reshape(24,3600).sum(1)
real={};H={};LS={};p99={};gap90={}
def later(X,q,R_,e,ea,eb):
    # receipt delay of the first event itself in each stream
    k=np.isfinite(ea)&np.isfinite(eb); dl=[]
    for x,(i,w),r in zip(X,q,R_):
        h=np.r_[True,w[1:]!=w[:-1]]; z=np.full(n,np.nan); z[w[h]]=(r[i]-x['t'][i])[h]; dl.append(z)
    g=(eb-ea)[k]/1e3; df=(dl[1]-dl[0])[k]/1e3; m=(abs(g)<=20)&(g!=0)&(abs(df)>5); s=np.sign(g)*df
    return int(m.sum()),int((s[m]>0).sum()),np.quantile(abs(df[abs(g)<=50]),.9) if (abs(g)<=50).any() else np.nan
for d,p in pr:
    X=[S[(d,)+z] for z in PAIRS[p]]; lat=[x['r']-x['t'] for x in X]
    for ru in RU:
        a=answers(X,Q[d,p,ru],[x['r'] for x in X]); H[d,p,ru,'real']=hour(a[5]); LS[d,p,ru,'real']=later(X,Q[d,p,ru],[x['r'] for x in X],*a[:3])
        for m in ('iid','sort','hold','shift'): H[d,p,ru,m]=np.zeros(24)
        LS[d,p,ru,'iid']=[]
    p99[d,p]=[]
    rng=np.random.default_rng([777,new.index(d) if d in new else 9,len(p),ord(p[-1]),int(d[5:7])])
    for rep in range(REP):
        r0=[x['t']+rng.permutation(l) for x,l in zip(X,lat)]
        off=int(rng.uniform(1,23)*3.6e9)
        M={'iid':r0,'sort':[np.sort(r) for r in r0],'hold':[np.maximum.accumulate(r) for r in r0],
           'shift':[np.maximum.accumulate(x['t']+l[np.searchsorted(x['t'],(x['t']+off)%DAYUS).clip(0,len(l)-1)]) for x,l in zip(X,lat)]}
        if rep==0: p99[d,p]=[(np.quantile(r-x['t'],.99)/np.quantile(l,.99)) for r,x,l in zip(M['hold'],X,lat)]
        for m,R_ in M.items():
            for ru in RU:
                a=answers(X,Q[d,p,ru],R_); H[d,p,ru,m]=H[d,p,ru,m]+hour(a[5])/REP
                if m=='iid': LS[d,p,ru,'iid'].append(later(X,Q[d,p,ru],R_,*a[:3]))
    print(d,p,'%.0f s'%(time.time()-T0),flush=True)
pickle.dump((H,LS,p99),open(os.environ['CS_WORKDIR']+'/.cache/recheck_models.pkl','wb'))
bt=np.random.default_rng(5).integers(0,96,(5000,96))
for ru in RU:
    for p in PAIRS:
        r=np.concatenate([H[d,p,ru,'real'] for d in new]); s_='%s %-5s real %d'%(ru,p,r.sum())
        for m in ('iid','sort','hold','shift'):
            x=np.concatenate([H[d,p,ru,m] for d in new]); k=x[bt].sum(1)/np.maximum(r[bt].sum(1),1e-9); s_+=' | %s %.0f K %.2f (%.2f-%.2f)'%(m,x.sum(),x.sum()/r.sum(),*np.quantile(k,[.025,.975]))
        print(s_,'| daily iid',[ (round(H[d,p,ru,'iid'].sum()/max(H[d,p,ru,'real'].sum(),1),2),int(H[d,p,ru,'real'].sum())) for d in new])
print('Jan/Feb iid K',[(ru,d,round(H[d,'Bin',ru,'iid'].sum()/max(1,H[d,'Bin',ru,'real'].sum()),1)) for ru in RU for d in ('2024-01-01','2024-02-01')])
for ru in ('q90','m1'):
    for p in PAIRS:
        a=[LS[d,p,ru,'real'] for d in new]; b=[z for d in new for z in LS[d,p,ru,'iid']]
        print('table7',ru,p,sum(z[0] for z in a),'%.1f'%(100*sum(z[1] for z in a)/sum(z[0] for z in a)),'iid %.1f'%(100*sum(z[1] for z in b)/sum(z[0] for z in b)),'gap90 real/iid',[(round(LS[d,p,ru,'real'][2],1),round(np.mean([z[2] for z in LS[d,p,ru,'iid']]),1)) for d in new])
print('hold p99 growth',{k:np.round(v,1) for k,v in p99.items()})

print("\n===== Таблиця 9")
for d in ('2024-01-01','2024-02-01'):
    X=[S[(d,)+z] for z in PAIRS['Bin']]; q=Q[d,'Bin','q90']; ws=[w for _,w in q]; T=[x['t'][i] for x,(i,_) in zip(X,q)]; Rr=[x['r'][i] for x,(i,_) in zip(X,q)]
    ref=decide(ws,T,n)
    for B in (0,50,200):
        dl=[(w+1)*Lu+50_000 for w in ws]; rel=[np.maximum(r,t+B*1000) for r,t in zip(Rr,T)]
        ka=[r<=e for r,e in zip(Rr,dl)]; kv=[r<=e for r,e in zip(rel,dl)]
        A_=decide([w[k] for w,k in zip(ws,ka)],[t[k] for t,k in zip(T,ka)],n); V_=decide([w[k] for w,k in zip(ws,kv)],[t[k] for t,k in zip(T,kv)],n); F_=decide([w[k] for w,k in zip(ws,kv)],[t[k] for t,k in zip(rel,kv)],n)
        g=(ref!=9)&(A_!=9)&(V_!=9); D2,D3,D4=[int(((z!=ref)&g).sum()) for z in (A_,V_,F_)]; print(d,B,'total',D4,'nondelivery',D2,'holding',D3-D2,'order',D4-D3,'decisions',int(np.isin(ref,(1,2)).sum()))

print("\n===== Таблиця 8: зв’язок затримок сусідніх угод")
rows=[];Hf={}
for p in PAIRS:
  for ru in ('q90','m1'):
    acc=dict(fr=np.zeros(96),fi=np.zeros(96),fs=np.zeros(96),cr=0,ci=0,cs=0); corr=[];corm=[];multi=[0,0]
    for di,d in enumerate(new):
        X=[S[(d,)+z] for z in PAIRS[p]]; q=Q[d,p,ru]; lat=[x['r']-x['t'] for x in X]
        # first trigger of every window per stream, both present, not simultaneous
        fi=[]
        for x,(i,w) in zip(X,q):
            h=np.r_[True,w[1:]!=w[:-1]]; z=np.full(n,-1); z[w[h]]=i[h]; fi.append(z)
            c=pd.Series(1,index=w).groupby(level=0).sum(); multi[0]+=int((c>1).sum()); multi[1]+=len(c)
        both=(fi[0]>=0)&(fi[1]>=0); wi=np.flatnonzero(both); a,b=fi[0][wi],fi[1][wi]; ta,tb=X[0]['t'][a],X[1]['t'][b]; ne=ta!=tb
        def swaps(R_): return np.bincount((wi//3600)[ne],weights=(((ta<tb)!=(R_[0][a]<R_[1][b])))[ne],minlength=24)
        acc['fr'][di*24:di*24+24]+=swaps([x['r'] for x in X]); acc['cr']+=H[d,p,ru,'real'].sum()
        rng=np.random.default_rng([555,int(d[5:7]),len(p),ord(p[-1])])
        for rep in range(20):
            R0=[x['t']+rng.permutation(l) for x,l in zip(X,lat)]; acc['fi'][di*24:di*24+24]+=swaps(R0)/20; acc['fs'][di*24:di*24+24]+=swaps([np.sort(r) for r in R0])/20
        acc['ci']+=H[d,p,ru,'iid'].sum(); acc['cs']+=H[d,p,ru,'sort'].sum()
        # do the first and second trigger of a stream share their delay?
        for x,l,(i,w) in zip(X,lat,q):
            s=w[1:]==w[:-1]; h=np.r_[True,w[1:]!=w[:-1]][:-1]; k=s&h; corr.append(np.c_[l[i[:-1][k]],l[i[1:][k]]]); u=rng.permutation(l); corm.append(np.c_[u[i[:-1][k]],u[i[1:][k]]])
    f,m=acc['fr'],acc['fi']; K=m[bt].sum(1)/f[bt].sum(1); c=np.concatenate(corr)/1e3; cm=np.concatenate(corm)/1e3
    print('%-5s %-4s first-event swaps real %d iid %.0f sort %.0f | changed real %d iid %.0f sort %.0f | K first %.2f (%.2f-%.2f) K changed %.2f | windows with >1 trigger %.0f%% | |d1-d2|<1ms real %.0f%% model %.0f%% rank corr %.2f'%(p,ru,f.sum(),m.sum(),acc['fs'].sum(),acc['cr'],acc['ci'],acc['cs'],m.sum()/f.sum(),*np.quantile(K,[.025,.975]),acc['ci']/acc['cr'],100*multi[0]/multi[1],100*(abs(c[:,0]-c[:,1])<1).mean(),100*(abs(cm[:,0]-cm[:,1])<1).mean(),pd.DataFrame(c).corr('spearman').iloc[0,1]))
    print('       daily first-event K',[(round(m[k*24:k*24+24].sum()/max(1,f[k*24:k*24+24].sum()),2),int(f[k*24:k*24+24].sum())) for k in range(4)])
# direct test: one random delay for all trades of a stream inside a window (keeps the whole window together)
for p in PAIRS:
  for ru in ('q90','m1'):
    tot=[]
    for d in new:
        X=[S[(d,)+z] for z in PAIRS[p]]; q=Q[d,p,ru]; rng=np.random.default_rng([556,int(d[5:7]),len(p),ord(p[-1])]); c=0
        for rep in range(20):
            R_=[]
            for x,(i,w) in zip(X,q):
                l=x['r']-x['t']; dw=rng.choice(l,n); r=x['t'].copy(); r[i]=x['t'][i]+dw[w]; R_.append(r)
            c+=answers(X,q,R_)[5].sum()/20
        tot.append(c)
    rl=sum(H[d,p,ru,'real'].sum() for d in new); print('common delay per window',p,ru,'changed %.0f real %d K %.2f'%(sum(tot),rl,sum(tot)/rl),[round(t/max(1,H[d,p,ru,'real'].sum()),2) for t,d in zip(tot,new)])

print("\n===== Таблиця 8: спільна затримка, інтервали")
for ru in ('q90','m1'):
  for p in PAIRS:
    c=[];r=[]
    for d in new:
        X=[S[(d,)+z] for z in PAIRS[p]]; q=Q[d,p,ru]; rng=np.random.default_rng([556,int(d[5:7]),len(p),ord(p[-1])]); h=np.zeros(24)
        for rep in range(20):
            R_=[]
            for x,(i,w) in zip(X,q):
                l=x['r']-x['t']; dw=rng.choice(l,n); z=x['t'].copy(); z[i]=x['t'][i]+dw[w]; R_.append(z)
            h+=hour(answers(X,q,R_)[5])/20
        c.append(h); r.append(H[d,p,ru,'real'])
    day=[round(a.sum()/max(1,b.sum()),2) for a,b in zip(c,r)]; c=np.concatenate(c);r=np.concatenate(r); K=c[bt].sum(1)/r[bt].sum(1)
    print(ru,p,'real %d common %.0f K %.2f (%.2f-%.2f)'%(r.sum(),c.sum(),c.sum()/r.sum(),*np.quantile(K,[.025,.975])),'daily',day,[int(b.sum()) for b in np.split(r,4)])

print("\n===== Підрозділ 5.7, рис. 5")
import json,gzip,numpy as np,time,os
D=json.load(gzip.open(INPUT,'rt')); V=np.array([D[k][0] for k in sorted(D) if k.startswith('E1/') and k.endswith('S2a')],float); N=V.shape[1]
I=np.arange(653,1450); J=I[:,None]+np.arange(-3,1); tau=I*900.; BS=np.r_[np.arange(0,2701,150),3000]; NS=(8,32,96); QS=(.5,.75,.9,.95,1.)
OR=[(c,b) for c in (0,150,300,600,900) for b in BS[::2]]
def lag(scn,rng):
    st=np.zeros(N,bool)
    if scn=='stable': return np.where(rng.random(N)<.25,rng.integers(1,2701,N),0),st
    c,b={'6h':(192,24),'24h':(384,96)}[scn]; s=rng.random()<b/(b+c)
    for i in range(N):
        st[i]=s
        if rng.random()<1/(b if s else c): s=not s
    return np.where(st,np.where(rng.random(N)<.75,rng.integers(900,2701,N),0),np.where(rng.random(N)<.25,rng.integers(1,301,N),0)),st
W8=1<<np.arange(4)
def table(v):
    x=v[J]; T=np.zeros((len(I),16),bool)
    for m in range(1,16):
        s=[c for c in range(4) if m>>c&1]; T[:,m]=((x[:,s[:-1]]<10)&(x[:,s[1:]]>=10)).any(1) if len(s)>1 else False
    return T
TT=[table(v) for v in V]; R=np.arange(len(I))
def err(j,a,K): m=((a[J]<=(tau+K)[:,None])*W8).sum(1); return 100*((TT[j][R,m]!=TT[j][:,15])|(m==0)).mean(),K.mean()/60
kinds=['static']*len(BS)+['adaptive']*15+['oracle']*len(OR)+['early']*len(BS); kinds=np.array(kinds); lab=['']*len(BS)+['n=%d,q=%g'%(a,b) for a in NS for b in QS]+['']*(len(OR)+len(BS))
A={}
for scn in ('stable','6h','24h'):
    X=np.zeros((20,80,len(kinds),2))
    for rep in range(20):
        for j in range(80):
            rng=np.random.default_rng([4242,rep,j,len(scn)]); d,st=lag(scn,rng); a=np.arange(N)*900.+d; o=np.argsort(a,kind='stable'); da=d[o]; m=np.searchsorted(a[o],tau,'right'); K=[np.full(len(I),float(b)) for b in BS]
            for nn in NS:
                h=np.sort(np.stack([da[m-1-q] for q in range(nn)],1),1); K+=[h[:,int(np.ceil(q*(nn-1)-1e-9))].astype(float) for q in QS]
            K+=[np.where(st[I],float(b),float(c)) for c,b in OR]; full=np.maximum(a[J].max(1)-tau,0); K+=[np.minimum(float(b),full) for b in BS]
            X[rep,j]=[err(j,a,k) for k in K]
    A[scn]=X
def front(ix,M):
    keep=[];best=9e9
    for i in sorted(ix,key=lambda i:(M[i,1],M[i,0])):
        if M[i,0]<best-1e-9: keep.append(i);best=M[i,0]
    return keep
sel={}
for s,X in A.items():
    tu=X[:,:20].mean((0,1)); te=X[:,20:].mean((0,1)); per=X[:,20:].mean(1)
    for k in ('static','adaptive','oracle','early'): sel[s,k]=front(np.flatnonzero(kinds==k),tu)
    st=np.flatnonzero(kinds=='static'); print(s,'adaptive settings chosen on 20 tuning journals:')
    for i in sel[s,'adaptive']:
        g=np.array([np.interp(per[r,i,1],per[r,st,1],per[r,st,0])-per[r,i,0] for r in range(20)]); sw=np.mean([np.interp(per[r,i,1],per[r,st,1],per[r,st,0]) for r in range(20)])
        print('  ',lab[i],'wait %.1f err %.2f static %.2f gain %.2f [%.2f..%.2f] better %d/20'%(te[i,1],te[i,0],sw,g.mean(),g.min(),g.max(),(g>0).sum()))
    e=np.flatnonzero(kinds=='early')[list(BS).index(2700)]; print('   early close: err %.3f wait %.1f; static 2700 s err %.3f wait 45'%(te[e,0],te[e,1],te[st[list(BS).index(2700)],0]))
np.savez_compressed(os.environ['CS_WORKDIR']+'/.cache/varwait20.npz',**A)
