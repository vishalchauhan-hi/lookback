import json,replay as r,numpy as np
from build import Q
thr=json.load(open('results/replay.json'))['thr'];C=[]
for did in [d for d in r.D if r.D[d]['split']=='test']:
    for k in range(20):
        a=(did,k,{},thr,['main_17']);o=r.one(a);l,p=o['r']['LookBack/main_17'],o['r']['Paragraph/main_17']
        if o['nt']==2 and l[0]==1 and p[0]==.5 and l[1]==0 and 4<=o['nc']<=6:C.append((did,k))
print(len(C));out=[]
for did,k in C[:12]:
    d=r.D[did];P=r.BASE;rng,ed,T,X,Y=r.truth(did,k,P);n=len(d['par']);TX=list(zip(*d['texts']));ev=[[float(ed[v-1]) for v in range(1,11) if TX[i][v]!=TX[i][v-1]] for i in range(n)]
    q=list(rng.choice(list('tgpwcnqy'),3,replace=False));ver=np.searchsorted(ed,T,side='right');hit=np.full(len(T),-1)
    for v in np.unique(ver):
        m=ver==v;R,S,_,_=r.geo(did)[v];z=r.dist(X[m],Y[m],R);j=z.argmin(1);hit[m]=np.where(z.min(1)<=1,S[j],-1)
    G=[[] for _ in range(n)]
    for i in range(n):
        t=T[hit==i]
        if len(t):
            c=np.split(t,np.where(np.diff(t)>.3)[0]+1);G[i]=[[float(x[0]),float(x[-1])] for x in c]
    M=r.M[did];sc={i:max(r.Sc['main_17'][f'{did}|{i}|{z}'] for z in q) for i in M['cand']}
    out.append(dict(doc=did,k=k,q=q,qt=[Q[d['domain']][z][2] for z in q],par=d['par'],start=d['texts'][0],end=d['texts'][-1],ev=ev,gaze=G,cand=M['cand'],score=sc,rel={i:[z for z in M['rel'][str(i)] if z in q] for i in M['cand']}))
json.dump(out,open('results/example.json','w'))
for e in out:print(e['doc'],e['k'],e['q'],[(i,e['start'][i],e['end'][i],round(e['score'][i],2),e['rel'][i],[round(x) for x in e['ev'][i]],[round(g[0]) for g in e['gaze'][i]]) for i in e['cand']])
