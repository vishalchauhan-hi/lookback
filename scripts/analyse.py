import json,numpy as np
from sklearn.metrics import f1_score,precision_recall_fscore_support as prf,average_precision_score as ap
P=[json.loads(l) for l in open('data/pairs.jsonl')];T=[p for p in P if p['split']=='test'];B=json.load(open('results/baselines.json'))['pairs'];y=np.array([p['label'] for p in T]);S={k:np.array([B[k][p['id']] for p in T]) for k in B}
for k in('main_17','main_29','main_43','noq_17'):r=json.load(open(f'results/pred_{k}.json'));S[k]=np.array([r['test'][p['id']] for p in T]);print(k,'sec',round(r['seconds']),'gb',round(r['peak_gb'],1),'dev',round(r['dev_f1'],3))
import os
if os.path.exists('results/qwen_sub.json'):
    q=json.load(open('results/qwen_sub.json'));J=[p for p in T if p['id'] in q];print('qwen subset',len(J),'macro-F1',round(f1_score([p['label'] for p in J],[q[p['id']][2] for p in J],average='macro'),3))
ev={}
for i,p in enumerate(T):
    if p['paired']:ev.setdefault(p['event'],[]).append(i)
ind=np.array([p['indirect'] for p in T]);out={}
for k,s in S.items():
    h=(s>.5).astype(int);a=prf(y,h,average=None,zero_division=0);pair=np.mean([all(h[j]==y[j] for j in e) for e in ev.values()])
    kinds={z:float((h==y)[[p['kind']==z for p in T]].mean()) for z in('value','rule','delete','restore','reword','format','filler')}
    out[k]=dict(f1=f1_score(y,h,average='macro'),p1=a[0][1],r1=a[1][1],p0=a[0][0],r0=a[1][0],ap=ap(y,s),pair=pair,indirect=float(h[ind].mean()),kinds=kinds)
    print(k,{a:round(float(b),3) for a,b in out[k].items() if a!='kinds'},{a:round(b,2) for a,b in kinds.items()})
print('events',len(ev),'indirect',ind.sum());json.dump(out,open('results/rq1.json','w'),default=float)
