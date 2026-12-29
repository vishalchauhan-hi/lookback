import json,random,numpy as np
from sklearn.metrics import f1_score,average_precision_score as ap
import os
P=[json.loads(l) for l in open('data/external.jsonl')];S={**json.load(open('results/ext_scores.json')),**json.load(open('results/ext_base.json'))}
if os.path.exists('results/ext_qwen.json'):S['qwen']={k:float(v[2]) for k,v in json.load(open('results/ext_qwen.json')).items()}
y=np.array([p['label'] for p in P]);src=np.array([p['source'] for p in P]);out={}
from external_labels import UNASKED
un=np.array([p['slot'] in UNASKED.get(p['event'],'') for p in P]);same=np.array([p['label']==0 for p in P])
rng=np.random.default_rng(1);idx=[np.concatenate([np.where(src==s)[0] for s in rng.integers(0,25,25)]) for _ in range(2000)]
for k,s in S.items():
    v=np.array([s[p['id']] for p in P]);h=(v>.5).astype(int);b=[f1_score(y[i],h[i],average='macro') for i in idx]
    out[k]=dict(f1=f1_score(y,h,average='macro'),lo=np.quantile(b,.025),hi=np.quantile(b,.975),prec=float(y[h==1].mean()) if h.any() else 0,rec=float(h[y==1].mean()),ap=ap(y,v),unasked=[int(h[un].sum()),int(un.sum())]);print(k,{a:(round(float(b),3) if a!='unasked' else b) for a,b in out[k].items()})
json.dump(out,open('results/rq1_ext.json','w'),default=float)
