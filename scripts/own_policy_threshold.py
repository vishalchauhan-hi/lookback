"""Check: does the comparison change if every policy gets its own ranking threshold, chosen on the development documents?"""
import json,multiprocessing as mp,numpy as np
from replay import run
N=['main_17','main_29','main_43'];C=(.05,.1,.2,.3,.5,.7);Z=('LookBack','Paragraph','Position','Task only')
if __name__=='__main__':
    with mp.Pool() as pool:
        dv={c:run(pool,'dev',30,{},{s:c for s in N},N)['policies'] for c in C}
        best={z:{s:max(C,key=lambda c:(round(dv[c][f'{z}/{s}']['recall'],4),c)) for s in N} for z in Z}
        te={c:run(pool,'test',100,{},{s:c for s in N},N)['policies'] for c in sorted({c for b in best.values() for c in b.values()})}
    o=dict(threshold=best,recall={z:float(np.mean([te[best[z][s]][f'{z}/{s}']['recall'] for s in N])) for z in Z})
    json.dump(o,open('results/own_policy_threshold.json','w'),indent=1);print(o)
