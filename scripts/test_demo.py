"""Tests of the simulation page in Chrome: bad gaze files, own files, score labels.
python scripts/test_demo.py [chrome path]"""

import html
import json
import pathlib
import re
import subprocess
import sys
import tempfile

C = sys.argv[1] if len(sys.argv) > 1 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
JS = r"""<script>{const o=[],t=(n,c)=>o.push([n,!!c]),txt=()=>$('lists').textContent,msg=()=>$('msg').textContent;
LB.set({doc:0,seed:5,now:90,qs:['t','p','q']});t('stored scores after the last edit',txt().includes('DeBERTa score')&&!txt().includes('rule score'));t('truth in simulated reading',txt().includes('Truth:'));
let i=0;while(i<90){LB.set({now:i});if(ss.ver(i)<10&&txt().includes('score'))break;i++}t('rule scores before the last edit',txt().includes('Provisional rule score')&&!txt().includes('DeBERTa'));
LB.set({now:90});const before=JSON.stringify([LB.state,txt()]);
const bad={'letters':'seconds,x,y\nA,B,C','header only':'seconds,x,y','empty':'','no columns':'a,b\n1,2','empty cells':'seconds,x,y\n1,,\n2,,','letters as nanoseconds':'timestamp [ns],x,y\nabc,1,2','outside the time':'seconds,x,y\n500,10,10','all off the page':'timestamp [ns],gaze detected on surface,gaze position on surface x [normalized],gaze position on surface y [normalized]\n1000,False,.5,.5'};
for(const k in bad){let ok=false;try{ok=readGaze(bad[k])===false}catch(e){}t('refused: '+k,ok&&msg().includes('not loaded')&&JSON.stringify([LB.state,txt()])===before)}
let f='seconds,x,y\n';for(let k=0;k<2250;k++)f+=(k/50)+',100,12\n';f+='x,y,z\n99,1,1\n';t('valid file read',readGaze(f)===true);t('skipped rows reported',msg().includes('2 rows skipped'));t('coverage reported',msg().includes('covers 50%'));
t('no truth for a file',!txt().includes('Truth:'));t('missing gaze is unknown',txt().includes('recorded visit: unknown')||ss.ed[9]<45);const z=JSON.stringify(Zn);$('err').value=3;$('err').oninput();t('slider off and samples unchanged',$('err').disabled&&JSON.stringify(Zn)===z&&Zn===Zt);
let g='timestamp [ns],gaze detected on surface,gaze position on surface x [normalized],gaze position on surface y [normalized]\n';for(let k=0;k<4000;k++)g+=(1700000000000000000n+BigInt(k)*5000000n)+','+(k%2?'True':'False')+',0.5,0.5\n';t('surface export read',readGaze(g)&&msg().includes('2000 samples')&&Math.abs(Zt[0][1]-310)<1e-6&&Math.abs(Zt[0][2]-149)<1e-6);
$('new').click();t('new session is simulated again',!LB.state.own&&!$('err').disabled);
const p=document.createElement('pre');p.id='cmp';p.textContent=JSON.stringify(o);document.body.append(p)}</script></body>"""
with tempfile.TemporaryDirectory() as d:
    f = pathlib.Path(d) / "p.html"
    f.write_text(open("demo/index.html").read().replace("</body>", JS))
    dom = subprocess.run(
        [
            C,
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={d}/c",
            "--virtual-time-budget=20000",
            "--dump-dom",
            f.as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
m = re.search(r'<pre id="cmp">(.*?)</pre>', dom, re.S)
if not m:
    sys.exit("the test page stopped with an error")
R = json.loads(html.unescape(m[1]))
for n, k in R:
    print("ok  " if k else "FAIL", n)
print(sum(k for _, k in R), "of", len(R), "passed")
sys.exit(any(not k for _, k in R))
