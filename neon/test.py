"""Tests of the experiment page in Chrome. python neon/test.py [chrome path]"""

import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading

C = sys.argv[1] if len(sys.argv) > 1 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
H = pathlib.Path(__file__).parent
JS = r"""<script>(async()=>{const o=[],t=(n,c,x)=>o.push([n,!!c,x??'']),bad=f=>{try{f();return ''}catch(e){return e.message}};try{
for(let r=1;r<=3;r++){const T=TASKS[r-1],s=k=>T.map(t=>t[k]).sort().join('');t(`run ${r}: every row asked once and edited once`,s(2)==='012345'&&s(3)==='012345');t(`run ${r}: three edits change the answer`,T.filter(t=>t[2]===t[3]).length===3);
 t(`run ${r}: one correct choice each, old answer among the choices`,T.every(t=>{const hit=(x)=>t[6].filter(v=>x.toLowerCase().includes(v.toLowerCase())).length;return hit(sentences(t,1)[t[2]])===1&&hit(t[1][t[2]])===1}));
 t(`run ${r}: every edit rewrites its sentence`,T.every(t=>t[4]!==t[1][t[3]]))}
const all=TASKS.flat();t('18 different orders, 108 different sentences',new Set(all.map(t=>t[0])).size===18&&new Set(all.flatMap(t=>t[1])).size===108);const pos=[0,0,0];all.forEach(t=>pos[correct(t)-1]++);t('place of the right choice is spread',Math.max(...pos)<=8,pos.join('/'));
{const c=document.createElement('canvas').getContext('2d');c.font='28px Arial';const w=Math.max(...all.flatMap(t=>[...t[1],t[4]]).map(s=>c.measureText(s).width));t('sentences fit the row',w<880,Math.round(w))}
for(let r=1;r<=3;r++){const S=synthetic(r),R=measure(S.log,S.data),q=R.quality;t(`made-up run ${r}: known shift found`,Math.abs(q.shift_x+28)<3&&Math.abs(q.shift_y-34)<3,q.shift_x.toFixed(1)+' '+q.shift_y.toFixed(1));t(`made-up run ${r}: error small after the correction`,q.after.vertical<4&&q.after_uncorrected.vertical>28&&q.passed);t(`made-up run ${r}: coverage near 97%`,Math.abs(R.coverage-97)<1.5,R.coverage.toFixed(1));
 const n=R.trace[0].original.r.reduce((a,b)=>a+b,0);t(`made-up run ${r}: times add up`,Math.abs(n-8000*R.trace[0].original.coverage)<30)}
{const S=synthetic(1),E=S.log.events,i=E.findIndex(e=>e.type==='original'),a=E[i].onset_ms,b=E[i+1].onset_ms,c=E[i+2].onset_ms;for(const s of S.data.samples){if(s[0]<a||s[0]>=c)continue;const u=s[0]<b?s[0]-a:s[0]-b,row=s[0]<b?(u>=1000&&u<4000?0:3):(u>=2000&&u<2150?0:3);s[1]=500+28;s[2]=rowY(row)-34}
 let T=measure(S.log,S.data).tasks[0];t('planted 3000 ms before the edit',Math.abs(T.edited_dwell_before_ms-3000)<=10,T.edited_dwell_before_ms);t('planted 150 ms after is no visit',Math.abs(T.edited_dwell_after_ms-150)<=10&&T.visited_after_edit===0&&T.revisit===0,T.edited_dwell_after_ms);t('first look after the edit',Math.abs(T.first_look_after_edit_ms-2000)<=10,T.first_look_after_edit_ms);
 for(const s of S.data.samples)if(s[0]>=b&&s[0]<b+2500)s[1]=s[2]=null;T=measure(S.log,S.data).tasks[0];t('missing gaze gives unknown, not "no"',T.status==='gaze missing'&&T.revisit==='unknown')}
const F=syntheticFiles(2),L=readLog(JSON.stringify(F.log)),A=readAnchors(F.events),R0=measure(F.log,synthetic(2).data),R1=measure(L,readGaze(F.gaze,L,A));t('import gives the same result as the source',JSON.stringify(R0.tasks.map(t=>t.revisit))===JSON.stringify(R1.tasks.map(t=>t.revisit))&&R1.tasks.every((x,i)=>Math.abs(x.edited_dwell_after_ms-R0.tasks[i].edited_dwell_after_ms)<=15));
const up=F.gaze.split('\n').map((l,i)=>{const c=l.split(',');if(i&&c[3])c[3]=1-c[3];return c.join(',')}).join('\n'),R2=measure(L,readGaze(up,L,A));t('turned vertical axis is recognised',R2.quality.vertical_axis_turned&&R2.quality.passed&&R2.tasks.every((x,i)=>Math.abs(x.edited_dwell_after_ms-R1.tasks[i].edited_dwell_after_ms)<=15));
{const S=synthetic(1),up=S.data.samples.map(([a,x,y])=>[a,x,y===null?null:y-90]),R=measure(S.log,{...S.data,samples:up}),R0=measure(S.log,S.data);t('gaze above the page before the correction still counts',R.tasks.every((x,i)=>x.edited_dwell_before_ms===R0.tasks[i].edited_dwell_before_ms&&x.status===R0.tasks[i].status)&&Math.abs(R.coverage-R0.coverage)<.5);
 const out=measure(S.log,{...S.data,samples:S.data.samples.map(([a,x,y])=>[a,x!==null&&a>2e4&&a<3e4?x+1500:x,y])});t('gaze beside the page after the correction is no coverage',out.coverage<R0.coverage-2)}
const thin=F.gaze.split('\n').filter((l,i)=>!i||i%7===0).join('\n');t('30 Hz file works',Math.abs(measure(L,readGaze(thin,L,A)).coverage-97)<4);
const G2=F.gaze.replace('gaze position on surface y [normalized]','gaze position on surface y [normalized],fixation id,blink id').replace(/\n(.+)/g,'\n$1,3,');t('Marker Mapper file with blink column works',measure(L,readGaze(G2,L,A)).quality.passed);
const off=measure(L,{...synthetic(2).data,samples:synthetic(2).data.samples.map(([a,x,y])=>[a,x,y===null?null:y+(a>9e4?60:0)])});t('gaze that slips by 60 units fails the check',!off.quality.passed&&off.tasks.every(t=>t.revisit==='unknown'));
for(const[n,f]of Object.entries({'log of another program':()=>readLog('{"format":"x"}'),'broken log':()=>readLog('{'),'cut log':()=>readLog(JSON.stringify({...F.log,events:F.log.events.slice(0,20)})),'missing END':()=>readAnchors('name,timestamp [ns]\nLB_START,1767000000000000000'),'START twice':()=>readAnchors(F.events+F.events),'rounded times':()=>readAnchors('name,timestamp [ns]\nLB_START,1.767E+18\nLB_END,1.767E+18'),'wrong run length':()=>readGaze(F.gaze,L,[A[0],A[1]-3000000000n]),'scene camera file':()=>readGaze('timestamp [ns],gaze x [px],gaze y [px]\n1767000000000000000,1,2',L,A),'empty gaze file':()=>readGaze('',L,A)})){const m=bad(f);t('refused: '+n,m&&!/undefined|null|not a function/.test(m),m)}
const rowsN=logRows(F.log);t('CSV log holds both versions of every sentence',rowsN.filter(r=>r.sentence).length===72&&rowsN.every(r=>r.synthetic===true));t('made-up results are marked',figTask(R1,1).includes('SYNTHETIC')&&figRun(R1).includes('SYNTHETIC')&&pre(L)==='SYNTHETIC_');
document.querySelector('[data-p=demo]').click();await view.demoResult;t('demonstration shows results',$('demoResult').querySelectorAll('.scroll tr').length===7&&$('demoResult').textContent.includes('Made-up'));t('demonstration stays out of recorded runs',runs.length===0);
t('PNG figure',(await png(figRun(R1))).size>20000);const cv=document.createElement('canvas');cv.width=1280;cv.height=860;(await replayFrames(R1,[1])).draw(cv,3000);t('replay frame can be saved',cv.toDataURL().length>10000);
let saved=[];save=(n,b)=>saved.push([n,b]);$('swidth').value=34;$('run').value='1';const press=setInterval(()=>{if(live&&live.P[live.i]&&live.P[live.i].type==='answer')dispatchEvent(new KeyboardEvent('keydown',{key:'1'}))},5);await start(1);await new Promise(r=>{const w=setInterval(()=>{if(!live){clearInterval(w);r()}},20)});clearInterval(press);await new Promise(r=>setTimeout(r,900));
t('live run finished, both logs saved',last&&saved.length===2&&saved[0][0].endsWith('.json')&&saved[1][0].endsWith('.csv'),saved.map(s=>s[0]).join(' ')+$('msg').textContent);const LL=bad(()=>readLog(saved[0][1]));t('saved log can be read again',!LL,LL);t('six answers',last.answers.length===6);t('log keeps clock, size and test speed',last.events[0].unix_ms>1.7e12&&last.stage_px[0]>900&&last.test_speed===40);t('page asks to stop the recording',!$('done').hidden&&$('done').textContent.includes('Stop the Neon recording'));t('next run is offered',$('run').value==='2');t('run kept in the browser',stored().length>0);
}catch(e){o.push(['the test page stopped: '+e.stack,false,''])}await fetch('/r',{method:'POST',body:JSON.stringify(o)})})()</script></body>"""


class S(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a):
        pass

    def do_GET(s):
        s.send_response(200)
        s.send_header("Content-Type", "text/html; charset=utf-8")
        s.end_headers()
        s.wfile.write(PAGE if s.path == "/" else b"")

    def do_POST(s):
        out.append(json.loads(s.rfile.read(int(s.headers["Content-Length"]))))
        s.send_response(200)
        s.end_headers()
        done.set()


out = []
done = threading.Event()
PAGE = (
    (H / "LookBack_Neon_Experiment.html")
    .read_text()
    .replace("default-src 'none'", "default-src 'none'; connect-src 'self'")
    .replace("</body>", JS)
    .encode()
)
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), S)
threading.Thread(target=srv.serve_forever, daemon=True).start()
d = tempfile.mkdtemp()
p = subprocess.Popen(
    [
        C,
        "--headless=new",
        "--disable-gpu",
        "--window-size=1400,900",
        "--no-first-run",
        f"--user-data-dir={d}",
        f"http://127.0.0.1:{srv.server_port}/#speed=40",
    ],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
done.wait(90)
p.terminate()
p.wait()
if not out:
    sys.exit("the test page did not finish")
R = out[0]
for n, k, x in R:
    print("ok  " if k else "FAIL", n, f"({x})" if x != "" else "")
print(sum(k for _, k, _ in R), "of", len(R), "passed")
sys.exit(any(not k for _, k, _ in R))
