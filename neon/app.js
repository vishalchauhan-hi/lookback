'use strict';
const $=id=>document.getElementById(id),esc=t=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]);
const VERSION='lookback-neon/1',ink='#1f2933',grey='#66727d',blue='#1f5fae',orange='#c4501b',light='#e3e8ec';
// ---------- the test screen: 1200 x 720 units, six AprilTags of the family tag36h11 (IDs 0 to 5) ----------
const W=1200,H=720,TAGS=['001000011010000101000110101110101011','100100101101000110001111111010011011','011100001000100100000001010010111011','000110010011100101111001111000100111','010001000001010100111101001111010111','001101011100110101011011100011001111'];
const ROW0=160,PITCH=84,LEFT=140,RIGHT=1060,rowY=i=>ROW0+PITCH*i,QY=58;
const DOTS=[[220,160],[600,370],[980,580],[600,160],[220,580],[980,160],[220,370],[600,580]];
const MS={START:3000,dot:2000,question:3000,original:8000,revised:8000,answer:8000,check:2000,END:3000},VISIT=200;
const rect=(x,y,w,h,f,r=0,more='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${f}" rx="${r}" ${more}/>`;
const text=(x,y,t,z=26,f=ink,b=0,a='start')=>`<text x="${x}" y="${y}" font-family="Arial, Helvetica, sans-serif" font-size="${z}" font-weight="${b?700:400}" fill="${f}" text-anchor="${a}">${esc(t)}</text>`;
const mid=(y,t,z=30,f=ink,b=0)=>text(W/2,y,t,z,f,b,'middle');
const tag=(x,y,s)=>rect(x,y,80,80,'#000')+[...s].map((c,j)=>c==='1'?rect(x+10+j%6*10,y+10+(j/6|0)*10,10,10,'#fff'):'').join('');
const TAGSVG='<g shape-rendering="crispEdges">'+TAGS.map((s,k)=>tag(k%2?1100:20,[20,320,620][k>>1],s)).join('')+'</g>';
const stage=c=>`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${rect(0,0,W,H,'#fff')}${c}${TAGSVG}</svg>`;
const task=(run,n)=>run==='practice'?PRACTICE:TASKS[run-1][n-1];
const sentences=(t,revised)=>t[1].map((s,i)=>revised&&i===t[3]?t[4]:s);
const correct=t=>1+t[6].findIndex(v=>sentences(t,1)[t[2]].toLowerCase().includes(v.toLowerCase()));
const docBody=(t,revised)=>text(LEFT+20,QY+9,t[5],27,blue,1)+`<line x1="${LEFT+20}" x2="${RIGHT-20}" y1="98" y2="98" stroke="${light}" stroke-width="2"/>`+sentences(t,revised).map((s,i)=>text(LEFT+20,rowY(i)+9,s,28)).join('');
const V={
 card:(name,code)=>stage(rect(LEFT,110,RIGHT-LEFT,500,blue,10)+mid(330,name,110,'#fff',1)+mid(410,code,34,'#fff')+mid(500,name==='START'?'Next: look at each dot until it moves.':'Hold still until this disappears.',28,'#fff')),
 dot:i=>stage(`<circle cx="${DOTS[i][0]}" cy="${DOTS[i][1]}" r="20" fill="#cfdcec"/><circle cx="${DOTS[i][0]}" cy="${DOTS[i][1]}" r="9" fill="${blue}"/><circle cx="${DOTS[i][0]}" cy="${DOTS[i][1]}" r="2.5" fill="#fff"/>`),
 question:t=>stage(mid(300,'Question',24,grey)+mid(362,t[5],38,ink,1)+mid(430,'The work order appears next.',24,grey)),
 doc:(t,r)=>stage(docBody(t,r)+text(LEFT+20,668,'Work order: '+t[0],20,grey)),
 answer:t=>stage(mid(170,t[5],36,ink,1)+t[6].map((o,i)=>rect(380,235+i*95,440,70,'#fff',8,`stroke="${grey}" stroke-width="2"`)+text(410,280+i*95,i+1,28,blue,1)+text(470,280+i*95,o,28)).join('')+mid(580,'Press 1, 2 or 3.',24,grey)),
 saved:()=>stage(mid(360,'Answer saved.',30)),check:()=>stage(mid(360,'Look at the dots once more.',32))};
function plan(run){
 const P=[],add=(type,n,ms,svg)=>P.push({type,n,ms,svg}),pr=run==='practice';
 if(!pr){add('START',0,MS.START);DOTS.forEach((_,i)=>add('dot_before',i+1,MS.dot,V.dot(i)))}
 for(let n=1;n<=(pr?1:6);n++){const t=task(run,n);add('question',n,MS.question,V.question(t));add('original',n,MS.original,V.doc(t,0));add('revised',n,MS.revised,V.doc(t,1));add('answer',n,MS.answer,V.answer(t))}
 if(!pr){add('check',0,MS.check,V.check());DOTS.forEach((_,i)=>add('dot_after',i+1,MS.dot,V.dot(i)));add('END',0,MS.END)}
 return P}
const boxes=()=>[0,1,2,3,4,5].map(i=>({x:LEFT,y:rowY(i)-PITCH/2,w:RIGHT-LEFT,h:PITCH,text_x:LEFT+20,text_center_y:rowY(i)}));
function newLog(run,extra={}){return{format:VERSION,synthetic:false,run_code:'',run,stage_units:[W,H],row_pitch_units:PITCH,visit_ms:VISIT,...extra,
 tasks:run==='practice'?[]:TASKS[run-1].map((t,k)=>({task:k+1,title:t[0],question:t[5],choices:t[6],correct_choice:correct(t),asked_sentence:t[2]+1,edited_sentence:t[3]+1,edit_changes_answer:t[2]===t[3],original:sentences(t,0),revised:sentences(t,1),boxes:boxes()})),events:[],answers:[]}}
// ---------- running ----------
const SPEED=Math.max(1,+(location.hash.match(/speed=(\d+)/)||[])[1]||1);   // for automatic tests only; written into the log
let live=null,last=null;
const code=run=>`R${run}-`+Array.from(crypto.getRandomValues(new Uint8Array(4)),b=>'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'[b%32]).join('');
async function start(run){
 if(live)return;if(document.fullscreenEnabled&&!document.fullscreenElement){try{await document.documentElement.requestFullscreen()}catch(e){}await new Promise(r=>setTimeout(r,900))}
 if(innerWidth<960||innerHeight<575){leave();return say('The window is too small. It must be at least 960 x 575 pixels. Use full screen and set the browser zoom to 100%.')}
 const w=Math.min(innerWidth,innerHeight*W/H),log=newLog(run,{run_code:run==='practice'?'practice':code(run),created:new Date().toISOString(),viewport_px:[innerWidth,innerHeight],stage_px:[w,w*H/W],screen_px:[screen.width,screen.height],pixel_ratio:devicePixelRatio,viewing_distance_cm:+$('dist').value||null,screen_width_cm:+$('swidth').value||null,user_agent:navigator.userAgent});
 if(SPEED>1)log.test_speed=SPEED;
 live={log,P:plan(run),i:-1,t0:0,clock:0};$('home').hidden=true;$('live').hidden=false;$('live').innerHTML='';requestAnimationFrame(tick)}
function tick(t){
 const L=live;if(!L)return;const cur=L.P[L.i];
 if(cur&&t-L.clock<cur.ms/SPEED-4)return requestAnimationFrame(tick);
 if(cur)L.log.events[L.i].offset_ms=+(t-L.t0).toFixed(2);
 if(++L.i===L.P.length)return finish();
 if(!L.i)L.t0=t;const p=L.P[L.i];
 L.log.events.push({type:p.type,n:p.n,onset_ms:+(t-L.t0).toFixed(2),offset_ms:null,unix_ms:+(performance.timeOrigin+t).toFixed(2),late_ms:cur?+(t-L.clock-cur.ms/SPEED).toFixed(2):0});
 L.clock=t;$('live').innerHTML=p.svg||V.card(p.type,L.log.run_code);requestAnimationFrame(tick)}
addEventListener('keydown',e=>{
 if(!live||e.repeat)return;if(e.key==='Escape'||e.key==='q')return abort('You stopped the run.');
 const p=live.P[live.i];if(!p||p.type!=='answer'||!'123'.includes(e.key)||live.log.answers.some(a=>a.task===p.n))return;e.preventDefault();
 live.log.answers.push({task:p.n,choice:+e.key,response_ms:Math.round(performance.now()-live.clock)});$('live').innerHTML=V.saved()});
addEventListener('visibilitychange',()=>{if(live&&document.hidden)abort('The page was hidden.')});
addEventListener('resize',()=>{if(live&&live.i>=0&&Math.abs(innerWidth-live.log.viewport_px[0])>2)abort('The window size changed.')});
function leave(){live=null;$('live').hidden=true;$('live').innerHTML='';$('home').hidden=false;if(document.fullscreenElement)document.exitFullscreen().catch(()=>{})}
function abort(why){const pr=live.log.run==='practice';leave();say(why+(pr?'':' This run is not saved. Stop the Neon recording too, then start again with a new recording.'))}
const say=t=>{$('msg').textContent=t;$('msg').hidden=!t;if(t)$('msg').scrollIntoView({block:'center'})};
function finish(){
 const log=live.log;leave();say('');
 if(log.run==='practice'){const a=log.answers[0];$('practiceResult').textContent=a?(a.choice===correct(PRACTICE)?'Right. The meeting moved from Room 2 to Room 5 while you were reading.':'The latest version said Room 5. The room changed while you were reading.'):'No key was pressed in time. The answer was Room 5.';return}
 last=log;remember(log);show('done');$('doneCode').textContent=log.run_code;$('doneRun').textContent=log.run;$('doneAns').textContent=`${log.answers.length} of 6 questions answered.`;
 const late=Math.max(...log.events.map(e=>e.late_ms));$('doneTime').textContent=late>100/SPEED?`One screen came ${Math.round(late)} ms late. The true times are in the log.`:'';
 $('nextRun').hidden=log.run>=3;$('run').value=String(Math.min(3,log.run+1));saveLog(log)}
function remember(log){try{const a=JSON.parse(localStorage.getItem('lookback-neon')||'[]');a.push(log);localStorage.setItem('lookback-neon',JSON.stringify(a.slice(-30)))}catch(e){}stored()}
function stored(){let a=[];try{a=JSON.parse(localStorage.getItem('lookback-neon')||'[]')}catch(e){}$('stored').innerHTML='<option value="">choose</option>'+a.map((l,i)=>`<option value="${i}">${esc(l.run_code)}, ${esc((l.created||'').slice(0,16).replace('T',' '))}</option>`).reverse().join('');return a}
function save(name,body,type){const a=document.createElement('a');a.href=URL.createObjectURL(body instanceof Blob?body:new Blob([body],{type}));a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),20000)}
const cell=v=>/[",\n]/.test(v=v??'')?`"${String(v).replace(/"/g,'""')}"`:v,csv=R=>[Object.keys(R[0]),...R.map(r=>Object.values(r))].map(r=>r.map(cell).join(',')).join('\r\n');
const pre=log=>log.synthetic?'SYNTHETIC_':'';
function logRows(log){
 const R=[],base=(e,v)=>({synthetic:log.synthetic,run_code:log.run_code,run:log.run,event:e.type,number:e.n,onset_ms:e.onset_ms,offset_ms:e.offset_ms,onset_unix_ms:e.unix_ms,version:v,sentence:'',text:'',x:'',y:'',width:'',height:'',edited_in_this_task:'',holds_answer:'',choice:'',correct_choice:'',response_ms:''});
 for(const e of log.events){const v=e.type==='original'?1:e.type==='revised'?2:'',r=base(e,v);
  if(v){const t=log.tasks[e.n-1];(v===1?t.original:t.revised).forEach((s,i)=>{const b=t.boxes[i];R.push({...r,sentence:i+1,text:s,x:b.x,y:b.y,width:b.w,height:b.h,edited_in_this_task:+(i+1===t.edited_sentence),holds_answer:+(i+1===t.asked_sentence)})})}
  else if(e.type.startsWith('dot'))R.push({...r,x:DOTS[e.n-1][0],y:DOTS[e.n-1][1]});
  else if(e.type==='answer'){const a=log.answers.find(a=>a.task===e.n);R.push({...r,choice:a?a.choice:'',correct_choice:log.tasks[e.n-1].correct_choice,response_ms:a?a.response_ms:''})}
  else R.push(r)}
 return R}
function saveLog(log){save(`${pre(log)}LookBack_${log.run_code}.json`,JSON.stringify(log,null,1),'application/json');setTimeout(()=>save(`${pre(log)}LookBack_${log.run_code}.csv`,csv(logRows(log)),'text/csv'),700)}
// ---------- reading Neon files ----------
const need=(ok,m)=>{if(!ok)throw Error(m)};
function table(s,what){const L=s.replace(/^\uFEFF/,'').split(/\r?\n/).filter(x=>x.trim());need(L.length>1,what+' has no rows.');const cut=l=>(l.includes('"')?l.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map(x=>x.replace(/,$/,'').replace(/^"|"$/g,'').replace(/""/g,'"')):l.split(',')).map(x=>x.trim());return{head:cut(L[0]).map(h=>h.toLowerCase()),rows:L.slice(1).map(cut)}}
const ns=(s,what)=>{need(/^\d{18,20}$/.test((s||'').trim()),what+' must be a UTC time in nanoseconds (19 digits). A spreadsheet program may have rounded it; use the original file.');return BigInt(s.trim())};
function readLog(s){let l;try{l=JSON.parse(s)}catch(e){need(0,'The session log is not a valid JSON file.')}
 need(l.format===VERSION&&TASKS[l.run-1]&&Array.isArray(l.events)&&Array.isArray(l.answers),'This is not a log of this experiment.');const P=plan(l.run);
 need(l.events.length===P.length&&l.events.every((e,i)=>e.type===P[i].type&&e.n===P[i].n&&Number.isFinite(e.onset_ms)&&(!i||e.onset_ms>l.events[i-1].onset_ms)),'The log is not complete.');return l}
function readAnchors(s){const T=table(s,'The events file'),n=T.head.indexOf('name'),t=T.head.findIndex(h=>h.startsWith('timestamp'));need(n>=0&&t>=0,'The events file needs the columns "name" and "timestamp [ns]".');
 return['lb_start','lb_end'].map(k=>{const r=T.rows.filter(r=>(r[n]||'').toLowerCase()===k);need(r.length===1,`The events file must hold ${k.toUpperCase()} exactly once. Found: ${r.length}.`);return ns(r[0][t],k.toUpperCase())})}
function readGaze(s,log,[A,B]){
 const E=log.events,dur=E[E.length-1].onset_ms,span=Number(B-A)/1e6;need(span>0,'LB_END lies before LB_START.');need(Math.abs(span-dur)<500,`START and END are ${(span/1000).toFixed(2)} s apart in the recording but ${(dur/1000).toFixed(2)} s in the log. Check that both belong to the same run and that both events are on the first frame of each card.`);
 const T=table(s,'The gaze file'),c=n=>T.head.indexOf(n),ti=c('timestamp [ns]'),xi=c('gaze position on surface x [normalized]'),yi=c('gaze position on surface y [normalized]'),bi=c('blink id');
 need(Math.min(ti,xi,yi)>=0,'Choose the gaze file of the surface (gaze_positions_on_surface_... from Neon Player, or gaze.csv of the Marker Mapper). A file with scene camera pixels cannot be used.');
 const S=[];for(const r of T.rows){const t=Number(ns(r[ti],'The time in the gaze file')-A)/1e6*dur/span;if(t<-500||t>dur+MS.END)continue;const x=parseFloat(r[xi]),y=parseFloat(r[yi]),ok=Number.isFinite(x)&&Number.isFinite(y)&&Math.abs(x-.5)<=1.5&&Math.abs(y-.5)<=1.5&&(bi<0||!r[bi]||/^nan$/i.test(r[bi]));S.push([t,ok?x*W:null,ok?y*H:null])}
 S.sort((a,b)=>a[0]-b[0]);need(S.length>200,'The gaze file has almost no samples between START and END.');need(S.some(s=>s[1]>=0&&s[1]<=W&&s[2]>=0&&s[2]<=H&&s[1]!==null),'No gaze sample lies on the surface. Check the surface in Neon Player.');
 return{samples:S,sync:{browser_ms:dur,recording_ms:span,difference_ms:span-dur,phone_minus_laptop_clock_ms:Number(A)/1e6-E[0].unix_ms}}}
// ---------- measuring ----------
const med=v=>{if(!v.length)return NaN;const a=[...v].sort((x,y)=>x-y),k=a.length>>1;return a.length%2?a[k]:(a[k-1]+a[k])/2};
function measure(log,data,mode='shift'){
 const E=log.events,S0=data.samples,step=med(S0.slice(1).map((s,i)=>s[0]-S0[i][0])),cap=Math.min(60,Math.max(8,2.5*step));
 // every sample counts until the next one, at most "cap" ms, so gaps are never filled
 const G=S0.map((s,i)=>[s[0],s[1],s[2],i+1<S0.length?Math.min(cap,S0[i+1][0]-s[0]):0]),lo=t=>{let a=0,b=G.length;while(a<b){const m=a+b>>1;G[m][0]<t?a=m+1:b=m}return a},win=(a,b)=>G.slice(lo(a),lo(b)),end=i=>i+1<E.length?E[i+1].onset_ms:E[i].onset_ms+MS.END,time=v=>v.reduce((a,s)=>a+s[3],0);
 const dots=type=>E.map((e,i)=>[e,i]).filter(([e])=>e.type===type).map(([e,i])=>{const b=end(i),a=e.onset_ms+(b-e.onset_ms)*.4,v=win(a,b).filter(s=>s[1]!==null);return{n:e.n,target:DOTS[e.n-1],ok:time(v)>=.5*(b-a),x:med(v.map(s=>s[1])),y:med(v.map(s=>s[2]))}});
 const D0=dots('dot_before'),D1=dots('dot_after'),good=D=>D.filter(d=>d.ok);
 const fit=(D,flip)=>{const d=good(D),f=(k,g)=>{const u=d.map(g),v=d.map(q=>q.target[k]);if(mode==='none')return[0,1];if(mode==='shift')return[med(v.map((a,i)=>a-u[i])),1];const mu=u.reduce((a,b)=>a+b,0)/u.length,mv=v.reduce((a,b)=>a+b,0)/v.length,s=u.reduce((a,x,i)=>a+(x-mu)*(v[i]-mv),0)/u.reduce((a,x)=>a+(x-mu)**2,0);return[mv-s*mu,s]};return{flip,x:f(0,q=>q.x),y:f(1,q=>flip?H-q.y:q.y)}};
 const app=(C,x,y)=>[C.x[0]+C.x[1]*x,C.y[0]+C.y[1]*(C.flip?H-y:y)],raw=f=>({flip:f,x:[0,1],y:[0,1]});
 const err=(D,C)=>{const d=good(D).map(q=>{const[x,y]=app(C,q.x,q.y);return[Math.abs(x-q.target[0]),Math.abs(y-q.target[1]),Math.hypot(x-q.target[0],y-q.target[1])]});return{dots:d.length,horizontal:med(d.map(v=>v[0])),vertical:med(d.map(v=>v[1])),vertical_max:d.length?Math.max(...d.map(v=>v[1])):NaN,total:med(d.map(v=>v[2]))}};
 // Is the vertical axis turned over in the export? The dots tell: gaze must go down when the dot goes down.
 const g=good(D0),slope=g.length>2?g.reduce((a,d)=>a+(d.y-med(g.map(q=>q.y)))*(d.target[1]-370),0):1,flip=slope<0,C=g.length>=6?fit(D0,flip):raw(flip);
 const quality={correction:mode,vertical_axis_turned:flip,shift_x:C.x[0],shift_y:C.y[0],scale_x:C.x[1],scale_y:C.y[1],before_uncorrected:err(D0,raw(flip)),before:err(D0,C),after_uncorrected:err(D1,raw(flip)),after:err(D1,C)};
 quality.passed=quality.before.dots>=6&&quality.after.dots>=6&&quality.after.vertical<PITCH/2;
 quality.points={before:D0.map(d=>({...d,c:d.ok?app(C,d.x,d.y):null})),after:D1.map(d=>({...d,c:d.ok?app(C,d.x,d.y):null}))};
 const zone=(x,y)=>{const i=Math.round((y-ROW0)/PITCH);return x>=LEFT-20&&x<=RIGHT+20&&i>=0&&i<6?i:x>=LEFT-20&&x<=RIGHT+20&&y>=10&&y<118?6:7};
 const look=i=>{const a=E[i].onset_ms,b=end(i),r=Array(8).fill(0),edge=Array(8).fill(0),all=win(a,b),pts=[];let on=0,first=null,runZone=-1,runFrom=0;
  for(const[t,x,y,d]of all){const[cx,cy]=x===null?[-1,-1]:app(C,x,y);if(cx<0||cx>W||cy<0||cy>H){runZone=-1;continue}const z=zone(cx,cy);r[z]+=d;on+=d;if(t-a<100||b-t<100)edge[z]+=d;if(z!==runZone){runZone=z;runFrom=t}pts.push([t-a,cx,cy,z,d,runFrom-a])}return{r,edge,coverage:Math.min(1,on/(b-a)),pts,length:b-a}};
 const T=[],trace=[];E.forEach((e,i)=>{if(e.type!=='original')return;const t=log.tasks[e.n-1],o=look(i),r=look(i+1),q=t.asked_sentence-1,c=t.edited_sentence-1,a=log.answers.find(a=>a.task===e.n);
  const edge=[o,r].some(w=>w.r[c]>=VISIT&&w.r[c]-w.edge[c]<VISIT),status=!quality.passed?'alignment check failed':Math.min(o.coverage,r.coverage)<.8?'gaze missing':edge?'visit depends on the first or last 0.1 s':'usable',ok=status==='usable',f=r.pts.find(p=>p[3]===c&&p[0]-p[5]>=60);
  trace.push({task:e.n,original:o,revised:r});
  T.push({task:e.n,title:t.title,asked_sentence:q+1,edited_sentence:c+1,edit_changes_answer:t.edit_changes_answer?1:0,status,coverage_original_pct:+(100*o.coverage).toFixed(1),coverage_revised_pct:+(100*r.coverage).toFixed(1),edited_dwell_before_ms:Math.round(o.r[c]),edited_dwell_after_ms:Math.round(r.r[c]),asked_dwell_before_ms:Math.round(o.r[q]),asked_dwell_after_ms:Math.round(r.r[q]),
   visited_before:ok?+(o.r[c]>=VISIT):'unknown',visited_after_edit:ok?+(r.r[c]>=VISIT):'unknown',revisit:ok?+(o.r[c]>=VISIT&&r.r[c]>=VISIT):'unknown',first_look_after_edit_ms:f?Math.round(f[5]):'',choice:a?a.choice:'',correct_choice:t.correct_choice,correct:a?+(a.choice===t.correct_choice):0,response_ms:a?a.response_ms:'',
   ...Object.fromEntries([1,2,3,4,5,6].flatMap(k=>[[`sentence_${k}_before_ms`,Math.round(o.r[k-1])],[`sentence_${k}_after_ms`,Math.round(r.r[k-1])]])),question_before_ms:Math.round(o.r[6]),question_after_ms:Math.round(r.r[6]),elsewhere_before_ms:Math.round(o.r[7]),elsewhere_after_ms:Math.round(r.r[7])})});
 // Exploratory: the vertical shift that the recentering baseline of the paper would estimate from reading alone, against the shift from the dots
 const ys=E.flatMap((e,i)=>e.type==='original'||e.type==='revised'?win(e.onset_ms,end(i)).filter(s=>s[1]!==null).map(s=>flip?H-s[2]:s[2]):[]).sort((a,b)=>a-b),centre=(QY+rowY(5))/2,qt=p=>ys[Math.min(ys.length-1,Math.floor(p*ys.length))];
 const recentering=ys.length?{from_dots:g.length>=6?med(g.map(d=>d.target[1]-(flip?H-d.y:d.y))):NaN,full_range:centre-(ys[0]+ys[ys.length-1])/2,range_5_95:centre-(qt(.05)+qt(.95))/2}:null;
 const read=T.length?T.reduce((a,t)=>a+t.coverage_original_pct+t.coverage_revised_pct,0)/T.length/2:NaN,wpx=log.stage_px&&log.viewport_px?log.stage_px[0]:null,cm=log.screen_width_cm&&wpx?log.screen_width_cm*wpx/log.screen_px[0]/W:null,deg=u=>cm&&log.viewing_distance_cm?Math.atan(u*cm/log.viewing_distance_cm)*180/Math.PI:null;
 return{log,data,mode,quality,tasks:T,trace,recentering,deg,sample_ms:step,coverage:read,sync:data.sync}}
const summaryRows=R=>R.tasks.map(t=>({synthetic:R.log.synthetic,run_code:R.log.run_code,run:R.log.run,correction:R.mode,check_after_vertical_units:+R.quality.after.vertical.toFixed(1),check_after_vertical_rows:+(R.quality.after.vertical/PITCH).toFixed(3),...t}));
function summaryJson(R){const q={...R.quality};delete q.points;const conv=e=>({...e,vertical_rows:e.vertical/PITCH,vertical_deg:R.deg(e.vertical),total_deg:R.deg(e.total)});for(const k of['before_uncorrected','before','after_uncorrected','after'])q[k]=conv(q[k]);const u=R.tasks.filter(t=>t.status==='usable');
 return{format:VERSION+'-summary',synthetic:R.log.synthetic,run_code:R.log.run_code,run:R.log.run,alignment:q,synchronisation:R.sync,sampling_interval_ms:R.sample_ms,mean_coverage_pct:R.coverage,usable_tasks:u.length,visited_before:u.filter(t=>t.visited_before).length,visited_after_edit:u.filter(t=>t.visited_after_edit).length,revisits:u.filter(t=>t.revisit).length,correct_answers:R.tasks.reduce((a,t)=>a+t.correct,0),recentering_shift_units:R.recentering,row_pitch_units:PITCH,tasks:R.tasks}}
// ---------- figures ----------
const svgWrap=(w,h,c)=>`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${rect(0,0,w,h,'#fff')}${c}</svg>`,sec=ms=>(ms/1000).toFixed(1)+' s';
const source=R=>R.log.synthetic?'SYNTHETIC GAZE, NOT A RECORDING':`Recorded gaze of one wearer, run ${R.log.run_code}`;
function figTask(R,n){
 const t=R.log.tasks[n-1],m=R.tasks[n-1],tr=R.trace[n-1],pw=940,h=690;let s='';
 [['a','Original version',tr.original,t.original],['b','After the edit',tr.revised,t.revised]].forEach(([l,name,w,S],k)=>{const X=20+k*(pw+30),fx=x=>X+(x-LEFT),fy=y=>y+20;
  s+=text(X,34,l,28,ink,1)+text(X+30,34,name,28,ink)+text(X+pw-14,34,'time on row',19,grey,0,'end')+rect(X,50,pw-6,592,'none',4,`stroke="#9aa5ae" stroke-width="1.5"`);
  s+=text(fx(LEFT+20),fy(QY)+20,t.question,25,blue,1);S.forEach((v,i)=>{const e=i===t.edited_sentence-1;s+=text(fx(LEFT+20),fy(rowY(i))+9,v,26,ink,e&&k)+text(X+pw-20,fy(rowY(i))+8,sec(w.r[i]),22,e?orange:grey,e,'end');if(e)s+=text(fx(LEFT+20),fy(rowY(i))+33,k?'edited sentence':'will be edited',17,orange)});
  s+=`<g fill="${orange}" fill-opacity=".22">`+w.pts.filter((p,i)=>i%2===0&&p[1]>LEFT-15&&p[1]<RIGHT-20&&p[2]>35&&p[2]<618).map(p=>`<circle cx="${fx(p[1]).toFixed(1)}" cy="${fy(p[2]).toFixed(1)}" r="5"/>`).join('')+'</g>'});
 s+=text(20,h-14,source(R)+`. Dots: gaze samples, ${R.mode==='none'?'not corrected':'corrected with the first dot check'}. Task ${n}, 8 s per version.${m.status==='usable'?'':' Not usable: '+m.status+'.'}`,19,R.log.synthetic?'#b00020':grey,R.log.synthetic);
 return svgWrap(1940,h,s)}
function figRun(R){
 const x0=70,y0=70,sc=.62,P=R.quality.points;let s=text(20,34,'a',28,ink,1)+text(50,34,'Dot check',28);
 const fx=x=>x0+(x-140)*sc,fy=y=>y0+(y-100)*sc;s+=rect(x0,y0,920*sc,540*sc,'none',4,'stroke="#9aa5ae" stroke-width="1.5"');
 for(const d of P.before){const[x,y]=d.target;s+=`<path d="M${fx(x)-9} ${fy(y)}h18M${fx(x)} ${fy(y)-9}v18" stroke="${ink}" stroke-width="2"/>`}
 for(const[k,f]of[['before','none'],['after',orange]])for(const d of P[k])if(d.c)s+=`<circle cx="${fx(d.c[0]).toFixed(1)}" cy="${fy(d.c[1]).toFixed(1)}" r="7" fill="${f}" stroke="${orange}" stroke-width="2.5"/>`;
 const ly=y0+540*sc+32;s+=text(x0,ly,'+ dot',19)+`<circle cx="${x0+85}" cy="${ly-6}" r="7" fill="none" stroke="${orange}" stroke-width="2.5"/>`+text(x0+100,ly,'gaze, first check',19)+`<circle cx="${x0+270}" cy="${ly-6}" r="7" fill="${orange}"/>`+text(x0+285,ly,'gaze, second check',19);
 const X=760,w=640,b=y0+540*sc,top=Math.max(2000,...R.tasks.map(t=>Math.max(t.edited_dwell_before_ms,t.edited_dwell_after_ms))),tick=top>4000?2000:1000,max=Math.ceil(top/tick)*tick,Y=v=>b-v/max*(540*sc-10);
 s+=text(X-50,34,'b',28,ink,1)+text(X-20,34,'Time on the edited sentence',28);for(let v=0;v<=max;v+=tick)s+=`<line x1="${X}" x2="${X+w}" y1="${Y(v)}" y2="${Y(v)}" stroke="${light}" stroke-width="1.5"/>`+text(X-10,Y(v)+6,v/1000+' s',18,grey,0,'end');
 s+=`<line x1="${X}" x2="${X+w}" y1="${Y(VISIT)}" y2="${Y(VISIT)}" stroke="${ink}" stroke-width="1.5" stroke-dasharray="6 5"/>`;
 R.tasks.forEach((t,i)=>{const c=X+w*(i+.5)/6,ok=t.status==='usable',o=ok?1:.3;s+=`<g opacity="${o}">`+rect(c-32,Y(t.edited_dwell_before_ms),28,b-Y(t.edited_dwell_before_ms),'#9fb3c4')+rect(c+4,Y(t.edited_dwell_after_ms),28,b-Y(t.edited_dwell_after_ms),orange)+'</g>'+text(c,b+26,'Task '+t.task,19,ink,0,'middle')+(ok?'':text(c,b+46,'not usable',16,grey,0,'middle'))});
 s+=rect(X,b+58,18,18,'#9fb3c4')+text(X+26,b+74,'original version',19)+rect(X+190,b+58,18,18,orange)+text(X+216,b+74,'after the edit',19)+`<line x1="${X+375}" x2="${X+415}" y1="${b+67}" y2="${b+67}" stroke="${ink}" stroke-width="1.5" stroke-dasharray="6 5"/>`+text(X+424,b+74,'0.2 s, a visit',19);
 s+=text(20,b+112,source(R)+'.',19,R.log.synthetic?'#b00020':grey,R.log.synthetic);return svgWrap(1430,b+130,s)}
const image=svg=>new Promise((ok,no)=>{const i=new Image;i.onload=()=>ok(i);i.onerror=()=>no(Error('The picture could not be drawn.'));i.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg)});
async function png(svg,scale=2){const i=await image(svg),c=document.createElement('canvas');c.width=i.width*scale;c.height=i.height*scale;const g=c.getContext('2d');g.fillStyle='#fff';g.fillRect(0,0,c.width,c.height);g.drawImage(i,0,0,c.width,c.height);return new Promise(r=>c.toBlob(r,'image/png'))}
// ---------- replay ----------
async function replayFrames(R,list){
 const pics={};for(const n of list){const t=task(R.log.run,n);pics[n]={question:await image(V.question(t)),original:await image(V.doc(t,0)),revised:await image(V.doc(t,1))}}
 const parts=list.flatMap(n=>{const m=R.trace[n-1];return[{n,k:'question',ms:1500,w:null},{n,k:'original',ms:m.original.length,w:m.original},{n,k:'revised',ms:m.revised.length,w:m.revised}]}),total=parts.reduce((a,p)=>a+p.ms,0);
 return{total,draw(cv,t){const g=cv.getContext('2d');let p=parts[0],u=Math.min(t,total-1);for(p of parts){if(u<p.ms)break;u-=p.ms}
  g.fillStyle='#fff';g.fillRect(0,0,1280,860);g.drawImage(pics[p.n][p.k],0,0,1280,768);g.strokeStyle='#9aa5ae';g.strokeRect(.5,.5,1279,767);const f=1280/W;let v=0;
  if(p.w){const c=R.log.tasks[p.n-1].edited_sentence-1;for(const q of p.w.pts)if(q[0]<=u&&q[3]===c)v+=q[4];const near=p.w.pts.filter(q=>q[0]<=u&&q[0]>u-250);g.strokeStyle='rgba(196,80,27,.45)';g.lineWidth=4;g.lineJoin='round';g.beginPath();const line=[];for(const q of near){const k=Math.floor(q[0]/50),l=line[line.length-1];if(l&&l.k===k){l.x+=q[1];l.y+=q[2];l.n++}else line.push({k,x:q[1],y:q[2],n:1})}line.forEach((l,i)=>{const x=l.x/l.n*f,y=l.y/l.n*f;i&&l.k-line[i-1].k===1?g.lineTo(x,y):g.moveTo(x,y)});g.stroke();const q=near[near.length-1];if(q&&u-q[0]<60){g.beginPath();g.arc(q[1]*f,q[2]*f,15,0,7);g.fillStyle='rgba(196,80,27,.35)';g.fill();g.lineWidth=3;g.strokeStyle=orange;g.stroke()}}
  g.fillStyle=ink;g.font='bold 24px Arial';g.fillText(`Task ${p.n}: ${p.k==='question'?'question':p.k==='original'?'original version':'after the edit'}`,16,802);g.font='22px Arial';if(p.w)g.fillText(`Time on the edited sentence: ${(v/1000).toFixed(1)} s`,470,802);
  g.fillStyle=R.log.synthetic?'#b00020':grey;g.font=(R.log.synthetic?'bold ':'')+'20px Arial';g.fillText(source(R)+(R.log.synthetic?'':'. Redrawn from the log and the gaze file.'),16,838);g.fillStyle=light;g.fillRect(0,853,1280,7);g.fillStyle=blue;g.fillRect(0,853,1280*t/total,7)}}}
async function film(R,list,cv,tell){
 need(window.MediaRecorder&&cv.captureStream,'This browser cannot save a video. Use Chrome.');const type=['video/mp4;codecs=avc1.640028','video/mp4;codecs=avc1.42E01F','video/mp4','video/webm;codecs=vp9','video/webm'].find(m=>MediaRecorder.isTypeSupported(m)),F=await replayFrames(R,list);F.draw(cv,0);
 const st=cv.captureStream(30),rec=new MediaRecorder(st,{mimeType:type,videoBitsPerSecond:6e6}),B=[];rec.ondataavailable=e=>e.data.size&&B.push(e.data);
 await new Promise((ok,no)=>{rec.onstop=ok;rec.onerror=()=>no(Error('The video could not be saved.'));rec.start(1000);const t0=performance.now();(function f(){const t=Math.min(F.total,performance.now()-t0);F.draw(cv,t);tell(`Saving the video in real time, ${Math.ceil((F.total-t)/1000)} s left. Keep this tab in front.`);if(document.hidden){rec.onstop=null;rec.stop();return no(Error('The tab was hidden, so the video was stopped. Please try again.'))}t<F.total?requestAnimationFrame(f):setTimeout(()=>rec.stop(),200)})()}).finally(()=>st.getTracks().forEach(t=>t.stop()));
 return{blob:new Blob(B,{type}),ext:type.includes('mp4')?'mp4':'webm'}}
// ---------- made-up gaze ----------
function rng(a){return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function synthetic(run=1){
 const r=rng(400+run),nrm=()=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r()),log=newLog(run,{synthetic:true,run_code:`R${run}-MADEUP`,created:'',viewport_px:[1440,864],stage_px:[1440,864],screen_px:[1440,900],viewing_distance_cm:70,screen_width_cm:34});let ms=0;const U0=1767000000000,S=[];
 for(const p of plan(run)){log.events.push({type:p.type,n:p.n,onset_ms:ms,offset_ms:ms+p.ms,unix_ms:U0+ms,late_ms:0});if(p.type==='answer'){const c=correct(task(run,p.n));log.answers.push({task:p.n,choice:r()<.85?c:c%3+1,response_ms:900+Math.round(900*r())})}
  let path=[];const go=(x,y,d)=>path.push([x,y,d]);
  if(p.type.startsWith('dot'))go(...DOTS[p.n-1],1e9);else if(p.type==='original'||p.type==='revised'){const t=task(run,p.n),line=(i,q=6)=>{const n=Math.max(2,Math.round(t[1][i].length/9));for(let k=0;k<n;k++)go(LEFT+40+k*115,rowY(i),200+60*r())};go(LEFT+150,QY,250);go(LEFT+350,QY,250);if(p.type==='original')for(let i=0;i<6;i++)line(i);else{line(t[2]);if(r()<.6)line(t[3]);line(Math.floor(6*r()))}while(path.reduce((a,b)=>a+b[2],0)<8000)line(r()<.5?t[2]:Math.floor(6*r()))}else go(600,360,1e9);
  let k=0,left=path[0][2];for(let t=0;t<p.ms;t+=5){while(left<=0&&k<path.length-1)left+=path[++k][2];left-=5;const x=path[k][0]+28+7*nrm(),y=path[k][1]-34+8*nrm(),lost=(ms+t)%4100<120;S.push([ms+t,lost?null:x,lost?null:y])}ms+=p.ms}
 return{log,data:{samples:S,sync:{browser_ms:ms-MS.END,recording_ms:ms-MS.END,difference_ms:0,phone_minus_laptop_clock_ms:0}}}}
function syntheticFiles(run=1){const{log,data}=synthetic(run),T0=BigInt(log.events[0].unix_ms)*1000000n,at=t=>T0+BigInt(Math.round(t*1e6));
 return{log,gaze:'timestamp [ns],gaze detected on surface,gaze position on surface x [normalized],gaze position on surface y [normalized]\n'+data.samples.map(([t,x,y])=>`${at(t)},${x===null?'False,,':`True,${(x/W).toFixed(5)},${(y/H).toFixed(5)}`}`).join('\n'),events:`name,timestamp [ns]\nLB_START,${at(0)}\nLB_END,${at(data.sync.browser_ms)}\n`}}
// ---------- page ----------
let view={},runs=[];
function show(id){for(const p of['guide','done','analyse','demo','about'])$(p).hidden=p!==id;document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('on',b.dataset.p===id||(id==='done'&&b.dataset.p==='guide')));say('');scrollTo(0,0)}
const STEPS=[...document.querySelectorAll('#guide .step')];let stepAt=0;
function step(i){stepAt=Math.max(0,Math.min(STEPS.length-1,i));STEPS.forEach((s,k)=>s.hidden=k!==stepAt);$('count').textContent=`Step ${stepAt+1} of ${STEPS.length}`;$('back').disabled=!stepAt;$('next').hidden=stepAt===STEPS.length-1}
const f1=v=>Number.isFinite(v)?v.toFixed(1):'none',f2=v=>Number.isFinite(v)?v.toFixed(2):'none';
function render(box,R){
 const q=R.quality,d=u=>{const g=R.deg(u);return`${f2(u/PITCH)} rows${g===null||!Number.isFinite(g)?'':`, ${g.toFixed(2)}°`}`},u=R.tasks.filter(t=>t.status==='usable'),fake=R.log.synthetic,id=box.id,yes=v=>v==='unknown'?'unknown':v?'yes':'no';
 box.innerHTML=(fake?'<p class="fake">Made-up gaze. These numbers test the page and say nothing about the glasses or a reader.</p>':'')+`<h2>${fake?'Demonstration':'Run '+esc(R.log.run_code)}</h2>
 <table class="kv"><tr><td>Alignment, second dot check</td><td><b>${d(q.after.vertical)}</b> vertical error (median of ${q.after.dots} dots). Without correction: ${d(q.after_uncorrected.vertical)}.</td></tr>
 <tr><td>Can rows be told apart?</td><td>${q.passed?'Yes, the error is below half a row.':'<b class="bad">No. The check failed, so no visit is counted.</b>'}</td></tr>
 <tr><td>Gaze coverage while reading</td><td>${f1(R.coverage)}% of the time</td></tr><tr><td>Synchronisation</td><td>START to END differs by ${f1(R.sync.difference_ms)} ms between recording and browser. One video frame is 33 ms.</td></tr>
 <tr><td>Answers</td><td>${R.tasks.reduce((a,t)=>a+t.correct,0)} of 6 correct (no answer counts as wrong)</td></tr><tr><td>Edited sentence</td><td>${u.length} usable tasks: looked at after the edit in ${u.filter(t=>t.visited_after_edit).length}, before and after in ${u.filter(t=>t.revisit).length}</td></tr>
 <tr><td>Vertical shift (exploratory)</td><td>${R.recentering?`from the dots ${f2(R.recentering.from_dots/PITCH)} rows, from recentering on the reading range ${f2(R.recentering.full_range/PITCH)} rows`:''}</td></tr></table>
 <div class="scroll"><table><tr><th>Task</th><th>Edit changes answer</th><th>Gaze coverage</th><th>Edited sentence, before</th><th>after</th><th>Revisit</th><th>Answer</th><th>Status</th></tr>${R.tasks.map(t=>`<tr><td>${t.task}. ${esc(t.title)}</td><td>${t.edit_changes_answer?'yes':'no'}</td><td>${Math.round(t.coverage_original_pct)} / ${Math.round(t.coverage_revised_pct)}%</td><td>${t.edited_dwell_before_ms} ms</td><td>${t.edited_dwell_after_ms} ms</td><td>${yes(t.revisit)}</td><td>${t.choice===''?'none':t.correct?'right':'wrong'}</td><td>${esc(t.status)}</td></tr>`).join('')}</table></div>
 <p><button data-a="csv">Save table (CSV)</button> <button data-a="json">Save all numbers (JSON)</button></p>
 <h3>The run</h3><div data-f="run" class="fig"></div><p><button data-a="run-svg">Save figure (SVG)</button> <button data-a="run-png">Save figure (PNG)</button></p>
 <h3>One task, before and after the edit</h3><p><label>Task <select data-s="task">${R.tasks.map(t=>`<option value="${t.task}">${t.task}. ${esc(t.title)}${t.status==='usable'?'':' (not usable)'}</option>`).join('')}</select></label></p><div data-f="task" class="fig"></div><p><button data-a="task-svg">Save figure (SVG)</button> <button data-a="task-png">Save figure (PNG)</button></p>
 <h3>Replay</h3><canvas width="1280" height="860"></canvas><p><button data-a="play">Play this task</button> <button data-a="film">Save video of this task</button> <button data-a="filmall">Save video of all six tasks</button></p><p data-f="tell" role="status"></p>`;
 const g=s=>box.querySelector(s),sel=g('[data-s=task]'),cv=g('canvas'),tell=t=>g('[data-f=tell]').textContent=t,name=`${pre(R.log)}LookBack_${R.log.run_code}`;let raf=0,busy=false;
 g('[data-f=run]').innerHTML=figRun(R);const pick=async()=>{cancelAnimationFrame(raf);g('[data-f=task]').innerHTML=figTask(R,+sel.value);(await replayFrames(R,[+sel.value])).draw(cv,5500)};sel.value=String((u[0]||R.tasks[0]).task);sel.onchange=pick;view[id]=pick();
 box.onclick=async e=>{const a=e.target.dataset.a;if(!a||busy)return;const n=+sel.value;try{
  if(a==='csv')save(name+'_table.csv',csv(summaryRows(R)),'text/csv');if(a==='json')save(name+'_numbers.json',JSON.stringify(summaryJson(R),null,1),'application/json');
  if(a==='run-svg')save(name+'_run.svg',figRun(R),'image/svg+xml');if(a==='run-png')save(name+'_run.png',await png(figRun(R)));if(a==='task-svg')save(`${name}_task${n}.svg`,figTask(R,n),'image/svg+xml');if(a==='task-png')save(`${name}_task${n}.png`,await png(figTask(R,n)));
  if(a==='play'){cancelAnimationFrame(raf);const F=await replayFrames(R,[n]),t0=performance.now();(function f(){const t=Math.min(F.total,performance.now()-t0);F.draw(cv,t);if(t<F.total)raf=requestAnimationFrame(f)})()}
  if(a==='film'||a==='filmall'){busy=true;sel.disabled=true;cancelAnimationFrame(raf);const v=await film(R,a==='film'?[n]:[1,2,3,4,5,6],cv,tell);save(`${name}_${a==='film'?'task'+n:'all_tasks'}.${v.ext}`,v.blob);tell('Video saved.')}
 }catch(x){tell(x.message)}finally{busy=false;sel.disabled=false}}}
const fileText=async id=>{const f=$(id).files[0];return f?f.text():null};
async function analyse(){
 $('result').innerHTML='';$('amsg').textContent='';try{const st=$('stored').value;const l=await fileText('flog');need(l||st!=='','Choose the session log (JSON) first.');const log=l?readLog(l):readLog(JSON.stringify(stored()[+st]));const ev=await fileText('fev'),a=$('t0').value.trim(),b=$('t1').value.trim();need(ev||(a&&b),'Choose the events file or type both times.');
  const A=ev?readAnchors(ev):[ns(a,'START'),ns(b,'END')],gz=await fileText('fgaze');need(gz,'Choose the gaze file of the surface.');const R=measure(log,readGaze(gz,log,A),$('mode').value);
  if(!log.synthetic&&!log.test_speed){runs=runs.filter(r=>r.log.run_code!==log.run_code);runs.push(R)}
  $('all').hidden=runs.length<2;$('allText').textContent=`${runs.length} recorded runs read: ${runs.map(r=>r.log.run_code).join(', ')}`;render($('result'),R);return R}catch(e){$('amsg').textContent=e.message;return null}}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{show(b.dataset.p);if(b.dataset.p==='demo'&&!$('demoResult').innerHTML){const s=synthetic(1);render($('demoResult'),measure(s.log,s.data))}});
$('back').onclick=()=>step(stepAt-1);$('next').onclick=()=>step(stepAt+1);$('tagtest').innerHTML=V.doc(PRACTICE,0);$('practice').onclick=()=>start('practice');$('go').onclick=()=>start(+$('run').value);
$('again').onclick=()=>last&&saveLog(last);$('nextRun').onclick=()=>{show('guide');step(STEPS.length-1)};$('toAnalyse').onclick=()=>show('analyse');$('analyseGo').onclick=analyse;
$('allCsv').onclick=()=>save('LookBack_all_runs.csv',csv(runs.sort((a,b)=>a.log.run-b.log.run).flatMap(summaryRows)),'text/csv');$('allJson').onclick=()=>save('LookBack_all_runs.json',JSON.stringify(runs.map(summaryJson),null,1),'application/json');
$('demoRun').onchange=()=>{const s=synthetic(+$('demoRun').value);render($('demoResult'),measure(s.log,s.data))};
$('demoFiles').onclick=()=>{const f=syntheticFiles(+$('demoRun').value);save('SYNTHETIC_log.json',JSON.stringify(f.log),'application/json');setTimeout(()=>save('SYNTHETIC_gaze_positions_on_surface_LookBack.csv',f.gaze,'text/csv'),600);setTimeout(()=>save('SYNTHETIC_events.csv',f.events,'text/csv'),1200)};
stored();step(0);show('guide');if(SPEED>1)$('speed').hidden=false;
const keptAll=()=>{const a=stored();if(a.length)save('LookBack_all_logs.json',JSON.stringify({format:'lookback-neon-all/1',logs:a},null,1),'application/json');else{$('msg').hidden=false;$('msg').textContent='No run is kept in this browser.'}};$('keptAll').onclick=keptAll;if(location.hash==='#save-all'){show('analyse');keptAll()}
