import json,html,numpy as np
CSS='<!doctype html><meta charset=utf-8><style>@page{size:%s;margin:0}body{margin:0}svg{display:block;font-family:Arial}</style>'
def t(x,y,s,sz=7.4,c='#1a1a1a',a='start',w='normal',extra=''):return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{sz}" fill="{c}" text-anchor="{a}" font-weight="{w}" {extra}>{s}</text>'
def ln(x1,y1,x2,y2,c='#999',w=.6,d=''):return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" {"stroke-dasharray=%r"%d if d else ""}/>'
def save(n,w,h,b):open(f'paper/figures/{n}.html','w').write(CSS%f'{w}pt {h}pt'+f'<svg width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}">{"".join(b)}</svg>')
BLUE,OR,GR='#1d4ed8','#c2410c','#6b7280'
# Figure 2: one replay
e=[x for x in json.load(open('results/example.json')) if x['doc']=='maintenance-6-4' and x['k']==10][0]
W=515;X0,X1=242,400;sx=lambda s:X0+(X1-X0)*s/90;b=[];y=24
b+=[t(0,9,'Statements in the current document',7.6,w='bold'),t((X0+X1)/2,9,'Gaze and edits in 90 seconds',7.6,a='middle',w='bold'),t(433,9,'Task score',7.6,a='middle',w='bold'),t(464,9,'At the end',7.6,w='bold')]
n=len(e['par']);rows=[];vs={i:any(g[1]-max(g[0],max(e['ev'][i]))>=.2 for g in e['gaze'][i]) for i in e['cand']};top=sorted([i for i in e['cand'] if e['score'][str(i)]>=.05],key=lambda i:(vs[i],-e['score'][str(i)]))[:2]
for i in range(n):
    if i and e['par'][i]!=e['par'][i-1]:b.append(ln(0,y-7.2,W,y-7.2,'#bbb',.5));y+=3.5
    rows.append(y);ch=i in e['cand'];s=e['end'][i] or '(deleted) '+e['start'][i];last=max(e['ev'][i],default=None);s=html.escape(s)
    b.append(t(0,y+2.4,s,7.1,'#1a1a1a' if ch else GR));b.append(ln(X0,y,X1,y,'#ddd',.5))
    if last is not None and ch:b.append(f'<rect x="{sx(last):.1f}" y="{y-4.6}" width="{X1-sx(last):.1f}" height="9.2" fill="#fef3c7"/>')
    for g in e['gaze'][i]:
        a=last is None or g[1]>=last;b.append(f'<rect x="{sx(g[0]):.1f}" y="{y-3}" width="{max(1.6,sx(g[1])-sx(g[0])):.1f}" height="6" fill="{OR if a else "#fff"}" stroke="{OR}" stroke-width=".6"/>')
    for v in e['ev'][i]:b.append(f'<path d="M{sx(v):.1f} {y-5.2}V{y+5.2}" stroke="{BLUE}" stroke-width="1.5"/>')
    if ch:
        sc=e['score'][str(i)] if str(i) in e['score'] else e['score'][i];vis=any(min(g[1],90)-max(g[0],last)>=.2 for g in e['gaze'][i])
        b.append(t(433,y+2.4,f'{sc:.2f}',7.1,a='middle'));q=i in top
        b.append(t(464,y+2.4,'shown' if q else ('visited' if vis else 'not shown'),7.1,BLUE if q else GR,w='bold' if q else 'normal'))
        print(i,s,round(sc,3),vis)
    y+=12.6
yb=y-2
for s in(0,30,60,90):b+=[ln(sx(s),yb,sx(s),yb+3,'#555'),t(sx(s),yb+10,f'{s} s' ,6.8,'#444','middle')]
b+=[ln(X0,yb,X1,yb,'#555')]
L=yb+10;b+=[f'<rect x="0" y="{L-5}" width="7" height="5" fill="#fff" stroke="{OR}" stroke-width=".6"/>',t(10,L,'gaze before the last edit',6.8),f'<rect x="96" y="{L-5}" width="7" height="5" fill="{OR}"/>',t(106,L,'gaze after it',6.8),f'<path d="M152 {L-6}V{L+1}" stroke="{BLUE}" stroke-width="1.5"/>',t(156,L,'edit',6.8)]
save('fig_replay',W,round(L+5),b);print(e['qt'],[(i,e['start'][i]) for i in range(n)])
# Figure 3: paired differences, wrong records, precision and recall
r=json.load(open('results/replay_more.json'))['offset'];q=json.load(open('results/rq1_more.json'))['known'];N=['main_17','main_29','main_43'];b=[];H=140
def axes(x,w,title,xs,xl,lo,hi,yt,yl,xt):
    T,B=24,H-27;px=lambda v:x+(v-xs[0])/(xs[1]-xs[0])*w;py=lambda v:B-(v-lo)/(hi-lo)*(B-T);b.append(t(x-24,8,title,7.8,w='bold'));b.append(t(x-24,17.5,yl,6.8,'#444'))
    for v in yt:b.extend([ln(x,py(v),x+w,py(v),'#111' if v==0 and lo<0 else '#e5e7eb',.5),t(x-4,py(v)+2.4,f'{v}',6.8,'#444','end')])
    for v in xt:b.extend([ln(px(v),B,px(v),B+2.5,'#555'),t(px(v),B+10,f'{v:g}',6.8,'#444','middle')])
    b.extend([ln(x,B,x+w,B,'#555'),t(x+w/2,B+20.5,xl,7,'#222','middle')]);return px,py
def mark(x,y,c,k):b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="{c}" stroke="{c}"/>' if k=='o' else f'<rect x="{x-1.9:.1f}" y="{y-1.9:.1f}" width="3.8" height="3.8" fill="#fff" stroke="{c}" stroke-width="1"/>' if k=='s' else f'<path d="M{x:.1f} {y-2.6:.1f}l2.5 4.6h-5z" fill="#fff" stroke="{c}" stroke-width="1"/>')
def line(P,c,d=''):b.append(f'<polyline points="{" ".join(f"{u:.1f},{v:.1f}" for u,v in P)}" fill="none" stroke="{c}" stroke-width="1.4" {"stroke-dasharray=%r"%d if d else ""}/>')
E=[0,.5,1,1.5,2,3];G=lambda e:r[f'{e:g}'] if f'{e:g}' in r else r[str(float(e))]
px,py=axes(24,140,'(a) Difference in recall',(-.1,3.1),'gaze offset (lines)',-2,8,(0,2,4,6,8),'points, 95% interval, 6,154 of 10,000 sessions',(0,1,2,3))
for nm,c,d,k,dx in(('LookBack - No gaze',GR,'1.5 2','s',-1.6),('LookBack - Paragraph',BLUE,'','o',1.6),('Error-aware - LookBack',OR,'5 2','t',0)):
    P=[]
    for e in E:
        D=G(e)['s200']['diff'][nm];X=px(e)+dx;P.append((X,py(100*D['mean'])));b.append(ln(X,py(100*D['ci'][0]),X,py(100*D['ci'][1]),c,.9))
    line(P,c,d);[mark(*p,c,k) for p in P]
b+=[t(px(1.12),py(7.1),'LookBack over no gaze',6.8,GR,w='bold'),t(px(-.05),py(1.35),'LookBack over',6.8,BLUE,w='bold'),t(px(-.05),py(.45),'paragraph',6.8,BLUE,w='bold'),t(px(.95),py(-1.45),'error-aware over LookBack',6.8,OR,w='bold')]
px,py=axes(200,132,'(b) Wrong visit records',(-.1,3.1),'gaze offset (lines)',0,60,(0,20,40,60),'% of statements',(0,1,2,3))
for z,k,c,d,m in(('Paragraph','false',OR,'','s'),('Paragraph','lost',OR,'4 2','s'),('LookBack','false',BLUE,'','o'),('LookBack','lost',BLUE,'4 2','o')):
    P=[(px(e),py(100*G(e)['visits'][z][k])) for e in E];line(P,c,d);[mark(*p,c,m) for p in P]
b+=[t(px(-.05),py(54.5),'paragraph, old look counted',6.8,OR,w='bold'),t(px(-.05),py(24.5),'paragraph,',6.8,OR,w='bold'),t(px(-.05),py(17),'new look lost',6.8,OR,w='bold'),t(px(1.35),py(5),'LookBack, both errors',6.8,BLUE,w='bold')]
px,py=axes(371,128,'(c) Edits written by an AI',(0,1),'recall of changed answers',0,1,(0,.2,.4,.6,.8,1),'precision, known answers',(0,.25,.5,.75,1))
for k,d in zip(N,('','5 2','1.5 2')):
    p,c=q['pr'][k];S=sorted(zip(c,p));S=[z for z in S if z[0]>0];S=[(u,max(v for w,v in S if w>=u)) for u,_ in S];S=[z for i,z in enumerate(S) if i==0 or i==len(S)-1 or z[1]!=S[i-1][1] or z[1]!=S[i+1][1]];line([(px(u),py(v)) for u,v in S],BLUE,d)
M=q['models']
for k,c,m,lab,dx,dy in(('rules',OR,'t','rules',-5,3),('qwen','#111','s','Qwen',2,-6),('detector',GR,'s','change detector',-4,-5)):
    if k in M:z=M[k]['at50'];mark(px(z['rec']),py(z['prec']),c,m);b.append(t(px(z['rec'])+dx,py(z['prec'])+dy,lab,6.8,c,'end' if dx<0 else 'start','bold','paint-order="stroke" stroke="#fff" stroke-width="2.5"'))
for k in N:z=M[k]['at50'];mark(px(z['rec']),py(z['prec']),BLUE,'o')
b.append(t(px(.05),py(.6),'our model, three runs',6.8,BLUE,w='bold'))
save('fig_results',W,H,b)
