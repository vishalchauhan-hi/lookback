"""Figure: recall against unnecessary lists, final test on new templates. Column width."""
import json
r=json.load(open('results/adaptive_fresh.json'));CSS='<!doctype html><meta charset=utf-8><style>@page{size:%s;margin:0}body{margin:0}svg{display:block;font-family:Arial}</style>'
BLUE,OR,GR,TE,PU='#1d4ed8','#c2410c','#6b7280','#0f766e','#7c3aed';b=[];W,H=252,128
def t(x,y,s,sz=6.8,c='#1a1a1a',a='start',w='normal'):b.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{sz}" fill="{c}" text-anchor="{a}" font-weight="{w}" paint-order="stroke" stroke="#fff" stroke-width="2">{s}</text>')
def ln(x1,y1,x2,y2,c,w=.6):b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"/>')
S=[('Visited hidden',GR,'s'),('Rule',OR,'t'),('Logistic',PU,'d'),('Adaptive',TE,'o'),('LookBack',BLUE,'o')]
def mark(x,y,c,k):
    b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{c}"/>' if k=='o' else f'<rect x="{x-2.2:.1f}" y="{y-2.2:.1f}" width="4.4" height="4.4" fill="#fff" stroke="{c}" stroke-width="1.1"/>' if k=='s' else f'<path d="M{x:.1f} {y-2.9:.1f}l2.8 5.2h-5.6z" fill="#fff" stroke="{c}" stroke-width="1.1"/>' if k=='t' else f'<path d="M{x:.1f} {y-3.1:.1f}l3.1 3.1l-3.1 3.1l-3.1 -3.1z" fill="#fff" stroke="{c}" stroke-width="1.1"/>')
def panel(x0,w,c,title,first):
    T,B=14,H-24;px=lambda v:x0+v/90*w;py=lambda v:B-(v-70)/30*(B-T);t(x0,8,title,7.4,w='bold')
    for v in(70,80,90,100):
        ln(x0,py(v),x0+w,py(v),'#e5e7eb',.5)
        if first:t(x0-4,py(v)+2.4,v,c='#444',a='end')
    for v in(0,30,60,90):ln(px(v),B,px(v),B+2.5,'#555');t(px(v),B+10,v,c='#444',a='middle')
    ln(x0,B,x0+w,B,'#555');C=[(100*u,100*q) for q,u in r[c]['curve']['Adaptive'] if q>=.7 and u<=.9]
    b.append(f'<polyline points="{" ".join(f"{px(u):.1f},{py(q):.1f}" for u,q in C)}" fill="none" stroke="{TE}" stroke-width="1.1" opacity=".55"/>')
    P={}
    for n,co,k in S:
        z=r[c]['policy'][n];u,q=100*z['unnecessary']['mean'],100*z['recall']['mean'];l,h=z['recall']['ci'];ln(px(u),py(100*l),px(u),py(100*h),co,.9);l,h=z['unnecessary']['ci'];ln(px(100*l),py(q),px(100*h),py(q),co,.9);P[n]=(px(u),py(q))
    for n,co,k in S:mark(*P[n],co,k)
    return P
x=[24,144];P=panel(x[0],104,'0.5','(a) Offset 0.5 lines',1);Q=panel(x[1],104,'2','(b) Offset 2 lines',0)
t(W/2+6,H-3,'sessions with nothing to review that still show a list (%)',a='middle',c='#222')
b.append(f'<text transform="translate(6 {(14+H-24)/2}) rotate(-90)" font-size="6.8" fill="#222" text-anchor="middle">recall (%)</text>')
def tag(p,dx,dy,s,c,a='middle',lx=None):
    x,y=p[0]+dx,p[1]+dy
    if lx is not None:ln(p[0],p[1]+(4 if dy>0 else -4),p[0]+lx,y-6 if dy>0 else y+1.5,c,.5)
    t(x,y,s,c=c,a=a,w='bold')
tag(P['LookBack'],5,13,'LookBack',BLUE,'end');tag(P['Logistic'],0,-11.5,'logistic',PU,lx=0);tag(P['Adaptive'],7,9,'adaptive, rule',TE,'start');tag(P['Visited hidden'],-1,34,'visited hidden',GR,'start',10)
tag(Q['LookBack'],5,29,'LookBack',BLUE,'end',0);tag(Q['Logistic'],-3,-25,'logistic',PU,lx=0);tag(Q['Rule'],-3,13,'rule',OR,'end');tag(Q['Adaptive'],-5,-6,'adaptive',TE,'end');tag(Q['Visited hidden'],7,2,'visited hidden',GR,'start')
open('paper/figures/fig_adaptive.html','w').write(CSS%f'{W}pt {H}pt'+f'<svg width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}">{"".join(b)}</svg>')
