"""Chrome measurements for other column widths and paragraph lengths, and boxes of the changed words."""

import json, subprocess, re, html, os, tempfile

D = [d for d in json.load(open("data/docs.json")) if d["split"] != "train"]


def pars(d, m):
    n = len(d["par"])
    return d["par"] if m == "orig" else [0] * n if m == "one" else [i // 2 for i in range(n)]


def span(a, b):
    """words of b that are not in a: first to last changed word (character positions)"""
    if b is None:
        return None
    A = (a or "").split(" ")
    B = b.split(" ")
    i = 0
    while i < min(len(A), len(B)) and A[i] == B[i]:
        i += 1
    j = 0
    while j < min(len(A), len(B)) - i and A[-1 - j] == B[-1 - j]:
        j += 1
    s = B[i : len(B) - j]
    if not s:
        i = max(0, i - 1)
        s = B[i : i + 2]  # words were only removed: use the words around the gap
    c = len(" ".join(B[:i])) + (1 if i else 0)
    return [c, c + len(" ".join(s))]


J = [
    dict(
        id=d["id"],
        texts=d["texts"],
        P={m: pars(d, m) for m in ("orig", "one", "two")},
        ph=[span(a, b) if a != b else None for a, b in zip(d["texts"][0], d["texts"][-1])],
    )
    for d in D
]
page = (
    """<!doctype html><meta charset=utf-8><style>body{margin:0;font:16px/24px Arial}#d{padding:20px}p{margin:0 0 16px}</style><div id=d></div><script>
const D="""
    + json.dumps(J).replace("</", "<\\/")
    + """,out={},el=document.getElementById('d');
const box=r=>[r.x,r.y+r.height/2-12,r.width,24].map(v=>+v.toFixed(1));
for(const [name,w,m] of [['w360',360,'orig'],['w620',620,'orig'],['w900',900,'orig'],['one',620,'one'],['two',620,'two']]){el.style.width=w+'px';out[name]={};for(const d of D){const fin=d.texts[10];out[name][d.id]=d.texts.map(tx=>{el.innerHTML='';const P={};tx.forEach((t,i)=>{if(t===null)return;const k=d.P[m][i];if(!P[k]){P[k]=document.createElement('p');el.append(P[k])}const s=document.createElement('span');s.textContent=t;s.dataset.i=i;P[k].append(s,' ')});
return [...el.querySelectorAll('span')].map(s=>{const i=+s.dataset.i,o=[i,[...s.getClientRects()].map(box)];if(d.ph[i]&&s.textContent===fin[i]&&name==='w620'){const g=document.createRange();g.setStart(s.firstChild,d.ph[i][0]);g.setEnd(s.firstChild,d.ph[i][1]);o.push([...g.getClientRects()].map(box))}return o})})}}
document.body.innerHTML='';const pre=document.createElement('pre');pre.id='o';pre.textContent=JSON.stringify(out);document.body.append(pre)</script>"""
)
open("data/layout_more.html", "w").write(page)
o = subprocess.run(
    [
        os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        "--headless=new",
        "--disable-gpu",
        "--user-data-dir=" + tempfile.mkdtemp(),
        "--dump-dom",
        "file://" + os.path.abspath("data/layout_more.html"),
    ],
    capture_output=True,
    text=True,
    timeout=280,
).stdout
o = json.loads(html.unescape(re.search(r'<pre id="o">(.*?)</pre>', o, re.S)[1]))
json.dump(o, open("data/layout_more.json", "w"))
old = json.load(open("data/layout.json"))
same = all([x[:2] for x in v] == w for k in old for v, w in zip(o["w620"][k], old[k]))
print("w620 equals the first layout:", same)
for d in J[:3]:
    print([(t[a[0] : a[1]]) for t, a in zip(d["texts"][-1], d["ph"]) if a])
for k in o:
    print(k, sum(max(r[1] for s in v[0] for r in s[1]) / 24 for v in o[k].values()) / len(o[k]))
