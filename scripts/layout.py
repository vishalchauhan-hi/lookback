import tempfile, json, subprocess, re, html

D = [d for d in json.load(open("data/docs.json")) if d["split"] != "train"]
J = json.dumps([dict(id=d["id"], par=d["par"], texts=d["texts"]) for d in D]).replace("</", "<\\/")
open("data/layout.html", "w").write(
    """<!doctype html><meta charset=utf-8><style>body{margin:0;font:16px/24px Arial}#d{width:620px;padding:20px}p{margin:0 0 16px}</style><div id=d></div><script>
const D="""
    + J
    + """,out={},el=document.getElementById('d');
for(const d of D){out[d.id]=d.texts.map(tx=>{el.innerHTML='';const P={};tx.forEach((t,i)=>{if(t===null)return;const k=d.par[i];if(!P[k]){P[k]=document.createElement('p');el.append(P[k])}const s=document.createElement('span');s.textContent=t;s.dataset.i=i;P[k].append(s,' ')});
return [...el.querySelectorAll('span')].map(s=>[+s.dataset.i,[...s.getClientRects()].map(r=>[r.x,r.y+r.height/2-12,r.width,24].map(v=>+v.toFixed(1)))])})}
document.body.innerHTML='';const pre=document.createElement('pre');pre.id='o';pre.textContent=JSON.stringify(out);document.body.append(pre)</script>"""
)
import os

o = subprocess.run(
    [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "--headless=new",
        "--disable-gpu",
        "--user-data-dir=" + tempfile.mkdtemp(),
        "--dump-dom",
        "file://" + os.path.abspath("data/layout.html"),
    ],
    capture_output=True,
    text=True,
    timeout=100,
).stdout
o = json.loads(html.unescape(re.search(r'<pre id="o">(.*?)</pre>', o, re.S)[1]))
json.dump(o, open("data/layout.json", "w"))
import statistics

print(
    len(o),
    "docs; lines per doc",
    statistics.mean(max(r[1] for s in v[0] for r in s[1]) / 24 for v in o.values()),
)
k = next(iter(o))
print(o[k][0][:3])
