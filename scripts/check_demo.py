"""Do the browser page and the main code rank the same items? The page makes the sessions, saves its gaze, and both rank them.
python scripts/check_demo.py 300 [chrome path]"""

import json, re, subprocess, sys, tempfile, html, pathlib, numpy as np

sys.path.insert(0, "scripts")
import replay as R
from session_log import rank, edits

n = int(sys.argv[1])
C = sys.argv[2] if len(sys.argv) > 2 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
thr = {"main_17": R.json.load(open("results/replay.json"))["thr"]["main_17"]}
out = {}
JS = (
    """<script>{const o=[];for(const e of [.5,2])for(let k=0;k<%d;k++){const x=DATA.docs[k%%DATA.docs.length],sd=88000003+k*7919,s=session(x,sd),r=rng(sd^99),Q=[...'tgpwcnqy'].map(q=>[r(),q]).sort((a,b)=>a[0]-b[0]).slice(0,3).map(z=>z[1]),Z=noisy(s,e),A=rank(x,s,s.S,Z,90,Q,2);o.push({doc:x.id,e,q:Q,ed:s.ed,S:s.S,Z,out:A.out,tgt:A.tgt})}const p=document.createElement('pre');p.id='cmp';p.textContent=JSON.stringify(o);document.body.append(p)}</script></body>"""
    % n
)
with tempfile.TemporaryDirectory() as t:
    f = pathlib.Path(t) / "page.html"
    f.write_text(open("demo/index.html").read().replace("</body>", JS))
    dom = subprocess.run(
        [
            C,
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={t}/c",
            "--virtual-time-budget=60000",
            "--dump-dom",
            f.as_uri(),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    ).stdout
J = json.loads(html.unescape(re.search(r'<pre id="cmp">(.*?)</pre>', dom, re.S)[1]))
for e in (0.5, 2):
    same = tgt = lists = 0
    Z = [j for j in J if j["e"] == e]
    for j in Z:
        did = j["doc"]
        ed = np.array(j["ed"])
        last, pl, gone = edits(did, ed)
        z = np.zeros(len(gone))

        def rec(g, mode):
            g = np.array(g)
            E = R.dw(
                np.searchsorted(ed, g[:, 0], side="right"),
                g[:, 1] + 20,
                g[:, 2] + 20,
                did,
                g[:, 0],
                ed,
                mode,
                last,
                pl,
            )
            E[gone] = 0
            return E + 1e-9

        true = rec(j["S"], "st")
        need = [i for i in R.M[did]["cand"] if set(R.M[did]["rel"][str(i)]) & set(j["q"])]
        T = [i for i in need if true[i] < 0.2]
        r = rank(
            did,
            j["q"],
            dict(LookBack=rec(j["Z"], "st"), Paragraph=rec(j["Z"], "par")),
            None,
            last,
            thr,
            0.1,
            ["main_17"],
        )
        tgt += sorted(T) == sorted(j["tgt"])
        for a, b in (("No gaze", "No gaze"), ("Whole paragraphs", "Paragraph"), ("LookBack", "LookBack")):
            lists += 1
            same += r[b + "/main_17"][:2] == j["out"][a]
    out[e] = dict(sessions=len(Z), same_targets=tgt, lists=lists, same_lists=same)
print(out)
json.dump(out, open("results/check_demo.json", "w"), indent=1)
