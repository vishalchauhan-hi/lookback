"""The browser page and the main code on the same sessions: same inputs, same probabilities, same Adaptive LookBack list?"""

import html, json, pathlib, re, subprocess, tempfile, numpy as np
import replay as R

C = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
N = json.load(open("results/adaptive_net_17.json"))
LH = 24.0
JS = """<script>{const o=[];for(const e of [.5,2])for(let k=0;k<100;k++){const x=DATA.docs[k%DATA.docs.length],sd=88000003+k*7919,s=session(x,sd),r=rng(sd^99),Q=[...'tgpwcnqy'].map(q=>[r(),q]).sort((a,b)=>a[0]-b[0]).slice(0,3).map(z=>z[1]),Z=noisy(s,e),A=rank(x,s,s.S,Z,90,Q,2);o.push({doc:x.id,e,q:Q,ed:s.ed,Z,cand:A.cand,F:A.F,P:A.P,out:A.out['Adaptive']})}const p=document.createElement('pre');p.id='cmp';p.textContent=JSON.stringify(o);document.body.append(p)}</script></body>"""
with tempfile.TemporaryDirectory() as t:
    f = pathlib.Path(t) / "p.html"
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
        timeout=200,
    ).stdout
J = json.loads(html.unescape(re.search(r'<pre id="cmp">(.*?)</pre>', dom, re.S)[1]))
df = []
dp = []
same = 0
for j in J:
    did = j["doc"]
    d = R.D[did]
    ed = np.array(j["ed"])
    g = np.array(j["Z"])
    t, x, y = g[:, 0], g[:, 1] + 20, g[:, 2] + 20
    n = len(d["par"])
    TX = list(zip(*d["texts"]))
    last = np.zeros(n)
    cnt = np.zeros(n)
    pl = {p: 0.0 for p in set(d["par"])}
    zero = np.zeros(n)
    for i in range(n):
        for v in range(1, 11):
            if TX[i][v] != TX[i][v - 1]:
                last[i] = ed[v - 1]
                cnt[i] += 1
                pl[d["par"][i]] = max(pl[d["par"][i]], ed[v - 1])
    ver = np.searchsorted(ed, t, side="right")
    gone = np.array([z[10] is None for z in TX])
    E = {
        z: R.dw(ver, x, y, did, t, ed, m, l, pl)
        for z, m, l in (("s", "st", last), ("p", "par", last), ("b", "st", zero))
    }
    soft = R.dw(ver, x, y, did, t, ed, "st", last, pl, LH)
    E["s"][gone] = 0
    E["p"][gone] = 0
    near = np.full(n, 99.0)
    cn = np.zeros((3, n))
    off = 0
    for v in np.unique(ver):
        m = ver == v
        A, S, _, _ = R.geo(did)[v]
        z = R.dist(x[m], y[m], A) / LH
        off += (z.min(1) > 0.5).sum()
        for i in j["cand"]:
            c = S == i
            if c.any():
                w = z[t[m] >= last[i]][:, c]
                if len(w):
                    w = w.min(1)
                    near[i] = min(near[i], w.min())
                    for a in range(3):
                        cn[a, i] += (w <= a + 1).sum() / 50
    A, S, _, _ = R.geo(did)[10]
    L = lambda v: np.log1p(5 * v)
    sp = np.median(np.abs(np.diff(y))[np.diff(t) < 0.03]) / LH
    P = {}
    for i, fb in zip(j["cand"], j["F"]):
        r = A[S == i]
        p = max(R.Sc["main_17"][f"{did}|{i}|{q}"] for q in j["q"])
        pc = min(1 - 1e-5, max(1e-5, p))
        F = [
            L(E["s"][i]),
            L(E["p"][i]),
            L(soft[i]),
            *L(cn[:, i]),
            L(min(near[i], 10)),
            L(max(E["b"][i] - E["s"][i], 0)),
            L(90 - last[i]),
            cnt[i],
            gone[i],
            0 if gone[i] else (r[:, 2] - r[:, 0]).sum() / 620,
            0 if gone[i] else (r[0, 1] - 20) / LH,
            sum(q == d["par"][i] for q in d["par"]),
            len(j["cand"]),
            (t >= last[i]).sum() / 50 / (90 - last[i]),
            len(t) / 4500,
            sp,
            off / len(t),
            np.log(pc / (1 - pc)),
            p,
        ]
        df.append(np.abs(np.array(F, float) - np.array(fb)))
        a = (np.array(F, float) - N["mu"]) / N["sd"]
        for k, (W, b) in enumerate(N["w"]):
            a = np.array(W) @ a + np.array(b)
            a = np.maximum(a, 0) if k < 2 else a
        P[i] = 1 / (1 + np.exp(-a[0]))
        dp.append(abs(P[i] - j["P"][str(i)]))
    same += [i for i in sorted(P, key=P.get, reverse=True) if P[i] >= N["cut"]][:2] == j["out"]
o = dict(sessions=len(J), same_lists=same, largest_probability_difference=float(max(dp)), items=len(dp))
print(o, "\nlargest input difference", np.max(df, 0).round(4))
json.dump(o, open("results/check_adaptive_demo.json", "w"))
