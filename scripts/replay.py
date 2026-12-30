import json, zlib, numpy as np, multiprocessing as mp

LH = 24.0
D = {d["id"]: d for d in json.load(open("data/docs.json")) if d["split"] != "train"}
L = json.load(open("data/layout.json"))
M = json.load(open("data/replay_meta.json"))
Sc = {k: json.load(open(f"results/replay_{k}.json")) for k in ("main_17", "main_29", "main_43")}
b = json.load(open("results/baselines.json"))["replay"]
Sc["rules"] = b["rules"]
Sc["tfidf"] = b["tfidf"]
Sc["truth"] = {
    r: 1.0 if q in M[d]["rel"][i] else 0.0
    for d in M
    for i in map(str, M[d]["cand"])
    for q in "tgpwcnqy"
    for r in [f"{d}|{i}|{q}"]
}
BASE = dict(err=0.5, jit=0.15, delay=0.1, drop=0.05, glance=0.5, dwell=0.2, tau=0.4)
G = {}


def geo(did):
    if did not in G:
        d = D[did]
        o = []
        for v in L[did]:
            R = []
            S = []
            for i, rs in v:
                for r in rs:
                    R.append((r[0], r[1], r[0] + r[2], r[1] + r[3]))
                    S.append(i)
            R = np.array(R)
            S = np.array(S)
            par = np.array(d["par"])[S]
            pb = {
                p: (
                    R[par == p][:, 0].min(),
                    R[par == p][:, 1].min(),
                    R[par == p][:, 2].max(),
                    R[par == p][:, 3].max(),
                )
                for p in set(par)
            }
            o.append((R, S, np.array(list(pb.values())), np.array(list(pb))))
        G[did] = o
    return G[did]


def dist(x, y, R):
    dx = np.maximum(np.maximum(R[None, :, 0] - x[:, None], x[:, None] - R[None, :, 2]), 0)
    dy = np.maximum(np.maximum(R[None, :, 1] - y[:, None], y[:, None] - R[None, :, 3]), 0)
    return np.hypot(dx, dy)


def truth(did, k, P):
    rng = np.random.default_rng([zlib.crc32(did.encode()), k])
    d = D[did]
    g = geo(did)
    ed = np.sort(rng.uniform(5, 85, 10))
    T = []
    X = []
    Y = []
    t = rng.uniform(0, 2)

    def fix(st, fr, dur):
        nonlocal t
        v = np.searchsorted(ed, t, side="right")
        R, S, _, _ = g[v]
        w = np.where(S == st)[0]
        if len(w):
            W = R[w, 2] - R[w, 0]
            p = fr * W.sum()
            j = min(np.searchsorted(np.cumsum(W), p), len(w) - 1)
            r = R[w[j]]
            x = min(r[0] + p - (np.cumsum(W)[j] - W[j]), r[2])
            n = int(dur * 50)
            T.append(t + np.arange(n) / 50)
            X.append(np.full(n, x))
            Y.append(np.full(n, (r[1] + r[3]) / 2))
        t += dur + 0.03

    while t < 90:
        if rng.random() < 0.35:
            t += rng.uniform(3, 8)
            continue
        v = np.searchsorted(ed, t, side="right")
        on = np.unique(g[v][1])
        if rng.random() < P["glance"]:
            s = rng.choice(on)
            for _ in range(2):
                fix(s, rng.uniform(0.1, 0.9), 0.25)
        else:
            p = rng.choice(d["par"])
            ss = [i for i in on if d["par"][i] == p]
            if not ss:
                continue
            for s in ss[: rng.integers(1, len(ss) + 1)]:
                w = g[v][0][g[v][1] == s]
                n = max(2, int((w[:, 2] - w[:, 0]).sum() // 60))
                for a in range(n):
                    fix(s, (a + 0.5) / n, 0.22)
        t += rng.uniform(0.2, 1.5)
    T = np.concatenate(T)
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    m = T < 90
    return rng, ed, T[m], X[m], Y[m]


def dw(ver, x, y, did, t, ed, mode, last, plast, sig=None):
    """seconds of gaze per statement (or paragraph) after the last change of its text"""
    n = len(D[did]["par"])
    E = np.zeros(n)
    for v in np.unique(ver):
        m = ver == v
        R, S, PB, PI = geo(did)[v]
        tt = t[m]
        if mode == "par":
            z = dist(x[m], y[m], PB)
            j = z.argmin(1)
            ok = z.min(1) <= LH
            pp = PI[j]
            for p in PI:
                E[np.array(D[did]["par"]) == p] += ((pp == p) & ok & (tt >= plast[p])).sum() / 50
        else:
            z = dist(x[m], y[m], R)
            if sig is None:
                j = z.argmin(1)
                ok = z.min(1) <= LH
                s = S[j]
                ok &= tt >= last[s]
                E += np.bincount(s[ok], minlength=n) / 50
            else:
                w = np.exp(-(z**2) / 2 / sig**2)
                w /= w.sum(1, keepdims=True) + np.exp(-4.5)
                w *= tt[:, None] >= last[S][None, :]
                np.add.at(E, S, w.sum(0) / 50)
    return E


def one(a):
    did, k, P, thr, scorers = a
    P = {**BASE, **P}
    d = D[did]
    rng, ed, T, X, Y = truth(did, k, P)
    n = len(d["par"])
    TX = list(zip(*d["texts"]))
    last = np.zeros(n)
    plast = {p: 0.0 for p in set(d["par"])}
    lastv = np.zeros(n, int)
    for i in range(n):
        for v in range(1, 11):
            if TX[i][v] != TX[i][v - 1]:
                last[i] = ed[v - 1]
                lastv[i] = v
                plast[d["par"][i]] = max(plast[d["par"][i]], ed[v - 1])
    ver = np.searchsorted(ed, T, side="right")
    zero = np.zeros(n)
    tv = dw(ver, X, Y, did, T, ed, "st", last, plast) >= 0.2
    allv = dw(ver, X, Y, did, T, ed, "st", zero, plast) >= 0.2
    pre = allv & ~tv & (last > 0)
    q = rng.choice(list("tgpwcnqy"), 3, replace=False)
    cand = M[did]["cand"]
    rel = M[did]["rel"]
    tgt = [i for i in cand if set(rel[str(i)]) & set(q) and not tv[i]]
    th = rng.uniform(0, 2 * np.pi)
    o = P["err"] * LH
    keep = rng.random(len(T)) > P["drop"]
    x = X + o * np.cos(th) + rng.normal(0, P["jit"] * LH, len(T))
    y = Y + o * np.sin(th) + rng.normal(0, P["jit"] * LH, len(T))
    arr = T + P["delay"] * rng.uniform(0.5, 1.5, len(T))
    t, x, y, ver, arr = T[keep], x[keep], y[keep], ver[keep], arr[keep]
    va = np.searchsorted(ed, arr, side="right")
    h = P["dwell"]
    sig = max(P["err"] / 2**0.5, 0.05) * LH + P["jit"] * LH
    E = dict(
        LookBack=dw(ver, x, y, did, t, ed, "st", last, plast),
        Paragraph=dw(ver, x, y, did, t, ed, "par", last, plast),
        Position=dw(ver, x, y, did, t, ed, "st", zero, plast),
        Arrival=dw(va, x, y, did, arr, ed, "st", last, plast),
    )
    gone = np.array([TX[i][10] is None for i in range(n)])
    for z in E:
        E[z][gone] = 0  # a deleted statement counts as not visited, for every policy
    soft = dw(ver, x, y, did, t, ed, "st", last, plast, sig)
    out = dict(doc=did, fam=d["family"], nt=len(tgt), nc=len(cand), r={})
    tie = {i: last[i] / 1e6 for i in cand}

    def put(name, key, ok, B=2):
        s = sorted([i for i in cand if ok(i)], key=key, reverse=True)[:B]
        hit = len(set(s) & set(tgt))
        out["r"][name] = (hit / len(tgt) if tgt else None, len(s) - hit, len(s))

    yes = lambda i: True
    put("Recency", lambda i: last[i], yes)
    put("Gaze only", lambda i: (E["LookBack"][i] < h, last[i]), yes)
    put("Oracle", lambda i: i in tgt, lambda i: i in tgt)
    for s in scorers:
        p = {i: max(Sc[s][f"{did}|{i}|{z}"] for z in q) for i in cand}
        c = thr.get(s, 0.5)
        ok = lambda i: p[i] >= c
        put(f"Task only/{s}", lambda i: p[i] + tie[i], ok)
        for z in E:
            put(f"{z}/{s}", lambda i: (E[z][i] < h, p[i] + tie[i]), ok)
        put(f"Error-aware/{s}", lambda i: p[i] * np.exp(-soft[i] / P["tau"]) + tie[i], ok)
        if P.get("strict"):
            for z in E:
                put(f"{z} strict/{s}", lambda i: p[i] + tie[i], lambda i: ok(i) and E[z][i] < h)
            for B in (1, 3):
                put(f"Task only B{B}/{s}", lambda i: p[i] + tie[i], ok, B)
                for z in ("LookBack", "Paragraph"):
                    put(f"{z} B{B}/{s}", lambda i: (E[z][i] < h, p[i] + tie[i]), ok, B)
    ch = last > 0
    pre &= ~gone
    out["v"] = {
        z: (
            int((pre & (E[z] >= h)).sum()),
            int(pre.sum()),
            int((tv & ch & (E[z] < h)).sum()),
            int((tv & ch).sum()),
        )
        for z in E
    }
    return out


def summ(R):
    names = list(R[0]["r"])
    o = {}
    for n in names:
        F = {}
        for r in R:
            if r["nt"]:
                F.setdefault(r["fam"], {}).setdefault(r["doc"], []).append(r["r"][n][0])
        fam = {f: float(np.mean([np.mean(v) for v in d.values()])) for f, d in F.items()}
        o[n] = dict(
            recall=float(np.mean(list(fam.values()))),
            fam=fam,
            false=float(np.mean([r["r"][n][1] for r in R])),
            shown=float(np.mean([r["r"][n][2] for r in R])),
            empty=float(
                np.mean([r["r"][n][2] > 0 for r in R if not r["nt"]]) if any(not r["nt"] for r in R) else 0
            ),
        )
    v = {
        z: dict(
            wrong=sum(r["v"][z][0] for r in R) / max(1, sum(r["v"][z][1] for r in R)),
            missed=sum(r["v"][z][2] for r in R) / max(1, sum(r["v"][z][3] for r in R)),
            n=[sum(r["v"][z][1] for r in R), sum(r["v"][z][3] for r in R)],
        )
        for z in R[0]["v"]
    }
    nt = [r["nt"] for r in R]
    return dict(
        policies=o,
        visits=v,
        nt=[sum(n == k for n in nt) for k in (0, 1, 2)] + [sum(n > 2 for n in nt)],
        cand=float(np.mean([r["nc"] for r in R])),
        n=len(R),
    )


def run(pool, split, reps, P, thr, sc):
    return summ(
        pool.map(
            one, [(d, k, P, thr, sc) for d in D if D[d]["split"] == split for k in range(reps)], chunksize=20
        )
    )


if __name__ == "__main__":
    with mp.Pool(20) as pool:
        N = ["main_17", "main_29", "main_43"]
        AL = N + ["rules", "tfidf", "truth"]
        thr = {}
        dv = {c: run(pool, "dev", 30, {}, {s: c for s in AL}, AL) for c in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)}
        for s in AL:
            thr[s] = max(dv, key=lambda c: (round(dv[c]["policies"][f"LookBack/{s}"]["recall"], 4), c))
        tau = {
            t: np.mean(
                [
                    run(pool, "dev", 30, dict(tau=t), thr, [s])["policies"][f"Error-aware/{s}"]["recall"]
                    for s in N
                ]
            )
            for t in (0.1, 0.2, 0.4, 0.8, 1.6)
        }
        BASE_T = max(tau, key=tau.get)
        res = dict(thr=thr, tau=BASE_T, main=run(pool, "test", 100, dict(tau=BASE_T, strict=1), thr, AL))
        A = N + ["rules"]
        for nm, vals in dict(
            err=[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3],
            glance=[0, 0.25, 0.5, 0.75, 1],
            delay=[0, 0.1, 0.2, 0.3, 0.5],
            dwell=[0.1, 0.2, 0.3],
        ).items():
            res[nm] = {v: run(pool, "test", 20, {"tau": BASE_T, nm: v}, thr, A) for v in vals}
        json.dump(res, open("results/replay.json", "w"))
        print("REPLAY2 DONE", thr, BASE_T, res["main"]["nt"], res["main"]["cand"])
        for k, v in res["main"]["policies"].items():
            print(k, round(v["recall"], 3), round(v["false"], 2), round(v["shown"], 2))
        print(res["main"]["visits"])
