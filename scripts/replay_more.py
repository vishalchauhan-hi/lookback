"""Exploratory analyses planned in PROTOCOL.md (second list). Same sessions as replay.py wherever only the tracker or the target changes."""

import json, zlib, numpy as np, multiprocessing as mp
import replay as R

LM = json.load(open("data/layout_more.json"))
N = ["main_17", "main_29", "main_43"]
OLD = json.load(open("results/replay.json"))
THR = OLD["thr"]
TAU = OLD["tau"]
PX = 40.0


def phrase(did, ver, X, Y, T, last):
    """seconds of true gaze on the changed words of each statement, after its last edit"""
    n = len(R.D[did]["par"])
    E = np.zeros(n)
    for v in np.unique(ver):
        m = ver == v
        for s in LM["w620"][did][v]:
            if len(s) < 3:
                continue
            i = s[0]
            hit = np.zeros(m.sum(), bool)
            for x, y, w, h in s[2]:
                hit |= (X[m] >= x - PX) & (X[m] <= x + w + PX) & (Y[m] >= y) & (Y[m] < y + h)
            E[i] += (hit & (T[m] >= last[i])).sum() / 50
    return E


def truth_task(did, k, P):
    """the reader of replay.py, but a share P['task'] of the looks goes to a sentence that holds one of the three facts"""
    q = list(
        np.random.default_rng([zlib.crc32(did.encode()), k, 99]).choice(list("tgpwcnqy"), 3, replace=False)
    )
    d = R.D[did]
    want = [i for i, s in enumerate(d["slots"]) if set(s) & (set(q) | ({"t"} if "g" in q else set()))]
    rng = np.random.default_rng([zlib.crc32(did.encode()), k])
    g = R.geo(did)
    ed = np.sort(rng.uniform(5, 85, 10))
    T = []
    X = []
    Y = []
    t = rng.uniform(0, 2)

    def fix(st, fr, dur):
        nonlocal t
        v = np.searchsorted(ed, t, side="right")
        A, S, _, _ = g[v]
        w = np.where(S == st)[0]
        if len(w):
            W = A[w, 2] - A[w, 0]
            p = fr * W.sum()
            j = min(np.searchsorted(np.cumsum(W), p), len(w) - 1)
            r = A[w[j]]
            x = min(r[0] + p - (np.cumsum(W)[j] - W[j]), r[2])
            n = int(dur * 50)
            T.append(t + np.arange(n) / 50)
            X.append(np.full(n, x))
            Y.append(np.full(n, (r[1] + r[3]) / 2))
        t += dur + 0.03

    def full(s, v):
        w = g[v][0][g[v][1] == s]
        n = max(2, int((w[:, 2] - w[:, 0]).sum() // 60))
        for a in range(n):
            fix(s, (a + 0.5) / n, 0.22)

    while t < 90:
        if rng.random() < 0.35:
            t += rng.uniform(3, 8)
            continue
        v = np.searchsorted(ed, t, side="right")
        on = np.unique(g[v][1])
        wo = [i for i in want if i in on]
        if wo and rng.random() < P["task"]:
            full(rng.choice(wo), v)
        elif rng.random() < P["glance"]:
            s = rng.choice(on)
            for _ in range(2):
                fix(s, rng.uniform(0.1, 0.9), 0.25)
        else:
            p = rng.choice(d["par"])
            ss = [i for i in on if d["par"][i] == p]
            if not ss:
                continue
            for s in ss[: rng.integers(1, len(ss) + 1)]:
                full(s, v)
        t += rng.uniform(0.2, 1.5)
    T = np.concatenate(T)
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    m = T < 90
    return rng, ed, T[m], X[m], Y[m], q


def one(a):
    did, k, P = a
    P = {**R.BASE, "tau": TAU, "drift": 0, "task": 0, "targets": ("s200",), **P}
    d = R.D[did]
    n = len(d["par"])
    if P["task"]:
        rng, ed, T, X, Y, q = truth_task(did, k, P)
    else:
        rng, ed, T, X, Y = R.truth(did, k, P)
        q = None
    TX = list(zip(*d["texts"]))
    last = np.zeros(n)
    plast = {p: 0.0 for p in set(d["par"])}
    for i in range(n):
        for v in range(1, 11):
            if TX[i][v] != TX[i][v - 1]:
                last[i] = ed[v - 1]
                plast[d["par"][i]] = max(plast[d["par"][i]], ed[v - 1])
    ver = np.searchsorted(ed, T, side="right")
    zero = np.zeros(n)
    sec = R.dw(ver, X, Y, did, T, ed, "st", last, plast)
    tv = sec >= 0.2
    pre = (R.dw(ver, X, Y, did, T, ed, "st", zero, plast) >= 0.2) & ~tv & (last > 0)
    if q is None:
        q = rng.choice(list("tgpwcnqy"), 3, replace=False)
    cand = R.M[did]["cand"]
    rel = R.M[did]["rel"]
    need = [i for i in cand if set(rel[str(i)]) & set(q)]
    TG = {}
    for z in P["targets"]:
        e = phrase(did, ver, X, Y, T, last) if z == "phrase" else sec
        h = {"s100": 0.1, "s200": 0.2, "s300": 0.3, "phrase": 0.2}[z]
        TG[z] = [i for i in need if e[i] < h]
    th = rng.uniform(0, 2 * np.pi)
    o = P["err"] * R.LH
    keep = rng.random(len(T)) > P["drop"]
    x = X + o * np.cos(th) + rng.normal(0, P["jit"] * R.LH, len(T))
    y = Y + o * np.sin(th) + rng.normal(0, P["jit"] * R.LH, len(T))
    if P["drift"]:
        a2 = np.random.default_rng([zlib.crc32(did.encode()), k, 7]).uniform(0, 2 * np.pi)
        x = x + P["drift"] * R.LH * T / 90 * np.cos(a2)
        y = y + P["drift"] * R.LH * T / 90 * np.sin(a2)
    t, x, y, ver = T[keep], x[keep], y[keep], ver[keep]
    h = 0.2
    sig = max(P["err"] / 2**0.5, 0.05) * R.LH + P["jit"] * R.LH
    E = dict(
        LookBack=R.dw(ver, x, y, did, t, ed, "st", last, plast),
        Paragraph=R.dw(ver, x, y, did, t, ed, "par", last, plast),
    )
    gone = np.array([TX[i][10] is None for i in range(n)])
    E["Paragraph"][gone] = 0
    pre &= ~gone
    soft = R.dw(ver, x, y, did, t, ed, "st", last, plast, sig)
    tie = {i: last[i] / 1e6 for i in cand}
    out = dict(doc=did, fam=d["family"], k=k, nt={z: len(v) for z, v in TG.items()}, r={}, v={})
    for s in N + ["rules"]:
        p = {i: max(R.Sc[s][f"{did}|{i}|{z}"] for z in q) for i in cand}
        ok = [i for i in cand if p[i] >= THR[s]]
        for nm, key in (
            ("No gaze", lambda i: p[i] + tie[i]),
            ("Paragraph", lambda i: (E["Paragraph"][i] < h, p[i] + tie[i])),
            ("LookBack", lambda i: (E["LookBack"][i] < h, p[i] + tie[i])),
            ("Error-aware", lambda i: p[i] * np.exp(-soft[i] / P["tau"]) + tie[i]),
        ):
            top = sorted(ok, key=key, reverse=True)[:2]
            out["r"][f"{nm}/{s}"] = {
                z: (len(set(top) & set(v)), len(top) - len(set(top) & set(v))) for z, v in TG.items()
            }
    ch = last > 0
    for z in E:
        out["v"][z] = (
            int((pre & (E[z] >= h)).sum()),
            int(pre.sum()),
            int((tv & ch & (E[z] < h)).sum()),
            int((tv & ch).sum()),
        )
    return out


RNG = np.random.default_rng(7)
I = RNG.integers(0, 10, (5000, 10))


def summ(Z):
    out = {}
    for z in Z[0]["nt"]:
        F = {}
        for r in Z:
            if r["nt"][z]:
                for n, v in r["r"].items():
                    F.setdefault(n, {}).setdefault(r["fam"], {}).setdefault(r["doc"], []).append(
                        v[z][0] / r["nt"][z]
                    )
        fam = sorted(next(iter(F.values())))
        A = {n: np.array([np.mean([np.mean(v) for v in F[n][f].values()]) for f in fam]) for n in F}
        o = dict(
            sessions=len(Z),
            with_target=sum(r["nt"][z] > 0 for r in Z),
            recall={},
            false={},
            seeds={},
            diff={},
        )
        for m in ("No gaze", "Paragraph", "LookBack", "Error-aware"):
            a = np.mean([A[f"{m}/{s}"] for s in N], 0)
            o["recall"][m] = [float(a.mean()), *map(float, np.quantile(a[I].mean(1), [0.025, 0.975]))]
            o["seeds"][m] = [float(A[f"{m}/{s}"].mean()) for s in N]
            o["recall"][m + " (rules)"] = float(A[f"{m}/rules"].mean())
            o["false"][m] = float(np.mean([r["r"][f"{m}/{s}"][z][1] for r in Z for s in N]))
        for a, b in (
            ("LookBack", "Paragraph"),
            ("LookBack", "No gaze"),
            ("Error-aware", "LookBack"),
            ("Error-aware", "No gaze"),
            ("Paragraph", "No gaze"),
        ):
            D = np.array([A[f"{a}/{s}"] - A[f"{b}/{s}"] for s in N])
            d = D.mean(0)
            o["diff"][f"{a} - {b}"] = dict(
                mean=float(d.mean()),
                ci=list(map(float, np.quantile(d[I].mean(1), [0.025, 0.975]))),
                families_positive=int((d > 0).sum()),
                family_seed_positive=int((D > 0).sum()),
            )
        # how often does the order of the four methods differ from the main order, over 10 templates x 3 seeds
        o["order_lookback_first_of_three"] = int(
            sum(
                A[f"LookBack/{s}"][j] > max(A[f"Paragraph/{s}"][j], A[f"No gaze/{s}"][j])
                for s in N
                for j in range(10)
            )
        )
        out[z] = o
    out["visits"] = {
        z: dict(
            false=sum(r["v"][z][0] for r in Z) / max(1, sum(r["v"][z][1] for r in Z)),
            lost=sum(r["v"][z][2] for r in Z) / max(1, sum(r["v"][z][3] for r in Z)),
        )
        for z in Z[0]["v"]
    }
    return out


def setlay(nm):
    R.G.clear()
    R.L = {d: [[x[:2] for x in v] for v in o] for d, o in LM["w620" if nm == "orig" else nm].items()}
    for d in R.D.values():
        n = len(d["par"])
        d.setdefault("par0", d["par"])
        d["par"] = [0] * n if nm == "one" else [i // 2 for i in range(n)] if nm == "two" else d["par0"]


def run(P, reps=100, lay="orig", keep=False):
    setlay(lay)
    J = [(d, k, P) for d in R.D if R.D[d]["split"] == "test" for k in range(reps)]
    with mp.Pool(20) as p:
        Z = p.map(one, J, chunksize=25)
    return (summ(Z), Z) if keep else summ(Z)


if __name__ == "__main__":
    res = {}
    s, Z = run(dict(targets=("s100", "s200", "s300", "phrase")), keep=True)
    res["target"] = s
    json.dump(Z, open("results/sessions_main.json", "w"))
    chk = {m: s["s200"]["recall"][m][0] for m in s["s200"]["recall"] if "(" not in m}
    ref = {
        m: float(np.mean([OLD["main"]["policies"][f"{o}/{n}"]["recall"] for n in N]))
        for m, o in (
            ("No gaze", "Task only"),
            ("Paragraph", "Paragraph"),
            ("LookBack", "LookBack"),
            ("Error-aware", "Error-aware"),
        )
    }
    print("CHECK new", chk, "\nCHECK old", ref)
    assert all(abs(chk[m] - ref[m]) < 1e-9 for m in ref)
    res["offset"] = {e: run(dict(err=e)) for e in (0, 0.5, 1, 1.5, 2, 3)}
    print("offset done", flush=True)
    res["drift"] = {e: run(dict(drift=e)) for e in (0, 1, 2, 3)}
    print("drift done", flush=True)
    res["task"] = {e: run(dict(task=e)) for e in (0, 0.25, 0.5, 0.75)}
    res["layout"] = {l: run({}, lay=l) for l in ("w360", "orig", "w900", "one", "two")}
    json.dump(res, open("results/replay_more.json", "w"))
    print("MORE DONE")
