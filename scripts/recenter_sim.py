"""Recentering baseline in the original simulator: the same sessions as adaptive_sim.py, seen again after the gaze has been shifted
so that the middle of its observed range lies on the middle of the text. Uses only what is known at the review point.
python scripts/recenter_sim.py dev test fresh"""

import json, sys, zlib, numpy as np, multiprocessing as mp
import adaptive_sim as A, replay as R, replay_more as RM

LH = R.LH
NAMES = A.NAMES
# y: vertical shift only (as asked for), xy: both directions; mm: lowest and highest sample, q: 5% and 95% quantiles
VAR = ("y_mm", "y_q", "xy_mm", "xy_q")
COND = {
    **{k: A.COND[k] for k in ("0", "0.5", "1", "2", "3", "drift", "loss", "away")},
    "part": dict(part=1),
    "2drift": dict(err=2, drift=2),
    "2part": dict(err=2, part=1),
    "2away": dict(err=2, away=0.25),
    "2loss": dict(err=2, block=0.3),
}


def middle(did, v):
    a = R.geo(did)[v][0]
    yc = (a[:, 1] + a[:, 3]) / 2
    return (a[:, 0].min() + a[:, 2].max()) / 2, (yc.min() + yc.max()) / 2


def shift(did, ver, x, y, how):
    """how far the observed range is from the text, relative to the version on the screen at each sample"""
    if not len(x):
        return 0.0, 0.0
    c = np.array([middle(did, v) for v in range(11)])[ver]
    dx, dy = x - c[:, 0], y - c[:, 1]
    f = (
        (lambda a: (a.min() + a.max()) / 2)
        if how.endswith("mm")
        else (lambda a: (np.quantile(a, 0.05) + np.quantile(a, 0.95)) / 2)
    )
    return (f(dx) if how.startswith("xy") else 0.0), f(dy)


def features(did, ver, x, y, t, ed, last, plast, cnt, gone, cand, TX):  # as in adaptive_sim.one
    d = R.D[did]
    n = len(d["par"])
    zero = np.zeros(n)
    E = {
        z: R.dw(ver, x, y, did, t, ed, m, l, plast)
        for z, m, l in (("s", "st", last), ("p", "par", last), ("b", "st", zero))
    }
    soft = R.dw(ver, x, y, did, t, ed, "st", last, plast, LH)
    for z in ("s", "p"):
        E[z][gone] = 0
    near = np.full(n, 99.0)
    cn = np.zeros((3, n))
    off = 0
    for v in np.unique(ver):
        m = ver == v
        B, S, _, _ = R.geo(did)[v]
        z = R.dist(x[m], y[m], B) / LH
        off += (z.min(1) > 0.5).sum()
        tt = t[m]
        for i in cand:
            c = S == i
            if c.any():
                w = z[tt >= last[i]][:, c]
                if len(w):
                    w = w.min(1)
                    near[i] = min(near[i], w.min())
                    for j in range(3):
                        cn[j, i] += (w <= j + 1).sum() / 50
    dt = np.diff(t)
    dy = np.abs(np.diff(y))[dt < 0.03] / LH
    spread = np.median(dy) if len(dy) else 1.0
    F = []
    B, S, _, _ = R.geo(did)[10]
    for i in cand:
        r = B[S == i]
        F.append(
            [
                E["s"][i],
                E["p"][i],
                soft[i],
                cn[0, i],
                cn[1, i],
                cn[2, i],
                min(near[i], 10),
                max(E["b"][i] - E["s"][i], 0),
                90 - last[i],
                cnt[i],
                gone[i],
                0 if gone[i] else (r[:, 2] - r[:, 0]).sum() / 620,
                0 if gone[i] else (r[0, 1] - 20) / LH,
                sum(p == d["par"][i] for p in d["par"]),
                len(cand),
                (t >= last[i]).sum() / 50 / (90 - last[i]),
                len(t) / 4500,
                spread,
                off / max(1, len(t)),
            ]
        )
    return np.array(F, "f4").reshape(-1, len(NAMES))


def one(a):
    did, k, P = a
    P = {**R.BASE, "drift": 0, "block": 0, "away": 0, "part": 0, **P}
    d = R.D[did]
    n = len(d["par"])
    rng, ed, T, X, Y = R.truth(did, k, P)
    TX = list(zip(*d["texts"]))
    last = np.zeros(n)
    cnt = np.zeros(n)
    plast = {p: 0.0 for p in set(d["par"])}
    for i in range(n):
        for v in range(1, 11):
            if TX[i][v] != TX[i][v - 1]:
                last[i] = ed[v - 1]
                cnt[i] += 1
                plast[d["par"][i]] = max(plast[d["par"][i]], ed[v - 1])
    ver = np.searchsorted(ed, T, side="right")
    if P["part"]:  # the reader never gets below the middle of the page; those looks do not take place
        half = np.array([middle(did, v)[1] for v in range(11)])[ver]
        m = Y <= half
        T, X, Y, ver = T[m], X[m], Y[m], ver[m]
    sec = R.dw(ver, X, Y, did, T, ed, "st", last, plast)
    q = list(rng.choice(list("tgpwcnqy"), 3, replace=False))
    cand = R.M[did]["cand"]
    rel = R.M[did]["rel"]
    y0 = [bool(set(rel[str(i)]) & set(q)) and sec[i] < 0.2 for i in cand]
    th = rng.uniform(0, 2 * np.pi)
    o = P["err"] * LH
    keep = rng.random(len(T)) > P["drop"]
    x = X + o * np.cos(th) + rng.normal(0, P["jit"] * LH, len(T))
    y = Y + o * np.sin(th) + rng.normal(0, P["jit"] * LH, len(T))
    if P["drift"]:
        a2 = np.random.default_rng([zlib.crc32(did.encode()), k, 7]).uniform(0, 2 * np.pi)
        x = x + P["drift"] * LH * T / 90 * np.cos(a2)
        y = y + P["drift"] * LH * T / 90 * np.sin(a2)
    if P["away"]:
        g = np.random.default_rng([zlib.crc32(did.encode()), k, 17])
        full = np.zeros(4500, bool)
        full[np.minimum((T * 50).astype(int), 4499)] = True
        need, at = int(P["away"] * len(T)), []
        for _ in range(5000):
            if 15 * len(at) >= need:
                break
            c = int(g.uniform(0, 4485))
            if not full[c : c + 15].any():
                full[c : c + 15] = True
                at.append((c, g.uniform(0, 660), g.uniform(0, 330)))
        if at:
            e = np.concatenate([np.arange(c, c + 15) / 50 for c, _, _ in at])
            j = g.normal(0, P["jit"] * LH, (2, len(e)))
            x = np.concatenate([x, np.repeat([a[1] for a in at], 15) + j[0]])
            y = np.concatenate([y, np.repeat([a[2] for a in at], 15) + j[1]])
            T = np.concatenate([T, e])
            keep = np.concatenate([keep, g.random(len(e)) > P["drop"]])
            u = np.argsort(T, kind="stable")
            T, x, y, keep = T[u], x[u], y[u], keep[u]
            ver = np.searchsorted(ed, T, side="right")
    if P["block"]:
        g = np.random.default_rng([zlib.crc32(did.encode()), k, 11])
        m = np.zeros(4500, bool)
        while m.mean() < P["block"]:
            s = int(g.uniform(0, 4500))
            m[s : s + int(g.uniform(50, 200))] = True
        keep &= ~m[np.minimum((T * 50).astype(int), 4499)]
    t, x, y, ver = T[keep], x[keep], y[keep], ver[keep]
    gone = np.array([z[10] is None for z in TX])
    f = lambda x, y: features(did, ver, x, y, t, ed, last, plast, cnt, gone, cand, TX)
    O = [f(x, y)]
    S = []
    for h in VAR:
        sx, sy = shift(did, ver, x, y, h)
        O.append(f(x - sx, y - sy))
        S.append((sx / LH, sy / LH))
    p = [[max(R.Sc[f"main_{s}"][f"{did}|{i}|{z}"] for z in q) for s in A.SEED] for i in cand]
    return (
        np.stack(O),
        np.array(p, "f8").reshape(-1, 3),
        np.array(y0, bool),
        last[cand],
        np.array(S),
        (P["err"] * np.cos(th), P["err"] * np.sin(th)),
    )


def make(split, cond):
    docs = [d for d in R.D if R.D[d]["split"] == split]
    J = [(d, k, COND[cond]) for d in docs for k in range(100)]
    with mp.Pool(26) as p:
        Z = p.map(one, J, chunksize=25)
    fams = sorted({R.D[d]["family"] for d in docs})
    X = np.concatenate([z[0] for z in Z], 1)
    y = np.concatenate([z[2] for z in Z])
    same = ""
    try:
        o = np.load(f"data/adaptive_{split}_{cond}.npz")
        assert (
            np.array_equal(o["X"], X[0])
            and np.array_equal(o["y"], y)
            and np.array_equal(o["p"], np.concatenate([z[1] for z in Z]))
        )
        same = "same sessions as before"
    except FileNotFoundError:
        pass
    np.savez_compressed(
        f"data/recenter_{split}_{cond}.npz",
        X=X[0],
        XR=X[1:],
        p=np.concatenate([z[1] for z in Z]),
        y=y,
        last=np.concatenate([z[3] for z in Z]),
        session=np.repeat(np.arange(len(Z)), [len(z[2]) for z in Z]),
        doc=np.repeat(np.arange(len(docs)), 100),
        fam=np.array([fams.index(R.D[d]["family"]) for d in docs]).repeat(100),
        docs=docs,
        fams=fams,
        shift=np.array([z[4] for z in Z]),
        true=np.array([z[5] for z in Z]),
    )
    e = np.array([z[4] for z in Z])[:, 0, 1] - np.array([z[5] for z in Z])[:, 1]
    print(
        split,
        cond,
        len(Z),
        "with target",
        sum(z[2].any() for z in Z),
        same,
        "| vertical error left, median and 90% (lines)",
        np.round(np.quantile(abs(e), [0.5, 0.9]), 2),
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        for c in ("0.5", "2") if s == "dev" else COND:
            make(s, c)
    print("RECENTER SIM DONE")
