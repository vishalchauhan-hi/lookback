"""Simulated sessions for Adaptive LookBack: for every changed sentence the inputs a real system could observe, and the label for training and tests.
python scripts/adaptive_sim.py train dev test   (or: fresh, only once, at the end)"""

import json, sys, zlib, numpy as np, multiprocessing as mp
import replay as R, replay_more as RM

for d in json.load(open("data/docs_adaptive.json")):
    R.D[d["id"]] = d
R.L.update(json.load(open("data/layout_adaptive.json")))
R.M.update(json.load(open("data/adaptive_meta.json")))
SEED = (17, 29, 43)
import os

for s in SEED:
    if os.path.exists(f"results/adaptive_scores_{s}.json"):
        R.Sc[f"main_{s}"].update(json.load(open(f"results/adaptive_scores_{s}.json")))
LH = R.LH
# inputs per changed sentence (the task score is added per classifier)
NAMES = [
    "sentence_s",
    "paragraph_s",
    "soft_s",
    "near1_s",
    "near2_s",
    "near3_s",
    "nearest",
    "before_s",
    "since_edit",
    "n_edits",
    "deleted",
    "length",
    "line",
    "in_paragraph",
    "n_changed",
    "cover_since",
    "cover_all",
    "spread",
    "off_text",
]
COND = {
    "0": dict(err=0),
    "0.5": {},
    "1": dict(err=1),
    "2": dict(err=2),
    "3": dict(err=3),
    "drift": dict(drift=2),
    "loss": dict(block=0.3),
    "task": dict(task=0.5),
    "away": dict(away=0.25),
}


def mix(did, k):
    g = np.random.default_rng([zlib.crc32(did.encode()), k, 13])
    return dict(
        err=g.uniform(0, 3),
        drift=g.uniform(0, 3) * (g.random() < 0.3),
        jit=g.uniform(0.1, 0.3),
        drop=g.uniform(0, 0.2),
        block=g.uniform(0.1, 0.5) * (g.random() < 0.3),
        task=g.uniform(0, 0.75) * (g.random() < 0.5),
    )


def one(a):
    did, k, P = a
    P = {**R.BASE, "drift": 0, "task": 0, "block": 0, "away": 0, **(mix(did, k) if P == "mix" else P)}
    d = R.D[did]
    n = len(d["par"])
    if P["task"]:
        rng, ed, T, X, Y, q = RM.truth_task(did, k, P)
    else:
        rng, ed, T, X, Y = R.truth(did, k, P)
        q = None
    TX = list(zip(*d["texts"]))
    last = np.zeros(n)
    cnt = np.zeros(n)
    plast = {p: 0.0 for p in set(d["par"])}
    zero = np.zeros(n)
    for i in range(n):
        for v in range(1, 11):
            if TX[i][v] != TX[i][v - 1]:
                last[i] = ed[v - 1]
                cnt[i] += 1
                plast[d["par"][i]] = max(plast[d["par"][i]], ed[v - 1])
    ver = np.searchsorted(ed, T, side="right")
    sec = R.dw(ver, X, Y, did, T, ed, "st", last, plast)
    if q is None:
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
    if P["away"]:  # looks of 0.3 s at random places of the page, in moments without a look at the text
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
    if P["block"]:  # blocks of 1 to 4 s without samples until the wanted share of the session is lost
        g = np.random.default_rng([zlib.crc32(did.encode()), k, 11])
        m = np.zeros(4500, bool)
        while m.mean() < P["block"]:
            s = int(g.uniform(0, 4500))
            m[s : s + int(g.uniform(50, 200))] = True
        keep &= ~m[np.minimum((T * 50).astype(int), 4499)]
    t, x, y, ver = T[keep], x[keep], y[keep], ver[keep]
    gone = np.array([z[10] is None for z in TX])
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
        A, S, _, _ = R.geo(did)[v]
        z = R.dist(x[m], y[m], A) / LH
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
    A, S, _, _ = R.geo(did)[10]
    for i in cand:
        r = A[S == i]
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
    p = [[max(R.Sc[f"main_{s}"][f"{did}|{i}|{z}"] for z in q) for s in SEED] for i in cand]
    return (
        np.array(F, "f4").reshape(-1, len(NAMES)),
        np.array(p, "f8").reshape(-1, 3),
        np.array(y0, bool),
        last[cand],
        np.array(cand),
    )


def make(split, reps, cond):
    docs = [d for d in R.D if R.D[d]["split"] == split]
    J = [(d, k, "mix" if cond == "mix" else COND[cond]) for d in docs for k in range(reps)]
    with mp.Pool(26) as p:
        Z = p.map(one, J, chunksize=25)
    fams = sorted({R.D[d]["family"] for d in docs})
    np.savez_compressed(
        f"data/adaptive_{split}_{cond}.npz",
        X=np.concatenate([z[0] for z in Z]),
        p=np.concatenate([z[1] for z in Z]),
        y=np.concatenate([z[2] for z in Z]),
        last=np.concatenate([z[3] for z in Z]),
        item=np.concatenate([z[4] for z in Z]),
        session=np.repeat(np.arange(len(Z)), [len(z[2]) for z in Z]),
        doc=np.repeat(np.arange(len(docs)), reps),
        fam=np.array([fams.index(R.D[d]["family"]) for d in docs]).repeat(reps),
        docs=docs,
        fams=fams,
    )
    print(split, cond, len(Z), "sessions", sum(z[2].any() for z in Z), "with target", flush=True)


if __name__ == "__main__":
    only = [a[1:] for a in sys.argv[1:] if a[0] == "+"]
    for s in [a for a in sys.argv[1:] if a[0] != "+"]:
        if s == "train":
            make("train", 200, "mix")
        else:
            if s == "dev" and not only:
                make("dev", 100, "mix")
            for c in only or COND:
                make(s, 100, c)
    print("SIM DONE", sys.argv[1:])
