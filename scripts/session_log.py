"""Writes, for every simulated test session, the targets and the full ranked list of every method, at offsets of half a line and two lines."""

import gzip, json, numpy as np, multiprocessing as mp
import replay as R

OLD = json.load(open("results/replay.json"))
THR = OLD["thr"]
TAU = OLD["tau"]
SC = ["main_17", "main_29", "main_43", "rules"]


def rank(did, q, E, soft, last, thr=THR, tau=TAU, sc=SC):
    """ranked statement numbers per method; E: recorded seconds per tracker"""
    cand = R.M[did]["cand"]
    tie = {i: last[i] / 1e6 for i in cand}
    o = {}
    h = 0.2
    srt = lambda ids, key: [int(i) for i in sorted(ids, key=key, reverse=True)]
    o["Recency"] = srt(cand, lambda i: last[i])
    o["Gaze only"] = srt(cand, lambda i: (E["LookBack"][i] < h, last[i]))
    for s in sc:
        p = {i: max(R.Sc[s][f"{did}|{i}|{z}"] for z in q) for i in cand}
        ok = [i for i in cand if p[i] >= thr[s]]
        o[f"No gaze/{s}"] = srt(ok, lambda i: p[i] + tie[i])
        for z in E:
            o[f"{z}/{s}"] = srt(ok, lambda i: (E[z][i] < h, p[i] + tie[i]))
            o[f"{z}, visited hidden/{s}"] = srt([i for i in ok if E[z][i] < h], lambda i: p[i] + tie[i])
        if soft is not None:
            o[f"Error-aware/{s}"] = srt(ok, lambda i: p[i] * np.exp(-soft[i] / tau) + tie[i])
    return o


def edits(did, ed):
    d = R.D[did]
    n = len(d["par"])
    TX = list(zip(*d["texts"]))
    last = np.zeros(n)
    plast = {p: 0.0 for p in set(d["par"])}
    for i in range(n):
        for v in range(1, 11):
            if TX[i][v] != TX[i][v - 1]:
                last[i] = ed[v - 1]
                plast[d["par"][i]] = max(plast[d["par"][i]], ed[v - 1])
    return last, plast, np.array([TX[i][10] is None for i in range(n)])


def one(a):
    did, k, err = a
    P = {**R.BASE, "err": err}
    d = R.D[did]
    n = len(d["par"])
    rng, ed, T, X, Y = R.truth(did, k, P)
    last, plast, gone = edits(did, ed)
    ver = np.searchsorted(ed, T, side="right")
    zero = np.zeros(n)
    sec = R.dw(ver, X, Y, did, T, ed, "st", last, plast)
    q = list(rng.choice(list("tgpwcnqy"), 3, replace=False))
    rel = R.M[did]["rel"]
    need = [int(i) for i in R.M[did]["cand"] if set(rel[str(i)]) & set(q)]
    tgt = [i for i in need if sec[i] < 0.2]
    th = rng.uniform(0, 2 * np.pi)
    o = err * R.LH
    keep = rng.random(len(T)) > P["drop"]
    x = X + o * np.cos(th) + rng.normal(0, P["jit"] * R.LH, len(T))
    y = Y + o * np.sin(th) + rng.normal(0, P["jit"] * R.LH, len(T))
    t, x, y, ver = T[keep], x[keep], y[keep], ver[keep]
    sig = max(err / 2**0.5, 0.05) * R.LH + P["jit"] * R.LH
    E = dict(
        LookBack=R.dw(ver, x, y, did, t, ed, "st", last, plast),
        Paragraph=R.dw(ver, x, y, did, t, ed, "par", last, plast),
        Position=R.dw(ver, x, y, did, t, ed, "st", zero, plast),
    )
    for z in E:
        E[z][gone] = 0
    return dict(
        doc=did,
        template=d["family"],
        session=k,
        offset=err,
        questions="".join(q),
        needed=need,
        targets=tgt,
        ranked=rank(did, q, E, R.dw(ver, x, y, did, t, ed, "st", last, plast, sig), last),
    )


if __name__ == "__main__":
    J = [(d, k, e) for e in (0.5, 2) for d in R.D if R.D[d]["split"] == "test" for k in range(100)]
    with mp.Pool(20) as p, gzip.open("results/session_log.jsonl.gz", "wt") as f:
        for r in p.imap(one, J, chunksize=25):
            f.write(json.dumps(r) + "\n")
    print("SESSION LOG DONE", len(J))
