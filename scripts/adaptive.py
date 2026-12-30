"""Adaptive LookBack: training, choice of settings on development documents, tests. python scripts/adaptive.py fit | test SPLIT"""

import json, pickle, sys, time, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from adaptive_sim import NAMES, COND, SEED

THR = json.load(open("results/replay.json"))["thr"]
LOG = [
    "sentence_s",
    "paragraph_s",
    "soft_s",
    "near1_s",
    "near2_s",
    "near3_s",
    "before_s",
    "nearest",
    "since_edit",
]
GROUP = dict(
    gaze=["sentence_s", "paragraph_s", "soft_s", "near1_s", "near2_s", "near3_s", "nearest", "before_s"],
    surroundings=["paragraph_s", "soft_s", "near1_s", "near2_s", "near3_s", "nearest"],
    quality=["cover_since", "cover_all", "spread", "off_text"],
    edit_and_text=["since_edit", "n_edits", "deleted", "length", "line", "in_paragraph", "n_changed"],
    task=["task"],
)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(split, cond):
    z = dict(np.load(f"data/adaptive_{split}_{cond}.npz", allow_pickle=False))
    S = len(z["doc"])
    c = np.bincount(z["session"], minlength=S)
    st = np.concatenate([[0], np.cumsum(c)[:-1]])
    z["col"] = np.arange(len(z["y"])) - st[z["session"]]
    z["S"] = S
    z["M"] = int(c.max())
    z["nt"] = np.bincount(z["session"], z["y"], minlength=S)
    return z


def inputs(z, s, drop=()):
    X = z["X"].astype("f8").copy()
    for n in LOG:
        X[:, NAMES.index(n)] = np.log1p(5 * X[:, NAMES.index(n)])
    p = np.clip(z["p"][:, s], 1e-5, 1 - 1e-5)
    X = np.column_stack([X, np.log(p / (1 - p)), z["p"][:, s]])
    cols = NAMES + ["task", "task"]
    return X[:, [c not in drop for c in cols]]


class Net(torch.nn.Module):
    def __init__(s, n):
        super().__init__()
        s.f = torch.nn.Sequential(
            torch.nn.Linear(n, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 1),
        )

    def forward(s, x):
        return s.f(x)[:, 0]


def fit(tr, dv, s, drop=()):
    torch.manual_seed(SEED[s])
    X, V = inputs(tr, s, drop), inputs(dv, s, drop)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    X, V = T((X - mu) / sd), T((V - mu) / sd)
    y, yv = T(tr["y"]), T(dv["y"])
    m = Net(X.shape[1]).to(dev)
    o = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    best = 9
    bad = 0
    B = 4096
    t = time.time()
    L = torch.nn.functional.binary_cross_entropy_with_logits
    for ep in range(60):
        m.train()
        for i in torch.randperm(len(X), device=dev).split(B):
            o.zero_grad()
            L(m(X[i]), y[i]).backward()
            o.step()
        m.eval()
        with torch.no_grad():
            v = L(m(V), yv).item()
        if v < best - 1e-5:
            best = v
            bad = 0
            w = {k: q.detach().cpu().clone() for k, q in m.state_dict().items()}
            e = ep
        else:
            bad += 1
            if bad == 8:
                break
    return dict(w=w, mu=mu, sd=sd, drop=list(drop), dev_loss=best, epoch=e, seconds=time.time() - t)


def prob(f, z, s):
    m = Net(len(f["mu"])).to(dev)
    m.load_state_dict(f["w"])
    m.eval()
    with torch.no_grad():
        return (
            torch.sigmoid(
                m(
                    torch.tensor(
                        (inputs(z, s, f["drop"]) - f["mu"]) / f["sd"], dtype=torch.float32, device=dev
                    )
                )
            )
            .cpu()
            .numpy()
        )


def top2(z, key, ok):
    """positions of the at most two items shown per session: (sessions x 2) hit, shown, key"""
    K = np.full((z["S"], max(2, z["M"])), -np.inf)
    K[z["session"][ok], z["col"][ok]] = key[ok]
    Y = np.zeros(K.shape, bool)
    Y[z["session"], z["col"]] = z["y"]
    i = np.argsort(-K, 1, kind="stable")[:, :2]
    k = np.take_along_axis(K, i, 1)
    sh = np.isfinite(k)
    return np.take_along_axis(Y, i, 1) & sh, sh, k, i


def per_template(z, hit, sh):
    """per template: recall (mean over documents of the mean over sessions), and the counts for everything else"""
    F = len(z["fams"])
    nt = z["nt"]
    h = hit.sum(1)
    n = sh.sum(1)
    w = nt > 0
    D = len(z["docs"])
    r = np.bincount(z["doc"][w], h[w] / nt[w], D) / np.maximum(1, np.bincount(z["doc"][w], minlength=D))
    has = np.bincount(z["doc"][w], minlength=D) > 0
    fd = z["fam"][:: z["S"] // D]
    rec = np.bincount(fd[has], r[has], F) / np.bincount(fd[has], minlength=F)
    b = lambda v: np.bincount(z["fam"], v, F)
    return dict(
        rec=rec,
        empty=b((~w) & (n > 0)),
        none=b(~w),
        hit=b(h),
        shown=b(n),
        miss=b(nt - h),
        ses=b(np.ones(z["S"])),
    )


def stats(q, I=None):
    a = lambda k: q[k][I] if I is not None else q[k][None]
    s = lambda k: a(k).sum(1)
    tp, fp, fn = s("hit"), s("shown") - s("hit"), s("miss")
    return dict(
        recall=a("rec").mean(1),
        unnecessary=s("empty") / s("none"),
        precision=tp / np.maximum(1, s("shown")),
        items=s("shown") / s("ses"),
        f2=5 * tp / (5 * tp + 4 * fn + fp),
    )


tie = lambda z: z["last"] / 1e6


def base(z, s, name, h=0.2, u=9.0):
    p = z["p"][:, s]
    ok = p >= THR[f"main_{SEED[s]}"]
    g = z["X"][:, NAMES.index("sentence_s")] + 1e-6
    gp = z["X"][:, NAMES.index("paragraph_s")] + 1e-6
    key = p + tie(z)
    if name == "No gaze":
        return top2(z, key, ok)
    if name == "Paragraph":
        return top2(z, key + 10 * (gp < 0.2), ok)
    if name == "Visited hidden":
        return top2(z, key, ok & (g < 0.2))
    if name == "Rule":
        ok = ok & ((g < h) | (z["X"][:, NAMES.index("off_text")] > u))
    return top2(z, key + 10 * (g < 0.2), ok)


HS = (0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 99.0)
US = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 1.0)
TH = np.concatenate([np.arange(0.005, 0.1, 0.005), np.arange(0.1, 0.96, 0.01)])


def cut(t, c):
    h, sh, k, i = t
    sh = sh & (k >= c)
    return h & sh, sh


def choose(opts, D, s, lb):
    """fewest unnecessary lists at 0.5 and 2 lines with recall at most 2 points below LookBack at both"""
    best = None
    for o, f in opts:
        v = [stats(per_template(D[c], *f(D[c], c))) for c in ("0.5", "2")]
        if all(v[j]["recall"][0] >= lb[j] - 0.02 for j in (0, 1)):
            u = np.mean([x["unnecessary"][0] for x in v])
            if best is None or u < best[0] - 1e-12:
                best = (
                    float(u),
                    o,
                    [float(x["recall"][0]) for x in v],
                    [float(x["unnecessary"][0]) for x in v],
                )
    return best


def do_fit():
    tr, dv = load("train", "mix"), load("dev", "mix")
    D = {c: load("dev", c) for c in COND}
    M = dict(net=[], log=[], theta={}, rule=[], abl={})
    print("items", len(tr["y"]), "share of targets", tr["y"].mean(), flush=True)
    for s in range(3):
        lb = [stats(per_template(D[c], *base(D[c], s, "LookBack")[:2]))["recall"][0] for c in ("0.5", "2")]
        f = fit(tr, dv, s)
        M["net"].append(f)

        def pick(P):
            t2 = {c: top2(D[c], P[c], np.ones(len(P[c]), bool)) for c in ("0.5", "2")}
            return choose([(float(c0), lambda z, c, c0=c0: cut(t2[c], c0)) for c0 in TH], D, s, lb)

        M["theta"].setdefault("net", []).append(pick({c: prob(f, D[c], s) for c in ("0.5", "2")}))
        X = inputs(tr, s)
        l = LogisticRegression(max_iter=2000).fit((X - f["mu"]) / f["sd"], tr["y"])
        l = dict(coef=l.coef_[0], b=float(l.intercept_[0]), mu=f["mu"], sd=f["sd"])
        M["log"].append(l)
        M["theta"].setdefault("log", []).append(pick({c: lprob(l, D[c], s) for c in ("0.5", "2")}))
        M["rule"].append(
            choose(
                [((h, u), lambda z, c, h=h, u=u: base(z, s, "Rule", h, u)[:2]) for h in HS for u in US],
                D,
                s,
                lb,
            )
        )
        for g, dr in GROUP.items():
            a = fit(tr, dv, s, dr)
            a["theta"] = pick({c: prob(a, D[c], s) for c in ("0.5", "2")})
            M["abl"].setdefault(g, []).append(a)
        print(
            SEED[s],
            "LookBack dev",
            [round(x, 4) for x in lb],
            "loss",
            round(f["dev_loss"], 4),
            "epoch",
            f["epoch"],
            round(f["seconds"]),
            "s | net",
            M["theta"]["net"][s],
            "| logistic",
            M["theta"]["log"][s],
            "| rule",
            M["rule"][s],
            "\n  ablation",
            {
                g: (
                    round(M["abl"][g][s]["dev_loss"], 4),
                    M["abl"][g][s]["theta"] and M["abl"][g][s]["theta"][3],
                )
                for g in GROUP
            },
            flush=True,
        )
    M["gb"] = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0
    pickle.dump(M, open("models/adaptive.pkl", "wb"))
    print("FIT DONE", M["gb"])


def lprob(l, z, s):
    return 1 / (1 + np.exp(-(((inputs(z, s) - l["mu"]) / l["sd"]) @ l["coef"] + l["b"])))


def ece(p, y, n=10):
    b = np.minimum((p * n).astype(int), n - 1)
    return float(
        sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(n) if (b == i).any())
    )


def policies(M, z, s, full=True):
    o = {n: base(z, s, n)[:2] for n in ("No gaze", "Paragraph", "LookBack", "Visited hidden")}
    a = np.ones(len(z["y"]), bool)
    P = prob(M["net"][s], z, s)
    Lp = lprob(M["log"][s], z, s)
    t = top2(z, P, a)
    o["Adaptive"] = cut(t, M["theta"]["net"][s][1])
    tl = top2(z, Lp, a)
    o["Logistic"] = cut(tl, M["theta"]["log"][s][1])
    o["Rule"] = base(z, s, "Rule", *M["rule"][s][1])[:2]
    if full:
        for g in GROUP:
            f = M["abl"][g][s]
            if f["theta"]:
                o["without " + g] = cut(top2(z, prob(f, z, s), a), f["theta"][1])
    return o, P, Lp, t, tl


def do_test(split):
    M = pickle.load(open("models/adaptive.pkl", "rb"))
    I = np.random.default_rng(7).integers(0, 10, (5000, 10))
    out = {}
    for c in COND:
        z = load(split, c)
        Q = {}
        cal = {}
        cur = {}
        for s in range(3):
            o, P, Lp, t, tl = policies(M, z, s)
            for n, v in o.items():
                Q.setdefault(n, []).append(per_template(z, *v))
            for n, v in (("Adaptive", P), ("Logistic", Lp), ("Task score", z["p"][:, s])):
                cal.setdefault(n, []).append(ece(v, z["y"]))
            for n, tt in (("Adaptive", t), ("Logistic", tl)):
                cur.setdefault(n, []).append(
                    [
                        [float(x["recall"][0]), float(x["unnecessary"][0])]
                        for x in (stats(per_template(z, *cut(tt, c0))) for c0 in TH)
                    ]
                )
        q = {
            n: {
                k: np.mean([stats(v, I)[k] for v in V], 0)
                for k in ("recall", "unnecessary", "precision", "items", "f2")
            }
            for n, V in Q.items()
        }
        m = {n: {k: [float(stats(v)[k][0]) for v in V] for k in q[n]} for n, V in Q.items()}
        ci = lambda v: list(map(float, np.quantile(v, [0.025, 0.975])))
        out[c] = dict(
            sessions=int(z["S"]),
            with_target=int((z["nt"] > 0).sum()),
            policy={
                n: {k: dict(mean=float(np.mean(m[n][k])), seeds=m[n][k], ci=ci(q[n][k])) for k in q[n]}
                for n in q
            },
            diff={
                n: {
                    k: dict(
                        mean=float(np.mean(m[n][k]) - np.mean(m["LookBack"][k])),
                        ci=ci(q[n][k] - q["LookBack"][k]),
                    )
                    for k in ("recall", "unnecessary", "precision", "f2")
                }
                for n in q
                if n != "LookBack"
            },
            calibration={n: float(np.mean(v)) for n, v in cal.items()},
            curve={n: np.mean(v, 0).tolist() for n, v in cur.items()},
        )
        print(
            split,
            c,
            out[c]["with_target"],
            {
                n: (
                    round(100 * v["recall"]["mean"], 1),
                    round(100 * v["unnecessary"]["mean"], 1),
                    round(100 * v["precision"]["mean"], 1),
                    round(v["items"]["mean"], 2),
                )
                for n, v in out[c]["policy"].items()
            },
            "ECE",
            {k: round(v, 3) for k, v in out[c]["calibration"].items()},
            flush=True,
        )
    json.dump(dict(cutoffs=TH.tolist(), **out), open(f"results/adaptive_{split}.json", "w"))
    print("TEST DONE", split)


if __name__ == "__main__":
    do_fit() if sys.argv[1] == "fit" else do_test(sys.argv[2])
