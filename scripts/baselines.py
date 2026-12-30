import json, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

P = [json.loads(l) for l in open("data/pairs.jsonl")]
R = [json.loads(l) for l in open("data/replay_pairs.jsonl")]
NEG = set(
    "no not never nobody without unnecessary prohibited forbidden closed shut skip refused rejected optional locked cannot".split()
)


def nt(s):
    def f(m):
        h = int(m[1]) % 12 + (12 if m[3] == "p" else 0) if m[3] else int(m[1])
        return f"T{h:02d}{m[2]}"

    return re.sub(r"(\d{1,2}):(\d\d)(?: ([ap])\.m\.)?", f, s)


def vals(s):
    s = nt(s)
    v = dict(
        time=set(re.findall(r"T\d{4}", s)),
        dur=set(re.findall(r"(\d+) minutes", s)),
        place=set(re.findall(r"(?:Bay|Line|Dock|Cell) \d+", s)),
        who=set(re.findall(r"M[rs]s?\. \w+", s)),
        code=set(re.findall(r"\b[A-Z]{2}-\d+", s)),
        amount=set(re.findall(r"\d+ (?:Nm|°C|kg|mm/s|m/min)", s)),
    )
    r = re.sub(
        r"T\d{4}|\d+ minutes|(?:Bay|Line|Dock|Cell) \d+|[A-Z]{2}-\d+|\d+ (?:Nm|°C|kg|mm/s|m/min)", "", s
    )
    v["count"] = set(re.findall(r"\d+", r))
    v["neg"] = {w for w in re.findall(r"\w+", s.lower()) if w in NEG}
    return v


def changed(p):
    a, b = vals(p["before"]), vals(p["after"])
    return {k for k in a if a[k] != b[k]}


def detector(p):
    return float(bool(changed(p)))


def qtype(q):  # written from the training questions only
    q = q.lower()
    if re.search(r"how many|number of (locks|units|pallets|people)", q):
        return {"count"}
    if re.search(r"how (hot|heavy|fast|tight)|torque|temperature|weigh|speed", q):
        return {"amount"}
    if re.match(r"when|at what time", q) or "time" in q.split() or q.endswith("time?"):
        return {"time", "dur"}
    if re.match(r"who|which (technician|operator|person)", q):
        return {"who"}
    if re.search(r"where|which (bay|line|dock|cell)|in which|location", q):
        return {"place"}
    if re.match(r"is|do|may|can|must|has", q):
        return {"neg"}
    return {"code"}


def words(s):
    return {w[:5] for w in re.findall(r"[a-z]{4,}", s.lower())}


def rules(p):
    t = qtype(p["question"])
    c = changed(p)
    if t == {"neg"}:
        return float(
            "neg" in c
            or (
                p["before"] != p["after"]
                and not c
                and len(words(p["before"]) ^ words(p["after"])) > 2
                and bool(words(p["question"]) & words(p["before"] + p["after"]))
            )
        )
    if t == {"time", "dur"} and c & t:
        return 1.0 if "time" in c or words(p["question"]) & words(p["after"] + p["before"]) else 0.6
    return float(bool(c & t))


if __name__ == "__main__":
    f = lambda p: (
        p["question"]
        + " || "
        + " ".join("B_" + w for w in p["before"].split())
        + " "
        + " ".join("A_" + w for w in p["after"].split())
        + " "
        + " ".join(
            "X_" + w
            for w in set(re.findall(r"\w+", p["before"].lower()))
            ^ set(re.findall(r"\w+", p["after"].lower()))
        )
        + " "
        + " ".join(f"Q{k}_C{c}" for k in [p["question"].split()[0]] for c in changed(p))
    )
    tr = [p for p in P if p["split"] == "train"]
    V = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"\S+")
    X = V.fit_transform(map(f, tr))
    best = max(
        (
            (
                lambda m: (
                    m.score(
                        V.transform(map(f, [p for p in P if p["split"] == "dev"])),
                        [p["label"] for p in P if p["split"] == "dev"],
                    ),
                    C,
                    m,
                )
            )(LogisticRegression(C=C, max_iter=2000).fit(X, [p["label"] for p in tr]))
            for C in (0.3, 1, 3, 10, 30)
        ),
        key=lambda z: z[0],
    )
    m = best[2]
    out = {}
    for n, S in (("pairs", [p for p in P if p["split"] != "train"]), ("replay", R)):
        out[n] = dict(
            detector={p["id"]: detector(p) for p in S},
            rules={p["id"]: rules(p) for p in S},
            tfidf=dict(zip([p["id"] for p in S], m.predict_proba(V.transform(map(f, S)))[:, 1].tolist())),
        )
    json.dump(out, open("results/baselines.json", "w"))
    from sklearn.metrics import f1_score

    for k in out["pairs"]:
        for sp in ("dev", "test"):
            S = [p for p in P if p["split"] == sp]
            print(
                k,
                sp,
                round(
                    f1_score(
                        [p["label"] for p in S], [out["pairs"][k][p["id"]] > 0.5 for p in S], average="macro"
                    ),
                    3,
                ),
            )
