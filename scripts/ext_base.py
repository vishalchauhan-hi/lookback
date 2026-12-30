import json, baselines as b

P = [json.loads(l) for l in open("data/pairs.jsonl")]
X = [json.loads(l) for l in open("data/external.jsonl")]
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

src = open("scripts/baselines.py").read()
f = eval(re.search(r"f=(lambda p:.*)", src)[1], {**vars(b)})
tr = [p for p in P if p["split"] == "train"]
V = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"\S+")
A = V.fit_transform(map(f, tr))
D = [p for p in P if p["split"] == "dev"]
m = max(
    (LogisticRegression(C=C, max_iter=2000).fit(A, [p["label"] for p in tr]) for C in (0.3, 1, 3, 10, 30)),
    key=lambda m: m.score(V.transform(map(f, D)), [p["label"] for p in D]),
)
json.dump(
    dict(
        rules={p["id"]: b.rules(p) for p in X},
        detector={p["id"]: b.detector(p) for p in X},
        tfidf=dict(zip([p["id"] for p in X], m.predict_proba(V.transform(map(f, X)))[:, 1].tolist())),
    ),
    open("results/ext_base.json", "w"),
)
