"""Baselines without a language model: change detector, question-aware rules, logistic regression.

python scripts/baselines.py         # results/baselines.json, ext_base.json and known_base.json
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from lookback.corpus import load_jsonl, save_json

NEGATIONS = set(
    "no not never nobody without unnecessary prohibited forbidden closed shut skip refused rejected "
    "optional locked cannot".split()
)
PLACE = r"(?:Bay|Line|Dock|Cell) \d+"
AMOUNT = r"\d+ (?:Nm|°C|kg|mm/s|m/min)"
PATTERNS = {
    "time": r"T\d{4}",
    "dur": r"(\d+) minutes",
    "place": PLACE,
    "who": r"M[rs]s?\. \w+",
    "code": r"\b[A-Z]{2}-\d+",
    "amount": AMOUNT,
}
OTHER_NUMBERS = rf"T\d{{4}}|\d+ minutes|{PLACE}|[A-Z]{{2}}-\d+|{AMOUNT}"


def with_plain_times(text: str) -> str:
    """09:30 and 9:30 a.m. both become T0930."""

    def plain(m: re.Match) -> str:
        hour = int(m[1])
        if m[3]:
            hour = hour % 12 + (12 if m[3] == "p" else 0)
        return f"T{hour:02d}{m[2]}"

    return re.sub(r"(\d{1,2}):(\d\d)(?: ([ap])\.m\.)?", plain, text)


def values(text: str) -> dict[str, set[str]]:
    """All values of each type in a text; a count is any number that is none of the other types."""
    text = with_plain_times(text)
    found = {name: set(re.findall(pattern, text)) for name, pattern in PATTERNS.items()}
    found["count"] = set(re.findall(r"\d+", re.sub(OTHER_NUMBERS, "", text)))
    found["neg"] = set(re.findall(r"\w+", text.lower())) & NEGATIONS
    return found


def changed_types(pair: dict) -> set[str]:
    before, after = values(pair["before"]), values(pair["after"])
    return {name for name in before if before[name] != after[name]}


def detector(pair: dict) -> float:
    """Flags every edit that changes a value or a negation, whatever the question is."""
    return float(bool(changed_types(pair)))


def asked_types(question: str) -> set[str]:
    """Type of value that a question asks for. Written from the training questions only."""
    q = question.lower()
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


def stems(text: str) -> set[str]:
    return {word[:5] for word in re.findall(r"[a-z]{4,}", text.lower())}


def rules(pair: dict) -> float:
    """1 if a value of the type that the question asks for has changed."""
    asked, changed = asked_types(pair["question"]), changed_types(pair)
    before, after = pair["before"], pair["after"]
    if asked == {"neg"}:
        new_wording = len(stems(before) ^ stems(after)) > 2
        same_topic = bool(stems(pair["question"]) & stems(before + after))
        return float("neg" in changed or (before != after and not changed and new_wording and same_topic))
    if asked == {"time", "dur"} and changed & asked:
        certain = "time" in changed or stems(pair["question"]) & stems(after + before)
        return 1.0 if certain else 0.6
    return float(bool(changed & asked))


def features(pair: dict) -> str:
    """Words for the logistic regression, marked by where they stand."""
    before, after = pair["before"], pair["after"]
    differing = set(re.findall(r"\w+", before.lower())) ^ set(re.findall(r"\w+", after.lower()))
    parts = [
        " ".join(f"B_{word}" for word in before.split()),
        " ".join(f"A_{word}" for word in after.split()),
        " ".join(f"X_{word}" for word in sorted(differing)),
        " ".join(f"Q{pair['question'].split()[0]}_C{name}" for name in sorted(changed_types(pair))),
    ]
    return pair["question"] + " || " + " ".join(parts)


def fit_logistic(pairs: list[dict]) -> tuple[TfidfVectorizer, LogisticRegression]:
    """Trained on the training pairs; the strength of the penalty is chosen on the development pairs."""
    train, dev = ([p for p in pairs if p["split"] == split] for split in ("train", "dev"))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"\S+")
    x, y = vectorizer.fit_transform(map(features, train)), [p["label"] for p in train]
    x_dev, y_dev = vectorizer.transform(map(features, dev)), [p["label"] for p in dev]
    models = [LogisticRegression(alpha=1 / c, max_iter=2000).fit(x, y) for c in (0.3, 1, 3, 10, 30)]
    return vectorizer, max(models, key=lambda m: m.score(x_dev, y_dev))


def score_all(pairs: list[dict], vectorizer: TfidfVectorizer, model: LogisticRegression) -> dict:
    probability = model.predict_proba(vectorizer.transform(map(features, pairs)))[:, 1].tolist()
    ids = [p["id"] for p in pairs]
    return {
        "detector": dict(zip(ids, map(detector, pairs), strict=True)),
        "rules": dict(zip(ids, map(rules, pairs), strict=True)),
        "tfidf": dict(zip(ids, probability, strict=True)),
    }


def main() -> None:
    pairs = load_jsonl("data/pairs.jsonl")
    fitted = fit_logistic(pairs)
    unseen = score_all([p for p in pairs if p["split"] != "train"], *fitted)
    sessions = score_all(load_jsonl("data/replay_pairs.jsonl"), *fitted)
    save_json("results/baselines.json", {"pairs": unseen, "replay": sessions})
    save_json("results/ext_base.json", score_all(load_jsonl("data/external.jsonl"), *fitted))
    save_json("results/known_base.json", score_all(load_jsonl("data/known.jsonl"), *fitted))
    for name, scores in unseen.items():
        for split in ("dev", "test"):
            chosen = [p for p in pairs if p["split"] == split]
            y, predicted = [p["label"] for p in chosen], [scores[p["id"]] > 0.5 for p in chosen]
            print(name, split, "macro-F1", round(f1_score(y, predicted, average="macro"), 3))


if __name__ == "__main__":
    main()
