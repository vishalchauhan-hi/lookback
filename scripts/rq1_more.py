"""How well the classifier and the baselines find changed answers, on all three test sets.

Confusion counts at a cutoff of 0.5 and at the cutoff with the best F2 on development data, intervals
over the source texts, comparison on the same 500 pairs as Qwen, and errors by kind of edit.

    python scripts/rq1_more.py          # writes results/rq1_more.json
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, fbeta_score, precision_recall_curve

from external_labels import UNASKED
from lookback.corpus import FACTS, MODELS, load_json, load_jsonl, save_json

FIXED = ("rules", "detector")  # answer with 0, 0.6 or 1, so no cutoff is fitted
DRAWS = 1000
Scores = dict[str, dict[str, float]]


def result(name: str) -> dict:
    return load_json(f"results/{name}.json")


def qwen_scores(name: str) -> dict[str, float]:
    return {pair_id: float(answer[2]) for pair_id, answer in result(name).items()}


def labels(pairs: list[dict]) -> np.ndarray:
    return np.array([p["label"] for p in pairs])


def values(pairs: list[dict], scores: dict[str, float]) -> np.ndarray:
    return np.array([scores[p["id"]] for p in pairs])


def macro_f1(y: np.ndarray, found: np.ndarray) -> float:
    return f1_score(y, found, average="macro")


def cutoff_for_f2(dev: list[dict], scores: dict[str, float]) -> float:
    """Highest cutoff among those with the best F2, which counts recall more than precision."""
    y, v = labels(dev), values(dev, scores)
    cutoffs = np.unique(np.r_[0.005, 0.01, 0.02, np.arange(0.03, 0.98, 0.01)])
    f2 = np.array([fbeta_score(y, v >= c, beta=2) for c in cutoffs])
    return float(cutoffs[np.flatnonzero(f2 >= f2.max() - 1e-12)[-1]])


def quality(y: np.ndarray, found: np.ndarray) -> dict[str, float]:
    tp, fp = int((found & (y == 1)).sum()), int((found & (y == 0)).sum())
    fn, tn = int((~found & (y == 1)).sum()), int((~found & (y == 0)).sum())
    return {
        "f1": macro_f1(y, found),
        "f2": fbeta_score(y, found, beta=2, zero_division=0),
        "prec": tp / max(1, tp + fp),
        "rec": tp / (tp + fn),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def bootstrap(pairs: list[dict]) -> Callable:
    """interval(f): 95% interval of a statistic f(indices) over the source texts."""
    source, rng = np.array([p["source"] for p in pairs]), np.random.default_rng(1)
    texts = np.unique(source)
    samples = [
        np.concatenate([np.where(source == s)[0] for s in rng.choice(texts, len(texts))])
        for _ in range(DRAWS)
    ]
    return lambda f: [float(v) for v in np.quantile([f(i) for i in samples], (0.025, 0.975))]


def errors_by(groups: np.ndarray, y: np.ndarray, found: dict[str, np.ndarray], order: list[str]) -> dict:
    """Missed changes and false alarms per group: mean over the three runs, and for Qwen."""
    table = {}
    for group in order:
        chosen = groups == group
        if not chosen.any():
            continue
        missed = {name: int((y[chosen] > f[chosen]).sum()) for name, f in found.items()}
        false = {name: int((y[chosen] < f[chosen]).sum()) for name, f in found.items()}
        table[group] = {
            "n": int(chosen.sum()),
            "pos": int(y[chosen].sum()),
            "ours_missed": float(np.mean([missed[m] for m in MODELS])),
            "ours_false": float(np.mean([false[m] for m in MODELS])),
            "qwen_missed": missed["qwen"],
            "qwen_false": false["qwen"],
        }
    return table


def written_by_a_model(name: str, pairs: list[dict], scores: Scores, cutoffs: dict[str, float]) -> dict:
    """Intervals, differences and errors on a set of texts by a language model."""
    y, interval = labels(pairs), bootstrap(pairs)
    found = {k: (values(pairs, s) > 0.5).astype(int) for k, s in scores.items()}
    found_f2 = {k: (values(pairs, scores[k]) >= cutoffs[k]).astype(int) for k in MODELS}

    def ours(i, chosen=found) -> float:
        return np.mean([macro_f1(y[i], chosen[k][i]) for k in MODELS])

    intervals = {
        k: interval(lambda i, f=f: macro_f1(y[i], f[i])) for k, f in found.items() if k not in MODELS
    }
    intervals["ours"] = interval(ours)
    intervals["ours_rec"] = interval(lambda i: np.mean([found[k][i][y[i] == 1].mean() for k in MODELS]))
    intervals["ours_f2thr"] = interval(lambda i: ours(i, found_f2))
    results, everything = {"ci": intervals}, np.arange(len(y))
    for other in ("qwen", "rules"):

        def lead(i, f=found[other]) -> float:
            return ours(i) - macro_f1(y[i], f[i])

        results[f"ours_minus_{other}"] = [float(lead(everything)), *interval(lead)]
    kinds = np.array([p["kind" if name == "known" else "slot"] for p in pairs])
    results["by"] = errors_by(kinds, y, found, sorted(set(kinds.tolist())))
    results["by_question"] = errors_by(np.array([p["slot"] for p in pairs]), y, found, list(FACTS))
    results["pr"] = {
        k: [a.round(4).tolist() for a in precision_recall_curve(y, values(pairs, scores[k]))[:2]]
        for k in (*MODELS, "tfidf")
    }
    return results


def main() -> None:
    pairs = load_jsonl("data/pairs.jsonl")
    dev, test = ([p for p in pairs if p["split"] == split] for split in ("dev", "test"))
    baselines = result("baselines")["pairs"]
    trained = {name: result(f"pred_{name}") for name in (*MODELS, "noq_17", "base_17")}
    on_templates = {name: {**scores["dev"], **scores["test"]} for name, scores in trained.items()}
    on_templates |= {name: baselines[name] for name in ("rules", "detector", "tfidf")}
    sets = {
        "test": (test, on_templates),
        "ext": (
            load_jsonl("data/external.jsonl"),
            {**result("ext_scores"), **result("ext_base"), "qwen": qwen_scores("ext_qwen")},
        ),
        "known": (
            load_jsonl("data/known.jsonl"),
            {**result("known_scores"), **result("known_base"), "qwen": qwen_scores("known_qwen")},
        ),
    }
    cutoffs = {name: cutoff_for_f2(dev, s) for name, s in on_templates.items() if name not in FIXED}
    results = {"thr_f2": cutoffs}
    for name, (chosen, scores) in sets.items():
        y, models = labels(chosen), {}
        for model, s in scores.items():
            v = values(chosen, s)
            models[model] = {"at50": quality(y, v > 0.5), "ap": average_precision_score(y, v)}
            if model in cutoffs:
                models[model]["atF2"] = quality(y, v >= cutoffs[model])
        results[name] = {"pairs": len(chosen), "positive": int(y.sum()), "models": models}
        if name != "test":
            results[name] |= written_by_a_model(name, chosen, scores, cutoffs)
    qwen = qwen_scores("qwen_sub")
    same = [p for p in test if p["id"] in qwen]
    results["matched500"] = {
        name: quality(labels(same), values(same, s) > 0.5)
        for name, s in {**on_templates, "qwen": qwen}.items()
    }
    results["matched500_n"] = len(same)
    results["unasked"] = {
        "edits": len(UNASKED),
        "answers": sum(map(len, UNASKED.values())),
        "per_edit": dict(Counter(map(len, UNASKED.values()))),
    }
    save_json("results/rq1_more.json", results, default=float, indent=1)
    for name in sets:
        print(name, results[name]["pairs"], "pairs,", results[name]["positive"], "positive")
        for model, found in results[name]["models"].items():
            q = found["at50"]
            print(f"  {model:9} macro-F1 {q['f1']:.3f} precision {q['prec']:.3f} recall {q['rec']:.3f}")


if __name__ == "__main__":
    main()
