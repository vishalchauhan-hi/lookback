"""Adaptive LookBack: training, choice of the cutoffs on development documents, and tests.

python scripts/adaptive.py fit          # writes models/adaptive.pkl
python scripts/adaptive.py test test    # or: test fresh; writes results/adaptive_<split>.json
"""

from __future__ import annotations

import pickle
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from adaptive_sim import CONDITIONS
from lookback.corpus import MODELS, ROOT, SEEDS, load_json, save_json
from lookback.inputs import NAMES, transform
from lookback.record import VISIT_S
from lookback.session import LATEST
from lookback.stats import resamples

MODEL_FILE = ROOT / "models/adaptive.pkl"
THRESHOLDS = [load_json("results/replay.json")["thr"][model] for model in MODELS]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

UNVISITED_FIRST = 10  # added to the score (at most 1) of statements without a visit
SLOTS = 2
TUNING = ("0.5", "2")  # gaze offsets of the development sessions on which every policy is tuned
ALLOWED_LOSS = 0.02  # recall below LookBack that tuning accepts
CUTOFFS = np.concatenate([np.arange(0.005, 0.1, 0.005), np.arange(0.1, 0.96, 0.01)])
HIDE_AFTER_S = (0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 99.0)
MAX_BESIDE_TEXT = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 1.0)
# inputs removed together in the ablation
GROUPS = {
    "gaze": ("sentence_s", "paragraph_s", "soft_s", "near1_s", "near2_s", "near3_s", "nearest", "before_s"),
    "surroundings": ("paragraph_s", "soft_s", "near1_s", "near2_s", "near3_s", "nearest"),
    "quality": ("cover_since", "cover_all", "spread", "off_text"),
    "edit_and_text": ("since_edit", "n_edits", "deleted", "length", "line", "in_paragraph", "n_changed"),
    "task": ("task",),
}
Data = dict[str, np.ndarray]


def load(split: str, condition: str, kind: str = "adaptive") -> Data:
    """Rows of one simulated set, with the place of each row in its session and the targets per session."""
    data = dict(np.load(ROOT / f"data/{kind}_{split}_{condition}.npz", allow_pickle=False))
    data["S"] = sessions = len(data["doc"])
    rows = np.bincount(data["session"], minlength=sessions)
    first = np.concatenate([[0], np.cumsum(rows)[:-1]])
    data["col"] = np.arange(len(data["y"])) - first[data["session"]]
    data["M"] = int(rows.max())
    data["nt"] = np.bincount(data["session"], data["y"], minlength=sessions)
    return data


class Net(torch.nn.Module):
    """Two hidden layers of 64 units; the output is the logit of "this statement is a target"."""

    def __init__(self, inputs: int):
        super().__init__()
        nn = torch.nn
        self.f = nn.Sequential(
            nn.Linear(inputs, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)[:, 0]


def tensor(values: np.ndarray) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=DEVICE)


def fit_network(train: Data, dev: Data, run: int, leave_out: tuple[str, ...] = ()) -> dict:
    """Train on simulated sessions; stop when the development loss has not improved for 8 epochs."""
    torch.manual_seed(SEEDS[run])
    x = transform(train["X"], train["p"][:, run], leave_out)
    x_dev = transform(dev["X"], dev["p"][:, run], leave_out)
    mean, sd = x.mean(0), x.std(0) + 1e-9
    x, x_dev, y, y_dev = map(tensor, ((x - mean) / sd, (x_dev - mean) / sd, train["y"], dev["y"]))
    net = Net(x.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    loss = torch.nn.functional.binary_cross_entropy_with_logits
    best, waited, start = 9.0, 0, time.time()
    for epoch in range(60):
        net.train()
        for batch in torch.randperm(len(x), device=DEVICE).split(4096):
            optimizer.zero_grad()
            loss(net(x[batch]), y[batch]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            dev_loss = loss(net(x_dev), y_dev).item()
        if dev_loss < best - 1e-5:
            best, best_epoch, waited = dev_loss, epoch, 0
            weights = {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}
        else:
            waited += 1
            if waited == 8:
                break
    return {
        "w": weights, "mu": mean, "sd": sd, "drop": list(leave_out),
        "dev_loss": best, "epoch": best_epoch, "seconds": time.time() - start,
    }  # fmt: skip


def network_probability(fitted: dict, data: Data, run: int) -> np.ndarray:
    net = Net(len(fitted["mu"])).to(DEVICE)
    net.load_state_dict(fitted["w"])
    net.eval()
    x = transform(data["X"], data["p"][:, run], tuple(fitted["drop"]))
    with torch.no_grad():
        return torch.sigmoid(net(tensor((x - fitted["mu"]) / fitted["sd"]))).cpu().numpy()


def fit_logistic(train: Data, run: int, mean: np.ndarray, sd: np.ndarray) -> dict:
    x = (transform(train["X"], train["p"][:, run]) - mean) / sd
    model = LogisticRegression(max_iter=2000).fit(x, train["y"])
    return {"coef": model.coef_[0], "b": float(model.intercept_[0]), "mu": mean, "sd": sd}


def logistic_probability(fitted: dict, data: Data, run: int) -> np.ndarray:
    x = (transform(data["X"], data["p"][:, run]) - fitted["mu"]) / fitted["sd"]
    return 1 / (1 + np.exp(-(x @ fitted["coef"] + fitted["b"])))


def fill_slots(data: Data, key: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, ...]:
    """The two allowed rows with the highest key per session.
    Returns, each as sessions x 2: is a target, slot is filled, key."""
    table = np.full((data["S"], max(SLOTS, data["M"])), -np.inf)
    table[data["session"][allowed], data["col"][allowed]] = key[allowed]
    target = np.zeros(table.shape, bool)
    target[data["session"], data["col"]] = data["y"]
    top = np.argsort(-table, 1, kind="stable")[:, :SLOTS]
    keys = np.take_along_axis(table, top, 1)
    filled = np.isfinite(keys)
    return np.take_along_axis(target, top, 1) & filled, filled, keys


def cut(slots: tuple[np.ndarray, ...], cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    """Leave out items below the cutoff."""
    hit, filled, keys = slots
    filled = filled & (keys >= cutoff)
    return hit & filled, filled


def per_template(data: Data, hit: np.ndarray, filled: np.ndarray) -> dict[str, np.ndarray]:
    """Per template: recall (sessions averaged by document) and the counts behind the other measures."""
    templates, documents, targets = len(data["fams"]), len(data["docs"]), data["nt"]
    hits, items, relevant = hit.sum(1), filled.sum(1), targets > 0
    doc = data["doc"][relevant]
    sessions = np.bincount(doc, minlength=documents)
    by_document = np.bincount(doc, hits[relevant] / targets[relevant], documents) / np.maximum(1, sessions)
    family = data["fam"][:: data["S"] // documents][sessions > 0]
    recall = np.bincount(family, by_document[sessions > 0], templates) / np.bincount(
        family, minlength=templates
    )

    def count(values: np.ndarray) -> np.ndarray:
        return np.bincount(data["fam"], values, templates)

    return {
        "rec": recall,
        "empty": count(~relevant & (items > 0)),  # unnecessary lists
        "none": count(~relevant),
        "hit": count(hits),
        "shown": count(items),
        "miss": count(targets - hits),
        "ses": count(np.ones(data["S"])),
    }


def measures(counts: dict[str, np.ndarray], draws: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The reported measures, once over all templates or once per row of bootstrap draws."""

    def pick(name: str) -> np.ndarray:
        return counts[name][None] if draws is None else counts[name][draws]

    def total(name: str) -> np.ndarray:
        return pick(name).sum(1)

    hits, false, missed = total("hit"), total("shown") - total("hit"), total("miss")
    return {
        "recall": pick("rec").mean(1),
        "unnecessary": total("empty") / total("none"),
        "precision": hits / np.maximum(1, total("shown")),
        "items": total("shown") / total("ses"),
        "f2": 5 * hits / (5 * hits + 4 * missed + false),
    }


def column(data: Data, name: str) -> np.ndarray:
    return data["X"][:, NAMES.index(name)]


def fixed_policy(
    data: Data, run: int, name: str, hide_after: float = VISIT_S, max_beside: float = 9.0
) -> tuple[np.ndarray, np.ndarray]:
    """The policies without training. "Rule" hides a statement after `hide_after` seconds of gaze,
    unless more than `max_beside` of the samples lie outside the text."""
    score = data["p"][:, run]
    relevant = score >= THRESHOLDS[run]
    # inputs are stored in single precision: 1e-6 keeps ten samples of 20 ms at 0.2 s
    on_statement = column(data, "sentence_s") + 1e-6
    on_paragraph = column(data, "paragraph_s") + 1e-6
    key = score + data["last"] * LATEST
    if name == "Visited hidden":
        return fill_slots(data, key, relevant & (on_statement < VISIT_S))[:2]
    if name == "Paragraph":
        key = key + UNVISITED_FIRST * (on_paragraph < VISIT_S)
    elif name != "No gaze":
        key = key + UNVISITED_FIRST * (on_statement < VISIT_S)
    if name == "Rule":
        relevant = relevant & ((on_statement < hide_after) | (column(data, "off_text") > max_beside))
    return fill_slots(data, key, relevant)[:2]


def tune(options, dev: dict[str, Data], lookback: list[float]) -> tuple | None:
    """The option with the fewest unnecessary lists whose recall stays close to LookBack at both offsets.

    options: (setting, function(data, condition) -> hits and filled slots)
    Returns (mean unnecessary share, setting, recalls, shares).
    """
    best = None
    for setting, policy in options:
        found = [measures(per_template(dev[c], *policy(dev[c], c))) for c in TUNING]
        if all(m["recall"][0] >= r - ALLOWED_LOSS for m, r in zip(found, lookback, strict=True)):
            shares = [float(m["unnecessary"][0]) for m in found]
            if best is None or np.mean(shares) < best[0] - 1e-12:
                best = (float(np.mean(shares)), setting, [float(m["recall"][0]) for m in found], shares)
    return best


def recall_of_lookback(dev: dict[str, Data], run: int) -> list[float]:
    return [
        measures(per_template(dev[c], *fixed_policy(dev[c], run, "LookBack")))["recall"][0] for c in TUNING
    ]


def tune_cutoff(probability: dict[str, np.ndarray], dev: dict[str, Data], lookback: list[float]):
    slots = {c: fill_slots(dev[c], p, np.ones(len(p), bool)) for c, p in probability.items()}
    options = ((float(v), lambda _, c, v=v: cut(slots[c], v)) for v in CUTOFFS)
    return tune(options, dev, lookback)


def fit() -> None:
    train, mixed_dev = load("train", "mix"), load("dev", "mix")
    dev = {c: load("dev", c) for c in TUNING}
    # keys as in checkpoints/adaptive.json; theta: tuned cutoffs, abl: networks without a group of inputs
    models = {
        "net": [],
        "log": [],
        "theta": {"net": [], "log": []},
        "rule": [],
        "abl": {g: [] for g in GROUPS},
    }
    print(len(train["y"]), "statements, share of targets", train["y"].mean(), flush=True)
    for run, seed in enumerate(SEEDS):
        lookback = recall_of_lookback(dev, run)

        def tuned(probability, fitted, run=run, lookback=lookback):
            return tune_cutoff({c: probability(fitted, dev[c], run) for c in TUNING}, dev, lookback)

        network = fit_network(train, mixed_dev, run)
        logistic = fit_logistic(train, run, network["mu"], network["sd"])
        models["net"].append(network)
        models["log"].append(logistic)
        models["theta"]["net"].append(tuned(network_probability, network))
        models["theta"]["log"].append(tuned(logistic_probability, logistic))
        rules = (
            ((h, u), lambda data, _, run=run, h=h, u=u: fixed_policy(data, run, "Rule", h, u))
            for h in HIDE_AFTER_S
            for u in MAX_BESIDE_TEXT
        )
        models["rule"].append(tune(rules, dev, lookback))
        for group, names in GROUPS.items():
            smaller = fit_network(train, mixed_dev, run, names)
            smaller["theta"] = tuned(network_probability, smaller)
            models["abl"][group].append(smaller)
        print(seed, "development loss", round(network["dev_loss"], 4), "cutoffs", models["theta"]["net"][run],
              models["theta"]["log"][run], models["rule"][run], flush=True)  # fmt: skip
    models["gb"] = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0
    MODEL_FILE.write_bytes(pickle.dumps(models))


def load_models() -> dict:
    return pickle.loads(MODEL_FILE.read_bytes())


def all_policies(models: dict, data: Data, run: int, ablations: bool = True) -> dict[str, tuple]:
    """Hits and filled slots of every policy with its tuned settings."""
    names = ("No gaze", "Paragraph", "LookBack", "Visited hidden")
    results = {name: fixed_policy(data, run, name) for name in names}
    everything = np.ones(len(data["y"]), bool)

    def above_cutoff(probability: np.ndarray, tuned: tuple) -> tuple:
        return cut(fill_slots(data, probability, everything), tuned[1])

    theta = models["theta"]
    results["Adaptive"] = above_cutoff(network_probability(models["net"][run], data, run), theta["net"][run])
    results["Logistic"] = above_cutoff(logistic_probability(models["log"][run], data, run), theta["log"][run])
    results["Rule"] = fixed_policy(data, run, "Rule", *models["rule"][run][1])
    if ablations:
        for group in GROUPS:
            fitted = models["abl"][group][run]
            if fitted["theta"]:
                probability = network_probability(fitted, data, run)
                results[f"without {group}"] = above_cutoff(probability, fitted["theta"])
    return results


def calibration_error(probability: np.ndarray, target: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with bins of equal width."""
    index = np.minimum((probability * bins).astype(int), bins - 1)
    error = 0.0
    for i in np.unique(index):
        chosen = index == i
        error += abs(probability[chosen].mean() - target[chosen].mean()) * chosen.mean()
    return float(error)


def interval_95(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def evaluate(models: dict, data: Data, draws: np.ndarray) -> dict:
    """All measures of all policies in one condition, with intervals over the templates."""
    counts, calibration, curves = {}, {}, {}
    for run in range(len(SEEDS)):
        for name, slots in all_policies(models, data, run).items():
            counts.setdefault(name, []).append(per_template(data, *slots))
        probabilities = {
            "Adaptive": network_probability(models["net"][run], data, run),
            "Logistic": logistic_probability(models["log"][run], data, run),
        }
        for name, p in {**probabilities, "Task score": data["p"][:, run]}.items():
            calibration.setdefault(name, []).append(calibration_error(p, data["y"]))
        for name, p in probabilities.items():
            slots = fill_slots(data, p, np.ones(len(p), bool))
            found = [measures(per_template(data, *cut(slots, v))) for v in CUTOFFS]
            curves.setdefault(name, []).append(
                [[float(m["recall"][0]), float(m["unnecessary"][0])] for m in found]
            )
    seeds, sampled = {}, {}
    for name, runs in counts.items():
        single = [measures(c) for c in runs]
        resampled = [measures(c, draws) for c in runs]
        seeds[name] = {k: [float(m[k][0]) for m in single] for k in single[0]}
        sampled[name] = {k: np.mean([m[k] for m in resampled], 0) for k in single[0]}

    def difference(name: str, k: str) -> dict:
        mean = float(np.mean(seeds[name][k]) - np.mean(seeds["LookBack"][k]))
        return {"mean": mean, "ci": interval_95(sampled[name][k] - sampled["LookBack"][k])}

    return {
        "sessions": int(data["S"]),
        "with_target": int((data["nt"] > 0).sum()),
        "policy": {
            name: {
                k: {"mean": float(np.mean(v)), "seeds": v, "ci": interval_95(sampled[name][k])}
                for k, v in values.items()
            }
            for name, values in seeds.items()
        },
        "diff": {
            name: {k: difference(name, k) for k in ("recall", "unnecessary", "precision", "f2")}
            for name in seeds
            if name != "LookBack"
        },
        "calibration": {name: float(np.mean(v)) for name, v in calibration.items()},
        "curve": {name: np.mean(v, 0).tolist() for name, v in curves.items()},
    }


def test(split: str) -> None:
    models, draws = load_models(), resamples(10)
    results = {"cutoffs": CUTOFFS.tolist()}
    for condition in CONDITIONS:
        results[condition] = found = evaluate(models, load(split, condition), draws)
        print(split, condition, found["with_target"], "sessions with a target")
        for name, m in found["policy"].items():
            print(
                f"  {name:22} recall {100 * m['recall']['mean']:5.1f}  lists {100 * m['unnecessary']['mean']:5.1f}"
            )
    save_json(f"results/adaptive_{split}.json", results)


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else test(sys.argv[2])
