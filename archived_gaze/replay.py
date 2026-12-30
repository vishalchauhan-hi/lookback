"""Replay archived OASST-ETC response reading. Python 3.11+. See README.md."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/Telefonica-Scientific-Research/oasstetc/ac6472436ea7166ee4ed2d58316111b52df27def/oasstetc_data/raw_data/"
SEEDS = (17, 29, 43)
FRACTIONS = (0.25, 0.5, 0.75)
OFFSETS = (0.5, 2.0)
NREP = 8
FEATURES = "post before nearby1 nearby2 nearby3 nearest post_total relative_position lines elapsed missing outside jump".split()
MODELS = ["200 ms", "400 ms + guard", "Recenter 200 ms", "Position + time", "Logistic", "MLP"]


def checksum(data):
    return sha256(data.replace(b"\r\n", b"\n").rstrip(b"\n")).hexdigest()


def loadfiles(folder):
    manifest = list(csv.DictReader((ROOT / "manifest.csv").open()))

    def get(row):
        p = folder / row["file"]
        if not p.exists():
            for i in range(4):
                try:
                    with urlopen(BASE + row["source"], timeout=40) as conn:
                        data = conn.read()
                    if checksum(data) != row["sha256"]:
                        raise ValueError("Integrity check failed: " + p.name)
                    p.write_bytes(data)
                    break
                except OSError:
                    if i == 3:
                        raise
                    time.sleep(2**i)
        if checksum(p.read_bytes()) != row["sha256"]:
            raise ValueError("Integrity check failed: " + p.name)

    folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, manifest))
    seen = {}
    for row in manifest:
        if row["kind"] != "fixations_assigned":
            continue
        p = row["file"]
        a = pd.read_csv(folder / p, sep=";", usecols=["ID", "duration", "word_number"])
        w = pd.read_csv(
            folder / p.replace("fixations_assigned", "word_cor_image_fixations"),
            sep=";",
            usecols=["number", "line", "fix_number", "fix_duration"],
        )
        assert a.ID.is_monotonic_increasing and a.ID.is_unique and (a.duration > 0).all()
        a = a.dropna(subset=["word_number"])
        line = a.word_number.map(w.set_index("number").line)
        assert (
            line.notna().all()
            and len(a) == w.fix_number.sum()
            and abs(a.duration.sum() - w.fix_duration.sum()) < 0.01
        )
        idx = np.sort(w.line.unique())
        assert len(idx) > 1
        group = int(row["group"])
        for k in ["reader", "trial"]:
            assert seen.setdefault((k, row[k]), group) == group
        yield group, len(idx), np.searchsorted(idx, line), a.duration.to_numpy() * 1000


def replay(traces):
    rng = np.random.default_rng(93871)
    chunks = []
    for group, n, line, dur in traces:
        ends = dur.cumsum()
        for rep in range(NREP):
            # Pair the two magnitudes, using the same lost events, direction and jitter.
            sign = 1 if rep % 2 else -1
            noise = rng.normal(0, 0.15, len(line))
            keep = rng.random(len(line)) >= 0.05
            for offset in OFFSETS:
                y = line + sign * offset + noise
                dist = abs(y[:, None] - np.arange(n))
                # Additional exploratory comparator, set after reviewing initial results.
                shift = (y[keep].min() + y[keep].max() - (n - 1)) / 2 if keep.any() else 0.0
                aligned = abs((y - shift)[:, None] - np.arange(n)) < 0.5
                for frac in FRACTIONS:
                    post = np.clip(ends - ends[-1] * frac, 0, dur)
                    ref = np.bincount(line, weights=post, minlength=n)
                    ok = keep & (post > 0)
                    outside = ((y[ok] < -0.5) | (y[ok] >= n - 0.5)).sum() / max(1, ok.sum())
                    miss = 1 - ok.sum() / max(1, (post > 0).sum())
                    jump = np.abs(np.diff(y[ok])).mean() if ok.sum() > 1 else 0.0

                    def dwell(radius, weights):
                        return ((dist < radius) * ((weights * keep)[:, None])).sum(axis=0)

                    d = dwell(0.5, post)
                    centered = (aligned * (post * keep)[:, None]).sum(axis=0)
                    near = dist[ok].min(axis=0) if ok.any() else np.full(n, n + 3.0)
                    features = [
                        d,
                        dwell(0.5, dur - post),
                        *[dwell(i + 0.5, post) for i in (1, 2, 3)],
                        near,
                        post[keep].sum(),
                        np.arange(n) / (n - 1),
                        n,
                        post.sum(),
                        miss,
                        outside,
                        jump,
                    ]
                    features = [
                        np.log1p(z) if j in (0, 1, 2, 3, 4, 6, 9) else z for j, z in enumerate(features)
                    ]
                    chunks.append(
                        np.stack(
                            np.broadcast_arrays(
                                group,
                                offset,
                                frac,
                                rep,
                                ref < 200,
                                d < 200,
                                (d < 400) | (outside > 0.15),
                                centered < 200,
                                *features,
                            ),
                            axis=1,
                        )
                    )
    return pd.DataFrame(
        np.vstack(chunks), columns=["group", "offset", "fraction", "rep", "target", *MODELS[:3], *FEATURES]
    )


def choose(y, off, score):
    # Highest common cutoff meeting >=90% empirical recall in both development settings.
    limits = []
    for offset in OFFSETS:
        s = np.sort(score[(off == offset) & y])[::-1]
        limits.append(s[int(np.ceil(0.9 * len(s))) - 1])
    return min(limits)


def metrics(df, group):
    rows = []
    for off in OFFSETS:
        z = df[df.offset == off]
        for method in MODELS:
            y = z.target.to_numpy(bool)
            pred = z[method].to_numpy(bool)
            rows.append(
                dict(
                    test_group=group,
                    offset=off,
                    method=method,
                    targets=y.sum(),
                    non_targets=(~y).sum(),
                    hits=(y & pred).sum(),
                    false_flags=(~y & pred).sum(),
                    recall_pct=100 * pred[y].mean(),
                    false_flag_pct=100 * pred[~y].mean(),
                    balanced_accuracy_pct=50 * (pred[y].mean() + 1 - pred[~y].mean()),
                )
            )
    return rows


def run(folder, out):
    traces = list(loadfiles(folder))
    print(
        len(traces),
        "readings",
        sum(len(t[2]) for t in traces),
        "assigned fixations",
        sum(t[1] for t in traces),
        "line instances",
    )
    df = replay(traces)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    cuts = []
    predictions = []
    for test in range(1, 9):
        dev = test % 8 + 1
        train = df[~df.group.isin([test, dev])]
        rest = df[df.group.isin([test, dev])].copy()
        valid = rest.group.to_numpy() == dev
        y = train.target.to_numpy(int)
        sc = StandardScaler().fit(train[FEATURES])
        X = sc.transform(train[FEATURES])
        Z = sc.transform(rest[FEATURES])
        pars = dict(mean=sc.mean_, scale=sc.scale_, features=FEATURES, test=test, dev=dev)
        for method in MODELS[3:]:
            if method == "MLP":
                scores = []
                for seed in SEEDS:
                    model = MLPClassifier(
                        (64, 64),
                        learning_rate_init=0.002,
                        solver="adam",
                        batch_size=512,
                        max_iter=12,
                        random_state=seed,
                        tol=0,
                        n_iter_no_change=20,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)  # fixed epoch count
                        model.fit(X, y)
                    scores.append(model.predict_proba(Z)[:, 1])
                    for j, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
                        pars[f"w{seed}_{j}"] = w
                        pars[f"b{seed}_{j}"] = b
                score = np.mean(scores, axis=0)
            else:
                inds = [7, 8, 9] if method == MODELS[3] else list(range(X.shape[1]))
                model = LogisticRegression(max_iter=1000).fit(X[:, inds], y)
                score = model.predict_proba(Z[:, inds])[:, 1]
            cut = choose(rest.target.to_numpy(bool)[valid], rest.offset.to_numpy()[valid], score[valid])
            cuts.append(dict(test_group=test, dev_group=dev, method=method, cutoff=cut))
            rest[method] = score >= cut
        np.savez_compressed(out / f"fold_{test}.npz", cutoff=cut, **pars)
        # Confirm the saved parameters reconstruct the evaluated ensemble.
        with np.load(out / f"fold_{test}.npz") as params:
            probs = []
            for seed in SEEDS:
                a = (rest[FEATURES].to_numpy() - params["mean"]) / params["scale"]
                for j in range(3):
                    a = a @ params[f"w{seed}_{j}"] + params[f"b{seed}_{j}"]
                    if j < 2:
                        a = np.maximum(a, 0)
                probs.append(1 / (1 + np.exp(-a.ravel())))
            assert np.allclose(np.mean(probs, axis=0), score, atol=1e-10)
        held = rest[~valid]
        predictions.append(held)
        rows.extend(metrics(held, test))
    p = pd.concat(predictions)
    assert len(p) == len(df) and p.index.is_unique
    result = pd.DataFrame(metrics(p, "all"))
    print(result.round(2).to_string(index=False))
    result.to_csv(out / "results.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "folds.csv", index=False)
    pd.DataFrame(cuts).to_csv(out / "cutoffs.csv", index=False)
    pd.concat(
        [pd.DataFrame(metrics(t, "all")).assign(edit_fraction=f) for f, t in p.groupby("fraction")]
    ).to_csv(out / "timing.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--out", type=Path, default=ROOT / "rerun")
    args = parser.parse_args()
    run(args.cache, args.out)
