"""Adaptive LookBack weights without pickle. python scripts/checkpoints.py save | load | check

save: models/adaptive.pkl -> checkpoints/adaptive.npz (arrays) and adaptive.json (cutoffs, inputs left out, training notes)
load: the other way, so that adaptive.py test and recenter.py run without training
check: both hold the same numbers"""

import json
import pathlib
import pickle
import sys

import numpy as np
import torch

D = pathlib.Path("checkpoints")
P = pathlib.Path("models/adaptive.pkl")


def flat(x, A, path=""):
    if isinstance(x, torch.Tensor):
        A[path] = x.numpy()
        return {"$tensor": path}
    if isinstance(x, np.ndarray):
        A[path] = x
        return {"$array": path}
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {"$dict": [[k, flat(v, A, f"{path}/{k}")] for k, v in x.items()]}
    if isinstance(x, tuple):
        return {"$tuple": [flat(v, A, f"{path}/{i}") for i, v in enumerate(x)]}
    if isinstance(x, list):
        return [flat(v, A, f"{path}/{i}") for i, v in enumerate(x)]
    return x


def back(x, A):
    if isinstance(x, list):
        return [back(v, A) for v in x]
    if not isinstance(x, dict):
        return x
    k, v = next(iter(x.items()))
    return (
        torch.from_numpy(A[v].copy())
        if k == "$tensor"
        else A[v]
        if k == "$array"
        else tuple(back(i, A) for i in v)
        if k == "$tuple"
        else {a: back(b, A) for a, b in v}
    )


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
    return a == b


def read():
    return back(
        json.loads((D / "adaptive.json").read_text()), np.load(D / "adaptive.npz", allow_pickle=False)
    )


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "save":
        D.mkdir(exist_ok=True)
        A = {}
        j = flat(pickle.load(open(P, "rb")), A)
        np.savez_compressed(D / "adaptive.npz", **A)
        (D / "adaptive.json").write_text(json.dumps(j, indent=1))
    if m == "load":
        if P.exists():
            sys.exit(f"{P} exists already, nothing written")
        P.parent.mkdir(exist_ok=True)
        pickle.dump(read(), open(P, "wb"))
    if m == "check":
        assert same(pickle.load(open(P, "rb")), read())
        print("CHECKPOINT the same")
