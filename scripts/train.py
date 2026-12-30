"""Train the relevance classifier.

    python scripts/train.py 17                  # models/main_17: small, the main model
    python scripts/train.py 17 --no-question    # models/noq_17: the same without the question
    python scripts/train.py 29 --size base      # models/base_29; --size large needs 16 GB

Writes results/pred_<run>.json and, with the loss of every step, results/curve_<run>.json.
"""

from __future__ import annotations

import argparse

from lookback.classifier import Trainer
from lookback.corpus import load_jsonl, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("seed", type=int)
    parser.add_argument("--size", choices=("small", "base", "large"), default="small")
    parser.add_argument("--no-question", action="store_true")
    args = parser.parse_args()
    if args.no_question and args.size != "small":
        parser.error("--no-question is only used with the small model")
    name = "noq" if args.no_question else "main" if args.size == "small" else args.size
    run = f"{name}_{args.seed}"

    pairs = load_jsonl("data/pairs.jsonl")
    train, dev, test = ([p for p in pairs if p["split"] == s] for s in ("train", "dev", "test"))
    result = Trainer(args.size, args.seed, not args.no_question).fit(train, dev, test, save_as=run)
    save_json(f"results/curve_{run}.json", result.pop("curve"))
    for split, part in (("dev", dev), ("test", test)):
        result[split] = dict(zip([p["id"] for p in part], result[split], strict=True))
    save_json(f"results/pred_{run}.json", result)
    print(run, round(result["seconds"]), "s,", round(result["peak_gb"], 1), "GB")


if __name__ == "__main__":
    main()
