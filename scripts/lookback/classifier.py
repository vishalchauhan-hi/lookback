"""The relevance classifier: DeBERTa-v3 reads a question, an edit and the current document, and
returns the probability that the edit changes the answer."""

from __future__ import annotations

import random
import time
from collections.abc import Iterator

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from lookback.corpus import ROOT

EPOCHS, BATCH, LEARNING_RATE, WEIGHT_DECAY = 4, 32, 2e-5, 0.01
MAX_TOKENS = 256
SMALLER_BATCH = {"large": 16}  # half batches with summed gradients, to fit into 16 GB


def edit_text(pair: dict) -> str:
    return f"Before: {pair['before']} After: {pair['after']} Document: {pair['doc']}"


def question_text(pair: dict, use_question: bool = True) -> str:
    return pair["question"] if use_question else ""


def load_classifier(tag: str, device: str = "cuda", **options):
    """Tokenizer and model of a trained run, e.g. main_17 (small), base_29 or large_43."""
    path = ROOT / "models" / tag
    model = AutoModelForSequenceClassification.from_pretrained(path, **options)
    return AutoTokenizer.from_pretrained(path), model.to(device).eval()


def score(
    tokenizer,
    model,
    pairs: list[dict],
    batch: int = 32,
    max_tokens: int = 512,
    autocast: bool = True,
    use_question: bool = True,
    truncation: str | bool = True,
) -> list[float]:
    """Probability of "changed" for every pair."""
    device, scores = model.device, []
    for start in range(0, len(pairs), batch):
        part = pairs[start : start + batch]
        encoded = tokenizer(
            [question_text(p, use_question) for p in part], [edit_text(p) for p in part],
            truncation=truncation, max_length=max_tokens, padding=True, return_tensors="pt",
        ).to(device)  # fmt: skip
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=autocast):
            logits = model(**encoded).logits
        scores += logits.float().softmax(-1)[:, 1].tolist()
    return scores


def macro_f1(pairs: list[dict], scores: list[float]) -> float:
    return float(f1_score([p["label"] for p in pairs], [s > 0.5 for s in scores], average="macro"))


def log_loss(pairs: list[dict], scores: list[float]) -> float:
    y = np.array([p["label"] for p in pairs])
    p = np.clip(np.array(scores), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Trainer:
    """Fine-tuning with the fixed settings of PROTOCOL.md; keeps the best epoch on the development pairs."""

    def __init__(self, size: str, seed: int, use_question: bool = True):
        self.size, self.use_question = size, use_question
        torch.manual_seed(seed)
        random.seed(seed)
        name = f"microsoft/deberta-v3-{size}"
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=2, torch_dtype=torch.float32
        ).cuda()

    def _encode(self, pairs: list[dict]) -> list[tuple[dict, int]]:
        return [
            (
                self.tokenizer(
                    question_text(p, self.use_question), edit_text(p), truncation=True, max_length=MAX_TOKENS
                ),
                p["label"],
            )
            for p in pairs
        ]

    def _batches(self, encoded: list[tuple[dict, int]], size: int) -> Iterator[tuple[dict, torch.Tensor]]:
        for start in range(0, len(encoded), size):
            part = encoded[start : start + size]
            inputs = self.tokenizer.pad([x for x, _ in part], return_tensors="pt")
            yield {k: v.cuda() for k, v in inputs.items()}, torch.tensor([y for _, y in part]).cuda()

    def _predict(self, encoded: list[tuple[dict, int]]) -> list[float]:
        self.model.eval()
        scores = []
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for inputs, _ in self._batches(encoded, 64):
                scores += self.model(**inputs).logits.float().softmax(-1)[:, 1].tolist()
        return scores

    def _step(self, inputs: dict, labels: torch.Tensor) -> float:
        """Forward and backward pass of one batch, in parts if the model is large. Returns the loss."""
        part, total = SMALLER_BATCH.get(self.size, BATCH), 0.0
        for start in range(0, len(labels), part):
            y = labels[start : start + part]
            with torch.autocast("cuda", torch.bfloat16):
                logits = self.model(**{k: v[start : start + part] for k, v in inputs.items()}).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), y) * len(y) / len(labels)
            loss.backward()
            total += loss.item()
        return total

    def fit(
        self,
        train: list[dict],
        dev: list[dict],
        test: list[dict],
        save_as: str | None = None,
        max_steps: int | None = None,
    ) -> dict:
        """Returns the scores of the best epoch on dev and test, and the loss of every step."""
        encoded_train = self._encode(train)
        encoded_dev, encoded_test = self._encode(dev), self._encode(test)
        steps = EPOCHS * (len(train) // BATCH + 1)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
        start, best, result, curve = time.time(), -1.0, {}, []
        for epoch in range(EPOCHS):
            self.model.train()
            random.shuffle(encoded_train)
            losses = []
            for inputs, labels in self._batches(encoded_train, BATCH):
                losses.append(self._step(inputs, labels))
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                if max_steps and len(losses) == max_steps:
                    return {"curve": [{"step_loss": losses}]}
            scores = self._predict(encoded_dev)
            f1 = macro_f1(dev, scores)
            curve.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": float(np.mean(losses)),
                    "dev_loss": log_loss(dev, scores),
                    "dev_f1": f1,
                    "seconds": time.time() - start,
                    "step_loss": [round(v, 4) for v in losses],
                }
            )
            print(save_as, "epoch", epoch + 1, "development macro-F1", round(f1, 4), flush=True)
            if f1 > best:
                best = f1
                result = {"dev": scores, "test": self._predict(encoded_test), "dev_f1": f1, "epoch": epoch}
                if save_as:
                    self.model.save_pretrained(ROOT / "models" / save_as)
                    self.tokenizer.save_pretrained(ROOT / "models" / save_as)
        return {
            **result,
            "curve": curve,
            "seconds": time.time() - start,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
        }


def latency_ms(tokenizer, model, pairs: list[dict], batch: int, runs: int, warm_up: int) -> dict[str, float]:
    """Median and 90% quantile of the time for one batch, without the tokenizer."""
    times, device = [], model.device
    for i in range(runs):
        part = pairs[i : i + batch]
        inputs = tokenizer(
            [p["question"] for p in part], [edit_text(p) for p in part],
            truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt",
        ).to(device)  # fmt: skip
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            model(**inputs).logits.cpu()
        times.append(1000 * (time.perf_counter() - start))
    return {"median": float(np.median(times[warm_up:])), "p90": float(np.quantile(times[warm_up:], 0.9))}
