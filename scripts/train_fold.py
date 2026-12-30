"""The classifier of train.py, trained without one template per document type; it then scores the documents of those templates. python scripts/train_fold.py SEED"""

import json, random, sys, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

seed = int(sys.argv[1])
name = "microsoft/deberta-v3-small"
torch.cuda.set_per_process_memory_fraction(0.3)
tok = AutoTokenizer.from_pretrained(name)
P = [json.loads(l) for l in open("data/pairs.jsonl")]
A = [p for p in map(json.loads, open("data/adaptive_pairs.jsonl"))]
out = {}
enc = lambda p: tok(
    p["question"],
    f"Before: {p['before']} After: {p['after']} Document: {p['doc']}",
    truncation=True,
    max_length=256,
)
for p in P + A:
    p["x"] = enc(p)


def batches(X, b):
    for i in range(0, len(X), b):
        c = X[i : i + b]
        yield (
            {k: v.cuda() for k, v in tok.pad([p["x"] for p in c], return_tensors="pt").items()},
            torch.tensor([p["label"] for p in c]).cuda(),
        )


def pred(m, X):
    m.eval()
    o = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for x, _ in batches(X, 64):
            o += m(**x).logits.float().softmax(-1)[:, 1].tolist()
    return o


m = AutoModelForSequenceClassification.from_pretrained(f"models/main_{seed}").cuda()
X = [p for p in A if p["split"] == "fresh"]
out.update(zip([p["id"] for p in X], pred(m, X)))
del m
dev = [p for p in P if p["split"] == "dev"]
t = time.time()
for f in range(5):
    torch.manual_seed(seed)
    random.seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=2, torch_dtype=torch.float32
    ).cuda()
    tr = [p for p in P if p["split"] == "train" and int(p["family"][-1]) != f]
    X = [p for p in A if p["fold"] == f]
    n = 4 * (len(tr) // 32 + 1)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, n // 10, n)
    best = -1
    for ep in range(4):
        m.train()
        random.shuffle(tr)
        for x, y in batches(tr, 32):
            with torch.autocast("cuda", torch.bfloat16):
                l = torch.nn.functional.cross_entropy(m(**x).logits.float(), y)
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
        g = f1_score([p["label"] for p in dev], [v > 0.5 for v in pred(m, dev)], average="macro")
        if g > best:
            best = g
            o = pred(m, X)
    out.update(zip([p["id"] for p in X], o))
    print(
        seed,
        f,
        len(tr),
        len(X),
        "dev",
        round(best, 4),
        "held-out",
        round(f1_score([p["label"] for p in X], [v > 0.5 for v in o], average="macro"), 4),
        round(time.time() - t),
        flush=True,
    )
    del m, opt
    torch.cuda.empty_cache()
json.dump(out, open(f"results/adaptive_scores_{seed}.json", "w"))
print("FOLDS DONE", seed, len(out), len(A))
