# Repeats train.py to record the loss curves (the first runs logged only the development F1). Its models are not used.
import json, sys, time, random, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

seed = int(sys.argv[1])
noq = len(sys.argv) > 2
name = "microsoft/deberta-v3-small"
torch.cuda.set_per_process_memory_fraction(0.25)
torch.manual_seed(seed)
random.seed(seed)
P = [json.loads(l) for l in open("data/pairs.jsonl")]
tok = AutoTokenizer.from_pretrained(name)


def enc(p):
    q = "" if noq else p["question"]
    return tok(
        q, f"Before: {p['before']} After: {p['after']} Document: {p['doc']}", truncation=True, max_length=256
    )


for p in P:
    p["x"] = enc(p)


def batches(X, b):
    for i in range(0, len(X), b):
        c = X[i : i + b]
        yield (
            {k: v.cuda() for k, v in tok.pad([p["x"] for p in c], return_tensors="pt").items()},
            torch.tensor([p["label"] for p in c]).cuda(),
        )


m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, torch_dtype=torch.float32).cuda()
tr = [p for p in P if p["split"] == "train"]
dev = [p for p in P if p["split"] == "dev"]
te = [p for p in P if p["split"] == "test"]


def pred(X):
    m.eval()
    o = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for x, _ in batches(X, 64):
            o += m(**x).logits.float().softmax(-1)[:, 1].tolist()
    return o


n = 4 * (len(tr) // 32 + 1)
opt = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, n // 10, n)
curve = []
best = -1
t = time.time()
tag = f"{'noq' if noq else 'main'}_{seed}"
for ep in range(4):
    m.train()
    random.shuffle(tr)
    tl = []
    for x, y in batches(tr, 32):
        with torch.autocast("cuda", torch.bfloat16):
            l = torch.nn.functional.cross_entropy(m(**x).logits.float(), y)
        tl.append(l.item())
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        opt.zero_grad()
    pd = pred(dev)
    y = np.array([p["label"] for p in dev])
    q = np.clip(np.array(pd), 1e-7, 1 - 1e-7)
    f = f1_score(y, q > 0.5, average="macro")
    curve.append(
        dict(
            epoch=ep + 1,
            train_loss=float(np.mean(tl)),
            dev_loss=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
            dev_f1=float(f),
            seconds=time.time() - t,
            step_loss=[round(v, 4) for v in tl],
        )
    )
    print(tag, curve[-1]["train_loss"], curve[-1]["dev_loss"], f, flush=True)
json.dump(curve, open(f"results/curve_{tag}.json", "w"))
