import json, sys, time, random, torch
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
best = -1
t = time.time()
tag = f"{'noq' if noq else 'main'}_{seed}"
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
    pd = pred(dev)
    f = f1_score([p["label"] for p in dev], [v > 0.5 for v in pd], average="macro")
    print(tag, ep, round(f, 4), round(time.time() - t), flush=True)
    if f > best:
        best = f
        m.save_pretrained(f"models/{tag}")
        tok.save_pretrained(f"models/{tag}")
        out = dict(
            dev={p["id"]: v for p, v in zip(dev, pd)},
            test={p["id"]: v for p, v in zip(te, pred(te))},
            dev_f1=f,
            epoch=ep,
        )
out["seconds"] = time.time() - t
out["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(out, open(f"results/pred_{tag}.json", "w"))
print("DONE", tag, out["seconds"], out["peak_gb"])
