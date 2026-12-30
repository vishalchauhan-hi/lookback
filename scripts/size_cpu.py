"""Time per question on four CPU threads, without a GPU. python scripts/size_cpu.py main_17 base_17 large_17"""

import json, sys, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

torch.set_num_threads(4)
T = [p for p in map(json.loads, open("data/pairs.jsonl")) if p["split"] == "test"][:60]
cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
o = dict(cpu=cpu, threads=4)
for tag in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained("models/" + tag)
    m = AutoModelForSequenceClassification.from_pretrained("models/" + tag, torch_dtype=torch.float32).eval()
    o[tag] = {}
    for b, n in ((1, 24), (16, 9)):
        t = []
        for r in range(n):
            c = T[r : r + b]
            x = tok(
                [p["question"] for p in c],
                [f"Before: {p['before']} After: {p['after']} Document: {p['doc']}" for p in c],
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            )
            s = time.perf_counter()
            with torch.no_grad():
                m(**x)
            if r > 3:
                t.append(1000 * (time.perf_counter() - s))
        t.sort()
        o[tag][f"ms_batch{b}"] = t[len(t) // 2]
json.dump(o, open("results/size_cpu.json", "w"), indent=1)
print(json.dumps(o))
