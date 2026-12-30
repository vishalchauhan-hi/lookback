"""Scores of all model sizes on every test, time and memory. python scripts/size_eval.py main_17 main_29 ... (names in models/)"""

import json, sys, time, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

rd = lambda f: [json.loads(l) for l in open(f"data/{f}.jsonl")]
txt = lambda c: (
    [p["question"] for p in c],
    [f"Before: {p['before']} After: {p['after']} Document: {p['doc']}" for p in c],
)
SETS = dict(
    known=(rd("known"), 32, 512), external=(rd("external"), 32, 512), replay=(rd("replay_pairs"), 64, 256)
)
T = [p for p in rd("pairs") if p["split"] == "test"][:120]
for tag in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained("models/" + tag)
    m = (
        AutoModelForSequenceClassification.from_pretrained("models/" + tag, torch_dtype=torch.float32)
        .cuda()
        .eval()
    )
    o = dict(params_m=sum(p.numel() for p in m.parameters()) / 1e6)
    for n, (P, b, L) in SETS.items():
        o[n] = {}
        for i in range(0, len(P), b):
            c = P[i : i + b]
            x = tok(*txt(c), truncation=True, max_length=L, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                o[n].update(zip([p["id"] for p in c], m(**x).logits.float().softmax(-1)[:, 1].tolist()))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for b in (1, 16):
        t = []
        for r in range(100):
            x = tok(
                *txt(T[r : r + b]), truncation=True, max_length=256, padding=True, return_tensors="pt"
            ).to("cuda")
            torch.cuda.synchronize()
            s = time.perf_counter()
            with torch.no_grad():
                m(**x).logits.cpu()
            if r > 9:
                t.append(1000 * (time.perf_counter() - s))
        t.sort()
        o[f"ms_batch{b}"] = dict(median=t[45], p90=t[81])
    o["inference_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(o, open(f"results/size_{tag}.json", "w"))
    print(tag, {k: v for k, v in o.items() if k not in SETS}, flush=True)
    del m
    torch.cuda.empty_cache()
