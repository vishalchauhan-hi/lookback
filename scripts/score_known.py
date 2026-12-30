import json, torch, os, sys
from transformers import AutoTokenizer, AutoModelForSequenceClassification

torch.cuda.set_per_process_memory_fraction(0.15)
P = [json.loads(l) for l in open("data/known.jsonl")]
o = json.load(open("results/known_scores.json")) if os.path.exists("results/known_scores.json") else {}
for tag in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained("models/" + tag)
    m = AutoModelForSequenceClassification.from_pretrained("models/" + tag).cuda().eval()
    o[tag] = {}
    for i in range(0, len(P), 32):
        c = P[i : i + 32]
        x = tok(
            ["" if tag[:3] == "noq" else p["question"] for p in c],
            [f"Before: {p['before']} After: {p['after']} Document: {p['doc']}" for p in c],
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            s = m(**x).logits.float().softmax(-1)[:, 1].tolist()
        o[tag].update(zip([p["id"] for p in c], s))
json.dump(o, open("results/known_scores.json", "w"))
