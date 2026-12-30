import json, sys, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

torch.cuda.set_per_process_memory_fraction(0.2)
for tag in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained("models/" + tag)
    m = AutoModelForSequenceClassification.from_pretrained("models/" + tag).cuda().eval()
    P = [json.loads(l) for l in open("data/replay_pairs.jsonl")]
    o = {}
    for i in range(0, len(P), 64):
        c = P[i : i + 64]
        x = tok(
            ["" if tag[:3] == "noq" else p["question"] for p in c],
            [f"Before: {p['before']} After: {p['after']} Document: {p['doc']}" for p in c],
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            s = m(**x).logits.float().softmax(-1)[:, 1].tolist()
        o.update(zip([p["id"] for p in c], s))
    json.dump(o, open(f"results/replay_{tag}.json", "w"))
    print(tag, len(o))
