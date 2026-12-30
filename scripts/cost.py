"""Input length, latency and memory of the classifier, and of Qwen answering twice."""

import json, time, numpy as np, torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

P = [p for p in map(json.loads, open("data/pairs.jsonl")) if p["split"] == "test"][:400]
o = {}
tok = AutoTokenizer.from_pretrained("models/main_17")
txt = lambda p: (p["question"], f"Before: {p['before']} After: {p['after']} Document: {p['doc']}")
ln = [len(tok(*txt(p))["input_ids"]) for p in map(json.loads, open("data/pairs.jsonl"))]
o["tokens"] = dict(median=float(np.median(ln)), max=max(ln), over256=sum(v > 256 for v in ln))
for n in ("external", "known"):
    l = [len(tok(*txt(p))["input_ids"]) for p in map(json.loads, open(f"data/{n}.jsonl"))]
    o["tokens_" + n] = dict(median=float(np.median(l)), max=max(l))
for dev in ("cuda", "cpu"):
    if dev == "cpu":
        torch.set_num_threads(4)
    m = (
        AutoModelForSequenceClassification.from_pretrained("models/main_17", torch_dtype=torch.float32)
        .to(dev)
        .eval()
    )
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
        o["params_m"] = sum(p.numel() for p in m.parameters()) / 1e6
    for b in (1, 16):
        T = []
        for r in range(45 if dev == "cuda" else 15):
            x = tok(
                [txt(p)[0] for p in P[r : r + b]],
                [txt(p)[1] for p in P[r : r + b]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad():
                m(**x).logits.cpu()
            if r > 4:
                T.append(1000 * (time.perf_counter() - t))
        o[f"small_{dev}_batch{b}_ms"] = dict(median=float(np.median(T)), p90=float(np.quantile(T, 0.9)))
    if dev == "cuda":
        o["small_gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    del m
    torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
n = "Qwen/Qwen2.5-7B-Instruct"
tk = AutoTokenizer.from_pretrained(n)
m = AutoModelForCausalLM.from_pretrained(
    n,
    device_map={"": 0},
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    ),
)
T = []
for p in P[:25]:
    t = time.perf_counter()
    for d in (p["docb"], p["doc"]):
        x = tk(
            tk.apply_chat_template(
                [
                    dict(
                        role="user",
                        content=f"Document:\n{d}\n\nQuestion: {p['question']}\nAnswer with the value only (time as 24-hour HH:MM, calculated if necessary; yes or no for yes/no questions). If the document does not say, answer: absent.",
                    )
                ],
                tokenize=False,
                add_generation_prompt=True,
            ),
            return_tensors="pt",
        ).to(0)
        with torch.no_grad():
            m.generate(**x, max_new_tokens=14, do_sample=False)
    T.append(1000 * (time.perf_counter() - t))
o["qwen_two_answers_ms"] = dict(median=float(np.median(T[5:])), p90=float(np.quantile(T[5:], 0.9)))
o["qwen_gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
o["gpu"] = torch.cuda.get_device_name(0)
o["note"] = "GPU shared with another training job during the measurement"
json.dump(o, open("results/cost.json", "w"), indent=1)
print(json.dumps(o))
