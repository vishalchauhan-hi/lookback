import json, torch, re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

torch.cuda.set_per_process_memory_fraction(0.42)
n = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(n, padding_side="left")
m = AutoModelForCausalLM.from_pretrained(
    n,
    device_map={"": 0},
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    ),
)
P = [json.loads(l) for l in open("data/pairs.jsonl")]
P = __import__("random").Random(3).sample([p for p in P if p["split"] == "test"], 500)
K = sorted({(p[k], p["question"]) for p in P for k in ("doc", "docb")}, key=lambda z: len(z[0]))
A = {}
for i in range(0, len(K), 48):
    c = K[i : i + 48]
    t = [
        tok.apply_chat_template(
            [
                dict(
                    role="user",
                    content=f"Document:\n{d}\n\nQuestion: {q}\nAnswer with the value only (time as 24-hour HH:MM, calculated if necessary; yes or no for yes/no questions). If the document does not say, answer: absent.",
                )
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for d, q in c
    ]
    x = tok(t, return_tensors="pt", padding=True).to(0)
    with torch.no_grad():
        o = m.generate(**x, max_new_tokens=14, do_sample=False)
    for k, a in zip(c, tok.batch_decode(o[:, x["input_ids"].shape[1] :], skip_special_tokens=True)):
        A[k] = a.strip()
    if i % 96 == 0:
        print(i, len(K), flush=True)
N = lambda s: re.sub(r"[^\w:]", "", s.lower().split("\n")[0])
json.dump(
    {
        p["id"]: [
            A[(p["docb"], p["question"])],
            A[(p["doc"], p["question"])],
            int(N(A[(p["docb"], p["question"])]) != N(A[(p["doc"], p["question"])])),
        ]
        for p in P
    },
    open("results/qwen_sub.json", "w"),
)
print("QWEN DONE")
