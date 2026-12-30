import json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

torch.cuda.set_per_process_memory_fraction(0.42)
torch.manual_seed(5)
n = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(n, padding_side="left")
m = AutoModelForCausalLM.from_pretrained(
    n,
    device_map={"": 0},
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
    ),
)
W = dict(
    maintenance="a maintenance work order for one machine. Mention when the machine is stopped, when it runs again, where it is, who does the repair, which spare part is used, a bolt torque, how many locks are applied, and whether a hot work permit is needed",
    handover="a shift handover note in a factory. Mention the time of the next inspection, when a sample is taken, which line has a fault, who has the next shift, the batch number, the oven temperature, the number of rejected units, and whether the bypass valve may be opened",
    delivery="a notice about an incoming delivery. Mention when the truck arrives, when unloading is finished, which dock is used, who receives the goods, the order number, the weight, the number of pallets, and whether a forklift licence is needed",
    booking="a confirmation for a booked robot cell. Mention the start, the end, which cell it is, who supervises, which gripper is mounted, the speed limit, how many people may enter, and whether safety training is needed",
    production="a production plan for one product. Mention the start of the run, the time of the tooling change, the line, the team leader, the product code, the cutting speed, the number of units, and whether overtime is approved",
)
STY = [
    "a friendly e-mail to a colleague",
    "a short formal memo",
    "a chat message in full sentences",
    "a paragraph from a printed notice",
    "notes dictated by a tired supervisor",
]
ED = [
    "Something came up: move the start (or the first time mentioned) 40 minutes later. Update the text.",
    "Make this text shorter and easier to read.",
    "Another person takes over from the person named. Pick a new name and update the text.",
    "The yes/no rule in the text (permit, valve, licence, training or overtime) is now the opposite. Update the text.",
    "Rewrite this in a more polite tone.",
    "Change one quantity in the text to a different value and leave the rest alone.",
    "The place changed. Update it, and improve the wording of the rest a little.",
    "Fix the grammar and vary the sentence openings.",
    "The code or number of the part, batch, order, gripper or product was wrong. Correct it to a new one.",
    "Remove one detail that you think the reader does not need.",
]


def gen(ms, mx, s=True):
    o = []
    for i in range(0, len(ms), 25):
        x = tok(
            [
                tok.apply_chat_template(
                    [dict(role="user", content=c)], tokenize=False, add_generation_prompt=True
                )
                for c in ms[i : i + 25]
            ],
            return_tensors="pt",
            padding=True,
        ).to(0)
        with torch.no_grad():
            y = m.generate(
                **x, max_new_tokens=mx, do_sample=s, **(dict(temperature=0.9, top_p=0.95) if s else {})
            )
        o += [t.strip() for t in tok.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)]
    return o


keys = [(d, s) for d in W for s in range(5)]
docs = gen(
    [
        f"Write {W[d]}. Style: {STY[s]}. Use 80 to 120 words of plain running text, without headings, lists or placeholders. Invent realistic values."
        for d, s in keys
    ],
    230,
)
req = [
    (k, t, ED[(2 * i + j * 3 + i // 5) % 10]) for i, (k, t) in enumerate(zip(keys, docs)) for j in range(4)
]
new = gen([f"{e} Return only the full revised text.\n\nText:\n{t}" for _, t, e in req], 260, False)
json.dump(
    [
        dict(id=f"x{i}", domain=k[0], style=STY[k[1]], instruction=e, before=t, after=a, model=n)
        for i, ((k, t, e), a) in enumerate(zip(req, new))
    ],
    open("results/external_raw.json", "w"),
    indent=1,
)
print("EXT DONE")
