"""AI-written documents with labels known from the record: python known.py gen | build | score"""

import sys, json, re, random

sys.path.insert(0, "scripts")
from templates import Q, PLACE, UNIT

NM = "Okada Fischer Mehta Dubois Kowal Reyes Hansen Mori Bauer Lindqvist Petrov Sato".split()
F = "tgpwcnq"
W = dict(
    maintenance=(
        "a maintenance work order for a machine",
        "The machine is shut down at {t}. It is restarted {g} minutes after the shutdown. The job is in {p}. {w} does the repair. The spare part needed is {c}. The bolt torque is {n}. {q} locks are applied.",
    ),
    handover=(
        "a shift handover note in a factory",
        "The inspection is at {t}. A sample is taken {g} minutes after the inspection starts. The fault is on {p}. {w} has the next shift. The batch in production is {c}. The temperature is {n}. {q} units failed.",
    ),
    delivery=(
        "a notice about an incoming delivery",
        "The truck arrives at {t}. Unloading ends {g} minutes after the arrival. Unloading is at {p}. {w} receives the goods. The order number is {c}. The load weighs {n}. There are {q} pallets.",
    ),
    booking=(
        "a confirmation for a booked robot cell",
        "The booking starts at {t}. It ends {g} minutes after the start. The booked cell is {p}. {w} supervises the session. Gripper {c} is on the robot. The maximum speed is {n}. {q} people may enter.",
    ),
    production=(
        "a production plan for one product",
        "The run starts at {t}. The tooling changeover is {g} minutes after the start. The run is on {p}. {w} leads the team. The product code is {c}. The cutting speed is {n}. {q} units are scheduled.",
    ),
)
STY = [
    "a friendly e-mail to a colleague",
    "a short formal memo",
    "a chat message in full sentences",
    "a paragraph from a printed notice",
    "spoken notes of a busy supervisor, written down",
    "a polite request to the team",
]
POL = [
    "Make the text shorter.",
    "Make the tone more polite.",
    "Change the order of the information.",
    "Improve the wording and join some sentences.",
    "Write it in a more formal style.",
]
hm = lambda m: f"{m // 60 % 24:02d}:{m % 60:02d}"


def rnd(d, s, r):
    if s == "t":
        return r.randrange(6 * 60, 20 * 60, 5)
    if s == "g":
        return r.randrange(20, 150, 5)
    if s == "p":
        return f"{PLACE[d]} {r.randint(1, 14)}"
    if s == "w":
        return r.choice(["Mr. ", "Ms. "]) + r.choice(NM)
    if s == "c":
        return r.choice("PRSTVWXBH") + r.choice("KLMNRT") + f"-{r.randint(100, 999)}"
    if s == "n":
        u, a, b = UNIT[d]
        return f"{r.randrange(a, b, 5)} {u}"
    return r.randint(2, 12) if d != "production" else r.randrange(100, 1000, 50)


def sent(d, v, k):
    s = [x for x in re.split(r"(?<=\.) (?=[A-Z{])", W[d][1]) if "{%s}" % k in x][0]
    return s.format(**{**v, "t": hm(v["t"])})


def records():
    out = []
    for d in W:
        for n in range(24):
            r = random.Random(f"known{d}{n}")
            v = {k: rnd(d, k, r) for k in F}
            E = []
            for j in range(2):
                kind = r.choices(["one", "one+rewrite", "two", "rewrite"], [35, 25, 20, 20])[0]
                b = dict(v)
                ks = r.sample(F, {"one": 1, "one+rewrite": 1, "two": 2, "rewrite": 0}[kind])
                for k in ks:
                    while b[k] == v[k]:
                        b[k] = rnd(d, k, r)
                E.append(dict(kind=kind, keys=ks, new=b, polish=r.choice(POL) if "rewrite" in kind else ""))
            out.append(dict(id=f"k-{d}-{n}", domain=d, style=r.choice(STY), v=v, edits=E))
    return out


def facts(text):
    T = set()
    s = text

    def one(m):
        h = int(m[1])
        mi = int(m[2] or 0)
        ap = (m[3] or "").lower().replace(".", "")
        if ap:
            h = h % 12 + (12 if ap == "pm" else 0)
        T.add(h * 60 + mi)
        return " "

    s = re.sub(r"\b(\d{1,2})[:.](\d\d)\s*([AaPp]\.?\s?[Mm]\b\.?)?", one, s)
    s = re.sub(r"\b(\d{1,2})()\s*([AaPp]\.?[Mm]\b\.?)", one, s)
    if re.search(r"\bnoon\b", s):
        T.add(720)
    return T, s


NUM = {
    w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())
}


def check(text, v, d):
    """names of the facts that are missing, or that stand beside a second value of the same type"""
    bad = set()
    T, s = facts(text.replace("’", "'"))
    end = v["t"] + v["g"]
    if v["t"] not in T or T - {v["t"], end}:
        bad.add("t")
    D = {int(x) for x in re.findall(r"(\d+)[ -]min(?:ute)?s?\b", s)}
    if D - {v["g"]} or (v["g"] not in D and end not in T) or re.search(r"\bhours?\b", s):
        bad.add("g")
    P = set(re.findall(rf"{PLACE[d]} (\d+)", s, re.I))
    if P != {v["p"].split()[-1]}:
        bad.add("p")
    N = {x for x in NM if re.search(rf"\b{x}\b", s)}
    if N != {v["w"].split()[-1]}:
        bad.add("w")
    if {x.upper() for x in re.findall(r"\b[A-Z]{2}-\d{3}\b", s)} != {v["c"]}:
        bad.add("c")
    u = UNIT[d][0]
    A = set(re.findall(rf"(\d[\d,]*)\s*{re.escape(u)}", s))
    if {a.replace(",", "") for a in A} != {v["n"].split()[0]}:
        bad.add("n")
    R = re.sub(
        rf"\d[\d,]*\s*{re.escape(u)}|(\d+)[ -]min\w*|{PLACE[d]} \d+|[A-Z]{{2}}-\d{{3}}", "", s, flags=re.I
    )
    C = {int(x.replace(",", "")) for x in re.findall(r"\b\d[\d,]*\b", R)} | {
        NUM[w] for w in re.findall(r"[a-z]+", R.lower()) if w in NUM and NUM[w] > 1
    }
    if C != {v["q"]}:
        bad.add("q")
    return bad


if __name__ == "__main__" and sys.argv[1] == "gen":
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    torch.cuda.set_per_process_memory_fraction(0.42)
    torch.manual_seed(11)
    n = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(n, padding_side="left")
    m = AutoModelForCausalLM.from_pretrained(
        n,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        ),
    )

    def gen(ms, s):
        o = []
        for i in range(0, len(ms), 40):
            x = tok(
                [
                    tok.apply_chat_template(
                        [dict(role="user", content=c)], tokenize=False, add_generation_prompt=True
                    )
                    for c in ms[i : i + 40]
                ],
                return_tensors="pt",
                padding=True,
            ).to(0)
            with torch.no_grad():
                y = m.generate(
                    **x, max_new_tokens=230, do_sample=s, **(dict(temperature=0.8, top_p=0.95) if s else {})
                )
            o += [
                t.strip() for t in tok.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)
            ]
            print(len(o), len(ms), flush=True)
        return o

    R = records()
    A = gen(
        [
            f"Write {W[r['domain']][0]} as {r['style']}. Use 70 to 110 words of plain running text without headings, lists or placeholders. It must contain exactly these facts, with these values, and no other times, names, codes or numbers:\n"
            + " ".join(sent(r["domain"], r["v"], k) for k in random.Random(r["id"]).sample(F, 7))
            for r in R
        ],
        True,
    )
    for r, a in zip(R, A):
        r["text"] = a
    J = [(r, e) for r in R for e in r["edits"]]
    B = gen(
        [
            (
                "Revise the text below. "
                + (
                    " ".join(
                        ["This information is new:"] + [sent(r["domain"], e["new"], k) for k in e["keys"]]
                    )
                    if e["keys"]
                    else ""
                )
                + " "
                + (e["polish"] or "Update the text so that it fits.")
                + " Keep all other facts as they are. Return only the full revised text.\n\nText:\n"
                + r["text"]
            )
            for r, e in J
        ],
        False,
    )
    for (r, e), b in zip(J, B):
        e["text"] = b
    json.dump(R, open("results/known_raw.json", "w"), indent=1)
    print("KNOWN GEN DONE")
if __name__ == "__main__" and sys.argv[1] == "build":
    from show_external import ch
    from collections import Counter

    R = json.load(open("results/known_raw.json"))
    out = []
    c = Counter()
    why = Counter()
    for i, r in enumerate(R):
        a = check(r["text"], r["v"], r["domain"])
        c["docs"] += 1
        c["docs ok"] += not a
        why.update("doc " + x for x in a)
        for j, e in enumerate(r["edits"]):
            c["edits"] += 1
            if a:
                continue
            c["edits of ok docs"] += 1
            b = check(e["text"], e["new"], r["domain"])
            d = ch(r["text"], e["text"])
            if b:
                c["edit rejected"] += 1
                why.update("edit " + x for x in b)
                continue
            if not d:
                c["identical"] += 1
                continue
            c["kept"] += 1
            c["kept " + e["kind"]] += 1
            for q in F:
                x, y = r["v"], e["new"]
                lab = int((x["t"] + x["g"]) != (y["t"] + y["g"])) if q == "g" else int(x[q] != y[q])
                out.append(
                    dict(
                        id=f"{r['id']}-{j}-{q}",
                        event=f"{r['id']}-{j}",
                        source=i,
                        domain=r["domain"],
                        kind=e["kind"],
                        slot=q,
                        question=Q[r["domain"]][q][2],
                        before=" ".join(p for p, _ in d) or "(no text)",
                        after=" ".join(p for _, p in d) or "(deleted)",
                        doc=e["text"],
                        docb=r["text"],
                        label=lab,
                    )
                )
    open("data/known.jsonl", "w").write("\n".join(map(json.dumps, out)))
    json.dump(dict(counts=c, why=why), open("results/known_counts.json", "w"))
    print(c, why, len(out), sum(p["label"] for p in out))
