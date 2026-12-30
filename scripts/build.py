import random, json, re, copy
from templates import *

SP = ["train"] * 5 + ["dev"] + ["test"] * 2
NAMES = dict(
    train="Tanaka Suzuki Miller Rossi Novak Khan Weber Silva Ito Moreau Larsen Costa".split(),
    test="Okada Fischer Mehta Dubois Kowal Reyes Hansen Mori".split(),
)
LEAD = dict(
    train=["Please note: ", "As planned: ", "For information: ", "Reminder: "],
    test=["Kindly note: ", "Just to confirm: ", "To repeat: "],
)
ABS = "absent"


def tm(m, style=0):
    m %= 1440
    h, mi = divmod(m, 60)
    return (
        f"{h:02d}:{mi:02d}" if style == 0 else f"{(h - 1) % 12 + 1}:{mi:02d} {'a.m.' if h < 12 else 'p.m.'}"
    )


def rnd(d, s, r, sp):
    if s == "t":
        return r.randrange(7 * 60, 18 * 60, 5)
    if s == "g":
        return r.randrange(20, 150, 5)
    if s == "p":
        return f"{PLACE[d]} {r.randint(1, 12)}"
    if s == "w":
        return ("Mr. " if r.random() < 0.5 else "Ms. ") + r.choice(NAMES["test" if sp == "test" else "train"])
    if s == "c":
        return (
            (r.choice("ABDEFGHK") if sp != "test" else r.choice("PRSTVWX"))
            + r.choice("KLMNRT")
            + f"-{r.randint(100, 999)}"
        )
    if s == "n":
        u, a, b = UNIT[d]
        return f"{r.randrange(a, b, 5)} {u}"
    if s == "q":
        return r.randint(2, 12) if d != "production" else r.randrange(100, 1000, 50)
    if s == "y":
        return r.random() < 0.5


def slots(s):
    x = re.findall(r"\{(\w)\}", s)
    return x + (["y"] if "[" in s else [])


def render(st, v):
    if not st["on"]:
        return None
    s = st["s"]
    m = re.search(r"\[(.*)/(.*)\]", s)
    if m:
        s = s[: m.start()] + (m[1] if v["y"] else m[2]) + s[m.end() :]
    s = re.sub(r"\{(\w)\}", lambda m: tm(v["t"], st["f"]) if m[1] == "t" else str(v[m[1]]), s)
    return st["lead"] + s


def ans(state, q):
    on = {x for st in state["S"] if st["on"] for x in slots(st["s"])}
    v = state["v"]
    if q == "g":
        return tm(v["t"] + v["g"]) if {"t", "g"} <= on else ABS
    if q not in on:
        return ABS
    return tm(v["t"]) if q == "t" else str(v[q])


def texts(state):
    return [render(st, state["v"]) for st in state["S"]]


def edit(state, d, sp, r):
    s = copy.deepcopy(state)
    S = s["S"]
    k = r.choices(
        ["value", "rule", "delete", "restore", "reword", "format", "filler"], [50, 10, 8, 6, 14, 8, 4]
    )[0]
    facts = [i for i, x in enumerate(S) if x["on"] and slots(x["s"])]
    if k == "value":
        i = r.choice(facts)
        c = [x for x in slots(S[i]["s"]) if x != "y"]
        if not c:
            return None
        x = r.choice(c)
        o = s["v"][x]
        while s["v"][x] == o:
            s["v"][x] = rnd(d, x, r, sp)
    elif k == "rule":
        i = [i for i in facts if "y" in slots(S[i]["s"])]
        if not i:
            return None
        i = i[0]
        s["v"]["y"] = not s["v"]["y"]
    elif k == "delete":
        if len(facts) < 6:
            return None
        i = r.choice(facts)
        S[i]["on"] = False
    elif k == "restore":
        c = [i for i, x in enumerate(S) if not x["on"]]
        if not c:
            return None
        i = r.choice(c)
        S[i]["on"] = True
    elif k == "reword":
        i = r.choice(facts)
        o = S[i]["lead"]
        S[i]["lead"] = r.choice([x for x in LEAD["test" if sp == "test" else "train"] + [""] if x != o])
    elif k == "format":
        i = [i for i in facts if "t" in slots(S[i]["s"])]
        if not i:
            return None
        i = i[0]
        S[i]["f"] ^= 1
    else:
        i = [i for i, x in enumerate(S) if x["on"] and not slots(x["s"])]
        if not i:
            return None
        i = i[0]
        S[i]["lead"] = "" if S[i]["lead"] else LEAD["test" if sp == "test" else "train"][0]
    s["last"] = (k, i)
    return s


docs = []
pairs = []
for d in T:
    for f, t in enumerate(T[d]):
        sp = SP[f]
        for n in range(10):
            r = random.Random(f"{d}{f}{n}")
            S = []
            par = []
            for pi, p in enumerate(t.split("||")):
                for x in p.split("|"):
                    S.append(dict(s=x, on=True, f=0, lead=""))
                    par.append(pi)
            st = dict(S=S, v={x: rnd(d, x, r, sp) for x in "tgpwcnqy"})
            states = [st]
            while len(states) < 11:
                z = edit(states[-1], d, sp, r)
                if z:
                    states.append(z)
            did = f"{d}-{f}-{n}"
            docs.append(
                dict(
                    id=did,
                    domain=d,
                    family=f"{d}-{f}",
                    split=sp,
                    par=par,
                    texts=[texts(x) for x in states],
                    edits=[x["last"] for x in states[1:]],
                    slots=[slots(x["s"]) for x in S],
                    states=states,
                )
            )
            for e in range(1, 11):
                a, b = states[e - 1], states[e]
                k, i = b["last"]
                ch = [q for q in "tgpwcnqy" if ans(a, q) != ans(b, q)]
                un = [q for q in "tgpwcnqy" if q not in ch]
                qs = [(r.choice(ch), 1), (r.choice(un), 0)] if ch else [(q, 0) for q in r.sample(un, 2)]
                for q, y in qs:
                    forms = Q[d][q]
                    qt = forms[2] if sp == "test" else forms[r.randrange(2)]
                    pairs.append(
                        dict(
                            id=f"{did}-{e}-{q}",
                            event=f"{did}-{e}",
                            split=sp,
                            family=f"{d}-{f}",
                            domain=d,
                            kind=k,
                            slot=q,
                            indirect=bool(y and q == "g" and "g" not in slots(b["S"][i]["s"])),
                            paired=bool(ch),
                            question=qt,
                            before=texts(a)[i] or "(no text)",
                            after=texts(b)[i] or "(deleted)",
                            doc=" ".join(x for x in texts(b) if x),
                            docb=" ".join(x for x in texts(a) if x),
                            label=y,
                        )
                    )
if __name__ == "__main__":
    json.dump(docs, open("data/docs.json", "w"))
    open("data/pairs.jsonl", "w").write("\n".join(map(json.dumps, pairs)))
    from collections import Counter

    print(
        len(docs),
        len(pairs),
        Counter((p["split"], p["label"]) for p in pairs),
        Counter(p["kind"] for p in pairs if p["split"] == "test"),
        sum(p["indirect"] for p in pairs),
    )
    tr = {p["before"] + p["after"] + p["question"] for p in pairs if p["split"] != "test"}
    print(
        "overlap", sum(p["before"] + p["after"] + p["question"] in tr for p in pairs if p["split"] == "test")
    )
    for p in random.Random(1).sample(pairs, 5):
        print({k: p[k] for k in ("kind", "question", "before", "after", "label", "indirect")})
