"""Texts by a language model with labels known from the record.

The model gets the facts of a record and writes a text; then it gets new values and revises the text.
A text is kept only if every fact stands in it exactly once and with the right value.

    python scripts/known.py gen         # writes results/known_raw.json (GPU)
    python scripts/known.py build       # writes data/known.jsonl and results/known_counts.json
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter

from lookback.corpus import ROOT, load_json, save_json
from lookback.documents import clock
from lookback.passages import changed_passages
from templates import PLACE, UNIT, Q

NAMES = "Okada Fischer Mehta Dubois Kowal Reyes Hansen Mori Bauer Lindqvist Petrov Sato".split()
FACTS = "tgpwcnq"  # without the yes/no rule
RECORDS = 24  # per domain
# kind of edit -> weight, facts that change
KINDS = {"one": (35, 1), "one+rewrite": (25, 1), "two": (20, 2), "rewrite": (20, 0)}
NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
CONTENT = dict(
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
STYLES = [
    "a friendly e-mail to a colleague",
    "a short formal memo",
    "a chat message in full sentences",
    "a paragraph from a printed notice",
    "spoken notes of a busy supervisor, written down",
    "a polite request to the team",
]
REWRITES = [
    "Make the text shorter.",
    "Make the tone more polite.",
    "Change the order of the information.",
    "Improve the wording and join some sentences.",
    "Write it in a more formal style.",
]


def draw_value(domain: str, fact: str, rng: random.Random):
    """Like documents.draw_value, with other names, codes and ranges."""
    if fact == "t":
        return rng.randrange(6 * 60, 20 * 60, 5)
    if fact == "g":
        return rng.randrange(20, 150, 5)
    if fact == "p":
        return f"{PLACE[domain]} {rng.randint(1, 14)}"
    if fact == "w":
        return rng.choice(["Mr. ", "Ms. "]) + rng.choice(NAMES)
    if fact == "c":
        return rng.choice("PRSTVWXBH") + rng.choice("KLMNRT") + f"-{rng.randint(100, 999)}"
    if fact == "n":
        unit, low, high = UNIT[domain]
        return f"{rng.randrange(low, high, 5)} {unit}"
    return rng.randint(2, 12) if domain != "production" else rng.randrange(100, 1000, 50)


def fact_sentence(domain: str, record: dict, fact: str) -> str:
    sentences = re.split(r"(?<=\.) (?=[A-Z{])", CONTENT[domain][1])
    sentence = next(s for s in sentences if f"{{{fact}}}" in s)
    return sentence.format(**{**record, "t": clock(record["t"])})


def records() -> list[dict]:
    """The facts of every text, and two edits per text. The text itself is written later."""
    found = []
    for domain in CONTENT:
        for number in range(RECORDS):
            rng = random.Random(f"known{domain}{number}")
            record, edits = {fact: draw_value(domain, fact, rng) for fact in FACTS}, []
            for _ in range(2):
                kind = rng.choices(list(KINDS), [weight for weight, _ in KINDS.values()])[0]
                new, changed = dict(record), rng.sample(FACTS, KINDS[kind][1])
                for fact in changed:
                    while new[fact] == record[fact]:
                        new[fact] = draw_value(domain, fact, rng)
                polish = rng.choice(REWRITES) if "rewrite" in kind else ""
                edits.append({"kind": kind, "keys": changed, "new": new, "polish": polish})
            style = rng.choice(STYLES)
            found.append(
                {"id": f"k-{domain}-{number}", "domain": domain, "style": style, "v": record, "edits": edits}
            )
    return found


def take_times(text: str) -> tuple[set[int], str]:
    """All clock times in minutes, and the text without them."""
    times = set()

    def note(match: re.Match) -> str:
        hour, minute = int(match[1]), int(match[2] or 0)
        half = (match[3] or "").lower().replace(".", "")
        if half:
            hour = hour % 12 + (12 if half == "pm" else 0)
        times.add(hour * 60 + minute)
        return " "

    text = re.sub(r"\b(\d{1,2})[:.](\d\d)\s*([AaPp]\.?\s?[Mm]\b\.?)?", note, text)
    text = re.sub(r"\b(\d{1,2})()\s*([AaPp]\.?[Mm]\b\.?)", note, text)
    if re.search(r"\bnoon\b", text):
        times.add(12 * 60)
    return times, text


def wrong_facts(text: str, record: dict, domain: str) -> set[str]:
    """Facts that are missing from the text, or stand beside a second value of the same type."""
    wrong = set()
    times, rest = take_times(text.replace("’", "'"))
    end = record["t"] + record["g"]
    if record["t"] not in times or times - {record["t"], end}:
        wrong.add("t")
    durations = {int(x) for x in re.findall(r"(\d+)[ -]min(?:ute)?s?\b", rest)}
    second_time_given = record["g"] in durations or end in times
    if durations - {record["g"]} or not second_time_given or re.search(r"\bhours?\b", rest):
        wrong.add("g")
    if set(re.findall(rf"{PLACE[domain]} (\d+)", rest, re.I)) != {record["p"].split()[-1]}:
        wrong.add("p")
    if {name for name in NAMES if re.search(rf"\b{name}\b", rest)} != {record["w"].split()[-1]}:
        wrong.add("w")
    if {code.upper() for code in re.findall(r"\b[A-Z]{2}-\d{3}\b", rest)} != {record["c"]}:
        wrong.add("c")
    unit = re.escape(UNIT[domain][0])
    amounts = {a.replace(",", "") for a in re.findall(rf"(\d[\d,]*)\s*{unit}", rest)}
    if amounts != {record["n"].split()[0]}:
        wrong.add("n")
    other_numbers = rf"\d[\d,]*\s*{unit}|(\d+)[ -]min\w*|{PLACE[domain]} \d+|[A-Z]{{2}}-\d{{3}}"
    rest = re.sub(other_numbers, "", rest, flags=re.I)
    counts = {int(x.replace(",", "")) for x in re.findall(r"\b\d[\d,]*\b", rest)}
    # "one" is often no count
    counts |= {NUMBER_WORDS.index(w) for w in re.findall(r"[a-z]+", rest.lower()) if w in NUMBER_WORDS[2:]}
    if counts != {record["q"]}:
        wrong.add("q")
    return wrong


def writing_request(entry: dict) -> str:
    domain = entry["domain"]
    order = random.Random(entry["id"]).sample(FACTS, len(FACTS))
    return (
        f"Write {CONTENT[domain][0]} as {entry['style']}. Use 70 to 110 words of plain running text without "
        "headings, lists or placeholders. It must contain exactly these facts, with these values, and no "
        "other times, names, codes or numbers:\n"
        + " ".join(fact_sentence(domain, entry["v"], fact) for fact in order)
    )


def revision_request(entry: dict, edit: dict) -> str:
    new = [fact_sentence(entry["domain"], edit["new"], fact) for fact in edit["keys"]]
    news = " ".join(["This information is new:", *new]) if new else ""
    return (
        f"Revise the text below. {news} {edit['polish'] or 'Update the text so that it fits.'} Keep all other "
        f"facts as they are. Return only the full revised text.\n\nText:\n{entry['text']}"
    )


def generate() -> None:
    import torch

    from lookback.qwen import Qwen

    torch.manual_seed(11)
    qwen, entries = Qwen(), records()
    written = qwen.reply([writing_request(e) for e in entries], tokens=230, batch=40, temperature=0.8)
    for entry, text in zip(entries, written, strict=True):
        entry["text"] = text
    edits = [(entry, edit) for entry in entries for edit in entry["edits"]]
    revised = qwen.reply([revision_request(*e) for e in edits], tokens=230, batch=40)
    for (_, edit), text in zip(edits, revised, strict=True):
        edit["text"] = text
    save_json("results/known_raw.json", entries, indent=1)


def changes_answer(fact: str, old: dict, new: dict) -> bool:
    if fact == "g":  # the question is about the second time, not about the duration
        return old["t"] + old["g"] != new["t"] + new["g"]
    return old[fact] != new[fact]


def build() -> None:
    pairs, counts, reasons = [], Counter(), Counter()
    for source, entry in enumerate(load_json("results/known_raw.json")):
        domain, text = entry["domain"], entry["text"]
        wrong = wrong_facts(text, entry["v"], domain)
        counts["docs"] += 1
        counts["docs ok"] += not wrong
        reasons.update(f"doc {fact}" for fact in sorted(wrong))
        for j, edit in enumerate(entry["edits"]):
            counts["edits"] += 1
            if wrong:
                continue
            counts["edits of ok docs"] += 1
            wrong_after = wrong_facts(edit["text"], edit["new"], domain)
            passages = changed_passages(text, edit["text"])
            if wrong_after:
                counts["edit rejected"] += 1
                reasons.update(f"edit {fact}" for fact in sorted(wrong_after))
                continue
            if not passages:
                counts["identical"] += 1
                continue
            counts["kept"] += 1
            counts[f"kept {edit['kind']}"] += 1
            for fact in FACTS:
                pairs.append(
                    {
                        "id": f"{entry['id']}-{j}-{fact}",
                        "event": f"{entry['id']}-{j}",
                        "source": source,
                        "domain": domain,
                        "kind": edit["kind"],
                        "slot": fact,
                        "question": Q[domain][fact][2],
                        "before": " ".join(old for old, _ in passages) or "(no text)",
                        "after": " ".join(new for _, new in passages) or "(deleted)",
                        "doc": edit["text"],
                        "docb": text,
                        "label": int(changes_answer(fact, entry["v"], edit["new"])),
                    }
                )
    (ROOT / "data/known.jsonl").write_text("\n".join(map(json.dumps, pairs)))
    save_json("results/known_counts.json", {"counts": counts, "why": reasons})
    print(counts, reasons, len(pairs), "pairs,", sum(p["label"] for p in pairs), "positive")


if __name__ == "__main__":
    {"gen": generate, "build": build}[sys.argv[1]]()
