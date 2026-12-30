"""Work documents that follow a record of facts, the edits made to them, and the answers they give.

A state holds the sentences ("S": template s, on, time format f, lead-in words) and the record ("v").
Templates: | ends a sentence, || a paragraph, {t} is a fact, [yes/no] the two wordings of a rule.
"""

from __future__ import annotations

import copy
import random
import re

from lookback.corpus import FACTS
from templates import PLACE, UNIT, Q

VERSIONS = 11
ABSENT = "absent"
# test documents use names, codes and lead-in words that never appear in training
NAMES = {
    "train": "Tanaka Suzuki Miller Rossi Novak Khan Weber Silva Ito Moreau Larsen Costa".split(),
    "test": "Okada Fischer Mehta Dubois Kowal Reyes Hansen Mori".split(),
}
LEADS = {
    "train": ["Please note: ", "As planned: ", "For information: ", "Reminder: "],
    "test": ["Kindly note: ", "Just to confirm: ", "To repeat: "],
}
CODE_LETTERS = {"train": "ABDEFGHK", "test": "PRSTVWX"}
EDIT_KINDS = {
    "value": 50, "rule": 10, "delete": 8, "restore": 6, "reword": 14, "format": 8, "filler": 4,
}  # fmt: skip


def vocabulary(split: str) -> str:
    """Development documents share the words of the training documents."""
    return "test" if split == "test" else "train"


def clock(minutes: int, twelve_hours: int = 0) -> str:
    hour, minute = divmod(minutes % 1440, 60)
    if not twelve_hours:
        return f"{hour:02d}:{minute:02d}"
    return f"{(hour - 1) % 12 + 1}:{minute:02d} {'a.m.' if hour < 12 else 'p.m.'}"


def draw_value(domain: str, fact: str, rng: random.Random, split: str):
    words = vocabulary(split)
    if fact == "t":
        return rng.randrange(7 * 60, 18 * 60, 5)
    if fact == "g":
        return rng.randrange(20, 150, 5)
    if fact == "p":
        return f"{PLACE[domain]} {rng.randint(1, 12)}"
    if fact == "w":
        return ("Mr. " if rng.random() < 0.5 else "Ms. ") + rng.choice(NAMES[words])
    if fact == "c":
        return rng.choice(CODE_LETTERS[words]) + rng.choice("KLMNRT") + f"-{rng.randint(100, 999)}"
    if fact == "n":
        unit, low, high = UNIT[domain]
        return f"{rng.randrange(low, high, 5)} {unit}"
    if fact == "q":
        return rng.randint(2, 12) if domain != "production" else rng.randrange(100, 1000, 50)
    if fact == "y":
        return rng.random() < 0.5
    raise ValueError(f"unknown fact {fact}")


def facts_in(template: str) -> list[str]:
    return re.findall(r"\{(\w)\}", template) + (["y"] if "[" in template else [])


def render(sentence: dict, record: dict) -> str | None:
    """Text of a sentence, or None if it is deleted."""
    if not sentence["on"]:
        return None
    text = sentence["s"]
    rule = re.search(r"\[(.*)/(.*)\]", text)
    if rule:
        text = text[: rule.start()] + (rule[1] if record["y"] else rule[2]) + text[rule.end() :]

    def value(match: re.Match) -> str:
        return clock(record["t"], sentence["f"]) if match[1] == "t" else str(record[match[1]])

    return sentence["lead"] + re.sub(r"\{(\w)\}", value, text)


def texts(state: dict) -> list[str | None]:
    return [render(sentence, state["v"]) for sentence in state["S"]]


def full_text(state: dict) -> str:
    return " ".join(text for text in texts(state) if text)


def answer(state: dict, fact: str) -> str:
    """Answer to the question about a fact, from the record. The second time also needs the first."""
    present = {f for sentence in state["S"] if sentence["on"] for f in facts_in(sentence["s"])}
    record = state["v"]
    if fact == "g":
        return clock(record["t"] + record["g"]) if {"t", "g"} <= present else ABSENT
    if fact not in present:
        return ABSENT
    return clock(record["t"]) if fact == "t" else str(record[fact])


def edit(state: dict, domain: str, split: str, rng: random.Random) -> dict | None:
    """A copy of the state with one random edit, or None if the drawn kind is not possible here."""
    new = copy.deepcopy(state)
    sentences, record = new["S"], new["v"]
    kind = rng.choices(list(EDIT_KINDS), list(EDIT_KINDS.values()))[0]
    leads = LEADS[vocabulary(split)]
    with_facts = [i for i, s in enumerate(sentences) if s["on"] and facts_in(s["s"])]
    if kind == "value":
        i = rng.choice(with_facts)
        values = [f for f in facts_in(sentences[i]["s"]) if f != "y"]
        if not values:
            return None
        fact = rng.choice(values)
        old = record[fact]
        while record[fact] == old:
            record[fact] = draw_value(domain, fact, rng, split)
    elif kind == "rule":
        rules = [i for i in with_facts if "y" in facts_in(sentences[i]["s"])]
        if not rules:
            return None
        i = rules[0]
        record["y"] = not record["y"]
    elif kind == "delete":
        if len(with_facts) < 6:
            return None
        i = rng.choice(with_facts)
        sentences[i]["on"] = False
    elif kind == "restore":
        deleted = [i for i, s in enumerate(sentences) if not s["on"]]
        if not deleted:
            return None
        i = rng.choice(deleted)
        sentences[i]["on"] = True
    elif kind == "reword":
        i = rng.choice(with_facts)
        old = sentences[i]["lead"]
        sentences[i]["lead"] = rng.choice([lead for lead in [*leads, ""] if lead != old])
    elif kind == "format":
        times = [i for i in with_facts if "t" in facts_in(sentences[i]["s"])]
        if not times:
            return None
        i = times[0]
        sentences[i]["f"] ^= 1
    else:
        without_facts = [i for i, s in enumerate(sentences) if s["on"] and not facts_in(s["s"])]
        if not without_facts:
            return None
        i = without_facts[0]
        sentences[i]["lead"] = "" if sentences[i]["lead"] else leads[0]
    new["last"] = (kind, i)
    return new


def make_document(
    domain: str, family: str, split: str, template: str, number: int, rng: random.Random
) -> dict:
    """A document with ten edits in a row. `split` also decides which words it may use."""
    sentences, paragraph_of = [], []
    for p, paragraph in enumerate(template.split("||")):
        for sentence in paragraph.split("|"):
            sentences.append({"s": sentence, "on": True, "f": 0, "lead": ""})
            paragraph_of.append(p)
    words = "test" if split == "fresh" else split
    states = [{"S": sentences, "v": {f: draw_value(domain, f, rng, words) for f in FACTS}}]
    while len(states) < VERSIONS:
        new = edit(states[-1], domain, words, rng)
        if new:
            states.append(new)
    return {
        "id": f"{family}-{number}",
        "domain": domain,
        "family": family,
        "split": split,
        "par": paragraph_of,
        "texts": [texts(state) for state in states],
        "edits": [state["last"] for state in states[1:]],
        "slots": [facts_in(s["s"]) for s in sentences],
        "states": states,
    }


def review_pairs(document: dict) -> tuple[list[dict], dict]:
    """What a session needs: for every changed sentence, first against last version, a pair per fact.

    A pair is labelled 1 if undoing the change of this sentence alone would change the answer.
    Returns the pairs, and the changed sentences ("cand") with the facts each one changes ("rel").
    """
    first, last = document["states"][0], document["states"][-1]
    before, after = texts(first), texts(last)
    changed = [i for i in range(len(before)) if before[i] != after[i]]
    pairs, changes = [], {}
    for i in changed:
        undone = copy.deepcopy(last)
        undone["S"][i] = first["S"][i]
        for fact in facts_in(first["S"][i]["s"]):
            undone["v"][fact] = first["v"][fact]
        changes[i] = [fact for fact in FACTS if answer(undone, fact) != answer(last, fact)]
        for fact in FACTS:
            pairs.append(
                {
                    "id": f"{document['id']}|{i}|{fact}",
                    "split": document["split"],
                    "question": Q[document["domain"]][fact][2],
                    "slot": fact,
                    "before": before[i] or "(no text)",
                    "after": after[i] or "(deleted)",
                    "doc": full_text(last),
                    "docb": full_text(first),
                    "label": int(fact in changes[i]),
                }
            )
    return pairs, {"cand": changed, "rel": changes}
