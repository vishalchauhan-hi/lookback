# prints the sentence-level changes of the AI edits, without any prediction, for labelling
import json, re, difflib

sp = lambda t: [
    s
    for s in re.split(
        r'(?<=[.!?])\s+(?=[A-Z"])|\n+', t.replace("Mr. ", "Mr.").replace("Ms. ", "Ms.").replace("Dr. ", "Dr.")
    )
    if s.strip()
]


def ch(a, b):
    a, b = sp(a), sp(b)
    o = []
    for t, i, j, k, l in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if t != "equal":
            o.append((" ".join(a[i:j]), " ".join(b[k:l])))
    return o


if __name__ == "__main__":
    last = None
    for e in json.load(open("results/external_raw.json")):
        if e["before"] != last:
            print("\n###", e["domain"], e["before"].replace("\n", " "))
            last = e["before"]
        print(
            e["id"],
            "|",
            e["instruction"][:38],
            "|",
            " // ".join(f"- {x} + {y}" for x, y in ch(e["before"], e["after"])).replace("\n", " "),
        )
