# Labels by an LLM (Claude, 2026-12-29) from the before/after text, before any prediction was made. Letters: answers that changed.
import json
from templates import Q
from show_external import ch

CH = dict(
    x0="tg",
    x1="gqy",
    x4="w",
    x5="n",
    x6="c",
    x10="g",
    x11="y",
    x14="w",
    x15="n",
    x16="c",
    x23="t",
    x24="y",
    x26="q",
    x28="q",
    x29="c",
    x33="t",
    x34="yw",
    x36="y",
    x37="w",
    x38="n",
    x39="c",
    x41="n",
    x42="c",
    x46="t",
    x47="y",
    x49="y",
    x50="w",
    x51="n",
    x56="tg",
    x57="y",
    x59="y",
    x60="q",
    x64="n",
    x65="p",
    x70="q",
    x73="wp",
    x74="n",
    x75="p",
    x77="c",
    x79="t",
    x82="t",
    x83="y",
    x86="w",
    x87="n",
    x88="c",
    x92="t",
    x93="y",
    x96="wp",
    x97="n",
    x98="c",
    x99="pc",
)
UNASKED = dict(
    x1="gq", x10="g", x34="w", x60="q", x65="p", x70="q", x73="p", x75="p", x77="c", x96="p", x99="pc"
)
SKIP = {("x52", "c")}  # "Order No." became "Batch No." with the same number: unclear
E = json.load(open("results/external_raw.json"))
out = []
n = 0
for e in E:
    d = ch(e["before"], e["after"])
    if not d:
        continue
    n += 1
    for q in "tgpwcnqy":
        if (e["id"], q) in SKIP:
            continue
        out.append(
            dict(
                id=f"{e['id']}-{q}",
                event=e["id"],
                source=E.index(e) // 4,
                domain=e["domain"],
                slot=q,
                question=Q[e["domain"]][q][2],
                before=" ".join(a for a, _ in d) or "(no text)",
                after=" ".join(b for _, b in d) or "(deleted)",
                doc=e["after"],
                docb=e["before"],
                label=int(q in CH.get(e["id"], "")),
            )
        )
open("data/external.jsonl", "w").write("\n".join(map(json.dumps, out)))
print(
    n,
    "edits",
    len(out),
    "pairs",
    sum(p["label"] for p in out),
    "positive;",
    len(CH),
    "edits change an answer;",
    len(UNASKED),
    "edits change an answer that was not asked for",
)
