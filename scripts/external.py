"""Free edits: a language model writes 25 work texts and changes each of them four times.

python scripts/external.py          # writes results/external_raw.json; external_labels.py labels it
"""

from __future__ import annotations

import torch

from lookback.corpus import save_json
from lookback.qwen import NAME, Qwen

CONTENT = dict(
    maintenance="a maintenance work order for one machine. Mention when the machine is stopped, when it runs again, where it is, who does the repair, which spare part is used, a bolt torque, how many locks are applied, and whether a hot work permit is needed",
    handover="a shift handover note in a factory. Mention the time of the next inspection, when a sample is taken, which line has a fault, who has the next shift, the batch number, the oven temperature, the number of rejected units, and whether the bypass valve may be opened",
    delivery="a notice about an incoming delivery. Mention when the truck arrives, when unloading is finished, which dock is used, who receives the goods, the order number, the weight, the number of pallets, and whether a forklift licence is needed",
    booking="a confirmation for a booked robot cell. Mention the start, the end, which cell it is, who supervises, which gripper is mounted, the speed limit, how many people may enter, and whether safety training is needed",
    production="a production plan for one product. Mention the start of the run, the time of the tooling change, the line, the team leader, the product code, the cutting speed, the number of units, and whether overtime is approved",
)
STYLES = [
    "a friendly e-mail to a colleague",
    "a short formal memo",
    "a chat message in full sentences",
    "a paragraph from a printed notice",
    "notes dictated by a tired supervisor",
]
INSTRUCTIONS = [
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
EDITS_PER_TEXT = 4


def main() -> None:
    torch.manual_seed(5)
    qwen = Qwen()
    kinds = [(domain, style) for domain in CONTENT for style in STYLES]
    written = qwen.reply(
        [
            f"Write {CONTENT[domain]}. Style: {style}. Use 80 to 120 words of plain running text, "
            "without headings, lists or placeholders. Invent realistic values."
            for domain, style in kinds
        ],
        tokens=230,
        batch=25,
        temperature=0.9,
    )
    requests = [
        (kind, text, INSTRUCTIONS[(2 * i + j * 3 + i // 5) % len(INSTRUCTIONS)])
        for i, (kind, text) in enumerate(zip(kinds, written, strict=True))
        for j in range(EDITS_PER_TEXT)
    ]
    edited = qwen.reply(
        [f"{change} Return only the full revised text.\n\nText:\n{text}" for _, text, change in requests],
        tokens=260,
        batch=25,
    )
    edits = [
        {
            "id": f"x{i}",
            "domain": domain,
            "style": style,
            "instruction": change,
            "before": before,
            "after": after,
            "model": NAME,
        }
        for i, (((domain, style), before, change), after) in enumerate(zip(requests, edited, strict=True))
    ]
    save_json("results/external_raw.json", edits, indent=1)
    print(len(edits), "edits")


if __name__ == "__main__":
    main()
