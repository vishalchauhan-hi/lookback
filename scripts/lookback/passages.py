"""Changed passages of a free text: the sentences that differ between two versions."""

from __future__ import annotations

import difflib
import re

TITLES = ("Mr. ", "Ms. ", "Dr. ")


def sentences(text: str) -> list[str]:
    for title in TITLES:  # the dot of a title does not end a sentence
        text = text.replace(title, title.strip())
    return [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z"])|\n+', text) if s.strip()]


def changed_passages(before: str, after: str) -> list[tuple[str, str]]:
    """Pairs of old and new passage; one side is empty if sentences were only added or removed."""
    old, new = sentences(before), sentences(after)
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    return [
        (" ".join(old[i:j]), " ".join(new[k:m]))
        for kind, i, j, k, m in matcher.get_opcodes()
        if kind != "equal"
    ]
