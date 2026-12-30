"""Prints the changes of the free edits without any prediction, for labelling.

python scripts/show_external.py
"""

from __future__ import annotations

from lookback.corpus import load_json
from lookback.passages import changed_passages


def main() -> None:
    shown = None
    for edit in load_json("results/external_raw.json"):
        if edit["before"] != shown:
            shown = edit["before"]
            print("\n###", edit["domain"], shown.replace("\n", " "))
        changes = " // ".join(
            f"- {old} + {new}" for old, new in changed_passages(edit["before"], edit["after"])
        )
        print(edit["id"], "|", edit["instruction"][:38], "|", changes.replace("\n", " "))


if __name__ == "__main__":
    main()
