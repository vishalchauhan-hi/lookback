# Where the labels come from

## Templates (8,000 pairs) and known answers (1,141 pairs)

A program holds the facts of each document. A label is 1 if the answer computed from the facts differs before and after the edit. No person or model judges anything.

For the known-answers test, Qwen2.5-7B-Instruct writes and revises the text. The parser in `scripts/known.py` keeps a pair only if every current fact is in the text and no second value of the same type is. Of 120 texts it kept 108, and of 240 revisions 163. Of the 77 others, 24 belonged to a rejected text and 53 failed the check themselves. Reasons are counted in `results/known_counts.json`. The parser favours values in common formats, which helps the rule-based baseline. In one positive pair (`k-maintenance-0-0`) only the title of the person changes, from Ms. to Mr. Hansen.

## Free edits (751 pairs)

These labels were made by a language model, Claude Opus 5.6 (`claude-opus-5-6`), on 29 December 2026 in an interactive session. There was no fixed prompt template. The model was shown the instruction, the text before and after each edit and the changed sentences (`scripts/show_external.py` prints exactly this) and wrote down, for each of the eight questions, whether the answer had changed, and whether the instruction had asked for it. This was done before any prediction was computed. The result is the table in `scripts/external_labels.py`. One pair was left out as unclear (`x52-c`: "Order No." became "Batch No." with the same number). 

On 30 December 2026 a new Claude session labelled the same edits again without access to the first labels or any prediction (`data/external_second_labels.json`, reasons in `data/external_second_reasons.txt`). It gave the same label for 750 of the 751 pairs. It called the other one unclear (`x1-t`: "Stopped at 14:00" became "Running from 09:00 to 14:00"; the first label is "not changed"). It also called `x52-c` unclear, the pair that was already left out. Agreement between two sessions of one model says little about whether a person would agree.

## Check with ChatGPT

On 31 December 2026, 200 of the 751 pairs (all 59 "changed" and 141 drawn "same", `annotation/sample.json`) were answered with ChatGPT on the sheet in `annotation/`, which does not show the labels. The answer file was exported from ChatGPT; its model version and prompt were not recorded. Four pairs were called unclear (`x36-y`, `x83-y`, `x79-t`, `x1-y`), all of them labelled "changed". The other 196 answers equal the labels (Cohen's kappa 1.0). The answers are in `annotation/answers_chatgpt.csv`, the scores in `results/chatgpt_labels.json`. This is agreement between two AI systems, not validation by a person. No label was changed.

The first version of the release `doict2027` described these answers as made by hand by the first author. The answer file was exported from ChatGPT, so that description is not supported and is withdrawn. We count no label of these pairs as made by a person.

11 edits changed 13 answers without being asked to: nine changed one answer, two (`x1`, `x99`) changed two.
