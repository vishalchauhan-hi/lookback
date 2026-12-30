# LookBack | Archived gaze replay

This is a separate exploratory line classifier. It tests recovery of a dwell label after adding measurement error. The original LookBack task classifier, adaptive weights, ranking and interface are outside this experiment. No new participants were recruited.

## Reproduce

Use Python 3.12 in the extracted directory. The first run downloads the public source CSVs from the pinned GitHub revision. Internet is needed only to fill the cache. The result tables and trained fold weights are already included.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

Compare rerun/results.csv with results/results.csv. The training and evaluation run took about 29 seconds on the execution CPU with data cached. No GPU was used. The script checks normalized source hashes, fixation counts and dwell totals, validates reader and trial separation, and reconstructs predictions from saved weights. Numerical results may vary slightly by platform. Use --cache PATH for an existing cache and --out PATH for a new results directory.

## Source and sample

Angela Lopez-Cardona, Sebastian Idesis, Miguel Barreda-Ángeles, Sergi Abadal and Ioannis Arapakis (2025). OASST-ETC Dataset: Alignment Signals from Eye-tracking Analysis of LLM Responses. https://arxiv.org/abs/2503.10927

Public repository and source terms: https://github.com/Telefonica-Scientific-Research/oasstetc/tree/ac6472436ea7166ee4ed2d58316111b52df27def
Selection table: oasstetc_data/raw_data/info_summary/info_users_trials.csv at that revision. The manifest lists public source paths and the SHA-256 of each file after converting CRLF to LF and stripping terminal LF characters. Original texts and gaze files are excluded from this archive. Follow upstream terms and institutional requirements for secondary data use.

This is a convenience subset. For each of 8 user sets, take session 1, ascending numeric trial ID, three True entries, the lowest eligible response suffix per integer ID, and four distinct integer IDs. Require IDs >=10 because initial inspection found inconsistent response contents for 5.1 and 7.1 across readers. Exclude a whole trial if any reader's layout has fewer than two lines (417.1, 541.1, 948.1). This gives 29 response IDs, 87 readings, 24 readers, 3,816 word-assigned fixations and 405 reader-line instances. Minor OCR differences can remain. The file paths contain the public dataset's numeric identifiers.

## What the script measures

1. Join assigned fixation word numbers to the authors' line labels. Drop unassigned events. Preserve event order and duration. Treat every candidate line separately as if it contained the only relevant edit. At 25%, 50% and 75% of cumulative assigned fixation time, split crossing fixations at the time boundary. A positive label means the assigned post-boundary line dwell through the end is below 200 ms. This is an operational reference, subject to original assignment errors. Static text did not change during recording.
2. Start at assigned line centers. Add a constant vertical offset of + or - 0.5 or 2 lines, Gaussian jitter of SD 0.15 lines per fixation and independent 5% fixation loss. Eight draws per trace, four per direction, are shared across magnitudes and policies. These are synthetic perturbations of fixation events. They do not reproduce raw Neon samples or the original paper's full error model.
3. Rotate the eight user sets. Hold one out for testing and the next for development, training on the other six. This separates readers and trial IDs across all roles within each fold. Fit scaling parameters only on training data. For each learned method select the highest single development threshold yielding at least 90% recall at both offsets. Test recall may fall below 90%.
4. For the MLP, average predicted probabilities from three 64-by-64 ReLU networks, seeds 17, 29 and 43, Adam, learning rate 0.002, batches of 512, 12 fixed epochs. Train logistic regression with identical features and another logistic model with only relative position, number of lines and elapsed post-edit time. Features in replay.py use corrupted positions, available durations and layout. The time of a hypothetical edit depends on each full trace. This is an offline test.
5. Fixed rules flag observed dwell below 200 ms, or below 400 ms with an override that flags if over 15% of surviving post-boundary fixations fall outside the vertical text block. The latter approximates the paper's guard. A further exploratory rule, added after seeing the first results, aligns the midpoint of the observed min/max vertical positions over the whole reading with the layout midpoint before applying 200 ms. The decision occurs at the end. This recentering exactly cancels any constant shift for paired noise, so identical rows across offsets are expected. It assumes sufficient coverage of the page and may fail under partial reading, outliers or drift.
6. Recall is the share of reference positives flagged. False-flag rate is the share of reference negatives flagged. Balanced accuracy averages recall and specificity. Each offset has 405 × 3 × 8 = 9,720 dependent line decisions, including 2,896 positives. Pool held-out decisions, weighting longer layouts more. These decisions are not independent participants. The results are descriptive. Eight groups are too few for strong population claims. At two lines, MLP recall ranges from 78.4% to 100% across held-out groups.

## How to use the output

- results/results.csv contains pooled counts and percentages. folds.csv breaks down the eight held-out groups. timing.csv stratifies by artificial edit fraction. cutoffs.csv contains development thresholds.
- results/fold_1.npz through fold_8.npz contain MLP weights and biases for each seed, feature order, standardization parameters, cutoff and split IDs. Use numpy.load with allow_pickle=False. See the reconstruction check in replay.py. They are research checkpoints for this replay only.

The recentering comparison is exploratory and was added after inspection. At two lines the new MLP achieved 89.68% recall and 18.08% false flags. Recentering yielded 90.75% and 1.19%. At half a line the MLP reached 87.71% and 33.62%, versus 90.75% and 1.19% after recentering. These results describe a line-level proxy. They cannot establish edit awareness, reading comprehension, user preference or the effectiveness of two-slot ranking. Do not merge them into the original results table.
