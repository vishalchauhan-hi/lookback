# LookBack

Code, data and weights for the paper *LookBack: Prioritizing AI-Generated Document Revisions Using Version-Aware Gaze Tracking* (Vishal Chauhan and Manabu Tsukada).

When an AI edits a document that somebody has already read, LookBack chooses which edits to show first. It stores which version of each sentence was looked at, and a small language model judges whether an edit changes the answer to the reader's question.

![How LookBack works](docs/how_it_works.png)

## Try it

Open `demo/index.html` in a browser and press Play. A simulated reader looks at a work order while an AI edits it, and LookBack lists the two edits that most need a look.

![The document and the LookBack list in the browser simulation](docs/demo.png)

The controls are explained in [`demo/README.md`](demo/README.md).

## The experiment

![The experiment step by step](docs/experiment.png)

## Results

![Results](docs/results.png)

In 10,000 simulated sessions with two review slots, LookBack finds 92.9 % of the relevant edits without a look since the edit. Gaze stored per paragraph finds 89.8 %, and no gaze 86.3 %. When gaze is off by two text lines, the lead over paragraphs is only 0.9 points. With one slot the lead is 11.8 points, with three 0.3; with one slot and gaze off by two lines it is 3.0 (all exploratory, `results/slots_by_offset.json`). Gaze is worth most when few edits can be shown. A third of the relevant unseen edits are deleted sentences, which nobody can look at; on those LookBack has no lead (two slots) or is 4.3 points behind paragraphs (one slot). A rule without gaze that we added later (edits that matter for the task, deleted sentences first, then the latest edit) finds 90.2 % with two slots and 72.1 % with one. LookBack is 2.7 and 8.6 points ahead of it at half a line, and 0.4 and 4.6 points behind it at two lines (exploratory, `results/no_gaze_rule.json`). The rule gains from the definition of a target, since every needed deletion is one. The sessions are simulated and do not show what readers would notice.

On text written and edited by a language model, the classifier finds about two thirds of the changed answers. Simple rules do as well as long as values keep a common format.

Larger models help (three seeds each, mean and SD; planned after the main results, so exploratory):

| DeBERTa-v3 | Macro-F1, known answers | Changed answers found | Recall in the sessions: LookBack / paragraph | Training | Training memory | 16 pairs |
|---|---|---|---|---|---|---|
| small (main model) | .85 (.05) | 66 % | 92.9 / 89.8 % | 1.3 min | 4.2 GB | 45 ms |
| base | .88 (.01) | 76 % | 96.2 / 93.2 % | 2.1 min | 7.2 GB | 77 ms |
| large | .93 (.04) | 92 % | 98.3 / 95.6 % | 6.1 min | 13.9 GB | 199 ms |

Training times are from an RTX 4000 Ada without other jobs (`results/train_time.json`). The other values are in `results/size.json`; the `train_s` values there for small and for base seed 17 were measured while other jobs ran.

The sessions use template text, where the classifier is rarely wrong. With task scores drawn from the test on AI text, recall at half a line falls to 73.4 % for LookBack, 71.1 % for paragraphs and 69.1 % without gaze (large model: 91.1, 88.2 and 86.2 %).

In the 3,846 sessions without such an edit, every method that uses the task score still shows something in 86 % of cases. Hiding visited edits cuts this to 10 %, but when gaze is off by two lines it lowers recall from 89.8 to 70.6 %.

### Adaptive LookBack and recentering

Two ways to avoid lists when nothing needs a look:

- Adaptive LookBack is a small network (5,633 weights) that decides which changed sentences to show, and may show none. It was trained on 50,000 other simulated sessions and never gets the true gaze, the size of the gaze error or the labels.
- Recentering needs no training. It shifts the gaze so that the middle of its vertical range lies on the middle of the text, then hides every sentence with 0.2 s of gaze since its last edit.

Final test on ten new templates, 10,000 sessions. Each cell gives recall / unnecessary lists in %.

| Gaze | LookBack | Simple rule | Adaptive | Recentering |
|---|---|---|---|---|
| 0.5 lines | 95.6 / 85.1 | 94.7 / 13.9 | 95.0 / 13.7 | 94.4 / 9.1 |
| 2 lines | 91.7 / 85.1 | 89.5 / 65.1 | 89.4 / 40.3 | 91.8 / 9.2 |
| 2 lines + drift | 91.9 / 85.1 | 89.8 / 69.0 | 87.0 / 44.6 | 84.0 / 13.6 |
| 2 lines, only the upper half read | 90.7 / 72.4 | 85.2 / 53.0 | 85.4 / 36.8 | 61.8 / 36.3 |
| 2 lines, looks at empty places | 91.4 / 85.1 | 90.6 / 78.8 | 85.2 / 36.9 | 63.9 / 42.2 |
| 2 lines, 30 % of samples missing | 91.5 / 85.1 | 89.8 / 69.7 | 91.2 / 54.9 | 91.6 / 25.3 |

![Recall against unnecessary lists](docs/adaptive.png)

With a constant error, recentering beats the learned filter. It fails if only part of the page was read or the reader often looks at empty places. With half a line of error the simple rule is as good as the learned filter. Recentering was added after the final test of the filter; its rule was fixed before it was run on test sessions (`PROTOCOL.md`).

Intervals and all other conditions: `results/adaptive_results.csv`, `results/adaptive_compare.csv` and `results/recenter_fresh.csv`. For the filter without gaze inputs, one of three runs met no cutoff, so its mean covers two.

### Glasses and edge computer over a network

`network/` runs glasses and edge computer as two programs over an emulated link (200 sessions for each of 13 settings; recall over the 133 that have a target on every link). Edits are sent earlier by the mean delay, so the test concerns the gaze record and not late edits. The gaze is simulated, delay and loss are emulated, arrival times and bytes are measured. The simulated gaze has 50 samples per second; each is sent four times, which gives the traffic of a 200 Hz tracker but not its resolution in time.

With delays of 250 and 500 ms, 134 sessions have a target instead of 133. In session 0 of `maintenance-7-5`, the jitter of the delay moved an edit by 22 and 115 ms, so the reader had looked at the new sentence for 180 and 120 ms instead of 200, and the edit became a target. Losses of recall are calculated over the 133 common sessions.

| Link | Recall, LookBack | Recall if visited edits are hidden: version stamped / by arrival | Wrong visits: stamped / by arrival |
|---|---|---|---|
| no delay | 94.3 | 92.6 / 92.6 | 3.6 / 3.6 |
| 100 ms one way | 94.3 | 92.6 / 91.6 | 3.6 / 3.8 |
| 500 ms one way | 94.3 | 92.6 / 91.1 | 3.8 / 8.0 |
| 50 ms, 30 % of gaze packets lost | 94.0 | 92.8 / 92.8 | 2.4 / 2.4 |
| 50 ms, 30 % lost in bursts of 1 s | 93.7 | 93.2 / 93.2 | 2.1 / 2.1 |

So the network matters little for the order of the list. Delay matters if visited edits are hidden and gaze is matched to the text by its arrival; a version number in each packet avoids most of that. The gaze stream takes 31 kbit/s (IP level, ten samples per packet); our recorded scene video has about 4.1 Mbit/s (`results/scene_video.json`, calculated from size and duration). If the glasses keep the gaze record, a request with the questions takes about 390 bytes and no stream is needed. No radio link and no real glasses were tested.

Time from request to list, 500 requests per cell, record kept on the glasses, classifier on an RTX 4000 Ada (median / P95 / P99 in ms):

| Link | small | base | large |
|---|---|---|---|
| no delay | 19 / 29 / 32 | 35 / 54 / 59 | 84 / 119 / 130 |
| 50 ms one way | 147 / 223 / 284 | 160 / 193 / 202 | 206 / 253 / 269 |
| 50 ms, 5 % of packets lost | 150 / 490 / 581 | 168 / 507 / 631 | 210 / 552 / 633 |

Computing takes longer with a delay on the link, probably because the GPU lowers its clock while it waits. On the link alone (4,800 requests per setting, `network_link_alone.json`) 5, 10 and 20 % loss leave the median near 100 ms and raise P99 to 0.6, 1.1 and 3.7 s: TCP repeats a lost packet only after a pause. Two earlier runs with 1,200 requests gave 0.7, 1.3 and 5.2 s, and 0.6, 1.1 and 3.9 s, so P99 at 20 % loss is unsteady. The slowest request took 23 s.

The table comes from the first run (`network_requests.json`), whose request held letter codes instead of the question texts. The rerun with the full request (`network_requests_rerun.json`) shared the GPU with a training job, so its computing times are longer without a delay, for example 153 instead of 84 ms for large. Both requests fit in one packet. The live lists equal those of the simulation in 99, 97 and 96 % of cases; the scores differ slightly with the batch size in half precision.

### Archived gaze of 24 readers

`archived_gaze/` is a separate test on 87 readings from the public OASST-ETC data (Lopez-Cardona et al., 2025) with artificial edits and artificial gaze error. The texts never changed while people read them. At an offset of two lines a new filter finds 89.68 % of the unvisited lines and wrongly flags 18.08 % of the visited ones; recentering reaches 90.75 and 1.19 %. The texts are short and 87 % of the readings reach the first and the last line, which suits recentering. The task differs from the one in the tables above, so the numbers cannot be compared.

### Neon glasses

`neon/` holds the experiment page for the equipment check. One wearer, the first author, recorded three runs of six tasks. After a correction with eight dots, the median vertical error was 0.6, 1.5 and 0.7 degrees, and visits could be counted in 17 of 18 tasks. Recentering agreed with the dot correction on the rewritten sentence in all 18 tasks, and in 85.2 % of all 216 decisions (six sentences, both versions). Without vertical correction it was 12 tasks and 59.7 %. The horizontal shift from the dots is applied in all cases. This is a check of the equipment, not of a benefit for readers. The numbers are in `results/neon_check.json`; the recordings are not published.

## Files

| Place | Content |
|---|---|
| `demo/` | the browser simulation (`template.html` plus data gives `index.html`) |
| `data/` | 400 documents, 8,000 labelled pairs, splits, both tests with AI-written text, text layouts |
| `scripts/` | generation, training, scoring, simulation, checks |
| `results/` | every prediction (`predictions.csv`), results per session, summaries, loss curves, errors of the equipment check |
| `checkpoints/` | weights of Adaptive LookBack and logistic regression, cutoffs, checksums of the classifiers |
| `archived_gaze/` | the test on archived gaze: code, fold weights, results, list of source files (no source gaze or texts) |
| `network/` | glasses and edge computer as two programs over an emulated link |
| `annotation/` | sheet and scoring for a check of the labels; the stored answers come from ChatGPT |
| `tests/` | automatic tests |
| `neon/` | the experiment page for Neon glasses, the analysis and the tests |
| `logs/` | logs of the training runs |
| `PROTOCOL.md` | what was fixed before the experiments and what was added later |
| `LABELS.md` | where each label comes from |

### Classifier weights

The five classifiers (3 GB) are in the release [weights-v1](https://github.com/vishalchauhan-hi/lookback/releases/tag/weights-v1). The other base and large runs are not included; `scripts/train.py --size` makes them in minutes. To load the five, run this in the main folder:

```bash
gh release download weights-v1 --dir weights
for f in weights/*.tar; do tar -xf "$f"; done      # writes models/
shasum -a 256 -c checkpoints/classifiers.sha256
```

| File | Model |
|---|---|
| `main_17.tar`, `main_29.tar`, `main_43.tar` | DeBERTa-v3-small, three training runs |
| `noq_17.tar` | the same without the question |
| `base_17.tar` | the larger model |

Training one takes under four minutes on an RTX 4000 Ada.

![Loss curves](docs/loss_curves.png)

## Run it again

Python 3.12. Commands start in the main folder. The simulation, the tables and the tests need only a CPU; training, scoring and the texts by Qwen need a GPU with 8 GB (16 GB for the large model).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                  # about 5 seconds, no GPU
```

These commands calculate the main results from the stored data. They need only a CPU. `replay_more.py` takes one to two minutes, the others less.

```bash
python scripts/replay.py                # main experiment: thresholds, 10,000 sessions, sweeps
python scripts/summary.py               # differences between the methods, with intervals
python scripts/replay_more.py           # offsets, drift, target definitions, readers, layouts
python scripts/session_log.py && python scripts/check_log.py    # the main results calculated a second time
python scripts/slots_by_offset.py       # one to three slots at offsets of half a line and two lines
python scripts/no_gaze_rule.py          # a rule without gaze (deleted first, then latest), and targets per session
python scripts/exploratory.py           # late gaze, and a paragraph baseline with its own visit time
python scripts/own_threshold.py         # own best threshold for every policy
python scripts/rq1_more.py              # precision, recall, confusion counts, errors by type
python scripts/size_table.py && python scripts/size_lists.py    # the three model sizes
python scripts/ai_error_sessions.py && python scripts/ai_error_sessions.py large    # with the errors made on AI text
python scripts/release_tables.py        # results/predictions.csv and data/splits.json
python scripts/loss_curves.py           # loss table and picture
```

These commands make the data and write to `data/`. The layouts need Chrome. If it is not found, set `CHROME` to its path.

```bash
python scripts/build.py                 # documents and pairs
python scripts/layout.py && python scripts/layout_more.py       # position of every line of text
python scripts/replay_pairs.py          # sentence pairs for the sessions
python scripts/baselines.py             # rules, detector, logistic regression on all tests
python scripts/external.py              # free edits by Qwen2.5-7B (GPU); external_labels.py adds the labels
python scripts/known.py gen && python scripts/known.py build    # texts with known answers (gen: GPU)
```

Training and scoring the models need a GPU.

```bash
python scripts/train.py 17              # also 29 and 43; --size base or large, --no-question
python scripts/score.py sessions main_17                        # also free and known; several runs at once
python scripts/qwen.py templates        # also free and known
python scripts/size_eval.py main_17 main_29 main_43 base_17 base_29 base_43 large_17 large_29 large_43
python scripts/size_cpu.py main_17 base_17 large_17             # time on four CPU threads (Linux)
python scripts/cost.py                  # input length, time and memory
python scripts/long_input.py && python scripts/split_score.py   # longer input; each passage scored alone
```

These commands repeat the tests of Adaptive LookBack and recentering.

```bash
python scripts/adaptive_docs.py         # new templates, and layouts for training documents (Chrome)
python scripts/train_fold.py 17         # also 29 and 43 (GPU); scores from models that never saw the template
python scripts/checkpoints.py load      # stored weights, instead of the next line
python scripts/adaptive_sim.py train dev && python scripts/adaptive.py fit
python scripts/adaptive_sim.py test fresh
python scripts/adaptive.py test test && python scripts/adaptive.py test fresh
python scripts/adaptive_compare.py && python scripts/adaptive_table.py
python scripts/adaptive_cost.py         # size and computing time of the filter
python scripts/recenter_sim.py dev test fresh
python scripts/recenter.py dev && python scripts/recenter.py test && python scripts/recenter.py fresh
```

The last block covers the network (Linux only, see [`network/README.md`](network/README.md)), the browser page, the archived gaze and the Neon page.

```bash
export PYTHONPATH=scripts              # needed by the programs in network/
python network/sessions.py && python network/analyse.py         # about 13 minutes, in real time
python network/bandwidth.py && python network/list_requests.py link
python network/list_requests.py classifier                       # GPU; writes network_requests_new.json
python scripts/adaptive_export.py && python scripts/build_demo.py && python scripts/test_demo.py && python scripts/check_demo.py
(cd archived_gaze && pip install -r requirements.txt && python replay.py --out rerun)
python neon/build.py && python neon/test.py
```

Scores in `results/` come from an RTX 4000 Ada; a run on a CPU differs in the fifth decimal.

## Code

`scripts/lookback/` holds what the scripts share:

| Module | Content |
|---|---|
| `documents.py`, `passages.py` | documents, edits and answers; changed passages of free text |
| `corpus.py` | loads documents, layouts and task scores |
| `reading.py` | the simulated reader and the errors of the tracker |
| `record.py` | gaze time per statement or paragraph since the last edit |
| `session.py` | one session: targets, records, rankings |
| `stats.py` | means over templates and bootstrap intervals |
| `inputs.py` | inputs of Adaptive LookBack |
| `classifier.py`, `qwen.py` | training and scoring of DeBERTa; Qwen |

`tests/` compares 119 sessions with the output of the code before it was reorganised (commit 97539b3), compares numbers that are stored in more than one result file, and checks edge cases: no gaze, deleted sentences, a visit of exactly 200 ms, late samples, gaze beside the text.

## Check of the labels

`annotation/` has a sheet with 200 of the 751 free-edit pairs (all 59 "changed" and 141 drawn "same") for a person to judge without seeing the labels. `annotation/score_answers.py` gives agreement, Cohen's kappa and estimates weighted back to all pairs. The repository has no answers documented as made by a person. The stored ones were exported from ChatGPT: it called four pairs unclear, the other 196 match the labels (`annotation/answers_chatgpt.csv`, `results/chatgpt_labels.json`). This is agreement between two AI systems, not human validation.

## Limits

The reader is a program with simple habits, and these are the same in training and test. The documents are short and generated, fit on one screen, and do not come from a company. One language model wrote all AI text. The labels of the 94 free edits come from two sessions of the same language model; ChatGPT checked 200 of the 751 pairs, and there is no human validation. The equipment check of the glasses has one wearer, the first author, and 18 tasks.

## Licence

MIT, see `LICENSE`. The source data of `archived_gaze/` belong to their authors and are not included; see the terms in their repository.
