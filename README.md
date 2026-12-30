# LookBack

Code, data and weights for the paper *LookBack: Prioritizing AI-Generated Document Revisions Using Version-Aware Gaze Tracking* (Vishal Chauhan and Manabu Tsukada).

When an AI edits a document that somebody has already read, LookBack chooses which edits to show first. It stores which version of each sentence was looked at, and a small language model judges whether an edit changes the answer to the reader's question.

![How LookBack works](docs/how_it_works.png)

## Try it

Open `demo/index.html` in a browser. It needs no installation, glasses or internet connection.

![The simulation](docs/simulation.png)

- **Play** runs a 90-second session: ten AI edits and a simulated reader.
- **my mouse** as reader: move the mouse over the text as you read.
- **Gaze error** shifts the recorded gaze by up to three text lines.
- **Run 500 sessions** compares four ways to fill the list on new random sessions, and counts how often each shows a list when nothing needs a look.
- **Own gaze file** takes a CSV with the columns `seconds,x,y` (pixels in the text area) or a surface export from Pupil Labs software. Tested with generated files only.

The page uses one training run and ten of the 100 test documents, so its numbers differ slightly from the paper.

## The experiment

![The experiment step by step](docs/experiment.png)

## Results

![Results](docs/results.png)

In 10,000 simulated sessions with two review slots, LookBack finds 92.9 % of the relevant edits without a look since the edit. Gaze stored per paragraph finds 89.8 %, and no gaze 86.3 %. When gaze is off by two text lines, the lead over paragraphs is only 0.9 points. The sessions are simulated and do not show what readers would notice.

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

- **Adaptive LookBack** is a small network (5,633 weights) that decides which changed sentences to show, and may show none. It was trained on 50,000 other simulated sessions and never gets the true gaze, the size of the gaze error or the labels.
- **Recentering** needs no training. It shifts the gaze so that the middle of its vertical range lies on the middle of the text, then hides every sentence with 0.2 s of gaze since its last edit.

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

With a constant error, recentering beats the network. It fails if only part of the page was read or the reader often looks at empty places. With half a line of error the simple rule is as good as the network. Recentering was added after the final test of the network; its rule was fixed before it was run on test sessions (`PROTOCOL.md`).

Intervals and all other conditions: `results/adaptive_results.csv`, `results/adaptive_compare.csv` and `results/recenter_fresh.csv`. For the network without gaze inputs, one of three runs met no cutoff, so its mean covers two.

### Archived gaze of 24 readers

`archived_gaze/` is a separate test on 87 readings from the public OASST-ETC data (Lopez-Cardona et al., 2025) with artificial edits and artificial gaze error. The texts never changed while people read them. At an offset of two lines a new network finds 89.68 % of the unvisited lines and wrongly flags 18.08 % of the visited ones; recentering reaches 90.75 and 1.19 %. The texts are short and 87 % of the readings reach the first and the last line, which suits recentering. The task differs from the one in the tables above, so the numbers cannot be compared.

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
| `neon/` | the experiment page for Neon glasses, the analysis and the tests |
| `logs/` | logs of the training runs |
| `PROTOCOL.md` | what was fixed before the experiments and what was added later |
| `LABELS.md` | where each label comes from |

### Classifier weights

The five classifiers (3 GB) are in the release [weights-v1](https://github.com/vishalchauhan-hi/lookback/releases/tag/weights-v1). In the main folder: The other base and large runs are not included; `scripts/train_size.py` makes them in minutes.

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

Python 3.12, one GPU with 8 GB. Commands start in the main folder.

```bash
pip install -r requirements.txt
export PYTHONPATH=scripts
python scripts/build.py                 # documents and pairs
python scripts/train.py 17              # also 29 and 43; "17 noq" trains without the question
python scripts/train_base.py 17         # the base model, first run
python scripts/train_size.py base 29    # also base 43, and large 17, 29 and 43 (large needs 16 GB)
python scripts/train_curves.py 17       # the same training with the loss written down
python scripts/loss_curves.py           # loss table and picture
python scripts/replay_pairs.py          # sentence pairs for the sessions
python scripts/baselines.py             # rules, detector, logistic regression
python scripts/qwen.py                  # Qwen2.5-7B on part of the test pairs
python scripts/score.py main_17         # task scores for the sessions, once per model
python scripts/replay.py                # main experiment
python scripts/summary.py               # differences between the methods, with intervals
python scripts/own_threshold.py         # check: own best threshold for every policy
python scripts/replay_more.py           # offsets, drift, target definitions, readers, layouts
scripts/run_known.sh                    # test with known answers (writes text with Qwen2.5-7B)
python scripts/external_labels.py       # the 94 free edits (texts: external.py)
python scripts/score_ext.py main_17 main_29 main_43 noq_17 base_17
python scripts/ext_base.py && python scripts/qwen_ext.py   # rules and Qwen on the free edits
python scripts/rq1_more.py              # precision, recall, confusion counts, errors by type
python scripts/size_eval.py main_17 main_29 main_43 base_17 base_29 base_43 large_17 large_29 large_43
python scripts/size_table.py            # the three model sizes compared
python scripts/size_lists.py            # how often each size shows a list when nothing needs a look
python scripts/size_cpu.py main_17 base_17 large_17   # time per question on four CPU threads (Linux)
python scripts/ai_error_sessions.py && python scripts/ai_error_sessions.py large   # sessions with the errors made on AI text
python scripts/long_input.py            # check: does a longer input limit change the result?
python scripts/release_tables.py        # results/predictions.csv and data/splits.json
python scripts/build_demo.py            # the browser page
python scripts/test_demo.py             # tests of the page in Chrome: bad gaze files, own files, labels
python scripts/session_log.py           # targets and ranked lists of every session
python scripts/check_log.py             # main results calculated a second time from that log
python scripts/split_score.py           # each changed passage scored alone (needs the trained models)
python scripts/check_demo.py 300        # do the page and the main code rank alike? (needs Chrome)

# Adaptive LookBack
python scripts/adaptive_docs.py         # new templates, and layouts for training documents (needs Chrome)
python scripts/train_fold.py 17         # also 29 and 43; task scores from models that never saw the template
python scripts/adaptive_sim.py train dev test
python scripts/adaptive.py fit          # network, logistic regression, rule, versions with inputs left out
python scripts/adaptive.py test test
python scripts/adaptive_sim.py fresh && python scripts/adaptive.py test fresh   # the final test
python scripts/adaptive_compare.py      # against the rule and LookBack, same sessions, nothing trained or tuned
python scripts/adaptive_table.py        # results/adaptive_results.csv
python scripts/adaptive_cost.py         # time and memory
python scripts/adaptive_export.py       # weights for the browser page
python scripts/check_adaptive_demo.py   # page and main code: same adaptive lists?

# Recentering (needs the output of adaptive_sim.py; the weights come from checkpoints/ if nothing was trained)
python scripts/checkpoints.py load      # writes models/adaptive.pkl unless it exists
python scripts/recenter_sim.py dev test fresh
python scripts/recenter.py dev && python scripts/recenter.py test && python scripts/recenter.py fresh

# Archived gaze (downloads the public source files, about 30 seconds on a CPU)
(cd archived_gaze && pip install -r requirements.txt && python replay.py --out rerun)

# Neon page
python neon/build.py && python neon/test.py
```

`scripts/layout.py` and `scripts/layout_more.py` measure the text with Chrome. Their output is in `data/`, so this step can be skipped.

The logistic regression on words gives slightly different scores in every run, because Python orders the words of a set at random. In four new runs its macro-F1 on the test pairs was .657 to .662; the stored run has .658. The files in `results/` hold the stored run.

## Limits

One simulated reader with simple habits, the same in training and test. Short generated documents on one screen, none from a company. One language model wrote all AI text. No person has checked the labels of the 94 free edits; two sessions of the same language model made them. The equipment check of the glasses has one wearer, the first author, and 18 tasks.

## Licence

MIT, see `LICENSE`. The source data of `archived_gaze/` belong to their authors and are not included; see the terms in their repository.
