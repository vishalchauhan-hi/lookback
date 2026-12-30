# LookBack

An AI edits a work document that somebody has already read. Which edits should this person look at first?

LookBack stores, for every sentence, which version was on the screen when it was looked at. A small language model judges whether an edit changes the answer to the reader's question. The review list then starts with the edits that matter and got no look since they were made.

![How LookBack works](docs/how_it_works.png)

## Try it

Open `demo/index.html` in a browser. Nothing to install, no glasses, no camera, no internet connection.

![The simulation](docs/simulation.png)

- **Play** runs a 90-second session: ten AI edits and a simulated reader.
- **my mouse** as reader: move the mouse over the text as you read. It stands in for your eyes.
- **Gaze error** shifts the recorded gaze by up to three text lines. Watch the lists change.
- **Run 500 sessions** compares four ways to fill the list on new random sessions, and counts how often each shows a list when nothing needs a look.
- **Own gaze file** takes a CSV with the columns `seconds,x,y` (pixels in the text area), or a surface export with nanosecond timestamps and normalised positions as Pupil Labs software writes it. A file without a usable sample is refused and the session on the screen stays. For your own file the page adds no error, shows how much of the time the gaze data covers, and shows no truth, since the true gaze is not known. We tested this input with generated files only, not with a recording from glasses.

The page uses the task scores of one trained model (seed 17) for ten of the 100 test documents. These scores exist only for the final text, so before the last edit the page uses a rule based on the known facts and labels its score as provisional. A batch of 500 sessions is an illustration: one training run, ten documents and the mean over sessions, whereas the paper uses 100 documents, three training runs and the mean over documents and templates. On the same ten documents it gives 91.5, 93.7 and 95.9 % recall (no gaze, paragraphs, LookBack), and the Python code gives 91.5, 93.4 and 96.2 %.

## The experiment

![The experiment step by step](docs/experiment.png)

## Results in short

![Results](docs/results.png)

In 10,000 simulated sessions with two review slots, LookBack finds 92.9 % of the relevant edits without a look since the edit. Gaze stored per paragraph finds 89.8 %, and no gaze 86.3 %. All of this is simulation. When gaze is off by two text lines, the lead over paragraphs is only 0.9 points. All reading sessions were simulated, so we cannot say what readers would notice.

On text written and edited by a language model, the classifier finds about two thirds of the changed answers. Simple rules do as well as long as values keep a common format.

In the 3,846 sessions without such an edit, every method that uses the task score still shows something in 86 % of cases, since gaze only changes the order of the list. Hiding visited edits cuts this to 10 %, but when gaze is off by two lines it lowers recall from 89.8 to 70.6 %.

### Adaptive LookBack

A small network (5,633 weights) decides for every changed sentence whether it is worth showing, and may show nothing. It sees only what a running system could observe: the task score, the recorded gaze, times, text length and position, and signs of poor tracking. It never sees true gaze, the size of the gaze error or the labels. It was trained on 50,000 new simulated sessions, tuned on development documents, and tested once on ten templates written for this test.

![Recall against unnecessary lists](docs/adaptive.png)

| Final test, new templates | Recall, 0.5 lines | Unnecessary lists, 0.5 lines | Recall, 2 lines | Unnecessary lists, 2 lines |
|---|---|---|---|---|
| LookBack | 95.6 % | 85 % | 91.7 % | 85 % |
| Visited edits hidden | 93.1 % | 9 % | 72.4 % | 33 % |
| Simple rule | 94.7 % | 14 % | 89.5 % | 65 % |
| Logistic regression | 96.1 % | 66 % | 90.9 % | 68 % |
| Adaptive LookBack | 95.0 % | 14 % | 89.4 % | 40 % |

The same sessions compared directly, in percentage points with 95 % intervals over templates (`results/adaptive_compare.csv`):

| Adaptive LookBack minus | Recall, 0.5 lines | Lists, 0.5 lines | Recall, 2 lines | Lists, 2 lines |
|---|---|---|---|---|
| simple rule | +0.2 [-0.8, 1.2] | -0.1 [-2.1, 1.5] | -0.1 [-1.0, 0.8] | -24.8 [-27.0, -22.2] |
| LookBack | -0.6 [-1.8, 0.6] | -71.3 [-73.7, -69.2] | -2.3 [-3.6, -0.9] | -44.8 [-47.3, -41.9] |

At two lines the network shows about 25 fewer unnecessary lists per 100 such sessions than the rule. The difference in recall is -0.1 points [-1.0, 0.8].

### Recentering: no training, and often better

The gaze is shifted so that the middle of its vertical range lies on the middle of the text. Then every sentence with 0.2 s of gaze since its last edit is hidden. This was added after the final test of the network, with a rule fixed before it was run on test sessions (see `PROTOCOL.md`). Same 10,000 sessions on new templates, nothing retrained:

| Gaze | LookBack | Simple rule | Adaptive | Recentering |
|---|---|---|---|---|
| 0.5 lines | 95.6 / 85.1 | 94.7 / 13.9 | 95.0 / 13.7 | 94.4 / 9.1 |
| 2 lines | 91.7 / 85.1 | 89.5 / 65.1 | 89.4 / 40.3 | **91.8 / 9.2** |
| 2 lines + drift | 91.9 / 85.1 | 89.8 / 69.0 | 87.0 / 44.6 | 84.0 / 13.6 |
| 2 lines, only the upper half read | 90.7 / 72.4 | 85.2 / 53.0 | 85.4 / 36.8 | 61.8 / 36.3 |
| 2 lines, looks at empty places | 91.4 / 85.1 | 90.6 / 78.8 | 85.2 / 36.9 | 63.9 / 42.2 |
| 2 lines, 30 % of samples missing | 91.5 / 85.1 | 89.8 / 69.7 | 91.2 / 54.9 | 91.6 / 25.3 |

Recall / unnecessary lists, in %. If the error is constant and the reader has been at the top and the bottom of the text, recentering beats the network. If only part of the page was read, or the reader often looks at empty places, it fails. All conditions and intervals: `results/recenter_fresh.csv` and `.json`.

### Archived gaze of 24 readers

`archived_gaze/` is a separate test on 87 readings from the public OASST-ETC data (Lopez-Cardona et al., 2025) with artificial edits and artificial gaze error. The texts never changed while people read them. At an offset of two lines a new network finds 89.68 % of the unvisited lines and wrongly flags 18.08 % of the visited ones; recentering reaches 90.75 and 1.19 %. The texts are short and 87 % of the readings reach the first and the last line, which suits recentering. These numbers must not be mixed with the tables above.

### Neon glasses

`neon/` holds the experiment page for the equipment check. One wearer, the first author, recorded three runs of six tasks. After a correction with eight dots, the median vertical error was 0.6, 1.5 and 0.7 degrees, and visits could be counted in 17 of 18 tasks. This shows that the equipment works, not that readers notice more. The numbers are in `results/neon_check.json`; the recordings are not published.

### More on the network

What speaks against it: with half a line of error the simple rule is as good. At two lines the network loses 2.3 points of recall against LookBack, at three lines 4.9. When the reader often looks at empty parts of the page, which never happened in training, the rule is better. Training and test use the same simulated reader. In one of three runs, the version without gaze inputs reached no cutoff that met our condition, so its mean covers two runs.

Training time from the logs (RTX 4000 Ada): 22 to 23 minutes per run for the five extra classifiers, with three runs side by side, and under two seconds for the network.

All conditions, measures, runs and intervals are in `results/adaptive_results.csv` (first test documents and new templates).

## What is in here

| Folder | Content |
|---|---|
| `demo/` | the browser simulation (`template.html` plus data gives `index.html`) |
| `data/` | 400 documents, 8,000 labelled pairs, splits, both tests with AI-written text, text layouts |
| `scripts/` | generation, training, scoring, simulation, figures |
| `results/` | every prediction (`predictions.csv`), results per session, summaries, loss curves, errors of the equipment check |
| `checkpoints/` | weights of Adaptive LookBack, logistic regression, cutoffs; checksums of the classifiers |
| `archived_gaze/` | the test on archived gaze: code, fold weights, results, list of source files (no source gaze or texts) |
| `neon/` | the experiment page for Neon glasses and its tests |
| `logs/` | training logs of all runs |
| `PROTOCOL.md` | what was fixed before the experiments and what was added later |
| `LABELS.md` | where each label comes from |

The five trained classifiers (2.9 GB) are too large for git. Training one takes under four minutes on an RTX 4000 Ada. `checkpoints/classifiers.sha256` identifies the files behind the paper.

![Loss curves](docs/loss_curves.png)

## Run it again

Python 3.12, one GPU with 8 GB. Commands start in the main folder.

```bash
pip install -r requirements.txt
export PYTHONPATH=scripts
python scripts/build.py                 # documents and pairs
python scripts/train.py 17              # also 29 and 43; "17 noq" trains without the question
python scripts/train_base.py            # the larger model
python scripts/train_curves.py 17       # the same training with the loss written down
python scripts/loss_curves.py           # loss table and picture
python scripts/baselines.py             # rules, detector, logistic regression
python scripts/score.py main_17         # task scores for the sessions, once per model
python scripts/replay.py                # main experiment
python scripts/own_threshold.py         # check: own best threshold for every policy
python scripts/replay_more.py           # offsets, drift, target definitions, readers, layouts
scripts/run_known.sh                    # test with known answers (writes text with Qwen2.5-7B)
python scripts/external_labels.py       # the 94 free edits (texts: external.py)
python scripts/score_ext.py main_17 main_29 main_43 noq_17 base_17
python scripts/rq1_more.py              # precision, recall, confusion counts, errors by type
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

## A correction

In the first version, a deleted sentence could still count as visited in the paragraph and position records, but not in LookBack. That made the comparison unfair and gave a lead over paragraphs of 5.0 points. Now all policies follow the same rule and the lead is 3.2 points. The first results are kept in `results/*_first_version.json`.

The gaze-error variant that is told the true size of the offset (`Error-aware` in the results) was planned before the first sessions. The paper now gives it one sentence, because a real system does not know that size. Its results stay in `results/replay_more.json`.

## Limits

One simulated reader with simple habits. Short generated documents on one screen, none from a company. One language model wrote all AI text. No person has checked the labels of the 94 free edits; two sessions of the same language model made them. The equipment check of the glasses has one wearer, the first author, and 18 tasks.

## Licence

MIT, see `LICENSE`. The source data of `archived_gaze/` belong to their authors and are not included; see the terms in their repository.
