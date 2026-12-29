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
- **Run 500 sessions** compares three ways to fill the list on new random sessions.
- **Own gaze file** takes a CSV with the columns `seconds,x,y` (pixels in the text area), or a surface export with nanosecond timestamps and normalised positions as Pupil Labs software writes it. A file without a usable sample is refused and the session on the screen stays. For your own file the page adds no error, shows how much of the time the gaze data covers, and shows no truth, since the true gaze is not known. We tested this input with generated files only, not with a recording from glasses.

The page uses the task scores of one trained model (seed 17) for ten of the 100 test documents. These scores exist only for the final text, so before the last edit the page uses a rule based on the known facts and labels its score as provisional. A batch of 500 sessions is an illustration: one training run, ten documents and the mean over sessions, whereas the paper uses 100 documents, three training runs and the mean over documents and templates. On the same ten documents it gives 91.5, 93.7 and 95.9 % recall (no gaze, paragraphs, LookBack), and the Python code gives 91.5, 93.4 and 96.2 %.

## The experiment

![The experiment step by step](docs/experiment.png)

## Results in short

![Results](docs/results.png)

In 10,000 simulated sessions with two review slots, LookBack finds 92.9 % of the relevant edits without a look since the edit. Gaze stored per paragraph finds 89.8 %, and no gaze 86.3 %. All of this is simulation. When gaze is off by two text lines, the lead over paragraphs is only 0.9 points. All reading sessions were simulated, so we cannot say what readers would notice.

On text written and edited by a language model, the classifier finds about two thirds of the changed answers. Simple rules do as well as long as values keep a common format.

In the 3,846 sessions without such an edit, every method that uses the task score still shows something in 86 % of cases, since gaze only changes the order of the list. Hiding visited edits cuts this to 10 %, but when gaze is off by two lines it lowers recall from 89.8 to 70.6 %.

## What is in here

| Folder | Content |
|---|---|
| `demo/` | the browser simulation (`template.html` plus data gives `index.html`) |
| `data/` | 400 documents, 8,000 labelled pairs, splits, both tests with AI-written text, text layouts |
| `scripts/` | generation, training, scoring, simulation, figures |
| `results/` | every prediction (`predictions.csv`), results per session, summaries, loss curves, errors of the equipment check |
| `logs/` | training logs of all runs |
| `PROTOCOL.md` | what was fixed before the experiments and what was added later |
| `LABELS.md` | where each label comes from |

The trained models (2.9 GB) are not included. Training one takes under four minutes on an RTX 4000 Ada.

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
```

`scripts/layout.py` and `scripts/layout_more.py` measure the text with Chrome. Their output is in `data/`, so this step can be skipped.

## A correction

In the first version, a deleted sentence could still count as visited in the paragraph and position records, but not in LookBack. That made the comparison unfair and gave a lead over paragraphs of 5.0 points. Now all policies follow the same rule and the lead is 3.2 points. The first results are kept in `results/*_first_version.json`.

## Limits

One simulated reader with simple habits. Short generated documents on one screen, none from a company. One language model wrote all AI text. No person has checked the labels of the 94 free edits; two sessions of the same language model made them. The equipment check of the glasses has one wearer and eight dots.
