# LookBack: rules fixed on 2026-12-29, before any model was trained or any replay was run

Benchmark: 5 industrial document types x 8 template families x 10 documents = 400 documents, 10 edits each, 2 questions per edit.
Split by family: 5 train, 1 development, 2 test per type (250/50/100 documents). One question wording per fact and all test names, codes and rewordings are held out.
Label: 1 if the answer computed from the record differs before and after the edit.

Model: microsoft/deberta-v3-small, 4 epochs, lr 2e-5, weight decay 0.01, batch 32, 256 tokens, seeds 17/29/43, best epoch by development macro-F1.
Baselines: value-change detector, question-aware rules, TF-IDF + logistic regression, the same encoder without the question, Qwen2.5-7B answering before and after and comparing.

Replay: 90 s, 10 edits, 3 task questions, 100 replays for each of the 100 test documents. Unit: statement (one sentence).
True visit: at least 200 ms of true gaze on the statement after its current text appeared.
Target: a statement changed since the start, whose change alters a task answer, with no true visit to the current text.
Primary setting: accuracy error 0.5 line heights, jitter SD 0.15 lines, arrival delay 100 ms, 5% lost samples, half of the looks are single-statement glances and half are paragraph passes.
Primary comparison: recall@2 of LookBack against paragraph reset, same task scores, mean over replays within a document, bootstrap over the 10 test families (5,000 draws).
Secondary: strongest gaze-free policy; error sweep 0-3 lines; share of glances 0-1; arrival delay 0-500 ms; dwell 100/200/300 ms.
Any other analysis is exploratory and is called so.

Added the same day, still before the first replay:
- Items below the task threshold (chosen on development data for the best mean recall@2 minus nothing else, ties to the higher threshold) are not shown. All policies use the same threshold.
- Error-aware variant: every gaze sample is shared between nearby statements by a Gaussian of the known error; items are ranked by task score x exp(-expected dwell / tau), tau chosen on development data. Secondary analysis.
- Text is laid out by Chrome: 620 px column, Arial 16 px, 24 px lines. Documents fit on one screen, so scrolling is not tested; text still moves when edits change the wrapping.

Exploratory, added after the first replay results were seen: budgets of one and three slots; hiding items with a recorded visit for every tracker, not only for LookBack; DeBERTa-v3-base as a size check (one seed); the AI-edited prose set is labelled by an LLM (Claude) from the before/after text with predictions hidden.

Exploratory, planned on 2026-12-29 after an external review of the first draft and before these runs:
- Target definition: the system stays at 200 ms; the true visit that removes a target is set to 100, 200 and 300 ms on the sentence, and to 200 ms on the changed phrase itself (gaze on the same line, at most 40 px, about 1 degree at 60 cm, from the changed words).
- Offsets 0, 0.5, 1, 2 and 3 lines with 100 sessions per document (10,000 per point), the same gaze paths and edit times at every offset. Four methods: no gaze, paragraph, LookBack, error-aware.
- Drift: the offset starts at 0.5 lines and a second error grows linearly from 0 to 1, 2 or 3 lines at 90 s in a random direction. The error-aware method is told only the starting offset.
- Reader: 0, 25, 50 or 75% of the looks go to a sentence that holds one of the worker's three facts.
- Layout: column 360, 620 or 900 px; the whole document as one paragraph, the original paragraphs, or two sentences per paragraph.
- Classifier: threshold chosen for the best F2 on the development documents, then applied unchanged to both test sets; F2 and confusion counts; the same 500 pairs for all models.

Added later the same evening, before the texts were generated: a second AI-written test whose labels come from the record (scripts/known.py).
- A program draws the facts and decides which of them change. Qwen2.5-7B writes the text from the facts, then revises it on request. Label: 1 if the answer computed from the record differs.
- A pair of texts is kept only if a parser finds every current fact in the text and no other time, duration, place, name, code or amount of the same type, both before and after the edit. The share of rejected texts is reported. The yes/no question is left out, as a parser cannot check it.
- All models are run unchanged, with the threshold 0.5 used for the other tests. Intervals resample the source documents.

Correction made on 2026-12-29 after an internal review, with the results known:
- In the first version a deleted sentence counted as "not visited" for LookBack, but the paragraph and position records could still count it as visited. This made the baselines weaker. All policies now follow the same rule. The first version gave a lead over paragraphs of 5.0 points [3.8, 6.3]; those results are in the history of this repository (commit cc075cc).
- Shares of wrong visit records now leave out deleted sentences.
- The score threshold is shared by all policies and was chosen for LookBack on the development documents. scripts/own_threshold.py checks what happens if every policy gets its own best threshold.

Added on 2026-12-30 after a second external review, with the results known. No model was trained again and no main number changed.
- scripts/session_log.py writes the targets and the full ranked lists of all 10,000 sessions at offsets of 0.5 and 2 lines. scripts/check_log.py calculates the main results a second time from this log, without the code of the simulation, and counts what is shown in the 3,846 sessions without a target.
- scripts/split_score.py scores each changed passage of an AI-written revision alone and keeps the highest score. Exploratory.
- scripts/check_demo.py gives the same sessions to the browser page and to the main code. This showed that the page ordered nearly equal scores differently. After the correction, 899 of 900 lists are the same at each offset.
- The free edits were labelled a second time by a new Claude session that did not see the first labels (data/external_second_labels.json).

Adaptive LookBack: planned on 2026-12-30 after a fourth external review, before any of its data, models or new templates existed. The earlier results were known. Nothing earlier is changed.
- Question (RQ4): can a learned review policy show fewer lists when nothing needs review, and still find the relevant edits when gaze is imprecise?
- Model: a small neural network (two hidden layers of 64) that gives, for every changed sentence, the probability that it is a target. It shows at most two items, those above a cutoff. Three seeds, each with the DeBERTa run of the same seed.
- Inputs, all observable by a real system: task score; recorded gaze time since the edit on the sentence, its paragraph and, softly, its surroundings; gaze before the edit; distance of the nearest gaze; time since the edit; number of edits; length and position of the sentence; share of the time with gaze samples; spread of the gaze from sample to sample; share of samples that fall outside the text. Never the true gaze, the true size or direction of the error, or a label.
- Left out on purpose: how far samples lie from the middle of a line. Simulated gaze is always aimed at the middle, so this would reveal the error in a way that real reading would not.
- Training: 50,000 sessions on the 250 training documents, with random offset (0 to 3 lines), drift, jitter, loss and share of task-directed looks. Task scores of training documents come from classifiers that never saw their template (five folds).
- Choice of settings, on development documents only: the cutoff that gives the fewest unnecessary lists while recall is at most 2 points below LookBack at offsets of 0.5 and of 2 lines. The same rule sets the other tuned policies.
- Compared: no gaze, paragraph, LookBack, LookBack with visited edits hidden, Adaptive LookBack; also logistic regression on the same inputs and a rule with thresholds (hide after h seconds of recorded gaze, but hide nothing if too much gaze falls outside the text).
- Tests: the 100 earlier test documents, and 100 documents from ten new templates that are written after this plan and evaluated once, when all settings are fixed. 100 sessions per document. Offsets 0, 0.5, 1, 2, 3; drift of 2 lines; 30% of the samples lost in blocks; half of the looks task-directed.
- Main outcomes: recall with two slots, and the share of sessions without a target whose list is not empty (unnecessary lists). Also precision, items per session, F2, calibration error, time and memory. 95% intervals resample the templates. Ablation: groups of inputs removed, model trained again.
- The result is reported whichever way it goes.
- Added on 2026-12-30 after training and choice of settings, before any test session was scored by the new models: a further condition in which the reader also looks at empty places on the page, so that about a fifth of all samples have nothing to do with the text. The models never saw this in training. Reason: the share of gaze outside the text is one of the inputs, and the simulated reader otherwise never looks there on purpose.
- Added on 2026-12-30 after the final test, asked for by a reviewer: direct comparison of Adaptive LookBack with the simple rule and LookBack on the final 10,000 sessions (`scripts/adaptive_compare.py`). Models, cutoffs and rule settings unchanged.

Recentering baseline: planned on 2026-12-30, before any test session was scored with it. The results of all other methods, and of recentering in the separate replay of archived gaze, were known.
- Method: shift all recorded gaze so that the middle of its observed vertical range (lowest and highest sample, each relative to the text on the screen at that moment) lies on the middle of the text. Then list an edit unless its sentence has 200 ms of recorded gaze since the edit. No training, no tuning. This is the main form, as in the replay experiment.
- Tuned form: the range may be the full range or the 5 to 95% range, vertical only or both directions, with the hide time and off-text guard of the simple rule. One setting is chosen per seed on development documents, by the same criterion as for the other policies.
- Also reported: LookBack's ranking with recentered gaze (it still fills both slots), and Adaptive LookBack with recentered gaze, weights and cutoffs unchanged.
- Conditions, the same sessions for all methods: constant offset 0, 0.5, 1, 2, 3 lines; drift of 2 lines; partial reading (the reader never looks below the middle of the text, so these looks are removed); looks at empty places; 30% of the samples lost in blocks. The last four at offsets of 0.5 and of 2 lines.
- Tests: the 100 earlier test documents and the 100 documents from the ten later templates. The latter had been used once before; no setting of any method is changed after seeing them. The result is reported whichever way it goes.

Neon equipment check, changed on 2026-12-30 after run 1 was analysed and before runs 2 and 3 were opened.
- The first version of the analysis dropped gaze outside the page before the shift from the first dot check was applied. In run 1 the raw gaze lay about 1.5 rows too high, so looks at the top of the page were dropped as "outside", and three of six tasks counted as "gaze missing". Now the shift is applied first and then gaze outside the page is dropped. All limits stay as they were (coverage 80%, visit 200 ms, vertical error below half a row).
- Neon Player was not used. `neon/map_gaze.py` finds the six markers in the scene video from Pupil Cloud, estimates the curvature of the screen from the markers alone, and maps the gaze.
- Run 3 was started before the recording, so its START card is not in the video. START is worked out from the frames where dots 2, 3 and 4 appear. In runs 1 and 2, where both exist, this differs from the START card by at most 2.5 ms.
- Exploratory, written before it was computed: recentering on the recorded gaze, one document at a time (gaze on the original and the edited version together, as a session in the simulator). Range from the lowest to the highest sample, and also the 5 to 95% range. Reference: the shift from the first dot check. Reported: the difference between the two shifts, and how often recentered and uncorrected gaze agree with the reference on whether a sentence got 200 ms, over 6 sentences x 2 versions x 18 tasks. Added later, wording only: "uncorrected" here means without vertical correction. The horizontal shift from the dots is applied in all conditions (`shift_x` in `neon/recenter_check.py`).

Model size (exploratory): planned on 2026-12-30, before any of the five new models was trained. The results of the small model on all tests, and of one run of the base model (seed 17), were known, so the tests are no longer unseen.
- DeBERTa-v3-small, base and large, seeds 17, 29 and 43. The small runs and base seed 17 are the existing ones. The rest is trained with the same data, split, learning rate, batch size, epochs and choice of epoch (development macro-F1). The large model computes each batch of 32 in two halves to fit in memory.
- No setting is changed after seeing a test result. If a large run does not learn (development macro-F1 below .90 after four epochs), it is reported as failed, and the size is also run with a learning rate of 1e-5.
- Reported for every size, as mean and standard deviation over the seeds: macro-F1, precision, recall and F1 of "changed" on the three tests; recall with two slots in the 10,000 sessions at offsets of 0.5 and 2 lines (LookBack, paragraph, no gaze), with the ranking threshold chosen on the development documents as for the small model; time per pair, training time and peak memory on the same GPU without other jobs.
- The small model stays the main model of the paper whatever the result. No test label is changed.

Sessions with the errors made on AI text (exploratory): planned on 2026-12-30 after all other results, on a reviewer's request, before it was run.
- The 10,000 sessions use template text, where the classifier is almost always right. Here every pair of edit and question gets a score drawn at random from the scores that the same model gave to the "known answers" test, from pairs with the same true label. Everything else, including the thresholds, stays the same. Five draws, mean of the three small models, offsets of 0.5 and 2 lines.
- Reported: recall of LookBack, paragraph and no gaze, and the differences, whatever they are.

Added after the size comparison was seen (2026-12-30): the sessions with AI-text errors were also run with the scores of the large model.

Added after all other results were known (2026-12-30, exploratory, on a reviewer's request): the list rate of the three model sizes with visited edits lowered or hidden (`scripts/size_lists.py`), and the time per question on a CPU (`scripts/size_cpu.py`). No model, threshold or label was changed.

Network experiment and code clean-up: planned on 2026-12-31 after an internal review, before the network programs were run. The main results were known. No model was trained and no threshold was changed.
- Question: what do delay and packet loss between glasses and edge computer do to the list, and does the way of matching gaze to a text version matter? Plan: 13 link settings, 200 sessions each (sessions 0 and 1 of every test document), offset of half a line, two slots. Outcomes: recall with visited edits lowered (as in the main experiment) and hidden, share of wrong visits, bytes, time from request to list. Reference: the setting without delay and loss. The result is reported whichever way it goes.
- `scripts/exploratory.py`: delays up to 5 s in the simulation, and a paragraph baseline whose visit time is chosen on development documents. Both were first calculated during the review, so they are exploratory.
- The code was reorganised. The sessions, documents, scores and tables are the same as before, except for the logistic regression: its features depended on the random order of a Python set, so every run gave slightly different scores. The words are now sorted. Macro-F1 on new templates was .658 and is .657; on free edits .542 and .556; on known answers .532 and .532.
- 200 of the free-edit pairs were prepared for a check by a person (`annotation/`). The answers added later the same day came from ChatGPT, not from a person (`LABELS.md`); no label, model or threshold was changed because of them.
- Changes made to the network programs after their first run: the time from request to list is not taken from the sessions, because hundreds of them ended in the same second and waited for the processor; it is measured by `list_requests.py`. A byte counter that took off 14 bytes per packet twice was corrected. Bursts of loss are not tested for requests, because netem counts the length of a burst in packets. None of this touches recall or visits.
- After a second internal review on the same day: losses of recall are calculated over the sessions that have a target on both links (before, one session that gained a target through jitter counted as a loss of 0.5 points); the request that is measured contains the text of the three questions (before, only their one-letter codes). The edge sends every edit earlier by the mean delay, so the experiment says nothing about edits that arrive late.
- Offset in lines and degrees: with 16 px text at 60 cm a line is about 0.6 degrees high. The error that the maker of the glasses reports (1.3 to 1.4 degrees) is then about two lines, so the offset of half a line, fixed before the experiment, holds only for large text or after a correction.
- The request times were measured twice. The rerun with the question texts shared the GPU with a training job, so the computing times in the paper are those of the first run, and the link-alone times are those of the rerun. Both files are in `results/`.

Final revision (2026-12-31, on a reviewer's request, with all results known). No model, label, threshold or earlier result was changed.
- `scripts/slots_by_offset.py` calculates recall with one, two and three slots at offsets of half a line and two lines from the stored session log. Exploratory, except for two slots.
- `scripts/no_gaze_rule.py` was added on 31 December 2026, after all other results were known and after an outside review of the public logs. It compares LookBack with a rule without gaze: edits above the ranking threshold, deleted sentences first, then the latest edit. It also counts the targets per session (1.8 % of the sessions have more than two). Exploratory. No session was simulated again and no threshold was changed.
- `network/list_requests.py link` was run a third time with 4,800 instead of 1,200 requests per setting, because P99 rested on few requests, and every single time is now stored. The paper uses these link-alone times. The times with classifier are still those of the first run; the GPU was in use, so they were not measured again.
- `network/analyse.py` also writes one row per session and link.
- Lines and degrees: a line is 24 px, which is 6.35 mm at 96 px per inch, or 0.6 degrees seen straight on from 60 cm.
- The same script gives the recall for targets that are still in the text and for deleted ones separately. A reviewer pointed out that a deleted sentence that matters is always a target, because its current version cannot be looked at. A third of all targets are of this kind (2,677 of 8,024).

## Corrections after the first release (31 December 2026)

- **Rounding.** Gaze time was added up in seconds, one text version at a time. A look of exactly ten samples (200 ms) that was split by an edit elsewhere could come out as 0.19999999999999998 s and not count as a visit. Samples are now counted as whole numbers and divided once. All results that depend on it were calculated again. The primary result is unchanged (92.9 and 89.8 %, difference 3.2 points [2.3, 4.0]). With one slot at two lines the lead over paragraphs changes from 2.94 [1.92, 3.83] to 2.95 [1.93, 3.85] points. Thresholds, trained models and the network results are unchanged.
- **Label check.** The 200 answers in `annotation/` were described as made by a person. The file was exported from ChatGPT; see `LABELS.md`.
- **Deleted sentences.** `scripts/slots_by_offset.py` also counts how often only paragraph tracking shows a needed deletion in a single slot, and what LookBack shows instead.
