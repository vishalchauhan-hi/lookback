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
- In the first version a deleted sentence counted as "not visited" for LookBack, but the paragraph and position records could still count it as visited. This made the baselines weaker. All policies now follow the same rule. The first version gave a lead over paragraphs of 5.0 points [3.8, 6.3]; those results stay in results/*_first_version.json.
- Shares of wrong visit records now leave out deleted sentences.
- The score threshold is shared by all policies and was chosen for LookBack on the development documents. scripts/own_threshold.py checks what happens if every policy gets its own best threshold.

Added on 2026-12-30 after a second external review, with the results known. No model was trained again and no main number changed.
- scripts/session_log.py writes the targets and the full ranked lists of all 10,000 sessions at offsets of 0.5 and 2 lines. scripts/check_log.py calculates the main results a second time from this log, without the code of the simulation, and counts what is shown in the 3,846 sessions without a target.
- scripts/split_score.py scores each changed passage of an AI-written revision alone and keeps the highest score. Exploratory.
- scripts/check_demo.py gives the same sessions to the browser page and to the main code. This showed that the page ordered nearly equal scores differently. After the correction, 899 of 900 lists are the same at each offset.
- The free edits were labelled a second time by a new Claude session that did not see the first labels (data/external_second_labels.json).
