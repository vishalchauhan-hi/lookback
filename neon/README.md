# LookBack experiment for Neon glasses

One HTML file, no installation, no internet connection: open `LookBack_Neon_Experiment.html` in Chrome.

This is an engineering check of whether Pupil Labs Neon can place gaze on single sentences of a document that changes. It is not a test of whether LookBack helps readers. **No recording has been made with this page yet.** Everything under "Demonstration" is made-up gaze, marked as synthetic in every picture, video and file.

## What happens in a run

Three runs with six different work orders each, about 3 min 20 s per run:

START card, eight dots, six tasks, eight dots, END card. In a task you see a question, the work order for 8 s, the same order for 8 s with one sentence rewritten and nothing marked, and then three choices for 8 s (keys 1 to 3). In three of six tasks the edit changes the answer.

The page saves a JSON and a CSV log: times on the browser clock and since the start, both text versions, the place of every sentence, every answer.

## From the recording to numbers

1. Record one Neon recording per run and stop it when the page says so.
2. Get the recording to the computer (Pupil Cloud, or export from the Companion app) and open it in Neon Player.
3. Define one surface from the six markers (AprilTag tag36h11, IDs 0 to 5). Its corners must be the corners of the white area.
4. Add an event when the START card appears and one when the END card appears (`LB_START`, `LB_END`).
5. Export, then load the log, `gaze_positions_on_surface_<name>.csv` and the events file on the analysis page.

The page removes one constant shift, measured with the first eight dots. The error that is left comes from the second eight dots. If its median vertical part is larger than half the distance between two sentences, no visit is reported for the run. Missing gaze gives "unknown", never "no visit".

It shows coverage, alignment error, time on the edited sentence before and after the edit, revisits, answers and the difference between the two clocks, and saves figures (SVG, PNG), tables (CSV, JSON) and a replay video.

## Tests

`python neon/test.py` runs 58 checks in Chrome (planted looks, shifted gaze, flipped axis, missing samples, wrong files, a complete run at 40 times the speed). `python neon/build.py` puts the page together from `page.html`, `tasks.js` and `app.js`.

Not tested: a real export of Neon Player. Its documentation does not say where the vertical axis starts, so the page finds out from the dots. The column names of its events export are not documented either; the page accepts any file with a name and a nanosecond timestamp column, or two typed times.

Recordings show a person's surroundings and eyes. Do not put them into this repository.
