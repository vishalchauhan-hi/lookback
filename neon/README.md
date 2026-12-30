# LookBack experiment for Neon glasses

One HTML file, no installation, no internet connection: open `LookBack_Neon_Experiment.html` in Chrome.

This is an engineering check of whether Pupil Labs Neon can place gaze on single sentences of a document that changes. It is not a test of whether LookBack helps readers. Three runs were recorded on 30 December 2026 with the first author as the only wearer. The numbers are in `results/neon_check.json`; the recordings are not published. Everything under "Demonstration" is made-up gaze, marked as synthetic in every picture, video and file.

## What happens in a run

Three runs with six different work orders each, about 3 min 20 s per run:

START card, eight dots, six tasks, eight dots, END card. In a task you see a question, the work order for 8 s, the same order for 8 s with one sentence rewritten and nothing marked, and then three choices for 8 s (keys 1 to 3). In three of six tasks the edit changes the answer.

The page saves a JSON and a CSV log: times on the browser clock and since the start, both text versions, the place of every sentence, every answer.

## From the recording to numbers

1. Start the Neon recording, wait two seconds, then start the run. Stop the recording when the page says so.
2. In Pupil Cloud, right-click the recording and choose Download, "Timeseries data + Scene video". Unpack the ZIP.
3. Map the gaze to the page and run the analysis (needs `opencv-python` 4.7 or later, `numpy` and Chrome):

```
python neon/map_gaze.py <recording folder> <mapped folder>
python neon/analyse.py <log.json> <mapped folder>/gaze_positions_on_surface_LookBack.csv <mapped folder>/events.csv <result folder>
python neon/recenter_check.py <folder with the logs, run1/ to run3/>
python neon/figure_video.py <log.json> <recording folder> <mapped folder> <result folder>/summary.json 1 fig_neon.pdf
python neon/video.py <log.json> <mapped folder> <result folder>/summary.json 1 3 demo.mp4
```

`map_gaze.py` finds the six markers (AprilTag tag36h11, IDs 0 to 5) in each frame, estimates the curve of the screen from the markers, and finds the START and END cards. If the recording began too late for the START card, it uses the frames where dots 2 to 4 appear. In the two runs that have both, they agree within 2.5 ms.

A Neon Player export with one surface on the corners of the white area and two events (`LB_START`, `LB_END`) can be loaded on the analysis page instead. We did not use this route.

The analysis removes one constant shift, measured with the first eight dots, and only then drops gaze outside the page. The error that is left comes from the second eight dots. If its median vertical part is larger than half the distance between two sentences, no visit is reported for the run. Missing gaze gives "unknown", never "no visit".

It shows coverage, alignment error, time on the edited sentence before and after the edit, revisits, answers and the difference between the two clocks, and saves figures (SVG, PNG), tables (CSV, JSON) and a replay video.

## Tests

`python neon/test.py` runs 60 checks in Chrome (planted looks, shifted gaze, flipped axis, missing samples, wrong files, a complete run at 40 times the speed). `python neon/build.py` puts the page together from `page.html`, `tasks.js` and `app.js`.

Not tested: a real export of Neon Player. Its documentation does not say where the vertical axis starts, so the page finds out from the dots. The column names of its events export are not documented either; the page accepts any file with a name and a nanosecond timestamp column, or two typed times.

Recordings show a person's surroundings and eyes. Do not put them into this repository.
