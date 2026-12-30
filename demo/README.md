# Browser simulation

Open `index.html` in a browser. It needs no installation, glasses or internet connection.

- **Play** runs a 90-second session: ten AI edits and a simulated reader.
- **my mouse** as reader: move the mouse over the text as you read.
- **Gaze error** shifts the recorded gaze by up to three text lines.
- **Run 500 sessions** compares four ways to fill the list on new random sessions, and counts how often each shows a list when nothing needs a look.
- **Own gaze file** takes a CSV with the columns `seconds,x,y` (pixels in the text area) or a surface export from Pupil Labs software. Tested with generated files only.

The page uses one training run and ten of the 100 test documents, so its numbers differ slightly from the paper.
