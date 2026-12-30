"""Puts page, tasks and program into one file: python neon/build.py"""

import pathlib

d = pathlib.Path(__file__).parent
s = (d / "page.html").read_text()
(d / "LookBack_Neon_Experiment.html").write_text(
    s.replace("/*TASKS*/", (d / "tasks.js").read_text()).replace("/*APP*/", (d / "app.js").read_text())
)
