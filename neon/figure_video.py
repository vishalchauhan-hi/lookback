"""Before/after figure: the page redrawn from the log, with the recorded fixations. python neon/figure_video.py <log.json> <recording folder> <mapped folder> <summary.json> <task> <out.pdf> [chrome path]"""

import csv
import html
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

log, D, M, SU, n, out = (
    json.load(open(sys.argv[1])),
    pathlib.Path(sys.argv[2]),
    pathlib.Path(sys.argv[3]),
    json.load(open(sys.argv[4])),
    int(sys.argv[5]),
    pathlib.Path(sys.argv[6]).resolve(),
)
C = sys.argv[7] if len(sys.argv) > 7 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
A, B = [int(r["timestamp [ns]"]) for r in csv.DictReader(open(M / "events.csv"))]
E = log["events"]
dur = E[-1]["onset_ms"]
t = log["tasks"][n - 1]
row = SU["tasks"][n - 1]
sx, sy = SU["alignment"]["shift_x"], SU["alignment"]["shift_y"]
F = {}  # fixations as found by Pupil Cloud, moved to the page with their own samples
for r, g in zip(
    [r for r in csv.DictReader(open(D / "gaze.csv"))],
    [r for r in csv.DictReader(open(M / "gaze_positions_on_surface_LookBack.csv"))],
):
    assert r["timestamp [ns]"] == g["timestamp [ns]"]
    if (r["fixation id"] or "").strip() and g["gaze position on surface x [normalized]"]:
        F.setdefault(r["fixation id"], []).append(
            (
                (int(r["timestamp [ns]"]) - A) / (B - A) * dur,
                float(g["gaze position on surface x [normalized]"]) * 1200 + sx,
                float(g["gaze position on surface y [normalized]"]) * 720 + sy,
            )
        )
F = [(v[0][0], v[-1][0], *np.median(np.array(v)[:, 1:], 0)) for v in F.values()]
k = t["edited_sentence"] - 1
a = max(0, min(3, k - 1))
x0, x1, y0 = 145, 705, 118 + 84 * a
FS = 28
Wd, iw = 252, 136
s = iw / (x1 - x0)
h = 252 * s
ink, org, gry = "#1f2933", "#c4501b", "#66727d"
mx = max(row[f"sentence_{i + 1}_{w}_ms"] for i in range(a, a + 3) for w in ("before", "after"))
o = []
y = 0
T = lambda x, y, v, z=7, f=ink, w=400, an="start": (
    f'<text x="{x:.1f}" y="{y:.1f}" font-size="{z}" fill="{f}" font-weight="{w}" text-anchor="{an}">{html.escape(v)}</text>'
)
for name, typ, w in (("Before the edit", "original", "before"), ("After the edit", "revised", "after")):
    i = next(j for j, e in enumerate(E) if e["type"] == typ and e["n"] == n)
    lo, hi = E[i]["onset_ms"], E[i + 1]["onset_ms"]
    o.append(T(0, y + 7, name, 7, ink, 700))
    if not y:
        o.append(T(Wd, 7, "time on sentence", 7, gry, 400, "end"))
    top = y + 10
    o.append(
        f'<rect x=".25" y="{top}" width="{iw - 0.5}" height="{h:.2f}" fill="#fff" stroke="#9aa5ae" stroke-width=".5"/>'
        + "".join(
            f'<text x="{(b["text_x"] - x0) * s:.2f}" y="{top + (b["text_center_y"] - y0) * s:.2f}" font-size="{FS * s:.2f}" fill="{ink}" dominant-baseline="central">{html.escape(v)}</text>'
            for v, b in list(zip(t[typ], t["boxes"]))[a : a + 3]
        )
    )
    q0 = [
        (max(u, lo), min(w2, hi), (x - x0) * s, top + (v - y0) * s) for u, w2, x, v in F if w2 > lo and u < hi
    ]
    o.append(
        f'<svg x="0" y="{top}" width="{iw}" height="{h:.2f}" viewBox="0 {top} {iw} {h:.2f}">'
        + "".join(
            f'<circle cx="{x:.1f}" cy="{v:.1f}" r="{0.13 * (e - u) ** 0.5:.2f}" fill="{org}" fill-opacity=".2" stroke="{org}" stroke-width=".5"/>'
            for u, e, x, v in q0
        )
        + "</svg>"
    )
    print(name, len(q0), "fixations")
    for j in range(a, a + 3):
        c = top + (j - a + 0.5) * 84 * s
        d = row[f"sentence_{j + 1}_{w}_ms"]
        col = org if j == k else "#9fb3c4"
        o.append(
            f'<rect x="{iw + 6}" y="{c - 3.5:.1f}" width="{84 * d / mx:.1f}" height="7" fill="{col}"/>'
            + T(Wd, c + 2.5, f"{d / 1000:.1f} s", 7, org if j == k else ink, 400, "end")
        )
    y = top + h + 4
H = round(y - 3, 1)
f = pathlib.Path(tempfile.mkdtemp()) / "f.html"
f.write_text(
    f'<!doctype html><meta charset=utf-8><style>@page{{size:{Wd}pt {H}pt;margin:0}}body{{margin:0}}svg{{display:block}}</style><svg xmlns="http://www.w3.org/2000/svg" width="{Wd}pt" height="{H}pt" viewBox="0 0 {Wd} {H}" font-family="Arial">{"".join(o)}</svg>'
)
subprocess.run(
    [C, "--headless=new", "--no-pdf-header-footer", f"--print-to-pdf={out}", f"file://{f}"], stderr=-3
)
print(out, Wd, H)
