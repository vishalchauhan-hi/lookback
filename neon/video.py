"""Demo video: the page redrawn with recorded gaze, no scene or eye footage. python neon/video.py <log.json> <mapped folder> <summary.json> <first task> <last task> <out.mp4> [chrome path]"""

import csv
import html
import json
import pathlib
import subprocess
import sys
import tempfile

import cv2
import numpy as np

log, M, SU, n0, n1, out = (
    json.load(open(sys.argv[1])),
    pathlib.Path(sys.argv[2]),
    json.load(open(sys.argv[3])),
    int(sys.argv[4]),
    int(sys.argv[5]),
    sys.argv[6],
)
C = sys.argv[7] if len(sys.argv) > 7 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
E = log["events"]
A, B = [int(r["timestamp [ns]"]) for r in csv.DictReader(open(M / "events.csv"))]
sx, sy = SU["alignment"]["shift_x"], SU["alignment"]["shift_y"]
DUR = E[-1]["onset_ms"]
G = np.array(
    [
        (
            (int(r["timestamp [ns]"]) - A) / (B - A) * DUR,
            float(r["gaze position on surface x [normalized]"]) * 1200 + sx,
            float(r["gaze position on surface y [normalized]"]) * 720 + sy,
        )
        for r in csv.DictReader(open(M / "gaze_positions_on_surface_LookBack.csv"))
        if r["gaze position on surface x [normalized]"]
    ]
)
W, H, FPS = 1280, 720, 30
T = lambda x, y, v, z=20, f="#1f2933", w=400, a="start": (
    f'<text x="{x}" y="{y}" font-size="{z}" fill="{f}" font-weight="{w}" text-anchor="{a}">{html.escape(v)}</text>'
)
Y = lambda j: 190 + j * 72


def card(body):
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "a.html").write_text(
        f'<!doctype html><meta charset=utf-8><style>body{{margin:0;background:#fff}}svg{{display:block}}</style><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Arial">{body}</svg>'
    )
    subprocess.run(
        [
            C,
            "--headless=new",
            "--hide-scrollbars",
            f"--window-size={W},{H}",
            f"--screenshot={d}/a.png",
            f"file://{d}/a.html",
        ],
        stderr=-3,
        stdout=-3,
    )
    return cv2.imread(str(d / "a.png"))[:H, :W]


foot = T(
    50,
    690,
    "Recorded gaze of one wearer, the first author. Page redrawn. Dot: gaze, corrected with eight dots before the run. Bar: time on the sentence in this version; line: 0.2 s, a visit.",
    14,
    "#66727d",
)


def page(t, typ):
    k = t["edited_sentence"] - 1
    o = (
        T(
            50,
            50,
            f"Task {t['task']}. "
            + (
                "Original version"
                if typ == "original"
                else "After the edit (nothing is marked on the real page)"
            ),
            16,
            "#66727d",
        )
        + T(50, 105, t["question"], 26, "#1f5fae", 700)
        + T(900, 105, "Time on sentence", 16, "#66727d")
    )
    for j, v in enumerate(t[typ]):
        o += (
            T(50, Y(j) + 8, v, 24)
            + f'<rect x="900" y="{Y(j) - 11}" width="320" height="22" fill="#eef1f4"/>'
            + (
                T(
                    900,
                    Y(j) + 30,
                    "edited sentence, count starts again" if typ == "revised" else "will be edited",
                    13,
                    "#c4501b",
                )
                if j == k
                else ""
            )
        )
    return card(o + foot)


v = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
assert v.isOpened()
hold = lambda im, s: [v.write(im) for _ in range(int(s * FPS))]
hold(
    card(
        T(640, 320, "LookBack: gaze per sentence and version", 36, "#1f2933", 700, "middle")
        + T(640, 370, "Equipment check with Neon glasses, one wearer", 22, "#66727d", 400, "middle")
    ),
    3,
)
for t in log["tasks"][n0 - 1 : n1]:
    n = t["task"]
    k = t["edited_sentence"] - 1
    i = next(i for i, e in enumerate(E) if e["type"] == "question" and e.get("n") == n)
    hold(
        card(
            T(640, 330, t["question"], 36, "#1f5fae", 700, "middle")
            + T(640, 380, "The question comes first", 20, "#66727d", 400, "middle")
        ),
        2,
    )
    for typ in ("original", "revised"):
        i = next(i for i, e in enumerate(E) if e["type"] == typ and e.get("n") == n)
        lo, hi = E[i]["onset_ms"], E[i + 1]["onset_ms"]
        base = page(t, typ)
        z = G[(G[:, 0] >= lo) & (G[:, 0] < hi)]
        row = np.floor((z[:, 2] - 118) / 84).astype(int)
        row[(z[:, 1] < 140) | (z[:, 1] > 1060)] = -1
        for f in range(int((hi - lo) / 1000 * FPS)):
            now = lo + (f + 1) * 1000 / FPS
            im = base.copy()
            s = z[:, 0] <= now
            for j in range(6):
                d = (s & (row == j)).sum() * 5
                c = (27, 80, 196) if j == k else (196, 179, 159)
                cv2.rectangle(im, (900, Y(j) - 11), (900 + int(min(d / 8000, 1) * 320), Y(j) + 11), c, -1)
                cv2.line(im, (908, Y(j) - 14), (908, Y(j) + 14), (51, 41, 31), 1)
            q = z[s & (z[:, 0] > now - 250)]
            ov = im.copy()
            for a in q:
                cv2.circle(
                    ov,
                    (int(50 + (a[1] - 160) * 0.857), int(Y(0) + (a[2] - 160) * 72 / 84)),
                    6,
                    (27, 80, 196),
                    -1,
                    16,
                )
            im = cv2.addWeighted(ov, 0.35, im, 0.65, 0)
            if len(q):
                a = np.median(q[-12:], 0)
                cv2.circle(
                    im,
                    (int(50 + (a[1] - 160) * 0.857), int(Y(0) + (a[2] - 160) * 72 / 84)),
                    13,
                    (27, 80, 196),
                    2,
                    16,
                )
            v.write(im)
v.release()
print(out)
