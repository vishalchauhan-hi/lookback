"""Recentering against the dot correction on recorded gaze. python neon/recenter_check.py <folder with LookBack_R*.json and run1..3/mapped, run1..3/result> [out.json]"""

import csv
import glob
import json
import sys

import numpy as np

B = sys.argv[1]
rows = []
agree = {k: [] for k in ("none", "full", "p5_95")}
fresh = {k: [] for k in agree}
for k in (1, 2, 3):
    L = json.load(open(glob.glob(f"{B}/LookBack_R{k}-*.json")[0]))
    E = L["events"]
    S = json.load(open(f"{B}/run{k}/result/summary.json"))["alignment"]
    a, b = [int(r["timestamp [ns]"]) for r in csv.DictReader(open(f"{B}/run{k}/mapped/events.csv"))]
    G = list(csv.DictReader(open(f"{B}/run{k}/mapped/gaze_positions_on_surface_LookBack.csv")))
    f = lambda c, m: np.array([float(r[c]) * m if r[c] else np.nan for r in G])
    t = (np.array([int(r["timestamp [ns]"]) for r in G]) - a) / (b - a) * E[-1]["onset_ms"]
    x = f("gaze position on surface x [normalized]", 1200) + S["shift_x"]
    y = f("gaze position on surface y [normalized]", 720)
    for T in L["tasks"]:
        W = []
        for ty in ("original", "revised"):
            i = next(i for i, e in enumerate(E) if e["type"] == ty and e.get("n") == T["task"])
            W.append((t >= E[i]["onset_ms"]) & (t < E[i + 1]["onset_ms"]))
        ok = np.isfinite(y) & (x >= 0) & (x <= 1200)
        z = y[(W[0] | W[1]) & ok]
        c = [q["text_center_y"] for q in T["boxes"][:6]]
        mid = (c[0] + c[-1]) / 2
        sh = dict(
            ref=S["shift_y"],
            none=0.0,
            full=mid - (z.min() + z.max()) / 2,
            p5_95=mid - np.percentile(z, [5, 95]).mean(),
        )
        rows.append((k, T["task"], sh["full"] - sh["ref"], sh["p5_95"] - sh["ref"]))
        v = {}
        for m, d in sh.items():
            v[m] = np.array(
                [
                    [
                        (w & ok & (x >= 140) & (x <= 1060) & (np.abs(y + d - q) <= 42)).sum() * 5 >= 200
                        for q in c
                    ]
                    for w in W
                ]
            )
        for m in agree:
            agree[m] += list((v[m] == v["ref"]).ravel())
            fresh[m].append(bool(v[m][1][T["edited_sentence"] - 1] == v["ref"][1][T["edited_sentence"] - 1]))
d = np.array(rows)[:, 2:] / 84
out = dict(
    tasks=len(rows),
    shift_difference_rows_median_abs=dict(zip(("full", "p5_95"), np.median(abs(d), 0))),
    within_half_a_row=dict(zip(("full", "p5_95"), (abs(d) < 0.5).sum(0).tolist())),
    visit_agreement_pct={m: 100 * float(np.mean(v)) for m, v in agree.items()},
    edited_sentence_agreement={m: int(sum(v)) for m, v in fresh.items()},
    shift_differences_rows=[[r[0], r[1], round(r[2] / 84, 2), round(r[3] / 84, 2)] for r in rows],
)
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
