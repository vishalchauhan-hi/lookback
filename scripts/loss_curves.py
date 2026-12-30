"""Loss curves of the three training runs: results/loss_curves.csv and docs/loss_curves.html (open or print it with a browser)."""

import csv
import json
import os

R = {s: json.load(open(f"results/curve_main_{s}.json")) for s in (17, 29, 43)}
with open("results/loss_curves.csv", "w") as f:
    w = csv.writer(f)
    w.writerow("seed epoch train_loss dev_loss dev_f1 seconds".split())
    for s, d in R.items():
        for e in d:
            w.writerow(
                [s, e["epoch"]] + [round(e[k], 5) for k in ("train_loss", "dev_loss", "dev_f1", "seconds")]
            )
W, H = 430, 270
C = {17: "#1d4ed8", 29: "#c2410c", 43: "#4b5563"}
D = {17: "", 29: "7 4", 43: "2 4"}


def pan(x0, t, sub, k):
    def X(e):
        return x0 + 45 + (e - 1) * (W - 90) / 3

    def Y(v):
        return H - 45 - v / 0.8 * (H - 105)

    o = f'<text x="{x0}" y="18" class="b">{t}</text><text x="{x0}" y="36" fill="#555">{sub}</text>'
    for v in (0, 0.2, 0.4, 0.6, 0.8):
        o += f'<line x1="{x0 + 35}" x2="{x0 + W - 35}" y1="{Y(v)}" y2="{Y(v)}" stroke="#ddd"/><text x="{x0 + 28}" y="{Y(v) + 4}" text-anchor="end">{v:.1f}</text>'
    for e in (1, 2, 3, 4):
        o += f'<text x="{X(e)}" y="{H - 24}" text-anchor="middle">{e}</text>'
    o += f'<text x="{x0 + W / 2}" y="{H - 5}" text-anchor="middle">epoch</text>'
    for s, d in R.items():
        P = [(X(e["epoch"]), Y(e[k])) for e in d]
        assert all(y >= Y(0.8) for _, y in P)
        o += (
            f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in P)}" fill="none" stroke="{C[s]}" stroke-width="2.2" stroke-dasharray="{D[s]}"/>'
            + "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{C[s]}"/>' for a, b in P)
        )
    return o


o = pan(0, "Training loss", "mean per epoch", "train_loss") + pan(
    W, "Development loss", "after each epoch", "dev_loss"
)
o += "".join(
    f'<line x1="{W * 2 - 125}" x2="{W * 2 - 95}" y1="{72 + i * 18}" y2="{72 + i * 18}" stroke="{C[s]}" stroke-width="2.2" stroke-dasharray="{D[s]}"/><text x="{W * 2 - 88}" y="{76 + i * 18}">seed {s}</text>'
    for i, s in enumerate(R)
)
os.makedirs("docs", exist_ok=True)
open("docs/loss_curves.html", "w").write(
    f'<body style="margin:0;background:#fff"><svg xmlns="http://www.w3.org/2000/svg" width="{2 * W}" height="{H}" font-family="Arial" font-size="13"><style>.b{{font-weight:bold;font-size:15px}}</style>{o}</svg>'
)
