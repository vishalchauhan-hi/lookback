"""Do the browser page and the main code agree? The page simulates sessions and saves its gaze; the
main code gets the same gaze, and both rank the edits.

    python scripts/check_demo.py [sessions per gaze error] [path to chrome]

Writes results/check_demo.json (LookBack and the baselines) and results/check_adaptive_demo.json
(inputs, probabilities and list of Adaptive LookBack).
"""

from __future__ import annotations

import sys

import numpy as np

from layout import CHROME, run_page
from lookback.corpus import EDITS, ROOT, Corpus, load_corpus, load_json, save_json
from lookback.inputs import observed_inputs, transform
from lookback.reading import Gaze, Recording, Settings
from lookback.record import EditHistory
from lookback.session import Session

MODEL, OFFSETS, SLOTS = "main_17", (0.5, 2), 2
MARGIN = 20  # px, the text starts here in the measured layout but at 0 on the page
SCRIPT = """<script>{const o=[];
for(const e of [.5,2])for(let k=0;k</*COUNT*/;k++){
  const x=DATA.docs[k%DATA.docs.length],sd=88000003+k*7919,s=session(x,sd),r=rng(sd^99);
  const Q=[...'tgpwcnqy'].map(q=>[r(),q]).sort((a,b)=>a[0]-b[0]).slice(0,3).map(z=>z[1]);
  const Z=noisy(s,e),A=rank(x,s,s.S,Z,90,Q,2);
  o.push({doc:x.id,e,q:Q,ed:s.ed,S:s.S,Z,out:A.out,tgt:A.tgt,cand:A.cand,F:A.F,P:A.P})}
const p=document.createElement('pre');p.id='cmp';p.textContent=JSON.stringify(o);document.body.append(p)
}</script></body>"""


def gaze_of(samples: list, edit_times: np.ndarray) -> Gaze:
    t, x, y = np.array(samples)[:, :3].T
    return Gaze(t, x + MARGIN, y + MARGIN, np.searchsorted(edit_times, t, side="right"))


def as_session(corpus: Corpus, row: dict) -> Session:
    edit_times = np.array(row["ed"])
    history = EditHistory.from_versions(corpus.docs[row["doc"]], edit_times)
    if len(edit_times) != EDITS:
        raise ValueError("the page simulated another number of edits")
    true, noisy = gaze_of(row["S"], edit_times), gaze_of(row["Z"], edit_times)
    recording = Recording(noisy, None, (0.0, 0.0))
    settings = Settings(offset=row["e"])
    return Session(corpus, row["doc"], 0, settings, edit_times, history, true, recording, row["q"])


def lists(session: Session, threshold: float) -> dict[str, list[int]]:
    """The two shown edits per method, under the names that the page uses."""
    scores = session.task_scores(MODEL)
    relevant = [i for i in session.candidates if scores[i] >= threshold]
    ranked = {
        "No gaze": session.rank_by_task(scores, relevant),
        "Whole paragraphs": session.rank_unvisited_first(scores, relevant, session.by_paragraph),
        "LookBack": session.rank_unvisited_first(scores, relevant, session.by_statement),
    }
    return {name: items[:SLOTS] for name, items in ranked.items()}


def adaptive(session: Session, net: dict) -> tuple[np.ndarray, np.ndarray]:
    """Inputs and probabilities of the network of seed 17, calculated from its exported weights."""
    scores = session.task_scores(MODEL)
    raw = observed_inputs(session, session.recording.gaze)
    inputs = transform(raw, np.array([scores[i] for i in session.candidates]))
    values = (inputs - net["mu"]) / net["sd"]
    for number, (weight, bias) in enumerate(net["w"]):
        values = values @ np.array(weight).T + np.array(bias)
        if number < len(net["w"]) - 1:
            values = np.maximum(values, 0)
    return inputs, 1 / (1 + np.exp(-values[:, 0]))


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    chrome = sys.argv[2] if len(sys.argv) > 2 else CHROME
    page = (ROOT / "demo/index.html").read_text()
    page = page.replace("</body>", SCRIPT.replace("/*COUNT*/", str(count)))
    rows = run_page(page, chrome, element="cmp", wait_ms=60_000)
    corpus, net = load_corpus(), load_json("results/adaptive_net_17.json")
    threshold = load_json("results/replay.json")["thr"][MODEL]
    agreement = {e: dict.fromkeys(("sessions", "same_targets", "lists", "same_lists"), 0) for e in OFFSETS}
    same_adaptive, input_gaps, probability_gaps = 0, [], []
    for row in rows:
        session, found = as_session(corpus, row), agreement[row["e"]]
        found["sessions"] += 1
        found["same_targets"] += sorted(session.targets()) == sorted(row["tgt"])
        for name, shown in lists(session, threshold).items():
            found["lists"] += 1
            found["same_lists"] += shown == row["out"][name]
        inputs, probability = adaptive(session, net)
        input_gaps.append(np.abs(inputs - np.array(row["F"], float)).max(0))
        by_item = dict(zip(session.candidates, probability, strict=True))
        probability_gaps += [abs(p - row["P"][str(i)]) for i, p in by_item.items()]
        chosen = [i for i in sorted(by_item, key=by_item.get, reverse=True) if by_item[i] >= net["cut"]]
        same_adaptive += chosen[:SLOTS] == row["out"]["Adaptive"]
    save_json("results/check_demo.json", agreement, indent=1)
    adaptive_result = {
        "sessions": len(rows),
        "same_lists": same_adaptive,
        "largest_probability_difference": float(max(probability_gaps)),
        "items": len(probability_gaps),
    }
    save_json("results/check_adaptive_demo.json", adaptive_result)
    print(agreement, adaptive_result, "largest input difference", np.max(input_gaps, 0).max(), sep="\n")


if __name__ == "__main__":
    main()
