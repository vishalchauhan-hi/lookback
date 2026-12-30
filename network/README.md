# Network experiment

What happens to LookBack if the glasses and the edge computer are two machines? Two real programs exchange gaze, edits, questions and lists. The link between them is emulated with `tc netem` on one Linux computer, each session in its own network namespace. No root rights are needed.

| Script | What it does | What is measured, emulated or calculated |
|---|---|---|
| `sessions.py` | 200 simulated reading sessions per link setting, sent in real time (90 s each) | delay and loss are **emulated**; arrival times, bytes and lists are **measured**; the gaze is **simulated** |
| `analyse.py` | recall and wrong visits for three ways to match gaze to a text version | from the measured arrivals |
| `bandwidth.py` | bytes of the 200 Hz gaze stream and of the messages | IP bytes **measured** at the network device; bytes on an Ethernet cable **calculated** |
| `list_requests.py` | time from the request to the list with DeBERTa small, base and large on the edge GPU | computing time **measured**, link **emulated**; the link alone on 40 links side by side |

```bash
export PYTHONPATH=scripts        # start in the main folder
python network/sessions.py       # 13 link settings, about 13 minutes
python network/analyse.py
python network/bandwidth.py
python network/list_requests.py  # needs a GPU and the classifier weights
```

`sessions.py` needs about 10 GB of memory for 400 sessions at once.

## Settings

One-way delay 0, 50, 100, 250 and 500 ms (jitter with an SD of 10 %), without loss. At 50 ms also 5, 10, 20 and 30 % packet loss, independent or in bursts of 1 s on average. Only gaze packets are lost, because edits and lists use TCP. In `list_requests.py` the loss acts on TCP.

The glasses send 200 samples per second, 10 per packet, by UDP. The simulated gaze has 50 samples per second; each is sent four times.

The edge can match a sample to a text version in three ways: by the version number that the glasses write into the packet (**stamped**), by the last "shown" message that reached the edge (**confirmed**), or by the last edit that the edge sent (**own clock**).

## Limits

The programs do not find the page in the video of real glasses, and no radio link is involved, so interference, roaming and battery use are not covered. P95 and P99 of the delay mostly follow from the emulated jitter. An edit is sent earlier by the expected delay, so that it appears when the simulated reader looks at it; it was then at most 183 ms off. The experiment therefore says nothing about edits that arrive late.

## With real glasses

Not done. It needs a program that finds the page in the live scene video; `neon/map_gaze.py` does this only for recordings. That program would replace `glasses()` in `sessions.py`, and `edge()` would run on a second computer with `open_edge("0.0.0.0", port)`. If it stores the same fields (`sent_at`, `arrival`, `number`, `shown`, `shown_arrival`, `sent`), `analyse.py` can be adapted to it. The version number in every packet makes a common clock unnecessary.
