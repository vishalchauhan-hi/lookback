"""Neon recording -> gaze on the page. No Neon Player needed.

python neon/map_gaze.py <folder with gaze.csv, world_timestamps.csv, scene_camera.json and the scene video> <output folder> [frame step for the curvature, default 30]

1. Finds the six AprilTags in every video frame and corrects the lens distortion.
2. Fits one screen curvature for the recording from the tags alone (a flat screen gives a very large radius).
3. Finds the position of the camera in every frame, and where each line of gaze meets the screen.
4. Finds the first frames of the blue START and END cards. If the recording began too late for the START card, START comes from the frames where dots 2 to 4 appear.
Writes gaze_positions_on_surface_LookBack.csv and events.csv for the analysis page, and mapping.json."""

import csv
import json
import pathlib
import sys

import cv2
import numpy as np

TAG_XY = [(20, 20), (1100, 20), (20, 320), (1100, 320), (20, 620), (1100, 620)]
S = 80.0
C = np.array([600.0, 360.0])
CARD = np.array(
    [[x, y] for x in (180, 400, 800, 1020) for y in (150, 570)], float
)  # inside the card, away from its text


def bend(p, R):
    """page units -> points on a cylinder with a vertical axis, camera side negative z"""
    s, y = (p[:, 0] - C[0]), (p[:, 1] - C[1])
    return np.stack([R * np.sin(s / R), y, -R * (1 - np.cos(s / R))], 1)


def corners(det, g):
    c, ids, _ = det.detectMarkers(g)
    o = {}
    if ids is not None:
        for q, i in zip(c, ids.ravel()):
            if i < 6 and i not in o:
                o[int(i)] = q[0].astype(float)
    return o


DOTS = [(220, 160), (600, 370), (980, 580), (600, 160)]


def start_from_dots(v, ts, P, R, K, D, last):
    """time of START worked out from the frames where dots 2 to 4 appear (5, 7 and 9 s after START)"""
    cap = cv2.VideoCapture(str(v))
    dark = np.full((last, 4), np.nan)
    for i in range(last):
        ok, f = cap.read()
        if not ok:
            break
        if P[i] is None:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(float)
        u = cv2.projectPoints(bend(np.array(DOTS, float), R), P[i][0], P[i][1], K, D)[0][:, 0]
        for k, (x, y) in enumerate(u.round().astype(int)):
            if 20 <= x < g.shape[1] - 20 and 20 <= y < g.shape[0] - 20:
                dark[i, k] = (
                    np.median(g[y - 16 : y + 17, x - 16 : x + 17]) - g[y - 3 : y + 4, x - 3 : x + 4].min()
                )
    out = []
    for k in (1, 2, 3):
        a, b = (
            dark[:, k - 1],
            dark[:, k],
        )  # the change counts only if the frame before it shows the previous dot
        on = [
            i
            for i in range(1, last)
            if a[i - 1] > b[i - 1] + 15
            and b[i] > a[i] + 15
            and np.nanmean((b[i : i + 30] - a[i : i + 30])[np.isfinite(b[i : i + 30] - a[i : i + 30])] > 15)
            > 0.9
        ]
        if on:
            out.append(int(ts[on[0]]) - int((3000 + 2000 * k) * 1e6))
    return out


PAGE = {
    i: np.array([(x, y), (x + S, y), (x + S, y + S), (x, y + S)], float) for i, (x, y) in enumerate(TAG_XY)
}


def pose(o, R, K, D, guess=None):
    A = bend(np.concatenate([PAGE[i] for i in o]), R)
    B = np.concatenate([o[i] for i in o])
    if guess is None:
        F = np.concatenate([PAGE[i] - C for i in o])
        F = np.c_[F, np.zeros(len(F))]
        ok, r, t = cv2.solvePnP(F, B, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        guess = (r, t)
    ok, r, t = cv2.solvePnP(A, B, K, D, guess[0].copy(), guess[1].copy(), True, cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    e = cv2.projectPoints(A, r, t, K, D)[0][:, 0] - B
    return r, t, float(np.sqrt((e**2).sum(1).mean()))


def hit(px, r, t, R, K, D):
    """scene camera pixels -> page units: the line of gaze meets the cylinder"""
    d = np.c_[cv2.undistortPoints(px.reshape(-1, 1, 2).astype(float), K, D)[:, 0], np.ones(len(px))]
    M = cv2.Rodrigues(r)[0]
    o = -(M.T @ t).ravel()
    d = d @ M
    # (x)^2+(z+R)^2=R^2, axis at z=-R; the far side of the cylinder is the screen
    a = d[:, 0] ** 2 + d[:, 2] ** 2
    b = o[0] * d[:, 0] + (o[2] + R) * d[:, 2]
    c = o[0] ** 2 + (o[2] + R) ** 2 - R * R
    q = b * b - a * c
    with np.errstate(invalid="ignore"):
        k = (-b + np.sqrt(q)) / a
    p = o + d * k[:, None]
    return np.stack([C[0] + R * np.arctan2(p[:, 0], p[:, 2] + R), C[1] + p[:, 1]], 1)


def main(src, out, step=30):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cam = json.load(open(src / "scene_camera.json"))
    K = np.array(cam["camera_matrix"], float).reshape(3, 3)
    D = np.array(cam["distortion_coefficients"], float).ravel()
    ts = np.array(
        [int(r["timestamp [ns]"]) for r in csv.DictReader(open(src / "world_timestamps.csv"))], np.int64
    )
    v = next(iter(sorted(src.glob("*.mp4"))))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)
    cap = cv2.VideoCapture(str(v))
    tags = []
    small = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        tags.append(corners(det, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
        small.append(cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    n = min(len(tags), len(ts))
    print(
        "frames",
        len(tags),
        "timestamps",
        len(ts),
        "all six tags",
        sum(len(o) == 6 for o in tags),
        "four or more",
        sum(len(o) >= 4 for o in tags),
    )
    use = [o for o in tags[::step] if len(o) == 6]
    cost = lambda R: float(np.median([q[2] for q in (pose(o, R, K, D) for o in use) if q]))
    grid = np.exp(np.linspace(np.log(600), np.log(60000), 41))
    e = [cost(R) for R in grid]
    k = int(np.argmin(e))
    fine = np.exp(np.linspace(np.log(grid[max(0, k - 1)]), np.log(grid[min(40, k + 1)]), 21))
    ef = [cost(R) for R in fine]
    R = float(fine[int(np.argmin(ef))])
    print(
        "curvature radius, page units",
        round(R),
        "error px",
        round(min(ef), 2),
        "flat screen",
        round(cost(1e6), 2),
    )
    P = [pose(o, R, K, D) if len(o) >= 4 else None for o in tags[:n]]
    P = [q if q and q[2] < 4 else None for q in P]
    blue = np.full(n, np.nan)
    for i, q in enumerate(P):
        if q is None:
            continue
        u = (cv2.projectPoints(bend(CARD, R), q[0], q[1], K, D)[0][:, 0] / 4).round().astype(int)
        h, w = small[i].shape[:2]
        ok = (u[:, 0] >= 0) & (u[:, 0] < w) & (u[:, 1] >= 0) & (u[:, 1] < h)
        c = small[i][u[ok, 1], u[ok, 0]].astype(float)
        blue[i] = np.median(c[:, 0] - c[:, 2]) if ok.sum() >= 4 else np.nan
    on = blue > 0.5 * np.nanpercentile(blue, 99)
    runs = []
    i = 0
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and (on[j + 1] or np.isnan(blue[j + 1])):
                j += 1
            runs.append((i, j, (ts[j] - ts[i]) / 1e9))
            i = j
        i += 1
    long = [r for r in runs if r[2] > 2]
    print("blue cards (first frame, last frame, s)", runs)
    if not long:
        sys.exit("The END card was not found")
    first = int(np.argmax([len(o) >= 4 for o in tags]))
    guess = long[0][0] if len(long) == 2 else first
    dots = start_from_dots(v, ts, P, R, K, D, min(n, guess + 450))
    start = (
        int(ts[long[0][0]])
        if len(long) == 2
        else int(np.median(dots))
        if len(dots) >= 2
        else sys.exit("Neither the START card nor the first dots were found")
    )
    end = long[-1]
    print(
        "START from",
        "card" if len(long) == 2 else "dots",
        "; dots minus card, ms",
        [round((d - start) / 1e6, 1) for d in dots],
    )
    G = list(csv.DictReader(open(src / "gaze.csv")))
    gt = np.array([int(r["timestamp [ns]"]) for r in G], np.int64)
    gp = np.array([[float(r["gaze x [px]"]), float(r["gaze y [px]"])] for r in G])
    bl = np.array([bool((r.get("blink id") or "").strip()) for r in G])
    worn = np.array([str(r.get("worn", "1")).strip().lower() not in ("0", "0.0", "false") for r in G])
    j = np.clip(np.searchsorted(ts[:n], gt), 1, n - 1)
    xy = np.full((len(gt), 2), np.nan)
    side = {}
    for name, idx in (("a", j - 1), ("b", j)):
        z = np.full((len(gt), 2), np.nan)
        for f in np.unique(idx):
            if P[f] is not None:
                m = np.where(idx == f)[0]
                z[m] = hit(gp[m], P[f][0], P[f][1], R, K, D)
        side[name] = (z, np.abs(gt - ts[idx]) / 1e6)
    (za, da), (zb, db) = side["a"], side["b"]
    wa = np.where(np.isfinite(za[:, 0]) & (da < 60), 1 / (da + 1e-3), 0)
    wb = np.where(np.isfinite(zb[:, 0]) & (db < 60), 1 / (db + 1e-3), 0)
    W = wa + wb  # the head moves between two frames: weight by time
    m = W > 0
    xy[m] = (np.nan_to_num(za[m]) * wa[m, None] + np.nan_to_num(zb[m]) * wb[m, None]) / W[m, None]
    bad = bl | ~worn
    xy[bad] = np.nan
    with open(out / "gaze_positions_on_surface_LookBack.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "timestamp [ns]",
                "gaze detected on surface",
                "gaze position on surface x [normalized]",
                "gaze position on surface y [normalized]",
            ]
        )
        for t, (x, y) in zip(gt, xy):
            ok = np.isfinite(x) and 0 <= x <= 1200 and 0 <= y <= 720
            w.writerow(
                [
                    t,
                    ok,
                    f"{x / 1200:.6f}" if np.isfinite(x) else "",
                    f"{y / 720:.6f}" if np.isfinite(y) else "",
                ]
            )
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "timestamp [ns]"])
        w.writerow(["LB_START", start])
        w.writerow(["LB_END", ts[end[0]]])
    a, b = start, min(ts[n - 1], ts[end[0]] + 3 * 10**9)
    z = (gt >= a) & (gt <= b)
    near = np.searchsorted(ts[:n], [a, b])
    Q = [q[2] for q in P[near[0] : near[1]] if q]
    info = dict(
        frames=n,
        frames_with_pose_pct=100 * len(Q) / (near[1] - near[0]),
        curvature_radius_page_units=R,
        tag_error_px_median=float(np.median(Q)),
        tag_error_px_flat_screen=cost(1e6),
        gaze_rate_hz=float(1e9 / np.median(np.diff(gt))),
        blink_pct=100 * float(bl[z].mean()),
        not_worn_pct=100 * float((~worn)[z].mean()),
        gaze_on_page_pct=100
        * float(
            np.mean(
                np.isfinite(xy[z, 0])
                & (xy[z, 0] >= 0)
                & (xy[z, 0] <= 1200)
                & (xy[z, 1] >= 0)
                & (xy[z, 1] <= 720)
            )
        ),
        start_from="card" if len(long) == 2 else "dots",
        start_from_dots_minus_used_ms=[(d - start) / 1e6 for d in dots],
        start_to_end_ms=float((ts[end[0]] - start) / 1e6),
        viewing_distance_page_units=float(
            np.median([np.linalg.norm(q[1]) for q in P[near[0] : near[1]] if q])
        ),
    )
    json.dump(info, open(out / "mapping.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:]))
