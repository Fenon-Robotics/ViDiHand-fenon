"""Layer prototype on continuous EgoHands video: detect hands in every frame (FAH's detector, non-commercial), link them into
tracks, and give each track one owner. Scored on the labelled frames, with the ownership model never fitted on the camera wearer
of the video being scored. Tracker settings were fixed before the first scored run.

Run from the FAH checkout: python egohands_track.py"""
import glob, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import scipy.io
from scipy.optimize import linear_sum_assignment, minimize
from fah.detector import WiLoRHandDetector

here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"
src = (here / "egohands_check.py").read_text()
# the loading, features and fitting are shared with egohands_check.py
exec(src.split("here = Path(__file__)")[0].replace("from vidihand_v2.inference import load_model", ""))
root = here / "data/egohands/labeled/_LABELLED_SAMPLES"
exec("NAMES =" + src.split("NAMES =")[1].split('res = {"position"')[0])

LINK_IOU, MAX_GAP, MATCH_IOU = 0.3, 15, 0.5          # frames are 30 fps

# In the release, these two video files carry each other's names (all 100 labelled frames of each match the other file).
# Which of B and S wore the camera is then uncertain, so the model used for them is fitted without either.
SWAPPED = {"JENGA_OFFICE_B_S": "JENGA_OFFICE_S_B", "JENGA_OFFICE_S_B": "JENGA_OFFICE_B_S"}
rows = [(feats(h["box"]), h["own"]) for v in videos if v["actor"] not in ("B", "S") for f in v["hands"] for h in f]
models["B+S"] = fit(np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float))

def iou(a, b):
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)

def detect(v):
    """Boxes and left/right for every video frame, and the video frame index of each labelled image."""
    cache = here / f"data/egohands/detections/{v['name']}.npz"
    if cache.exists():
        z = np.load(cache)
        cuts = np.cumsum(z["count"])[:-1]
        return np.split(z["boxes"], cuts), np.split(z["right"], cuts), z["index"]
    global det
    if det is None:
        det = WiLoRHandDetector(str(Path.home() / ".cache/fah/weights/shared/detector.pt"), device="cuda", fast=True, half=True)
    small = lambda im: cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    nums = [int(os.path.basename(p)[6:10]) for p in v["frames"]]     # filename numbers are 1-2 frames off: match the pixels
    labelled = [small(cv2.imread(p)) for p in v["frames"]]
    best = [(np.inf, -1)] * len(nums)
    name = SWAPPED.get(v["name"], v["name"])
    cap = cv2.VideoCapture(str(here / f"data/egohands/videos/{name.lower().rsplit('_', 2)[0]}_{'_'.join(name.split('_')[-2:])}.mp4"))
    boxes, right, n = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        near = [k for k, m in enumerate(nums) if -6 <= n - m <= 3]
        if near:
            s = small(frame)
            for k in near:
                e = float(np.abs(s - labelled[k]).mean())
                if e < best[k][0]:
                    best[k] = (e, n)
        b, _, r = det(frame)
        boxes.append(b.reshape(-1, 4))
        right.append(r.astype(int))
        n += 1
    assert n > 0 and max(e for e, _ in best) < 6, (v["name"], n, max(e for e, _ in best))
    index = np.array([i for _, i in best])
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, boxes=np.concatenate(boxes), right=np.concatenate(right), count=[len(b) for b in boxes], index=index)
    return boxes, right, index

def link(boxes):
    """Track id for every detection."""
    live, ids, new = {}, [], 0                                        # id -> (last box, last frame)
    for t, bs in enumerate(boxes):
        live = {i: x for i, x in live.items() if t - x[1] <= MAX_GAP + 1}
        keys = list(live)
        row = [-1] * len(bs)
        if keys and len(bs):
            s = np.array([[iou(b, live[i][0]) for i in keys] for b in bs])
            for r, k in zip(*linear_sum_assignment(-s)):
                if s[r, k] >= LINK_IOU:
                    row[r] = keys[k]
        for r, b in enumerate(bs):
            if row[r] < 0:
                row[r], new = new, new + 1
            live[row[r]] = (b, t)
        ids.append(row)
    return ids

VARIANTS = ("each frame alone", "track, past frames only", "track, whole video", "track, whole video, gaps filled")
keys = ("own", "own_kept", "own_kept_right_side", "other", "other_rejected", "outputs", "out_own", "out_other", "out_nothing")
tot = {n: dict.fromkeys(keys, 0) for n in VARIANTS}
sample = {n: dict.fromkeys(keys, 0) for n in VARIANTS}      # the 480 frames ViDiHand2 is scored on (egohands_video.py)
per_video = {}
owned = {n: {} for n in VARIANTS}                                # wearer boxes on those 480 frames
others = {n: {} for n in VARIANTS[:3]}                           # detected boxes judged not the wearer's
det = None
for n, v in enumerate(videos):
    boxes, right, index = detect(v)
    ids = link(boxes)
    w = models["B+S" if v["name"] in SWAPPED else v["actor"]]
    logit = [[float(feats(b) @ w) for b in bs] for bs in boxes]
    track = {}
    for t, row in enumerate(ids):
        for r, i in enumerate(row):
            track.setdefault(i, []).append((t, r))
    whole = {i: np.mean([logit[t][r] for t, r in x]) for i, x in track.items()}
    side = {i: np.mean([right[t][r] for t, r in x]) for i, x in track.items()}
    past, running, seen_right = [], {}, {}
    for t, row in enumerate(ids):
        p = []
        for r, i in enumerate(row):
            running.setdefault(i, []).append(logit[t][r])
            seen_right.setdefault(i, []).append(right[t][r])
            p.append((np.mean(running[i]) > 0, int(np.mean(seen_right[i]) > 0.5)))
        past.append(p)
    filled = {}                                                       # boxes interpolated across a track's short gaps
    for i, x in track.items():
        for (t0, r0), (t1, r1) in zip(x, x[1:]):
            for t in range(t0 + 1, t1):
                a = (t - t0) / (t1 - t0)
                filled.setdefault(t, []).append((i, (1 - a) * boxes[t0][r0] + a * boxes[t1][r1]))
    per_video[v["name"]] = {}
    for name in VARIANTS:
        c = dict.fromkeys(keys, 0)
        for k_frame, (gt, t) in enumerate(zip(v["hands"], index)):
            before = dict(c)
            out = []                                                  # (box, side) reported as the wearer's
            for r, b in enumerate(boxes[t]):
                i = ids[t][r]
                if name == VARIANTS[0]:
                    mine, s = logit[t][r] > 0, int(right[t][r])
                elif name == VARIANTS[1]:
                    mine, s = past[t][r]
                else:
                    mine, s = whole[i] > 0, int(side[i] > 0.5)
                if mine:
                    out.append((b, s))
            if name == VARIANTS[3]:
                out += [(b, int(side[i] > 0.5)) for i, b in filled.get(t, []) if whole[i] > 0]
            if k_frame in range(5, 100, 10):
                owned[name][f"{v['name']}_{k_frame}"] = [[float(x) for x in b] for b, _ in out]
                if name in others:
                    others[name][f"{v['name']}_{k_frame}"] = [[float(x) for x in b] for b in boxes[t]
                                                             if not any(np.array_equal(b, o) for o, _ in out)]
            cost = np.array([[iou(b, g["box"]) for g in gt] for b, _ in out]).reshape(len(out), len(gt))
            match = {r: k for r, k in zip(*linear_sum_assignment(-cost)) if cost[r, k] >= MATCH_IOU} if cost.size else {}
            back = {k: r for r, k in match.items()}
            for k, g in enumerate(gt):
                who = "own" if g["own"] else "other"
                c[who] += 1
                if g["own"] and k in back:
                    c["own_kept"] += 1
                    c["own_kept_right_side"] += out[back[k]][1] == g["side"]
                if not g["own"] and k not in back:
                    c["other_rejected"] += 1              # includes hands the detector never found
            for r in range(len(out)):
                c["outputs"] += 1
                c["out_nothing" if r not in match else "out_own" if gt[match[r]]["own"] else "out_other"] += 1
            if k_frame in range(5, 100, 10):
                for k in keys:
                    sample[name][k] += c[k] - before[k]
        per_video[v["name"]][name] = c
        for k in keys:
            tot[name][k] += c[k]
    print(n + 1, "/", len(videos), v["name"], flush=True)
summary = {}
for name, c in tot.items():
    summary[name] = dict(c, own_found_pct=round(100 * c["own_kept"] / c["own"], 1),
                         precision_pct=round(100 * c["out_own"] / c["outputs"], 1),
                         on_other_pct=round(100 * c["out_other"] / c["outputs"], 1))
    if name != VARIANTS[0]:
        f1 = lambda x: 2 * x["out_own"] / max(1, x["own"] + x["outputs"])
        d = [f1(p[name]) - f1(p[VARIANTS[0]]) for p in per_video.values()]
        summary[name]["videos_better_worse_than_single_frame"] = [sum(x > 0 for x in d), sum(x < 0 for x in d)]
summary["same 480 frames as ViDiHand2"] = sample
(here / "data/egohands/owned_480.json").write_text(json.dumps(owned))
(here / "data/egohands/others_480.json").write_text(json.dumps(others))
(here / "results/egohands_track.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
