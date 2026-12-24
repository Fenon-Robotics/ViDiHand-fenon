"""The Fenon layer on EHLE, run once with settings frozen on EgoHands. ViDiHand2's released EHLE predictions are kept only where
they overlap (IoU >= 0.3) a hand the layer calls the wearer's. Nothing here reads EHLE's labels, and nothing was tuned on EHLE.

Frozen: FAH's detector (non-commercial) as in egohands_track.py; tracks linked at IoU 0.3 over gaps of up to 15 frames; owner
decided by the box position/size model fitted on all of EgoHands, averaged over the track's past frames; IoU 0.3 gate.
No zoomed retry. ViDiHand2's own boxes, scores, sides and keypoints are unchanged for the hands that are kept.

Run from the FAH checkout: python ehle_layer.py"""
import glob, json, os
from pathlib import Path
import cv2
import numpy as np
import scipy.io
from scipy.optimize import linear_sum_assignment, minimize
from fah.detector import WiLoRHandDetector

F_ = Path.home() / "fenon"
here = F_ / "ViDiHand-fenon/egodex_trial"
ehle = F_ / "EHLE"
src = (here / "egohands_check.py").read_text()
root = here / "data/egohands/labeled/_LABELLED_SAMPLES"
W, H = 1280, 720                                               # EgoHands frame size
exec("NAMES =" + src.split("NAMES =")[1].split("W, H = 1280")[0])
exec("videos = []" + src.split("videos = []")[1].split("def feats")[0])
exec("def fit" + src.split("def fit")[1].split("models = {}")[0])
track_src = (here / "egohands_track.py").read_text()
LINK_IOU, MAX_GAP, GATE_IOU = 0.3, 15, 0.3
exec("def iou" + track_src.split("def iou")[1].split("def detect")[0])
exec("def link" + track_src.split("def link")[1].split("VARIANTS = (")[0])

def feats(b, w_, h_):
    """egohands_check.py's features, relative to the frame size."""
    cx, cy, w, h = (b[0] + b[2]) / 2 / w_ - 0.5, (b[1] + b[3]) / 2 / h_ - 0.5, (b[2] - b[0]) / w_, (b[3] - b[1]) / h_
    return np.array([1, cx, cy, abs(cx), w, h, w * h, b[3] / h_, float(b[3] >= h_ * (1 - 5 / 720))])

rows = [(feats(h["box"], W, H), h["own"]) for v in videos for f in v["hands"] for h in f]
weights = fit(np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float))

released = ehle / "runs/vidihand2/vidihand2"
out = ehle / "runs/fenon_layer"
out.mkdir(exist_ok=True)
cache = here / "data/ehle_detections"
cache.mkdir(parents=True, exist_ok=True)
det = WiLoRHandDetector(str(Path.home() / ".cache/fah/weights/shared/detector.pt"), device="cuda", fast=True, half=True)
count = dict(clips=0, missing_video=0, vidihand2_hands=0, kept=0)
files = sorted(released.glob("????????.json"))
for n, path in enumerate(files):
    pred = json.loads(path.read_text())
    cached = cache / f"{path.stem}.npz"                        # detections are saved, so an interrupted run resumes
    if cached.exists():
        z = np.load(cached)
        boxes, size = np.split(z["boxes"], np.cumsum(z["count"])[:-1]), tuple(z["size"])
    else:
        cap = cv2.VideoCapture(str(ehle / f"data/clips/{path.stem}/left.mp4"))
        boxes, size = [], None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = frame.shape[1], frame.shape[0]
            boxes.append(det(frame)[0].reshape(-1, 4))
        if not boxes:
            count["missing_video"] += 1
            continue
        np.savez(cached, boxes=np.concatenate(boxes), count=[len(b) for b in boxes], size=size)
    ids, running, owned = link(boxes), {}, []
    for t, row in enumerate(ids):
        mine = []
        for b, i in zip(boxes[t], row):
            running.setdefault(i, []).append(float(feats(b, *size) @ weights))
            if np.mean(running[i]) > 0:
                mine.append(b)
        owned.append(mine)
    for f in pred["left"]:
        mine = owned[f["frame"]] if f["frame"] < len(owned) else []
        kept = [h for h in f["hands"] if any(iou(h["box"], b) >= GATE_IOU for b in mine)]
        count["vidihand2_hands"] += len(f["hands"])
        count["kept"] += len(kept)
        f["hands"] = kept
    (out / path.name).write_text(json.dumps(pred))
    count["clips"] += 1
    if n % 200 == 0:
        print(n, "/", len(files), count, flush=True)
system = json.loads((released / "system.json").read_text())
system.update(name="Fenon layer on ViDiHand2", context="video; owner from past frames")
(out / "system.json").write_text(json.dumps(system, indent=1))
(here / "results/ehle_layer_run.json").write_text(json.dumps(count, indent=1))
print(count)
