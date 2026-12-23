"""Layer prototype on EgoHands' labelled frames: find every hand (FAH's detector, non-commercial), then decide which are the
wearer's from box position and size. The ownership model never sees the actor wearing the camera in the frames it is scored on.

Run from the FAH checkout: python egohands_layer.py"""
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

def iou(a, b):
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)

det = WiLoRHandDetector(str(Path.home() / ".cache/fah/weights/shared/detector.pt"), device="cuda", fast=True, half=True)
c = dict.fromkeys(("own", "own_detected", "own_kept", "own_kept_right_side", "other", "other_detected", "other_rejected",
                   "outputs", "out_own", "out_other", "out_nothing"), 0)
for v in videos:
    for path, gt in zip(v["frames"], v["hands"]):
        boxes, scores, right = det(cv2.imread(path))
        mine = [bool(feats(b) @ models[v["actor"]] > 0) for b in boxes]
        cost = np.array([[iou(b, g["box"]) for g in gt] for b in boxes]).reshape(len(boxes), len(gt))
        match = {r: k for r, k in zip(*linear_sum_assignment(-cost)) if cost[r, k] >= 0.5} if cost.size else {}
        back = {k: r for r, k in match.items()}
        for k, g in enumerate(gt):
            who = "own" if g["own"] else "other"
            c[who] += 1
            if k in back:
                r = back[k]
                c[who + "_detected"] += 1
                if g["own"] and mine[r]:
                    c["own_kept"] += 1
                    c["own_kept_right_side"] += int(right[r]) == g["side"]
                if not g["own"] and not mine[r]:
                    c["other_rejected"] += 1
        for r in range(len(boxes)):
            if mine[r]:
                c["outputs"] += 1
                c["out_nothing" if r not in match else "out_own" if gt[match[r]]["own"] else "out_other"] += 1
(here / "results/egohands_layer.json").write_text(json.dumps(c, indent=1))
print(json.dumps(c, indent=1))
