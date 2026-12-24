"""ViDiHand2 on real EgoHands video: the 21-frame clip around each of 480 labelled frames (ten per video), scored like
egohands_check.py but matched at IoU 0.5 (and 0.3) against the wearer's and the other person's hand boxes.

Then the same outputs gated by the layer: an output is kept only if it overlaps (IoU 0.3) a box egohands_track.py
calls the wearer's, so ViDiHand2 supplies the hands and left/right, and the layer decides whose they are.

Needs the frame indices and boxes cached by egohands_track.py. Run from the repository root: python egodex_trial/egohands_video.py"""
import glob, json, os
from pathlib import Path
import cv2
import numpy as np
import scipy.io
from scipy.optimize import linear_sum_assignment, minimize
from vidihand_v2.inference import load_model

here = Path(__file__).resolve().parent
src = (here / "egohands_check.py").read_text()
root = here / "data/egohands/labeled/_LABELLED_SAMPLES"
W, H = 1280, 720
F = W / 2 / np.tan(np.radians(54) / 2)          # assumed 54 degree horizontal view, as before
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
# loading of videos and labels, and IoU, are shared with egohands_check.py
exec("NAMES =" + src.split("NAMES =")[1].split("W, H = 1280")[0])
exec("videos = []" + src.split("videos = []")[1].split("def feats")[0])
exec("def iou" + src.split("def iou")[1].split("model = load_model()")[0])
SWAPPED = {"JENGA_OFFICE_B_S": "JENGA_OFFICE_S_B", "JENGA_OFFICE_S_B": "JENGA_OFFICE_B_S"}

model = load_model()
keys = ("own", "own_kept", "own_kept_right_side", "other", "outputs", "out_own", "out_other", "out_nothing")
owned = json.loads((here / "data/egohands/owned_480.json").read_text())
others = json.loads((here / "data/egohands/others_480.json").read_text())
# second rule: drop an output only when it matches a detected non-wearer hand better than any wearer hand
tot = {(g, t): dict.fromkeys(keys, 0) for g in ["ViDiHand2 alone"] + list(owned) + ["drop others: " + o for o in others] for t in (0.5, 0.3)}
for n, v in enumerate(videos):
    index = np.load(here / f"data/egohands/detections/{v['name']}.npz")["index"]
    name = SWAPPED.get(v["name"], v["name"]).split("_")
    cap = cv2.VideoCapture(str(here / f"data/egohands/videos/{name[0].lower()}_{name[1].lower()}_{name[2]}_{name[3]}.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1])
    for i in range(5, 100, 10):
        t = int(index[i])
        ids = np.clip(np.arange(t - 10, t + 11), 0, len(frames) - 1)
        out = model(dict(name=f"{v['name']}_{i}", video=np.stack([frames[j] for j in ids]), K=np.repeat(K[None], 21, 0),
                         source_frame_ids=ids.copy(), fps=30.0), fit_mano=False)["joint"]
        preds = []
        for side in (0, 1):
            if out["valid"][10, side]:
                j = out["joints3d"][10, side]
                uv = j[:, :2] / np.clip(j[:, 2:], 1e-6, None) * F + (W / 2, H / 2)
                preds.append((np.r_[np.clip(uv.min(0), 0, (W, H)), np.clip(uv.max(0), 0, (W, H))], side))
        gt = v["hands"][i]
        for (gate, thr), c in tot.items():
            key = f"{v['name']}_{i}"
            best = lambda p, boxes: max((iou(p, np.array(b)) for b in boxes), default=0)
            if gate == "ViDiHand2 alone":
                kept = preds
            elif gate in owned:
                kept = [(p, s) for p, s in preds if best(p, owned[gate][key]) >= 0.3]
            else:
                o = gate.removeprefix("drop others: ")
                kept = [(p, s) for p, s in preds
                        if not (best(p, others[o][key]) >= 0.3 and best(p, others[o][key]) > best(p, owned[o][key]))]
            cost = np.array([[iou(p, g["box"]) for g in gt] for p, _ in kept]).reshape(len(kept), len(gt))
            match = {r: k for r, k in zip(*linear_sum_assignment(-cost)) if cost[r, k] >= thr} if cost.size else {}
            back = {k: r for r, k in match.items()}
            for k, g in enumerate(gt):
                c["own" if g["own"] else "other"] += 1
                if g["own"] and k in back:
                    c["own_kept"] += 1
                    c["own_kept_right_side"] += kept[back[k]][1] == g["side"]
            for r in range(len(kept)):
                c["outputs"] += 1
                c["out_nothing" if r not in match else "out_own" if gt[match[r]]["own"] else "out_other"] += 1
    print(n + 1, "/", len(videos), v["name"], flush=True)
res = {f"{g}, match IoU {t}": c for (g, t), c in tot.items()}
(here / "results/egohands_video.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
