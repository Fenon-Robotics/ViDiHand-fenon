"""Does the frozen arm owner rule drop the wearer's own hands on wide-lens footage? Gen-HumanEgo development clips, one person
wearing the camera, so every detected box on an annotated wearer hand (IoU >= 0.3) should be called the wearer's. Same classifier,
detector, tracking and every-5th-frame features as ehle_arm.py. Scored on every 5th frame.

Run from the FAH checkout after gen_boxes.py: python gen_check.py"""
import json
from pathlib import Path
here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"
head = (here / "ehle_arm.py").read_text().split("ehle = Path.home()")[0].replace("import json, os, sys\nfrom pathlib import Path\n", "")
exec(head.replace('here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"\n', ""))
from fah.detector import WiLoRHandDetector
det = WiLoRHandDetector(str(Path.home() / ".cache/fah/weights/shared/detector.pt"), device="cuda", fast=True, half=True)

data_dir = here / "data/humanego/datasets/gen_humanego_1h"
cache_dir = here / "data/gen_features"
cache_dir.mkdir(exist_ok=True)
dev = json.loads((here / "results/gen_split.json").read_text())["dev"]
tot = dict(hands=0, wrong_each=0, wrong_track=0, annotated=0, detected=0)
per_clip = {}
for n, name in enumerate(dev):
    saved = cache_dir / f"{name}.npz"
    if saved.exists():
        z = np.load(saved)
        boxes, at, emb = np.split(z["boxes"], np.cumsum(z["count"])[:-1]), z["at"], z["emb"]
    else:
        cap = cv2.VideoCapture(str(data_dir / f"mp4/rgb_480p/{name}.mp4"))
        boxes, at, crops, arms, t = [], [], [], [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            bs = det(frame)[0].reshape(-1, 4)
            boxes.append(bs)
            if t % EVERY == 0 and len(bs):
                H, W = frame.shape[:2]
                masks = people(frame, 1.0)
                for r, b in enumerate(bs):
                    at.append((t, r))
                    crops.append(crop(frame, b, 1.0))
                    arms.append(outline(masks, b, 1.0))
            t += 1
        at = np.array(at, int).reshape(-1, 2)
        emb = np.c_[embed(crops), np.array(arms).reshape(len(crops), 9)].astype(np.float32)
        np.savez(saved, boxes=np.concatenate(boxes), count=[len(b) for b in boxes], at=at, emb=emb)
    ids = link(boxes)
    p = sig(with_bias(emb) @ weights)
    scores, each = {}, {}
    for (t, r), q in zip(at, p):
        scores.setdefault(ids[t][r], []).append(q)
        each[t, r] = q
    gt = np.load(here / f"data/gen_boxes/{name}.npy")
    c = dict.fromkeys(tot, 0)
    for t in range(0, min(len(gt), len(boxes)), EVERY):
        g = [b for b in gt[t] if not np.isnan(b[0])]
        c["annotated"] += len(g)
        if not g or not len(boxes[t]):
            continue
        cost = np.array([[iou(a, b) for b in boxes[t]] for a in g])
        for i, r in zip(*linear_sum_assignment(-cost)):
            if cost[i, r] < 0.3:
                continue
            c["detected"] += 1
            c["hands"] += 1
            c["wrong_each"] += bool(each[t, r] <= 0.5)
            c["wrong_track"] += bool(np.mean(scores[ids[t][r]]) <= 0.5)
    per_clip[name] = c
    for k in tot:
        tot[k] += c[k]
    print(n + 1, "/", len(dev), name, c["hands"], c["wrong_track"], flush=True)
res = dict(tot, wearer_called_other_each_pct=round(100 * tot["wrong_each"] / tot["hands"], 1),
           wearer_called_other_track_pct=round(100 * tot["wrong_track"] / tot["hands"], 1), clips=per_clip)
(here / "results/gen_check.json").write_text(json.dumps(res, indent=1))
print({k: v for k, v in res.items() if k != "clips"})
