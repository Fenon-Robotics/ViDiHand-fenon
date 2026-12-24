"""First test of a camera-independent owner rule, on EgoHands. Each hand is judged from a crop of it and its arm (DINOv2
features, not screen position), averaged over its track, compared with what the wearer's hands look like earlier in the same
video, with at most two hands per frame called the wearer's.

Candidate boxes are perfect (the labelled ones) on the labelled frames; FAH's detector boxes in the other frames only carry
tracks. The classifier is never fitted on the camera wearer of the video it scores. A "wide view" copy shrinks everything to 0.4
(about a 104 degree lens instead of 54); this changes the lens only, not head pose or how arms are held.

Fixed before the first run: pass if the final rule at least halves the old position/size rule's errors on hands that touch
another person's hand box, and its wide-view errors are at most 5 points higher than its normal-view errors.

Needs egohands_track.py's detection cache. Run from the FAH checkout: python identity_check.py"""
import glob, json, os
from pathlib import Path
import cv2
import numpy as np
import scipy.io
import torch
from scipy.optimize import linear_sum_assignment, minimize

here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"
src = (here / "egohands_check.py").read_text()
track_src = (here / "egohands_track.py").read_text()
root = here / "data/egohands/labeled/_LABELLED_SAMPLES"
W, H = 1280, 720
exec("NAMES =" + src.split("NAMES =")[1].split("W, H = 1280")[0])
exec("videos = []" + src.split("videos = []")[1].split("def feats")[0])
exec("def feats" + src.split("def feats")[1].split("models = {}")[0])
LINK_IOU, MAX_GAP = 0.3, 15
exec("def iou" + track_src.split("def iou")[1].split("def detect")[0])
exec("def link" + track_src.split("def link")[1].split("VARIANTS = (")[0])
SWAPPED = {"JENGA_OFFICE_B_S": "JENGA_OFFICE_S_B", "JENGA_OFFICE_S_B": "JENGA_OFFICE_B_S"}

EVERY, EXPAND, WIDE = 5, 2.0, 0.4          # track samples every 5th frame; crop side = 2 x box; wide-view shrink
net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).cuda().eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).cuda()
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).cuda()

def crop(img, box, shrink):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(EXPAND * max(box[2] - box[0], box[3] - box[1]), 8)
    M = np.array([[224 / side, 0, 112 - cx * 224 / side], [0, 224 / side, 112 - cy * 224 / side]])
    c = cv2.warpAffine(img, M, (224, 224))
    if shrink < 1:                                             # the pixels a wider lens would have given this hand
        n = max(int(224 * min(1, side * shrink / 224)), 8)
        c = cv2.resize(cv2.resize(c, (n, n), interpolation=cv2.INTER_AREA), (224, 224))
    return c[..., ::-1].copy()

@torch.no_grad()
def embed(crops):
    out = []
    for i in range(0, len(crops), 256):
        x = torch.from_numpy(np.stack(crops[i:i + 256])).cuda().permute(0, 3, 1, 2).float() / 255
        e = net((x - MEAN) / STD)
        out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)

data = []
for n, v in enumerate(videos):
    z = np.load(here / f"data/egohands/detections/{v['name']}.npz")
    boxes = np.split(z["boxes"], np.cumsum(z["count"])[:-1])
    ids = link(boxes)
    name = SWAPPED.get(v["name"], v["name"]).split("_")
    cap = cv2.VideoCapture(str(here / f"data/egohands/videos/{name[0].lower()}_{name[1].lower()}_{name[2]}_{name[3]}.mp4"))
    wanted = []                                                # (frame, box, track or None, labelled index or None)
    at = {int(t): k for k, t in enumerate(z["index"])}
    for k, t in enumerate(z["index"]):
        gt = v["hands"][k]
        cost = np.array([[iou(g["box"], b) for b in boxes[t]] for g in gt]).reshape(len(gt), len(boxes[t]))
        match = {r: c for r, c in zip(*linear_sum_assignment(-cost)) if cost[r, c] >= 0.5} if cost.size else {}
        for j, g in enumerate(gt):
            wanted.append((int(t), g["box"], ids[t][match[j]] if j in match else None, (k, j)))
    for t in range(0, len(boxes), EVERY):
        if t not in at:
            wanted += [(t, b, i, None) for b, i in zip(boxes[t], ids[t])]
    by_frame = {}
    for w in wanted:
        by_frame.setdefault(w[0], []).append(w)
    items, crops, t = [], {1.0: [], WIDE: []}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for w in by_frame.get(t, []):
            items.append(w)
            for s in crops:
                crops[s].append(crop(frame, w[1], s))
        t += 1
    data.append(dict(items=items, emb={s: embed(c) for s, c in crops.items()}))
    print(n + 1, "/", len(videos), v["name"], len(items), flush=True)

def logistic(X, y, l2=1.0):
    X, y = torch.tensor(X, dtype=torch.float32).cuda(), torch.tensor(y, dtype=torch.float32).cuda()
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w, y, reduction="sum") + 0.5 * l2 * w @ w
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().cpu().numpy()

sig = lambda z: 1 / (1 + np.exp(-z))
with_bias = lambda e: np.c_[np.ones(len(e)), 10 * e]
actor = lambda v: {"B", "S"} if v["name"] in SWAPPED else {v["actor"]}
classifiers, position = {}, {}
for v in videos:
    key = frozenset(actor(v))
    if key in classifiers:
        continue
    train = [(d, u) for d, u in zip(data, videos) if u["actor"] not in key]
    X = np.concatenate([d["emb"][1.0][[i for i, w in enumerate(d["items"]) if w[3]]] for d, _ in train])
    y = [u["hands"][w[3][0]][w[3][1]]["own"] for d, u in train for w in d["items"] if w[3]]
    classifiers[key] = logistic(with_bias(X), y)
    rows = [(feats(h["box"]), h["own"]) for u in videos if u["actor"] not in key for f in u["hands"] for h in f]
    position[key] = fit(np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float))

RULES = ("old: position and size", "appearance, each hand", "+ track average", "+ learns the wearer's hands, two at most")
tot = {s: {r: {g: [0, 0, 0, 0] for g in ("all hands", "touching another person's hand")} for r in RULES} for s in (1.0, WIDE)}
per_video = {s: {r: [] for r in RULES} for s in (1.0, WIDE)}
for d, v in zip(data, videos):
    key = frozenset(actor(v))
    items = d["items"]
    for s in (1.0, WIDE):
        e = d["emb"][s]
        p = sig(with_bias(e) @ classifiers[key])
        track = {}
        for i, w in enumerate(items):
            if w[2] is not None:
                track.setdefault(w[2], []).append(i)
        p_track = np.array([p[track[w[2]]].mean() if w[2] is not None else p[i] for i, w in enumerate(items)])
        mine, theirs = p_track > 0.9, p_track < 0.1            # confident hands in this video, no labels used
        p_final = p_track.copy()
        if mine.sum() >= 5 and theirs.sum() >= 5:
            a, b = (e[m].mean(0) / np.linalg.norm(e[m].mean(0)) for m in (mine, theirs))
            p_enrol = sig(10 * (e @ a - e @ b))
            p_enrol = np.array([p_enrol[track[w[2]]].mean() if w[2] is not None else p_enrol[i] for i, w in enumerate(items)])
            p_final = (p_track + p_enrol) / 2
        frames = {}
        for i, w in enumerate(items):
            if w[3]:
                frames.setdefault(w[3][0], []).append(i)
        wrong = dict.fromkeys(RULES, 0)
        for k, idx in frames.items():
            gt = v["hands"][k]
            top = set(sorted(idx, key=lambda i: -p_final[i])[:2])
            for i in idx:
                h = gt[items[i][3][1]]
                box = h["box"]
                if s < 1:                                      # the old rule sees the box where the wide lens would put it
                    c = np.array([W / 2, H / 2] * 2)
                    box = c + s * (box - c)
                said = (feats(box) @ position[key] > 0, p[i] > 0.5, p_track[i] > 0.5, p_final[i] > 0.5 and i in top)
                touch = any(o["own"] != h["own"] and overlap(h["box"], o["box"]) for o in gt)
                for rule, say in zip(RULES, said):
                    wrong[rule] += bool(say) != h["own"]
                    for g in ["all hands"] + (["touching another person's hand"] if touch else []):
                        j = 0 if h["own"] else 2
                        tot[s][rule][g][j] += bool(say) == h["own"]
                        tot[s][rule][g][j + 1] += 1
        for r in RULES:
            per_video[s][r].append(wrong[r])

res = {}
for s, label in ((1.0, "normal view"), (WIDE, "wide view")):
    res[label] = {}
    for r in RULES:
        res[label][r] = {g: dict(own_correct=round(100 * a / n, 1), other_correct=round(100 * b / m, 1),
                                 error=round(100 * (n - a + m - b) / (n + m), 1), hands=n + m) for g, (a, n, b, m) in tot[s][r].items()}
        d = np.array(per_video[s][r]) - np.array(per_video[s][RULES[0]])
        res[label][r]["videos_better_worse_than_old"] = [int((d < 0).sum()), int((d > 0).sum())]
T = "touching another person's hand"
old, new, wide = (res["normal view"][RULES[0]][T]["error"], res["normal view"][RULES[-1]][T]["error"], res["wide view"][RULES[-1]][T]["error"])
res["pass"] = dict(halves_errors=new <= old / 2, wide_within_5_points=wide - new <= 5)
(here / "results/identity_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
