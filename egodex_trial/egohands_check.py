"""EgoHands check: (1) do box position and size separate the wearer's hands from the other person's? (2) how often does
ViDiHand2 report the other person's hand, and does a filter built on (1) catch it? Single frames: no motion is tested.

The position model is always fitted without the actor wearing the camera in the frames it is tested on.
Run from the repository root: python egodex_trial/egohands_check.py"""
import glob, json, os
from pathlib import Path
import cv2
import numpy as np
import scipy.io
from scipy.optimize import linear_sum_assignment, minimize
from vidihand_v2.inference import load_model

here = Path(__file__).resolve().parent
root = here / "data/egohands/labeled/_LABELLED_SAMPLES"
NAMES = ("myleft", "myright", "yourleft", "yourright")
W, H = 1280, 720
F = W / 2 / np.tan(np.radians(54) / 2)          # Google Glass focal length is not given: assumed 54 degree horizontal view
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])

videos = []
for d in sorted(glob.glob(str(root / "*"))):
    polys = scipy.io.loadmat(d + "/polygons.mat")["polygons"][0]
    frames = sorted(glob.glob(d + "/*.jpg"))
    hands = []
    for p in polys:
        h = []
        for k, n in enumerate(NAMES):
            q = p[n]
            if q.ndim == 2 and q.shape[0] > 2:
                lo, hi = q.min(0), q.max(0)
                h.append(dict(box=np.r_[lo, hi], own=k < 2, side=k % 2))
        hands.append(h)
    videos.append(dict(name=os.path.basename(d), actor=os.path.basename(d).split("_")[2], frames=frames, hands=hands))

def feats(b):
    cx, cy, w, h = (b[0] + b[2]) / 2 / W - 0.5, (b[1] + b[3]) / 2 / H - 0.5, (b[2] - b[0]) / W, (b[3] - b[1]) / H
    return np.array([1, cx, cy, abs(cx), w, h, w * h, b[3] / H, float(b[3] >= H - 5)])

def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) > 0 and max(0, min(a[3], b[3]) - max(a[1], b[1])) > 0

def fit(X, y):
    def loss(w):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        return np.logaddexp(0, z).sum() - y @ z + 0.5 * w @ w, X.T @ (p - y) + w
    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x

models = {}
for a in sorted({v["actor"] for v in videos}):
    rows = [(feats(h["box"]), h["own"]) for v in videos if v["actor"] != a for f in v["hands"] for h in f]
    models[a] = fit(np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float))

res = {"position": {}}
tot = {k: [0, 0, 0, 0] for k in ("all hands", "touching another person's hand box")}   # own right, own n, other right, other n
for v in videos:
    for frame in v["hands"]:
        for h in frame:
            ok = (feats(h["box"]) @ models[v["actor"]] > 0) == h["own"]
            touch = any(o["own"] != h["own"] and overlap(h["box"], o["box"]) for o in frame)
            for key in ["all hands"] + (["touching another person's hand box"] if touch else []):
                i = 0 if h["own"] else 2
                tot[key][i] += ok
                tot[key][i + 1] += 1
for k, (a, n, b, m) in tot.items():
    res["position"][k] = dict(own_hands=n, own_correct=round(100 * a / n, 1), other_hands=m, other_correct=round(100 * b / m, 1))
print(json.dumps(res["position"], indent=1), flush=True)

def iou(a, b):
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)

model = load_model()
keys = ("own_hands", "own_found", "other_hands", "outputs", "on_own", "on_other", "on_nothing",
        "filtered_on_own", "filtered_on_other", "filtered_on_nothing", "own_found_after")
c = dict.fromkeys(keys, 0)
depth = {True: [], False: []}
for n, v in enumerate(videos):
    for i in range(5, 100, 10):                                   # ten labelled frames per video
        img = cv2.imread(v["frames"][i])[..., ::-1]
        clip = np.repeat(img[None], 21, 0)                        # one frame held still: the model needs a clip
        out = model(dict(name=f"{v['name']}_{i}", video=clip.copy(), K=np.repeat(K[None], 21, 0),
                         source_frame_ids=np.arange(21), fps=30.0), fit_mano=False)["joint"]
        preds = []
        for side in (0, 1):
            if out["valid"][10, side]:
                j = out["joints3d"][10, side]
                uv = j[:, :2] / np.clip(j[:, 2:], 1e-6, None) * F + (W / 2, H / 2)
                box = np.r_[np.clip(uv.min(0), 0, (W, H)), np.clip(uv.max(0), 0, (W, H))]
                preds.append(dict(box=box, z=float(np.median(j[:, 2]))))
        gt = v["hands"][i]
        cost = np.array([[iou(p["box"], g["box"]) for g in gt] for p in preds]).reshape(len(preds), len(gt))
        match = {r: k for r, k in zip(*linear_sum_assignment(-cost)) if cost[r, k] >= 0.3} if cost.size else {}
        c["own_hands"] += sum(g["own"] for g in gt)
        c["other_hands"] += sum(not g["own"] for g in gt)
        for r, p in enumerate(preds):
            what = "nothing" if r not in match else ("own" if gt[match[r]]["own"] else "other")
            c["outputs"] += 1
            c["on_" + what] += 1
            if what != "nothing":
                depth[what == "own"].append(p["z"])
            keep = feats(p["box"]) @ models[v["actor"]] > 0
            c["filtered_on_" + what] += not keep
            c["own_found"] += what == "own"
            c["own_found_after"] += bool(what == "own" and keep)
    print(n + 1, "/", len(videos), v["name"], flush=True)
res["vidihand2"] = c
res["depth_m"] = {("own" if k else "other"): dict(n=len(z), median=float(np.median(z)) if z else None) for k, z in depth.items()}
(here / "results/egohands_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps({"vidihand2": c, "depth_m": res["depth_m"]}, indent=1))
