"""Does the layer's zoomed retry give accurate 3D hands? On the HOT3D test split, which has 3D ground truth, ViDiHand2 runs on
the same 21 frames twice: full view, and a 2x window around one hand with adjusted intrinsics (the retry's rule, but placed from the
ground-truth box). Errors are compared hand by hand on the middle frame.

Run from the repository root: python egodex_trial/zoom_check.py"""
import json
from pathlib import Path
import cv2
import numpy as np
from utils.io import load_sample
from utils.mano import ManoModel
from vidihand_v2.inference import load_model

here = Path(__file__).resolve().parent
data = here / "data/hot3d_bench/datasets/hot3d"
KEEP = [j for j in range(21) if j not in (0, 13)]                 # the 19 joints score.py uses
exec("def procrustes" + (here / "score.py").read_text().split("def procrustes")[1].split("def summarise")[0])

def box2d(j, k, size):
    uv = j @ k.T
    uv = uv[:, :2] / np.clip(uv[:, 2:], 1e-6, None)
    return np.r_[np.clip(uv.min(0), 0, size), np.clip(uv.max(0), 0, size)]

def iou(a, b):
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)

model = load_model()
mano = ManoModel()

def pick(video, ks, ids, name, box):
    """The output hand on `box` in the middle frame: (joints, side), or None."""
    out = model(dict(name=name, video=video, K=ks, source_frame_ids=ids.copy(), fps=30.0), fit_mano=False)["joint"]
    found = [(iou(box2d(out["joints3d"][10, s], ks[10], video.shape[2]), box), out["joints3d"][10, s], s)
             for s in (0, 1) if out["valid"][10, s]]
    best = max(found, key=lambda x: x[0], default=None)
    return (best[1], best[2]) if best and best[0] >= 0.3 else None

def errors(p, g):
    return dict(position=1000 * np.linalg.norm(p[KEEP] - g[KEEP], axis=-1).mean(),
                root_relative=1000 * np.linalg.norm((p - p[0])[KEEP] - (g - g[0])[KEEP], axis=-1).mean(),
                shape=1000 * np.linalg.norm(procrustes(p[KEEP], g[KEEP]) - g[KEEP], axis=-1).mean())

rows, count = [], dict(hands=0, full=0, zoomed=0)
videos = sorted((data / "mp4/rgb_480p").glob("*.mp4"))
for n, path in enumerate(videos):
    sample = load_sample(path, data / "cameras_json" / f"{path.stem}.json")
    z = np.load(data / "mano" / f"{path.stem}.npz")                   # the benchmark's fitted MANO, as score_hot3d.py reads it
    gt = dict(valid=z["valid"], joints3d=mano.mano2joint(
        {k: z[k] for k in ("global_orient", "hand_pose", "betas", "cam_trans", "valid")}).astype(float))
    T, size = len(sample["video"]), sample["video"].shape[2]
    if T < 21:                                                       # too short for one 21-frame window
        continue
    for t in np.linspace(10, T - 11, 5).astype(int):
        ids = np.arange(t - 10, t + 11)
        video, ks = sample["video"][ids], sample["K"][ids]
        for side in (0, 1):
            g = gt["joints3d"][t, side]
            if not gt["valid"][t, side] or (g[:, 2] <= 0).any():
                continue
            box = box2d(g, ks[10], size)
            if min(box[2] - box[0], box[3] - box[1]) < 8:          # out of view
                continue
            cw = int(min(size, max(size / 2, 1.5 * (box[2] - box[0]), 1.5 * (box[3] - box[1]))))
            x0, y0 = (int(np.clip((box[i] + box[i + 2]) / 2 - cw / 2, 0, size - cw)) for i in (0, 1))
            s = size / cw
            crop_k = ks.copy()
            crop_k[:, :2, 2] -= (x0, y0)
            crop_k[:, :2] *= s
            crop = np.stack([cv2.resize(np.ascontiguousarray(f[y0:y0 + cw, x0:x0 + cw]), (size, size)) for f in video])
            full = pick(video, ks, ids, f"{path.stem}_{t}", box)
            zoom = pick(crop, crop_k, ids, f"{path.stem}_{t}_{side}", (box - (x0, y0, x0, y0)) * s)
            count["hands"] += 1
            count["full"] += full is not None
            count["zoomed"] += zoom is not None
            if full and zoom:
                rows.append(dict(clip=path.stem, zoom=s, side_full=int(full[1] == side), side_zoom=int(zoom[1] == side),
                                 full=errors(full[0], g), zoomed=errors(zoom[0], g)))
    print(n + 1, "/", len(videos), path.stem, flush=True)
res = dict(count, both=len(rows), clips=len({r["clip"] for r in rows}), median_zoom=float(np.median([r["zoom"] for r in rows])),
           side_right_full=sum(r["side_full"] for r in rows), side_right_zoomed=sum(r["side_zoom"] for r in rows))
for m in ("position", "root_relative", "shape"):
    a, b = (np.array([r[k][m] for r in rows]) for k in ("full", "zoomed"))
    per_clip = [np.mean([r["zoomed"][m] - r["full"][m] for r in rows if r["clip"] == c]) for c in {r["clip"] for r in rows}]
    res[m + "_mm"] = dict(full=float(a.mean()), zoomed=float(b.mean()), median_full=float(np.median(a)), median_zoomed=float(np.median(b)),
                          hands_zoomed_better_pct=float(100 * (b < a).mean()), clips_zoomed_better=int(sum(d < 0 for d in per_clip)))
(here / "results/zoom_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
