"""Wearer hand boxes for Gen-HumanEgo (CC BY-SA 4.0, GenRobot) from its MANO annotations, for the development recordings only.
The recordings are split once, by recording id with a fixed seed; the held-out third is listed in results/gen_split.json and is
not to be looked at until the design is final. Run from the repository root: python egodex_trial/gen_boxes.py"""
import json, sys
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from utils.mano import ManoModel

data = here / "data/humanego/datasets/gen_humanego_1h"
names = sorted(p.stem for p in (data / "mano").glob("*.npz"))
recordings = sorted({n.split("_camera")[0] for n in names})
held = sorted(np.random.default_rng(0).choice(recordings, len(recordings) // 3, replace=False).tolist())
dev = [n for n in names if n.split("_camera")[0] not in held]
(here / "results/gen_split.json").write_text(json.dumps(dict(dev=dev, held_out=[n for n in names if n not in dev]), indent=1))

mano, out = ManoModel(), here / "data/gen_boxes"
out.mkdir(exist_ok=True)
for name in dev:
    gt = np.load(data / f"mano/{name}.npz")
    joints = mano.mano2joint({k: gt[k] for k in ("global_orient", "hand_pose", "betas", "cam_trans", "valid")}).astype(float)
    cams = {f["source_frame_id"]: f["intrinsics"] for f in json.loads((data / f"cameras_json/{name}.json").read_text())["frames"]}
    boxes = np.full((len(joints), 2, 4), np.nan)
    for t in range(len(joints)):
        k = cams[int(gt["source_frame_ids"][t])]
        for side in (0, 1):
            j = joints[t, side]
            if not gt["valid"][t, side] or (j[:, 2] <= 0.02).any():
                continue
            uv = j[:, :2] / j[:, 2:] * (k["fx"], k["fy"]) + (k["cx"], k["cy"])
            inside = ((uv >= 0) & (uv < (2 * k["cx"], 2 * k["cy"]))).all(1)
            if inside.mean() >= 0.6:
                c = np.clip(uv, 0, (2 * k["cx"], 2 * k["cy"]))
                boxes[t, side] = (*c.min(0), *c.max(0))
    np.save(out / f"{name}.npy", boxes)
print(len(recordings), "recordings,", len(held), "held out;", len(dev), "development clips")
