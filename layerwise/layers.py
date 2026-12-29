"""Which video layer matters for finger points? Weaken one of ViDiHand2's 16 transformer blocks at a time and rescore.

"Weaken" keeps KEEP of that block's update (video and query tokens alike). This shows how much the result depends on the block
under that change. It does not show that a block is faulty. Scored like the EHLE keypoint measure in spirit, not with the official
scorer: labelled wearer joints within 10% of the hand box's longer side, missed hands counted as wrong.

Run from the repository root:  PYTHONPATH=.:/path/to/EHLE python layerwise/layers.py /path/to/EHLE/data OUT.json [CLIPS] [KEEP]"""
import collections, json, random, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from utils.io import load_sample
from utils.mano import ManoModel
from vidihand_v2.inference import load_model

TIPS = [4, 8, 12, 16, 20]

def score(clip, pred, c, count):
    xyz = pred["joints3d"][:, :, ManoModel.openpose]                      # to the label joint order
    px = xyz[..., :2] / xyz[..., 2:] * [c["fx"], c["fy"]] + [c["cx"], c["cy"]]
    for i, refs in enumerate(clip.refs["left"]):
        f, hands = clip.reviewed_frames[i], []
        for h in range(2):
            if f < len(px) and pred["valid"][f, h]:
                lo, hi = px[f, h].min(0), px[f, h].max(0)
                pad = 0.15 * (hi - lo)                        # 15% on each side, as in the released EHLE boxes
                box = clip.scoring.box([*(lo - pad), *(hi + pad)], clip_to_area=True)
                if box is not None:
                    hands.append((box, h))
        targets = [r for r in refs if r.role in "WO"]
        iou, match = iou_matrix([b for b, _ in hands], [r.box for r in targets]), {}
        if iou.size:
            a, b = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
            match = {t: hands[p][1] for p, t in zip(a, b) if iou[p, t] >= 0.5}
        for t, ref in enumerate(targets):
            if ref.role != "W" or ref.kp2d is None:
                continue
            gt = np.array([[q[0], q[1]] if q is not None else [np.nan, np.nan] for q in ref.kp2d], float)
            ok = np.isfinite(gt).all(1)
            tips = ok & np.isin(np.arange(21), TIPS)
            count["hands"] += 1
            count["joints"] += int(ok.sum())
            count["tips"] += int(tips.sum())
            if t not in match:
                continue
            count["found"] += 1
            q = np.array([clip.scoring.point(*xy) for xy in px[f, match[t]]], float)
            hit = np.linalg.norm(q - gt, axis=1) <= 0.1 * max(ref.box[2] - ref.box[0], ref.box[3] - ref.box[1])
            count["hit"] += int(hit[ok].sum())
            count["tip_hit"] += int(hit[tips].sum())

def main(root, out, count=40, keep=0.5):
    meta, keep = load_metadata(root), float(keep)
    labelled = lambda i: any(r.role == "W" and r.kp2d is not None for refs in load_clip(root, meta[i]).refs["left"] for r in refs)
    ids = sorted(i for i in meta if labelled(i))
    ids = random.Random(0).sample(ids, min(int(count), len(ids)))
    model = load_model()
    tower, weakened = model.tower, [None]
    plain = tower.attn_output
    def attn_output(block, x, att, e):
        y = plain(block, x, att, e)
        return x + keep * (y - x) if block is weakened[0] else y
    tower.attn_output = attn_output
    clips = []
    for cid in ids:
        m = meta[cid]
        calib = json.loads((Path(root) / "clips" / cid / "calib.json").read_text())
        c = calib["left"]
        K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
        clips.append((load_clip(root, m), c, Path(root) / "clips" / cid / "left.mp4",
                      dict(K=K, source_frame_ids=np.arange(m["n_frames"]), fps=float(m["fps"]), size=tuple(calib["image_size"])), cid))
    report = dict(clips=len(clips), keep=keep, runs={})
    for name in ["unchanged"] + [f"block_{i}" for i in range(len(tower.blocks))]:
        weakened[0] = None if name == "unchanged" else tower.blocks[int(name.split("_")[1])]
        total = collections.Counter()
        for clip, c, video, camera, cid in clips:
            score(clip, model(load_sample(video, camera, cid), fit_mano=False)["joint"], c, total)
        report["runs"][name] = dict(total, pct_found=round(100 * total["found"] / total["hands"], 1),
                                    pct_points=round(100 * total["hit"] / total["joints"], 1),
                                    pct_fingertips=round(100 * total["tip_hit"] / total["tips"], 1))
        Path(out).write_text(json.dumps(report, indent=1))
        print(name, report["runs"][name], flush=True)

if __name__ == "__main__":
    main(*sys.argv[1:])
