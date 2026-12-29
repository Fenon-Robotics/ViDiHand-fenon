"""Where ViDiHand2's 2D joints go wrong on EHLE (released predictions, left view, wearer hands with reviewed keypoints).

The "shift" and "similarity" rows use the labels to correct each predicted hand, so they are diagnostics, not scores.

Run from the EHLE checkout:  python joint_errors.py OUT.json"""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from ehle.predictions import load_clip_predictions
from fuse import run_dir

def main(out):
    run, count = run_dir("vidihand2"), collections.Counter()
    hit_j, all_j = np.zeros(21), np.zeros(21)
    for cid, meta in load_metadata("data").items():
        clip = load_clip("data", meta)
        preds = (load_clip_predictions(run, cid) or {}).get("left", {})
        for i, refs in enumerate(clip.refs["left"]):
            hands = [(clip.scoring.box(h["box"], clip_to_area=True), h) for h in preds.get(clip.reviewed_frames[i], [])
                     if (h["score"] or 1) >= 0.05]
            hands = [x for x in hands if x[0] is not None]
            targets = [r for r in refs if r.role in "WO"]
            iou, match = iou_matrix([b for b, _ in hands], [r.box for r in targets]), {}
            if iou.size:
                a, b = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
                match = {c: r for r, c in zip(a, b) if iou[r, c] >= 0.5}
            for c, ref in enumerate(targets):
                if ref.role != "W" or ref.kp2d is None:
                    continue
                gt = np.array([[p[0], p[1]] if p is not None else [np.nan, np.nan] for p in ref.kp2d], float)
                ok = np.isfinite(gt).all(1)
                if not ok.sum():
                    continue
                count["joints"] += int(ok.sum())
                if c not in match or not hands[match[c]][1]["kp2d"]:
                    count["on_missed_hands"] += int(ok.sum())
                    continue
                pred = np.array([clip.scoring.point(p[0], p[1]) for p in hands[match[c]][1]["kp2d"]], float)
                tol = 0.1 * max(ref.box[2] - ref.box[0], ref.box[3] - ref.box[1])
                err = pred - gt
                hit = np.linalg.norm(err, axis=1) <= tol
                count["on_found_hands"] += int(ok.sum())
                count["correct"] += int(hit[ok].sum())
                hit_j[ok] += hit[ok]
                all_j[ok] += 1
                shifted = err[ok] - np.median(err[ok], 0)
                count["correct_after_shift"] += int((np.linalg.norm(shifted, axis=1) <= tol).sum())
                p, g = pred[ok] - pred[ok].mean(0), gt[ok] - gt[ok].mean(0)
                z, w = p[:, 0] + 1j * p[:, 1], g[:, 0] + 1j * g[:, 1]
                fit = np.vdot(z, w) / max(np.vdot(z, z).real, 1e-9)
                count["correct_after_similarity"] += int((np.abs(fit * z - w) <= tol).sum())
    pct = lambda k, d: round(100 * count[k] / count[d], 1)
    report = dict(count, pct_on_missed_hands=pct("on_missed_hands", "joints"),
                  pct_correct=pct("correct", "on_found_hands"),
                  pct_correct_after_shift=pct("correct_after_shift", "on_found_hands"),
                  pct_correct_after_similarity=pct("correct_after_similarity", "on_found_hands"),
                  pct_correct_per_joint=np.round(100 * hit_j / np.maximum(all_j, 1), 1).tolist())
    Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report))

if __name__ == "__main__":
    main(sys.argv[1])
