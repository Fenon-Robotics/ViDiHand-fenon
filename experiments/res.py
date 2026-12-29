"""Run ViDiHand2 on EHLE clips and score the 2D joints after each step, on the same hands.

Hands are matched to wearer labels with the final output's box (IoU >= 0.5). Every step is then scored on those hands, so the steps
differ only in where they put the joints. Score: share of labelled joints within 10% of the hand box's longer side.

Run from the repository root:  PYTHONPATH=.:/path/to/EHLE python ehle_analysis/stages.py /path/to/EHLE/data OUT.json [CLIPS]"""
import collections, json, random, sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from utils.io import load_sample, model_size
from utils.mano import ManoModel
from vidihand_v2.inference import load_model

STEPS = ["first_guess", "guess_plus_offset", "close_read", "close_read_over_time", "final_after_3d"]

def main(root, out, count=100, short=480):
    short = int(short)
    meta = load_metadata(root)
    labelled = lambda i: meta[i]["source"] == "ropedia" and any(r.role == "W" and r.kp2d is not None for refs in load_clip(root, meta[i]).refs["left"] for r in refs)
    ids = sorted(i for i in meta if labelled(i))
    print(len(ids), "clips have reviewed wearer keypoints", flush=True)
    ids = random.Random(0).sample(ids, min(int(count), len(ids)))
    model, store = load_model(), {}
    solve = model.solve
    def keep(rec, intr, fps, canvas):
        t = len(rec["exists_3d"])
        scale = torch.tensor([float(canvas[0]), float(canvas[1])], device=model.device)
        mu = rec["joints2d"].float()
        store.update(first_guess=(mu * scale).cpu().numpy(), guess_plus_offset=(model.amodal(rec["joint_feat"], mu) * scale).cpu().numpy(),
                     close_read=rec["read_px"].reshape(t, 2, 21, 2).float().cpu().numpy(),
                     close_read_over_time=rec["pooled_px"].reshape(t, 2, 21, 2).float().cpu().numpy())
        return solve(rec, intr, fps, canvas)
    model.solve = keep
    hits, total, matched = collections.Counter(), collections.Counter(), 0
    everyone, all_joints, final_hits = 0, 0, 0
    for n, cid in enumerate(ids):
        clip = load_clip(root, meta[cid])
        calib = json.loads((Path(root) / "clips" / cid / "calib.json").read_text())
        c = calib["left"]
        K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
        frames_path = Path(root) / "clips" / cid / "left.mp4"
        width, height = calib["image_size"]
        sample = load_sample(frames_path, dict(K=K, source_frame_ids=np.arange(meta[cid]["n_frames"]), fps=float(meta[cid]["fps"]),
                                               size=(width, height)), cid)
        pred = model(sample, fit_mano=False, resize=short)["joint"]
        canvas = model_size(width, height, short)
        sx, sy = canvas[0] / width, canvas[1] / height
        xyz = pred["joints3d"][:, :, ManoModel.openpose]                     # to the label joint order
        final = xyz[..., :2] / xyz[..., 2:] * [c["fx"], c["fy"]] + [c["cx"], c["cy"]]
        stages = {k: (store[k][:len(final)] + 0.5) / [sx, sy] - 0.5 for k in STEPS[:-1]}
        stages["final_after_3d"] = final
        for i, refs in enumerate(clip.refs["left"]):
            f = clip.reviewed_frames[i]
            hands = []
            for h in range(2):
                if f < len(final) and pred["valid"][f, h]:
                    lo, hi = final[f, h].min(0), final[f, h].max(0)
                    pad = 0.15 * (hi - lo)
                    box = clip.scoring.box([*(lo - pad), *(hi + pad)], clip_to_area=True)
                    if box is not None:
                        hands.append((box, h))
            targets = [r for r in refs if r.role in "WO"]
            for r in targets:
                if r.role == "W" and r.kp2d is not None:
                    everyone += 1
                    all_joints += sum(q is not None for q in r.kp2d)
            iou = iou_matrix([b for b, _ in hands], [r.box for r in targets])
            if not iou.size:
                continue
            a, b = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
            for p, t in zip(a, b):
                ref = targets[t]
                if iou[p, t] < 0.5 or ref.role != "W" or ref.kp2d is None:
                    continue
                gt = np.array([[q[0], q[1]] if q is not None else [np.nan, np.nan] for q in ref.kp2d], float)
                ok = np.isfinite(gt).all(1)
                tol = 0.1 * max(ref.box[2] - ref.box[0], ref.box[3] - ref.box[1])
                matched += 1
                for k in STEPS:
                    q = np.array([clip.scoring.point(*xy) for xy in stages[k][f, hands[p][1]]], float)
                    hit = np.linalg.norm(q[ok] - gt[ok], axis=1) <= tol
                    tip = np.isin(np.flatnonzero(ok), [4, 8, 12, 16, 20])
                    hits[k] += int(hit.sum()); total[k] += len(hit)
                    hits[k + " tips"] += int(hit[tip].sum()); total[k + " tips"] += int(tip.sum())
        if (n + 1) % 20 == 0 or n + 1 == len(ids):
            report = dict(short_side=short, clips=n + 1, labelled_hands=everyone, matched_hands=matched,
                          pct_hands_found=round(100 * matched / max(everyone, 1), 1),
                          pct_correct_counting_misses=round(100 * hits["final_after_3d"] / max(all_joints, 1), 1), pct_correct={k: round(100 * hits[k] / max(total[k], 1), 1) for k in total})
            Path(out).write_text(json.dumps(report, indent=1))
            print(json.dumps(report), flush=True)

if __name__ == "__main__":
    main(*sys.argv[1:])
