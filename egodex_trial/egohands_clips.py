"""Side-by-side EgoHands clips: ViDiHand2 alone, and with the fail-open gate of egohands_gate.py on every frame. Each clip is the
five seconds around one of the 480 scored frames, drawn at random (seed 0, one per video) from the wins, the ties where both still
have an error, and the failures.

Run from the repository root after egohands_gate.py: python egodex_trial/egohands_clips.py OUT_DIR"""
import json, sys
import torch
from pathlib import Path
import imageio_ffmpeg
here = Path(__file__).resolve().parent
exec((here / "egohands_gate.py").read_text().split('if __name__ == "__main__":')[0].replace("Path(__file__).resolve().parent", "here"))

OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]     # as in gen_video.py
EDGES = [(a - 1 if a % 4 != 1 else 0, a) for a in range(1, 21)]
COLOR = ((40, 176, 255), (255, 130, 20))                                                  # RGB: left, right
HALF, WANT = 75, dict(win=4, tie=2, fail=2)

rows = json.loads((here / "data/egohands/gate_frames.json").read_text())
kind = lambda r: ("win" if r["errors"]["fail open"] < r["errors"]["ViDiHand2 alone"] else "fail" if r["errors"]["fail open"] >
                  r["errors"]["ViDiHand2 alone"] else "tie" if r["errors"]["fail open"] else None)
rng, used, picked = np.random.default_rng(0), set(), []
for k, n in WANT.items():
    pool = [r for r in rows if kind(r) == k]
    for i in rng.permutation(len(pool)):
        if n and pool[i]["video"] not in used:
            picked.append((k, pool[i]))
            used.add(pool[i]["video"])
            n -= 1

def all_frames(frames, start, end, name):
    """ViDiHand2 on consecutive 21-frame clips covering [start, end): per frame, (box, side, joints in pixels)."""
    res = []
    for a in range(start, end, 21):
        ids = np.clip(np.arange(a, a + 21), 0, len(frames) - 1)
        out = model(dict(name=f"{name}_{a}", video=np.stack([frames[j] for j in ids]), K=np.repeat(K[None], 21, 0),
                         source_frame_ids=ids.copy(), fps=30.0), fit_mano=False)["joint"]
        for t in range(min(21, end - a)):
            hs = []
            for side in (0, 1):
                if out["valid"][t, side]:
                    uv = out["joints3d"][t, side] @ K.T
                    uv = uv[:, :2] / np.clip(uv[:, 2:], 1e-6, None)
                    hs.append((np.r_[np.clip(uv.min(0), 0, (W, H)), np.clip(uv.max(0), 0, (W, H))], side, uv[OPENPOSE]))
            res.append(hs)
    return res

from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
faces = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1, box_score_thresh=0.5).cuda().eval()

@torch.no_grad()
def face_boxes(frame):
    """A box around each visible head, from nose, eye and ear keypoints."""
    out = faces([torch.from_numpy(np.ascontiguousarray(frame)).cuda().permute(2, 0, 1).float() / 255])[0]
    res = []
    for box, kp, score in zip(out["boxes"], out["keypoints"], out["keypoints_scores"]):
        head = kp[:3][score[:3] > 3, :2].cpu().numpy()                      # nose and eyes only: hands fool the rest
        if len(head) >= 2 and head[:, 1].mean() < 0.55 * H:                   # the other person sits across the table
            c = head.mean(0)
            r = float(np.clip(max(1.6 * np.ptp(head[:, 0]), 0.1 * float(box[2] - box[0])), 55, 105))
            res.append(np.clip([c[0] - r, c[1] - 1.2 * r, c[0] + r, c[1] + 1.4 * r], 0, (W, H, W, H)).astype(int))
    return res

def pixelate(frame, boxes):
    img = frame.copy()
    for x0, y0, x1, y1 in boxes:
        if x1 - x0 > 8 and y1 - y0 > 8:
            small = cv2.resize(img[y0:y1, x0:x1], (7, 9), interpolation=cv2.INTER_AREA)
            img[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return img

def panel(frame, hs, title):
    img = np.ascontiguousarray(frame.copy())
    for _, side, uv in hs:
        pts = [tuple(map(int, np.clip(p, -4000, 4000))) for p in uv]
        for a, b in EDGES:
            cv2.line(img, pts[a], pts[b], COLOR[side], 4, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 6, COLOR[side], -1, cv2.LINE_AA)
    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
    cv2.putText(img, title, (10, 21), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return img

out_dir, index_of = Path(sys.argv[1]), []
count = {}
for k, r in picked:
    count[k] = count.get(k, 0) + 1
    frames = read(r["video"])
    by_frame, _ = judged(r["video"])
    start = int(np.clip(r["t"] - HALF, 0, len(frames) - 2 * HALF))
    preds = all_frames(frames, start, start + 2 * HALF, r["video"])
    name = f"eh_{k}_{count[k]}.mp4"
    w = imageio_ffmpeg.write_frames(str(out_dir / name), (1288, 360), fps=15, codec="libx264", quality=None, macro_block_size=2,
                                    output_params=["-crf", "29", "-movflags", "+faststart"])
    w.send(None)
    heads = [face_boxes(frames[t]) for t in range(start, start + 2 * HALF)]
    for t, hs in enumerate(preds, start):
        kept = gate([(h[0], h) for h in hs], by_frame[t], "fail open")
        i = t - start
        shown = pixelate(frames[t], [b for near in heads[max(0, i - 24):i + 25] for b in near])     # held over missed frames
        both = np.hstack([panel(shown, hs, "ViDiHand2"), np.zeros((360, 8, 3), np.uint8),
                          panel(shown, [h for _, h in kept], "ViDiHand2 + Fenon layer")])
        w.send(np.ascontiguousarray(both))
    w.close()
    index_of.append(dict(file=name, kind=k, video=r["video"], frame=r["t"]))
    print(name, r["video"], r["t"], flush=True)
(here / "results/egohands_clips.json").write_text(json.dumps(index_of, indent=1))
