"""Side-by-side overlay of two systems on one EHLE clip, with the reviewed reference boxes. Run from the EHLE checkout:
python ehle_video.py CLIP_ID OUT.mp4 RUN_A RUN_B"""
import sys
from pathlib import Path
import cv2, imageio_ffmpeg, numpy as np
from ehle.data import load_clip, load_metadata
from ehle.predictions import load_clip_predictions, load_system

clip_id, out, names = sys.argv[1], sys.argv[2], sys.argv[3:5]
meta = load_metadata("data")[clip_id]
clip = load_clip("data", meta)
runs = []
for name in names:
    d = str(next(Path("runs", name).rglob("system.json")).parent)
    runs.append((load_system(d), load_clip_predictions(d, clip_id)["left"]))
native = lambda b: [int(b[0] / clip.scoring.sx + clip.scoring.x0), int((b[1] - clip.scoring.band) / clip.scoring.sy + clip.scoring.y0),
                    int(b[2] / clip.scoring.sx + clip.scoring.x0), int((b[3] - clip.scoring.band) / clip.scoring.sy + clip.scoring.y0)]
cap = cv2.VideoCapture(f"data/clips/{clip_id}/left.mp4")
reviewed = {f: i for i, f in enumerate(clip.reviewed_frames)}
COL = {"L": (255, 160, 0), "R": (0, 140, 255), None: (200, 200, 200)}        # BGR: left blue, right orange
writer, n = None, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    scale = 512 / frame.shape[1]
    refs = clip.refs["left"][reviewed[n]] if n in reviewed else []
    panels = []
    for system, preds in runs:
        img = frame.copy()
        t = max(2, int(2 / scale))
        for r in refs:
            if r.role in "WO" and r.box is not None:
                x1, y1, x2, y2 = native(r.box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (60, 220, 60) if r.role == "W" else (40, 40, 230), max(1, t // 2))
        for h in preds.get(n, []):
            if system["score_threshold"] is not None and h["score"] is not None and h["score"] < system["score_threshold"]:
                continue
            x1, y1, x2, y2 = map(int, h["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), COL[h["side"]], t)
            cv2.putText(img, {"L": "L", "R": "R", None: "?"}[h["side"]], (x1, max(y1 - 6, 20)), 0, 0.9 / (scale * 1.4), COL[h["side"]], t)
            for p in h["kp2d"] or []:
                cv2.circle(img, (int(p[0]), int(p[1])), max(2, t), COL[h["side"]], -1)
        img = cv2.resize(img, (512, int(round(frame.shape[0] * scale / 2) * 2)))
        cv2.rectangle(img, (0, 0), (512, 30), (0, 0, 0), -1)
        cv2.putText(img, system["name"], (10, 21), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(img)
    both = np.hstack([panels[0], np.zeros((panels[0].shape[0], 8, 3), np.uint8), panels[1]])[..., ::-1]
    if writer is None:
        writer = imageio_ffmpeg.write_frames(out, (both.shape[1], both.shape[0]), fps=meta["fps"] / 2, codec="libx264", quality=None,
                                             macro_block_size=2, output_params=["-crf", "30", "-movflags", "+faststart"])
        writer.send(None)
    writer.send(np.ascontiguousarray(both))
    n += 1
writer.close()
print(clip_id, n, "frames", out)
