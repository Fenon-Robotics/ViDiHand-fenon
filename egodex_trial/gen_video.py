"""Draw ViDiHand2's 21 joints on Gen-HumanEgo clips (CC BY-SA 4.0, GenRobot). Clips are drawn at random with a fixed seed.

Run from the repository root: python egodex_trial/gen_video.py OUT_DIR"""
import json, subprocess, sys
from pathlib import Path
import cv2, imageio_ffmpeg
import numpy as np

here = Path(__file__).resolve().parent
data = here / "data/humanego/datasets/gen_humanego_1h"
OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]   # MANO order -> finger chains
EDGES = [(a - 1 if a % 4 != 1 else 0, a) for a in range(1, 21)]
COLOR = ((255, 176, 40), (20, 130, 255))                                                # BGR: left blue, right orange

names = sorted(p.stem for p in (here / "results/gen_humanego_1h").glob("*.npz"))
for n, name in enumerate(np.random.default_rng(0).choice(names, 2, replace=False)):
    pred = np.load(here / f"results/gen_humanego_1h/{name}.npz")
    cams = {f["source_frame_id"]: f["intrinsics"] for f in json.loads((data / f"cameras_json/{name}.json").read_text())["frames"]}
    cap = cv2.VideoCapture(str(data / f"mp4/rgb_480p/{name}.mp4"))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    length = int(8 * fps)
    start = max(0, len(pred["valid"]) // 2 - length // 2)                              # middle eight seconds
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = Path(sys.argv[1]) / f"gen_{n + 1}.mp4"
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                           "-i", "-", "-an", "-c:v", "libx264", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    for i in range(start, start + length):
        ok, img = cap.read()
        if not ok:
            break
        k = cams[int(pred["source_frame_ids"][i])]
        for side in (0, 1):
            if not pred["valid"][i, side]:
                continue
            j = pred["joints3d"][i, side][OPENPOSE]
            uv = [tuple(map(int, p)) for p in j[:, :2] / j[:, 2:] * (k["fx"], k["fy"]) + (k["cx"], k["cy"])]
            for a, b in EDGES:
                cv2.line(img, uv[a], uv[b], COLOR[side], 2, cv2.LINE_AA)
            for p in uv:
                cv2.circle(img, p, 3, COLOR[side], -1, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
    ff.stdin.close(); ff.wait()
    print(out, name, w, h, fps)
