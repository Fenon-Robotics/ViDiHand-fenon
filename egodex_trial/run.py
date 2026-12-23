"""Run ViDiHand2 on every clip in data/ and save its joints to results/<clip>.npz."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from egodex import load
from utils.io import load_sample
from vidihand_v2.inference import load_model

here = Path(__file__).resolve().parent
sub = sys.argv[1] if len(sys.argv) > 1 else ""
data, results = here / "data" / sub, here / "results" / sub
results.mkdir(parents=True, exist_ok=True)
model, timing = load_model(), {}
for video in sorted(data.glob("*.mp4")):
    _, K = load(video.with_suffix(".hdf5"))
    camera = dict(K=K, size=(1920, 1080), fps=30.0, source_frame_ids=None)
    import cv2
    n = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT))
    camera["source_frame_ids"] = np.arange(n)
    sample = load_sample(video, camera)
    t = time.time()
    out = model(sample, fit_mano=False)["joint"]
    timing[video.stem] = dict(frames=n, seconds=round(time.time() - t, 2))
    np.savez_compressed(results / f"{video.stem}.npz", joints3d=out["joints3d"], valid=out["valid"])
    print(video.stem, timing[video.stem], flush=True)
(results / "timing.json").write_text(json.dumps(timing, indent=1))
