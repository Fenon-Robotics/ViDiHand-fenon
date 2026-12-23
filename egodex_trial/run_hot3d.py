"""Run ViDiHand2 on the HOT3D test split and save its joints in EgoHandBench's prediction format."""
import json, time
from pathlib import Path
import numpy as np
from utils.io import load_sample
from vidihand_v2.inference import load_model

here = Path(__file__).resolve().parent
data = here / "data" / "hot3d_bench" / "datasets" / "hot3d"
out = here / "results" / "hot3d"
out.mkdir(parents=True, exist_ok=True)
model, timing = load_model(), {}
for video in sorted((data / "mp4" / "rgb_480p").glob("*.mp4")):
    sample = load_sample(video, data / "cameras_json" / f"{video.stem}.json")
    t = time.time()
    joint = model(sample, fit_mano=False)["joint"]
    timing[video.stem] = dict(frames=len(sample["video"]), seconds=round(time.time() - t, 2))
    np.savez_compressed(out / f"{video.stem}.npz", **joint)
    print(video.stem, timing[video.stem], flush=True)
(here / "results" / "timing_hot3d.json").write_text(json.dumps(timing, indent=1))
