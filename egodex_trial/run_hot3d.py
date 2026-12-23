"""Run ViDiHand2 on an EgoHandBench test split (default HOT3D) and save its joints in EgoHandBench's prediction format."""
import json, sys, time
from pathlib import Path
import numpy as np
from utils.io import load_sample
from vidihand_v2.inference import load_model

here = Path(__file__).resolve().parent
folder, name = sys.argv[1:3] if len(sys.argv) > 2 else ("hot3d_bench", "hot3d")
data = here / "data" / folder / "datasets" / name
out = here / "results" / name
out.mkdir(parents=True, exist_ok=True)
model, timing = load_model(), {}
for video in sorted((data / "mp4" / "rgb_480p").glob("*.mp4")):
    sample = load_sample(video, data / "cameras_json" / f"{video.stem}.json")
    t = time.time()
    joint = model(sample, fit_mano=False)["joint"]
    timing[video.stem] = dict(frames=len(sample["video"]), seconds=round(time.time() - t, 2))
    np.savez_compressed(out / f"{video.stem}.npz", **joint)
    print(video.stem, timing[video.stem], flush=True)
(here / "results" / f"timing_{name}.json").write_text(json.dumps(timing, indent=1))
