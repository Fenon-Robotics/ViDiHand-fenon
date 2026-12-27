"""Run ViDiHand2 on the HOT3D test split once per block variant (vidihand_v2/layerwise.py): the full model, a stop after each
block, and each block left out. Joints go to results/layers/<variant>/<clip>.npz; finished files are kept, so it can resume.

    python egodex_trial/layer_sweep.py [MAX_CLIPS]      # MAX_CLIPS 1 for a first check
    python egodex_trial/layer_score.py"""
import json, sys
from pathlib import Path
import numpy as np
from utils.io import load_sample, save_npz
from vidihand_v2.inference import load_model
from vidihand_v2.layerwise import blocks, latent_cache, variants

here = Path(__file__).resolve().parent
data = here / "data" / "hot3d_bench" / "datasets" / "hot3d"
out = here / "results" / "layers"
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None

videos = sorted((data / "mp4" / "rgb_480p").glob("*.mp4"))[:limit]
if not videos:
    sys.exit(f"no videos under {data}: run egodex_trial/fetch_hot3d.py first")
model = load_model()
runs = variants(len(model.tower.blocks))
for video in videos:
    todo = {n: s for n, s in runs.items() if not (out / n / f"{video.stem}.npz").exists()}
    if not todo:
        continue
    sample = load_sample(video, data / "cameras_json" / f"{video.stem}.json")
    with latent_cache(model):
        for name, skip in todo.items():
            with blocks(model.tower, skip, measure=name == "full") as trace:
                joint = model(sample, fit_mano=False)["joint"]
            if trace:
                (out / "trace").mkdir(parents=True, exist_ok=True)
                (out / "trace" / f"{video.stem}.json").write_text(json.dumps(
                    {i: dict(calls=e["calls"], seconds=round(e["seconds"], 4), video_change=float(np.mean(e["video_change"])),
                             token_change=float(np.mean(e["token_change"]))) for i, e in trace.items()}, indent=1))
            part = out / name / f".{video.stem}.part.npz"
            save_npz(part, joint)
            part.replace(out / name / f"{video.stem}.npz")      # an interrupted write never counts as finished
            print(video.stem, name, flush=True)
