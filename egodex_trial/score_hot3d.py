"""Score the HOT3D predictions with the same HART-21-style rules as score.py. The reference is the benchmark's fitted MANO."""
import json
from pathlib import Path
import numpy as np
from egodex import in_view
from score import report_on
from utils.mano import ManoModel

here = Path(__file__).resolve().parent
data = here / "data" / "hot3d_bench" / "datasets" / "hot3d"

def clips(folder=here / "results" / "hot3d"):
    mano = ManoModel()
    for result in sorted(folder.glob("*.npz")):
        gt = np.load(data / "mano" / result.name)
        ref = mano.mano2joint({k: gt[k] for k in ("global_orient", "hand_pose", "betas", "cam_trans", "valid")}).astype(float)
        i = json.loads((data / "cameras_json" / f"{result.stem}.json").read_text())["frames"][0]["intrinsics"]
        K = np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]])
        z = np.load(result)
        assert (z["source_frame_ids"] == gt["source_frame_ids"]).all()
        yield result.stem, ref, K, z["joints3d"].astype(float), z["valid"], gt["valid"] & in_view(ref, K, 480, 480), (480, 480)

if __name__ == "__main__":
    report_on(clips(), here / "results" / "scores_hot3d.json")
