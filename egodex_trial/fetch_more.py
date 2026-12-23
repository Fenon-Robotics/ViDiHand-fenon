"""Download the 98 HOT3D-Clips listed by FAH and EgoHandBench's Gen-HumanEgo test split into data/."""
import json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

here = Path(__file__).resolve().parent
split = json.loads((here / "../../FAH/bench/splits/hot3d_bench.json").resolve().read_text())
if sys.argv[1] == "hot3d_clips":
    files = ["clip_definitions.json"] + [c for v in split["clips"].values() for c in v]
    snapshot_download("bop-benchmark/hot3d", repo_type="dataset", local_dir=here / "data" / "hot3d_clips", allow_patterns=files)
else:
    snapshot_download("WANG-XIXI/EgoHandBench", repo_type="dataset", local_dir=here / "data" / "humanego",
                      allow_patterns=["datasets/gen_humanego_1h/*"])
print("done", sys.argv[1])
