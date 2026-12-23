"""Download EgoHandBench's HOT3D test split (videos, cameras, MANO reference) into data/hot3d_bench/."""
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download

REPO = dict(repo_id="WANG-XIXI/EgoHandBench", repo_type="dataset")
out = Path(__file__).resolve().parent / "data" / "hot3d_bench"
manifest = hf_hub_download(filename="datasets/hot3d/manifests/test.parquet", local_dir=out, **REPO)
table = pq.read_table(manifest)
ids = table.column("clip_id").to_pylist()
files = [f"datasets/hot3d/{d}/{i}{ext}" for i in ids for d, ext in (("mp4/rgb_480p", ".mp4"), ("cameras_json", ".json"), ("mano", ".npz"))]
snapshot_download(allow_patterns=files, local_dir=out, **REPO)
print(len(ids), "clips")
