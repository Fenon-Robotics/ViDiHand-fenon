"""Run ViDiHand2 on the 98 HOT3D-Clips listed by FAH and write the pickles FAH's evaluator (bench.evaluate) reads.

Clip reading, rectification and ground truth are FAH's own loader. Writes all 98 clips to results/fah98/all and links the
clips whose recording is not in ViDiHand2's HOT3D training split into results/fah98/unseen."""
import json, pickle, re, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

here = Path(__file__).resolve().parent
fah = (here / "../../FAH").resolve()
sys.path.append(str(fah))
from bench.common import ManoLayer                 # noqa: E402
from bench.datasets.hot3d import Hot3DClip         # noqa: E402
from utils.mano import ManoModel                   # noqa: E402
from vidihand_v2.inference import load_model       # noqa: E402

data = here / "data" / "hot3d_clips"
out = here / "results" / "fah98"
(out / "all").mkdir(parents=True, exist_ok=True)
(out / "unseen").mkdir(exist_ok=True)
mano_dir = str((here / "../checkpoints/mano").resolve())
split = json.loads((fah / "bench/splits/hot3d_bench.json").read_text())
manifest = hf_hub_download("WANG-XIXI/EgoHandBench", "datasets/hot3d/manifests/train.parquet", repo_type="dataset",
                           local_dir=here / "data" / "hot3d_bench")
trained = {re.match(r"(P\d+_[0-9a-f]+)", i).group(1) for i in pq.read_table(manifest).column("clip_id").to_pylist()}
mano, model = ManoLayer(mano_dir, num_pca_comps=15), load_model()
to_openpose = list(ManoModel.openpose)

for rel in [c for v in split["clips"].values() for c in v]:
    name = Path(rel).stem
    clip = Hot3DClip(data / rel, mano_dir, mano=mano)
    frames = [clip.frame(i) for i in range(len(clip))]
    video = np.stack([f["image"][..., ::-1] for f in frames])          # the loader decodes to BGR
    K = frames[0]["K"].astype(float)
    sample = dict(name=name, video=video, K=np.repeat(K[None], len(frames), 0), source_frame_ids=np.arange(len(frames)), fps=30.0)
    t = time.time()
    joint = model(sample, fit_mano=False)["joint"]
    latency = (time.time() - t) / len(frames)
    records = []
    for i, f in enumerate(frames):
        preds = []
        for side in (0, 1):
            if not joint["valid"][i, side]:
                continue
            j = joint["joints3d"][i, side].astype(float)[to_openpose]
            uv = j[:, :2] / np.clip(j[:, 2:], 1e-6, None) * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
            preds.append(dict(bbox=np.r_[uv.min(0), uv.max(0)], is_right=side == 1, joints3d=j))
        strip = lambda hands: [{k: v for k, v in h.items() if k != "verts3d"} for h in hands]
        records.append(dict(index=i, gt=strip(f["hands"]), ignore=strip(f["ignore"]), pred=preds, latency=latency))
    path = out / "all" / f"{name}.pkl"
    path.write_bytes(pickle.dumps(dict(method="vidihand2", dataset="hot3d", video=True, stride=1, frames=records)))
    if frames[0]["sequence_id"] not in trained:
        link = out / "unseen" / path.name
        link.unlink(missing_ok=True)
        link.symlink_to(path)
    print(name, frames[0]["sequence_id"], len(frames), "frames", flush=True)
