"""Fetch a fixed random sample of EgoDex test clips (one clip from each of N tasks) without downloading the whole archive."""
import json, random, sys
from pathlib import Path
from remotezip import RemoteZip

URL = "https://ml-site.cdn-apple.com/datasets/egodex/test.zip"
n, seed = int(sys.argv[1]), int(sys.argv[2])
out = Path(__file__).resolve().parent / "data" / (sys.argv[3] if len(sys.argv) > 3 else "")
out.mkdir(parents=True, exist_ok=True)
with RemoteZip(URL) as z:
    clips = {}
    for name in z.namelist():
        if name.endswith(".mp4"):
            _, task, stem = name.split("/")
            clips.setdefault(task, []).append(name[:-4])
    rng = random.Random(seed)
    chosen = [rng.choice(sorted(clips[t])) for t in rng.sample(sorted(clips), n)]
    for clip in chosen:
        task, idx = clip.split("/")[1:]
        for ext in ("mp4", "hdf5"):
            (out / f"{task}__{idx}.{ext}").write_bytes(z.read(f"{clip}.{ext}"))
        print(task, idx, flush=True)
(out / "clips.json").write_text(json.dumps(dict(url=URL, seed=seed, clips=chosen), indent=1))
