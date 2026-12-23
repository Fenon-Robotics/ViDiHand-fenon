"""Average FAH-H and ViDiHand2 predictions on the 98 HOT3D clips, with a recipe fixed before scoring:
for each hand both report, rigidly align ViDiHand2's joints to FAH-H's (rotation and translation, no scale) and take the
50/50 mean. Hands only FAH-H reports are kept as they are; hands only ViDiHand2 reports are dropped.

Run from the FAH checkout: python ensemble.py FAH_RUN_DIR VIDI_RUN_DIR OUT_DIR"""
import pickle, sys
from pathlib import Path
import numpy as np
from bench.common import match_hands

def rigid(a, b):
    """a rotated and translated onto b."""
    ma, mb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ma).T @ (b - mb))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return (a - ma) @ u @ vt + mb

fah, vidi, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
both = only = 0
for path in sorted(fah.glob("*.pkl")):
    d, v = pickle.loads(path.read_bytes()), pickle.loads((vidi / path.name).read_bytes())
    assert len(d["frames"]) == len(v["frames"])
    for a, b in zip(d["frames"], v["frames"]):
        assert a["index"] == b["index"]
        for p in a["pred"]:
            mates = [q for q in b["pred"] if bool(q["is_right"]) == bool(p["is_right"])
                     and np.linalg.norm(q["joints3d"][0] - p["joints3d"][0]) < 0.15]
            if mates:
                q = min(mates, key=lambda q: np.linalg.norm(q["joints3d"][0] - p["joints3d"][0]))
                p["joints3d"] = (p["joints3d"] + rigid(q["joints3d"], p["joints3d"])) / 2
                p.pop("verts3d", None)
                both += 1
            else:
                only += 1
    d["method"] = "fah-h+vidihand2"
    (out / path.name).write_bytes(pickle.dumps(d))
print("hands averaged", both, "kept from FAH-H alone", only)
