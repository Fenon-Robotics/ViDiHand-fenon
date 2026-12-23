"""Post-processing variants of the released ViDiHand2 predictions; chosen on half the sessions, checked on the other half."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from ehle.data import load_clip, load_metadata
from ehle.evaluate import evaluate
from ehle.matching import iou_matrix

OUT = Path(sys.argv[1])
meta = load_metadata("data")
half = {c: int(hashlib.md5(m["session"].encode()).hexdigest(), 16) % 2 for c, m in meta.items()}
DEV, TEST = [c for c in meta if half[c] == 0], [c for c in meta if half[c] == 1]
run = lambda n: next(Path("runs", n).rglob("system.json")).parent
base = run("vidihand2")
sysd = json.loads((base / "system.json").read_text())

def read(d, c):
    p = d / f"{c}.json"
    return {f["frame"]: f["hands"] for f in json.loads(p.read_text()).get("left", [])} if p.exists() else {}

def write(name, fn, thr=None):
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    (d / "system.json").write_text(json.dumps({**sysd, "name": name, "score_threshold": sysd["score_threshold"] if thr is None else thr}))
    for c in meta:
        fr = fn(c, read(base, c))
        (d / f"{c}.json").write_text(json.dumps({"clip_id": c, "left": [{"frame": k, "hands": v} for k, v in sorted(fr.items())]}))
    return d

def joints_from(other, blend=1.0):
    od = run(other)
    def fn(c, fr):
        o = read(od, c)
        for k, hands in fr.items():
            cand = [h for h in o.get(k, []) if h.get("kp2d")]
            if not hands or not cand:
                continue
            iou = iou_matrix([h["box"] for h in hands], [h["box"] for h in cand])
            for i, h in enumerate(hands):
                j = int(np.argmax(iou[i]))
                if iou[i, j] >= 0.5:
                    h["kp2d"] = ((1 - blend) * np.array(h["kp2d"])[:, :2] + blend * np.array(cand[j]["kp2d"])[:, :2]).tolist()
        return fr
    return fn

def fill(gap):
    def fn(c, fr):
        seen = {}
        for k, hands in fr.items():
            for h in hands:
                if h["score"] >= sysd["score_threshold"]:
                    seen.setdefault(h["track_id"], {})[k] = h
        for t, s in seen.items():
            ks = sorted(s)
            for a, b in zip(ks, ks[1:]):
                if 1 < b - a <= gap + 1:
                    for k in range(a + 1, b):
                        w = (k - a) / (b - a)
                        mix = lambda key: ((1 - w) * np.array(s[a][key]) + w * np.array(s[b][key])).tolist()
                        fr.setdefault(k, []).append({**s[a], "box": mix("box"), "kp2d": mix("kp2d"), "score": min(s[a]["score"], s[b]["score"])})
        return fr
    return fn

KEYS = None
def score(d, ids, label):
    g = evaluate("data", str(d), n_boot=0, workers=16, clip_ids=ids)["views"]["left"]["groups"]
    name = "all" if "all" in g else next(iter(g))
    m = g[name]
    empty = next((g[k] for k in g if "no_hand" in k or "no hand" in k.lower() or k == "no_hands"), {})
    global KEYS
    if KEYS is None:
        KEYS = list(m); print("groups", list(g)[:12]); print("metrics", KEYS)
    pick = {k: v for k, v in m.items() if isinstance(v, (int, float)) and any(s in k.lower() for s in ("ap50", "recall", "precision", "side", "flip", "pck", "fp", "dropout"))}
    print(label, json.dumps({k: round(v, 4) for k, v in pick.items()}), "| empty", json.dumps({k: round(v, 4) for k, v in empty.items() if "fp" in k.lower() and isinstance(v, float)}), flush=True)

score(base, DEV, "DEV base")
for t in (0.3, 0.7, 0.95, 0.99):
    score(write(f"thr{t}", lambda c, fr: fr, t), DEV, f"DEV thr{t}")
for other in ("wilor", "hamer"):
    score(write(f"kp_{other}", joints_from(other)), DEV, f"DEV kp_{other}")
score(write("kp_wilor_half", joints_from("wilor", 0.5)), DEV, "DEV kp_wilor_half")
for g in (3, 10):
    score(write(f"fill{g}", fill(g)), DEV, f"DEV fill{g}")
print("dev sessions/clips", len(DEV), "test", len(TEST))

if len(sys.argv) > 2:
    best = write("combined", joints_from("hamer"), 0.95)
    score(base, TEST, "TEST base")
    score(best, TEST, "TEST combined")
    score(base, list(meta), "ALL base")
    score(best, list(meta), "ALL combined")
