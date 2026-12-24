"""The appearance + arm outline owner rule on EHLE, run once, frozen as on EgoHands. ViDiHand2's released predictions are gated
with egohands_gate.py's own gate (primary: fail open; also wearer only). Nothing here reads EHLE's labels.

Frozen: classifier fitted on all labelled EgoHands boxes; FAH detector boxes (cached by ehle_layer.py, non-commercial); tracks
linked at IoU 0.3, gap 15; features on every 5th frame; track score = their mean, above 0.5 is the wearer; a track with no sampled
frame never causes a drop. Only adaptation: frames wider than 1280 pixels (EgoHands' width) are shrunk to it.

Run from the FAH checkout: python ehle_arm.py. Features are saved per clip, so an interrupted run resumes."""
import json, os, sys
from pathlib import Path
here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"
exec((here / "arm_check.py").read_text().split("data = []")[0])
exec("def logistic" + (here / "arm_check.py").read_text().split("def logistic")[1].split("actor = lambda")[0])
gate_src = (here / "egohands_gate.py").read_text()
exec("def gate" + gate_src.split("def gate")[1].split("def read")[0])

# the classifier, from the features arm_check.py saved on the labelled EgoHands boxes
X, y = [], []
for v in videos:
    z = np.load(cache / f"{v['name']}.npz")
    for (_, k, j), e in zip(z["meta"], z["emb1.0"]):
        if k >= 0:
            X.append(e)
            y.append(v["hands"][k][j]["own"])
weights = logistic(with_bias(np.stack(X)), y)
print("fitted on", len(y), "EgoHands hands", flush=True)

ehle = Path.home() / "fenon/EHLE"
detections, feats_dir = here / "data/ehle_detections", here / "data/ehle_arm_features"
feats_dir.mkdir(exist_ok=True)
ids_all = sorted(p.stem for p in (ehle / "runs/vidihand2/vidihand2").glob("????????.json"))[:int(os.environ.get("LIMIT", 10 ** 9))]

def boxes_of(clip):
    z = np.load(detections / f"{clip}.npz")
    return np.split(z["boxes"], np.cumsum(z["count"])[:-1]), tuple(int(x) for x in z["size"])

class Sampled(torch.utils.data.Dataset):
    def __init__(self, clips): self.clips = clips
    def __len__(self): return len(self.clips)
    def __getitem__(self, i):
        cv2.setNumThreads(1)
        clip = self.clips[i]
        boxes, (w, h) = boxes_of(clip)
        s = min(1.0, 1280 / w)
        cap = cv2.VideoCapture(str(ehle / f"data/clips/{clip}/left.mp4"))
        frames = []
        for t in range(len(boxes)):
            if not cap.grab():
                break
            if t % EVERY == 0 and len(boxes[t]):
                f = cap.retrieve()[1]
                if s < 1:
                    f = cv2.resize(f, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                frames.append((t, f, boxes[t] * s))
        return clip, frames

todo = [c for c in ids_all if not (feats_dir / f"{c}.npz").exists()]
loader = torch.utils.data.DataLoader(Sampled(todo), batch_size=None, num_workers=8, prefetch_factor=2, collate_fn=lambda x: x)
for n, (clip, frames) in enumerate(loader):
    at, crops, arms = [], [], []
    for a in range(0, len(frames), 4):
        part = frames[a:a + 4]
        with torch.no_grad():
            out = seg([torch.from_numpy(np.ascontiguousarray(f[..., ::-1])).cuda().permute(2, 0, 1).float() / 255 for _, f, _ in part])
        for (t, f, bs), o in zip(part, out):
            H, W = f.shape[:2]                                       # outline() and crop() read the frame size from these
            masks = o["masks"][o["labels"] == 1, 0] > 0.5
            for r, b in enumerate(bs):
                at.append((t, r))
                crops.append(crop(f, b, 1.0))
                arms.append(outline(masks, b, 1.0))
    emb = np.c_[embed(crops), np.array(arms).reshape(len(crops), 9)].astype(np.float32)
    np.savez(feats_dir / f"{clip}.npz", at=np.array(at, int).reshape(-1, 2), emb=emb)
    if n % 100 == 0:
        print(n, "/", len(todo), flush=True)

released = ehle / "runs/vidihand2/vidihand2"
runs = {"fail open": "fenon_arm", "wearer only": "fenon_arm_strict"}
names = {"fail open": "Fenon layer (arm) on ViDiHand2", "wearer only": "Fenon layer (arm), strict"}
count = {r: dict(clips=0, vidihand2_hands=0, kept=0) for r in runs}
for r, d in runs.items():
    (ehle / "runs" / d).mkdir(exist_ok=True)
for clip in ids_all:
    boxes, _ = boxes_of(clip)
    ids = link(boxes)
    z = np.load(feats_dir / f"{clip}.npz")
    scores = {}
    if len(z["at"]):
        for (t, k), p in zip(z["at"], sig(with_bias(z["emb"]) @ weights)):
            scores.setdefault(ids[t][k], []).append(p)
    judged = [[(b, np.mean(scores[i]) > 0.5) for b, i in zip(bs, row) if i in scores] for bs, row in zip(boxes, ids)]
    for rule, d in runs.items():
        pred = json.loads((released / f"{clip}.json").read_text())
        for f in pred["left"]:
            mine = judged[f["frame"]] if f["frame"] < len(judged) else []
            kept = [h for _, h in gate([(np.array(h["box"], float), h) for h in f["hands"]], mine, rule)]
            count[rule]["vidihand2_hands"] += len(f["hands"])
            count[rule]["kept"] += len(kept)
            f["hands"] = kept
        count[rule]["clips"] += 1
        (ehle / "runs" / d / f"{clip}.json").write_text(json.dumps(pred))
for rule, d in runs.items():
    system = json.loads((released / "system.json").read_text())
    system.update(name=names[rule], context="video; owner from whole track")
    (ehle / "runs" / d / "system.json").write_text(json.dumps(system, indent=1))
(here / "results/ehle_arm_run.json").write_text(json.dumps(count, indent=1))
print(count)
