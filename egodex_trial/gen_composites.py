"""Made-up coworker scenes from Gen-HumanEgo development clips (CC BY-SA 4.0, GenRobot): the arm and hand of one recording's
wearer, turned to reach in from the top or side and pasted into another recording. Checks the frozen arm owner rule on them,
frame by frame, and saves the features for training.

Run from the FAH checkout after gen_check.py: python gen_composites.py"""
import json
from pathlib import Path
here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"
head = (here / "ehle_arm.py").read_text().split("ehle = Path.home()")[0].replace("import json, os, sys\nfrom pathlib import Path\n", "")
exec(head.replace('here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"\n', ""))
from fah.detector import WiLoRHandDetector
det = WiLoRHandDetector(str(Path.home() / ".cache/fah/weights/shared/detector.pt"), device="cuda", fast=True, half=True)

data_dir = here / "data/humanego/datasets/gen_humanego_1h"
dev = json.loads((here / "results/gen_split.json").read_text())["dev"]
rng = np.random.default_rng(0)
boxes_gt = {n: np.load(here / f"data/gen_boxes/{n}.npy") for n in dev}
rec = lambda n: n.split("_camera")[0]
N, sheet_every = 3000, 250

def frame_of(name):
    """A random frame with at least one annotated wearer hand."""
    good = np.flatnonzero(~np.isnan(boxes_gt[name][:, :, 0]).all(1))
    t = int(rng.choice(good))
    cap = cv2.VideoCapture(str(data_dir / f"mp4/rgb_480p/{name}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
    return cap.read()[1], [b for b in boxes_gt[name][t] if not np.isnan(b[0])]

def cut_arm(img, hands):
    """The person mask covering one of the wearer's hands, and that hand's box."""
    masks = people(img, 1.0).cpu().numpy()
    for i in rng.permutation(len(hands)):
        x0, y0, x1, y1 = np.round(hands[i]).astype(int)
        for m in masks:
            if x1 > x0 and y1 > y0 and m[y0:y1, x0:x1].mean() > 0.3:
                n, lab = cv2.connectedComponents(m.astype(np.uint8))
                best = max(range(1, n), key=lambda c: (lab[y0:y1, x0:x1] == c).sum())
                return lab == best, hands[i]
    return None, None

def paste(back, back_hands, donor, mask, hand):
    h, w = back.shape[:2]
    in_hand = np.zeros_like(mask)
    x0, y0, x1, y1 = np.round(hand).astype(int)
    in_hand[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    centre = (float(x0 + x1) / 2, float(y0 + y1) / 2)
    for _ in range(30):
        M = cv2.getRotationMatrix2D(centre, float(rng.uniform(90, 270)), float(rng.uniform(0.6, 1.0)))
        target = rng.uniform((0.1 * w, 0.1 * h), (0.9 * w, 0.75 * h))
        if back_hands and rng.random() < 0.5:                                # half the time, right by a wearer hand
            b = back_hands[rng.integers(len(back_hands))]
            target = (b[:2] + b[2:]) / 2 + rng.uniform(-60, 60, 2)
        M[:, 2] += np.asarray(target) - centre
        m = cv2.warpAffine(mask.astype(np.uint8) * 255, M, (w, h)) > 127
        hm = cv2.warpAffine(in_hand.astype(np.uint8) * 255, M, (w, h)) > 127
        edge = m[0].any() or m[:, 0].any() or m[:, -1].any()                  # the arm must come from off screen
        if edge and hm.sum() > 0.6 * in_hand.sum() * M[0, :2] @ M[0, :2]:
            warped = cv2.warpAffine(donor, M, (w, h))
            alpha = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)[..., None]
            out = (warped * alpha + back * (1 - alpha)).astype(np.uint8)
            ys, xs = np.nonzero(hm)
            other = np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)
            mine = []                                                        # wearer hands still mostly visible
            for b in back_hands:
                a0, b0, a1, b1 = np.round(b).astype(int)
                if a1 > a0 and b1 > b0 and m[b0:b1, a0:a1].mean() < 0.5:
                    mine.append(b)
            return out, mine, other
    return None

out_dir = here / "data/gen_composites"
out_dir.mkdir(exist_ok=True)
emb_all, own_all, clip_all, sheet, tot, made = [], [], [], [], {True: [0, 0], False: [0, 0]}, 0
while made < N:
    a = dev[rng.integers(len(dev))]
    b = dev[rng.integers(len(dev))]
    if rec(a) == rec(b):
        continue
    back, back_hands = frame_of(a)
    donor, donor_hands = frame_of(b)
    mask, hand = cut_arm(donor, donor_hands)
    res = paste(back, back_hands, donor, mask, hand) if mask is not None else None
    if res is None:
        continue
    img, mine, other = res
    made += 1
    bs = det(img)[0].reshape(-1, 4)
    gt = [(g, True) for g in mine] + [(other, False)]
    if len(bs):
        cost = np.array([[iou(g, b_) for b_ in bs] for g, _ in gt])
        pairs = [(i, r) for i, r in zip(*linear_sum_assignment(-cost)) if cost[i, r] >= 0.3]
        if pairs:
            H, W = img.shape[:2]
            masks = people(img, 1.0)
            emb = np.c_[embed([crop(img, bs[r], 1.0) for _, r in pairs]), np.array([outline(masks, bs[r], 1.0) for _, r in pairs])]
            for (i, r), e, q in zip(pairs, emb, sig(with_bias(emb.astype(np.float32)) @ weights)):
                own = gt[i][1]
                tot[own][0] += bool(q > 0.5) != own
                tot[own][1] += 1
                emb_all.append(e.astype(np.float32)); own_all.append(own); clip_all.append(a)
    if made % sheet_every == 1:
        shown = img.copy()
        for g, own in gt:
            x0, y0, x1, y1 = g.astype(int)
            cv2.rectangle(shown, (x0, y0), (x1, y1), (60, 220, 60) if own else (40, 40, 230), 2)
        sheet.append(cv2.resize(shown, (384, 320)))
    if made % 500 == 0:
        print(made, tot, flush=True)
np.savez(out_dir / "features.npz", emb=np.stack(emb_all), own=np.array(own_all), clip=np.array(clip_all))
cv2.imwrite(str(out_dir / "sheet.jpg"), np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet) // 4 * 4, 4)]))
res = {"composites": made, **{k: dict(hands=v[1], error_pct=round(100 * v[0] / v[1], 1)) for k, v in (("wearer", tot[True]), ("coworker", tot[False]))}}
(here / "results/gen_composites.json").write_text(json.dumps(res, indent=1))
print(res)
