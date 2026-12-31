"""FenHands' released single model, run by us on the rebuilt clips, with their own inference code and weights.

Setup G = FenHands-original, H = FenHands-candidate. Run with FAH's Python from the EHLE checkout, with the FAH checkout and
hand-pose-evals on PYTHONPATH and MANO_DIR set.

python run_fenhands.py WORK HAND_POSE_EVALS_CHECKOUT
"""
import csv, json, sys, time
from pathlib import Path
sys.path.append(str(Path.cwd()))
import cv2
import numpy as np
import torch
import fah_hand                                        # hand-pose-evals
from fenhands_single.inference import infer, load
from ehle.data import load_clip, load_metadata

work, repo = Path(sys.argv[1]), Path(sys.argv[2])
encoder = fah_hand.build()
nets = {s: load(repo / f'docs/weights/FenHands-{n}.pt') for s, n in (('G', 'original'), ('H', 'candidate'))}


def read(path, n=None):
    cap, frames = cv2.VideoCapture(str(path)), []
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    while n is None or len(frames) < n:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    return frames, fps


for s, net in nets.items():
    for ref in sorted((work / 'sets').glob('*/*.npz')):
        out = work / f'preds/{s}' / ref.parent.name / ref.name
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with np.load(ref) as z:
            d = {k: z[k] for k in z.files}
        frames, _ = read(d['video'], len(d['frame_ids'])); t0 = time.time()
        assert len(frames) == len(d['frame_ids']), ref
        r = infer(encoder, net, frames, d['K'], float(d['fps']))
        valid = np.asarray(r['valid'], bool)
        np.savez_compressed(out.with_suffix('.tmp.npz'), xyz=np.where(valid[..., None, None], r['xyz'], 0.0), valid=valid,
                            score=r['score'], K=d['K'], size=d['size'], fps=d['fps'], frame_ids=d['frame_ids'])
        out.with_suffix('.tmp.npz').replace(out)
        print(s, ref.parent.name, ref.stem, len(frames), int(valid.sum()), round(time.time() - t0, 1), flush=True)

E_DIR = Path.cwd()
ids_file = work / 'ehle_ids.txt'
ids = ids_file.read_text().split() if ids_file.exists() else [r['clip'] for r in csv.DictReader(open(repo / 'docs/replay/results/overlaps.csv'))]
meta = load_metadata(str(E_DIR / 'data'))
release = next((E_DIR / 'runs/vidihand2').rglob('system.json')).parent
for s, net in nets.items():
    (work / f'ehle/{s}').mkdir(parents=True, exist_ok=True)
    system = json.loads((release / 'system.json').read_text()); system['name'] = f'fenhands-{s}'
    (work / f'ehle/{s}/system.json').write_text(json.dumps(system))
    for cid in ids:
        out = work / f'ehle/{s}/{cid}.json'
        if out.exists():
            continue
        clip = load_clip(str(E_DIR / 'data'), meta[cid])
        c = json.loads((E_DIR / 'data/clips' / cid / 'calib.json').read_text())['left']
        K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1.0]])
        frames, fps = read(E_DIR / 'data/clips' / cid / 'left.mp4')
        r = infer(encoder, net, frames, K, fps)
        rows = []
        for t in sorted(set(clip.reviewed_frames)):
            hands = [dict(box=np.asarray(r['wearer_box'][t, i], float).tolist(), score=float(r['wearer_score'][t, i]),
                          side=('left', 'right')[i], track_id='LR'[i], kp2d=np.asarray(r['wearer_xy'][t, i], float).tolist())
                     for i in range(2) if r['wearer_valid'][t, i]]
            rows.append(dict(frame=t, hands=hands))
        out.write_text(json.dumps(dict(clip_id=cid, left=rows)))
        print(s, 'EHLE', cid, flush=True)
