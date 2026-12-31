"""Setup V: released ViDiHand2 on every rebuilt clip. Same call as hand-pose-evals/extract.py. Run from the ViDiHand-fenon root.

python experiments/scorecard/run_v.py WORK
"""
import sys, time
from pathlib import Path
import cv2
import numpy as np
from utils.io import model_size, resize
from vidihand_v2.inference import load_model

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]   # wrist, then thumb to little
work = Path(sys.argv[1]); model = None
for ref in sorted((work / 'sets').glob('*/*.npz')):
    out = work / 'preds/V' / ref.parent.name / ref.name
    if out.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    with np.load(ref) as z:
        d = {k: z[k] for k in z.files}
    cap = cv2.VideoCapture(str(d['video'])); frames = []
    for _ in range(len(d['frame_ids'])):
        ok, im = cap.read(); assert ok, ref
        frames.append(im[:, :, ::-1])
    cap.release(); frames = np.stack(frames)
    assert frames.shape[2::-1][0] == d['size'][0] and frames.shape[1] == d['size'][1], ref
    model = model or load_model(); t = time.time()
    small, k = resize(frames, d['K'], model_size(*d['size']))
    raw = model.predict(small, k, float(d['fps']), 'autoregressive')
    xyz, score = raw['joints3d'][:, :, ORDER], raw['presence']
    valid = np.isfinite(xyz).all((2, 3)) & (xyz[..., 2] > 0).all(2) & (score > 0.05)
    np.savez_compressed(out.with_suffix('.tmp.npz'), xyz=np.where(valid[..., None, None], xyz, 0.0), valid=valid, score=score,
                        K=d['K'], size=d['size'], fps=d['fps'], frame_ids=d['frame_ids'])
    out.with_suffix('.tmp.npz').replace(out)
    print(ref.parent.name, ref.stem, len(frames), int(valid.sum()), round(time.time() - t, 1), flush=True)
