# Same pairwise question, but the memory is built only from boxes the labels confirm are the wearer's (diagnosis only).
import collections, json, sys
from pathlib import Path
import numpy as np
import look as L, follow as F
from ehle.data import load_clip, load_metadata
from ehle.predictions import load_clip_predictions
meta = load_metadata('data')
rows = [r for r in json.load(open(Path(__file__).resolve().parent / 'results/overlap.json'))['rows'] if r['outcome'] != 'kept']
c = collections.Counter()
for row in rows:
    cid = row['clip']; clip = load_clip('data', meta[cid]); boxes, feats = L.load_features(cid)
    vidi = (load_clip_predictions(F.DIR['vidihand2'], cid) or {}).get('left', {})
    memory = {True: None, False: None}                    # True: confirmed by labels
    for i, rs in enumerate(clip.refs['left']):
        f = clip.reviewed_frames[i]
        if f >= len(boxes) or not len(boxes[f]):
            continue
        own = [b for b, s in F.boxes('vidihand2', vidi, f) if s == row['side']]
        for r in rs:
            if r.role != 'W' or r.side != row['side'] or r.box is None:
                continue
            iou = [F.overlap(clip.scoring.box(list(b), clip_to_area=True) or [0, 0, 0, 0], r.box) for b in boxes[f]]
            right = int(np.argmax(iou))
            if iou[right] < 0.5 or feats[f][right] is None:
                continue
            wrong = max(range(len(boxes[f])), key=lambda k: F.overlap(own[0], boxes[f][k])) if own else None
            missed = own and F.overlap(clip.scoring.box(list(own[0]), clip_to_area=True) or [0, 0, 0, 0], r.box) < 0.5
            if missed and wrong != right and feats[f][wrong] is not None and memory[True] is not None:
                c['pairs'] += 1
                c['confirmed memory picks yours'] += bool(L.similarity(memory[True], feats[f][right], 0.5) > L.similarity(memory[True], feats[f][wrong], 0.5))
                c['boxes overlap heavily'] += F.overlap(boxes[f][right], boxes[f][wrong]) > 0.3
            alone = not any(k != right and L.touching(boxes[f][right], b) for k, b in enumerate(boxes[f]))
            if alone:
                v = feats[f][right]
                memory[True] = v if memory[True] is None else tuple(L.unit(0.9 * o + 0.1 * x) for o, x in zip(memory[True], v))
print(dict(c))
