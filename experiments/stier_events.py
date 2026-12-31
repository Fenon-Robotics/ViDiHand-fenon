"""STIER's published wearer-hand picker (run unchanged, see stier_run.py) on the coworker overlaps. Never tuned on EHLE.

Run from the EHLE checkout:
  python stier_events.py prepare DIR            frames and candidate boxes (ViDiHand2's, a hand detector's, six other trackers')
  python stier_events.py score DIR OUT.json     follow picks across unjudged frames (STEP>1) and score like follow.py
Labels only choose which clips are overlaps and score the answers. Offline; the detector is non-commercial."""
import collections, json, sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import follow as F
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from ehle.predictions import load_clip_predictions, load_system

DATA = Path(__file__).resolve().parents[1] / 'egodex_trial/data'
STEP = int(__import__('os').environ.get('STEP', 1))
# Other released trackers whose boxes are also offered to the picker: without them a perfect picker could keep only 62 of 86.
EXTRA = {n: str(next(Path('runs', n).rglob('system.json')).parent) for n in ('hamer', 'wilor', 'rtmw', 'hands23', 'mint', 'hawor')}
THRESHOLD = {n: load_system(d)['score_threshold'] for n, d in EXTRA.items()}

def events(clip, fps):
    """The same overlap events as follow.py."""
    fr, tracks, others = clip.reviewed_frames, {}, []
    for i, rs in enumerate(clip.refs['left']):
        others.append([r for r in rs if r.role == 'O' and r.box is not None])
        for r in rs:
            if r.role == 'W' and r.box is not None:
                tracks.setdefault((r.track, r.side), {})[i] = r
    out = []
    for (_, side), seen in tracks.items():
        hit = sorted(i for i, r in seen.items() if any(F.covered(r.box, o.box) >= F.COVER for o in others[i]))
        groups = []
        for i in hit:
            groups.append([i, i]) if not groups or i > groups[-1][1] + 1 else groups[-1].__setitem__(1, i)
        for a, b in groups:
            last = fr[b] + F.AFTER_S * fps
            if any(i > b and fr[i] <= last for i in seen):
                out.append((side, seen, b, [i for i in seen if i >= a and fr[i] <= last]))
    return out

def candidates(vidi, dets, f, width, height):
    preds, boxes = dets[1], []
    others = [np.array(h['box'], float) for n, p in preds.items() for h in p.get(f, [])
              if THRESHOLD[n] is None or h['score'] is None or h['score'] >= THRESHOLD[n]]
    for b in [b for b, _ in F.boxes('vidihand2', vidi, f)] + list(dets[0][f] if f < len(dets[0]) else []) + others:
        if all(F.overlap(b, o) < 0.7 for o in boxes):
            boxes.append(b)
    boxes = [np.clip(b, 0, [width, height, width, height]) for b in boxes]
    return sorted((b for b in boxes if b[2] - b[0] > 1 and b[3] - b[1] > 1), key=lambda b: b[0] + b[2])

def load(cid, meta):
    clip = load_clip('data', meta)
    vidi = (load_clip_predictions(F.DIR['vidihand2'], cid) or {}).get('left', {})
    z = np.load(DATA / f'ehle_detections/{cid}.npz')
    preds = {n: (load_clip_predictions(d, cid) or {}).get('left', {}) for n, d in EXTRA.items()}
    return clip, vidi, (np.split(z['boxes'].astype(float), np.cumsum(z['count'])[:-1]), preds)

def prepare(meta, out):
    (out / 'frames').mkdir(parents=True, exist_ok=True)
    requests = []
    for cid, m in meta.items():
        clip = load_clip('data', m)
        found = events(clip, m['fps'])
        if not found:
            continue
        clip, vidi, dets = load(cid, m)
        wanted = sorted({clip.reviewed_frames[i] for _, _, _, window in found for i in window[::STEP]})
        cap = cv2.VideoCapture(f'data/clips/{cid}/left.mp4')
        for f in wanted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            assert ok, (cid, f)
            boxes = candidates(vidi, dets, f, img.shape[1], img.shape[0])
            if not boxes:
                continue
            path = out / 'frames' / f'{cid}_{f}.png'
            cv2.imwrite(str(path), img)
            requests.append(dict(clip=cid, frame=f, image_path=str(path),
                                 candidates=[dict(id=f'H{k + 1}', box_xyxy=b.tolist()) for k, b in enumerate(boxes)]))
    (out / 'requests.json').write_text(json.dumps(requests))
    print(len(requests), 'frames to judge')

def outputs(window, frames, vidi, dets, picks, size):
    """Per frame: {side: box}. ViDiHand2's, except where a pick has been followed here. Never removes a side."""
    state, out, followed = {}, {}, {}
    for i in window:
        f = frames[i]
        chosen = {}
        for b, side in F.boxes('vidihand2', vidi, f):
            chosen.setdefault(side, b)
        cands = candidates(vidi, dets, f, *size)
        if picks is not None:
            if f in picks:
                state = dict(picks[f])
            else:
                for side, last in list(state.items()):
                    best = max(cands, key=lambda b: F.overlap(last, b), default=None)
                    if best is None or F.overlap(last, best) < 0.3:
                        del state[side]
                    else:
                        state[side] = best
            for side, box in state.items():
                chosen[side] = box
        out[i] = chosen
    return out

def score(meta, out_dir, out_file):
    requests = {(r['clip'], r['frame']): r for r in json.loads((out_dir / 'requests.json').read_text())}
    answers = {}
    for line in (out_dir / 'answers.jsonl').read_text().splitlines():
        a = json.loads(line)
        answers[a['clip'], a['frame']] = a
    picks = collections.defaultdict(dict)
    for key, a in answers.items():
        boxes = {c['id']: np.array(c['box_xyxy']) for c in requests[key]['candidates']}
        picks[key[0]][key[1]] = {s: boxes[a['selection'][n]] for s, n in (('L', 'left'), ('R', 'right'))
                                 if a['selection'] and a['selection'][n]}
    total = {k: collections.Counter() for k in ('vidihand2', 'stier')}
    frames_right, sessions = collections.Counter(), collections.defaultdict(lambda: collections.Counter())
    for cid in sorted({k[0] for k in requests}):
        need = {f for c, f in requests if c == cid}
        if need - set(picks[cid]):
            continue                                        # only clips judged completely
        clip, vidi, dets = load(cid, meta[cid])
        cap = cv2.VideoCapture(f'data/clips/{cid}/left.mp4')
        size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        refs, fr = clip.refs['left'], clip.reviewed_frames
        for side, seen, b, window in events(clip, meta[cid]['fps']):
            for name, p in (('vidihand2', None), ('stier', picks[cid])):
                out = outputs(window, fr, vidi, dets, p, size)
                match, targets_at = {}, {}
                for i in window:
                    hs = [(clip.scoring.box(list(box), clip_to_area=True), s) for s, box in out[i].items()]
                    hs = [x for x in hs if x[0] is not None]
                    targets = [r for r in refs[i] if r.role in 'WO' and r.box is not None]
                    iou = iou_matrix([bx for bx, _ in hs], [r.box for r in targets])
                    m = {}
                    if iou.size:
                        x, y = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
                        m = {id(targets[q]): hs[pp][1] for pp, q in zip(x, y) if iou[pp, q] >= 0.5}
                    match[i], targets_at[i] = m, targets
                found = {i: id(seen[i]) in match[i] for i in window}
                taken = any(not found[i] and any(match[i].get(id(o)) == side for o in targets_at[i] if o.role == 'O') for i in window)
                after = [i for i in window if i > b]
                result = 'taken' if taken else 'kept' if np.mean([found[i] and match[i][id(seen[i])] == side for i in after]) >= 0.5 else 'lost'
                total[name][result] += 1
                sessions[meta[cid]['session']][name] += result == 'kept'
            for i in window[::STEP]:                         # single-frame accuracy on judged frames
                f = fr[i]
                if (cid, f) not in requests:
                    continue
                on_wearer = lambda box: box is not None and F.overlap(clip.scoring.box(list(box), clip_to_area=True) or [0, 0, 0, 0], seen[i].box) >= 0.5
                if not any(on_wearer(np.array(c['box_xyxy'])) for c in requests[cid, f]['candidates']):
                    continue
                own = next((bx for bx, s in F.boxes('vidihand2', vidi, f) if s == side), None)
                group = 'vidihand2_right' if on_wearer(own) else 'vidihand2_wrong'
                frames_right[group] += 1
                frames_right[group + ' picker_right'] += bool(on_wearer(picks[cid][f].get(side)))
    rep = dict(events={k: dict(v) for k, v in total.items()}, n_events=sum(total['vidihand2'].values()),
               sessions=len(sessions), judged_frames=dict(frames_right),
               answered=len(answers), requested=len(requests),
               invalid=sum(a['selection'] is None for a in answers.values()))
    Path(out_file).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))

if __name__ == '__main__':
    meta = load_metadata('data')
    if sys.argv[1] == 'prepare':
        prepare(meta, Path(sys.argv[2]))
    else:
        score(meta, Path(sys.argv[2]), sys.argv[3])
