# Before/after clips for the evidence filter. Win: removed boxes on no labelled hand. Fail: removed boxes on a wearer's hand.
# Clips are drawn at random (seed 0) within each group.
import json, random, subprocess, sys
from pathlib import Path
import cv2, imageio_ffmpeg, numpy as np
FF = imageio_ffmpeg.get_ffmpeg_exe()
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
R = (Path.home() / 'fenon/EHLE'); out = Path(sys.argv[1]); meta = load_metadata(str(R/'data'))
a, b = R/'runs/vidihand2/vidihand2', R/'runs/fenon_evidence'
ids = sorted(meta); random.Random(0).shuffle(ids)
want = dict(win=2, fail=2); found = []
for cid in ids:
    if not any(want.values()): break
    A = {f['frame']: f['hands'] for f in json.load(open(a/f'{cid}.json'))['left']}
    B = {f['frame']: f['hands'] for f in json.load(open(b/f'{cid}.json'))['left']}
    if sum(len(A[f]) - len(B[f]) for f in A) < 8: continue
    clip = load_clip(str(R/'data'), meta[cid]); hits = dict(win=[], fail=[])
    for i, refs in enumerate(clip.refs['left']):
        f = clip.reviewed_frames[i]
        for h in A.get(f, []):
            if h in B.get(f, []): continue
            box = clip.scoring.box(h['box'], clip_to_area=True)
            if box is None: continue
            iou = iou_matrix([box], [r.box for r in refs])[0] if refs else np.zeros(0)
            if not iou.size or iou.max() < 0.1: hits['win'].append(f)
            elif iou.max() >= 0.5 and refs[int(iou.argmax())].role == 'W': hits['fail'].append(f)
    for kind in ('fail', 'win'):
        if want[kind] and len(hits[kind]) >= 3 and not (kind == 'win' and hits['fail']):
            want[kind] -= 1; found.append((kind, 2 - want[kind], cid, hits[kind][0], A, B)); break

def draw(img, hands, removed=()):
    for h in hands:
        c = (255, 140, 0) if h['side'] in ('left', 'L') else (0, 140, 255)
        x0, y0, x1, y1 = map(int, h['box']); gone = h in removed
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255) if gone else c, 6 if gone else 4)
        if gone: cv2.line(img, (x0, y0), (x1, y1), (0, 0, 255), 4)
    return img

for kind, n, cid, first, A, B in found:
    cap = cv2.VideoCapture(str(R/f'data/clips/{cid}/left.mp4'))
    start = max(0, first - 45); cap.set(cv2.CAP_PROP_POS_FRAMES, start); tmp = out/'tmp.mp4'; w = None
    for f in range(start, start + 120):
        ok, img = cap.read()
        if not ok: break
        hands = A.get(f, []); gone = [h for h in hands if h not in B.get(f, [])]
        pair = []
        for im, txt in ((draw(img.copy(), hands, gone), 'ViDiHand2'), (draw(img.copy(), B.get(f, [])), 'with filter')):
            im = cv2.resize(im, (640, int(round(640 * im.shape[0] / im.shape[1] / 2)) * 2))
            cv2.putText(im, txt, (12, 30), 0, 0.8, (0, 0, 0), 5); cv2.putText(im, txt, (12, 30), 0, 0.8, (255, 255, 255), 2)
            pair.append(im)
        frame = np.hstack(pair)
        w = w or cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), 15, (frame.shape[1], frame.shape[0]))
        w.write(frame)
    w.release()
    subprocess.run([FF, '-y', '-loglevel', 'error', '-i', str(tmp), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '28', '-movflags', '+faststart', str(out/f'filter_{kind}_{n}.mp4')], check=True)
    tmp.unlink(); print(kind, n, cid, first, flush=True)
