# ViDiHand2 finger points next to FAH-H reading inside ViDiHand2's own boxes. Clips drawn at random (seed 2) among
# clips where ViDiHand2 shows a hand in most of the first 90 frames. Every 2nd frame, so 3 s of video.
import json, random, subprocess, sys
from pathlib import Path
import cv2, numpy as np
import fah
R = (Path.home() / 'fenon/EHLE'); out = Path(sys.argv[1]); import os; FF = os.environ.get('FFMPEG', 'ffmpeg')
runs = R/'runs/vidihand2/vidihand2'
ids = sorted(p.stem for p in runs.glob('????????.json')); random.Random(2).shuffle(ids)
model = fah.load('fah-h', mode='image', device='cpu', mesh='none', tips=True)
CHAINS = [[0, *range(i, i + 4)] for i in range(1, 21, 4)]
def draw(img, hands):
    """Fine lines sized to the hand, so small hands stay readable."""
    for kp, right in hands:
        kp = np.asarray(kp); c = (0, 140, 255) if right else (255, 140, 0)
        size = float(max(np.ptp(kp[:, 0]), np.ptp(kp[:, 1]), 1))
        for ch in CHAINS:
            cv2.polylines(img, [kp[ch].astype(np.int32)], False, c, max(1, int(size / 90)), cv2.LINE_AA)
        for p in kp:
            cv2.circle(img, (int(p[0]), int(p[1])), max(1, int(size / 60)), (255, 255, 255), -1, cv2.LINE_AA)
    return img

def zooms(img, drawn, boxes):
    """A square close-up of each hand (same crop for both sides) in a strip under the picture."""
    strip = np.zeros((320, 640, 3), np.uint8)
    for i, box in enumerate(sorted(boxes, key=lambda b: b[0])[:2]):
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        half = int(max(box[2] - box[0], box[3] - box[1]) * 0.6) + 1
        pad = cv2.copyMakeBorder(drawn, half, half, half, half, cv2.BORDER_CONSTANT)
        x, y = int(x) + half, int(y) + half
        crop = pad[max(y - half, 0):y + half, max(x - half, 0):x + half]
        if crop.size:
            strip[:, i * 320:(i + 1) * 320] = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_CUBIC)
    return strip
done = 0
for cid in ids:
    if done == 3: break
    A = {f['frame']: f['hands'] for f in json.load(open(runs/f'{cid}.json'))['left']}
    if sum(bool(A.get(f)) for f in range(0, 90, 2)) < 40: continue
    calib = json.load(open(R/f'data/clips/{cid}/calib.json'))['left']
    K = np.array([[calib['fx'], 0, calib['cx']], [0, calib['fy'], calib['cy']], [0, 0, 1.0]])
    cap = cv2.VideoCapture(str(R/f'data/clips/{cid}/left.mp4')); tmp = out/'tmpf.mp4'; w = None
    saved = {}
    for f in range(90):
        ok, img = cap.read()
        if not ok: break
        if f % 2: continue
        hands = A.get(f, [])
        mine = [(np.array(h['kp2d']), h['side'] in ('right', 'R')) for h in hands]
        other = []
        if hands:
            res = model.method.est.process_image(img, boxes=np.array([h['box'] for h in hands], np.float32),
                                                 is_right=np.array([r for _, r in mine]), cam_int=K)
            other = [(o.get('keypoints_2d_mano', o['keypoints_2d']), r) for o, (_, r) in zip(res, mine)]
        saved[f] = dict(boxes=[h['box'] for h in hands], vidihand2=[np.asarray(k).tolist() for k, _ in mine], fah=[np.asarray(k).tolist() for k, _ in other])
        pair = []
        for hs, txt in ((mine, 'ViDiHand2'), (other, 'FAH-H close-up')):
            drawn = draw(img.copy(), hs)
            im = drawn
            im = cv2.resize(im, (640, int(round(640 * im.shape[0] / im.shape[1] / 2)) * 2))
            cv2.putText(im, txt, (12, 30), 0, 0.8, (0, 0, 0), 5); cv2.putText(im, txt, (12, 30), 0, 0.8, (255, 255, 255), 2)
            pair.append(np.vstack([im, zooms(img, drawn, [h['box'] for h in hands])]))
        frame = np.hstack(pair)
        w = w or cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), 10, (frame.shape[1], frame.shape[0]))
        w.write(frame)
    w.release(); done += 1
    (out / f'finger_{done}.json').write_text(json.dumps(dict(clip=cid, frames=saved)))
    subprocess.run([FF, '-y', '-loglevel', 'error', '-i', str(tmp), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '28', '-movflags', '+faststart', str(out/f'finger_{done}.mp4')], check=True)
    tmp.unlink(); print('done', done, cid, flush=True)
