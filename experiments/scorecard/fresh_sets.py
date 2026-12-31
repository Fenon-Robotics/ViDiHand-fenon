"""A second, unseen set of clips with the same recipe as FenHands' test clips. Choices are made on the first set; the number
that counts is measured on this one. Seed 2027. Run from an empty work folder:

python fresh_sets.py HAND_POSE_EVALS_CHECKOUT FIRST_WORK EHLE_CHECKOUT {hot3d|egodex|giga|inter|ehle}
"""
import json, random, sys
from pathlib import Path
import numpy as np

REPO, FIRST, EHLE = (Path(a).resolve() for a in sys.argv[1:4]); WHAT = sys.argv[4]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(REPO), str(REPO / 'tools'), str(HERE.parents[1] / 'egodex_trial')]
sys.argv = [sys.argv[0], str(REPO), WHAT]
import prepare                                           # our builder of the first set
rng = random.Random(2027)
used = {d.name: {f.stem for f in d.glob('*.npz')} for d in (FIRST / 'sets').iterdir()}


def hot3d():
    """7 Aria clips (hard windows, their ranking) and 6 Quest clips (centre window) that are not in the first set."""
    import requests, hot3d_slices as h
    h.OUTPUT = Path('data/hot3d/HOT3D').resolve(); h.OUTPUT.mkdir(parents=True, exist_ok=True)
    picked = {}
    for device, n in (('aria', 7), ('quest', 6)):
        url, files = f'https://huggingface.co/api/datasets/bop-benchmark/hot3d/tree/main/train_{"quest3" if device == "quest" else device}', []
        while url:
            r = requests.get(url, timeout=60); r.raise_for_status()
            files += [int(x['path'].split('-')[-1][:-4]) for x in r.json() if x['path'].endswith('.tar')]
            url = r.links.get('next', {}).get('url')
        picked[device] = sorted(rng.sample(sorted(set(files) - set(h.CLIPS[device])), n))
    print(picked, flush=True)
    choices = h.choose([h.prepare('aria', c) for c in picked['aria']])
    for clip, choice in zip(picked['aria'], choices):
        h.prepare('aria', clip, choice)
    for clip in picked['quest']:
        h.prepare('quest', clip)
    prepare.collect('HOT3D', h.OUTPUT)


def egodex():
    """20 test recordings not in the first set: 10 first-81-frame, 6 first-41-frame, 4 most-wrist-movement windows."""
    import cv2
    from remotezip import RemoteZip
    raw = Path('data/egodex'); raw.mkdir(parents=True, exist_ok=True)
    taken = {n.split('_', 1)[1] for n in used['EgoDex']}
    with RemoteZip(prepare.EGO + 'test.zip', timeout=120) as z:
        tasks = {}
        for name in sorted(z.namelist()):
            if name.endswith('.mp4') and not name.split('/')[-1].startswith('.') and '__'.join(name.split('/')[-2:])[:-4] not in taken:
                tasks.setdefault(name.split('/')[-2], []).append(name[:-4])
        chosen = []
        for task in rng.sample(sorted(tasks), 20):
            source = rng.choice(tasks[task]); stem = '__'.join(source.split('/')[-2:]); chosen.append(stem)
            for ext in ('.hdf5', '.mp4'):
                f = raw / (stem + ext)
                if not f.exists():
                    tmp = f.with_suffix(ext + '.part'); tmp.write_bytes(z.read(source + ext)); tmp.replace(f)
    for i, stem in enumerate(chosen):
        m, video = prepare.egodex_meta(raw / f'{stem}.hdf5'), raw / f'{stem}.mp4'
        if i < 16:
            prepare.save('EgoDex', ('pilot_' if i < 10 else 'fresh_') + stem, video, m, 81 if i < 10 else 41)
            continue
        g, mask = m['xyz'], m['mask']
        delta = np.linalg.norm(np.diff(g[:, :, 0], axis=0), axis=-1)
        speed = np.where(mask[:-1] & mask[1:], np.clip(delta, 0, 0.10), 0).sum(1)
        n = min(41, len(g)); begin = int(np.argmax(np.convolve(speed, np.ones(n - 1), mode='valid'))); ids = np.arange(begin, begin + n)
        cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, begin)
        path = raw / f'motion_{stem}.mp4'
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (1920, 1080))
        for _ in ids:
            ok, im = cap.read(); assert ok
            out.write(im)
        cap.release(); out.release()
        prepare.save('EgoDex', 'motion_' + stem, path, dict(m, frame_ids=ids, xyz=g[ids], mask=mask[ids]), 41)


def giga():
    """15 studio subjects not in the first set, 20 middle frames each."""
    import giga_fit, extra_giga
    from fetch import get
    giga_fit.ROOT.mkdir(parents=True, exist_ok=True); extra_giga.ROOT.mkdir(parents=True, exist_ok=True)
    get(extra_giga.ROOT / 'index.gz', giga_fit.URL + 'multiview_rgb_vids/tar_index.csv.gz')
    pool = [row for split, row in extra_giga.splits() if split == 'extra']
    for row in rng.sample(pool, 15):
        giga_fit.prepare(('unseen', row))
        name = row['session']
        with np.load(f'runs/giga_fit/input/unseen/External/{name}.ref.npz') as z:
            d = dict(z); d['xyz'] = d.pop('gt')
        prepare.save('GigaHands', 'studio_' + name, giga_fit.ROOT / f'video/External/{name}.mp4', d, 20)


def inter():
    """120 views from 12 archive parts the first set did not use."""
    import shutil, interhand_views as iv
    iv.CACHE, iv.DEST = Path('data/inter').resolve(), Path('runs/inter').resolve()
    iv.CACHE.mkdir(parents=True, exist_ok=True)
    for f in (FIRST / 'data/inter').glob('1*'):
        shutil.copy(f, iv.CACHE / f.name)                # annotation files, checked by hash in their code
    good, selections = [], []
    for part in 'ae ag ai aj ak an ba bb bd bf bg bi bk bl bm ay ax ap aq ar'.split():
        try:
            selections.append(iv.scan(part)); good.append(part)
        except Exception as e:                           # no test images in this part
            print(part, 'skipped', type(e).__name__, flush=True)
        for f in iv.CACHE.glob(f'{part}.*'):
            if part not in good:
                f.unlink()
        if len(good) == 12:
            break
    assert len(good) == 12
    iv.PARTS = good
    iv.prepare(selections)
    prepare.collect('InterHand2.6M', iv.DEST / 'videos/InterHand2.6M')


def ehle():
    """69 other clips with the same mix of conditions, from sessions outside the first 69 where possible."""
    import csv
    sys.path.insert(0, str(EHLE))
    from ehle.conditions import clip_groups
    from ehle.data import load_metadata
    meta = load_metadata(str(EHLE / 'data'))
    tags = {c: set() for c in meta}
    for g, ids in clip_groups(meta).items():
        for c in ids:
            tags[c].add(g)
    first = [r['clip'] for r in csv.DictReader(open(REPO / 'docs/replay/results/overlaps.csv'))]
    sessions, chosen = {meta[c]['session'] for c in first}, []
    for c in first:
        free = sorted(k for k in meta if k not in first and k not in chosen)
        same = [k for k in free if tags[k] == tags[c]] or sorted(free, key=lambda k: len(tags[k] ^ tags[c]))[:20]
        chosen.append(rng.choice([k for k in same if meta[k]['session'] not in sessions] or same))
    Path('ehle_ids.txt').write_text('\n'.join(chosen))
    print(len(chosen), 'clips,', sum(tags[a] == tags[b] for a, b in zip(first, chosen)), 'with identical conditions')


dict(hot3d=hot3d, egodex=egodex, giga=giga, inter=inter, ehle=ehle)[WHAT]()
