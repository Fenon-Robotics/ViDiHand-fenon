"""Rebuild FenHands' HART-21 test clips from public data with their own selection code (random seeds included).

Run from an empty work folder:  python prepare.py HAND_POSE_EVALS_CHECKOUT {egodex|giga|hot3d|inter}
Output: sets/<dataset>/<clip>.npz (K, size, fps, frame_ids, xyz, mask, video path, number of frames).
For HOT3D and InterHand2.6M run their tools/hot3d_slices.py and tools/interhand_views.py first (unchanged); this collects
what they write.
"""
import json, random, sys
from pathlib import Path
import numpy as np

REPO = Path(sys.argv[1]).resolve(); WHAT = sys.argv[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO), str(HERE.parents[1] / 'egodex_trial')]
OUT = Path('sets').resolve()
HOT = 'https://huggingface.co/datasets/WANG-XIXI/EgoHandBench/resolve/main/datasets/hot3d/'
EGO = 'https://ml-site.cdn-apple.com/datasets/egodex/'


def save(dataset, name, video, meta, frames):
    (OUT / dataset).mkdir(parents=True, exist_ok=True)
    n = min(frames, len(meta['frame_ids']), len(meta['xyz']))
    np.savez_compressed(OUT / dataset / f'{name}.npz', K=meta['K'], size=meta['size'], fps=meta['fps'],
                        frame_ids=meta['frame_ids'][:n], xyz=meta['xyz'][:n], mask=meta['mask'][:n], video=str(Path(video).resolve()))
    print(dataset, name, n, int(meta['mask'][:n].sum()), flush=True)


def egodex_meta(h5):
    import egodex, inputs
    g, k = egodex.load(h5)
    return dict(K=k, size=(1920, 1080), fps=30.0, frame_ids=np.arange(len(g)), xyz=g[:, :, inputs.ORDER], mask=egodex.in_view(g, k, 1920, 1080))


def egodex_sets():
    """10 pilot test clips (seed 0), 6 'fresh' (seed 927), 4 'motion' (seed 9564)."""
    import cv2
    from remotezip import RemoteZip
    from fetch import get
    import inputs
    raw = Path('data/egodex'); raw.mkdir(parents=True, exist_ok=True)
    local = HERE.parents[1] / 'egodex_trial/data'
    listed = json.loads((local / 'clips.json').read_text())['clips']
    pilot = ['__'.join(c.split('/')[-2:]) for c in listed]
    for stem in pilot:
        save('EgoDex', 'pilot_' + stem, local / f'{stem}.mp4', egodex_meta(local / f'{stem}.hdf5'), 81)

    def names(url):
        with RemoteZip(url, timeout=120) as z:
            return z, sorted(x for x in z.namelist() if x.endswith('.mp4') and not x.split('/')[-1].startswith('.'))

    def member(z, source):
        stem = '__'.join(source.split('/')[-2:])
        for ext in ('.hdf5', '.mp4'):
            f = raw / (stem + ext)
            if not f.exists():
                tmp = f.with_suffix(ext + '.part'); tmp.write_bytes(z.read(source + ext)); tmp.replace(f)
        return stem

    with RemoteZip(EGO + 'part1.zip', timeout=120) as z:            # their 20 training clips: names only, to exclude the tasks
        files = sorted(x for x in z.namelist() if x.endswith('.mp4') and not x.split('/')[-1].startswith('.'))
        train = ['__'.join(f.split('/')[-2:])[:-4] for f in random.Random(513).sample(files, 20)]
    get(Path('data/hot_split.json'), HOT + 'manifests/split.json')
    pools = json.loads(Path('data/hot_split.json').read_text())
    people = {x[:5] for x in pools['test']}
    hot_train = [x for x in pools['train'] if x[:5] not in people]
    hot_pilot = [next(x for x in hot_train if x.startswith(p)) for p in sorted({x[:5] for x in hot_train})]
    hot_pilot += [next(x for x in pools['test'] if x.startswith(p)) for p in sorted(people)]
    old = set(pilot) | set(train)

    with RemoteZip(EGO + 'test.zip', timeout=120) as z:
        all_names = sorted(z.namelist())
        rng = random.Random(927)
        tasks = {}
        used = {s.split('__')[0] for s in old}
        for name in all_names:
            if name.endswith('.mp4') and name.split('/')[-2] not in used:
                tasks.setdefault(name.split('/')[-2], []).append(name[:-4])
        fresh = [member(z, rng.choice(tasks[t])) for t in rng.sample(sorted(tasks), 6)]
        for stem in fresh:
            save('EgoDex', 'fresh_' + stem, raw / f'{stem}.mp4', egodex_meta(raw / f'{stem}.hdf5'), 41)
        hot_old = {x.split('_seg_')[0] for x in hot_pilot}          # fresh.py also draws 4 HOT3D recordings
        pool = sorted({x.split('_seg_')[0] for x in pools['test']} - hot_old)
        hot_fresh = [next(x for x in pools['test'] if x.startswith(r + '_seg_')) for r in rng.sample(pool, min(4, len(pool)))]

        seen = set(hot_pilot) | set(hot_fresh) | old | set(fresh)
        candidates = {}
        for stem in sorted(set(pools['test']) - seen):
            candidates[stem.split('_seg_')[0]] = stem
        rng = random.Random(9564)
        rng.sample(list(candidates.values()), 3)                     # motion_check.py draws 3 HOT3D clips first
        used = {s.split('__')[0] for s in seen}
        choices = {}
        for name in all_names:
            if name.endswith('.mp4') and name.split('/')[-2] not in used:
                choices.setdefault(name.split('/')[-2], []).append(name[:-4])
        motion = [member(z, rng.choice(choices[k])) for k in rng.sample(sorted(choices), 4)]
    for stem in motion:                                             # 41-frame window with the most in-view wrist movement
        m = egodex_meta(raw / f'{stem}.hdf5')
        g, mask = m['xyz'], m['mask']
        delta = np.linalg.norm(np.diff(g[:, :, 0], axis=0), axis=-1)
        speed = np.where(mask[:-1] & mask[1:], np.clip(delta, 0, 0.10), 0).sum(1)
        n = min(41, len(g))
        begin = int(np.argmax(np.convolve(speed, np.ones(n - 1), mode='valid')))
        ids = np.arange(begin, begin + n)
        cap = cv2.VideoCapture(str(raw / f'{stem}.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES, begin)
        path = raw / f'motion_{stem}.mp4'
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (1920, 1080))
        for _ in ids:
            ok, im = cap.read(); assert ok
            out.write(im)
        cap.release(); out.release()
        save('EgoDex', 'motion_' + stem, path, dict(m, frame_ids=ids, xyz=g[ids], mask=mask[ids]), 41)


def giga_sets():
    """5 demo sequences (first 81 frames) and their 10 held-out studio subjects (20 frames each)."""
    Path('runs').mkdir(exist_ok=True)
    import external, giga_fit, extra_giga
    external.giga()
    for f in sorted(Path('data/external/GigaHands').glob('*.npz')):
        with np.load(f) as z:
            save('GigaHands', 'pilot_' + f.stem, f.with_suffix('.mp4'), dict(z), 81)
    extra_giga.ROOT.mkdir(parents=True, exist_ok=True); giga_fit.ROOT.mkdir(parents=True, exist_ok=True)
    from fetch import get
    get(extra_giga.ROOT / 'index.gz', giga_fit.URL + 'multiview_rgb_vids/tar_index.csv.gz')
    for split, row in extra_giga.splits():
        if split != 'unseen':
            continue
        giga_fit.prepare((split, row))
        name = row['session']
        with np.load(f'runs/giga_fit/input/unseen/External/{name}.ref.npz') as z:
            d = dict(z); d['xyz'] = d.pop('gt')
        save('GigaHands', 'studio_' + name, giga_fit.ROOT / f'video/External/{name}.mp4', d, 20)


def collect(dataset, folder):
    for f in sorted(Path(folder).glob('*.npz')):
        with np.load(f) as z:
            save(dataset, f.stem, f.with_suffix('.mp4'), dict(z), len(z['frame_ids']))


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    if WHAT == 'egodex':
        egodex_sets()
    elif WHAT == 'giga':
        giga_sets()
    elif WHAT == 'hot3d':
        collect('HOT3D', 'data/extra_slices/hot/HOT3D')
    elif WHAT == 'inter':
        collect('InterHand2.6M', 'runs/extra_slices/inter/videos/InterHand2.6M')
