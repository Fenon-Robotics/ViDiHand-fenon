"""EHLE half of the combined tracker: every released detector / tracker votes on hand hypotheses, a small network trained on the
69 development clips says which hypothesis is the wearer's left or right hand, and one box per side comes out.

Uses only the systems' outputs and the image size at inference. Labels are read by train() alone, and only for the clips given.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

E_DIR = Path.home() / 'fenon/EHLE'
sys.path.insert(0, str(E_DIR))
# name -> (lowest score kept, most boxes kept per frame)
SYSTEMS = dict(vidihand2=(.0, 2), hands23=(.05, 6), wilor_detector=(.02, 6), wilor=(.0, 6), hamer=(.1, 6), rtmw=(.1, 6),
               rtdetr_raw=(.12, 6), egohand=(.0, 2), hawor=(.0, 2), mint=(.1, 2), ace_ego_hand=(.1, 2), mediapipe_hands=(.0, 4))
NAMES = list(SYSTEMS)
TRACKERS = ('vidihand2', 'egohand', 'hawor', 'mint', 'ace_ego_hand')


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = (np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).clip(0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clip(0).prod(-1)
    return w / np.maximum(area(a)[:, None] + area(b)[None] - w, 1e-9)


def read(cid, size, extra=()):
    """{frame: [(system index, score, side 0/1/-1, box, kp or None)]}, boxes clipped to the image."""
    out = {}
    W, H = size
    for k, n in enumerate([*NAMES, *[e[0] for e in extra]]):
        lo, most = SYSTEMS.get(n, (0., 2))
        path = E_DIR / 'runs' / n / n / f'{cid}.json' if n in SYSTEMS else Path(extra[k - len(NAMES)][1]) / f'{cid}.json'
        if not path.exists():
            continue
        for f in json.loads(path.read_text()).get('left') or []:
            hs = []
            for h in f.get('hands') or []:
                if not h.get('box'):
                    continue
                s = h.get('score'); s = .8 if s is None else float(s)
                b = np.asarray(h['box'], float); b = np.r_[b[:2].clip(0), np.minimum(b[2:], [W, H])]
                if s < lo or (b[2:] - b[:2]).min() < 3:
                    continue
                side = {'l': 0, 'r': 1}.get(str(h.get('side') or '')[:1].lower(), -1)
                kp = h.get('kp2d'); kp = np.asarray(kp, float)[:, :2] if kp and len(kp) >= 21 else None
                hs.append((k, s, side, b, None if kp is None else kp[:21]))
            keep = []
            for h in sorted(hs, key=lambda h: -h[1]):            # near-duplicates within one system
                if len(keep) < most and all(iou(h[3], o[3])[0, 0] < .7 for o in keep):
                    keep.append(h)
            out.setdefault(int(f['frame']), []).extend(keep)
    return out


def cluster(hs, n_sys, prior):
    """Greedy grouping: strongest box first, at most one box per system in a group."""
    left = sorted(hs, key=lambda h: -(prior[h[0]] * (.3 + .7 * h[1])))
    groups = []
    while left:
        seed = left[0]
        got, mean = {seed[0]: seed}, seed[3]
        for _ in range(2):
            v = iou(mean, [h[3] for h in left])[0]
            got = {}
            for h, x in sorted(zip(left, v), key=lambda p: -p[1]):
                if x >= .45 and h[0] not in got:
                    got[h[0]] = h
            if not got:
                got = {seed[0]: seed}
            w = np.array([prior[h[0]] * (.3 + .7 * h[1]) for h in got.values()])
            mean = (w[:, None] * np.stack([h[3] for h in got.values()])).sum(0) / w.sum()
        ids = {id(h) for h in got.values()} | {id(seed)}
        got.setdefault(seed[0], seed)
        left = [h for h in left if id(h) not in ids]
        groups.append((got, mean))
    return groups


def rows(cid, size, frames, extra=()):
    """Candidate groups of a clip: dict of arrays, one row per group."""
    det = read(cid, size, extra); n_sys = len(NAMES) + len(extra)
    prior = np.array([{'vidihand2': 1.2, 'hands23': 1.2, 'hamer': 1., 'wilor_detector': 1., 'wilor': .8, 'rtmw': .8,
                       'rtdetr_raw': .5, 'egohand': .6, 'hawor': .6, 'mint': .5, 'ace_ego_hand': .3}.get(n, .7) for n in NAMES]
                     + [1.2] * len(extra))
    W, H = size; X, B, T, M, S, Q = [], [], [], [], [], []
    for t, fr in enumerate(frames):
        groups = cluster(det.get(fr, []), n_sys, prior)
        boxes = np.array([g[1] for g in groups]).reshape(-1, 4)
        for i, (got, mean) in enumerate(groups):
            s, side, mem = np.zeros(n_sys), np.zeros(n_sys), np.full((n_sys, 4), np.nan)
            for k, h in got.items():
                s[k], side[k], mem[k] = max(h[1], .05), (h[2] * 2 - 1 if h[2] >= 0 else 0), h[3]
            wh = mean[2:] - mean[:2]; c = (mean[2:] + mean[:2]) / 2
            other = np.delete(iou(mean, boxes)[0], i)
            sp = np.nanmean(np.abs(mem - mean) / np.tile(wh, 2)) if len(got) > 1 else .3
            X.append(np.r_[s, s > 0, side * (.3 + .7 * s), c / [W, H] * 2 - 1, (c / [W, H] * 2 - 1) ** 2, np.log(wh / [W, H]) + 2,
                           np.log(wh[0] / wh[1]), mean[0] < 3, mean[1] < 3, mean[2] > W - 3, mean[3] > H - 3, len(got) / 6, sp * 5,
                           other.max() if len(other) else 0, len(groups) / 6])
            j = np.full((n_sys, 21, 2), np.nan, np.float32)
            for k, h in got.items():
                if h[4] is not None:
                    j[k] = h[4]
            Q.append(j); B.append(mean); T.append(t); M.append(mem); S.append(s)
    f = lambda a, shape: np.array(a, np.float32).reshape(shape)
    return dict(x=f(X, (len(T), -1)) if T else np.zeros((0, 1), np.float32), box=f(B, (-1, 4)), t=np.array(T, int),
                mem=f(M, (-1, n_sys, 4)), s=f(S, (-1, n_sys)),
                kpm=f(Q, (-1, n_sys, 21, 2)))


STEPS = (-8, -4, -2, -1, 1, 2, 4, 8)


def context(r, p):
    """For each group and time step: the probabilities of the best-overlapping group there, times that overlap."""
    by = [np.flatnonzero(r['t'] == t) for t in range(r['t'].max() + 1)] if len(r['t']) else []
    out = np.zeros((len(r['t']), len(STEPS), p.shape[1] + 1), np.float32)
    for t, here in enumerate(by):
        for q, d in enumerate(STEPS):
            if not len(here) or not 0 <= t + d < len(by) or not len(by[t + d]):
                continue
            v = iou(r['box'][here], r['box'][by[t + d]]); j = v.argmax(1); m = v[np.arange(len(here)), j]
            out[here, q, 0] = m; out[here, q, 1:] = p[by[t + d][j]] * m[:, None]
    rank = np.zeros((len(r['t']), p.shape[1]), np.float32)        # is a stronger claimant for the same side in this frame?
    for here in by:
        for c in range(p.shape[1]):
            for i in here:
                o = here[here != i]
                rank[i, c] = p[o, c].max() if len(o) else 0
    clip = np.repeat(np.array([[np.mean([p[h, c].max() if len(h) else 0 for h in by]) for c in range(p.shape[1])]], np.float32), len(p), 0) \
        if len(p) else np.zeros((0, p.shape[1]), np.float32)
    return np.concatenate([out.reshape(len(p), len(STEPS) * (p.shape[1] + 1)), rank, clip], 1)


class Net(nn.Module):
    """Classes: nothing, wearer left, wearer right, someone else's hand."""
    def __init__(self, n, h=48):
        super().__init__()
        self.register_buffer('m', torch.zeros(n)); self.register_buffer('sd', torch.ones(n))
        self.f = nn.Sequential(nn.Linear(n, h), nn.SiLU(), nn.Dropout(.3), nn.Linear(h, h), nn.SiLU(), nn.Dropout(.3), nn.Linear(h, 4))

    def forward(self, x):
        return self.f(((x - self.m) / self.sd).clamp(-5, 5))


def fit(x, y, w, seed=0, epochs=14):
    torch.manual_seed(seed)
    x, y, w = torch.as_tensor(x), torch.as_tensor(y), torch.as_tensor(w, dtype=torch.float32)
    net = Net(x.shape[1]); net.m[:] = x.mean(0); net.sd[:] = x.std(0).clamp_min(.05)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.05); n = len(x)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (n // 512 + 1))
    for _ in range(epochs):
        for i in torch.randperm(n).split(512):
            loss = (nn.functional.cross_entropy(net(x[i]), y[i], reduction='none', label_smoothing=.03) * w[i]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def prob(nets, x):
    if not len(x):
        return np.zeros((0, 4), np.float32)
    return torch.stack([n(torch.as_tensor(x)).softmax(-1) for n in nets]).mean(0).numpy()


def labels(cid, meta, r):
    """Class of every group from the reference boxes, and the reference box it covers (training only)."""
    from ehle.data import load_clip
    clip = load_clip(str(E_DIR / 'data'), meta); sf = clip.scoring
    y, g, use = np.zeros(len(r['t']), int), np.full((len(r['t']), 4), np.nan, np.float32), np.ones(len(r['t']), bool)
    for t in range(len(clip.reviewed_frames)):
        here = np.flatnonzero(r['t'] == t); refs = clip.refs['left'][t]
        if not len(here) or not refs:
            continue
        mapped = [sf.box(list(map(float, b)), clip_to_area=True) or [0, 0, 0, 0] for b in r['box'][here]]
        v = iou(mapped, [q.box for q in refs])
        for i, row in zip(here, v):
            j = row.argmax()
            if row[j] >= .3 and refs[j].role in 'WO' and sf.sx == 1 and sf.sy == 1 and not sf.x0 and not sf.y0:
                g[i] = refs[j].box
            if row[j] < .5:
                use[i] = row[j] < .4                                # borderline: neither positive nor negative
                continue
            q = refs[j]
            if q.role == 'IGN':
                use[i] = False
            elif q.role in 'WO':
                y[i] = 3 if q.role == 'O' else 1 + (q.side == 'R')
    return y, g, use


def box_fit(R, G, S):
    """Per system: a constant edge shift (fractions of the box) and a weight = 1 / its mean squared edge error."""
    n = R.shape[1]; shift, weight = np.zeros((n, 4), np.float32), np.zeros(n, np.float32)
    for k in range(n):
        ok = np.isfinite(R[:, k, 0]) & np.isfinite(G[:, 0])
        if ok.sum() < 50:
            weight[k] = .1; continue
        wh = np.tile(R[ok, k, 2:] - R[ok, k, :2], 2)
        e = (G[ok] - R[ok, k]) / wh
        shift[k] = np.median(e, 0); weight[k] = 1 / (np.minimum(np.abs(e - shift[k]), .5) ** 2).mean()
    return shift, weight / weight.max()


def fuse_boxes(r, shift, weight, size):
    m = r['mem']; wh = np.tile(m[..., 2:] - m[..., :2], 2)
    b = m + shift[None] * wh; ok = np.isfinite(b[..., 0])
    w = np.where(ok, weight[None] * (.3 + .7 * r['s']), 0)[..., None]
    b = np.where(ok[..., None], b, 0)
    # weighted median per edge, softened by the mean
    order = np.argsort(np.where(ok[..., None], b, np.inf), 1); bs = np.take_along_axis(b, order, 1)
    ws = np.take_along_axis(np.broadcast_to(w, b.shape), order, 1); cum = ws.cumsum(1)
    k = (cum >= cum[:, -1:] / 2).argmax(1)
    med = np.take_along_axis(bs, k[:, None], 1)[:, 0]
    out = .5 * med + .5 * (b * w).sum(1) / np.maximum(w.sum(1), 1e-9)
    return np.concatenate([out[:, :2].clip(0), np.minimum(out[:, 2:], size)], 1)


class BoxNet(nn.Module):
    """Corrects the fused box: edge offsets as a fraction of its size, from every member's edges and the group's features."""
    def __init__(self, n, h=64):
        super().__init__()
        self.register_buffer('m', torch.zeros(n)); self.register_buffer('sd', torch.ones(n))
        self.f = nn.Sequential(nn.Linear(n, h), nn.SiLU(), nn.Dropout(.15), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 4))
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        return self.f(((x - self.m) / self.sd).clamp(-5, 5)) * .3


def box_inputs(r, b):
    """Members' and neighbouring frames' edges relative to the fused box b."""
    wh = np.maximum(np.tile(b[:, 2:] - b[:, :2], 2), 4)
    rel = np.nan_to_num((r['mem'] - b[:, None]) / wh[:, None]).clip(-1, 1).reshape(len(b), -1)
    near = np.zeros((len(b), 4, 4), np.float32)
    by = [np.flatnonzero(r['t'] == t) for t in range(r['t'].max() + 1)] if len(b) else []
    for t, here in enumerate(by):
        for q, d in enumerate((-2, -1, 1, 2)):
            if len(here) and 0 <= t + d < len(by) and len(by[t + d]):
                v = iou(b[here], b[by[t + d]]); j = v.argmax(1); ok = v[np.arange(len(here)), j] > .3
                near[here, q] = np.where(ok[:, None], (b[by[t + d][j]] - b[here]) / wh[here], 0)
    return np.concatenate([rel, near.reshape(len(b), -1), r['x']], 1).astype(np.float32)


def torch_iou(a, b):
    w = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(-1)
    return w / ((a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1) + (b[:, 2:] - b[:, :2]).prod(-1) - w).clamp_min(1e-6)


def fit_boxes(x, b, g, seed=0, epochs=16):
    torch.manual_seed(seed); x, b, g = (torch.as_tensor(np.asarray(a, np.float32)) for a in (x, b, g))
    net = BoxNet(x.shape[1]); net.m[:] = x.mean(0); net.sd[:] = x.std(0).clamp_min(.05); n = len(x)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.05); wh = (b[:, 2:] - b[:, :2]).repeat(1, 2).clamp_min(4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (n // 256 + 1))
    for _ in range(epochs):
        for i in torch.randperm(n).split(256):
            out = b[i] + net(x[i]) * wh[i]
            loss = (1 - torch_iou(out, g[i])).mean() + .3 * nn.functional.smooth_l1_loss((out - g[i]) / wh[i], torch.zeros(len(i), 4), beta=.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


@torch.no_grad()
def apply_boxes(nets, r, b, size):
    if not len(b):
        return b
    wh = np.maximum(np.tile(b[:, 2:] - b[:, :2], 2), 4)
    d = torch.stack([n(torch.as_tensor(box_inputs(r, b))) for n in nets]).mean(0).numpy()
    out = b + d * wh
    return np.concatenate([out[:, :2].clip(0), np.minimum(out[:, 2:], size)], 1)


def kp_box(kp, pad=.06):
    lo, hi = kp.min(-2), kp.max(-2); p = pad * (hi - lo)
    return np.concatenate([lo - p, hi + p], -1)


def with_reads(r, z, size):
    """Add what FAH-H saw in each group (ehle_read.py) to a clip's features, and its joint extents as two more box members."""
    n = len(r['t']); assert len(z['t']) == n and np.allclose(z['box'], r['box'], atol=.01)
    kp, xyz, q = z['kp'], z['xyz'], z['q']; seen = np.isfinite(kp[:, :, 0, 0])
    k0, x0 = np.nan_to_num(kp), np.nan_to_num(xyz); b = r['box']; wh = np.maximum(np.tile(b[:, 2:] - b[:, :2], 2), 4)[:, None]
    kb = np.concatenate([kp_box(k0)[..., :2].clip(0), np.minimum(kp_box(k0)[..., 2:], size)], -1)
    rel = ((kb - b[:, None]) / wh).clip(-1, 1)
    axis = x0[:, :, 9] - x0[:, :, 0]; axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True).clip(1e-4)
    wrist = k0[:, :, 0] / size * 2 - 1
    lg = np.log(q.clip(1e-3, .999) / (1 - q.clip(1e-3, .999))) / 3
    gap = np.linalg.norm(k0[:, 0] - k0[:, 1], axis=-1).mean(-1) / wh[:, 0, 0]
    f = np.concatenate([seen, lg.reshape(n, -1), lg[:, 1] - lg[:, 0], x0[:, :, 0].reshape(n, -1) * 2, axis.reshape(n, -1), wrist.reshape(n, -1),
                        rel.reshape(n, -1), gap[:, None].clip(0, 2)], 1) * np.any(seen, 1)[:, None]
    mem = np.where(seen[..., None], kb, np.nan).astype(np.float32)
    return dict(r, x=np.concatenate([r['x'], f.astype(np.float32)], 1), mem=np.concatenate([r['mem'], mem], 1),
                s=np.concatenate([r['s'], np.where(seen, q[..., 0], 0).astype(np.float32)], 1), kp=kp, seen=seen)


def points(r, i, side, box, weight, size_floor=8):
    """21 image points for group i as the given side: a weighted per-joint median over every reader of that hand."""
    ks, ws = [], []
    if r['seen'][i, side]:
        ks.append(r['kp'][i, side]); ws.append(weight[-1])
    for k in range(r['kpm'].shape[1]):
        if np.isfinite(r['kpm'][i, k]).all() and weight[k] > 0:
            ks.append(r['kpm'][i, k]); ws.append(weight[k])
    if not ks:
        return None
    ks, ws = np.stack(ks), np.array(ws)
    if len(ks) > 2:                                          # a reader far from the rest looked at something else
        d = np.linalg.norm(ks[:, None] - ks[None], axis=-1).mean(-1); far = np.array([np.average(np.delete(a, j), weights=np.delete(ws, j)) for j, a in enumerate(d)])
        ok = far < max(3 * np.median(far), .15 * max(box[2] - box[0], box[3] - box[1], size_floor)); ks, ws = (ks[ok], ws[ok]) if ok.any() else (ks, ws)
    o = np.argsort(ks, 0); v = np.take_along_axis(ks, o, 0); w = ws[o]; c = w.cumsum(0)
    k = (c >= c[-1:] / 2).argmax(0)
    med = np.take_along_axis(v, k[None], 0)[0]
    near = np.exp(-((ks - med) / (.06 * max(box[2] - box[0], box[3] - box[1], size_floor))) ** 2 / 2) * ws[:, None, None]
    return (ks * near).sum(0) / near.sum(0).clip(1e-9)


def mirror(r, size, n_sys):
    """The same clip seen in a mirror, before with_reads: used to double the training data and to average predictions."""
    W = size[0]; fl = lambda b: np.stack([W - b[..., 2], b[..., 1], W - b[..., 0], b[..., 3]], -1)
    x = r['x'].copy(); a = 2 * n_sys
    x[:, a:a + n_sys] *= -1                                      # side votes
    x[:, a + n_sys] *= -1                                        # horizontal centre
    e = a + n_sys + 7                                            # touching left / right border
    x[:, [e, e + 2]] = x[:, [e + 2, e]]
    k = r['kpm'].copy(); k[..., 0] = W - k[..., 0]
    return dict(r, x=x, box=fl(r['box']), mem=fl(r['mem']), kpm=k)


def mirror_reads(z, size):
    W = size[0]; kp, xyz = z['kp'][:, ::-1].copy(), z['xyz'][:, ::-1].copy(); kp[..., 0] = W - kp[..., 0]; xyz[..., 0] *= -1
    b = z['box']; return dict(kp=kp, xyz=xyz, q=z['q'][:, ::-1].copy(), t=z['t'], box=np.stack([W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]], -1))


def decode(r, p, b, frames, both=.8):
    """At most one left and one right wearer hand per frame: the pair with the highest summed probability."""
    out = []
    for t, fr in enumerate(frames):
        h = [int(i) for i in np.flatnonzero(r['t'] == t)]; best = (-1, None, None)
        v = iou(b[h], b[h]) if h else None
        for a in range(-1, len(h)):
            for c in range(-1, len(h)):
                if a >= 0 and c >= 0 and (a == c or v[a, c] > both):
                    continue
                s = (p[h[a], 1] if a >= 0 else 0) + (p[h[c], 2] if c >= 0 else 0)
                if s > best[0]:
                    best = (s, h[a] if a >= 0 else None, h[c] if c >= 0 else None)
        out.append(dict(frame=int(fr), hands=[dict(box=b[i].tolist(), score=float(p[i, 1 + s]), side=('left', 'right')[s], track_id='LR'[s], group=i)
                                              for s, i in enumerate(best[1:]) if i is not None]))
    return out


def smooth(left, lam=.5, rad=2, lam_kp=0.):
    """Half-way to a local straight-line fit of the same hand's neighbours; short holes are filled from both sides."""
    n = len(left); out = [dict(frame=f['frame'], hands=[dict(h) for h in f['hands']]) for f in left]; fr = np.array([f['frame'] for f in left], float)
    for side in ('left', 'right'):
        B, S, K = np.full((n, 4), np.nan), np.zeros(n), np.full((n, 42), np.nan)
        for t, f in enumerate(left):
            for h in f['hands']:
                if h['side'] == side:
                    B[t], S[t] = h['box'], h['score']
                    if h.get('kp2d') is not None:
                        K[t] = np.ravel(h['kp2d'])
        for t in range(n):
            j = np.array([k for k in range(max(0, t - rad), min(n, t + rad + 1)) if k != t and S[k] > .3 and abs(fr[k] - fr[t]) <= rad + 1], int)
            if len(j) < 2 or not (j < t).any() or not (j > t).any():
                continue
            w = S[j] * np.exp(-((fr[j] - fr[t]) / rad) ** 2 / 2); A = np.c_[np.ones(len(j)), fr[j] - fr[t]]; G = A.T * w
            inv = np.linalg.solve(G @ A + np.diag([0, .5]), G); est, ek = (inv @ B[j])[0], (inv @ K[j])[0]
            if iou(B[j], est).min() < .3:
                continue
            h = next((h for h in out[t]['hands'] if h['side'] == side), None)
            if S[t] > 0 and iou(B[t], est)[0, 0] > .4:
                h['box'] = ((1 - lam) * B[t] + lam * est).tolist()
                if np.isfinite(ek).all() and np.isfinite(K[t]).all() and np.abs(ek - K[t]).mean() < .1 * (est[2:] - est[:2]).max():
                    h['kp2d'] = ((1 - lam_kp) * K[t] + lam_kp * ek).reshape(21, 2).tolist()
            elif S[t] < .15 and S[j].mean() > .5:
                if h is None:
                    h = dict(side=side, track_id=side[0].upper()); out[t]['hands'].append(h)
                h.update(box=est.tolist(), score=float(max(S[t], .3 * S[j].mean())), kp2d=ek.reshape(21, 2).tolist() if np.isfinite(ek).all() else None)
    return out


KP_WEIGHT = dict(read=2., fah_run=1., hamer=1., wilor=1., rtmw=.6)


def finish(r, p, b, frames, names, **kw):
    left = decode(r, p, b, frames, kw.pop('both', .8)); w = np.array([KP_WEIGHT.get(n, 0.) for n in names])
    for f in left:
        for h in f['hands']:
            k = points(r, h.pop('group'), int(h['side'] == 'right'), h['box'], w); h['kp2d'] = None if k is None else k.tolist()
    return smooth(left, **kw)
