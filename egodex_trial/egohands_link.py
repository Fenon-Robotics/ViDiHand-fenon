"""The box linker of egohands_track.py (same settings), importable without FAH."""
from scipy.optimize import linear_sum_assignment
import numpy as np

LINK_IOU, MAX_GAP = 0.3, 15

def iou(a, b):
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h + 1e-9)

def link(boxes):
    """Track id for every detection."""
    live, ids, new = {}, [], 0                                        # id -> (last box, last frame)
    for t, bs in enumerate(boxes):
        live = {i: x for i, x in live.items() if t - x[1] <= MAX_GAP + 1}
        keys = list(live)
        row = [-1] * len(bs)
        if keys and len(bs):
            s = np.array([[iou(b, live[i][0]) for i in keys] for b in bs])
            for r, k in zip(*linear_sum_assignment(-s)):
                if s[r, k] >= LINK_IOU:
                    row[r] = keys[k]
        for r, b in enumerate(bs):
            if row[r] < 0:
                row[r], new = new, new + 1
            live[row[r]] = (b, t)
        ids.append(row)
    return ids
