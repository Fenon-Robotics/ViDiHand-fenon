import sys, numpy as np, cv2
from pathlib import Path
from egodex import load, project
D = Path(__file__).resolve().parent
from utils.io import load_video
tiles = []
for spec in sys.argv[2:]:
    name, side, frac = spec.split(":"); side = int(side)
    v = load_video(f"{D}/data/{name}.mp4"); J, K = load(f"{D}/data/{name}.hdf5")
    P = np.load(f"{D}/results/{name}.npz")["joints3d"]
    i = int(len(v) * float(frac)); g = project(J[i, side], K); p = project(P[i, side], K)
    c = np.r_[g, p].mean(0).astype(int); r = 220
    row = []
    for pts, col in ((None, None), (g, (0, 255, 0)), (p, (255, 0, 255))):
        img = v[i].copy()
        if pts is not None:
            for a, chain in enumerate(((13,14,15,16), (1,2,3,17), (4,5,6,18), (10,11,12,19), (7,8,9,20))):
                q = [pts[0]] + [pts[k] for k in chain]
                cv2.polylines(img, [np.array(q, int)], False, col, 2)
        img = cv2.copyMakeBorder(img, r, r, r, r, 0)
        row.append(img[c[1]:c[1]+2*r, c[0]:c[0]+2*r])
    tiles.append(np.hstack(row))
    print(name, "wrist depth: reference %.3f m, predicted %.3f m" % (J[i, side, 0, 2], P[i, side, 0, 2]))
cv2.imwrite(sys.argv[1], np.vstack(tiles)[..., ::-1])
