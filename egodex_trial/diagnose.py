"""Where does the position error come from? Compare 2D placement, depth and bone lengths."""
from pathlib import Path
import numpy as np
from egodex import load, project, in_view
here = Path(__file__).resolve().parent
BONES = [(a, b) for f, tip in ((1, 17), (4, 18), (7, 20), (10, 19)) for a, b in ((f, f+1), (f+1, f+2), (f+2, tip))] + [(14, 15), (15, 16)]
PALM = [(0, 1), (0, 4), (0, 7), (0, 10)]
rows = []
for result in sorted((here / "results").glob("*.npz")):
    ref, K = load(here / "data" / f"{result.stem}.hdf5"); z = np.load(result)
    p, v = z["joints3d"].astype(float), z["valid"] & in_view(ref, K, 1920, 1080)
    P, G = p[v], ref[v]
    length = lambda x, bones: np.stack([np.linalg.norm(x[:, a] - x[:, b], axis=-1) for a, b in bones], 1)
    px = np.linalg.norm(project(P, K) - project(G, K), axis=-1).mean()
    depth = np.median(P[..., 2].mean(1) / G[..., 2].mean(1))
    finger = np.median(length(P, BONES).sum(1) / length(G, BONES).sum(1))
    palm = np.median(length(P, PALM).sum(1) / length(G, PALM).sum(1))
    fixed = np.linalg.norm(P / depth - G, axis=-1).mean() * 1000
    rows.append((px, depth, finger, palm, fixed))
    print(f"{result.stem[:34]:34s} 2D {px:5.1f}px  depth x{depth:.3f}  fingers x{finger:.3f}  palm x{palm:.3f}  error if depth ratio removed {fixed:5.1f}mm")
m = np.median(rows, 0)
print(f"median: 2D {m[0]:.1f}px of 1920, depth x{m[1]:.3f}, fingers x{m[2]:.3f}, palm x{m[3]:.3f}, {m[4]:.1f}mm")
