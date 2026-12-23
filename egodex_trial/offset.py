"""Diagnostic only: which single camera translation makes the reference land where the predicted joints land in the image?
Uses the predictions' 2D positions, never their depth."""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from egodex import load, project, in_view
here = Path(__file__).resolve().parent
for result in sorted((here / "results").glob("*.npz")):
    ref, K = load(here / "data" / f"{result.stem}.hdf5"); z = np.load(result)
    v = z["valid"] & in_view(ref, K, 1920, 1080)
    G, p2 = ref[v][::3].reshape(-1, 3), project(z["joints3d"].astype(float)[v][::3], K).reshape(-1, 2)
    res = lambda t: (project(G + t, K) - p2).ravel()
    fit = least_squares(res, np.zeros(3), loss="soft_l1", f_scale=20)
    err = lambda t: np.median(np.linalg.norm(res(t).reshape(-1, 2), axis=1))
    print(f"{result.stem[:34]:34s} offset x,y,z = {np.round(fit.x*1000).astype(int)} mm   2D gap {err(np.zeros(3)):.0f} -> {err(fit.x):.0f} px")
