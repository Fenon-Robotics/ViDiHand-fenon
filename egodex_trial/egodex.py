"""EgoDex ground truth in the camera frame, in ViDiHand2's joint order, shape [T, 2 (left, right), 21, 3] metres."""
import h5py
import numpy as np

FINGER = ("Knuckle", "IntermediateBase", "IntermediateTip")
# MANO order: wrist, index, middle, little, ring, thumb; then the tips thumb, index, middle, ring, little
NAMES = (["Hand"]
         + [f"{f}Finger{p}" for f in ("Index", "Middle", "Little", "Ring") for p in FINGER]
         + [f"Thumb{p}" for p in FINGER]
         + ["ThumbTip"] + [f"{f}FingerTip" for f in ("Index", "Middle", "Ring", "Little")])

def load(path):
    with h5py.File(path) as f:
        K = f["camera/intrinsic"][()].astype(np.float64)
        world_to_cam = np.linalg.inv(f["transforms/camera"][()].astype(np.float64))
        hands = []
        for side in ("left", "right"):
            world = np.stack([f[f"transforms/{side}{n}"][:, :, 3] for n in NAMES], 1)  # [T, 21, 4]
            hands.append(np.einsum("tij,tkj->tki", world_to_cam, world)[..., :3])
    return np.stack(hands, 1), K

def project(points, K):
    return points[..., :2] / points[..., 2:] * K[[0, 1], [0, 1]] + K[:2, 2]

def in_view(joints, K, width, height):
    """A reference hand counts if at least half of its joints are in front of the camera and inside the image."""
    px = project(joints, K)
    inside = (joints[..., 2] > 0) & (px >= 0).all(-1) & (px[..., 0] < width) & (px[..., 1] < height)
    return inside.sum(-1) >= 11
