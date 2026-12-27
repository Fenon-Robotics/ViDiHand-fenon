"""Run ViDiHand2 with its transformer opened up block by block: time each block, stop after any block, or leave blocks out.

    model = load_model()
    with latent_cache(model):                          # variants of one clip share the VAE pass
        for name, skip in variants(len(model.tower.blocks)).items():
            with blocks(model.tower, skip) as trace:
                out = model(sample, fit_mano=False)

The heads were trained on the output of the last block only, so an early exit measures how much of the answer is already
readable at that depth; it is not a separately trained model."""

import time
from contextlib import contextmanager

import torch


def variants(n):
    """name -> blocks to leave out: the full model, a stop after each block, and each block left out alone.
    A stop after block n - 2 is the same run as leaving out block n - 1, so it is listed once."""
    out = {"full": ()}
    out.update({f"exit_{i:02d}": tuple(range(i + 1, n)) for i in range(n - 2)})
    out.update({f"skip_{i:02d}": (i,) for i in range(n)})
    return out


def change(before, after):
    """Size of a block's update relative to its input."""
    return ((after.float() - before.float()).norm() / before.float().norm().clamp_min(1e-12)).item()


@contextmanager
def blocks(tower, skip=(), measure=False):
    """Within the context the tower passes both streams through the blocks in `skip` unchanged. Yields a dict that, with
    `measure`, fills with one entry per block that ran: calls, seconds, and the relative change of the video and token streams
    (lists, one value per call). Measuring synchronises the GPU at every block, so total speed is lower while it is on."""
    n, skip = len(tower.blocks), frozenset(skip)
    if not skip <= set(range(n)):
        raise ValueError(f"the tower has blocks 0 to {n - 1}, got {sorted(skip)}")
    if "run_block" in vars(tower):
        raise RuntimeError("this tower is already opened by another blocks() context")
    run, trace = tower.run_block, {}

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def run_block(i, hv, ht, *args, **kwargs):
        if i in skip:
            return hv, ht, None     # no keys / values: later windows then see no history for this block either
        if not measure:
            return run(i, hv, ht, *args, **kwargs)
        sync()
        start = time.perf_counter()
        hv_out, ht_out, kv = run(i, hv, ht, *args, **kwargs)
        sync()
        entry = trace.setdefault(i, dict(calls=0, seconds=0.0, video_change=[], token_change=[]))
        entry["calls"] += 1
        entry["seconds"] += time.perf_counter() - start
        entry["token_change"].append(change(ht, ht_out))
        if hv_out is not None:      # the last block's cached video stream is not computed
            entry["video_change"].append(change(hv, hv_out))
        return hv_out, ht_out, kv

    tower.run_block = run_block
    try:
        yield trace
    finally:
        del tower.run_block


@contextmanager
def latent_cache(model):
    """Within the context the VAE encodes once and its latents are reused. Open one context per clip and resolution."""
    vae, saved = model.vae, {}

    def encode(video, bar=None):
        if not saved:
            saved.update(shape=video.shape, latent=vae(video, bar))
        elif video.shape != saved["shape"]:
            raise ValueError(f"latent_cache holds a {saved['shape']} clip, got {video.shape}: open one context per clip")
        elif bar is not None:
            bar.update(len(video))
        return saved["latent"]

    model.vae = encode
    try:
        yield
    finally:
        model.vae = vae
