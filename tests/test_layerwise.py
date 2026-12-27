"""CPU checks of the block-by-block runner on a tiny, randomly initialised Tower. Run: PYTHONPATH=.:egodex_trial pytest tests"""
import numpy as np
import pytest
import torch

from layer_score import average, evaluate, split
from vidihand_v2.archs import vidihand2_arch
from vidihand_v2.archs.vidihand2_arch import Tower
from vidihand_v2.layerwise import blocks, latent_cache, variants

N, AR = 6, 3
F, TOKENS, HIDDEN = 3, 4, 16


def tower(tap=N - 1):
    torch.manual_seed(0)
    t = Tower(dim=48, ffn=64, heads=2, text_dim=8, text_len=4, freq_dim=16, tap=tap, rank=2,
              lora_targets=["self_attn.q", "ffn.0"], z_dim=4, cond_dim=2, hidden=HIDDEN, n_tokens=TOKENS, ar_from=AR, ar_horizon=4)
    return t.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def full():
    vidihand2_arch.DTYPE = torch.float32    # the tower's bfloat16 relies on CUDA autocast
    t = tower()
    for i, p in enumerate(t.parameters()):
        p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(i)) * 0.2)
    t.prepare(torch.ones(2, 8))
    return t


def two_windows(t, fork=True):
    """Two consecutive windows, the second reading the first one's cache, as in ViDiHandV2.read."""
    g = torch.Generator().manual_seed(1)
    seeds, cache, out = torch.randn(F * TOKENS, HIDDEN, generator=g), None, []
    for _ in range(2):
        read, free, caps = t(torch.randn(1, 4, F, 4, 4, generator=g), seeds, cache, True, fork=fork)
        cache = t.next_cache(caps, F)
        out += [*read, *(free or ())]
    return out


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("fork", [True, False])
def test_nothing_skipped_changes_nothing(full, fork):
    plain = two_windows(full, fork)
    assert all(torch.isfinite(x).all() for x in plain)
    with blocks(full, measure=True) as trace:
        assert same(two_windows(full, fork), plain)
    assert sorted(trace) == list(range(N))
    assert "run_block" not in vars(full) and same(two_windows(full, fork), plain)


@pytest.mark.parametrize("fork", [True, False])
@pytest.mark.parametrize("last", range(AR, N - 1))
def test_exit_equals_a_shorter_tower(full, last, fork):
    short = tower(last)
    own = short.state_dict()
    short.load_state_dict({k: v[:last + 1] if k in ("gate_video", "gate_token") else v for k, v in full.state_dict().items() if k in own})
    short.prepare(torch.ones(2, 8))
    with blocks(full, range(last + 1, N)):
        got = two_windows(full, fork)
    want = two_windows(short, fork)
    assert same(got, want)


def test_every_variant_runs_and_differs(full):
    runs = variants(N)
    assert len(set(runs.values())) == len(runs) == 2 * N - 1
    plain = two_windows(full)
    for name, skip in runs.items():
        with blocks(full, skip):
            out = two_windows(full)
        assert all(torch.isfinite(x).all() for x in out)
        assert same(out[:2], plain[:2]) == (name == "full"), name


def test_restored_after_error_and_bad_block(full):
    with pytest.raises(ZeroDivisionError):
        with blocks(full, (1,)):
            1 / 0
    assert "run_block" not in vars(full)
    with pytest.raises(ValueError):
        with blocks(full, (N,)):
            pass


def test_latent_cache_encodes_once():
    class Model:
        pass
    m, calls = Model(), []
    m.vae = vae = lambda video, bar=None: calls.append(1) or torch.ones(1)
    with latent_cache(m):
        m.vae(np.zeros((5, 2, 2, 3))), m.vae(np.zeros((5, 2, 2, 3)))
        with pytest.raises(ValueError):
            m.vae(np.zeros((9, 2, 2, 3)))
    assert len(calls) == 1 and m.vae is vae


def scene():
    rng = np.random.default_rng(0)
    K, size = np.array([[400., 0, 240], [0, 400., 240], [0, 0, 1]]), (480, 480)
    ref = {}
    for r in range(6):
        for part in range(2):
            hand = rng.normal(0, 0.03, (1, 2, 21, 3)) + [0, 0, 0.5] + np.array([[-.1, 0, 0], [.1, 0, 0]])[None, :, None]
            ref[f"P000{r}_ab{r}_{part}"] = dict(ref=np.repeat(hand, 8, 0), K=K, view=np.ones((8, 2), bool), size=size)
    noisy = lambda s: {c: (r["ref"] + rng.normal(0, s, r["ref"].shape), np.ones((8, 2), bool)) for c, r in ref.items()}
    return ref, noisy


def test_split_keeps_recordings_apart():
    ref, _ = scene()
    dev, held = split(sorted(ref))
    assert len(dev) == len(held) == 6 and not {c[:9] for c in dev} & {c[:9] for c in held}


def test_scoring_finds_a_real_gain_and_ignores_dropped_hands():
    ref, noisy = scene()
    preds = dict(full=noisy(0.004), skip_00=noisy(0.004), skip_01=noisy(0.02), cheat=noisy(0.0001))
    for c, (j, v) in preds["cheat"].items():
        v[:4] = False           # nearly perfect, but on half the hands
    r = evaluate(ref, preds)
    assert r["chosen"] == "mean(full+skip_00)"
    assert r["held_out_change_ci95"]["shape_mm"][1] < 0


def test_full_model_kept_when_nothing_helps():
    ref, noisy = scene()
    r = evaluate(ref, dict(full=noisy(0.0005), skip_00=noisy(0.02)))
    assert r["chosen"] == "full" and list(r["held_out"]) == ["full"]


def test_average_keeps_first_predictions_hands():
    a, b = np.zeros((1, 2, 21, 3)), np.ones((1, 2, 21, 3))
    j, v = average([(a, np.array([[True, False]])), (b, np.array([[True, True]]))])
    assert (j[0, 0] == 0.5).all() and np.isnan(j[0, 1]).all() and v.tolist() == [[True, False]]
