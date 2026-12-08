"""Regime-switching Moving MNIST generator.

Regime A (base): two digits move with constant velocity and bounce elastically off the
borders of a 64x64 canvas (Srivastava et al., ICML 2015 style).
Regime B (shift): a constant acceleration of magnitude g in a random direction (drawn
once per stream) is added to both digits. Speeds are clipped to [VMIN, VMAX] in every
regime so that the speed range seen in B and after the return to A stays inside the
range seen during pre-training; the only thing that changes between regimes is the
presence of acceleration.

Everything is generated from integer seeds, so every stream is reproducible.
"""
import numpy as np
import torch
import torchvision

CANVAS = 64
DIG = 28
LIM = CANVAS - DIG  # max top-left coordinate
VMIN, VMAX = 1.0, 7.0

_MNIST = {}


def load_digits(split):
    """split: 'train' (MNIST train 0..49999), 'cal' (MNIST train 50000..59999),
    'test' (MNIST test set). Returns uint8 array [N,28,28]."""
    if split not in _MNIST:
        root = __file__.replace("\\", "/").rsplit("/code/", 1)[0] + "/data"
        if split in ("train", "cal"):
            ds = torchvision.datasets.MNIST(root, train=True, download=False)
            x = ds.data.numpy()
            x = x[:50000] if split == "train" else x[50000:]
        else:
            x = torchvision.datasets.MNIST(root, train=False, download=False).data.numpy()
        _MNIST[split] = x
    return _MNIST[split]


def simulate(rng, n_streams, T, accel_schedule, g=0.0, n_dig=2):
    """Simulate trajectories.
    accel_schedule: bool array [T] -- True where regime B (acceleration) is active.
    Returns positions [n_streams, T, n_dig, 2] (float, top-left corner)."""
    pos = rng.uniform(0, LIM, size=(n_streams, n_dig, 2))
    ang = rng.uniform(0, 2 * np.pi, size=(n_streams, n_dig))
    spd = rng.uniform(VMIN, VMAX, size=(n_streams, n_dig))
    vel = np.stack([np.cos(ang), np.sin(ang)], -1) * spd[..., None]
    phi = rng.uniform(0, 2 * np.pi, size=(n_streams,))
    acc = g * np.stack([np.cos(phi), np.sin(phi)], -1)[:, None, :]  # [S,1,2]
    out = np.zeros((n_streams, T, n_dig, 2), dtype=np.float32)
    for t in range(T):
        out[:, t] = pos
        if accel_schedule[t]:
            vel = vel + acc * float(accel_schedule[t])   # bool True -> 1.0 (abrupt shift)
        sp = np.linalg.norm(vel, axis=-1, keepdims=True)
        vel = vel * np.clip(sp, VMIN, VMAX) / np.maximum(sp, 1e-8)
        pos = pos + vel
        # elastic bounce
        lo = pos < 0
        pos = np.where(lo, -pos, pos)
        vel = np.where(lo, -vel, vel)
        hi = pos > LIM
        pos = np.where(hi, 2 * LIM - pos, pos)
        vel = np.where(hi, -vel, vel)
        pos = np.clip(pos, 0, LIM)
    return out


def render(positions, digit_idx, digits):
    """positions [S,T,D,2]; digit_idx [S,D] indices into digits. Returns uint8 [S,T,64,64].
    Sub-pixel positions are rendered with bilinear splatting so that small accelerations
    remain visible."""
    S, T, D, _ = positions.shape
    frames = np.zeros((S, T, CANVAS, CANVAS), dtype=np.float32)
    dig = digits[digit_idx].astype(np.float32) / 255.0  # [S,D,28,28]
    for s in range(S):
        for d in range(D):
            img = dig[s, d]
            for t in range(T):
                x, y = positions[s, t, d]
                x0, y0 = int(np.floor(x)), int(np.floor(y))
                fx, fy = x - x0, y - y0
                for dy, wy in ((0, 1 - fy), (1, fy)):
                    for dx, wx in ((0, 1 - fx), (1, fx)):
                        w = wx * wy
                        if w <= 0:
                            continue
                        yy, xx = y0 + dy, x0 + dx
                        if yy + DIG > CANVAS or xx + DIG > CANVAS:
                            continue
                        frames[s, t, yy:yy + DIG, xx:xx + DIG] += w * img
    return (np.clip(frames, 0, 1) * 255).astype(np.uint8)


def make_streams(seed, n_streams, T, split, regime="ABA", g=1.0, change_points=None, ramp=0):
    """regime: 'A' (stationary null stream) or 'ABA' (shift then return).
    change_points: (tau1, tau2) frame indices where B starts and where A resumes.
    ramp > 0 (exploratory gradual shift): the acceleration grows linearly from 0 to g over
    `ramp` frames after tau1 and decays linearly back to 0 over `ramp` frames after tau2.
    Returns dict(frames uint8 [S,T,64,64], accel [T], tau=(t1,t2))."""
    rng = np.random.default_rng(seed)
    digits = load_digits(split)
    accel = np.zeros(T, dtype=float if ramp else bool)
    if regime == "ABA":
        t1, t2 = change_points
        accel[t1:t2] = True
        if ramp:
            up = np.arange(1, ramp + 1) / ramp
            accel[t1:t1 + ramp] = up
            accel[t2:t2 + ramp] = 1.0 - up
    pos = simulate(rng, n_streams, T, accel, g=g)
    idx = rng.integers(0, len(digits), size=(n_streams, 2))
    frames = render(pos, idx, digits)
    return dict(frames=frames, accel=accel, tau=change_points, g=g, seed=seed)


class TrainClips(torch.utils.data.IterableDataset):
    """Infinite stream of base-regime (constant velocity) clips for JEPA pre-training."""

    def __init__(self, seed, clip_len=6, batch=64):
        self.seed, self.clip_len, self.batch = seed, clip_len, batch

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        digits = load_digits("train")
        while True:
            T = self.clip_len
            pos = simulate(rng, self.batch, T + 20, np.zeros(T + 20, bool))[:, 20:]
            idx = rng.integers(0, len(digits), size=(self.batch, 2))
            yield torch.from_numpy(render(pos, idx, digits))
