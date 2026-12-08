"""Second environment: bouncing balls under gravity, with a magnetic field switched on.

Regime A (base): three balls of random radius and brightness fall under a constant
gravity pointing down and bounce elastically off the four walls and off each other
(mass proportional to area). Ball-ball collisions mix energy between the horizontal and
vertical motion, so regime A has a stationary state distribution that is reached again
after a perturbation; streams start after a long burn-in from that distribution.
Regime B (shift): a uniform magnetic field is switched on: each ball's velocity is
rotated by omega degrees per step (Lorentz force; the sign, i.e. the field direction, is
drawn once per stream). omega = 10 deg/step is the primary shift; 5 and 20 deg/step are
secondary magnitudes. A magnetic force does no work, so the total mechanical energy is
unchanged and the state distribution of regime A is restored when the field is switched
off and the collisions have mixed the motion again.
This differs from the Moving MNIST benchmark, where a constant force is added.
(Development history, before any test run: a first version that tilted the box was
discarded because the tilt changes the balls' energy; a second version without ball-ball
collisions was discarded because the energy split between the axes is then conserved in
regime A, so the state distribution never returns after a shift.)

API mirrors data.py: make_streams(seed, n, T, split, regime, g, change_points) with
`g` reinterpreted as omega in degrees per step, and TrainClips(seed, clip_len, batch).
The `split` argument only selects disjoint seed ranges (there are no digits).
"""
import numpy as np
import torch

CANVAS = 64
N_BALLS = 3
GRAV = 0.3          # px / step^2
VMAX = 8.0          # speed clip (px / step)
RMIN, RMAX = 3.0, 7.0
BURN = 300          # steps of regime A before a stream starts (stationarity)
_SPLIT_OFFSET = {"train": 0, "cal": 7_000_000, "test": 9_000_000}


def simulate(rng, n_streams, T, field_schedule, omega_deg=0.0, burn=0):
    """Returns centres [S,T,N,2] (x,y), radii [S,N], brightness [S,N]."""
    S, N = n_streams, N_BALLS
    rad = rng.uniform(RMIN, RMAX, size=(S, N))
    bri = rng.uniform(0.5, 1.0, size=(S, N))
    lo, hi = rad[..., None], CANVAS - 1 - rad[..., None]
    pos = lo + rng.uniform(0, 1, size=(S, N, 2)) * (hi - lo)
    ang = rng.uniform(0, 2 * np.pi, size=(S, N))
    spd = rng.uniform(1.0, 4.0, size=(S, N))
    vel = np.stack([np.cos(ang), np.sin(ang)], -1) * spd[..., None]
    sign = rng.choice([-1.0, 1.0], size=S)
    w = np.deg2rad(omega_deg) * sign
    cw, sw = np.cos(w)[:, None], np.sin(w)[:, None]               # [S,1]
    g = np.array([0.0, GRAV])                                     # down (+y in image)
    sched = np.concatenate([np.zeros(burn, bool), field_schedule])
    out = np.zeros((S, T, N, 2), np.float32)
    for t in range(burn + T):
        if t >= burn:
            out[:, t - burn] = pos
        if sched[t]:                                              # magnetic field: rotate
            vx, vy = vel[..., 0], vel[..., 1]
            vel = np.stack([cw * vx - sw * vy, sw * vx + cw * vy], -1)
        vel = vel + g
        sp = np.linalg.norm(vel, axis=-1, keepdims=True)
        vel = vel * np.minimum(sp, VMAX) / np.maximum(sp, 1e-8)
        pos = pos + vel
        vel = _collide(pos, vel, rad)
        low = pos < lo
        pos = np.where(low, 2 * lo - pos, pos)
        vel = np.where(low, np.abs(vel), vel)
        high = pos > hi
        pos = np.where(high, 2 * hi - pos, pos)
        vel = np.where(high, -np.abs(vel), vel)
        pos = np.clip(pos, lo, hi)
    return out, rad, bri


def _collide(pos, vel, rad):
    """Elastic ball-ball collisions (masses ~ r^2): exchange of the normal velocity
    component for every overlapping, approaching pair."""
    m = rad ** 2
    N = pos.shape[1]
    for i in range(N):
        for j in range(i + 1, N):
            d = pos[:, j] - pos[:, i]
            dist = np.linalg.norm(d, axis=-1)
            n = d / np.maximum(dist, 1e-6)[:, None]
            vrel = ((vel[:, j] - vel[:, i]) * n).sum(-1)
            hit = (dist < rad[:, i] + rad[:, j]) & (vrel < 0)
            if hit.any():
                mi, mj = m[:, i], m[:, j]
                imp = (2 * vrel / (1 / mi + 1 / mj))[:, None] * n * hit[:, None]
                vel = vel.copy()
                vel[:, i] += imp / mi[:, None]
                vel[:, j] -= imp / mj[:, None]
    return vel


_YY, _XX = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)


def render(cent, rad, bri):
    """Anti-aliased discs, additive. cent [S,T,N,2] -> uint8 [S,T,64,64]."""
    S, T, N, _ = cent.shape
    frames = np.zeros((S, T, CANVAS, CANVAS), np.float32)
    for t0 in range(0, T, 64):                     # chunk over time to bound memory
        sl = slice(t0, min(T, t0 + 64))
        for n in range(N):
            cx = cent[:, sl, n, 0][..., None, None]
            cy = cent[:, sl, n, 1][..., None, None]
            d = np.sqrt((_XX - cx) ** 2 + (_YY - cy) ** 2)
            r = rad[:, n][:, None, None, None].astype(np.float32)
            b = bri[:, n][:, None, None, None].astype(np.float32)
            frames[:, sl] += b * np.clip(r + 0.5 - d, 0.0, 1.0)
    return (np.clip(frames, 0, 1) * 255).astype(np.uint8)


def make_streams(seed, n_streams, T, split, regime="ABA", g=10.0, change_points=None):
    """g: field strength omega in degrees per step (regime B). regime 'A': stationary."""
    rng = np.random.default_rng(seed + _SPLIT_OFFSET[split])
    tilt = np.zeros(T, bool)
    if regime == "ABA":
        t1, t2 = change_points
        tilt[t1:t2] = True
    cent, rad, bri = simulate(rng, n_streams, T, tilt, omega_deg=g, burn=BURN)
    frames = render(cent, rad, bri)
    return dict(frames=frames, accel=tilt, tau=change_points, g=g, seed=seed)


class TrainClips(torch.utils.data.IterableDataset):
    """Infinite stream of base-regime clips for JEPA pre-training. For speed, 256 streams
    are simulated for BURN + 600 steps at a time and 100 batches of random
    (stream, start time) clips are cut from them."""

    def __init__(self, seed, clip_len=6, batch=64, pool=256, horizon=600, per_pool=100):
        self.seed, self.clip_len, self.batch = seed, clip_len, batch
        self.pool, self.horizon, self.per_pool = pool, horizon, per_pool

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        L = self.clip_len
        while True:
            cent, rad, bri = simulate(rng, self.pool, self.horizon, np.zeros(self.horizon, bool), burn=BURN)
            for _ in range(self.per_pool):
                si = rng.integers(0, self.pool, size=self.batch)
                ti = rng.integers(0, self.horizon - L, size=self.batch)
                c = np.stack([cent[s, t:t + L] for s, t in zip(si, ti)])
                yield torch.from_numpy(render(c, rad[si], bri[si]))
