"""Streaming evaluation: conformal surprise gate, baselines, adaptation and regime memory.

All streaming happens in latent space. The encoders and the first two layers of the
predictor trunk are frozen; the last 3x3 convolution of the trunk and the 1x1 head (the
"tail" of the predictor) are adapted, one copy per stream. Streams of a chunk are run in
parallel with grouped convolutions, so each stream's parameters only see its own data.

Step index i (0..T-4) predicts frame i+3 from frames i..i+2. The surprise of a model at
step i is the mean squared error between its predicted latent map and the target-encoder
latent of frame i+3, computed BEFORE any update that uses frame i+3.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from envsel import make_streams
from model import JEPA, CTX

import os
DEV = os.environ.get("AMII_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- encoding
@torch.no_grad()
def encode(model, frames, bs=512):
    """frames uint8 [S,T,64,64] -> H [S,T-3,64,16,16] (fp16 output of the frozen part of
    the trunk), Y [S,T-3,C_LAT,16,16] (fp32 target latents)."""
    S, T = frames.shape[:2]
    x = torch.from_numpy(frames).view(S * T, 1, 64, 64)
    zo, zt = [], []
    for j in range(0, S * T, bs):
        xb = x[j:j + bs].to(DEV).float().div(255.0)
        zo.append(model.enc(xb))
        zt.append(model.tgt(xb))
    zo = torch.cat(zo).view(S, T, *zo[0].shape[1:])
    zt = torch.cat(zt).view(S, T, *zt[0].shape[1:])
    frozen = model.pred.trunk[:4]
    Hs = []
    for s in range(S):
        ctx = torch.stack([zo[s, c:T - CTX + c] for c in range(CTX)], 1)  # [T-3,CTX,C,16,16]
        Hs.append(frozen(ctx.flatten(1, 2)).half())                      # [T-3,64,16,16]
    H = torch.stack(Hs)
    Y = zt[:, CTX:].contiguous()
    return H, Y


def load_model(path):
    m = JEPA().to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV))
    m.eval()
    return m


def iter_chunks(model, seed, n, T, split, regime, g, cps, chunk=20):
    """Yield (c0, H, Y) for consecutive chunks of streams; chunk c0 uses data seed
    seed*1000 + c0. The chunk size is fixed (20) everywhere so stream sets are identical."""
    for c0 in range(0, n, chunk):
        d = make_streams(seed * 1000 + c0, min(chunk, n - c0), T, split, regime, g, cps)
        H, Y = encode(model, d["frames"])
        del d
        yield c0, H, Y


def head_params(model):
    """Base parameters of the adaptable tail: (W1 [64,64,3,3], b1, W2 [8,64,1,1], b2)."""
    c, h = model.pred.trunk[4], model.pred.head
    return tuple(p.detach().clone() for p in (c.weight, c.bias, h.weight, h.bias))


def tail_forward(Hx, P0):
    """Frozen base tail on features Hx [N,64,16,16]."""
    W1, b1, W2, b2 = P0
    return F.conv2d(F.gelu(F.conv2d(Hx.float(), W1, b1, padding=1)), W2, b2)


@torch.no_grad()
def base_pred(H, P0):
    return torch.stack([tail_forward(h, P0) for h in H])


def mse(P, Y):
    """mean over channels and patches -> per-(stream,step) surprise"""
    return (P - Y).pow(2).mean((-1, -2, -3))


def stream_scores(model, P0, seed, n, T, split, regime, g, cps, chunk=20):
    """Base-model surprise [n, T-3] (numpy) without keeping features in memory."""
    out = []
    for _, H, Y in iter_chunks(model, seed, n, T, split, regime, g, cps, chunk):
        out.append(mse(base_pred(H, P0), Y).cpu().numpy())
        del H, Y
    return np.concatenate(out)


# --------------------------------------------------------------------------- detectors
def conformal_quantile(values, alpha):
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest value.
    If x is exchangeable with values, P(x > q) <= alpha."""
    v = np.sort(np.asarray(values))
    n = len(v)
    r = math.ceil((n + 1) * (1 - alpha))
    return np.inf if r > n else v[r - 1]


class PersistGate:
    """Alarm when the last k scores all exceed q (i.e. min of last k > q)."""

    def __init__(self, S, q, k):
        self.q, self.k = q, k
        self.c = np.zeros(S, dtype=np.int64)

    def step(self, x):
        self.c = np.where(x > self.q, self.c + 1, 0)
        return self.c >= self.k

    def reset(self, mask):
        self.c[mask] = 0


class Cusum:
    """One-sided Page CUSUM on standardised scores."""

    def __init__(self, S, mu, sd, kappa, h):
        self.mu, self.sd, self.kappa, self.h = mu, sd, kappa, h
        self.s = np.zeros(S)

    def step(self, x):
        self.s = np.maximum(0.0, self.s + (x - self.mu) / self.sd - self.kappa)
        return self.s > self.h

    def reset(self, mask):
        self.s[mask] = 0.0


class Adwin:
    """ADWIN (Bifet & Gavalda, SDM 2007), exact O(W) version with the variance-based cut
    (their Eq. for the Bernstein bound). One window per stream. Returns an event when the
    window is cut."""

    def __init__(self, S, delta, min_sub=5, max_win=240):
        self.delta, self.min_sub, self.max_win = delta, min_sub, max_win
        self.w = [[] for _ in range(S)]

    def _check(self, w):
        n = len(w)
        if n < 2 * self.min_sub:
            return 0
        a = np.asarray(w)
        cs = np.cumsum(a)
        var = a.var()
        dp = self.delta / n
        lg = math.log(2.0 / dp)
        n0 = np.arange(self.min_sub, n - self.min_sub + 1)
        n1 = n - n0
        mu0 = cs[n0 - 1] / n0
        mu1 = (cs[-1] - cs[n0 - 1]) / n1
        m = 1.0 / (1.0 / n0 + 1.0 / n1)
        eps = np.sqrt(2.0 / m * var * lg) + 2.0 / (3.0 * m) * lg
        cut = np.nonzero(np.abs(mu0 - mu1) > eps)[0]
        return 0 if len(cut) == 0 else int(n0[cut[-1]])

    def step(self, x):
        ev = np.zeros(len(self.w), dtype=bool)
        for s, w in enumerate(self.w):
            w.append(float(x[s]))
            if len(w) > self.max_win:
                del w[0]
            while True:
                c = self._check(w)
                if c == 0:
                    break
                del w[:c]
                ev[s] = True
        return ev

    def reset(self, mask):
        for s in np.nonzero(mask)[0]:
            self.w[s] = []


def relative(s, R):
    """Self-referenced surprise: log s_t minus the median of log s over the first R steps
    of the same stream (the reference window, assumed to be in the base regime)."""
    ls = np.log(np.asarray(s, dtype=np.float64) + 1e-8)
    return ls - np.median(ls[:, :R], axis=1, keepdims=True), np.median(ls[:, :R], axis=1)


def run_detector(det, x, R):
    """x [S,T] relative surprise -> alarm [S,T] bool (no reset: alarm-state semantics).
    The detector is not run during the reference window (steps < R)."""
    S, T = x.shape
    out = np.zeros((S, T), dtype=bool)
    for i in range(R, T):
        out[:, i] = det.step(x[:, i])
    return out


# --------------------------------------------------------------------------- calibration
def calibrate(cal_x, alpha, k, kappa, rng, R, adwin_grid=None):
    """cal_x [n_cal,T] relative surprise of the frozen base model on base-regime
    calibration streams. One statistic value per calibration stream, taken at a uniformly
    random monitored step (>= R), so the calibration values are i.i.d. across streams and
    exchangeable with the test statistic at a uniformly random monitored step of an
    independent stationary stream."""
    n, T = cal_x.shape
    ii = rng.integers(R, T, size=n)
    cal = {"R": R}
    # single-step threshold (used by the k=1 gate and by the revert rule)
    cal["q1"] = conformal_quantile(cal_x[np.arange(n), ii], alpha)
    # persistence statistic m_i = min(x_{i-k+1..i}) over monitored steps; -inf otherwise
    mk = np.full((n, T), -np.inf)
    for i in range(R + k - 1, T):
        mk[:, i] = cal_x[:, i - k + 1:i + 1].min(1)
    cal["qk"] = conformal_quantile(mk[np.arange(n), ii], alpha)
    # CUSUM: standardise with pooled base statistics, calibrate h the same way
    mon = cal_x[:, R:]
    mu, sd = float(mon.mean()), float(mon.std())
    cs = run_detector_stat_cusum(cal_x, mu, sd, kappa, R)
    cal["cusum"] = dict(mu=mu, sd=sd, kappa=kappa, h=conformal_quantile(cs[np.arange(n), ii], alpha))
    # ADWIN: no conformal form; pick the largest delta whose event rate on calibration
    # streams does not exceed alpha (grid search, approximate matching).
    if adwin_grid is not None:
        sub = cal_x[: min(n, 300)]
        best = adwin_grid[0]
        rates = {}
        for d in adwin_grid:  # ascending
            r = run_detector(Adwin(len(sub), d), sub, R)[:, R:].mean()
            rates[d] = float(r)
            if r <= alpha:
                best = d
        cal["adwin_delta"] = best
        cal["adwin_rates"] = rates
    return cal


def run_detector_stat_cusum(scores, mu, sd, kappa, R):
    S, T = scores.shape
    s = np.zeros(S)
    out = np.zeros((S, T))
    for i in range(R, T):
        s = np.maximum(0.0, s + (scores[:, i] - mu) / sd - kappa)
        out[:, i] = s
    return out


def make_detector(kind, S, cal, k):
    if kind == "conf":
        return PersistGate(S, cal["qk"], k)
    if kind == "conf1":
        return PersistGate(S, cal["q1"], 1)
    if kind == "cusum":
        c = cal["cusum"]
        return Cusum(S, c["mu"], c["sd"], c["kappa"], c["h"])
    if kind == "adwin":
        return Adwin(S, cal["adwin_delta"])
    raise ValueError(kind)


# --------------------------------------------------------------------------- adaptation
class Adapter:
    """Per-stream copies of the predictor tail with a masked Adam optimiser.
    Forward uses grouped convolutions: stream s only touches its own parameters."""

    def __init__(self, S, P0, lr):
        self.S, self.P0, self.lr = S, P0, lr
        self.p = [p.unsqueeze(0).repeat(S, *([1] * p.dim())).contiguous().requires_grad_(True) for p in P0]
        self.m = [torch.zeros_like(p) for p in self.p]
        self.v = [torch.zeros_like(p) for p in self.p]
        self.t = torch.zeros(S, device=P0[0].device)

    def forward(self, Hx, params=None):
        """Hx [S',n,64,16,16] -> [S',n,8,16,16] (params default to all streams)"""
        S, n = Hx.shape[:2]
        W1, b1, W2, b2 = self.p if params is None else params
        x = Hx.float().transpose(0, 1).reshape(n, S * 64, 16, 16)
        x = F.gelu(F.conv2d(x, W1.reshape(S * 64, 64, 3, 3), b1.reshape(-1), padding=1, groups=S))
        x = F.conv2d(x, W2.reshape(S * 8, 64, 1, 1), b2.reshape(-1), groups=S)
        return x.view(n, S, 8, 16, 16).transpose(0, 1)

    @torch.no_grad()
    def predict(self, Hi):
        return self.forward(Hi.unsqueeze(1))[:, 0]

    @torch.no_grad()
    def reset_to_base(self, mask):
        idx = torch.from_numpy(mask).to(self.t.device)
        for p, p0, m, v in zip(self.p, self.P0, self.m, self.v):
            p.data[idx] = p0
            m[idx] = 0
            v[idx] = 0
        self.t[idx] = 0

    def steps(self, Hw, Yw, n_steps, mask, b1=0.9, b2=0.999, eps=1e-8):
        """n_steps of full-batch Adam on the window for streams where mask is True."""
        idx = torch.from_numpy(np.nonzero(mask)[0]).to(self.t.device)
        if len(idx) == 0:
            return
        Hs, Ys = Hw[idx], Yw[idx]
        sub = [p.detach()[idx].clone().requires_grad_(True) for p in self.p]
        ms = [m[idx] for m in self.m]
        vs = [v[idx] for v in self.v]
        ts = self.t[idx].clone()
        for _ in range(n_steps):
            loss = (self.forward(Hs, sub) - Ys).pow(2).mean((1, 2, 3, 4)).sum()
            g = torch.autograd.grad(loss, sub)
            with torch.no_grad():
                ts += 1
                for p, gr, m, v in zip(sub, g, ms, vs):
                    sh = (-1,) + (1,) * (p.dim() - 1)
                    m.mul_(b1).add_((1 - b1) * gr)
                    v.mul_(b2).add_((1 - b2) * gr * gr)
                    mh = m / (1 - b1 ** ts).view(sh)
                    vh = v / (1 - b2 ** ts).view(sh)
                    p.sub_(self.lr * mh / (vh.sqrt() + eps))
        with torch.no_grad():
            for p, s_, m, ms_, v, vs_ in zip(self.p, sub, self.m, ms, self.v, vs):
                p.data[idx] = s_.detach()
                m[idx] = ms_
                v[idx] = vs_
            self.t[idx] = ts


def run_system(method, H, Y, P0, cal, hp, s0=None):
    """Run one adaptive system over a chunk of streams.
    method: 'frozen' | 'always' | 'gate' (ours, with memory) | 'gate_nomem' |
            'cusum' | 'adwin' (same adaptation + memory, different trigger).
    Returns dict with per-step error of the active model [S,T], update counts [S],
    mode [S,T] (1 = adapted model active), trigger steps."""
    S, T = H.shape[:2]
    if s0 is None:
        s0 = mse(base_pred(H, P0), Y)                             # base surprise
    s0n = s0.cpu().numpy()
    if method == "frozen":
        return dict(err=s0n, updates=np.zeros(S, int), mode=np.zeros((S, T), np.int8), triggers=[[] for _ in range(S)])
    R = hp["R"]
    Wl, Bst, kr, cool, k = hp["W"], hp["burst"], hp["k_revert"], hp["cooldown"], hp["k"]
    ad = Adapter(S, P0, hp["lr"])
    err = np.zeros((S, T), np.float32)
    mode = np.zeros((S, T), np.int8)
    upd = np.zeros(S, np.int64)
    trig = [[] for _ in range(S)]
    if method == "always":
        allm = np.ones(S, bool)
        for i in range(T):
            err[:, i] = mse(ad.predict(H[:, i]), Y[:, i]).cpu().numpy()
            lo = max(0, i - Wl + 1)
            ad.steps(H[:, lo:i + 1], Y[:, lo:i + 1], 1, allm)
            upd += 1
            mode[:, i] = 1
        return dict(err=err, updates=upd, mode=mode, triggers=trig)

    kind = {"gate": "conf", "gate_nomem": "conf", "cusum": "cusum", "adwin": "adwin"}[method]
    memory = method != "gate_nomem"
    x0, ref0 = relative(s0n, R)
    det_base = make_detector(kind, S, cal, k)
    det_ad = make_detector(kind, S, cal, k)
    adapted_active = np.zeros(S, bool)
    have_adapted = np.zeros(S, bool)
    below = np.zeros(S, np.int64)      # consecutive base scores <= q1 (revert rule)
    last_burst = np.full(S, -10 ** 9)
    e_hist = np.zeros((S, T))          # adapted-copy surprise (valid while it is active)
    for i in range(T):
        if adapted_active.any():
            e_ad = mse(ad.predict(H[:, i]), Y[:, i]).cpu().numpy()
        else:
            e_ad = s0n[:, i]
        err[:, i] = np.where(adapted_active, e_ad, s0n[:, i])
        e_hist[:, i] = e_ad
        mode[:, i] = adapted_active
        burst = np.zeros(S, bool)
        if i < R:          # reference window: no monitoring
            continue
        # base-model detector (shadow scoring of the stored base model)
        a_base = det_base.step(x0[:, i])
        fire = a_base & ~adapted_active
        if fire.any():
            # (re)activate the adapted copy from the regime bank; create it from base if new
            new = fire & ~have_adapted
            if new.any():
                ad.reset_to_base(new)
            have_adapted |= fire
            adapted_active |= fire
            burst |= fire
            det_base.reset(fire)
            det_ad.reset(fire)
            below[fire] = 0
        # adapted mode: revert rule (regime memory) and re-adaptation trigger
        act = adapted_active & ~fire
        if act.any():
            x_ad = np.log(e_ad + 1e-8) - ref0
            a_ad = det_ad.step(x_ad) & act
            det_ad.reset(~act)
            below = np.where(act & (x0[:, i] <= cal["q1"]), below + 1, 0)
            if memory:
                # revert when the base model has been calm for k_r steps AND it was not
                # worse than the adapted copy on those same steps
                lo_r = max(0, i - kr + 1)
                base_better = s0n[:, lo_r:i + 1].mean(1) <= e_hist[:, lo_r:i + 1].mean(1)
                rev = act & (below >= kr) & base_better
                if rev.any():
                    adapted_active &= ~rev
                    det_base.reset(rev)
                    below[rev] = 0
                    act = act & ~rev
            re = act & a_ad & (i - last_burst >= cool)
            if re.any():
                burst |= re
                det_ad.reset(re)
        if burst.any():
            lo = max(0, i - Wl + 1)
            ad.steps(H[:, lo:i + 1], Y[:, lo:i + 1], Bst, burst)
            upd[burst] += Bst
            last_burst[burst] = i
            for s in np.nonzero(burst)[0]:
                trig[s].append(i)
    return dict(err=err, updates=upd, mode=mode, triggers=trig)
