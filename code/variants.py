"""Exploratory system variant (prereg_addendum.md, note B4; post hoc, motivated by the H3
shortfall): 'gate_cont' = conformal gate + regime memory, but while the adapted copy is
active it takes one Adam step per time step on the most recent window (like always-adapt)
instead of waiting for a re-adaptation burst. Trigger, initial burst, calibration, memory
and revert rule are identical to run_system(method='gate') in stream_eval.py."""
import numpy as np
import stream_eval as se
from stream_eval import mse, relative, make_detector, Adapter


def run_system_cont(H, Y, P0, cal, hp, s0):
    S, T = H.shape[:2]
    s0n = s0.cpu().numpy()
    R = hp["R"]
    Wl, Bst, kr, k = hp["W"], hp["burst"], hp["k_revert"], hp["k"]
    ad = Adapter(S, P0, hp["lr"])
    err = np.zeros((S, T), np.float32)
    mode = np.zeros((S, T), np.int8)
    upd = np.zeros(S, np.int64)
    x0, ref0 = relative(s0n, R)
    det_base = make_detector("conf", S, cal, k)
    adapted_active = np.zeros(S, bool)
    have_adapted = np.zeros(S, bool)
    below = np.zeros(S, np.int64)
    e_hist = np.zeros((S, T))
    for i in range(T):
        if adapted_active.any():
            e_ad = mse(ad.predict(H[:, i]), Y[:, i]).cpu().numpy()
        else:
            e_ad = s0n[:, i]
        err[:, i] = np.where(adapted_active, e_ad, s0n[:, i])
        e_hist[:, i] = e_ad
        mode[:, i] = adapted_active
        if i < R:
            continue
        a_base = det_base.step(x0[:, i])
        fire = a_base & ~adapted_active
        burst = np.zeros(S, bool)
        if fire.any():
            new = fire & ~have_adapted
            if new.any():
                ad.reset_to_base(new)
            have_adapted |= fire
            adapted_active |= fire
            burst |= fire
            det_base.reset(fire)
            below[fire] = 0
        act = adapted_active & ~fire
        if act.any():
            below = np.where(act & (x0[:, i] <= cal["q1"]), below + 1, 0)
            lo_r = max(0, i - kr + 1)
            base_better = s0n[:, lo_r:i + 1].mean(1) <= e_hist[:, lo_r:i + 1].mean(1)
            rev = act & (below >= kr) & base_better
            if rev.any():
                adapted_active &= ~rev
                det_base.reset(rev)
                below[rev] = 0
                act = act & ~rev
        lo = max(0, i - Wl + 1)
        if burst.any():
            ad.steps(H[:, lo:i + 1], Y[:, lo:i + 1], Bst, burst)
            upd[burst] += Bst
        if act.any():                       # continuous adaptation while active
            ad.steps(H[:, lo:i + 1], Y[:, lo:i + 1], 1, act)
            upd[act] += 1
    return dict(err=err, updates=upd, mode=mode)


def schedule_times(kind, S, T, R, n_bursts, rng):
    """Burst schedule for budget-matched baselines (addendum 2). Returns bool [S,T].
    periodic: n_bursts evenly spaced monitored steps (same for every stream);
    random: n_bursts distinct monitored steps drawn uniformly per stream with an RNG that
    is independent of the data."""
    out = np.zeros((S, T), bool)
    if n_bursts <= 0:
        return out
    if kind == "periodic":
        idx = R + ((np.arange(n_bursts) + 0.5) * (T - R) / n_bursts).astype(int)
        out[:, idx] = True
    else:
        for s in range(S):
            out[s, rng.choice(np.arange(R, T), size=n_bursts, replace=False)] = True
    return out


def run_system_sched(H, Y, P0, cal, hp, s0, times):
    """Budget-matched baseline (addendum 2): bursts of B Adam steps on the last W
    transitions at pre-scheduled times instead of when a detector fires. Same tail,
    optimiser, window, burst size and regime memory (revert rule with q1) as the gate;
    no re-adaptation trigger. times: bool [S,T]."""
    S, T = H.shape[:2]
    s0n = s0.cpu().numpy()
    R, Wl, Bst, kr = hp["R"], hp["W"], hp["burst"], hp["k_revert"]
    ad = Adapter(S, P0, hp["lr"])
    err = np.zeros((S, T), np.float32)
    mode = np.zeros((S, T), np.int8)
    upd = np.zeros(S, np.int64)
    x0, _ = relative(s0n, R)
    adapted_active = np.zeros(S, bool)
    have_adapted = np.zeros(S, bool)
    below = np.zeros(S, np.int64)
    e_hist = np.zeros((S, T))
    for i in range(T):
        if adapted_active.any():
            e_ad = mse(ad.predict(H[:, i]), Y[:, i]).cpu().numpy()
        else:
            e_ad = s0n[:, i]
        err[:, i] = np.where(adapted_active, e_ad, s0n[:, i])
        e_hist[:, i] = e_ad
        mode[:, i] = adapted_active
        if i < R:
            continue
        act = adapted_active.copy()
        if act.any():
            below = np.where(act & (x0[:, i] <= cal["q1"]), below + 1, 0)
            lo_r = max(0, i - kr + 1)
            base_better = s0n[:, lo_r:i + 1].mean(1) <= e_hist[:, lo_r:i + 1].mean(1)
            rev = act & (below >= kr) & base_better
            adapted_active &= ~rev
            below[rev] = 0
        burst = times[:, i]
        if burst.any():
            new = burst & ~have_adapted
            if new.any():
                ad.reset_to_base(new)
            have_adapted |= burst
            adapted_active |= burst
            below[burst] = 0
            lo = max(0, i - Wl + 1)
            ad.steps(H[:, lo:i + 1], Y[:, lo:i + 1], Bst, burst)
            upd[burst] += Bst
    return dict(err=err, updates=upd, mode=mode)
