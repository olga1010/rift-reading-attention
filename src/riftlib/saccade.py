"""Fixation- vs saccade-locked RIFT coherence during natural reading.

Shared by scripts/02_saccade_locking.py and scripts/03_alignment_checks.py.
"""
import warnings

import numpy as np

from .coherence import analytic, fourier_at, photodiode_ok, zcoh_permutation, zscore_trials
from .io import load_subject
from .sensors import OCCIP_SENS


def censored_coherence(meg, pd, start_idx, stop_idx, grid_idx, anchor_idx):
    """Coherence across trials on a common grid, using only samples inside
    each trial's own [start, stop) range, bias-corrected per time point.

    meg : (trials, sensors, time) analytic; pd : (trials, time) analytic
    start_idx, stop_idx : (trials,) usable sample range per trial
    grid_idx : (G,) offsets in samples from each trial's anchor
    anchor_idx : (trials,) anchor sample per trial (fixation or saccade onset)
    Returns coherence (sensors, G) and fraction of trials contributing (G,).
    """
    n_sens = meg.shape[1]
    idx = anchor_idx[:, None] + grid_idx[None, :]                 # (trials, G)
    valid = (idx >= start_idx[:, None]) & (idx < stop_idx[:, None])
    idx_c = np.clip(idx, 0, meg.shape[-1] - 1)
    x = np.take_along_axis(meg, idx_c[:, None, :].repeat(n_sens, 1), axis=2)
    y = np.take_along_axis(pd, idx_c, axis=1)
    w = valid.astype(float)
    sxy = (x * np.conj(y)[:, None, :] * w[:, None, :]).sum(0)
    sxx = (np.abs(x) ** 2 * w[:, None, :]).sum(0)
    syy = (np.abs(y) ** 2 * w).sum(0)
    n_valid = valid.sum(0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        coh = np.abs(sxy) ** 2 / (sxx * syy[None, :])
        # Coherence is biased upward by ~1/N; censoring gives each time point
        # its own N, so correct per time point: (N*coh - 1) / (N - 1)
        coh = (n_valid * coh - 1) / (n_valid - 1)
    coh[:, n_valid < 2] = np.nan
    return coh, valid.mean(0)


def alignment_index(fix_curves, sac_curves, shape_only=False, min_points=1):
    """log(spread across duration bins when fixation-locked / when saccade-locked).

    Spread = mean over time of the variance across bins, over the time points
    where every bin has data. > 0: the bins overlap better when aligned to the
    saccade; < 0: better when aligned to fixation onset.

    shape_only : remove each bin's mean level over the common window first, so a
        constant difference in tagging strength between bins does not count.
    min_points : minimum number of common time points (samples), else NaN.
    """
    def spread(c):
        c = c[:, ~np.isnan(c).any(0)]
        if c.shape[1] < max(min_points, 1):
            return np.nan
        if shape_only:
            c = c - c.mean(1, keepdims=True)
        return np.var(c, axis=0).mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(spread(fix_curves) / spread(sac_curves))


def prepare_subject(raw_dir, subj, cfg, rc):
    """Load one subject, select tag-responsive sensors (all first-pass word
    fixations vs no-flicker baseline), and return analytic signals plus the
    per-trial sample ranges for the current fixation. None if no sensors."""
    fs = cfg["data"]["sfreq"]
    pd_name = cfg["data"]["photodiode"]
    s = load_subject(raw_dir, subj, cfg, picks=OCCIP_SENS + [pd_name])
    labels, times, meta = s["labels"], s["times"], s["meta"]
    meg_idx = [i for i, l in enumerate(labels) if l != pd_name]
    pd_idx = labels.index(pd_name)

    X = s["X"]
    keep = photodiode_ok(X[:, pd_idx], rc["pd_min"])
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    X[:, pd_idx] = zscore_trials(X[:, pd_idx])

    fp = np.flatnonzero((meta["FirstPassFix"] == 1).to_numpy())
    F = fourier_at(X[fp], fs, cfg["tagging"]["freq"])
    Fb = fourier_at(s["X_bl"], fs, cfg["tagging"]["freq"])
    _, p = zcoh_permutation(F[:, meg_idx], F[:, pd_idx], Fb[:, meg_idx], Fb[:, pd_idx],
                            n_perm=rc["n_perm"], seed=rc["seed"])
    chosen = np.flatnonzero(p < rc["alpha"])
    if len(chosen) == 0:
        return None

    t0 = int(np.argmin(np.abs(times)))
    lo = int(np.argmin(np.abs(times + rc["edge"])))
    hi = int(np.argmin(np.abs(times - rc["edge"])))
    sac = t0 + np.round(meta["fix_dur"].to_numpy() / 1000 * fs).astype(int)
    usable = (meta["FirstPassFix"] == 1) & (meta["NextOrder"] == 1) & (sac <= hi)
    return {
        "fs": fs, "times": times, "meta": meta, "t0": t0, "sac": sac,
        "start": np.full(len(meta), max(t0, lo)), "stop": np.minimum(sac, hi),
        "pre": np.flatnonzero((usable & (meta["loc2targ"] == -1)).to_numpy()),
        "post": np.flatnonzero((usable & (meta["loc2targ"] == 1)).to_numpy()),
        "meg": analytic(X[:, meg_idx][:, chosen], fs, cfg["tagging"]["band"]),
        "pdio": analytic(X[:, pd_idx], fs, cfg["tagging"]["band"]),
        "n_sensors": len(chosen),
    }


def duration_bins(prep, n_bins, rng):
    """Split pre-target trials into fixation-duration quantile bins, equal counts."""
    pre = prep["pre"]
    durs = prep["meta"].loc[pre, "fix_dur"].to_numpy()
    edges = np.quantile(durs, np.linspace(0, 1, n_bins + 1))
    bins = [pre[(durs >= edges[b]) & ((durs < edges[b + 1]) if b < n_bins - 1 else (durs <= edges[b + 1]))]
            for b in range(n_bins)]
    n = min(len(b) for b in bins)
    return [np.sort(rng.choice(b, n, replace=False)) for b in bins]


def single_trial_tagging(prep, trials):
    """Single-trial, single-sample estimate of the tagging response.

    For each sample, the phase difference between MEG and photodiode is
    projected onto each sensor's mean phase difference (over these trials,
    within the current fixation): cos(dphi - mean_dphi), averaged over the
    selected sensors. Its mean over trials is a phase-consistency measure,
    so it behaves like coherence but exists for every trial and sample.
    Returns (trials, time).
    """
    z = prep["meg"][trials] * np.conj(prep["pdio"][trials])[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        u = z / np.abs(z)
    T = z.shape[-1]
    idx = np.arange(T)
    valid = (idx[None, :] >= prep["start"][trials, None]) & (idx[None, :] < prep["stop"][trials, None])
    ref = np.nansum(u * valid[:, None, :], axis=(0, 2))           # (sensors,)
    return np.real(u * np.exp(-1j * np.angle(ref))[None, :, None]).mean(1)


def clock_test(prep, trials, skip=0.10, bin_ms=10, k=5, min_count=20, seed=0):
    """Which clock better predicts the tagging response: time since fixation
    onset, or time until the next saccade?

    Uses every sample from `skip` after fixation onset to the next saccade.
    For each clock, the mean response per time bin is learned on training
    trials and used to predict held-out trials (k-fold over trials).

    Returns dR2 = (SSE_fixation_clock - SSE_saccade_clock) / SST:
    > 0 the saccade clock predicts better (attention shift tied to the eye
    movement), < 0 the fixation clock predicts better.
    """
    fs, t0 = prep["fs"], prep["t0"]
    s = single_trial_tagging(prep, trials)
    first = np.maximum(prep["start"][trials], t0 + int(round(skip * fs)))
    last = prep["stop"][trials]
    tid, tsf, tts, y = [], [], [], []
    for i in range(len(trials)):
        idx = np.arange(first[i], last[i])
        if len(idx) == 0:
            continue
        tid.append(np.full(len(idx), i))
        tsf.append((idx - t0) / fs)
        tts.append((idx - prep["sac"][trials[i]]) / fs)
        y.append(s[i, idx])
    if not y:
        return np.nan
    tid, tsf, tts, y = map(np.concatenate, (tid, tsf, tts, y))
    ok = ~np.isnan(y)
    tid, tsf, tts, y = tid[ok], tsf[ok], tts[ok], y[ok]
    b_fix = np.floor(tsf * 1000 / bin_ms).astype(int)
    b_sac = np.floor(tts * 1000 / bin_ms).astype(int)
    b_fix -= b_fix.min()
    b_sac -= b_sac.min()

    fold = np.random.default_rng(seed).permutation(len(trials)) % k
    sse_fix = sse_sac = sst = 0.0
    for f in range(k):
        test = fold[tid] == f
        train = ~test
        if not test.any() or not train.any():
            continue
        mu = y[train].mean()
        for b, which in [(b_fix, "fix"), (b_sac, "sac")]:
            n = np.bincount(b[train], minlength=b.max() + 1)
            m = np.bincount(b[train], weights=y[train], minlength=b.max() + 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                means = np.where(n >= min_count, m / n, mu)
            err = ((y[test] - means[b[test]]) ** 2).sum()
            if which == "fix":
                sse_fix += err
            else:
                sse_sac += err
        sst += ((y[test] - mu) ** 2).sum()
    return (sse_fix - sse_sac) / sst


def bin_curves(prep, trials, fix_grid, sac_grid, skip=0.0, min_valid=0.8):
    """Sensor-averaged coherence for one set of trials, fixation- and saccade-locked.

    skip : seconds after fixation onset to ignore (sensory response to landing).
    Time points where fewer than `min_valid` of the trials contribute are NaN.
    """
    first = np.maximum(prep["start"], prep["t0"] + int(round(skip * prep["fs"])))
    meg, pdio = prep["meg"][trials], prep["pdio"][trials]
    cf, vf = censored_coherence(meg, pdio, first[trials], prep["stop"][trials],
                                fix_grid, np.full(len(trials), prep["t0"]))
    cs, vs = censored_coherence(meg, pdio, first[trials], prep["stop"][trials],
                                sac_grid, prep["sac"][trials])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN time points
        cf, cs = np.nanmean(cf, 0), np.nanmean(cs, 0)
    cf[vf < min_valid] = np.nan
    cs[vs < min_valid] = np.nan
    return cf, cs
