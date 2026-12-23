"""RIFT coherence, following Pan et al. (2023, eLife) and their code
(github.com/yalipan666/Semantic, Analyse_codes/TaggingResponse_Coh_sv.m).

Two pieces:
- Sensor selection: Fourier coefficients at 60 Hz over the whole epoch
  (Hanning taper, zero-padded to the next power of two), then a Monte Carlo
  test of the Fisher-z coherence difference between two trial groups
  (re-implements FieldTrip's ft_statfun_indepsamplesZcoh).
- Time-resolved coherence: band-pass (4th-order zero-phase Butterworth,
  55-65 Hz) -> Hilbert -> |mean(x y*)|^2 / (mean|x|^2 mean|y|^2) across trials.
"""
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt


# ----------------------------------------------------------------- photodiode
def photodiode_ok(pd, threshold=0.005):
    """Trials whose raw photodiode reaches the threshold (Pan et al. drop the rest)."""
    return pd.max(axis=-1) >= threshold


def zscore_trials(pd):
    """Per-trial z-score of the photodiode, (trials, time)."""
    return (pd - pd.mean(axis=-1, keepdims=True)) / pd.std(axis=-1, keepdims=True)


# ------------------------------------------------------- time-resolved coherence
def analytic(x, fs, band, order=4):
    """Band-pass along the last axis (zero-phase) and return the analytic signal."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return hilbert(sosfiltfilt(sos, x, axis=-1), axis=-1)


def coherence(meg_a, pd_a):
    """Coherence across trials at each time point.

    meg_a : (trials, sensors, time) analytic MEG
    pd_a  : (trials, time) analytic photodiode
    returns (sensors, time)
    """
    sxy = (meg_a * np.conj(pd_a)[:, None, :]).mean(0)
    sxx = (np.abs(meg_a) ** 2).mean(0)
    syy = (np.abs(pd_a) ** 2).mean(0)
    return np.abs(sxy) ** 2 / (sxx * syy[None, :])


# ------------------------------------------------------------ sensor selection
def fourier_at(x, fs, freq, pad="nextpow2"):
    """Hanning-tapered Fourier coefficient nearest to `freq`, along the last axis.

    Mirrors FieldTrip mtmfft with taper='hanning', pad='nextpow2'.
    """
    n = x.shape[-1]
    nfft = int(2 ** np.ceil(np.log2(n))) if pad == "nextpow2" else n
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    k = np.argmin(np.abs(freqs - freq))
    return np.fft.rfft(x * np.hanning(n), n=nfft, axis=-1)[..., k]


def _zcoh(sP, sX, sY, n):
    """Bias-corrected Fisher z of coherency magnitude, from summed terms."""
    coh = np.abs(sP) / np.sqrt(sX * sY)
    return np.arctanh(np.clip(coh, 0, 1 - 1e-12)) - 1 / (2 * n - 2)


def zcoh_permutation(Fm_a, Fp_a, Fm_b, Fp_b, n_perm=5000, seed=0, batch=500):
    """Is MEG-photodiode coherence higher in group A than in group B?

    Fm_* : (trials, sensors) MEG Fourier coefficients
    Fp_* : (trials,) photodiode Fourier coefficients

    Statistic per sensor (as ft_statfun_indepsamplesZcoh):
        Z = (z_A - z_B) / sqrt(1/(2nA-2) + 1/(2nB-2)),
        z = atanh(|coherency|) - 1/(2n-2)
    Null distribution from shuffling trials between groups.

    Returns Z (sensors,) and right-sided Monte Carlo p (sensors,).
    """
    rng = np.random.default_rng(seed)
    nA, nB = len(Fm_a), len(Fm_b)
    Fm = np.concatenate([Fm_a, Fm_b])
    Fp = np.concatenate([Fp_a, Fp_b])
    P = Fm * np.conj(Fp)[:, None]           # (n, sensors)
    X = np.abs(Fm) ** 2
    Y = np.abs(Fp) ** 2
    tP, tX, tY = P.sum(0), X.sum(0), Y.sum(0)
    denom = np.sqrt(1 / (2 * nA - 2) + 1 / (2 * nB - 2))

    def stat(masks):                        # masks: (k, n) of 0/1 for group A
        sP, sX, sY = masks @ P, masks @ X, (masks @ Y)[:, None]
        zA = _zcoh(sP, sX, sY, nA)
        zB = _zcoh(tP - sP, tX - sX, tY - sY, nB)
        return (zA - zB) / denom

    obs = np.zeros((1, nA + nB))
    obs[0, :nA] = 1
    Z = stat(obs)[0]

    exceed = np.zeros_like(Z)
    for start in range(0, n_perm, batch):
        k = min(batch, n_perm - start)
        masks = np.zeros((k, nA + nB))
        for i in range(k):
            masks[i, rng.permutation(nA + nB)[:nA]] = 1
        exceed += (stat(masks) >= Z).sum(0)
    p = (exceed + 1) / (n_perm + 1)
    return Z, p


def equalise(idx_a, idx_b, rng):
    """Randomly drop trials so both index arrays have the same length."""
    n = min(len(idx_a), len(idx_b))
    return np.sort(rng.choice(idx_a, n, replace=False)), np.sort(rng.choice(idx_b, n, replace=False))
