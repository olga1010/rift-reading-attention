"""Is attention to the upcoming word tied to the saccade or to fixation onset?
Checks of script 02's alignment index, a better-founded "clock" test, and a
cleaner Figure 2.

Why: script 02's alignment index compares duration bins only over the time
points they share, which is short after skipping the sensory response to
landing, and it counts level differences between bins as misalignment.

Main test, the clock test (riftlib.saccade.clock_test): for every sample from
`skip` after fixation onset to the next saccade, a single-trial tagging
response is computed (MEG-photodiode phase consistency). Under 5-fold
cross-validation over trials, it asks which clock predicts that response
better: time since fixation onset, or time until the next saccade.
dR2 > 0: the saccade clock wins (attention shift tied to the eye movement).
dR2 < 0: the fixation clock wins.

Validated on synthetic data (15 subjects each, with a sensory response at
landing): saccade-locked rise dR2 +0.13 (15/15 subjects > 0); fixation-locked
rise -0.18 (0/15); no rise or a level difference between short and long
fixations: near 0 from a 120 ms skip on. With an 80 ms skip, the tail of the
landing response still shows up as fixation-locked. Read the skip series
together: a real presaccadic effect stays positive or grows as the skip
increases; the landing response gives negatives that shrink toward 0.

Checks:
1. Clock test at skip 80 / 100 / 120 / 140 ms, with 10 and 20 ms time bins.
2. Script 02's alignment index against each subject's own shuffle null
   (trials randomly reassigned between duration bins).
3. Every test repeated without subjects tagged on 2 sensors or fewer.
4. Cleaner Figure 2: time points where >= 90% of trials contribute, smoothed.

Outputs in <derivatives>/alignment_checks/:
    clock_test.csv     per subject x skip x bin size
    index_shuffle.csv  per subject: alignment index vs shuffle null
    summary.txt        group results, readable
    fig2_clean.png     cleaner Figure 2

Usage:
    python scripts/03_alignment_checks.py
    python scripts/03_alignment_checks.py --subjects b4be --n-perm 500 --n-shuffle 50
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from riftlib.coherence import equalise
from riftlib.io import list_subjects
from riftlib.saccade import alignment_index, bin_curves, clock_test, duration_bins, prepare_subject

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom")

DEFAULTS = {
    "alpha": 0.01,
    "n_perm": 2000,               # sensor selection (same as script 02, same seed -> same sensors)
    "pd_min": 0.005,
    "edge": 0.42,
    "fix_grid": [0.0, 0.42],
    "sac_grid": [-0.35, 0.0],
    "min_valid": 0.8,
    "skips": [0.08, 0.10, 0.12, 0.14],
    "bin_ms": [10, 20],
    "main_skip": 0.12,
    "main_bin_ms": 10,
    "n_folds": 5,
    "index_skip": 0.10,           # script 02's setting
    "index_bins": 2,
    "n_shuffle": 200,
    "weak_max_sensors": 2,
    "fig_min_valid": 0.9,
    "fig_min_subjects": 0.8,      # group curve drawn where >= 80% of subjects have data
    "fig_smooth_ms": 15,
    "seed": 2023,
}


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def run_subject(subj, cfg, rc):
    prep = prepare_subject(resolve(cfg["paths"]["raw"]), subj, cfg, rc)
    if prep is None:
        return None
    fs = prep["fs"]
    fix_grid = np.arange(round(rc["fix_grid"][0] * fs), round(rc["fix_grid"][1] * fs) + 1)
    sac_grid = np.arange(round(rc["sac_grid"][0] * fs), round(rc["sac_grid"][1] * fs) + 1)
    seed = rc["seed"] + sum(map(ord, subj))          # reproducible per subject
    out = {"n_sensors": prep["n_sensors"], "n_trials": len(prep["pre"])}

    # --- 1) clock test, all pre-target trials
    out["clock"] = [{"skip_ms": round(sk * 1000), "bin_ms": bm,
                     "dR2": clock_test(prep, prep["pre"], sk, bm, rc["n_folds"], seed=seed)}
                    for sk in rc["skips"] for bm in rc["bin_ms"]]

    # --- 2) script 02's alignment index against a within-subject shuffle null
    def index(bins):
        cf, cs = zip(*(bin_curves(prep, b, fix_grid, sac_grid, rc["index_skip"], rc["min_valid"])
                       for b in bins))
        return alignment_index(np.array(cf), np.array(cs))

    bins = duration_bins(prep, rc["index_bins"], np.random.default_rng(seed))
    obs = index(bins)
    rng = np.random.default_rng(seed + 1)
    pool, sizes = np.concatenate(bins), [len(b) for b in bins]
    null = np.array([index([np.sort(b) for b in np.split(rng.permutation(pool), np.cumsum(sizes)[:-1])])
                     for _ in range(rc["n_shuffle"])])
    null = null[~np.isnan(null)]
    out["index"] = {"observed": obs,
                    "null_mean": null.mean() if len(null) else np.nan,
                    "null_sd": null.std(ddof=1) if len(null) > 1 else np.nan,
                    "percentile": 100 * np.mean(null < obs) if len(null) and not np.isnan(obs) else np.nan}

    # --- 4) curves for the clean figure
    fb = [bin_curves(prep, b, fix_grid, sac_grid, 0.0, rc["fig_min_valid"]) for b in bins]
    pre_eq, post_eq = equalise(prep["pre"], prep["post"], np.random.default_rng(seed + 2))
    out["fig"] = {
        "fix": np.array([c[0] for c in fb]), "sac": np.array([c[1] for c in fb]),
        "pre": bin_curves(prep, pre_eq, fix_grid, sac_grid, 0.0, rc["fig_min_valid"])[1],
        "post": bin_curves(prep, post_eq, fix_grid, sac_grid, 0.0, rc["fig_min_valid"])[1],
        "bin_dur": [prep["meta"].loc[b, "fix_dur"].mean() / 1000 for b in bins],
        "fix_t": fix_grid / fs, "sac_t": sac_grid / fs,
    }
    return out


def group_test(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return {"n": len(x), "mean": np.nan, "n_pos": 0, "t": np.nan, "p": np.nan, "p_wilcoxon": np.nan}
    t, p = stats.ttest_1samp(x, 0)
    return {"n": len(x), "mean": x.mean(), "n_pos": int((x > 0).sum()), "t": t, "p": p,
            "p_wilcoxon": stats.wilcoxon(x)[1]}


def fmt(g, digits=4):
    return (f"mean {g['mean']:+.{digits}f}, {g['n_pos']} of {g['n']} > 0, "
            f"t({g['n'] - 1}) = {g['t']:.2f}, p = {g['p']:.4f} (Wilcoxon p = {g['p_wilcoxon']:.4f})")


def smooth(y, n):
    """NaN-aware moving average over n samples."""
    if n <= 1:
        return y
    k = np.ones(n)
    ok = ~np.isnan(y)
    num = np.convolve(np.where(ok, y, 0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


def make_figure(figdata, rc, path):
    subs = list(figdata)
    fix_t, sac_t = figdata[subs[0]]["fix_t"], figdata[subs[0]]["sac_t"]
    n_sm = max(1, int(round(rc["fig_smooth_ms"] / ((fix_t[1] - fix_t[0]) * 1000))))
    F = np.stack([figdata[s]["fix"] for s in subs])
    S = np.stack([figdata[s]["sac"] for s in subs])
    D = np.array([figdata[s]["bin_dur"] for s in subs]).mean(0)
    nb = F.shape[1]
    colours = plt.cm.viridis(np.linspace(0.15, 0.85, nb))

    def band(ax, t, m, colour, label):
        # Each subject's curve ends at a different time; draw the group curve
        # only where enough subjects contribute, or the edges average over the
        # few slowest (or fastest) readers.
        n = np.sum(~np.isnan(m), 0)
        enough = n >= rc["fig_min_subjects"] * m.shape[0]
        mu = smooth(np.nanmean(m, 0), n_sm)
        with np.errstate(invalid="ignore", divide="ignore"):
            se = smooth(np.nanstd(m, 0, ddof=1) / np.sqrt(n), n_sm)
        mu[~enough] = np.nan
        se[~enough] = np.nan
        ax.plot(t, mu, color=colour, label=label)
        ax.fill_between(t, mu - se, mu + se, color=colour, alpha=0.18, lw=0)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for b in range(nb):
        lab = f"{D[b] * 1000:.0f} ms fixations"
        band(ax[0], fix_t, F[:, b], colours[b], lab)
        ax[0].axvline(D[b], color=colours[b], ls=":", lw=1)
        band(ax[1], sac_t, S[:, b], colours[b], lab)
        ax[1].axvline(-D[b], color=colours[b], ls=":", lw=1)
    band(ax[2], sac_t, np.stack([figdata[s]["pre"] for s in subs]), "C3", "target ahead (pre-target)")
    band(ax[2], sac_t, np.stack([figdata[s]["post"] for s in subs]), "C0", "target behind (post-target)")
    ax[0].axvspan(0, rc["main_skip"], color="0.93", zorder=0)
    ax[0].set(title="A. Aligned to fixation onset", xlabel="Time from fixation onset (s)",
              ylabel="60 Hz coherence with the target")
    ax[1].set(title="B. Aligned to the next saccade", xlabel="Time to saccade onset (s)")
    ax[2].set(title="C. Target ahead vs behind", xlabel="Time to saccade onset (s)")
    for a in ax:
        a.axhline(0, color="0.7", lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01,
             f"n = {len(subs)}. Mean +/- SEM across subjects, shown where >= "
             f"{int(rc['fig_min_subjects'] * 100)}% of subjects contribute; per subject, time points where >= "
             f"{int(rc['fig_min_valid'] * 100)}% of trials contribute; {rc['fig_smooth_ms']} ms smoothing. "
             "Only samples within the current fixation. Dotted: mean saccade (A) / fixation onset (B) per bin. "
             "Grey: landing response, excluded from the clock test.", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--n-perm", type=int)
    ap.add_argument("--n-shuffle", type=int)
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw fig2_clean.png from saved curves, without rerunning the analysis")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    rc = {**DEFAULTS, **(cfg.get("alignment_checks") or {})}
    if args.n_perm:
        rc["n_perm"] = args.n_perm
    if args.n_shuffle:
        rc["n_shuffle"] = args.n_shuffle

    raw = resolve(cfg["paths"]["raw"])
    subjects = args.subjects or list_subjects(raw, cfg["data"]["wordon_suffix"])
    outdir = resolve(cfg["paths"]["derivatives"]) / "alignment_checks"
    outdir.mkdir(parents=True, exist_ok=True)
    curves_file = outdir / "fig2_curves.pkl"

    if args.figure_only:
        if not curves_file.exists():
            print(f"No saved curves at {curves_file}; run the full script once first.")
            return
        figdata = pd.read_pickle(curves_file)
        make_figure(figdata, rc, outdir / "fig2_clean.png")
        print(f"Saved {outdir / 'fig2_clean.png'}")
        return

    clock_rows, index_rows, figdata = [], [], {}
    for subj in subjects:
        print(f"[{subj}] ...", flush=True)
        r = run_subject(subj, cfg, rc)
        if r is None:
            print(f"[{subj}] no tagging sensors, skipped")
            continue
        for row in r["clock"]:
            clock_rows.append({"subject": subj, "n_sensors": r["n_sensors"], "n_trials": r["n_trials"], **row})
        index_rows.append({"subject": subj, "n_sensors": r["n_sensors"], **r["index"]})
        figdata[subj] = r["fig"]
        main = [c for c in r["clock"] if c["skip_ms"] == round(rc["main_skip"] * 1000)
                and c["bin_ms"] == rc["main_bin_ms"]][0]
        print(f"[{subj}] {r['n_sensors']} sensors; clock test dR2 {main['dR2']:+.4f}; "
              f"index {r['index']['observed']:.2f} (shuffle null {r['index']['null_mean']:.2f})")

    if not clock_rows:
        print("No subjects with tagging sensors.")
        return
    C = pd.DataFrame(clock_rows)
    I = pd.DataFrame(index_rows)
    I["excess"] = I["observed"] - I["null_mean"]
    C.to_csv(outdir / "clock_test.csv", index=False)
    I.to_csv(outdir / "index_shuffle.csv", index=False)

    weak = rc["weak_max_sensors"]
    subsets = [("all subjects", lambda d: d),
               (f"without subjects tagged on <= {weak} sensors", lambda d: d[d["n_sensors"] > weak])]

    lines = [f"Subjects with tagging sensors: {C['subject'].nunique()}", ""]
    lines.append(f"1) Clock test, main setting (skip {rc['main_skip'] * 1000:.0f} ms, "
                 f"{rc['main_bin_ms']} ms bins). dR2 > 0: saccade clock predicts better.")
    m = C[(C["skip_ms"] == round(rc["main_skip"] * 1000)) & (C["bin_ms"] == rc["main_bin_ms"])]
    for name, f in subsets:
        lines.append(f"   {name}: {fmt(group_test(f(m)['dR2']))}")
    lines += ["", "   Across start points (all subjects). A presaccadic effect stays positive or grows",
              "   with a later start; the tail of the landing response gives negatives that shrink:"]
    for (sk, bm), d in C.groupby(["skip_ms", "bin_ms"]):
        lines.append(f"   skip {sk:>3} ms, {bm} ms bins: {fmt(group_test(d['dR2']))}")
    lines += ["", f"2) Script 02 alignment index (skip {rc['index_skip'] * 1000:.0f} ms, {rc['index_bins']} bins) "
              f"vs each subject's shuffle null ({rc['n_shuffle']} shuffles)"]
    for name, f in subsets:
        d = f(I)
        lines.append(f"   {name}: observed {fmt(group_test(d['observed']), 2)}")
        lines.append(f"   {' ' * len(name)}  observed minus null mean {fmt(group_test(d['excess']), 2)}")
        lines.append(f"   {' ' * len(name)}  subjects above their null 95th / below 5th percentile: "
                     f"{int((d['percentile'] > 95).sum())} / {int((d['percentile'] < 5).sum())}")
    report = "\n".join(lines)
    print("\n" + report)
    (outdir / "summary.txt").write_text(report + "\n")

    pd.to_pickle(figdata, curves_file)
    make_figure(figdata, rc, outdir / "fig2_clean.png")
    print(f"Saved {outdir / 'fig2_clean.png'}")


if __name__ == "__main__":
    main()