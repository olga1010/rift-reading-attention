"""Figure 2: is attention to the upcoming word locked to the eye movement
or to fixation onset?

Rhythmic-sampling accounts (Landau & Fries 2012; Fiebelkorn & Kastner 2019)
predict that attention alternates between sampling the current location and
shifting to the next one, with the shift tied to the upcoming saccade.
During natural reading the target word is tagged at 60 Hz throughout, so the
RIFT response to it tracks attention to the next word while the eyes are
still on the pre-target word.

Per subject:
1. Sensor selection without bias toward any condition: 60 Hz coherence at
   all first-pass word fixations pooled vs the no-flicker baseline.
2. Pre-target fixations whose next saccade goes to the target
   (first pass, NextOrder == 1), split into short / long fixations
   (equal trial counts).
3. Coherence using only data from the current fixation (samples before
   fixation onset and after the next saccade are censored), aligned to
   fixation onset and to the next saccade.
4. Control: post-target fixations (target behind, NextOrder == 1).

Group tests:
- Alignment index on the late part of each fixation (from 100 ms after
  landing, skipping the sensory response to the target's jump closer):
  > 0 means the bins overlap better when aligned to the saccade.
- Target ahead vs behind in the 150 ms before the saccade.

See scripts/03_alignment_checks.py for robustness checks of the index.

Usage:
    python scripts/02_saccade_locking.py
    python scripts/02_saccade_locking.py --subjects b4be --n-perm 500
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
from riftlib.saccade import alignment_index, bin_curves, duration_bins, prepare_subject

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom")

DEFAULTS = {
    "alpha": 0.01,
    "n_perm": 2000,
    "pd_min": 0.005,
    "n_bins": 2,                  # short vs long fixations
    "skip_after_fixation": 0.10,  # s; the alignment test ignores the first 100 ms of each fixation
    "edge": 0.42,                 # s; ignore samples closer than this to the epoch edges (filter ringing)
    "fix_grid": [0.0, 0.42],      # s from fixation onset
    "sac_grid": [-0.35, 0.0],     # s from next saccade onset
    "min_valid": 0.8,             # use a time point only if >= 80% of a bin's trials contribute
    "pre_sac_window": [-0.15, 0.0],
    "seed": 2023,
}


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def grids(rc, fs):
    fix_grid = np.arange(round(rc["fix_grid"][0] * fs), round(rc["fix_grid"][1] * fs) + 1)
    sac_grid = np.arange(round(rc["sac_grid"][0] * fs), round(rc["sac_grid"][1] * fs) + 1)
    return fix_grid, sac_grid


def run_subject(subj, cfg, rc, rng):
    prep = prepare_subject(resolve(cfg["paths"]["raw"]), subj, cfg, rc)
    if prep is None:
        return {"subject": subj, "n_sensors": 0, "excluded": "no tagging sensors"}, None
    fs = prep["fs"]
    fix_grid, sac_grid = grids(rc, fs)

    bins = duration_bins(prep, rc["n_bins"], rng)
    out = {"fix": [], "sac": [], "fix_late": [], "sac_late": [], "bin_dur": []}
    for b in bins:
        cf, cs = bin_curves(prep, b, fix_grid, sac_grid, 0.0, rc["min_valid"])
        out["fix"].append(cf)
        out["sac"].append(cs)
        cf, cs = bin_curves(prep, b, fix_grid, sac_grid, rc["skip_after_fixation"], rc["min_valid"])
        out["fix_late"].append(cf)
        out["sac_late"].append(cs)
        out["bin_dur"].append(prep["meta"].loc[b, "fix_dur"].mean() / 1000)

    pre_eq, post_eq = equalise(prep["pre"], prep["post"], rng)
    _, out["sac_pre"] = bin_curves(prep, pre_eq, fix_grid, sac_grid, 0.0, rc["min_valid"])
    _, out["sac_post"] = bin_curves(prep, post_eq, fix_grid, sac_grid, 0.0, rc["min_valid"])
    w = (sac_grid >= rc["pre_sac_window"][0] * fs) & (sac_grid <= rc["pre_sac_window"][1] * fs)

    row = {
        "subject": subj, "n_sensors": prep["n_sensors"], "excluded": "",
        "n_pre": len(prep["pre"]), "n_post": len(prep["post"]), "n_per_bin": len(bins[0]),
        "bin_mean_fix_ms": " ".join(f"{d * 1000:.0f}" for d in out["bin_dur"]),
        "coh_pre_presaccade": np.nanmean(out["sac_pre"][w]),
        "coh_post_presaccade": np.nanmean(out["sac_post"][w]),
        "alignment_index": alignment_index(np.array(out["fix_late"]), np.array(out["sac_late"])),
    }
    out["fix_t"], out["sac_t"] = fix_grid / fs, sac_grid / fs
    return row, out


def halfmax_onset(t, y, base_n=40):
    """Time at which y first reaches halfway between its start and its maximum."""
    ok = ~np.isnan(y)
    t, y = t[ok], y[ok]
    if len(y) <= base_n + 1:
        return np.nan
    base = y[:base_n].mean()
    thr = base + 0.5 * (y.max() - base)
    above = np.flatnonzero((y >= thr) & (np.arange(len(y)) >= base_n))
    return t[above[0]] if len(above) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--n-perm", type=int)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    rc = {**DEFAULTS, **(cfg.get("saccade_locking") or {})}
    if args.n_perm:
        rc["n_perm"] = args.n_perm
    rng = np.random.default_rng(rc["seed"])

    raw = resolve(cfg["paths"]["raw"])
    subjects = args.subjects or list_subjects(raw, cfg["data"]["wordon_suffix"])
    outdir = resolve(cfg["paths"]["derivatives"]) / "saccade_locking"
    outdir.mkdir(parents=True, exist_ok=True)

    rows, res = [], {}
    for subj in subjects:
        print(f"[{subj}] ...", flush=True)
        row, r = run_subject(subj, cfg, rc, rng)
        rows.append(row)
        if r is None:
            print(f"[{subj}] excluded: {row['excluded']}")
            continue
        res[subj] = r
        print(f"[{subj}] {row['n_sensors']} sensors, {row['n_per_bin']} trials/bin, "
              f"bin fixations {row['bin_mean_fix_ms']} ms")

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "per_subject.csv", index=False)
    subs = list(res)
    if not subs:
        print("No subjects left.")
        return
    nb = rc["n_bins"]
    fix_t, sac_t = res[subs[0]]["fix_t"], res[subs[0]]["sac_t"]
    G_fix = np.stack([res[s]["fix"] for s in subs])        # (subj, bin, time)
    G_sac = np.stack([res[s]["sac"] for s in subs])
    L_fix = np.stack([res[s]["fix_late"] for s in subs])
    L_sac = np.stack([res[s]["sac_late"] for s in subs])
    D = np.array([res[s]["bin_dur"] for s in subs])

    g = df[df["excluded"] == ""]
    idx = g["alignment_index"].to_numpy(dtype=float)
    lines = [
        f"Subjects: {len(subs)} of {len(df)}",
        f"Alignment test uses samples from {rc['skip_after_fixation'] * 1000:.0f} ms after "
        f"fixation onset to the next saccade; {nb} fixation-duration bins",
        f"Alignment index (>0: locked to the saccade, <0: locked to fixation onset): "
        f"mean {np.nanmean(idx):.2f}, {np.sum(idx > 0)} of {np.sum(~np.isnan(idx))} subjects > 0",
    ]
    ok = idx[~np.isnan(idx)]
    if len(ok) >= 3:
        t, pt = stats.ttest_1samp(ok, 0)
        lines.append(f"  one-sample t({len(ok) - 1}) = {t:.2f}, p = {pt:.4f}; "
                     f"Wilcoxon p = {stats.wilcoxon(ok)[1]:.4f}")
    lat = [halfmax_onset(fix_t, np.nanmean(G_fix[:, b], 0)) for b in range(nb)]
    lines.append("Descriptive half-max onset per bin (fixation-locked): "
                 + ", ".join(f"{l * 1000:.0f} ms" for l in lat)
                 + "  | bin mean fixation: " + ", ".join(f"{d * 1000:.0f} ms" for d in D.mean(0)))
    if len(g) >= 3:
        t, pt = stats.ttest_rel(g["coh_pre_presaccade"], g["coh_post_presaccade"])
        lines.append(f"Before the saccade, target ahead vs behind: "
                     f"{g['coh_pre_presaccade'].mean():.4f} vs {g['coh_post_presaccade'].mean():.4f}, "
                     f"paired t({len(g) - 1}) = {t:.2f}, p = {pt:.4f}")
    report = "\n".join(lines)
    print("\n" + report)
    (outdir / "group_stats.txt").write_text(report + "\n")

    # --- figure
    colours = plt.cm.viridis(np.linspace(0.15, 0.85, nb))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for b in range(nb):
        lab = f"{D.mean(0)[b] * 1000:.0f} ms fixations"
        ax[0].plot(fix_t, np.nanmean(G_fix[:, b], 0), color=colours[b], label=lab)
        ax[0].axvline(D.mean(0)[b], color=colours[b], ls=":", lw=1)
        ax[1].plot(sac_t, np.nanmean(G_sac[:, b], 0), color=colours[b], label=lab)
        ax[1].axvline(-D.mean(0)[b], color=colours[b], ls=":", lw=1)
    ax[0].axvspan(0, rc["skip_after_fixation"], color="0.92", zorder=0)
    ax[0].set(title="Aligned to fixation onset", xlabel="Time from fixation onset (s)",
              ylabel="60 Hz coherence with the target")
    ax[1].set(title="Aligned to the next saccade", xlabel="Time to saccade onset (s)")
    ax[0].legend(frameon=False, fontsize=8)
    for name, colour, lab in [("sac_pre", "C3", "target ahead (pre-target)"),
                              ("sac_post", "C0", "target behind (post-target)")]:
        m = np.stack([res[s][name] for s in subs])
        mu = np.nanmean(m, 0)
        se = np.nanstd(m, 0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.zeros_like(mu)
        ax[2].plot(sac_t, mu, color=colour, label=lab)
        ax[2].fill_between(sac_t, mu - se, mu + se, color=colour, alpha=0.2)
    ax[2].set(title="Ahead vs behind", xlabel="Time to saccade onset (s)")
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "Dotted lines: mean saccade (left) or fixation onset (middle) per bin. "
             "Only samples within the current fixation are used. Grey: sensory response to landing, "
             "excluded from the alignment test.", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(outdir / "fig2_saccade_locking.png", dpi=200)
    np.savez(outdir / "curves.npz", subjects=subs, fix_t=fix_t, sac_t=sac_t,
             fix=G_fix, sac=G_sac, fix_late=L_fix, sac_late=L_sac, bin_dur=D)
    print(f"Saved {outdir / 'fig2_saccade_locking.png'}")


if __name__ == "__main__":
    main()
