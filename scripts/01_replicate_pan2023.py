"""Figure 0: replicate Pan et al. (2023, eLife) in Python.

Follows their own analysis code step by step
(github.com/yalipan666/Semantic, Analyse_codes/TaggingResponse_Coh_sv.m):

1. Photodiode (MISC004): drop trials with no signal (max < 0.005),
   z-score the rest per trial.
2. Sensor selection, per subject: for each of 52 occipital planar
   gradiometers (OccipSens_full.mat), test whether 60 Hz coherence with the
   photodiode is higher at first-pass pre-target fixations than in the
   no-flicker baseline (whole-epoch FFT, Fisher-z coherence statistic,
   5000 permutations, right-sided, p < .01).
3. Pre-target trials (all, not only first-pass), incongruent (11) vs
   congruent (12), equal trial counts. Time-resolved coherence
   (55-65 Hz band-pass + Hilbert), averaged over the selected sensors and
   over 0 .. shortest fixation among the trials used.
4. Subjects are excluded if no sensor is selected or either condition has
   fewer than 40 trials. Paired t-test across subjects.
   Pan et al. report weaker tagging for incongruent than congruent.

Usage (from anywhere):
    python scripts/01_replicate_pan2023.py                                  # all subjects
    python scripts/01_replicate_pan2023.py --subjects b4be --n-perm 500     # quick test
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from riftlib.coherence import (analytic, coherence, equalise, fourier_at, photodiode_ok,
                               zcoh_permutation, zscore_trials)
from riftlib.io import list_subjects, load_subject
from riftlib.sensors import OCCIP_SENS

ROOT = Path(__file__).resolve().parents[1]


# Defaults; override any of these under `replication:` in config.yaml
DEFAULTS = {
    "alpha": 0.01,
    "n_perm": 5000,
    "pd_min": 0.005,
    "incongruent_code": 11,
    "congruent_code": 12,
    "min_trials": 40,
    "seed": 2023,
    # quality flags (do not exclude anyone; Pan et al.'s rules above do that)
    "qc_min_signal_to_baseline": 3.0,   # best-sensor coherence, reading / no-flicker baseline
    "qc_max_pct_dropped": 10.0,         # % trials dropped for no photodiode signal
}


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def run_subject(subj, cfg, rc, rng):
    fs = cfg["data"]["sfreq"]
    band = cfg["tagging"]["band"]
    f_tag = cfg["tagging"]["freq"]
    pd_name = cfg["data"]["photodiode"]

    s = load_subject(resolve(cfg["paths"]["raw"]), subj, cfg, picks=OCCIP_SENS + [pd_name])
    labels, times, meta = s["labels"], s["times"], s["meta"]
    meg_idx = [i for i, l in enumerate(labels) if l != pd_name]
    pd_idx = labels.index(pd_name)
    sensors = [labels[i] for i in meg_idx]
    row = {"subject": subj, "n_sensors_available": len(sensors)}

    # --- 1) photodiode: drop trials without signal, z-score the rest
    X = s["X"]
    keep = photodiode_ok(X[:, pd_idx], rc["pd_min"])
    X, meta = X[keep], meta[keep].reset_index(drop=True)
    X[:, pd_idx] = zscore_trials(X[:, pd_idx])
    row["n_dropped_no_pd"] = int((~keep).sum())

    # --- 2) sensor selection: first-pass pre-target vs baseline, whole-epoch FFT
    sel = np.flatnonzero(((meta["loc2targ"] == -1) & (meta["FirstPassFix"] == 1)).to_numpy())
    F = fourier_at(X[sel], fs, f_tag)                 # (trials, channels)
    Fb = fourier_at(s["X_bl"], fs, f_tag)
    _, p = zcoh_permutation(F[:, meg_idx], F[:, pd_idx], Fb[:, meg_idx], Fb[:, pd_idx],
                            n_perm=rc["n_perm"], seed=rc["seed"])
    chosen = np.flatnonzero(p < rc["alpha"])
    row.update({"n_selection_trials": len(sel), "n_sensors": len(chosen),
                "sensors": " ".join(sensors[i] for i in np.argsort(p)[: len(chosen)])})

    # --- quality: whole-epoch 60 Hz coherence, reading vs no-flicker baseline
    def coh_fft(Fm, Fp):
        sxy = (Fm * np.conj(Fp)[:, None]).mean(0)
        return np.abs(sxy) ** 2 / ((np.abs(Fm) ** 2).mean(0) * (np.abs(Fp) ** 2).mean())
    coh_read = coh_fft(F[:, meg_idx], F[:, pd_idx])
    coh_base = coh_fft(Fb[:, meg_idx], Fb[:, pd_idx])
    row.update({
        "qc_max_coh_reading": coh_read.max(),
        "qc_best_sensor": sensors[int(np.argmax(coh_read))],
        "qc_max_coh_baseline": coh_base.max(),
        "qc_signal_to_baseline": coh_read.max() / coh_base.max(),
        "qc_pct_dropped_no_pd": 100 * row["n_dropped_no_pd"] / (row["n_dropped_no_pd"] + len(meta)),
    })

    # --- 3) incongruent vs congruent, all pre-target trials, equal counts
    pre = (meta["loc2targ"] == -1).to_numpy()
    cond = meta["SentenceCondition"].to_numpy()
    inc_all = np.flatnonzero(pre & (cond == rc["incongruent_code"]))
    con_all = np.flatnonzero(pre & (cond == rc["congruent_code"]))
    row.update({"n_incongruent_raw": len(inc_all), "n_congruent_raw": len(con_all)})

    too_few = min(len(inc_all), len(con_all)) < rc["min_trials"]
    if len(chosen) == 0 or too_few:
        row["excluded"] = "no tagging sensors" if len(chosen) == 0 else f"< {rc['min_trials']} trials"
        return row, None
    row["excluded"] = ""

    inc, con = equalise(inc_all, con_all, rng)
    meg = analytic(X[:, meg_idx][:, chosen], fs, band)
    pdio = analytic(X[:, pd_idx], fs, band)
    tc_inc = coherence(meg[inc], pdio[inc]).mean(0)   # average over selected sensors
    tc_con = coherence(meg[con], pdio[con]).mean(0)

    # window: 0 .. shortest fixation among the trials used (inclusive, as dsearchn)
    min_fix = meta.loc[np.r_[inc, con], "fix_dur"].min() / 1000
    t0 = np.argmin(np.abs(times - 0))
    t1 = np.argmin(np.abs(times - min_fix))
    win = slice(t0, t1 + 1)

    row.update({"n_per_condition": len(inc), "min_fix_ms": min_fix * 1000,
                "coh_incongruent": tc_inc[win].mean(), "coh_congruent": tc_con[win].mean()})
    return row, {"incongruent": tc_inc, "congruent": tc_con, "times": times}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", help="subject codes (default: all)")
    ap.add_argument("--n-perm", type=int, help="override number of permutations")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    rc = {**DEFAULTS, **(cfg.get("replication") or {})}
    if args.n_perm:
        rc["n_perm"] = args.n_perm
    rng = np.random.default_rng(rc["seed"])

    raw = resolve(cfg["paths"]["raw"])
    subjects = args.subjects or list_subjects(raw, cfg["data"]["wordon_suffix"])
    out = resolve(cfg["paths"]["derivatives"]) / "replication"
    out.mkdir(parents=True, exist_ok=True)

    rows, tcs = [], {}
    for subj in subjects:
        print(f"[{subj}] ...", flush=True)
        row, tc = run_subject(subj, cfg, rc, rng)
        rows.append(row)
        msg = (f"[{subj}] {row['n_sensors']} sensors; trials incong/cong "
               f"{row['n_incongruent_raw']}/{row['n_congruent_raw']}")
        if tc is None:
            msg += f"  -> excluded ({row['excluded']})"
        else:
            tcs[subj] = tc
            msg += (f"; coherence incong {row['coh_incongruent']:.4f} vs "
                    f"cong {row['coh_congruent']:.4f} (0-{row['min_fix_ms']:.0f} ms)")
        print(msg)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_subject.csv", index=False)

    # --- quality report: flags, plus a separate list of poor subjects
    def flags(r):
        f = []
        if r["n_sensors"] == 0:
            f.append("no tagging sensors")
        if min(r["n_incongruent_raw"], r["n_congruent_raw"]) < rc["min_trials"]:
            f.append(f"< {rc['min_trials']} trials in a condition")
        if r["qc_signal_to_baseline"] < rc["qc_min_signal_to_baseline"]:
            f.append(f"weak tagging (reading/baseline < {rc['qc_min_signal_to_baseline']})")
        if r["qc_pct_dropped_no_pd"] > rc["qc_max_pct_dropped"]:
            f.append(f"> {rc['qc_max_pct_dropped']}% trials without photodiode")
        return "; ".join(f)

    df["qc_flags"] = df.apply(flags, axis=1)
    df["qc_status"] = np.where(df["excluded"] != "", "excluded",
                               np.where(df["qc_flags"] != "", "check", "ok"))
    qc_cols = ["subject", "qc_status", "qc_flags", "n_sensors", "qc_best_sensor",
               "qc_max_coh_reading", "qc_max_coh_baseline", "qc_signal_to_baseline",
               "n_incongruent_raw", "n_congruent_raw", "qc_pct_dropped_no_pd"]
    df[qc_cols].to_csv(out / "qc_subjects.csv", index=False)
    poor = df[df["qc_status"] != "ok"]
    (out / "poor_subjects.txt").write_text(
        "".join(f"{r.subject}\t{r.qc_status}\t{r.qc_flags}\n" for r in poor.itertuples())
        or "none\n")
    print(f"\nQuality: {(df['qc_status'] == 'ok').sum()} ok, "
          f"{(df['qc_status'] == 'check').sum()} to check, "
          f"{(df['qc_status'] == 'excluded').sum()} excluded  -> poor_subjects.txt")

    # --- group statistics
    g = df[df["excluded"] == ""]
    lines = [
        f"Subjects with tagging sensors: {(df['n_sensors'] > 0).sum()} of {len(df)} (Pan et al.: 29 of 34)",
        f"Sensors per subject (where any): {df.loc[df['n_sensors'] > 0, 'n_sensors'].mean():.1f} "
        f"+/- {df.loc[df['n_sensors'] > 0, 'n_sensors'].std():.1f} (Pan et al.: 7.9 +/- 4.5)",
        f"Subjects in the condition test: {len(g)}",
    ]
    if len(g) >= 3:
        d = g["coh_incongruent"] - g["coh_congruent"]
        t, pt = stats.ttest_rel(g["coh_incongruent"], g["coh_congruent"])
        lines += [
            f"Incongruent: {g['coh_incongruent'].mean():.4f}  Congruent: {g['coh_congruent'].mean():.4f}",
            f"Difference: {d.mean():.4f}, Cohen's dz {d.mean() / d.std(ddof=1):.2f}",
            f"Paired t({len(g) - 1}) = {t:.2f}, p = {pt:.4f}",
            "Expected (Pan et al.): incongruent < congruent",
        ]
    report = "\n".join(lines)
    print("\n" + report)
    (out / "group_stats.txt").write_text(report + "\n")

    # --- figure
    if len(g) >= 1:
        times = tcs[g["subject"].iloc[0]]["times"]
        keep = np.abs(times) <= 0.4                     # drop filter edge artefacts
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for name, colour in [("congruent", "C0"), ("incongruent", "C3")]:
            m = np.stack([tcs[s][name][keep] for s in g["subject"]])
            mu = m.mean(0)
            se = m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.zeros_like(mu)
            ax[0].plot(times[keep], mu, color=colour, label=name)
            ax[0].fill_between(times[keep], mu - se, mu + se, color=colour, alpha=0.2)
        ax[0].axvline(0, color="k", lw=0.8)
        ax[0].set(xlabel="Time from pre-target fixation onset (s)", ylabel="60 Hz coherence",
                  title="Pre-target fixations")
        ax[0].legend(frameon=False)

        for _, r in g.iterrows():
            ax[1].plot([0, 1], [r["coh_congruent"], r["coh_incongruent"]], color="grey", alpha=0.5)
        ax[1].plot([0, 1], [g["coh_congruent"].mean(), g["coh_incongruent"].mean()],
                   color="k", lw=2, marker="o")
        ax[1].set(xticks=[0, 1], xticklabels=["congruent", "incongruent"], xlim=(-0.3, 1.3),
                  ylabel="Coherence, 0 .. shortest fixation", title=f"n = {len(g)}")
        for a in ax:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "fig0_replication.png", dpi=200)
        print(f"Saved {out / 'fig0_replication.png'}")


if __name__ == "__main__":
    main()
