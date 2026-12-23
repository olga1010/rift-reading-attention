"""Copy the figures and the small result files into the repository.

derivatives/ holds everything the analyses produce and is not tracked by git.
This script copies what the README shows and cites:
    figures/   the figures displayed in the README
    results/   group statistics and per-participant values behind every number

Usage:
    python scripts/04_collect_outputs.py
"""
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

FIGURES = [
    "replication/fig0_replication.png",
    "saccade_locking/fig2_saccade_locking.png",
    "alignment_checks/fig2_clean.png",
]
RESULTS = [
    "replication/group_stats.txt",
    "replication/per_subject.csv",
    "replication/qc_subjects.csv",
    "saccade_locking/group_stats.txt",
    "saccade_locking/per_subject.csv",
    "alignment_checks/summary.txt",
    "alignment_checks/clock_test.csv",
    "alignment_checks/index_shuffle.csv",
]


def main():
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    deriv = Path(cfg["paths"]["derivatives"])
    deriv = deriv if deriv.is_absolute() else ROOT / deriv

    missing = []
    for rel in FIGURES:
        src = deriv / rel
        if src.exists():
            (ROOT / "figures").mkdir(exist_ok=True)
            shutil.copy2(src, ROOT / "figures" / src.name)
        else:
            missing.append(rel)
    for rel in RESULTS:
        src = deriv / rel
        if src.exists():
            dst = ROOT / "results" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            missing.append(rel)

    print(f"Copied {len(FIGURES) + len(RESULTS) - len(missing)} files into figures/ and results/.")
    if missing:
        print("Not found (run the script that makes them first):")
        for m in missing:
            print(f"  {m}")


if __name__ == "__main__":
    main()
