"""Loading the Pan et al. (2023, eLife) FieldTrip epoch files."""
from pathlib import Path

import numpy as np
import pandas as pd
from pymatreader import read_mat


def load_fieldtrip(path, picks=None):
    """Load a FieldTrip epoch .mat file, whatever its variable is called
    (WrdOn files use 'epoch', BL files use 'epoch_BL_Cross').

    picks : list of channel names to keep (in that order); names missing from
        the file are skipped. None keeps all. Selecting channels here keeps
        memory low (all 307 channels x 1000 samples x ~400 epochs is ~1 GB).
    """
    mat = read_mat(str(path))
    key = [k for k in mat if not k.startswith("__")][0]
    d = mat[key]
    labels = list(d["label"])
    if picks is None:
        idx = slice(None)
    else:
        labels = [p for p in picks if p in labels]
        idx = [list(d["label"]).index(p) for p in labels]
    data = np.stack([np.asarray(t)[idx] for t in d["trial"]])  # (epochs, ch, times)
    times = np.asarray(d["time"][0])
    return data, labels, times, d


def list_subjects(raw_dir, wordon_suffix="_WrdOn.mat"):
    """Subject IDs = file prefix 'date_code', e.g. '20210909_b4be' from
    20210909_b4be_WrdOn.mat. The 4-character code alone is not unique."""
    files = sorted(Path(raw_dir).glob(f"*{wordon_suffix}"))
    return [f.name[: -len(wordon_suffix)] for f in files]


def find_file(raw_dir, subject, suffix):
    """Find a subject's file by full prefix ('20210909_b4be') or by code ('b4be')
    when the code is unique."""
    raw_dir = Path(raw_dir)
    exact = raw_dir / f"{subject}{suffix}"
    if exact.exists():
        return exact
    matches = sorted(raw_dir.glob(f"*_{subject}{suffix}"))
    if len(matches) != 1:
        names = ", ".join(m.name for m in matches) or "none"
        raise FileNotFoundError(
            f"Expected 1 file for {subject}{suffix}, found {len(matches)}: {names}. "
            f"Use the full prefix (date_code) as the subject ID.")
    return matches[0]


def load_subject(raw_dir, subject, cfg, picks=None):
    """Return WrdOn data with trial info as a table, plus the BL data."""
    wfile = find_file(raw_dir, subject, cfg["data"]["wordon_suffix"])
    bfile = find_file(raw_dir, subject, cfg["data"]["baseline_suffix"])

    X, labels, times, d = load_fieldtrip(wfile, picks)
    meta = pd.DataFrame(np.asarray(d["trialinfo"]), columns=cfg["trialinfo_columns"])
    Xb, labels_bl, times_bl, _ = load_fieldtrip(bfile, picks)

    return {"X": X, "labels": labels, "times": times, "meta": meta,
            "X_bl": Xb, "labels_bl": labels_bl, "times_bl": times_bl}
