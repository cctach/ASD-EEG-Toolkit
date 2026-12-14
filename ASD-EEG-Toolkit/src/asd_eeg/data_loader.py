"""Read EEG recordings, group labels and epoch feature tables."""

import re
from pathlib import Path

import numpy as np
import pandas as pd


SUPPORTED = {".edf", ".bdf", ".vhdr", ".set", ".fif", ".csv"}


LABEL_COLUMNS = (
    "diagnosis", "diagnostic", "group", "condition", "label", "participant_group"
)


def normalize_group_label(value):
    """Normalize common BIDS ASD/control labels while preserving unknown values."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    token = re.sub(r"[^a-z0-9]+", "", text.lower())
    if token in {"asd", "autism", "autismspectrumdisorder", "patient", "case"}:
        return "ASD"
    if token in {
        "td", "control", "controls", "typicallydeveloping", "typicaldevelopment",
        "healthycontrol", "hc",
    }:
        return "TD"
    return text


def load_participant_labels(input_path: Path, label_column=None):
    """Read participant_id -> group from a BIDS participants.tsv when present."""
    root = input_path if input_path.is_dir() else input_path.parent
    candidates = [root / "participants.tsv"]
    candidates.extend(parent / "participants.tsv" for parent in root.parents)
    participants_path = next((p for p in candidates if p.is_file()), None)
    if participants_path is None:
        return {}, None

    participants = pd.read_csv(participants_path, sep="\t", dtype=str)
    if "participant_id" not in participants.columns:
        return {}, None
    if label_column:
        if label_column not in participants.columns:
            raise ValueError(
                f"participants.tsv has no column {label_column!r}; available columns: "
                f"{list(participants.columns)}"
            )
        selected = label_column
    else:
        by_lower = {str(c).lower(): c for c in participants.columns}
        selected = next((by_lower[c] for c in LABEL_COLUMNS if c in by_lower), None)
    if selected is None:
        return {}, None

    labels = {
        str(row["participant_id"]).strip(): normalize_group_label(row[selected])
        for _, row in participants.iterrows()
    }
    return labels, selected


def _read_brainvision(path: Path):
    """Read BrainVision data, repairing stale renamed-file links if needed."""
    import mne

    try:
        return mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
    except FileNotFoundError:
        # Some exported datasets rename the .vhdr/.eeg/.vmrk triplet without
        # updating DataFile and MarkerFile inside the header. Override the paths
        # in memory to keep the source dataset untouched.
        data_path = path.with_suffix(".eeg")
        marker_path = path.with_suffix(".vmrk")
        if not data_path.is_file():
            raise

        overrides = {"data_fname": data_path.resolve()}
        if marker_path.is_file():
            overrides["marker_fname"] = marker_path.resolve()
        return mne.io.read_raw_brainvision(
            path,
            overrides=overrides,
            preload=True,
            verbose="ERROR",
        )


def read_eeg(path: Path, csv_sfreq=256.0, time_column=None, csv_units="uV"):
    """Read an EEG file and return an MNE Raw object."""
    import mne

    ext = path.suffix.lower()

    if ext == ".edf":
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    elif ext == ".bdf":
        raw = mne.io.read_raw_bdf(path, preload=True, verbose="ERROR")
    elif ext == ".vhdr":
        raw = _read_brainvision(path)
    elif ext == ".set":
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    elif ext == ".fif":
        raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    elif ext == ".csv":
        df = pd.read_csv(path)
        if time_column and time_column in df.columns:
            df = df.drop(columns=[time_column])
        # Keep numeric columns only; user should ensure these are EEG channels.
        df = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
        if df.empty:
            raise ValueError("CSV has no numeric EEG columns.")
        # Unit conversion below needs a writable array with pandas 3.
        data = df.to_numpy(dtype=float, copy=True).T
        # MNE expects volts. Convert microvolts or millivolts to volts.
        unit = csv_units.lower()
        if unit in ("uv", "µv", "microvolt", "microvolts"):
            data *= 1e-6
        elif unit in ("mv", "millivolt", "millivolts"):
            data *= 1e-3
        elif unit in ("v", "volt", "volts"):
            pass
        else:
            raise ValueError("--csv-units must be uV, mV, or V")
        info = mne.create_info(
            ch_names=[str(c) for c in df.columns],
            sfreq=float(csv_sfreq),
            ch_types=["eeg"] * len(df.columns),
        )
        raw = mne.io.RawArray(data, info, verbose="ERROR")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    return raw


METADATA_COLUMNS = {
    "group", "subject", "source_file", "source_relative_path", "epoch_index",
    "epoch_start_seconds", "sampling_rate_hz", "original_sampling_rate_hz",
    "n_channels",
}


def normalize_label(value):
    token = re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())
    if token in {"asd", "autism", "autismspectrumdisorder", "patient", "case"}:
        return 1
    if token in {
        "td", "control", "controls", "typicallydeveloping", "typicaldevelopment",
        "healthycontrol", "hc",
    }:
        return 0
    raise ValueError(f"Cannot map group label {value!r} to ASD or TD.")


def load_feature_table(path, label_column, subject_column):
    frame = pd.read_csv(path)
    missing = {label_column, subject_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Feature CSV is missing required columns: {sorted(missing)}")
    labels = frame[label_column].map(normalize_label).to_numpy(dtype=int)
    subjects = frame[subject_column].astype(str).to_numpy()

    consistency = pd.DataFrame({"subject": subjects, "label": labels}).groupby("subject")["label"].nunique()
    if (consistency > 1).any():
        bad = consistency[consistency > 1].index.tolist()
        raise ValueError(f"Subjects have inconsistent labels: {bad[:5]}")

    excluded = METADATA_COLUMNS | {label_column, subject_column}
    feature_names = [
        column for column in frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if not feature_names:
        raise ValueError("No numeric feature columns were found.")
    X = frame[feature_names].replace([np.inf, -np.inf], np.nan)
    nonempty = ~X.isna().all(axis=0)
    X = X.loc[:, nonempty]
    feature_names = X.columns.tolist()
    return X.to_numpy(dtype=float), labels, subjects, feature_names
