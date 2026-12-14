"""Clean, segment and export EEG recordings with python -m asd_eeg.preprocessing."""

import argparse
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

from .data_loader import SUPPORTED, load_participant_labels, normalize_group_label, read_eeg
from .feature_extraction import extract_epoch_features


def _robust_zscore(values):
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if not np.isfinite(mad) or mad < 1e-15:
        return np.zeros_like(values)
    return 0.6745 * (values - median) / mad


def detect_bad_channels(raw, z_threshold=5.0, min_correlation=0.15):
    """Conservatively flag flat, extreme-variance, or decorrelated EEG channels."""
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(picks) < 2:
        return []
    data = raw.get_data(picks=picks)
    std = np.std(data, axis=1)
    log_var = np.log(np.var(data, axis=1) + 1e-30)
    variance_bad = np.abs(_robust_zscore(log_var)) > z_threshold
    flat_bad = std < 1e-12
    median_signal = np.median(data, axis=0)
    correlations = np.array([
        np.corrcoef(channel, median_signal)[0, 1] if np.std(channel) > 0 else 0.0
        for channel in data
    ])
    correlation_bad = np.nan_to_num(correlations, nan=0.0) < min_correlation
    mask = flat_bad | variance_bad | correlation_bad
    return [raw.ch_names[pick] for pick, bad in zip(picks, mask) if bad]


def run_ica(raw, random_state=97, max_components=20, max_exclude=3):
    """Fit ICA on EEG and conservatively remove EOG/high-kurtosis components."""
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    if len(picks) < 3:
        return []
    n_components = min(max_components, len(picks) - 1)
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method="fastica",
        random_state=random_state,
        max_iter="auto",
        verbose="ERROR",
    )
    ica.fit(raw, picks=picks, reject_by_annotation=True, verbose="ERROR")

    excluded = set()
    eog_picks = mne.pick_types(raw.info, eog=True, exclude=[])
    if len(eog_picks):
        try:
            eog_indices, _ = ica.find_bads_eog(raw, verbose="ERROR")
            excluded.update(eog_indices[:max_exclude])
        except Exception:
            pass

    # A conservative fallback for datasets without an EOG channel. Only very
    # heavy-tailed components are removed; ordinary neural components remain.
    sources = ica.get_sources(raw).get_data()
    source_kurtosis = np.abs(kurtosis(sources, axis=1, fisher=True, bias=False))
    for index in np.flatnonzero(source_kurtosis > 15.0):
        if len(excluded) >= max_exclude:
            break
        excluded.add(int(index))
    ica.exclude = sorted(excluded)[:max_exclude]
    if ica.exclude:
        ica.apply(raw, verbose="ERROR")
    return ica.exclude


def preprocess(raw, l_freq=1.0, h_freq=45.0, notch=60.0,
               target_sfreq=256.0, average_reference=True,
               auto_bad_channels=True, bad_z_threshold=5.0,
               bad_min_correlation=0.15, use_ica=True, ica_random_state=97):
    """Filter, repair bad EEG channels, run ICA, reference, and resample."""
    # BrainVision headers frequently describe every channel as EEG. Correct
    # obvious auxiliary channels by name before selecting EEG channels.
    inferred_types = {}
    type_patterns = {
        "eog": re.compile(r"(^|[-_ ])eog($|[-_ ]|\d)", re.I),
        "ecg": re.compile(r"(^|[-_ ])ecg($|[-_ ]|\d)", re.I),
        "emg": re.compile(r"(^|[-_ ])emg($|[-_ ]|\d)", re.I),
        "stim": re.compile(r"status|trigger|stim", re.I),
    }
    for name in raw.ch_names:
        for channel_type, pattern in type_patterns.items():
            if pattern.search(name):
                inferred_types[name] = channel_type
                break
    if inferred_types:
        raw.set_channel_types(
            inferred_types, on_unit_change="ignore", verbose="ERROR"
        )

    # Prefer channels already marked EEG. For files with generic channel types,
    # retain plausible signal channels and mark them as EEG.
    eeg_picks = mne.pick_types(
        raw.info, eeg=True, eog=False, ecg=False, stim=False,
        misc=False, exclude=[]
    )
    if len(eeg_picks) == 0:
        bad_names = re.compile(r"(status|trigger|stim|eog|ecg|emg|resp)", re.I)
        keep = [i for i, name in enumerate(raw.ch_names) if not bad_names.search(name)]
        if not keep:
            raise ValueError("No EEG-like channels found.")
        raw.pick(keep)
        raw.set_channel_types(
            {name: "eeg" for name in raw.ch_names},
            on_unit_change="ignore",
            verbose="ERROR",
        )
    # Set a standard montage when channel names match; missing positions are ignored.
    try:
        raw.set_montage("colin27_1020", on_missing="ignore", match_case=False)
    except Exception:
        pass

    nyquist = raw.info["sfreq"] / 2.0
    if h_freq >= nyquist:
        raise ValueError(
            f"h_freq={h_freq} Hz must be below Nyquist frequency ({nyquist:.2f} Hz)."
        )

    filter_picks = mne.pick_types(raw.info, eeg=True, eog=True, exclude=[])
    raw.filter(
        l_freq=l_freq, h_freq=h_freq,
        picks=filter_picks, method="fir", phase="zero", verbose="ERROR"
    )

    # Apply notch only when the requested line frequency lies below Nyquist
    # and inside the retained frequency range.
    if notch and notch < nyquist and notch <= h_freq:
        raw.notch_filter(freqs=[notch], picks=filter_picks, verbose="ERROR")

    detected_bads = []
    if auto_bad_channels:
        detected_bads = detect_bad_channels(
            raw, z_threshold=bad_z_threshold,
            min_correlation=bad_min_correlation,
        )
        raw.info["bads"] = sorted(set(raw.info["bads"]) | set(detected_bads))
        if raw.info["bads"]:
            try:
                raw.interpolate_bads(reset_bads=True, verbose="ERROR")
            except Exception:
                # Generic channel names may not have electrode positions.
                # Dropping only the detected channels is safer than retaining
                # channels already identified as unusable.
                if len(raw.ch_names) - len(raw.info["bads"]) < 2:
                    raise ValueError("Too few EEG channels remain after bad-channel detection.")
                raw.drop_channels(raw.info["bads"])
                raw.info["bads"] = []

    ica_excluded = run_ica(raw, random_state=ica_random_state) if use_ica else []

    if average_reference:
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    if target_sfreq and not np.isclose(raw.info["sfreq"], target_sfreq):
        raw.resample(target_sfreq, npad="auto", verbose="ERROR")

    # Downstream feature extraction must use EEG channels only.
    raw.pick(mne.pick_types(raw.info, eeg=True, exclude=[]))
    return raw, {"bad_channels": detected_bads, "ica_components": ica_excluded}


# ==================== 主流程：读取 → 预处理 → 分段 → 提取 → 保存 ====================
def main():
    parser = argparse.ArgumentParser(
        description="Preprocess EEG and extract time/frequency/nonlinear features."
    )
    parser.add_argument("--input", required=True, help="EEG file or directory.")
    parser.add_argument("--output", default="./eeg_output", help="Output directory.")
    parser.add_argument("--epoch-seconds", type=float, default=4.0)
    parser.add_argument("--l-freq", type=float, default=1.0)
    parser.add_argument("--h-freq", type=float, default=45.0)
    parser.add_argument("--notch", type=float, default=60.0)
    parser.add_argument("--target-sfreq", type=float, default=256.0)
    parser.add_argument("--csv-sfreq", type=float, default=256.0)
    parser.add_argument("--time-column", default=None)
    parser.add_argument("--csv-units", choices=["uV", "mV", "V"], default="uV")
    parser.add_argument("--participants-label-column", default=None,
                        help="Column in BIDS participants.tsv containing ASD/TD labels.")
    parser.add_argument("--no-average-reference", action="store_true")
    parser.add_argument("--no-auto-bad-channels", action="store_true")
    parser.add_argument("--bad-z-threshold", type=float, default=5.0)
    parser.add_argument("--bad-min-correlation", type=float, default=0.15)
    parser.add_argument("--no-ica", action="store_true")
    parser.add_argument("--ica-random-state", type=int, default=97)
    parser.add_argument("--min-epoch-ptp-uv", type=float, default=None,
                        help="Optional epoch rejection threshold in microvolts, e.g. 150. Disabled by default.")
    args = parser.parse_args()

    in_path = Path(args.input)
    if in_path.is_file():
        files = [in_path]
    elif in_path.is_dir():
        files = sorted(
            p for p in in_path.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED
        )
    else:
        raise FileNotFoundError(in_path)

    if not files:
        raise FileNotFoundError(f"No supported EEG files found under {in_path}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    participant_labels, detected_label_column = load_participant_labels(
        in_path, args.participants_label_column
    )
    if detected_label_column:
        print(f"Using participants.tsv label column: {detected_label_column}")

    all_rows = []
    logs = []
    for file_path in files:
        try:
            # 读取原始文件，统一为 MNE Raw 对象，信号幅值单位为 V。
            raw = read_eeg(
                file_path,
                csv_sfreq=args.csv_sfreq,
                time_column=args.time_column,
                csv_units=args.csv_units,
            )
            original_sfreq = float(raw.info["sfreq"])
            # 特征提取之前：滤波、坏导联修复、ICA、平均参考和重采样。
            raw, preprocessing_report = preprocess(
                raw,
                l_freq=args.l_freq,
                h_freq=args.h_freq,
                notch=args.notch,
                target_sfreq=args.target_sfreq,
                average_reference=not args.no_average_reference,
                auto_bad_channels=not args.no_auto_bad_channels,
                bad_z_threshold=args.bad_z_threshold,
                bad_min_correlation=args.bad_min_correlation,
                use_ica=not args.no_ica,
                ica_random_state=args.ica_random_state,
            )

            # 按固定长度、无重叠窗口切段，默认每段 4 秒；丢弃受坏注释影响的段。
            duration = args.epoch_seconds
            events = mne.make_fixed_length_events(raw, duration=duration, overlap=0.0)
            epochs = mne.Epochs(
                raw, events, tmin=0,
                tmax=duration - 1.0 / raw.info["sfreq"],
                baseline=None, preload=True,
                reject_by_annotation=True, verbose="ERROR",
            )
            data = epochs.get_data()  # 三维数组：分段数 × 通道数 × 每段采样点数
            channel_names = epochs.ch_names

            subject_match = re.search(r"(sub-[A-Za-z0-9]+)", str(file_path))
            base_subject = (
                subject_match.group(1) if subject_match else file_path.stem
            )
            try:
                relative_file = file_path.relative_to(in_path)
            except ValueError:
                relative_file = Path(file_path.name)
            if in_path.is_dir() and len(relative_file.parts) > 1:
                group = relative_file.parts[0]
            else:
                group = file_path.parent.name
            folder_group = re.sub(r"\s+GROUP$", "", group, flags=re.I).strip()
            group_code = participant_labels.get(base_subject, normalize_group_label(folder_group))
            is_bids_subject = base_subject.startswith("sub-")
            subject = base_subject if is_bids_subject else (
                f"{group_code}_{base_subject}" if group_code else base_subject
            )

            accepted = 0
            for epoch_idx, epoch in enumerate(data):
                # 可选质量控制：任一通道峰峰值超过阈值（µV）就跳过整个分段。
                if args.min_epoch_ptp_uv is not None:
                    ptp_uv = np.ptp(epoch, axis=1) * 1e6
                    if np.any(ptp_uv > args.min_epoch_ptp_uv):
                        continue

                # 特征提取调用入口：每个合格分段生成一行，含 32 × 通道数 个特征。
                row = extract_epoch_features(
                    epoch, float(epochs.info["sfreq"]), channel_names
                )
                # 附加类别、被试、源文件和分段信息；这些元数据不是 EEG 特征。
                row.update({
                    "group": group_code,
                    "subject": subject,
                    "source_file": file_path.name,
                    "source_relative_path": str(relative_file),
                    "epoch_index": int(epoch_idx),
                    "epoch_start_seconds": float(epoch_idx * duration),
                    "sampling_rate_hz": float(epochs.info["sfreq"]),
                    "original_sampling_rate_hz": original_sfreq,
                    "n_channels": int(len(channel_names)),
                })
                all_rows.append(row)
                accepted += 1

            logs.append({
                "file": str(file_path),
                "group": group_code,
                "status": "success",
                "epochs_written": accepted,
                "channels": len(channel_names),
                "original_sfreq": original_sfreq,
                "final_sfreq": float(raw.info["sfreq"]),
                "bad_channels": ";".join(preprocessing_report["bad_channels"]),
                "ica_components": ";".join(
                    str(i) for i in preprocessing_report["ica_components"]
                ),
                "error": "",
            })
            print(f"[OK] {file_path.name}: {accepted} epochs, {len(channel_names)} EEG channels")

        except Exception as exc:
            logs.append({
                "file": str(file_path),
                "status": "error",
                "epochs_written": 0,
                "channels": "",
                "original_sfreq": "",
                "final_sfreq": "",
                "error": repr(exc),
            })
            print(f"[ERROR] {file_path}: {exc}")

    # 保存文件级处理日志，记录成功/失败、保留分段数及预处理报告。
    pd.DataFrame(logs).to_csv(out_dir / "processing_log.csv", index=False)
    if all_rows:
        feature_df = pd.DataFrame(all_rows)
        # 元数据列置前、特征列置后；epoch_features.csv 的每一行对应一个分段，
        # 供后续 mRMR + SVM 或粒球分类脚本读取。
        meta_cols = [
            "group", "subject", "source_file", "source_relative_path",
            "epoch_index", "epoch_start_seconds",
            "sampling_rate_hz", "original_sampling_rate_hz", "n_channels"
        ]
        feature_cols = [c for c in feature_df.columns if c not in meta_cols]
        feature_df = feature_df[meta_cols + feature_cols]
        feature_df.to_csv(out_dir / "epoch_features.csv", index=False)
        print(f"\nSaved: {out_dir / 'epoch_features.csv'}")
        print(f"Feature matrix shape (excluding metadata): "
              f"{feature_df.shape[0]} x {len(feature_cols)}")
    else:
        print("No feature rows were generated. Check processing_log.csv for errors.")

    print(f"Saved processing log: {out_dir / 'processing_log.csv'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
