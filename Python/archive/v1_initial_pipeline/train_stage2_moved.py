"""
Builds a labeled training set for Stage 2 and trains/evaluates the
Random Forest root-cause classifier.

Class 2 (Transient Atmospheric Disturbance): synthetic Dryden gusts
    injected onto real healthy flights at known onset points.
Class 1 (Persistent Mechanical Fault): real trigger points found by
    Stage 1 inside real F1/F2/F3 faulty flights.

IMPORTANT: train/test are split by FLIGHT FILE, not by individual
feature row. This avoids leakage -- no window from a file used for
testing was ever seen (directly or as a neighboring window) during
training. This mirrors the baseline paper's own "trajectory-aware"
evaluation concern; a naive random row-level split gives artificially
inflated (near-100%) accuracy on this kind of data.
"""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import load_droneprop_file
from preprocessing import preprocess_signal
from dryden_model import generate_dryden_gust, inject_gust_burst
from features_stage1 import rolling_window_features, Stage1Trigger
from features_stage2 import extract_stage2_features, Stage2Classifier


def split_files_by_class(index_df, test_frac=0.25, seed=42):
    """
    Split file paths into train/test groups, done PER FAULT CLASS so
    every class (F0, F1, F2, F3) is represented in both train and test,
    and the split happens at the file level (never at the row level).
    """
    rng = np.random.default_rng(seed)
    train_paths, test_paths = {}, {}

    for cls in index_df["fault_class"].unique():
        paths = index_df[index_df["fault_class"] == cls]["filepath"].tolist()
        paths = list(paths)
        rng.shuffle(paths)
        n_test = max(1, int(len(paths) * test_frac))
        test_paths[cls] = paths[:n_test]
        train_paths[cls] = paths[n_test:]

    return train_paths, test_paths


def load_and_preprocess(paths: list) -> dict:
    """Load + bandpass/robust-scale IMU0 accel Z for a list of file paths."""
    signals = {}
    for path in paths:
        data = load_droneprop_file(path)
        signals[path] = (preprocess_signal(data["imu0_accel"][:, 2], fs=data["fs"]), data["fs"])
    return signals


def build_gust_examples(signals: dict, n_gusts_per_file=15, seed=0):
    """
    Inject several synthetic gusts into each provided healthy signal,
    with RANDOMIZED burst duration and decay rate per example. Returns
    (X, y) with y all = 2.

    This deliberately avoids using one fixed gust "shape" for every
    example. Earlier versions always used burst_duration_s=1.5 with a
    fixed decay_rate=3.0, which made every gust example's 3-second
    Stage 2 buffer end in near-total silence (since the buffer is 3s
    but the burst was always only 1.5s) -- an easy, unrealistic pattern
    that let the classifier hit 100% without learning anything general.
    Now burst duration ranges up to and beyond the buffer length itself,
    and decay speed varies from fast (dies out quickly) to slow (still
    elevated by the end of the window) -- so recovery_ratio is no longer
    trivially near-zero for every gust example.
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    max_possible_burst_s = 4.0  # upper bound used only for spacing onsets safely

    for path, (signal, fs) in signals.items():
        n = len(signal)
        buffer_samples = int(3.0 * fs)
        max_burst_samples = int(max_possible_burst_s * fs)
        max_onset = n - buffer_samples - max_burst_samples - 10
        if max_onset < 1000:
            continue

        for _ in range(n_gusts_per_file):
            onset = rng.integers(1000, max_onset)
            level = rng.choice(["light", "moderate", "severe"])
            # Randomize burst duration: some short (fast, obvious gust),
            # some long enough to still be present at the buffer's end
            # (harder, more ambiguous case -- resembles a lingering disturbance).
            burst_duration_s = rng.uniform(0.8, 3.5)
            # Randomize decay speed similarly: 0.5 = slow/lingering fade,
            # 6.0 = sharp/fast fade.
            decay_rate = rng.uniform(0.5, 6.0)

            gust = generate_dryden_gust(duration_s=max(2.0, burst_duration_s), fs=fs,
                                          airspeed_mps=2.0, turbulence_level=level,
                                          seed=int(rng.integers(0, 1_000_000)))
            noisy = inject_gust_burst(signal, fs=fs, onset_idx=onset,
                                       burst_duration_s=burst_duration_s,
                                       axis_accel=gust["w_acc"],
                                       decay_rate=decay_rate)
            feats = extract_stage2_features(noisy, fs=fs, trigger_idx=onset)
            if feats is not None:
                X.append([feats["trend_slope"], feats["recovery_ratio"]])
                y.append(2)

    return np.array(X), np.array(y)


def build_fault_examples(signals: dict, stage1_trigger: Stage1Trigger,
                          max_triggers_per_file=10):
    """
    Run Stage 1 on each provided faulty signal, extract Stage 2 features
    at each flagged trigger point. Returns (X, y) with y all = 1.
    """
    X, y = [], []

    for path, (signal, fs) in signals.items():
        feats_windows, starts = rolling_window_features(signal, fs=fs)
        if len(feats_windows) == 0:
            continue
        flags = stage1_trigger.predict(feats_windows)
        trigger_points = starts[flags == -1]
        if len(trigger_points) == 0:
            continue

        step = max(1, len(trigger_points) // max_triggers_per_file)
        trigger_points = trigger_points[::step]

        for t_idx in trigger_points:
            feats = extract_stage2_features(signal, fs=fs, trigger_idx=int(t_idx))
            if feats is not None:
                X.append([feats["trend_slope"], feats["recovery_ratio"]])
                y.append(1)

    return np.array(X), np.array(y)


def main(index_df, test_frac=0.25):
    train_paths, test_paths = split_files_by_class(index_df, test_frac=test_frac)

    healthy_train_paths = train_paths["F0"]
    healthy_test_paths = test_paths["F0"]
    faulty_train_paths = train_paths["F1"] + train_paths["F2"] + train_paths["F3"]
    faulty_test_paths = test_paths["F1"] + test_paths["F2"] + test_paths["F3"]

    print(f"Healthy files -> train: {len(healthy_train_paths)}, test: {len(healthy_test_paths)}")
    print(f"Faulty files  -> train: {len(faulty_train_paths)}, test: {len(faulty_test_paths)}")

    # --- Load + preprocess everything up front ---
    healthy_train_signals = load_and_preprocess(healthy_train_paths)
    healthy_test_signals = load_and_preprocess(healthy_test_paths)
    faulty_train_signals = load_and_preprocess(faulty_train_paths)
    faulty_test_signals = load_and_preprocess(faulty_test_paths)

    # --- Stage 1 trained ONLY on training-split healthy files ---
    train_window_feats = []
    for signal, fs in healthy_train_signals.values():
        feats, _ = rolling_window_features(signal, fs=fs)
        train_window_feats.append(feats)
    baseline_features = np.vstack(train_window_feats)
    stage1 = Stage1Trigger(contamination=0.05).fit(baseline_features)
    print(f"Stage 1 trained on {baseline_features.shape[0]} windows from training-split healthy files")

    # --- Build Stage 2 training set (only from training-split files) ---
    X_gust_train, y_gust_train = build_gust_examples(healthy_train_signals, n_gusts_per_file=15)
    X_fault_train, y_fault_train = build_fault_examples(faulty_train_signals, stage1)

    X_train = np.vstack([X_gust_train, X_fault_train])
    y_train = np.concatenate([y_gust_train, y_fault_train])
    print(f"Train set: {len(y_train)} examples "
          f"({(y_train == 2).sum()} gust, {(y_train == 1).sum()} fault)")

    # --- Build Stage 2 TEST set from files NEVER seen above ---
    X_gust_test, y_gust_test = build_gust_examples(healthy_test_signals, n_gusts_per_file=15, seed=999)
    X_fault_test, y_fault_test = build_fault_examples(faulty_test_signals, stage1)

    X_test = np.vstack([X_gust_test, X_fault_test])
    y_test = np.concatenate([y_gust_test, y_fault_test])
    print(f"Test set:  {len(y_test)} examples "
          f"({(y_test == 2).sum()} gust, {(y_test == 1).sum()} fault)")

    # --- Train + evaluate ---
    stage2 = Stage2Classifier().fit(X_train, y_train)
    y_pred = stage2.predict(X_test)

    print("\n--- Stage 2 Evaluation (file-level held-out test set) ---")
    print(classification_report(y_test, y_pred, target_names=["Fault (1)", "Gust (2)"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("Feature importances [trend_slope, recovery_ratio]:", stage2.feature_importances())

    return stage1, stage2, (X_train, y_train), (X_test, y_test)


if __name__ == "__main__":
    pass  # run via notebook: from train_stage2 import main; main(index_df)
