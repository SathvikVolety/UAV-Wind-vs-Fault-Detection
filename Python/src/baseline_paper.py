"""
Re-implementation of the reference paper's approach (baseline).

Mohammed et al., "Intelligent fault detection of UAV propellers through
time-domain vibration analysis and ensemble learning", Aerospace Systems 2026:
  * 5th-order zero-phase Butterworth 5-250 Hz, per-flight median/IQR scaling
  * 2-s windows, time-domain descriptors (Table 2) on 6 accelerometer channels
  * stacked ensemble of SVM + Random Forest
We implement the 21 distinct descriptors of their Table 2 (their table lists
some features twice) -> 21 x 6 = 126 features per window.

Differences to note in the report: the paper uses 4 classes and only the
high-speed profile; we train a binary healthy-vs-faulty detector on both
speed profiles (the false-alarm question is binary), and also report 4-class
accuracy on clean data as a sanity check against the published 97.9 %.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocessing import paper_preprocess
from window_stats import frame, paper_window_features, PAPER_FEATURES


def paper_features(accel_raw: np.ndarray, fs: float, win_s: float = 2.0, hop_s: float = 2.0,
                   settle_s: float = 1.0) -> tuple:
    """Returns (X (n_windows, 126), window start indices in raw-sample coordinates)."""
    z = paper_preprocess(accel_raw, fs)
    k = int(settle_s * fs)                  # same time base as the proposed pipeline
    w, starts = frame(z[k:], int(win_s * fs), int(hop_s * fs))
    X = paper_window_features(w).reshape(len(w), -1).astype(np.float32)
    return X, starts


def paper_feature_names(channels) -> list:
    return [f"{c}_{f}" for c in channels for f in PAPER_FEATURES]


def make_baseline_classifier(random_state: int = 42) -> StackingClassifier:
    svm = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", class_weight="balanced",
                                              random_state=random_state))
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                random_state=random_state, n_jobs=-1)
    return StackingClassifier(estimators=[("svm", svm), ("rf", rf)],
                              final_estimator=LogisticRegression(max_iter=2000),
                              cv=3, n_jobs=1)
