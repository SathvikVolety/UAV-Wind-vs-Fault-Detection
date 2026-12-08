"""
Model persistence and latency benchmarking.
"""

import time

import joblib
import numpy as np

from features_stage2 import event_features
from pipeline import TwoStagePipeline
from preprocessing import _sos
from window_stats import paper_window_features, stage1_window_features


def save_pipeline(pipeline: TwoStagePipeline, path):
    joblib.dump(pipeline.to_dict(), path, compress=3)


def load_pipeline(path, cfg) -> TwoStagePipeline:
    return TwoStagePipeline.from_dict(joblib.load(path), cfg)


def _median_ms(fn, n=300, warmup=20):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts)), 1000 * float(np.percentile(ts, 95))


def benchmark_latency(pipeline: TwoStagePipeline, baseline_clf, accel_raw: np.ndarray, cfg, n=300) -> list:
    """
    Single-decision latency on this machine (one CPU thread, Python / scikit-learn).
    Stage 1 is measured as it would run online: filter the newest 100 ms of samples
    (with filter state), compute the 200 ms window statistics, score one window.
    """
    fs = cfg.FS
    for m in (pipeline.stage1.model, pipeline.stage2.model):
        if hasattr(m, "n_jobs"):
            m.n_jobs = 1
    hf_sos = _sos("hf", fs, tuple(cfg.HF_BAND), cfg.HF_ORDER)
    lf_sos = _sos("lf", fs, tuple(cfg.LF_BAND), cfg.LF_ORDER)
    from scipy import signal as sps
    zi_h = np.zeros((hf_sos.shape[0], 2, 6))
    zi_l = np.zeros((lf_sos.shape[0], 2, 6))
    chunk = accel_raw[5000:5000 + int(cfg.STAGE1_HOP_S * fs)].astype(np.float64)
    win = int(cfg.STAGE1_WINDOW_S * fs)
    hf_w = np.ascontiguousarray(accel_raw[6000:6000 + win].T[None].astype(np.float32))
    lf_w = hf_w.copy()

    def s1_filter():
        sps.sosfilt(hf_sos, chunk, axis=0, zi=zi_h)
        sps.sosfilt(lf_sos, chunk, axis=0, zi=zi_l)

    def s1_features_and_score():
        st = stage1_window_features(hf_w, lf_w)
        x = np.hstack([st[k] for k in ["hf_log_rms", "hf_log_var", "hf_log_p2p", "lf_log_rms", "lf_log_p2p"]])
        pipeline.stage1.model.score_samples(x)

    out = pipeline.process_flight(accel_raw)                  # to get realistic stats / an event
    from features_stage1 import compute_window_stats
    from preprocessing import decompose
    dec = decompose(accel_raw, fs, cfg.HF_BAND, cfg.LF_BAND, cfg.HF_ORDER, cfg.LF_ORDER, cfg.FILTER_SETTLE_S)
    stats = compute_window_stats(dec, fs, cfg.STAGE1_WINDOW_S, cfg.STAGE1_HOP_S)
    onset = int(10 * fs)
    s1 = out["stage1_score"]

    def s2_event():
        f = event_features(stats, pipeline.log_scales, onset, fs, cfg.STAGE2_PRE_S, cfg.STAGE2_BUFFER_S,
                           True, s1_scores=s1)
        pipeline.stage2.model.predict_proba(np.array([[f[k] for k in pipeline.feature_names]], dtype=np.float32))

    bw = accel_raw[7000:7000 + int(cfg.BASELINE_WINDOW_S * fs)].T[None].astype(np.float32)

    def baseline_window():
        x = paper_window_features(bw).reshape(1, -1)
        baseline_clf.predict_proba(x)

    # amortised cost: the same model work done for many decisions in one call,
    # which removes Python / scikit-learn per-call overhead (closer to what a
    # compiled on-board implementation would cost)
    B = 1000
    hf_b = np.repeat(hf_w, B, axis=0)
    X1 = None

    def s1_batch():
        nonlocal X1
        st = stage1_window_features(hf_b, hf_b)
        X1 = np.hstack([st[k] for k in ["hf_log_rms", "hf_log_var", "hf_log_p2p", "lf_log_rms", "lf_log_p2p"]])
        pipeline.stage1.model.score_samples(X1)

    f0 = event_features(stats, pipeline.log_scales, onset, fs, cfg.STAGE2_PRE_S, cfg.STAGE2_BUFFER_S,
                        True, s1_scores=s1)
    X2 = np.repeat(np.array([[f0[k] for k in pipeline.feature_names]], dtype=np.float32), B, axis=0)
    bw_b = np.repeat(bw, 200, axis=0)

    def s2_batch():
        pipeline.stage2.model.predict_proba(X2)

    def base_batch():
        baseline_clf.predict_proba(paper_window_features(bw_b).reshape(len(bw_b), -1))

    amort = {"Stage 1: window statistics + Isolation Forest": (s1_batch, B),
             "Stage 2: event features + Random Forest": (s2_batch, B),
             "Baseline: 126 paper features + stacked SVM/RF": (base_batch, 200)}

    rows = []
    for name, fn, per_s in [
        ("Stage 1: causal filtering of newest 100 ms", s1_filter, 1 / cfg.STAGE1_HOP_S),
        ("Stage 1: window statistics + Isolation Forest", s1_features_and_score, 1 / cfg.STAGE1_HOP_S),
        ("Stage 2: event features + Random Forest", s2_event, None),
        ("Baseline: 126 paper features + stacked SVM/RF", baseline_window, 1 / cfg.BASELINE_HOP_S),
    ]:
        med, p95 = _median_ms(fn, n=n)
        row = {"component": name, "single_call_median_ms": med, "single_call_p95_ms": p95,
               "calls_per_s_of_flight": per_s}
        if name in amort:
            bfn, k = amort[name]
            row["amortised_ms_per_decision"] = _median_ms(bfn, n=5, warmup=1)[0] / k
        rows.append(row)
    return rows
