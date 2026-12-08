# Wind-robust propeller fault detection on DronePropA — two-stage hierarchical pipeline

End-semester ML project extending *Mohammed et al., "Intelligent fault detection of UAV propellers
through time-domain vibration analysis and ensemble learning", Aerospace Systems 9:365-381 (2026)*.

**Problem.** The reference paper detects damaged propellers from IMU vibration and reports 97.9 %
accuracy indoors, but notes that outdoor wind gusts produce vibration changes that look like a fault
and cause false alarms. **Goal:** a lightweight two-stage system that separates *transient*
disturbances (wind) from *persistent* mechanical faults, evaluated honestly.

---

## 1. How to run (from this `Python/` folder)

```
pip install -r requirements.txt
python build_cache.py            # 1-2 min   extract airborne accelerometer data of all 130 flights
python run_experiments.py        # ~25 min*  wind scenarios + 5-fold leave-one-trajectory-out study
python train_final.py            # ~10 min*  final models, unseen-airframe test, latency, demo flights
python control_window_length.py  # ~10 min*  fairness control (baseline with 5-s windows)
python make_report.py            # 1 min     all tables (results/tables) and figures (../Plots)
python export_excel.py           # 1 min     ../Data/DronePropA_dataset_and_preprocessing.xlsx
```
\* measured on 2 CPU cores; a Ryzen 7 is several times faster. The GPU is not needed (all models are
classical ML).

**Saved models and scikit-learn versions.** `models_saved/*.joblib` were trained with scikit-learn 1.8.
The two-stage pipeline model was checked to load and give identical results on scikit-learn 1.7.2; the
stacked baseline models only load on 1.8+. If loading a model fails on your version, run
`python train_final.py` once - it rebuilds every model locally (all results tables come from
`run_experiments.py`, which never uses the saved models). Then open the notebooks in `Notebooks/` (01 data, 02 wind model, 03 pipeline & results).
`python train_final.py --latency-only` re-measures latency with the saved models.

## 2. Folder structure

```
Python/
  config.py                 every constant of the study (bands, windows, wind ranges, thresholds)
  build_cache.py            step 0: .mat -> data_cache/droneprop_airborne_accel.npz
  run_experiments.py        main study (LOTO cross-validation, ablations, protocol study)
  train_final.py            final models + unseen airframes + latency + demos
  control_window_length.py  fairness control
  make_report.py            tables + figures        export_excel.py   Excel deliverable
  make_notebooks.py         regenerates the notebooks
  src/
    data_loader.py          .mat row map, airborne-segment detection, file-name parsing
    dataset_builder.py      index + compact cache
    dryden_model.py         wind model (Dryden turbulence, 1-cosine gusts, force + rotor-loading injection)
    preprocessing.py        causal HF/LF band split, global robust scaler, paper preprocessing
    window_stats.py         vectorised time-domain statistics (paper Table 2)
    features_stage1.py      Stage 1: window features, Isolation Forest trigger, event logic
    features_stage2.py      Stage 2: temporal-buffer features, Random Forest
    baseline_paper.py       re-implementation of the reference paper (126 features, stacked SVM+RF)
    scenarios.py            clean + wind versions of every flight
    evaluation.py           LOTO folds, nested threshold tuning, metrics
    pipeline.py             TwoStagePipeline: the deployable end-to-end system
    models.py               save/load, latency benchmark
  Notebooks/                01_data_exploration, 02_wind_model_validation, 03_full_pipeline_and_results
  results/                  raw records, tables/, logs, demo data      models_saved/  trained models
  archive/v1_initial_pipeline/   the first version (kept to explain the "100 % accuracy" problem)
```

## 3. The dataset

* 130 indoor flights (DronePropA, Mendeley Data doi:10.17632/ftdyxrr3c5), Quanser QDrone2, 1 kHz.
* File name = label: `F{fault}_SV{severity}_SP{speed}_t{trajectory}[_D{drone}_R{repeat}].mat`.
  F0 healthy, F1 edge cut, F2 crack, F3 surface cut; SV1-3 severity; SP1 high speed (2 m/s),
  SP2 low speed (0.33 m/s); t1 diagonal, t2 square, t3 stepped climb, t4 direct climb, t5 yawing.
* Drone D1: 30 healthy + 90 faulty flights (main study). Drones D2, D3: 10 healthy flights
  (kept aside as an unseen-airframe test).
* `QDrone_data` is a 56 x N matrix. Rows 30-32 / 36-38 = accelerometers of IMU 0 / IMU 1 (m/s^2,
  gravity included - verified: z mean = 9.8). Row 46 = range sensor, rows 20-23 = motor commands.
* Only the airborne segment is used (range > 0.12 m and motor command > 0.35, minus 1 s each end):
  median 68 s of an ~80 s recording.

## 4. Why the first version scored 100 % (and why that was wrong)

1. The gust (physical m/s^2) was added **after** the signal had been normalised (std ~ 0.7), so it was
   often tens of times larger than the real vibration.
2. The Dryden *acceleration* was produced as white noise up to 500 Hz - not what wind does. The Dryden
   filter also had a gain error (sqrt(V/pi L) instead of sqrt(L/pi V)) and a noise-PSD error of pi.
3. Per-flight scaling rescaled every flight by its own statistics; faulty and gust examples were treated
   differently; only the z axis was used; gust examples started exactly at the known onset.
4. The real question - false alarms of the paper's detector under wind, and faulty drones flying in
   wind - was never tested.

## 5. Method

### 5.1 Preprocessing (`preprocessing.py`)
| step | what | why |
|---|---|---|
| airborne segment | range/motor rule | remove idle, spin-up, take-off, landing |
| wind injection | on the RAW m/s^2 signal, before anything else | wind and real data get identical processing |
| band split | causal Butterworth: HF 5-250 Hz (order 4), LF 0.3-5 Hz (order 2) | HF = propeller/motor vibration (paper's band); LF = rigid-body / aerodynamic forcing where wind lives; causal = runs on board |
| global robust scaling | divide by median IQR of healthy **training** flights | paper's median/IQR idea without per-flight statistics: leakage-free, real-time, does not hide faults or wind |

### 5.2 Wind model (`dryden_model.py`) — validated in `Plots/fig03`
* Episode of 6-20 s (raised-cosine ramp on/off), mean wind 2-4 / 4-6.5 / 6.5-9 m/s (light/moderate/severe).
* Dryden turbulence, MIL-F-8785C low altitude: sigma_w = 0.1 W20, sigma_u = sigma_w/(0.177+0.000823h)^0.4,
  L_w = h, L_u = h/(0.177+0.000823h)^1.2 (h >= 10 ft), advected at the mean wind speed. Generated
  sigma matches theory within 1-2 %; PSD matches the Dryden spectra.
* 0-3 discrete "1-cosine" gusts (1-4 m/s, 0.5-3 s).
* Rigid body: a_x = k_h u, a_y = k_h v, a_z = k_v w + g(1/cos(tilt) - 1), k_h 0.25-0.6 /s, k_v 0.6-1.2 /s.
* Rotor loading: the flight's **own recorded** 5-250 Hz vibration x (1 + m * load index) plus
  a small broadband term. Measured over all 260 episodes, wind raises 5-250 Hz vibration RMS by +4 ... +79 %
  (median +23 %: light 15 %, moderate 27 %, severe 40 %) and 0.3-5 Hz RMS 1.2x ... 13x (median 4.3x) -
  the same order as a fault (-34 ... +32 %, see §6.1).
* Two wind versions per flight (260 episodes, severities balanced), seeds fixed for reproducibility.

### 5.3 Stage 1 — disturbance trigger (`features_stage1.py`)
Every 100 ms, a 200 ms window of all 6 channels -> log RMS, log variance, log peak-to-peak (HF) and log
RMS, log peak-to-peak (LF) = 30 features -> **Isolation Forest** trained on healthy wind-free training
windows. Threshold set on *other* healthy flights for a 1 % per-window false-alarm rate. Event = 2
consecutive flagged windows. Because faults are not "surprising" to Stage 1 (§6.2), Stage 2 is also
called by a **periodic audit** every 5 s without a trigger.

### 5.4 Stage 2 — temporal buffer + root cause (`features_stage2.py`)
For each event: 2 s pre-trigger reference (ring buffer) + 3 s post-trigger buffer, 61 features:
* **temporal decay** (the original proposal): TS_sigma2 (trend slope of the variance trace, relative, per s)
  and R_rec (variance of last third / first third), for the HF and the LF band;
* **onset / persistence**: log-energy change buffer vs pre-window, energy level vs healthy reference,
  non-stationarity of the energy trace;
* **wind coupling**: correlation of LF and HF energy traces (wind pushes the airframe *and* loads the rotors);
* **vibration shape** (fault signature): kurtosis, crest factor, zero-crossing rate, Hjorth mobility and
  complexity per channel, and their change vs the pre-window;
* **per-channel energy**, and context (trigger vs audit, max Stage 1 score).
**Random Forest** (200 trees, balanced class weights) -> P(fault). Class 1 = persistent mechanical fault,
class 2 = transient disturbance. Flight verdict: FAULT if > 50 % of its events say fault.

### 5.5 Baseline = the reference paper (`baseline_paper.py`)
Zero-phase 5th-order 5-250 Hz, per-flight median/IQR scaling, 2-s windows, 21 distinct time-domain
features of their Table 2 x 6 channels = 126 features, stacked SVM (RBF) + Random Forest ->
logistic regression. Trained (a) on clean data only, (b) on clean + wind-augmented data.

### 5.6 Evaluation protocol (`evaluation.py`)
* **Leave-One-Trajectory-Out** (as the paper claims): train on 4 trajectories, test on the unseen 5th.
  Everything learned (scaler, Stage 1, Stage 2, baselines, thresholds) uses training folds only.
* Four scenarios per test flight: healthy/faulty x clean/wind.
* **Decision thresholds tuned by nested LOTO** inside the training folds (maximise balanced accuracy),
  for both the pipeline and the baselines - probabilities drift toward "fault" on unseen trajectories,
  so 0.5 is not a fair threshold for either (untuned results in `tables/11_*`).
* Metrics: false-alarm rate on healthy drones (clean / during wind), detection rate on faulty drones,
  balanced accuracy, ROC-AUC, flight-level verdicts. "During wind" = decisions whose data window is at
  least half inside a wind episode.

## 6. Results (all numbers from `results/tables/`)

### 6.1 Faults barely change vibration energy (`fig01`)
Faulty/healthy 5-250 Hz RMS ratio per channel: 0.66 ... 1.32. Cracks and surface cuts often vibrate
*less*. Fault information is in the vibration **shape**, not its size.

### 6.2 Stage 1 detects wind, not faults (`fig04`, `tables/06`)
| per 200 ms window | healthy clean | healthy in wind | faulty clean | faulty in wind | wind episodes with >= 1 trigger |
|---|---|---|---|---|---|
| energy features (main) | 1.1 % | 23.3 % | 1.4 % | 17.0 % | 54 % |
| energy + shape | 1.0 % | 2.2 % | 1.2 % | 2.6 % | 18 % |

### 6.3 The published 97.9 % is inflated by the evaluation protocol (`fig07`, `tables/08`)
Same 126 features, same classifier, high-speed flights, 4-class balanced accuracy:
random window 5-fold **89.2 %** | leave-one-trajectory-out **69.8 %** | flight-grouped **57.6 %**.
Random window splits put windows of the *same flight* in training and test (leakage).

### 6.4 Main result — leave-one-trajectory-out, decision level (`fig02`, `tables/01`)
| | paper baseline (clean-trained) | baseline + wind augmentation | **two-stage pipeline** |
|---|---|---|---|
| false alarms, healthy, clean air | 18.8 % | 18.5 % | **13.8 %** |
| false alarms, healthy, **during wind** | **49.6 %** | 24.2 % | **10.8 %** |
| wind-induced increase in false alarms | +30.9 pts | +5.8 pts | **-3.0 pts** |
| fault detection, clean air | 80.7 % | **85.0 %** | 80.6 % |
| fault detection, during wind | **84.0 %** | 76.8 % | 69.4 % |
| balanced accuracy, clean / wind | 0.810 / 0.672 | 0.832 / 0.763 | **0.834 / 0.793** |
| ROC-AUC, clean / wind | 0.871 / 0.747 | 0.890 / 0.847 | **0.914 / 0.869** |

Flight level (majority vote, `tables/02`): healthy flights in wind wrongly declared faulty -
baseline 10 %, augmented baseline 13 %, **pipeline 3 %**; faulty flights detected - 89-91 % baselines,
87 % (clean) / 82 % (wind) pipeline. Per unseen trajectory (`tables/03`) the pipeline's balanced accuracy
in wind stays within 0.76-0.82; the augmented baseline ranges 0.69-0.81.

By wind severity (`fig08`): the clean-trained baseline's false alarms rise 36 % -> 51 % -> 63 %
(light -> severe); the pipeline stays at 13 % / 10 % / 9 %.

### 6.5 Ablations (`fig05`, `tables/05`)
| variant | false alarms clean / wind | detection clean / wind | balanced acc. clean / wind |
|---|---|---|---|
| **main** (energy trigger + audit, 61 features, 3 s buffer) | 13.8 / 10.8 % | 80.6 / 69.4 % | 0.834 / 0.793 |
| Stage 2 with only TS_sigma2 + R_rec (original proposal) | 74.9 / 66.5 % | 74.4 / 71.8 % | 0.498 / 0.527 |
| Stage 1 energy + shape features | 15.0 / 12.9 % | 81.8 / 70.3 % | 0.834 / 0.787 |
| no periodic audit (trigger-only cascade) | 22.6 / 14.1 % | 83.2 / 62.3 % | 0.803 / 0.741 |
| buffer 1 s / 2 s / 3 s / 5 s | | | wind: 0.715 / 0.765 / 0.793 / 0.826 |

### 6.6 Fairness control: is it just more data? (`tables/13`, `control_window_length.py`)
The pipeline decides from 5 s of signal (2 s pre-window + 3 s buffer), the baseline from 2 s. Giving the
wind-augmented baseline **5-s windows** (hop 2.5 s, same features, classifier and threshold tuning)
does not help: balanced accuracy in wind 0.760 (2-s: 0.763), AUC in wind 0.837, false alarms during wind
22.3 %. The pipeline's 0.793 / 0.869 / 10.8 % therefore come from its design (pre-trigger reference,
onset and temporal features, event logic), not simply from seeing more data.

### 6.7 Unseen airframes: drones D2 and D3 (`tables/12_final_unseen_airframe_summary.csv`)
Models trained on all D1 flights, tested on the 10 healthy D2/D3 flights (never seen, different airframes):
| share of decisions saying FAULT (all are healthy) | clean | during wind |
|---|---|---|
| baseline, clean-trained | 97.7 % | 100 % |
| baseline + wind augmentation | 98.4 % | 99.3 % |
| two-stage pipeline | 77.4 % | 60.3 % |
**No method transfers to a new airframe**: each drone has its own healthy vibration signature (D2/D3 HF
energy differs from D1 by up to 50 %), so a model trained on one drone calls a healthy different drone
"faulty". Any deployment needs a healthy reference flight (re-calibration) per airframe.

### 6.8 Latency and compute (`tables/12_latency.csv`, laptop CPU, one thread, Python)
| component | single call (median) | amortised model compute per decision | calls per second of flight |
|---|---|---|---|
| Stage 1 causal filtering (100 ms of new samples) | 0.08 ms | - | 10 |
| Stage 1 window statistics + Isolation Forest | 6.3 ms | 0.22 ms | 10 |
| Stage 2 event features + Random Forest | 11.9 ms | 0.02 ms (forest only) | ~0.19 (11 per minute) |
| Baseline 126 features + stacked SVM/RF | 20.9 ms | 2.8 ms | 0.5 |
Single-call times are dominated by Python / scikit-learn call overhead; the amortised numbers show
the actual model work is well below the 3 ms target for every component. In total compute per second
of flight the two approaches are comparable (pipeline ~2.3 ms/s, baseline ~1.4 ms/s when amortised),
so the contribution of the pipeline is robustness to wind, not speed.

## 7. What the results mean

1. **Wind does break the paper's detector**: false alarms on healthy drones rise from 19 % to 50 % during
   wind (63 % in severe wind) - the limitation the paper states, now measured.
2. **The two-stage pipeline removes the wind effect** (false alarms 14 % clean, 11 % during wind) and
   has the best balanced accuracy and AUC under wind.
3. **The price**: during a gust the pipeline is more cautious and detects fewer faults (69 % vs 81 % in
   clean air). Over whole flights it still finds 82-87 % of faulty flights.
4. **The original two temporal features alone cannot detect a fault** (balanced accuracy 0.50): they
   describe the *disturbance*, not the propeller. They must be combined with vibration-shape features.
5. **An energy trigger cannot see these faults**, so a pure cascade (Stage 2 only on triggers) misses
   more; the periodic audit fixes this at little cost.
6. A longer buffer helps (0.72 -> 0.83 balanced accuracy from 1 s to 5 s), at the cost of decision latency.
7. Honest evaluation matters more than model choice: leakage-free protocols lower the paper's reported
   accuracy by ~20-30 points.

## 8. Limitations (state these in the report)

* Wind is **simulated** (DronePropA is indoor-only); the model is physically motivated and validated
  against MIL-F-8785C, but has no closed-loop attitude dynamics and no gyroscope effects. Validation on
  real outdoor data (e.g. RflyMAD, which has wind-labelled real flights) is future work.
* Faults are present from take-off in every faulty flight; sudden mid-flight fault onset is not in the data.
* Models trained on drone D1 do not transfer to other airframes without a healthy reference flight.
* Absolute accuracy is limited (~0.8 balanced) because faults are subtle and only ~24 healthy training
  flights exist per fold.
* Latency figures are for Python/scikit-learn on a laptop CPU, not an embedded target.

## 9. The ML methods in plain words

* **Isolation Forest** (Stage 1): builds random trees that repeatedly split the data at random values.
  Unusual points get isolated in very few splits. Trained only on normal data, so it flags "anything
  unusual" without needing labels.
* **Random Forest** (Stage 2, baseline): hundreds of decision trees, each trained on a random subset of
  examples and features; the forest votes. Robust, fast, gives feature importances.
* **SVM** (baseline): finds the boundary with the widest margin between classes (RBF kernel = curved boundary).
* **Stacking** (baseline): a logistic regression that learns how to combine the SVM's and the Random
  Forest's outputs.
* **Leave-One-Trajectory-Out**: the test trajectory is never seen in training, so the score measures
  generalisation to a new manoeuvre, not memorisation of a flight.
* **Balanced accuracy** = average of detection rate and (1 - false-alarm rate); not fooled by the 3:1
  faulty:healthy imbalance. **ROC-AUC** = probability that a random faulty decision gets a higher fault
  score than a random healthy one (threshold-independent).

## 10. Likely viva questions

* *Why not report 100 %?* It came from four construction artefacts (§4). A perfect score on a hard
  problem is a symptom of leakage or an unrealistic test.
* *Why is your accuracy lower than the paper's 97.9 %?* Same features give 89 % under random window CV
  but 70 % under leave-one-trajectory-out (§6.3). We report the leakage-free number.
* *Why is the wind simulated?* No outdoor data in DronePropA. The model follows MIL-F-8785C, is validated
  (fig03), and is calibrated so wind is as confusable as a real fault.
* *Why a periodic audit - isn't that against the two-stage idea?* Data showed faults do not raise
  energy, so an unsupervised trigger cannot detect them (fig04). The audit keeps fault monitoring alive;
  Stage 2 runs ~11 times per flight-minute (2.8 from triggers alone) versus 30 window classifications per minute for the baseline.
* *Is the pipeline better just because it sees 5 s instead of 2 s?* No - a baseline with 5-s windows
  does not improve (0.760 vs 0.793 balanced accuracy in wind, §6.6).
* *Is it faster?* Model compute is < 3 ms per decision for all components, but total compute per second
  is comparable to the baseline (§6.8); the gain is robustness, not speed.
* *Would it work on another drone?* Not without re-calibration on a healthy flight of that drone (§6.7).

---

## Extension: what the drone does after the decision (added Dec 2026)

    python run_extension.py          # E1-E5, leave-one-trajectory-out (~3 min) + final response models
    python make_extension_report.py  # Plots/ext01-ext05
    python demo_response.py          # live demo: decision timeline + final action + on-time check

| # | Addition | Result (unseen trajectories) |
|---|---|---|
| E1 | 6 classifiers on the same 61 features (LR, k-NN, SVM, MLP, GB, RF) | all 0.73-0.80 bal. acc. in wind; RF and GB fewest false alarms in wind (11.3 %) |
| E2 | Confirm a fault only if 4 of the last 5 decisions say fault | healthy flights with a false alarm 47 % -> 6.7 %; 85 % of faults confirmed, median 23 s |
| E3 | Stage 3 RF: fault type + severity | type 84 %, severity 79 % balanced accuracy per flight (chance 33 %) |
| E4 | RF regressor: wind speed | MAE 1.24 m/s; ~0.1 m/s in calm air |
| E5 | Response policy (continue / wind mode / maintenance flag / return to home / land now) | healthy flights correctly continue 93 % (53 % without confirmation) |

Code: `src/response.py` (ResponseSystem, mission_check). Models: `models_saved/extension_models.joblib`.
Results: `results/extension/`.
