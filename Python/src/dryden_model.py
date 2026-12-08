"""
Physically-motivated outdoor wind model for injecting realistic wind into
DronePropA's indoor (wind-free) accelerometer recordings.

WHY A NEW MODEL
---------------
The first version added Dryden *acceleration* (s * H(s) driven by white noise)
directly to an already-normalised signal. That produced broadband white noise
up to 500 Hz, in the wrong units, tens of times larger than the real vibration.
It did not look like wind and made the classification task trivial.

WHAT THIS MODEL DOES
--------------------
1. Wind velocity field (m/s), body axes u (x), v (y), w (z):
     * a mean wind that ramps on, holds and ramps off over a long episode
       (6-20 s, because real gust episodes last seconds to tens of seconds);
     * continuous Dryden turbulence (MIL-F-8785C low-altitude form), with the
       turbulence intensity tied to the mean wind (sigma_w = 0.1 * W20) and the
       frozen-turbulence advection speed equal to the mean wind speed (the
       correct choice for a hovering / slow multirotor);
     * 0-3 discrete "1-cosine" gusts (MIL-F-8785C discrete gust shape).
2. Rigid-body effect (low frequency): a linear rotor-drag model,
     a_x = k_h * u,  a_y = k_h * v,  a_z = k_v * w  (+ small tilt term),
   which is what a body-fixed accelerometer (specific force) measures.
3. Rotor-loading effect (high frequency, 5-250 Hz): to fight the wind the
   rotors change speed and see turbulent inflow, so the drone's OWN recorded
   structural vibration is amplitude-modulated by an aerodynamic load index,
   plus a small broadband blade-loading component. Modulating the real
   recording (instead of adding synthetic noise) keeps a realistic spectrum,
   so a classifier cannot simply learn "this looks synthetic".
Everything is added to the RAW signal in m/s^2 BEFORE any preprocessing, so
wind-affected flights go through exactly the same pipeline as real flights.

ASSUMPTIONS (state these in the report)
---------------------------------------
* Linear drag / thrust sensitivities (k_h, k_v) are randomised in ranges
  typical of ~1 kg quadrotors; no closed-loop attitude dynamics are simulated.
* Gyroscopes are not simulated -> they are not used by any model.
* The HF modulation gain range is calibrated so wind-induced vibration change
  is of the same order as fault-induced change (worst case, as the reference
  paper reports wind "looking like" a propeller fault).
"""

import numpy as np
from scipy import signal as sps

FT = 0.3048


# ---------------------------------------------------------------------------
# 1. Dryden continuous turbulence (velocity only)
# ---------------------------------------------------------------------------
def dryden_scales(altitude_m: float, w20_mps: float) -> dict:
    """MIL-F-8785C low-altitude (< 1000 ft) scale lengths (m) and intensities (m/s)."""
    h_ft = max(altitude_m / FT, 10.0)                  # model floor: 10 ft
    L_w = h_ft * FT
    L_uv = h_ft / (0.177 + 0.000823 * h_ft) ** 1.2 * FT
    sigma_w = 0.1 * w20_mps
    sigma_uv = sigma_w / (0.177 + 0.000823 * h_ft) ** 0.4
    return {"L_u": L_uv, "L_v": L_uv, "L_w": L_w,
            "sigma_u": sigma_uv, "sigma_v": sigma_uv, "sigma_w": sigma_w}


def dryden_velocity(duration_s: float, fs: float, mean_wind_mps: float,
                    altitude_m: float = 1.0, rng=None, internal_fs: float = 100.0) -> np.ndarray:
    """
    Dryden turbulence velocity (N, 3) [u, v, w] in m/s.

    Forming filters (continuous time, driven by unit white noise):
        H_u(s)   = sigma_u * sqrt(2V / (pi L_u)) / (s + V/L_u)
        H_v,w(s) = sigma * sqrt(V / (pi L)) * (1 + sqrt(3) (L/V) s) / (1 + (L/V) s)^2
    Turbulence has almost no energy above a few Hz, so it is generated at
    ``internal_fs`` and linearly interpolated to ``fs`` (fast and exact enough).
    """
    rng = np.random.default_rng(rng)
    V = max(mean_wind_mps, 0.5)                         # advection speed = mean wind
    sc = dryden_scales(altitude_m, w20_mps=mean_wind_mps)
    n_int = int(np.ceil(duration_s * internal_fs)) + 2
    dt = 1.0 / internal_fs

    out = []
    for axis in ("u", "v", "w"):
        L, sigma = sc[f"L_{axis}"], sc[f"sigma_{axis}"]
        tau = L / V
        if axis == "u":
            K = sigma * np.sqrt(2 * L / (np.pi * V))
            num, den = [K], [tau, 1.0]
        else:
            K = sigma * np.sqrt(L / (np.pi * V))
            num, den = [K * np.sqrt(3) * tau, K], [tau ** 2, 2 * tau, 1.0]
        b, a = sps.cont2discrete((num, den), dt, method="bilinear")[:2]
        # Continuous white noise with ONE-SIDED PSD = 1 per (rad/s): the convention
        # under which these forming filters produce variance sigma^2.
        # A burn-in of 5 time constants makes the output stationary from t = 0.
        burn = int(5 * tau * internal_fs)
        white = rng.standard_normal(n_int + burn) * np.sqrt(np.pi / dt)
        out.append(sps.lfilter(np.ravel(b), np.ravel(a), white)[burn:])
    vel = np.stack(out, axis=1)
    t_int = np.arange(n_int) * dt
    t = np.arange(int(round(duration_s * fs))) / fs
    return np.stack([np.interp(t, t_int, vel[:, k]) for k in range(3)], axis=1)


# ---------------------------------------------------------------------------
# 2. Episode envelope and discrete gusts
# ---------------------------------------------------------------------------
def episode_envelope(n: int, fs: float, ramp_on_s: float, ramp_off_s: float) -> np.ndarray:
    """Raised-cosine ramp on, plateau, raised-cosine ramp off (values 0..1)."""
    env = np.ones(n)
    n_on = min(int(ramp_on_s * fs), n // 2)
    n_off = min(int(ramp_off_s * fs), n - n_on)
    if n_on > 0:
        env[:n_on] = 0.5 * (1 - np.cos(np.pi * np.arange(n_on) / n_on))
    if n_off > 0:
        env[n - n_off:] = 0.5 * (1 + np.cos(np.pi * np.arange(n_off) / n_off))
    return env


def one_cosine_gust(n: int, fs: float, start_s: float, length_s: float, amp: float) -> np.ndarray:
    """MIL-F-8785C style discrete gust: amp/2 * (1 - cos(2 pi t / length)), 0 <= t <= length."""
    g = np.zeros(n)
    i0, m = int(start_s * fs), int(length_s * fs)
    i1 = min(n, i0 + m)
    if i1 > i0:
        tt = np.arange(i1 - i0) / fs
        g[i0:i1] = 0.5 * amp * (1 - np.cos(2 * np.pi * tt / length_s))
    return g


def sample_wind_params(rng, severity: str = None, cfg=None) -> dict:
    """Randomly draw all parameters of one wind episode from the configured ranges."""
    import config as C
    cfg = cfg or C
    rng = np.random.default_rng(rng)
    severity = severity or rng.choice(list(cfg.WIND_MEAN_MPS.keys()))
    lo, hi = cfg.WIND_MEAN_MPS[severity]
    n_gusts = int(rng.integers(cfg.WIND_N_DISCRETE_GUSTS[0], cfg.WIND_N_DISCRETE_GUSTS[1] + 1))
    return {
        "severity": str(severity),
        "mean_wind_mps": float(rng.uniform(lo, hi)),
        "direction_rad": float(rng.uniform(0, 2 * np.pi)),
        "vertical_frac": float(rng.uniform(-0.15, 0.15)),       # small mean updraft/downdraft
        "duration_s": float(rng.uniform(*cfg.WIND_EPISODE_S)),
        "ramp_on_s": float(rng.uniform(*cfg.WIND_RAMP_ON_S)),
        "ramp_off_s": float(rng.uniform(*cfg.WIND_RAMP_OFF_S)),
        "k_h": float(rng.uniform(*cfg.WIND_KH)),
        "k_v": float(rng.uniform(*cfg.WIND_KV)),
        "hf_mod": float(rng.uniform(*cfg.WIND_HF_MOD)),
        "hf_noise": float(rng.uniform(*cfg.WIND_HF_NOISE)),
        "gusts": [{"start_frac": float(rng.uniform(0.1, 0.8)),
                   "length_s": float(rng.uniform(*cfg.WIND_DISCRETE_LEN_S)),
                   "amp_mps": float(rng.uniform(*cfg.WIND_DISCRETE_AMP_MPS)),
                   "dir_rad": float(rng.uniform(0, 2 * np.pi))} for _ in range(n_gusts)],
        "seed": int(rng.integers(0, 2 ** 31 - 1)),
    }


def wind_velocity_episode(params: dict, fs: float, altitude_m: float = 1.0) -> np.ndarray:
    """Full wind velocity (N, 3) in m/s for one episode, body axes [u, v, w]."""
    rng = np.random.default_rng(params["seed"])
    n = int(params["duration_s"] * fs)
    env = episode_envelope(n, fs, params["ramp_on_s"], params["ramp_off_s"])
    U, th = params["mean_wind_mps"], params["direction_rad"]
    mean_vec = np.array([U * np.cos(th), U * np.sin(th), U * params["vertical_frac"]])
    turb = dryden_velocity(params["duration_s"], fs, U, altitude_m, rng=rng)[:n]
    vel = env[:, None] * (mean_vec[None, :] + turb)
    for g in params["gusts"]:
        start_s = g["start_frac"] * params["duration_s"]
        shape = one_cosine_gust(n, fs, start_s, g["length_s"], g["amp_mps"])
        vel[:, 0] += shape * np.cos(g["dir_rad"])
        vel[:, 1] += shape * np.sin(g["dir_rad"])
        vel[:, 2] += 0.3 * shape * rng.uniform(-1, 1)
    return vel


# ---------------------------------------------------------------------------
# 3. Injection into a real recording (physical units, before preprocessing)
# ---------------------------------------------------------------------------
_HF_SOS_CACHE = {}


def _hf_split(x: np.ndarray, fs: float, band=(5.0, 250.0)) -> np.ndarray:
    """Zero-phase band-pass used ONLY inside the simulator to isolate the vibration part."""
    key = (fs, band)
    if key not in _HF_SOS_CACHE:
        _HF_SOS_CACHE[key] = sps.butter(4, band, btype="band", fs=fs, output="sos")
    return sps.sosfiltfilt(_HF_SOS_CACHE[key], x, axis=0)


def load_index(vel: np.ndarray, fs: float, ref_mps: float) -> np.ndarray:
    """Aerodynamic load index (dimensionless, ~0..1.5), smoothed to rotor-dynamics bandwidth (~2 Hz)."""
    mag = np.linalg.norm(vel, axis=1) / ref_mps
    sos = sps.butter(2, 2.0, btype="low", fs=fs, output="sos")
    return np.clip(sps.sosfiltfilt(sos, mag), 0.0, 1.8)


def inject_wind(accel_raw: np.ndarray, fs: float, params: dict, onset_idx: int,
                altitude_m: float = 1.0, load_ref_mps: float = 6.0) -> tuple:
    """
    Add one wind episode to a RAW (N, 6) accelerometer recording in m/s^2.
    Channels: [imu0 ax, ay, az, imu1 ax, ay, az] (both IMUs share the rigid body).

    Returns (accel_with_wind, info) where info holds the episode start/end
    sample indices and the ground-truth wind velocity / load index.
    """
    x = accel_raw.astype(np.float64).copy()
    n_total = len(x)
    vel = wind_velocity_episode(params, fs, altitude_m)
    n = min(len(vel), n_total - onset_idx)
    if n <= 0:
        raise ValueError("onset beyond end of flight")
    vel = vel[:n]
    sl = slice(onset_idx, onset_idx + n)

    # --- (a) rigid-body specific force from drag / thrust change -------------
    a_lf = np.empty((n, 3))
    a_lf[:, 0] = params["k_h"] * vel[:, 0]
    a_lf[:, 1] = params["k_h"] * vel[:, 1]
    a_lf[:, 2] = params["k_v"] * vel[:, 2]
    # holding position against horizontal drag needs a tilt; thrust (body z) rises by g(1/cos(phi) - 1)
    tilt = np.arctan(params["k_h"] * np.linalg.norm(vel[:, :2], axis=1) / 9.81)
    a_lf[:, 2] += 9.81 * (1.0 / np.cos(tilt) - 1.0)

    # --- (b) rotor-loading effect on the real structural vibration ----------
    hf = _hf_split(x, fs)                                  # real recorded vibration, (N, 6)
    rho = load_index(vel, fs, load_ref_mps)                # (n,)
    hf_seg = hf[sl]
    rms_ref = np.sqrt(np.mean(hf ** 2, axis=0))            # per-channel vibration RMS of this flight
    rng = np.random.default_rng(params["seed"] + 1)
    noise = rng.standard_normal((n, 6))
    noise = _hf_split(noise, fs, band=(20.0, 250.0))
    noise /= np.sqrt(np.mean(noise ** 2, axis=0)) + 1e-12
    delta_hf = (params["hf_mod"] * rho[:, None]) * hf_seg \
        + (params["hf_noise"] * rho[:, None]) * rms_ref[None, :] * noise

    x[sl, 0:3] += a_lf + delta_hf[:, 0:3]
    x[sl, 3:6] += a_lf + delta_hf[:, 3:6]
    info = {"start": int(onset_idx), "end": int(onset_idx + n), "wind_velocity": vel,
            "load_index": rho, **{k: v for k, v in params.items() if k != "gusts"},
            "n_discrete_gusts": len(params["gusts"])}
    return x.astype(np.float32), info


def add_random_wind(accel_raw: np.ndarray, fs: float, rng, severity: str = None,
                    min_calm_before_s: float = 4.0, cfg=None) -> tuple:
    """
    Draw random wind parameters and place ONE episode at a random time, leaving
    at least ``min_calm_before_s`` of calm flight before it (so a pre-trigger
    reference exists, as it would in a real flight that starts calm).
    """
    import config as C
    cfg = cfg or C
    rng = np.random.default_rng(rng)
    params = sample_wind_params(rng, severity, cfg)
    n = len(accel_raw)
    dur = int(params["duration_s"] * fs)
    earliest = int((min_calm_before_s + cfg.FILTER_SETTLE_S) * fs)
    latest = n - dur - int(1.0 * fs)
    if latest <= earliest:                          # short flight: shorten the episode
        params["duration_s"] = max(4.0, (n - earliest - int(1.5 * fs)) / fs)
        dur = int(params["duration_s"] * fs)
        latest = max(earliest + 1, n - dur - int(0.5 * fs))
    onset = int(rng.integers(earliest, latest))
    return inject_wind(accel_raw, fs, params, onset, cfg.WIND_ALTITUDE_M, cfg.WIND_LOAD_REF_MPS)
