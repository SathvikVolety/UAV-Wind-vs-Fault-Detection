"""
Dryden Wind Turbulence Model — synthetic gust generation for injecting
realistic outdoor turbulence onto DronePropA's indoor, gust-free IMU data.
"""

import numpy as np
from scipy import signal


def generate_dryden_gust(
    duration_s: float,
    fs: float,
    airspeed_mps: float = 2.0,
    altitude_m: float = 1.0,
    turbulence_level: str = "moderate",
    seed: int | None = None,
) -> dict:
    """
    Generate stochastic wind-gust velocity AND acceleration time series
    (u, v, w axes) using the Dryden Turbulence Model, low-altitude form
    (MIL-F-8785C, valid for h < ~300 m / 1000 ft).

    Returns a dict with 't', 'u_vel','v_vel','w_vel' (m/s),
    'u_acc','v_acc','w_acc' (m/s^2).
    """
    if airspeed_mps <= 0.1:
        raise ValueError(
            "Dryden's frozen-turbulence assumption requires airspeed > 0. "
            "For near-hover cases, use a small nominal 'encounter velocity' "
            "(e.g. ambient wind speed) instead of true vehicle airspeed."
        )

    ft2m = 0.3048
    kt2mps = 0.514444

    h_ft = max(altitude_m / ft2m, 10.0)

    W20_table = {"light": 15.0, "moderate": 30.0, "severe": 45.0}
    W20_kt = W20_table.get(turbulence_level, 30.0)

    L_w_ft = h_ft
    L_uv_ft = h_ft / (0.177 + 0.000823 * h_ft) ** 1.2

    sigma_w_kt = 0.1 * W20_kt
    sigma_uv_kt = sigma_w_kt / (0.177 + 0.000823 * h_ft) ** 0.4

    L_u = L_v = L_uv_ft * ft2m
    L_w = L_w_ft * ft2m
    sigma_u = sigma_v = sigma_uv_kt * kt2mps
    sigma_w = sigma_w_kt * kt2mps

    V = airspeed_mps
    t = np.arange(0, duration_s, 1.0 / fs)
    n = len(t)
    rng = np.random.default_rng(seed)

    def _white_noise():
        return rng.standard_normal(n) * np.sqrt(fs)

    def _filters_u(sigma, L, V):
        K = sigma * np.sqrt(2 * V / (np.pi * L))
        num_vel = [K]
        num_acc = [K, 0.0]
        den = [1.0, V / L]
        return signal.lti(num_vel, den), signal.lti(num_acc, den)

    def _filters_vw(sigma, L, V):
        K = sigma * np.sqrt(V / (np.pi * L))
        tau = L / V
        num_vel = [K * np.sqrt(3) * tau, K]
        num_acc = [K * np.sqrt(3) * tau, K, 0.0]
        den = [tau**2, 2 * tau, 1.0]
        return signal.lti(num_vel, den), signal.lti(num_acc, den)

    sys_u_vel, sys_u_acc = _filters_u(sigma_u, L_u, V)
    sys_v_vel, sys_v_acc = _filters_vw(sigma_v, L_v, V)
    sys_w_vel, sys_w_acc = _filters_vw(sigma_w, L_w, V)

    noise_u, noise_v, noise_w = _white_noise(), _white_noise(), _white_noise()

    _, u_vel, _ = signal.lsim(sys_u_vel, noise_u, t, interp=False)
    _, v_vel, _ = signal.lsim(sys_v_vel, noise_v, t, interp=False)
    _, w_vel, _ = signal.lsim(sys_w_vel, noise_w, t, interp=False)

    _, u_acc, _ = signal.lsim(sys_u_acc, noise_u, t, interp=False)
    _, v_acc, _ = signal.lsim(sys_v_acc, noise_v, t, interp=False)
    _, w_acc, _ = signal.lsim(sys_w_acc, noise_w, t, interp=False)

    return {
        "t": t,
        "u_vel": u_vel, "v_vel": v_vel, "w_vel": w_vel,
        "u_acc": u_acc, "v_acc": v_acc, "w_acc": w_acc,
    }


def inject_gust_burst(
    clean_signal: np.ndarray,
    fs: float,
    onset_idx: int,
    burst_duration_s: float = 1.5,
    axis_accel: np.ndarray | None = None,
    rise_frac: float = 0.15,
    decay_rate: float = 3.0,
) -> np.ndarray:
    """
    Superimpose a Dryden-generated acceleration burst onto one axis of a
    clean IMU acceleration array, starting at onset_idx.

    decay_rate: controls how sharply the burst fades (envelope ~ exp(-decay_rate*x)).
        Higher = faster/sharper decay (dies out quickly, easy case).
        Lower  = slower decay (still elevated by the end of the burst,
        a harder/more realistic case that resembles a lingering disturbance).
        RANDOMIZE this across generated examples so the "gust" class isn't
        always the same trivial shape -- see train_stage2.py.
    """
    n_burst = int(burst_duration_s * fs)
    if axis_accel is None:
        raise ValueError("Pass a gust acceleration array (see generate_dryden_gust).")

    gust = axis_accel[:n_burst].copy()
    n_burst = len(gust)

    n_rise = max(1, int(rise_frac * n_burst))
    n_decay = n_burst - n_rise
    envelope = np.concatenate([
        np.hanning(2 * n_rise)[:n_rise],
        np.exp(-decay_rate * np.linspace(0, 1, n_decay)),
    ])

    out = clean_signal.copy()
    end_idx = min(onset_idx + n_burst, len(out))
    out[onset_idx:end_idx] += (gust * envelope)[: end_idx - onset_idx]
    return out