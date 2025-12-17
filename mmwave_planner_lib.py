import json
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import h5py
import numpy as np
import matplotlib.pyplot as plt


def _upsampled_time_axis(time_s: np.ndarray, upsample_factor: int) -> np.ndarray:
    """
    Build a densified time axis with length (Nt-1)*U + 1.

    For each interval [t_i, t_{i+1}), we place U samples (including t_i, excluding t_{i+1}),
    and finally append t_{Nt-1}.
    Works for non-uniform sampling.
    """
    t = np.asarray(time_s, dtype=float).ravel()
    if t.size < 2:
        return t.copy()
    U = int(upsample_factor)
    if U < 1:
        raise ValueError("upsample_factor must be >= 1")
    if U == 1:
        return t.copy()

    # Ensure strictly increasing (allow tiny numerical noise)
    if np.any(np.diff(t) <= 0):
        raise ValueError("time_s must be strictly increasing")

    chunks = []
    for i in range(t.size - 1):
        t0, t1 = float(t[i]), float(t[i + 1])
        dt = (t1 - t0) / U
        chunks.append(t0 + dt * np.arange(U, dtype=float))
    return np.concatenate([*chunks, np.array([t[-1]], dtype=float)], axis=0)


def generate_equivalent_channel_time_series(
    time_s: np.ndarray,
    H_complex: np.ndarray,
    upsample_factor: int = 30,
    interp_domain: str = "polar",
    fading_strength: float = 0.20,
    fading_tau_s: float | None = None,
    max_doppler_hz: float | None = None,
    phase_drift_std_rad_per_s: float = 0.0,
    delay_slope_drift_std_rad_per_s: float = 0.0,
    fading_per_subcarrier: bool = False,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create an "equivalent" (denser-in-time) channel series from sparse measured snapshots.

    This is meant for teaching / lab emulation: you keep the measured large-scale evolution
    (by interpolation), but you can inject controllable small-scale fading and fast phase drift
    so students must design training spacing / pilot grids.

    Inputs
    ------
    time_s:
        1D array [Nt] of snapshot times in seconds (strictly increasing).
    H_complex:
        Complex channel frequency response with time on axis 0.
        Typical shape: [Nt, Nf] (from step2_compute_maps()["H_complex"]).
        Any trailing dimensions are allowed (e.g., [Nt, Nf, ...]).
    upsample_factor:
        Number of virtual snapshots inserted per original interval.
        Output length = (Nt-1)*upsample_factor + 1.
    interp_domain:
        "polar" (default): interpolate magnitude + unwrapped phase along time (usually smoother).
        "complex": interpolate real/imag parts along time.
    fading_strength:
        Strength alpha of multiplicative complex fading around 1.0:
          H_eq(t) = H_interp(t) * (1 + alpha * u(t))
        where u(t) is a correlated complex Gaussian (AR(1)). alpha=0 disables fading injection.
    fading_tau_s / max_doppler_hz:
        Controls temporal correlation of u(t). Provide either:
        - fading_tau_s: correlation time constant (seconds), or
        - max_doppler_hz: approximate via tau ≈ 1/(2π fD).
        If neither is provided, tau defaults to the *median* original snapshot spacing.
    phase_drift_std_rad_per_s:
        Random-walk common phase error (CPE) rate (radians per second, 1sigma).
        Applies a time-varying exp(j*phi(t)) on top of everything.
    delay_slope_drift_std_rad_per_s:
        Random-walk linear phase-vs-subcarrier slope drift rate (rad/s, 1sigma).
        This mimics small delay / timing drift: exp(j * slope(t) * k_norm).
    fading_per_subcarrier:
        If True, u(t) is generated per subcarrier (more challenging, heavier compute).
        If False (default), a single u(t) is applied across frequency (CPE-like fading).
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    time_eq_s:
        1D array of densified times.
    H_eq:
        Complex channel series at time_eq_s with same trailing dims as H_complex.
    """
    t = np.asarray(time_s, dtype=float).ravel()
    H = np.asarray(H_complex)
    if H.shape[0] != t.size:
        raise ValueError("H_complex must have time axis on axis 0 with length len(time_s)")
    if t.size < 2:
        return t.copy(), H.copy()

    U = int(upsample_factor)
    if U < 1:
        raise ValueError("upsample_factor must be >= 1")

    t_eq = _upsampled_time_axis(t, U)

    # ---- interpolate along time axis (axis=0) ----
    X = H.reshape((H.shape[0], -1))  # [Nt, Ncol]
    Ncol = int(X.shape[1])
    X_eq = np.zeros((t_eq.size, Ncol), dtype=np.complex64)

    dom = str(interp_domain).lower().strip()
    if dom not in ("polar", "complex"):
        raise ValueError("interp_domain must be 'polar' or 'complex'")

    if dom == "complex":
        # Interpolate real and imag separately (fast + robust).
        for c in range(Ncol):
            xr = np.asarray(np.real(X[:, c]), dtype=float)
            xi = np.asarray(np.imag(X[:, c]), dtype=float)
            X_eq[:, c] = (np.interp(t_eq, t, xr) + 1j * np.interp(t_eq, t, xi)).astype(np.complex64)
    else:
        # Interpolate magnitude + unwrapped phase (usually smoother in time).
        for c in range(Ncol):
            x = np.asarray(X[:, c], dtype=np.complex64)
            mag = np.abs(x).astype(float)
            ph = np.unwrap(np.angle(x)).astype(float)
            mag_i = np.interp(t_eq, t, mag)
            ph_i = np.interp(t_eq, t, ph)
            X_eq[:, c] = (mag_i * np.exp(1j * ph_i)).astype(np.complex64)

    # ---- inject correlated fading around 1.0 (optional) ----
    rng = np.random.default_rng(seed)
    alpha = float(fading_strength)
    dt_eq = np.diff(t_eq)
    dt_med = float(np.median(dt_eq)) if dt_eq.size else 0.0

    tau = fading_tau_s
    if tau is None and max_doppler_hz is not None:
        fD = float(max_doppler_hz)
        tau = (1.0 / (2.0 * np.pi * max(fD, 1e-12))) if fD > 0 else None
    if tau is None:
        # Default: "one step" correlation roughly over a snapshot interval
        tau = max(float(np.median(np.diff(t))), 1e-6)
    tau = float(tau)

    if alpha > 0:
        if fading_per_subcarrier:
            u = np.zeros((t_eq.size, Ncol), dtype=np.complex64)
            u[0, :] = (rng.normal(size=Ncol) + 1j * rng.normal(size=Ncol)).astype(np.complex64) / np.sqrt(2.0)
            for n in range(1, t_eq.size):
                dtn = float(t_eq[n] - t_eq[n - 1])
                rho = float(np.exp(-dtn / max(tau, 1e-12)))
                w = (rng.normal(size=Ncol) + 1j * rng.normal(size=Ncol)).astype(np.complex64) / np.sqrt(2.0)
                u[n, :] = (rho * u[n - 1, :] + np.sqrt(max(0.0, 1.0 - rho * rho)) * w).astype(np.complex64)
        else:
            u = np.zeros((t_eq.size, 1), dtype=np.complex64)
            u[0, 0] = np.complex64(rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)
            for n in range(1, t_eq.size):
                dtn = float(t_eq[n] - t_eq[n - 1])
                rho = float(np.exp(-dtn / max(tau, 1e-12)))
                w = np.complex64(rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)
                u[n, 0] = (rho * u[n - 1, 0] + np.sqrt(max(0.0, 1.0 - rho * rho)) * w).astype(np.complex64)

        X_eq = (X_eq * (1.0 + alpha * u)).astype(np.complex64)

    # ---- inject phase drift (CPE) and/or linear phase slope drift ----
    if phase_drift_std_rad_per_s > 0.0 or delay_slope_drift_std_rad_per_s > 0.0:
        dts = np.diff(t_eq, prepend=t_eq[0])

    if phase_drift_std_rad_per_s > 0.0:
        sigma = float(phase_drift_std_rad_per_s)
        phi = np.cumsum(rng.normal(scale=sigma * dts, size=t_eq.size)).astype(float)
        X_eq = (X_eq * np.exp(1j * phi)[:, None]).astype(np.complex64)

    if delay_slope_drift_std_rad_per_s > 0.0:
        sigma = float(delay_slope_drift_std_rad_per_s)
        slope = np.cumsum(rng.normal(scale=sigma * dts, size=t_eq.size)).astype(float)
        # Apply a linear phase slope vs. subcarrier index (mimics small timing/delay drift).
        # Implemented along H's 2nd dimension (frequency) when available; repeated across other trailing dims.
        if H.ndim >= 2:
            Nf = int(H.shape[1])
        else:
            Nf = Ncol
        k_norm = np.linspace(-0.5, 0.5, Nf, dtype=float)  # centered, unitless

        X3 = X_eq.reshape((t_eq.size, Nf, -1))
        X3 *= np.exp(1j * (slope[:, None, None] * k_norm[None, :, None])).astype(np.complex64)
        X_eq = X3.reshape((t_eq.size, Ncol)).astype(np.complex64)

    H_eq = X_eq.reshape((t_eq.size, *H.shape[1:]))
    return t_eq, H_eq

def valid_time_mask_for_link(h5_file_path: str, tx: int, rx: int) -> np.ndarray:
    """Create a mask of valid time indices for a given (tx, rx) link."""
    with h5py.File(h5_file_path, "r") as f:
        ts_local = f["timestamps"][:]
        R = f["R"]
        Nt = R.shape[0]
        base_mask = ts_local != 0
        nonzero_mask = np.zeros(Nt, dtype=bool)
        for t in range(Nt):
            if not base_mask[t]:
                continue
            slice_tr = np.asarray(R[t, :, tx, rx, :])
            nonzero_mask[t] = np.any(np.abs(slice_tr) > 0)
        return base_mask & nonzero_mask


def compute_freq_time_map(R: np.ndarray, freq: np.ndarray, ts: np.ndarray, tx: int, rx: int, ch: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Nt, Nf, _, _, _ = R.shape
    H = np.zeros((Nt, Nf), dtype=float)
    for t in range(Nt):
        H[t, :] = np.abs(R[t, :, tx, rx, ch])
    H_db = 20.0 * np.log10(np.maximum(H, 1e-12))
    freq_GHz = freq / 1e9
    time_s = (ts - ts[0]) / 1e9
    return freq_GHz, time_s, H_db

def step2_compute_maps(h5_path: str, tx: int, rx: int, ch: int, clean_invalid: bool = False) -> Dict[str, np.ndarray]:
    with h5py.File(h5_path, 'r') as f:
        R = f['R']
        freq = f['frequency'][:]
        ts = f['timestamps'][:]
        fGHz, t_s, H_db = compute_freq_time_map(R, freq, ts, tx, rx, ch)

        # Complex frequency response over time (Nt x Nf) for the selected link/channel
        H_complex = np.asarray(R[:, :, tx, rx, ch])

    if not clean_invalid:
        return {
            "freq_GHz": fGHz,
            "time_s": t_s,
            "H_db": H_db,
            "H_complex": H_complex,
        }

    # Clean invalid time samples using valid_time_mask_for_link
    valid_mask = valid_time_mask_for_link(h5_path, tx, rx)
    t_valid_idx = np.where(valid_mask)[0]
    Nf = int(H_db.shape[1])

    if t_valid_idx.size == 0:
        return {
            "freq_GHz": fGHz,
            "time_s": np.array([], dtype=float),
            "H_db": np.zeros((0, Nf), dtype=float),
            "H_complex": np.zeros((0, Nf), dtype=np.complex64),
        }

    # Re-zero time axis to the first valid timestamp
    t0 = ts[t_valid_idx[0]]
    time_s_clean = (ts[t_valid_idx] - t0) / 1e9

    return {
        "freq_GHz": fGHz,
        "time_s": time_s_clean,
        "H_db": H_db[valid_mask, :],
        "H_complex": H_complex[valid_mask, :],
    }


def plot_freq_time_map(freq_GHz: np.ndarray, time_s: np.ndarray, H_db: np.ndarray, title: str = "Frequency–Time |H|") -> None:
    extent = [float(freq_GHz[0]), float(freq_GHz[-1]), 0.0, float(time_s[-1])]
    plt.figure(figsize=(12, 5))
    plt.imshow(H_db, aspect="auto", origin="lower", extent=extent, cmap="inferno", vmax=-50, vmin=-100)
    plt.colorbar(label="|H| (dB)")
    plt.title(title)
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Time (s)")
    plt.grid(False)
    plt.show()


def list_links(h5_path: str) -> Tuple[List[Tuple[int, int]], int]:
    """Return [(tx, rx), ...] and number of RX channels per radar (NrxCh)."""
    with h5py.File(h5_path, 'r') as f:
        Nt, Nf, Ntx, Nrx, NrxCh = f['R'].shape
        links = [(tx, rx) for tx in range(Ntx) for rx in range(Nrx)]
    return links, NrxCh

def _estimate_snr_db_from_pdp(Hf: np.ndarray) -> float:
    H_td = np.fft.ifft(Hf)
    p = np.abs(H_td) ** 2
    if not np.any(p > 0):
        return np.nan
    peak_idx = int(np.argmax(p))
    guard = max(1, len(p) // 64)
    left = max(0, peak_idx - guard)
    right = min(len(p), peak_idx + guard + 1)
    noise_bins = np.concatenate([p[:left], p[right:]]) if (left > 0 or right < len(p)) else p
    noise_power = float(np.median(noise_bins)) if noise_bins.size else float(np.median(p))
    noise_power = max(noise_power, 1e-12)
    snr_lin = float(p[peak_idx] / noise_power)
    return 10.0 * np.log10(max(snr_lin, 1e-12))


def step3_compute_snr_per_channel(
    h5_path: str,
    tx: int,
    rx: int,
    snr_clip_db: Tuple[float, float] = (-5.0, 40.0),
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    with h5py.File(h5_path, "r") as f:
        R = f["R"]
        ts = f["timestamps"][:]
        Nt, _, _, _, NrxCh = R.shape

        valid_indices = []
        for t in range(Nt):
            has_signal = False
            for ch in range(NrxCh):
                Hf = np.asarray(R[t, :, tx, rx, ch])
                if np.any(np.abs(Hf) > 0):
                    has_signal = True
                    break
            if has_signal:
                valid_indices.append(t)
        valid_indices = np.asarray(valid_indices, dtype=int)

        if valid_indices.size == 0:
            return {ch: np.array([], dtype=float) for ch in range(NrxCh)}, np.array([], dtype=float)

        t_s = (ts[valid_indices] - ts[valid_indices[0]]) / 1e9
        snr_db_per_ch: Dict[int, np.ndarray] = {}

        for ch in range(NrxCh):
            snr_list = []
            for t in valid_indices:
                Hf = np.asarray(R[t, :, tx, rx, ch])
                if not np.any(np.abs(Hf) > 0):
                    snr_list.append(np.nan)
                    continue
                snr_db = _estimate_snr_db_from_pdp(Hf)
                snr_db = float(np.clip(snr_db, snr_clip_db[0], snr_clip_db[1]))
                snr_list.append(snr_db)
            snr_db_per_ch[ch] = np.asarray(snr_list, dtype=float)

        return snr_db_per_ch, t_s


def select_best_rx_channel_by_median_snr(snr_db_per_ch: Dict[int, np.ndarray]) -> int:
    medians = []
    for ch, s in snr_db_per_ch.items():
        if s.size:
            med = float(np.nanmedian(s))
        else:
            med = -np.inf
        medians.append((ch, med))
    medians.sort(key=lambda x: x[1], reverse=True)
    return int(medians[0][0]) if medians else 0


def plot_snr_per_channel(
    time_s: np.ndarray,
    snr_db_per_ch: Dict[int, np.ndarray],
    best_channel: Optional[int] = None,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    for ch, s in snr_db_per_ch.items():
        style = {"linewidth": 2.0, "alpha": 0.9} if (best_channel is not None and ch == best_channel) else {"linewidth": 1.0, "alpha": 0.6}
        ax.plot(time_s, s, label=f"RX{ch}", **style)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("SNR (dB)")
    if title:
        ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    return ax


def step4_compute_c_of_f_per_channel(
    h5_path: str,
    tx: int,
    rx: int,
    snr_db_per_ch: Dict[int, np.ndarray],
    normalize_gains: bool = True,
) -> Tuple[Dict[int, np.ndarray], np.ndarray, np.ndarray, float]:
    with h5py.File(h5_path, "r") as f:
        R = f["R"]
        freq = f["frequency"][:]
        ts = f["timestamps"][:]
        Nt, Nf, _, _, NrxCh = R.shape

        valid_indices = []
        for t in range(Nt):
            ok = False
            for ch in range(NrxCh):
                if np.any(np.abs(R[t, :, tx, rx, ch]) > 0):
                    ok = True
                    break
            if ok:
                valid_indices.append(t)
        valid_indices = np.asarray(valid_indices, dtype=int)

        delta_f = float(np.mean(np.diff(freq)))
        if valid_indices.size == 0:
            return {ch: np.zeros((0, Nf), dtype=float) for ch in range(NrxCh)}, np.array([], dtype=float), freq / 1e9, delta_f

        t_s = (ts[valid_indices] - ts[valid_indices[0]]) / 1e9
        C_per_ch: Dict[int, np.ndarray] = {}

        for ch in range(NrxCh):
            snr_arr = snr_db_per_ch.get(ch, np.array([], dtype=float))
            if snr_arr.size != len(valid_indices):
                snr_arr = snr_arr[: len(valid_indices)]
            c_map = np.zeros((len(valid_indices), Nf), dtype=float)
            for i, t in enumerate(valid_indices):
                if i >= snr_arr.size:
                    break
                Hf = np.asarray(R[t, :, tx, rx, ch])
                if not np.any(np.abs(Hf) > 0):
                    continue
                gains = np.abs(Hf) ** 2
                if normalize_gains:
                    m = float(np.mean(gains))
                    m = m if m > 0 else 1.0
                    gains = gains / m
                snr_lin = 10.0 ** (float(snr_arr[i]) / 10.0) if np.isfinite(snr_arr[i]) else 0.0
                c_map[i, :] = np.log2(1.0 + snr_lin * gains)
            C_per_ch[ch] = c_map

        return C_per_ch, t_s, freq / 1e9, delta_f


def step4_capacity_from_c_of_f(C_per_ch: Dict[int, np.ndarray], delta_f: float) -> Dict[int, np.ndarray]:
    cap: Dict[int, np.ndarray] = {}
    for ch, Z in C_per_ch.items():
        cap[ch] = delta_f * np.sum(Z, axis=1) if Z.size else np.array([], dtype=float)
    return cap


def plot_c_of_f_heatmap(
    time_s: np.ndarray,
    freq_GHz: np.ndarray,
    C_per_ch: Dict[int, np.ndarray],
    channel: int,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    cmap: str = "inferno",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    Z = C_per_ch[channel]
    if Z.size == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return ax
    X, Y = np.meshgrid(freq_GHz, time_s, indexing="xy")
    im = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Time (s)")
    if title:
        ax.set_title(title)
    plt.colorbar(im, ax=ax, label="bits/s/Hz")
    return ax


def plot_capacity_series(
    time_s: np.ndarray,
    capacity_bits_per_s_per_ch: Dict[int, np.ndarray],
    channel: int,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    y = capacity_bits_per_s_per_ch[channel]*1e-9
    if y.size == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return ax
    ax.plot(time_s, y, linewidth=2.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Capacity (Gbits/s)")
    if title:
        ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.3)
    return ax


def _first_valid_frame_indices(R: np.ndarray, tx: int, rx: int) -> np.ndarray:
    Nt = R.shape[0]
    NrxCh = R.shape[-1]
    valid = []
    for t in range(Nt):
        for ch in range(NrxCh):
            if np.any(np.abs(R[t, :, tx, rx, ch]) > 0):
                valid.append(t)
                break
    return np.asarray(valid, dtype=int)


# def compute_rms_delay_spread_from_Hf(
#     Hf: np.ndarray,
#     delta_f: float,
#     power_threshold_db: float = 30.0,
# ) -> Tuple[float, np.ndarray, np.ndarray]:
#     """
#     Returns:
#       - ds_rms_s: RMS delay spread in seconds
#       - tau_s: delay axis aligned so peak is at 0
#       - pdp: normalized power delay profile (sums to 1 on selected window)
#     """
#     Nf = int(Hf.size)
#     h = np.fft.ifft(Hf)
#     p = np.abs(h) ** 2
#     if not np.any(p > 0):
#         return 0.0, np.arange(Nf) / (Nf * delta_f), np.zeros(Nf, dtype=float)

#     peak = int(np.argmax(p))
#     p = np.roll(p, -peak)
#     tau_s = ((np.arange(Nf) - peak) % Nf) / (Nf * delta_f)

#     p_peak = float(np.max(p))
#     p_db = 10.0 * np.log10(np.maximum(p, 1e-15))
#     p_peak_db = 10.0 * np.log10(max(p_peak, 1e-15))
#     mask = p_db >= (p_peak_db - power_threshold_db)
#     if not np.any(mask):
#         mask = np.ones_like(p, dtype=bool)

#     p_sel = p[mask]
#     tau_sel = tau_s[mask]
#     w = p_sel / float(np.sum(p_sel))

#     mean_tau = float(np.sum(w * tau_sel))
#     ds_rms_s = float(np.sqrt(np.sum(w * (tau_sel - mean_tau) ** 2)))
#     return ds_rms_s, tau_s, p / float(np.sum(p))


def compute_rms_delay_spread_from_Hf(
    Hf: np.ndarray,
    delta_f: float,
    power_threshold_db: float = 30.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Returns:
      - ds_rms_s: RMS delay spread in seconds
      - tau_s: delay axis aligned so peak is at 0
      - pdp: normalized power delay profile
    """
    Nf = int(Hf.size)
    # 1. Compute PDP
    h = np.fft.ifft(Hf)
    p = np.abs(h) ** 2
    
    if not np.any(p > 0):
        return 0.0, np.arange(Nf) / (Nf * delta_f), np.zeros(Nf, dtype=float)

    # 2. Find Peak and Roll
    peak = int(np.argmax(p))
    p = np.roll(p, -peak)

    # 3. Create a centered time axis allowing negative delays
    time_indices = np.fft.fftfreq(Nf, d=1.0) * Nf  # [-N/2 ... N/2] approx
    
    tau_s = time_indices / (Nf * delta_f)

    # 4. Thresholding
    p_peak = float(np.max(p))
    p_db = 10.0 * np.log10(np.maximum(p, 1e-15))
    p_peak_db = 10.0 * np.log10(max(p_peak, 1e-15))
    
    mask = p_db >= (p_peak_db - power_threshold_db)
    if not np.any(mask):
        mask = np.ones_like(p, dtype=bool)

    p_sel = p[mask]
    tau_sel = tau_s[mask]
    
    # Normalize power
    w = p_sel / float(np.sum(p_sel))

    # 5. Compute RMS
    mean_tau = float(np.sum(w * tau_sel))
    ds_rms_s = float(np.sqrt(np.sum(w * (tau_sel - mean_tau) ** 2)))
    
    # Return the full (rolled) PDP and centered axis for plotting
    return ds_rms_s, tau_s, p / float(np.sum(p))

def step5_compute_rms_delay_spread_series(
    h5_path: str,
    tx: int,
    rx: int,
    channel: int,
    power_threshold_db: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      - time_s: time axis for valid frames
      - ds_rms_s: RMS delay spread per valid frame (seconds)
    """
    with h5py.File(h5_path, "r") as f:
        R = f["R"]
        freq = f["frequency"][:]
        ts = f["timestamps"][:]
        delta_f = float(np.mean(np.diff(freq)))
        valid_idx = _first_valid_frame_indices(R, tx, rx)
        if valid_idx.size == 0:
            return np.array([], dtype=float), np.array([], dtype=float)
        time_s = (ts[valid_idx] - ts[valid_idx[0]]) / 1e9

        ds_list = []
        for t in valid_idx:
            Hf = np.asarray(R[t, :, tx, rx, channel])
            if not np.any(np.abs(Hf) > 0):
                ds_list.append(0.0)
                continue
            ds_s, _, _ = compute_rms_delay_spread_from_Hf(Hf, delta_f, power_threshold_db)
            ds_list.append(ds_s)
        return time_s, np.asarray(ds_list, dtype=float)



def plot_phase_across_subcarriers_t0(
    h5_path: str,
    tx: int,
    rx: int,
    channel: int,
    f_start: float = 77,
    f_end: float = 81,
    unwrap: bool = True,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Phase vs frequency at the first valid frame (T=0 in the valid set).
    """
    with h5py.File(h5_path, "r") as f:
        R = f["R"]
        freq_GHz = f["frequency"][:] / 1e9
        valid_idx = _first_valid_frame_indices(R, tx, rx)
        if valid_idx.size == 0:
            if ax is None:
                _, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            return ax

        t0 = int(valid_idx[0])
        Hf = np.asarray(R[t0, :, tx, rx, channel])
        phase = np.angle(Hf)
        if unwrap:
            phase = np.unwrap(phase)

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 3))
        ax.plot(freq_GHz, phase, linewidth=1.8)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Phase (rad)")
        ax.set_xlim(f_start, f_end)
        if title:
            ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.3)
        return ax




# --------------------------- Modulation dictionary ---------------------------

@dataclass
class Modem:
    M: int
    constellation: np.ndarray  # complex shape [M]
    bits_per_symbol: int

    def map(self, bits: np.ndarray) -> np.ndarray:
        """Map bits (0/1) to constellation points (Gray-coded for QAM)."""
        bps = self.bits_per_symbol
        assert bits.ndim == 1 and bits.size % bps == 0
        idx = np.packbits(bits.astype(np.uint8), bitorder='big')
        # packbits works by bytes; handle arbitrary length
        num_syms = bits.size // bps
        # Build indices by groups of bps bits
        idx = idx[: int(np.ceil(num_syms * bps / 8))]
        # Convert per-symbol manually
        syms = np.zeros(num_syms, dtype=np.complex64)
        for k in range(num_syms):
            val = 0
            for b in range(bps):
                bit = int(bits[k * bps + b])
                val = (val << 1) | bit
            syms[k] = self.constellation[val]
        return syms

    def demap_hard(self, y: np.ndarray) -> np.ndarray:
        """Nearest-neighbor hard demapper returning bits 0/1."""
        const = self.constellation[None, :]
        d2 = np.abs(y[:, None] - const) ** 2
        idx = np.argmin(d2, axis=1)
        bps = self.bits_per_symbol
        out = np.zeros(idx.size * bps, dtype=np.uint8)
        for i, v in enumerate(idx):
            for b in range(bps):
                out[i * bps + (bps - 1 - b)] = (v >> b) & 1
        return out.astype(np.int8)


def qam_constellation(M: int) -> np.ndarray:
    """
    Gray-mapped rectangular QAM constellation normalized to unit average power.

    Supported M: {2, 4, 16, 64, 128, 256}.
    - M=2: BPSK on real axis
    - others: rectangular QAM with independent Gray coding on I and Q axes

    IMPORTANT:
      The returned array is indexed by the *binary* symbol index (i.e. the bit pattern interpreted
      as an integer). The mapping from bits->symbol is Gray-coded internally, so the existing
      Modem.map()/demap_hard() (which use binary indices) automatically become Gray-mapped.
    """
    M = int(M)
    if M == 2:
        return np.array([-1.0, 1.0], dtype=np.complex64)

    if M not in (4, 16, 64, 128, 256):
        raise ValueError("Unsupported QAM size")

    bps = int(np.log2(M))
    if 2**bps != M:
        raise ValueError("M must be a power of two")

    # Split bits into I and Q (rectangular for odd bps, e.g. 128-QAM = 16x8)
    q_bits = bps // 2
    i_bits = bps - q_bits  # i_bits >= q_bits
    Mi = 1 << i_bits
    Mq = 1 << q_bits

    # Odd integer amplitude levels (standard rectangular QAM), centered at 0
    def _levels(L: int) -> np.ndarray:
        return np.arange(-(L - 1), L, 2, dtype=float)  # e.g. L=4 -> [-3,-1,1,3]

    levels_i = _levels(Mi)
    levels_q = _levels(Mq) if Mq > 1 else np.array([0.0], dtype=float)

    const = np.zeros((M,), dtype=np.complex64)
    for b in range(M):
        i_bin = b >> q_bits
        q_bin = b & ((1 << q_bits) - 1) if q_bits > 0 else 0
        # Gray code per axis
        i_g = i_bin ^ (i_bin >> 1)
        q_g = q_bin ^ (q_bin >> 1) if q_bits > 0 else 0
        const[b] = np.complex64(levels_i[i_g] + 1j * levels_q[q_g])

    # Normalize to unit average power
    const = (const / np.sqrt(np.mean(np.abs(const) ** 2))).astype(np.complex64)
    return const


def make_modem(M: int) -> Modem:
    const = qam_constellation(M)
    bps = int(np.log2(M))
    return Modem(M=M, constellation=const, bits_per_symbol=bps)


# --------------------------- Teaching OFDM resource grid (training + pilots) ---------------------------

@dataclass
class TeachingResourceGrid:
    """
    2D resource grid description for teaching:
      - time axis: n_sym symbols (typically 14 * n_rb_time)
      - frequency axis: n_sc subcarriers (fixed 1024 in your lab)

    The masks are RE-level (resource element) masks:
      training_mask[s, k] True means RE belongs to a training symbol (usually whole symbol).
      pilot_mask[s, k] True means RE is a pilot (sparse).

    The combined_map uses integers:
      0=data, 1=pilot, 2=training
    """

    n_sc: int
    n_sym: int
    n_rb_time: int
    sym_per_rb: int
    n_pilots: int
    training_mask: np.ndarray  # bool [n_sym, n_sc]
    pilot_mask: np.ndarray  # bool [n_sym, n_sc]
    combined_map: np.ndarray  # uint8 [n_sym, n_sc]
    meta: Dict[str, float | int | str | bool]


def build_teaching_resource_grid(
    n_sc: int = 1024,
    n_rb_time: int = 10,
    sym_per_rb: int = 14,
    # Training (periodic full-symbol training)
    training_enabled: bool = True,
    training_period_sym: int = 14,
    training_len_sym: int = 1,
    training_offset_sym: int = 0,
    # Pilots (optional, with per-symbol frequency offset / slope)
    pilots_enabled: bool = True,
    pilot_period_sc: int = 16,
    pilot_period_sym: int = 1,
    pilot_offset_sc: int = 0,
    pilot_offset_sym: int = 0,
    pilot_shift_sc_per_sym: int = 0,
    pilot_wrap: bool = True,
    print_overhead: bool = True,
) -> TeachingResourceGrid:
    """
    Build a 2D [n_sym, n_sc] mask for training and pilots.

    Time axis layout follows "10 resource blocks of 14 symbols":
      n_sym = n_rb_time * sym_per_rb  (default 140)

    Training model:
      Training occupies full OFDM symbols (all subcarriers), repeating every training_period_sym,
      starting at training_offset_sym, for training_len_sym consecutive symbols.

    Pilot model:
      Pilots are combs in frequency on selected symbols. On a symbol s:
        if (s - pilot_offset_sym) % pilot_period_sym == 0:
            pilot bins = pilot_offset_sc + pilot_shift_sc_per_sym*(s - pilot_offset_sym) + m*pilot_period_sc
      If pilot_wrap=True, bins wrap mod n_sc; otherwise bins outside [0,n_sc) are dropped.

    Returns a TeachingResourceGrid with separate masks + combined integer map:
      0=data, 1=pilot, 2=training (training overrides pilot).
    """
    n_sc = int(n_sc)
    n_rb_time = int(n_rb_time)
    sym_per_rb = int(sym_per_rb)
    if n_sc <= 0:
        raise ValueError("n_sc must be > 0")
    if n_rb_time <= 0 or sym_per_rb <= 0:
        raise ValueError("n_rb_time and sym_per_rb must be > 0")

    n_sym = n_rb_time * sym_per_rb
    training_mask = np.zeros((n_sym, n_sc), dtype=bool)
    pilot_mask = np.zeros((n_sym, n_sc), dtype=bool)

    # ---- training symbols ----
    if training_enabled:
        period = int(training_period_sym)
        length = int(training_len_sym)
        offset = int(training_offset_sym)
        if period <= 0:
            raise ValueError("training_period_sym must be > 0")
        if length <= 0:
            raise ValueError("training_len_sym must be > 0")
        if offset < 0:
            raise ValueError("training_offset_sym must be >= 0")

        s = offset
        while s < n_sym:
            for j in range(length):
                sj = s + j
                if 0 <= sj < n_sym:
                    training_mask[sj, :] = True
            s += period

    # ---- pilots ----
    if pilots_enabled:
        p_sc = int(pilot_period_sc)
        p_sym = int(pilot_period_sym)
        o_sc = int(pilot_offset_sc)
        o_sym = int(pilot_offset_sym)
        d_sc = int(pilot_shift_sc_per_sym)
        if p_sc <= 0:
            raise ValueError("pilot_period_sc must be > 0")
        if p_sym <= 0:
            raise ValueError("pilot_period_sym must be > 0")

        for s in range(n_sym):
            if training_mask[s, 0]:
                continue  # training overrides pilots
            if (s - o_sym) % p_sym != 0:
                continue

            base = o_sc + d_sc * (s - o_sym)
            # Build a full comb in frequency
            if pilot_wrap:
                # cover all bins exactly once per period_sc
                bins = (base + p_sc * np.arange(int(np.ceil(n_sc / p_sc)), dtype=int)) % n_sc
                pilot_mask[s, bins] = True
            else:
                bins = base + p_sc * np.arange(int(np.ceil((n_sc - base) / p_sc)), dtype=int)
                bins = bins[(bins >= 0) & (bins < n_sc)]
                if bins.size:
                    pilot_mask[s, bins] = True

    # Combined map: 0=data, 1=pilot, 2=training
    combined = np.zeros((n_sym, n_sc), dtype=np.uint8)
    combined[pilot_mask] = 1
    combined[training_mask] = 2

    # Compute Npilots per pilot-bearing symbol (should be constant)
    n_pilots = 0
    if pilots_enabled:
        pilot_sym_mask = np.any(pilot_mask, axis=1)
        if np.any(pilot_sym_mask):
            counts = pilot_mask[pilot_sym_mask, :].sum(axis=1).astype(int)
            uniq = np.unique(counts)
            if uniq.size != 1:
                raise ValueError(
                    "Pilot count is not constant across pilot symbols. "
                    "Use pilot_wrap=True (recommended) or adjust pilot_offset_sc / pilot_shift_sc_per_sym "
                    "so each pilot-bearing OFDM symbol has the same number of pilots."
                )
            n_pilots = int(uniq[0])

    # Simple overhead printout (useful for students)
    if print_overhead:
        total_re = int(n_sym * n_sc)
        training_re = int(np.count_nonzero(training_mask))
        pilot_re = int(np.count_nonzero(pilot_mask))
        overhead_re = training_re + pilot_re
        overhead_pct = 100.0 * overhead_re / max(total_re, 1)

        training_sym = int(np.count_nonzero(np.any(training_mask, axis=1)))
        training_sym_pct = 100.0 * training_sym / max(n_sym, 1)
        pilot_sym = int(np.count_nonzero(np.any(pilot_mask, axis=1)))
        pilot_sym_pct = 100.0 * pilot_sym / max(n_sym, 1)

        print(
            "[Grid overhead] "
            f"training: {training_re}/{total_re} RE ({100.0*training_re/max(total_re,1):.2f}%), "
            f"pilots: {pilot_re}/{total_re} RE ({100.0*pilot_re/max(total_re,1):.2f}%), "
            f"total: {overhead_re}/{total_re} RE ({overhead_pct:.2f}%). "
            f"(training symbols: {training_sym}/{n_sym}={training_sym_pct:.2f}%, "
            f"pilot symbols: {pilot_sym}/{n_sym}={pilot_sym_pct:.2f}%, "
            f"Npilots={n_pilots})"
        )

    meta: Dict[str, float | int | str | bool] = {
        "n_sc": n_sc,
        "n_sym": n_sym,
        "n_rb_time": n_rb_time,
        "sym_per_rb": sym_per_rb,
        "n_pilots": int(n_pilots),
        "training_enabled": training_enabled,
        "training_period_sym": int(training_period_sym),
        "training_len_sym": int(training_len_sym),
        "training_offset_sym": int(training_offset_sym),
        "pilots_enabled": pilots_enabled,
        "pilot_period_sc": int(pilot_period_sc),
        "pilot_period_sym": int(pilot_period_sym),
        "pilot_offset_sc": int(pilot_offset_sc),
        "pilot_offset_sym": int(pilot_offset_sym),
        "pilot_shift_sc_per_sym": int(pilot_shift_sc_per_sym),
        "pilot_wrap": bool(pilot_wrap),
        "print_overhead": bool(print_overhead),
    }

    return TeachingResourceGrid(
        n_sc=n_sc,
        n_sym=n_sym,
        n_rb_time=n_rb_time,
        sym_per_rb=sym_per_rb,
        n_pilots=n_pilots,
        training_mask=training_mask,
        pilot_mask=pilot_mask,
        combined_map=combined,
        meta=meta,
    )


def _lfsr_prbs_bits(n_bits: int, poly: str = "prbs11", seed: int = 0x7FF) -> np.ndarray:
    """
    Generate deterministic PRBS bits using an LFSR.

    poly:
      - "prbs11": x^11 + x^9 + 1 (period 2047)
      - "prbs9":  x^9  + x^5 + 1 (period 511)

    seed must be non-zero and fit the LFSR length.
    Returns bits as {0,1} int8 with length n_bits.
    """
    n_bits = int(n_bits)
    if n_bits <= 0:
        return np.zeros((0,), dtype=np.int8)

    p = poly.lower().strip()
    if p == "prbs11":
        n = 11
        # taps at 11 and 9 -> XOR of bit0 and bit2 if we store LSB as stage1
        tap_shifts = (0, 2)
    elif p == "prbs9":
        n = 9
        # taps at 9 and 5 -> XOR of bit0 and bit4
        tap_shifts = (0, 4)
    else:
        raise ValueError("Unsupported poly. Use 'prbs11' or 'prbs9'.")

    reg = int(seed) & ((1 << n) - 1)
    if reg == 0:
        raise ValueError("LFSR seed must be non-zero.")

    out = np.zeros(n_bits, dtype=np.int8)
    for i in range(n_bits):
        # output bit: LSB
        out[i] = reg & 1
        # new bit = XOR(taps)
        new_bit = 0
        for sh in tap_shifts:
            new_bit ^= (reg >> sh) & 1
        reg = (reg >> 1) | (new_bit << (n - 1))
        reg &= (1 << n) - 1
        if reg == 0:
            # avoid lock-up (shouldn't happen for maximal taps with non-zero seed)
            reg = 1
    return out


def generate_training_sequence_bpsk(
    n_fft: int = 1024,
    method: str = "prbs11",
    seed: int = 0x7FF,
    bpsk_mapping: str = "0->+1",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Training sequence generator (deterministic, standardized-ish):
      - Generates a PRBS (LFSR) binary sequence of length n_fft bits
      - Maps to BPSK symbols (complex64) for use on the training OFDM symbols

    bpsk_mapping:
      - "0->+1" (default): 0→+1, 1→-1
      - "0->-1": 0→-1, 1→+1

    Returns (bits[0/1], bpsk_symbols[±1+0j]).
    """
    bits = _lfsr_prbs_bits(int(n_fft), poly=str(method), seed=int(seed))
    m = bpsk_mapping.strip().lower()
    if m == "0->+1":
        sym = (1.0 - 2.0 * bits.astype(np.float32)).astype(np.float32)  # 0->+1, 1->-1
    elif m == "0->-1":
        sym = (-1.0 + 2.0 * bits.astype(np.float32)).astype(np.float32)  # 0->-1, 1->+1
    else:
        raise ValueError("bpsk_mapping must be '0->+1' or '0->-1'")
    return bits.astype(np.int8), (sym.astype(np.complex64) + 0j).astype(np.complex64)


def generate_pilot_sequence_bpsk(
    n_pilots: int,
    seed: int | None = None,
    bpsk_mapping: str = "0->+1",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pilot sequence generator:
      - Generates n_pilots random bits (seedable)
      - Maps to BPSK symbols

    The returned sequence is intended to be reused across all pilot-bearing OFDM symbols.
    Returns (bits[0/1], bpsk_symbols[±1+0j]).
    """
    n_pilots = int(n_pilots)
    if n_pilots <= 0:
        return np.zeros((0,), dtype=np.int8), np.zeros((0,), dtype=np.complex64)

    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_pilots, dtype=np.int8)

    m = bpsk_mapping.strip().lower()
    if m == "0->+1":
        sym = (1.0 - 2.0 * bits.astype(np.float32)).astype(np.float32)
    elif m == "0->-1":
        sym = (-1.0 + 2.0 * bits.astype(np.float32)).astype(np.float32)
    else:
        raise ValueError("bpsk_mapping must be '0->+1' or '0->-1'")
    return bits.astype(np.int8), (sym.astype(np.complex64) + 0j).astype(np.complex64)


def plot_teaching_resource_grid(
    grid: TeachingResourceGrid,
    title: str = "Teaching OFDM Resource Grid (Training + Pilots)",
    ax: Optional[plt.Axes] = None,
    show_rb_boundaries: bool = True,
    rb_boundary_alpha: float = 0.35,
) -> plt.Axes:
    """
    Fancy plot of the combined resource map:
      - data: dark
      - pilots: blue
      - training: orange
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 5))

    cmap = plt.matplotlib.colors.ListedColormap(["#121417", "#4C78A8", "#F58518"])
    norm = plt.matplotlib.colors.BoundaryNorm([0, 1, 2, 3], cmap.N)

    im = ax.imshow(
        grid.combined_map,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        extent=[0, grid.n_sc - 1, 0, grid.n_sym - 1],
    )

    ax.set_title(title)
    ax.set_xlabel("Subcarrier index")
    ax.set_ylabel("OFDM symbol index")

    # Ticks (keep readable for 1024)
    ax.set_xticks(np.linspace(0, grid.n_sc - 1, 9))
    ax.set_yticks(np.arange(0, grid.n_sym, max(1, grid.sym_per_rb)))

    if show_rb_boundaries and grid.sym_per_rb > 0:
        for y in range(0, grid.n_sym + 1, grid.sym_per_rb):
            ax.axhline(y - 0.5, color="w", linewidth=1.0, alpha=rb_boundary_alpha)

    # Legend
    from matplotlib.patches import Patch

    legend_items = [
        Patch(facecolor="#121417", edgecolor="none", label="Data"),
        Patch(facecolor="#4C78A8", edgecolor="none", label="Pilots"),
        Patch(facecolor="#F58518", edgecolor="none", label="Training"),
    ]
    ax.legend(handles=legend_items, loc="upper right", frameon=True, framealpha=0.9)

    # Subtle grid for reading
    ax.grid(False)
    plt.tight_layout()
    return ax


def plot_constellation(
    y: np.ndarray,
    title: str = "Constellation",
    ax: Optional[plt.Axes] = None,
    max_points: int = 30000,
    seed: int | None = 0,
    s: float = 10.0,
    alpha: float = 0.35,
    color: str = "#4C78A8",
    show_axes: bool = True,
    equal_aspect: bool = True,
    ref_points: Optional[np.ndarray] = None,
    ref_color: str = "#F58518",
    ref_size: float = 60.0,
) -> plt.Axes:
    """
    Plot I/Q constellation for complex samples.

    Parameters
    ----------
    y:
        Complex array of received (or transmitted) symbols. Any shape; will be flattened.
    max_points:
        Downsample to at most this many points for fast plotting.
    ref_points:
        Optional complex reference constellation points to overlay (e.g., QPSK points).
    """
    yy = np.asarray(y).ravel()
    yy = yy[np.isfinite(yy.real) & np.isfinite(yy.imag)]

    if yy.size == 0:
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 5))
        ax.text(0.5, 0.5, "No points to plot", ha="center", va="center")
        ax.set_title(title)
        return ax

    if max_points is not None and yy.size > int(max_points):
        rng = np.random.default_rng(seed)
        idx = rng.choice(yy.size, size=int(max_points), replace=False)
        yy = yy[idx]

    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.5))

    ax.scatter(yy.real, yy.imag, s=s, alpha=alpha, c=color, edgecolors="none")

    if ref_points is not None:
        rp = np.asarray(ref_points).ravel()
        ax.scatter(rp.real, rp.imag, s=ref_size, c=ref_color, marker="x", linewidths=2.0, alpha=0.9, label="Ref")
        ax.legend(frameon=True, framealpha=0.9, loc="best")

    if show_axes:
        ax.axhline(0.0, color="k", linewidth=1.0, alpha=0.25)
        ax.axvline(0.0, color="k", linewidth=1.0, alpha=0.25)
        ax.grid(True, linestyle="--", alpha=0.18)
    else:
        ax.grid(False)

    ax.set_title(title)
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")

    # Robust limits (avoid 1 outlier ruining the view)
    xr = yy.real
    xi = yy.imag
    r = np.concatenate([xr, xi])
    lo, hi = np.percentile(r, [1, 99])
    span = float(max(abs(lo), abs(hi), 1e-6)) * 1.15
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)

    if equal_aspect:
        ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    return ax


def _wrap_to_pi(x: float) -> float:
    """Wrap angle (rad) to [-pi, pi)."""
    return float((x + np.pi) % (2.0 * np.pi) - np.pi)


def estimate_cpe_from_pilots_known_channel(
    y_sym: np.ndarray,
    pilot_bins: np.ndarray,
    pilot_symbols: np.ndarray,
    H_ref: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """
    Estimate common phase error (CPE) for ONE OFDM symbol using pilots and a reference channel.

    Model: Y[k] ≈ H_ref[k] * Xp[k] * exp(j*theta) + noise   for k in pilot_bins

    Returns:
      theta (rad) in [-pi, pi).
    """
    y = np.asarray(y_sym).ravel()
    bins = np.asarray(pilot_bins, dtype=int).ravel()
    xp = np.asarray(pilot_symbols).ravel()
    href = np.asarray(H_ref).ravel()
    if bins.size == 0:
        return 0.0
    if xp.size != bins.size:
        raise ValueError("pilot_symbols length must match pilot_bins length")

    yk = y[bins]
    hk = href[bins]
    # Matched filter style: sum conj(hk*xk) * yk  ≈ sum |hk|^2 * exp(j*theta)
    s = np.sum(np.conj(hk * xp) * yk)
    if np.abs(s) < eps:
        return 0.0
    return _wrap_to_pi(float(np.angle(s)))


def _interp_complex_from_pilots(
    pilot_bins: np.ndarray,
    pilot_values: np.ndarray,
    n_sc: int,
) -> np.ndarray:
    """
    Interpolate a complex correction across all subcarriers from pilot samples.

    Uses magnitude interpolation + unwrapped phase interpolation for stability.
    """
    bins = np.asarray(pilot_bins, dtype=int).ravel()
    v = np.asarray(pilot_values).ravel().astype(np.complex64)
    if bins.size == 0:
        return np.ones((n_sc,), dtype=np.complex64)
    if v.size != bins.size:
        raise ValueError("pilot_values length must match pilot_bins length")

    # Sort pilots by frequency bin
    order = np.argsort(bins)
    bins = bins[order]
    v = v[order]

    # Circular interpolation in frequency (subcarriers wrap around)
    sc = np.arange(n_sc, dtype=float)
    mag = np.abs(v).astype(float)
    ph = np.unwrap(np.angle(v)).astype(float)

    # Build a periodic extension so interpolation near edges wraps instead of clamping.
    # Left extension: last pilot shifted by -n_sc
    # Right extension: first pilot shifted by +n_sc, with phase adjusted by 2π*m to keep continuity.
    if bins.size >= 2:
        # adjust first phase copy for continuity with last
        m_wrap = float(np.round((ph[-1] - ph[0]) / (2.0 * np.pi)))
        ph0_ext = ph[0] + 2.0 * np.pi * m_wrap
        bins_ext = np.concatenate([[bins[-1] - n_sc], bins, [bins[0] + n_sc]]).astype(float)
        mag_ext = np.concatenate([[mag[-1]], mag, [mag[0]]]).astype(float)
        ph_ext = np.concatenate([[ph[-1] - 2.0 * np.pi * m_wrap], ph, [ph0_ext]]).astype(float)
    else:
        bins_ext = bins.astype(float)
        mag_ext = mag
        ph_ext = ph

    mag_full = np.interp(sc, bins_ext, mag_ext)
    ph_full = np.interp(sc, bins_ext, ph_ext)
    return (mag_full * np.exp(1j * ph_full)).astype(np.complex64)


def estimate_freq_selective_correction_from_pilots(
    y_sym: np.ndarray,
    pilot_bins: np.ndarray,
    pilot_symbols: np.ndarray,
    H_ref: np.ndarray,
    n_sc: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Estimate frequency-selective multiplicative correction C[k] from pilots for ONE symbol.

    Model: Y[k] ≈ H_ref[k] * C[k] * Xp[k]
    => C[k_p] ≈ Y[k_p] / (H_ref[k_p] * Xp[k_p])

    Then interpolate C[k] across subcarriers.

    Returns:
      C_full: complex array [n_sc]
    """
    y = np.asarray(y_sym).ravel().astype(np.complex64)
    bins = np.asarray(pilot_bins, dtype=int).ravel()
    xp = np.asarray(pilot_symbols).ravel().astype(np.complex64)
    href = np.asarray(H_ref).ravel().astype(np.complex64)
    if bins.size == 0:
        return np.ones((n_sc,), dtype=np.complex64)

    yk = y[bins]
    hk = href[bins]

    # Robustness: ignore pilots on deep fades of the *reference* channel
    hk_mag = np.abs(hk).astype(float)
    if hk_mag.size:
        thr = float(np.percentile(hk_mag, 20.0))  # keep strongest 80% by default
        keep = hk_mag >= max(thr, eps)
    else:
        keep = np.ones_like(hk_mag, dtype=bool)

    if not np.any(keep):
        return np.ones((n_sc,), dtype=np.complex64)

    bins_k = bins[keep]
    yk = yk[keep]
    hk = hk[keep]
    xp = xp[keep]

    ck = yk / (hk * xp + eps)

    # Phase-only correction (unit magnitude) to avoid magnitude outliers causing BER spikes
    ck = np.exp(1j * np.angle(ck)).astype(np.complex64)
    return _interp_complex_from_pilots(bins_k, ck, n_sc=n_sc)


def _weighted_linear_fit(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> tuple[float, float]:
    """
    Weighted least squares fit y ≈ a*x + b.
    Returns (a, b).
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        raise ValueError("x and y must have same length")
    if x.size == 0:
        return 0.0, 0.0

    if w is None:
        A = np.stack([x, np.ones_like(x)], axis=1)
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(sol[0]), float(sol[1])

    w = np.asarray(w, dtype=float).ravel()
    if w.size != x.size:
        raise ValueError("w must have same length as x")
    w = np.maximum(w, 0.0)
    if not np.any(w > 0):
        return 0.0, 0.0

    sw = np.sqrt(w)
    A = np.stack([x, np.ones_like(x)], axis=1) * sw[:, None]
    yy = y * sw
    sol, *_ = np.linalg.lstsq(A, yy, rcond=None)
    return float(sol[0]), float(sol[1])


def _circular_order_pilot_bins(bins: np.ndarray, n_sc: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Order pilot bins along the circle so phase unwrapping is well-behaved.

    Returns:
      - bins_ordered: int array in [0, n_sc)
      - bins_unwrapped: float array, strictly increasing, with wrap handled by adding +n_sc
      - perm: indices such that bins_ordered = bins[perm]
    """
    b = np.asarray(bins, dtype=int).ravel()
    if b.size == 0:
        return b, b.astype(float), np.zeros((0,), dtype=int)
    b = np.mod(b, int(n_sc))
    sort_idx = np.argsort(b)
    b_sorted = b[sort_idx]
    if b_sorted.size == 1:
        return b_sorted, b_sorted.astype(float), sort_idx

    # Find largest gap (including wrap gap) and start after it
    gaps = np.diff(b_sorted)
    wrap_gap = (b_sorted[0] + n_sc) - b_sorted[-1]
    gaps_full = np.concatenate([gaps, np.array([wrap_gap], dtype=int)])
    i_max = int(np.argmax(gaps_full))
    start = (i_max + 1) % b_sorted.size

    ordered = np.concatenate([b_sorted[start:], b_sorted[:start]])
    perm = np.concatenate([sort_idx[start:], sort_idx[:start]])
    unwrapped = ordered.astype(float).copy()
    # Make strictly increasing by adding n_sc after wrap
    for i in range(1, unwrapped.size):
        if unwrapped[i] <= unwrapped[i - 1]:
            unwrapped[i:] += float(n_sc)
            break
    return ordered, unwrapped, perm


def _robust_weighted_phase_line_fit(
    x: np.ndarray,
    phi: np.ndarray,
    w: np.ndarray,
    max_iter: int = 3,
    resid_thresh_rad: float = 0.9 * np.pi,
) -> tuple[float, float]:
    """
    Robust weighted fit of unwrapped phase: phi ≈ a*x + b.
    Iteratively removes points with large wrapped residuals.
    """
    x = np.asarray(x, dtype=float).ravel()
    phi = np.asarray(phi, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    keep = np.isfinite(x) & np.isfinite(phi) & np.isfinite(w) & (w > 0)
    if np.count_nonzero(keep) < 2:
        return 0.0, 0.0

    xk, phik, wk = x[keep], phi[keep], w[keep]
    a, b = _weighted_linear_fit(xk, phik, w=wk)

    for _ in range(int(max_iter)):
        pred = a * xk + b
        resid = (phik - pred + np.pi) % (2.0 * np.pi) - np.pi
        good = np.abs(resid) <= float(resid_thresh_rad)
        if np.count_nonzero(good) < 2 or np.all(good):
            break
        xk, phik, wk = xk[good], phik[good], wk[good]
        a, b = _weighted_linear_fit(xk, phik, w=wk)

    return float(a), float(b)


def estimate_cpe_and_slope_from_pilots_known_channel(
    y_sym: np.ndarray,
    pilot_bins: np.ndarray,
    pilot_symbols: np.ndarray,
    H_ref: np.ndarray,
    n_sc: int,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """
    Estimate a robust per-symbol phase correction of the form:
      C[k] = exp(j*(a*x + b))
    where x is a centered, normalized subcarrier index in [-0.5, 0.5].

    This is a good model when the *frequency-selective* structure is mostly stable
    (captured in H_ref), while time-variation manifests as:
      - CPE (b): common phase rotation
      - small delay drift (a): linear phase slope vs frequency

    Returns (a, b).
    """
    y = np.asarray(y_sym).ravel().astype(np.complex64)
    bins = np.asarray(pilot_bins, dtype=int).ravel()
    xp = np.asarray(pilot_symbols).ravel().astype(np.complex64)
    href = np.asarray(H_ref).ravel().astype(np.complex64)
    if bins.size == 0:
        return 0.0, 0.0
    if xp.size != bins.size:
        raise ValueError("pilot_symbols length must match pilot_bins length")

    # IMPORTANT: bins wrap around; order them on the circle for correct phase unwrapping
    bins_ord, bins_unw, perm = _circular_order_pilot_bins(bins, n_sc=int(n_sc))

    yk = y[bins_ord]
    hk = href[bins_ord]
    xp_ord = xp[perm]

    # Ratio r ≈ exp(j*(a*x + b))
    r = yk / (hk * xp_ord + eps)

    # Weight stronger pilots more (avoid deep fades)
    w = np.abs(hk).astype(float) ** 2

    # Unwrap phase on the circularly-ordered bins
    phi = np.unwrap(np.angle(r)).astype(float)

    # Fit phase vs *unwrapped* bin index (in units of bins, then normalized)
    x = (bins_unw - float(np.mean(bins_unw))) / float(n_sc)  # centered, ~[-0.5, 0.5] (or slightly larger)
    a, b = _robust_weighted_phase_line_fit(x, phi, w=w, max_iter=3, resid_thresh_rad=0.7 * np.pi)

    # Normalize intercept to [-pi, pi)
    b = _wrap_to_pi(b)
    return a, b


def estimate_channel_from_pilots_cir_ls(
    y_sym: np.ndarray,
    pilot_bins: np.ndarray,
    pilot_symbols: np.ndarray,
    n_sc: int,
    n_taps: int = 64,
    ridge: float = 1e-3,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Estimate full-band channel H[k] from sparse pilots by fitting a short CIR (delay-tap) model.

    This is robust when phase varies quickly across subcarriers (multipath), because we avoid
    phase unwrapping/interpolation directly in frequency.

    Steps:
      1) LS pilot CFR: H_p[kp] = Y[kp] / Xp[kp]
      2) Solve for first L taps h[0:L] using ridge LS on the partial Fourier matrix
      3) Reconstruct H_full = FFT([h, zeros], N=n_sc)

    Parameters
    ----------
    n_taps:
        Number of CIR taps (delay bins) to estimate. Choose based on delay spread / CP.
    ridge:
        Regularization strength (lambda). Increase if pilots are noisy / ill-conditioned.
    """
    y = np.asarray(y_sym).ravel().astype(np.complex64)
    bins = np.asarray(pilot_bins, dtype=int).ravel()
    xp = np.asarray(pilot_symbols).ravel().astype(np.complex64)
    if bins.size == 0:
        return np.ones((n_sc,), dtype=np.complex64)
    if xp.size != bins.size:
        raise ValueError("pilot_symbols length must match pilot_bins length")

    L = int(n_taps)
    if L <= 0 or L > int(n_sc):
        raise ValueError("n_taps must be in [1, n_sc]")

    # Pilot CFR samples
    H_p = y[bins] / (xp + eps)

    # Build partial Fourier matrix A of shape [P, L] mapping taps -> CFR samples at pilot bins
    # H[k] = sum_{l=0}^{L-1} h[l] * exp(-j*2π*k*l/N)
    P = int(bins.size)
    l = np.arange(L, dtype=float)[None, :]  # [1, L]
    k = (bins.astype(float)[:, None])  # [P, 1]
    A = np.exp(-1j * 2.0 * np.pi * k * l / float(n_sc)).astype(np.complex64)  # [P, L]

    # Ridge LS: h = (A^H A + λI)^-1 A^H H_p
    AH = np.conjugate(A).T  # [L, P]
    G = (AH @ A).astype(np.complex64)
    lam = float(ridge)
    if lam > 0:
        G = G + (lam * np.eye(L, dtype=np.complex64))
    b = (AH @ H_p.astype(np.complex64)).astype(np.complex64)
    h = np.linalg.solve(G, b).astype(np.complex64)  # [L]

    h_pad = np.zeros((n_sc,), dtype=np.complex64)
    h_pad[:L] = h
    H_full = np.fft.fft(h_pad).astype(np.complex64)
    return H_full


def generate_data(
    n_bytes: int,
    modulation: str = "QPSK",
    seed: int | None = None,
) -> Dict[str, object]:
    """
    Generate a payload of n_bytes and map it to symbols for a chosen modulation.

    Supported: "BPSK", "QPSK", "4-QAM", "16-QAM", "64-QAM", "128-QAM", "256-QAM"

    Returns dict:
      - bits_payload: (n_bytes*8,) int8
      - bits_padded:  (Npad,) int8 (multiple of bits_per_symbol)
      - n_pad_bits:   int
      - symbols:      (Ns,) complex64
      - modem:        Modem
      - modulation:   str
    """
    n_bytes = int(n_bytes)
    if n_bytes < 0:
        raise ValueError("n_bytes must be >= 0")

    mod = str(modulation).strip().upper().replace(" ", "")
    mod_map = {
        "BPSK": 2,
        "QPSK": 4,
        "4QAM": 4,
        "4-QAM": 4,
        "16QAM": 16,
        "16-QAM": 16,
        "64QAM": 64,
        "64-QAM": 64,
        "128QAM": 128,
        "128-QAM": 128,
        "256QAM": 256,
        "256-QAM": 256,
    }
    if mod not in mod_map:
        raise ValueError(f"Unsupported modulation '{modulation}'. Supported: {sorted(mod_map.keys())}")

    M = int(mod_map[mod])
    modem = make_modem(M)
    bps = int(modem.bits_per_symbol)

    n_bits = n_bytes * 8
    rng = np.random.default_rng(seed)
    bits_payload = rng.integers(0, 2, size=n_bits, dtype=np.int8) if n_bits else np.zeros((0,), dtype=np.int8)

    n_pad = (-bits_payload.size) % bps
    if n_pad:
        pad = np.zeros((n_pad,), dtype=np.int8)
        bits_padded = np.concatenate([bits_payload, pad], axis=0)
    else:
        bits_padded = bits_payload

    symbols = modem.map(bits_padded.astype(np.uint8)).astype(np.complex64) if bits_padded.size else np.zeros((0,), dtype=np.complex64)

    return {
        "bits_payload": bits_payload.astype(np.int8),
        "bits_padded": bits_padded.astype(np.int8),
        "n_pad_bits": int(n_pad),
        "symbols": symbols,
        "modem": modem,
        "modulation": mod,
    }


def tx_data_through_channel(
    grid: TeachingResourceGrid,
    H_eq: np.ndarray,
    n_bytes: int,
    modulation: str = "QPSK",
    *,
    t_eq: Optional[np.ndarray] = None,
    train_bpsk: Optional[np.ndarray] = None,
    pilot_bpsk: Optional[np.ndarray] = None,
    # Channel/time mapping
    start_time_index: int = 0,
    channel_step_per_symbol: int = 1,
    # Noise / tracking
    snr_db: float | None = None,
    phase_smoothing: float = 0.35,
    phase_tracking_mode: str = "freq_selective",
    cir_n_taps: int = 64,
    cir_ridge: float = 1e-3,
    data_seed: int | None = None,
    seed: int | None = None,
) -> Dict[str, object]:
    """
    End-to-end teaching TX/RX over measured+equivalent channel snapshots H_eq[t, k].

    - Builds frequency-domain OFDM grid using:
        * training symbols (full BPSK, length Nfft)
        * pilot symbols (sparse BPSK pilots, Npilots per pilot symbol)
        * data REs (QAM symbols)
    - Applies channel per-symbol by selecting H_eq at (start + s*step)
    - Receiver does:
        * channel estimate refresh on training symbols: H_ref = Y / X
        * sequential pilot-based phase tracking (CPE) to update H_ref per symbol
        * equalization and demapping for data REs

    Returns dict with TX/RX bits, symbols, and debug traces (phase, indices).
    """
    rng = np.random.default_rng(seed)

    H = np.asarray(H_eq)
    if H.ndim != 2:
        raise ValueError("H_eq must be a 2D array [Nt, Nsc]")
    if H.shape[1] != grid.n_sc:
        raise ValueError(f"H_eq has Nsc={H.shape[1]} but grid.n_sc={grid.n_sc}")
    if t_eq is not None:
        t_eq_arr = np.asarray(t_eq, dtype=float).ravel()
        if t_eq_arr.size != H.shape[0]:
            raise ValueError("t_eq must have length equal to H_eq.shape[0]")
        if t_eq_arr.size >= 2 and np.any(np.diff(t_eq_arr) < 0):
            raise ValueError("t_eq must be non-decreasing")
    else:
        t_eq_arr = None

    # Sequences
    if train_bpsk is None:
        _, train_bpsk = generate_training_sequence_bpsk(n_fft=grid.n_sc)
    train_bpsk = np.asarray(train_bpsk).ravel().astype(np.complex64)
    if train_bpsk.size != grid.n_sc:
        raise ValueError("train_bpsk must have length n_sc (1024)")

    if pilot_bpsk is None and grid.n_pilots > 0:
        _, pilot_bpsk = generate_pilot_sequence_bpsk(grid.n_pilots, seed=0)
    pilot_bpsk = np.asarray(pilot_bpsk).ravel().astype(np.complex64) if grid.n_pilots > 0 else np.zeros((0,), dtype=np.complex64)
    if grid.n_pilots > 0 and pilot_bpsk.size != grid.n_pilots:
        raise ValueError("pilot_bpsk must have length grid.n_pilots")

    # Data generation (and fit check)
    # Make pilots/no-pilots comparisons fair: allow fixed data_seed.
    data_seed_eff = int(data_seed) if data_seed is not None else (int(seed) if seed is not None else None)
    data = generate_data(n_bytes=n_bytes, modulation=modulation, seed=data_seed_eff)
    modem: Modem = data["modem"]  # type: ignore[assignment]
    data_syms = np.asarray(data["symbols"], dtype=np.complex64).ravel()
    data_bits_payload = np.asarray(data["bits_payload"], dtype=np.int8).ravel()
    data_bits_padded = np.asarray(data["bits_padded"], dtype=np.int8).ravel()

    data_positions = np.where(grid.combined_map == 0)  # (sym_idx, sc_idx) in row-major
    n_data_re = int(data_positions[0].size)
    if data_syms.size > n_data_re:
        # How many bytes could fit?
        max_bits = n_data_re * int(modem.bits_per_symbol)
        max_bytes = int(max_bits // 8)
        raise ValueError(
            f"Payload too large for this grid. Need {data_syms.size} QAM symbols but grid has only {n_data_re} data REs. "
            f"Max bytes for modulation {data['modulation']} is ~{max_bytes} bytes."
        )

    # --- Build TX grid X[s,k] ---
    X = np.zeros((grid.n_sym, grid.n_sc), dtype=np.complex64)
    training_sym_mask = np.any(grid.training_mask, axis=1)
    pilot_sym_mask = np.any(grid.pilot_mask, axis=1)

    for s in range(grid.n_sym):
        if training_sym_mask[s]:
            X[s, :] = train_bpsk
        else:
            if pilot_sym_mask[s]:
                bins = np.where(grid.pilot_mask[s, :])[0]
                bins_sorted = np.sort(bins)
                if bins_sorted.size != grid.n_pilots:
                    raise ValueError("Internal: pilot bins count mismatch vs grid.n_pilots")
                X[s, bins_sorted] = pilot_bpsk

    # Fill data sequentially into remaining REs
    if data_syms.size:
        X[data_positions[0][: data_syms.size], data_positions[1][: data_syms.size]] = data_syms

    # --- Apply channel + AWGN ---
    t_idx = start_time_index + np.arange(grid.n_sym, dtype=int) * int(channel_step_per_symbol)
    t_idx = np.clip(t_idx, 0, H.shape[0] - 1)
    H_sym = H[t_idx, :].astype(np.complex64)  # [n_sym, n_sc]
    Y = (X * H_sym).astype(np.complex64)

    if snr_db is not None:
        snr_lin = 10.0 ** (float(snr_db) / 10.0)
        # Estimate average received signal power over active REs
        active = np.abs(X) > 0
        sig_pow = float(np.mean(np.abs(Y[active]) ** 2)) if np.any(active) else float(np.mean(np.abs(Y) ** 2))
        sig_pow = max(sig_pow, 1e-12)
        noise_var = sig_pow / max(snr_lin, 1e-12)
        w = (rng.normal(size=Y.shape) + 1j * rng.normal(size=Y.shape)).astype(np.complex64) * np.sqrt(noise_var / 2.0)
        Y = (Y + w).astype(np.complex64)

    # --- RX: training-based H_ref + pilot-based CPE tracking ---
    # Find first training symbol to bootstrap
    train_syms = np.where(training_sym_mask)[0]
    if train_syms.size == 0:
        raise ValueError("Grid must contain at least one training OFDM symbol to estimate H.")

    H_ref = np.zeros((grid.n_sc,), dtype=np.complex64)
    phi_hat = 0.0
    phi_trace = np.zeros((grid.n_sym,), dtype=float)

    phase_smoothing = float(phase_smoothing)
    if not (0.0 <= phase_smoothing <= 1.0):
        raise ValueError("phase_smoothing must be in [0,1]")

    mode = str(phase_tracking_mode).strip().lower()
    if mode not in (
        "none",
        "cpe",
        "cpe_slope",
        "cpe-slope",
        "freq_selective",
        "freq-selective",
        "cir_ls",
        "cir-ls",
    ):
        raise ValueError("phase_tracking_mode must be one of: 'none', 'cpe', 'cpe_slope', 'freq_selective', 'cir_ls'")
    if mode == "freq-selective":
        mode = "freq_selective"
    if mode == "cpe-slope":
        mode = "cpe_slope"
    if mode == "cir-ls":
        mode = "cir_ls"

    X_hat = np.zeros_like(X, dtype=np.complex64)
    C_hat_state = np.ones((grid.n_sc,), dtype=np.complex64)  # freq-selective correction state (smoothed)
    a_hat = 0.0  # slope state (rad per normalized subcarrier)
    b_hat = 0.0  # CPE state (rad)
    k_norm_full = (np.arange(grid.n_sc, dtype=float) - (grid.n_sc / 2.0)) / float(grid.n_sc)
    k_norm_centered = (np.arange(grid.n_sc, dtype=float) - (grid.n_sc / 2.0)) / float(grid.n_sc)
    H_track = np.ones((grid.n_sc,), dtype=np.complex64)  # CIR-LS tracked channel estimate

    for s in range(grid.n_sym):
        if training_sym_mask[s]:
            # Refresh channel estimate directly (training uses all subcarriers)
            H_ref = (Y[s, :] / (X[s, :] + 1e-12)).astype(np.complex64)
            phi_hat = 0.0
            phi_trace[s] = phi_hat
            C_hat_state = np.ones((grid.n_sc,), dtype=np.complex64)
            a_hat, b_hat = 0.0, 0.0
            H_track = H_ref.copy()
            X_hat[s, :] = (Y[s, :] / (H_ref + 1e-12)).astype(np.complex64)
            continue

        # Default: use reference channel (from last training) and optionally update it with pilots
        # If no pilots in this symbol:
        #   - "none": use H_ref as-is
        #   - "cpe":  use H_ref * exp(j*phi_hat) (held from last pilot)
        #   - "freq_selective": use H_ref * C_hat_state (held from last pilot)
        if grid.n_pilots == 0 or (not pilot_sym_mask[s]):
            if mode == "none":
                phi_trace[s] = 0.0
                H_hat = H_ref
            elif mode == "cpe":
                phi_trace[s] = phi_hat
                H_hat = (H_ref * np.exp(1j * phi_hat)).astype(np.complex64)
            elif mode == "cpe_slope":
                # Hold last (a_hat, b_hat)
                phi_trace[s] = _wrap_to_pi(b_hat)
                H_hat = (H_ref * np.exp(1j * (a_hat * k_norm_centered + b_hat))).astype(np.complex64)
            elif mode == "cir_ls":
                # Hold last tracked channel estimate
                phi_trace[s] = _wrap_to_pi(float(np.angle(np.sum(H_track / np.maximum(np.abs(H_track), 1e-12)))))
                H_hat = H_track
            else:
                # freq_selective
                phi_trace[s] = _wrap_to_pi(float(np.angle(np.sum(C_hat_state))))
                H_hat = (H_ref * C_hat_state).astype(np.complex64)
            X_hat[s, :] = (Y[s, :] / (H_hat + 1e-12)).astype(np.complex64)
            continue

        bins = np.where(grid.pilot_mask[s, :])[0]
        bins_sorted = np.sort(bins)

        if mode == "cpe":
            theta = estimate_cpe_from_pilots_known_channel(
                y_sym=Y[s, :],
                pilot_bins=bins_sorted,
                pilot_symbols=pilot_bpsk,
                H_ref=H_ref,
            )
            # Sequential smoothing (IIR) on CPE
            phi_hat = _wrap_to_pi((1.0 - phase_smoothing) * phi_hat + phase_smoothing * theta)
            phi_trace[s] = phi_hat
            H_hat = (H_ref * np.exp(1j * phi_hat)).astype(np.complex64)
            X_hat[s, :] = (Y[s, :] / (H_hat + 1e-12)).astype(np.complex64)
            continue

        if mode == "cpe_slope":
            a_new, b_new = estimate_cpe_and_slope_from_pilots_known_channel(
                y_sym=Y[s, :],
                pilot_bins=bins_sorted,
                pilot_symbols=pilot_bpsk,
                H_ref=H_ref,
                n_sc=grid.n_sc,
            )
            # Sequential smoothing in parameter domain (robust)
            a_hat = (1.0 - phase_smoothing) * a_hat + phase_smoothing * a_new
            b_hat = _wrap_to_pi((1.0 - phase_smoothing) * b_hat + phase_smoothing * b_new)
            phi_trace[s] = _wrap_to_pi(b_hat)
            H_hat = (H_ref * np.exp(1j * (a_hat * k_norm_centered + b_hat))).astype(np.complex64)
            X_hat[s, :] = (Y[s, :] / (H_hat + 1e-12)).astype(np.complex64)
            continue

        if mode == "cir_ls":
            # Directly estimate full-band H from pilots using a short CIR model, then smooth in time.
            H_p_full = estimate_channel_from_pilots_cir_ls(
                y_sym=Y[s, :],
                pilot_bins=bins_sorted,
                pilot_symbols=pilot_bpsk,
                n_sc=grid.n_sc,
                n_taps=int(cir_n_taps),
                ridge=float(cir_ridge),
            )
            H_track = ((1.0 - phase_smoothing) * H_track + phase_smoothing * H_p_full).astype(np.complex64)
            phi_trace[s] = _wrap_to_pi(float(np.angle(np.sum(H_track / np.maximum(np.abs(H_track), 1e-12)))))
            X_hat[s, :] = (Y[s, :] / (H_track + 1e-12)).astype(np.complex64)
            continue

        # --- Frequency-selective tracking (recommended for your channel) ---
        # Estimate C[k] from pilots: Y ≈ H_ref * C * Xp
        C_full = estimate_freq_selective_correction_from_pilots(
            y_sym=Y[s, :],
            pilot_bins=bins_sorted,
            pilot_symbols=pilot_bpsk,
            H_ref=H_ref,
            n_sc=grid.n_sc,
        )

        # Smooth in complex domain to avoid phase-wrap issues (pilot spacing drives performance).
        C_hat_state = ((1.0 - phase_smoothing) * C_hat_state + phase_smoothing * C_full).astype(np.complex64)
        # Project back to unit magnitude (phase-only tracking) to prevent magnitude outliers
        C_hat_state = (C_hat_state / np.maximum(np.abs(C_hat_state), 1e-12)).astype(np.complex64)

        # For logging only: effective CPE = angle of average correction
        phi_trace[s] = _wrap_to_pi(float(np.angle(np.sum(C_hat_state))))

        H_hat = (H_ref * C_hat_state).astype(np.complex64)
        X_hat[s, :] = (Y[s, :] / (H_hat + 1e-12)).astype(np.complex64)

    # --- Extract received data symbols and demap ---
    rx_data_syms = X_hat[data_positions]
    rx_bits_padded = modem.demap_hard(rx_data_syms.astype(np.complex64)).astype(np.int8) if rx_data_syms.size else np.zeros((0,), dtype=np.int8)
    rx_bits_payload = rx_bits_padded[: data_bits_payload.size] if data_bits_payload.size else np.zeros((0,), dtype=np.int8)

    # --- BER metrics ---
    if data_bits_payload.size:
        payload_bit_errors = int(np.count_nonzero(rx_bits_payload != data_bits_payload))
        ber_payload = float(payload_bit_errors / data_bits_payload.size)
    else:
        payload_bit_errors = 0
        ber_payload = float("nan")

    if data_bits_padded.size:
        padded_bit_errors = int(np.count_nonzero(rx_bits_padded[: data_bits_padded.size] != data_bits_padded))
        ber_padded = float(padded_bit_errors / data_bits_padded.size)
    else:
        padded_bit_errors = 0
        ber_padded = float("nan")

    # --- Throughput estimates using t_eq (if provided) ---
    duration_s = None
    # Payload-based (depends on n_bytes)
    throughput_payload_bps = None
    goodput_bps = None
    # PHY/grid-based (depends on modulation and grid capacity)
    throughput_offered_bps = None  # bits actually injected into data REs (padded bits)
    throughput_max_grid_bps = None  # max bits if all data REs are filled (padded bits)
    goodput_offered_bps = None  # offered bits that are correctly received
    grid_data_re_total = int(np.count_nonzero(grid.combined_map == 0))
    bps = int(modem.bits_per_symbol)
    if t_eq_arr is not None and t_idx.size:
        used_t = t_eq_arr[t_idx]
        if used_t.size >= 2:
            d = np.diff(used_t)
            d_pos = d[d > 0]
            dt_last = float(np.median(d_pos)) if d_pos.size else 0.0
        else:
            dt_last = 0.0
        duration_s = float(used_t[-1] - used_t[0] + dt_last)
        if duration_s <= 0:
            duration_s = None
        else:
            payload_bits = int(data_bits_payload.size)
            ok_bits = int(payload_bits - payload_bit_errors)
            throughput_payload_bps = float(payload_bits / duration_s) if payload_bits > 0 else 0.0
            goodput_bps = float(ok_bits / duration_s) if payload_bits > 0 else 0.0

            offered_bits = int(data_bits_padded.size)  # bits that were actually mapped into QAM symbols
            offered_ok_bits = int(offered_bits - padded_bit_errors)
            max_grid_bits = int(grid_data_re_total * bps)

            throughput_offered_bps = float(offered_bits / duration_s) if offered_bits > 0 else 0.0
            goodput_offered_bps = float(offered_ok_bits / duration_s) if offered_bits > 0 else 0.0
            throughput_max_grid_bps = float(max_grid_bits / duration_s) if max_grid_bits > 0 else 0.0

    return {
        "grid": grid,
        "t_idx": t_idx,
        "t_eq": t_eq_arr,
        "X_tx": X,
        "Y_rx": Y,
        "X_hat": X_hat,
        "phi_hat_per_symbol": phi_trace,
        "data": data,
        "tx_data_symbols": data_syms,
        "rx_data_symbols_eq": rx_data_syms,
        "tx_bits_payload": data_bits_payload,
        "tx_bits_padded": data_bits_padded,
        "rx_bits_payload": rx_bits_payload,
        "rx_bits_padded": rx_bits_padded,
        "ber_payload": ber_payload,
        "ber_padded": ber_padded,
        "payload_bit_errors": payload_bit_errors,
        "padded_bit_errors": padded_bit_errors,
        "duration_s": duration_s,
        "throughput_payload_bps": throughput_payload_bps,
        "goodput_bps": goodput_bps,
        "grid_data_re_total": grid_data_re_total,
        "bits_per_symbol": bps,
        "throughput_offered_bps": throughput_offered_bps,
        "goodput_offered_bps": goodput_offered_bps,
        "throughput_max_grid_bps": throughput_max_grid_bps,
        "modem": modem,
    }
