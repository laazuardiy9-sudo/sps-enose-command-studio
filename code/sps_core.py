"""
sps_core.py — Implementasi inti operasi sinyal, konvolusi, dan DFT/PSD
mengikuti konvensi dan penurunan matematis pada SPS_160_Slide_Akademik.pdf:
  - Blok A: Operasi kombinasi linear, z-score, respons relatif, perkalian & gating.
  - Blok B: Konvolusi langsung O(NM), mode full/same/valid, filter kausal lfilter,
            running sum O(1), evaluasi interior valid (delay, roughness ratio, RMS).
  - Blok C: DFT langsung O(N^2), IDFT, rFFT skala amplitudo satu sisi (Hann periodik),
            periodogram PSD (density 1/(fs * sum(w^2))), dan perubahan daya pita (dB).
"""

from __future__ import annotations
import numpy as np
from scipy import signal
from scipy.signal.windows import blackman, hamming, hann


def _validate_1d(x: np.ndarray, name: str = "x") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Input '{name}' harus array 1D tak-kosong (shape={arr.shape}).")
    if not np.isfinite(arr).all():
        raise ValueError(f"Input '{name}' mengandung NaN atau Inf.")
    return arr


# ==============================================================================
# BLOK A: OPERASI DASAR & KOMBINASI MULTIKANAL
# ==============================================================================
def combine_linear(x: np.ndarray, z: np.ndarray, a: float = 1.0, b: float = 1.0) -> np.ndarray:
    xa = _validate_1d(x, "x")
    za = _validate_1d(z, "z")
    if xa.shape != za.shape:
        raise ValueError(f"Panjang tidak sama: len(x)={len(xa)} != len(z)={len(za)}")
    return float(a) * xa + float(b) * za


def z_score(x: np.ndarray) -> np.ndarray:
    xa = _validate_1d(x, "x")
    if xa.size < 2:
        raise ValueError("z_score membutuhkan minimal 2 sampel.")
    sd = float(np.std(xa, ddof=1))
    if sd <= 1e-15:
        return np.zeros_like(xa)
    return (xa - float(np.mean(xa))) / sd


def relative_response(x: np.ndarray, n_ref: int = 30) -> np.ndarray:
    """r[n] = x[n] / mean(x[0:n_ref]) - 1 (Slide 135)."""
    xa = _validate_1d(x, "x")
    k = min(max(1, int(n_ref)), xa.size)
    ref = float(np.mean(xa[:k]))
    if abs(ref) <= 1e-15:
        raise ValueError("Nilai referensi awal mendekati nol.")
    return xa / ref - 1.0


def pointwise_mul(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    xa = _validate_1d(x, "x")
    za = _validate_1d(z, "z")
    if xa.shape != za.shape:
        raise ValueError(f"Panjang tidak sama: len(x)={len(xa)} != len(z)={len(za)}")
    return xa * za


# ==============================================================================
# BLOK B: KONVOLUSI, LTI, RUNNING SUM, & EVALUASI TRADE-OFF INTERIOR VALID
# ==============================================================================
def convolve_direct(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Konvolusi linear langsung O(NM) mode full dari definisi (Slide 73)."""
    xa = _validate_1d(x, "x")
    ha = _validate_1d(h, "h")
    n, m = xa.size, ha.size
    y = np.zeros(n + m - 1, dtype=np.float64)
    for i in range(n):
        xi = xa[i]
        for j in range(m):
            y[i + j] += xi * ha[j]
    return y


def convolve_mode(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """
    Mode keluaran konvolusi (Slide 60 & 74):
      - 'full'   : panjang N + M - 1
      - 'same'   : potongan tengah sepanjang N (bukan kausal!)
      - 'valid'  : hanya overlap penuh sepanjang N - M + 1
      - 'causal' : N elemen awal keluaran full (zero-state kausal, identik lfilter(h, [1], x))
    """
    xa = _validate_1d(x, "x")
    ha = _validate_1d(h, "h")
    if mode in ("full", "same", "valid"):
        return signal.convolve(xa, ha, mode=mode)
    elif mode == "causal":
        return signal.lfilter(ha, [1.0], xa)
    else:
        raise ValueError(f"Mode '{mode}' tidak dikenal.")


def running_sum_ma(x: np.ndarray, m_win: int) -> np.ndarray:
    """Moving average kausal O(1) per sampel menggunakan circular buffer (Slide 72 & 76)."""
    xa = _validate_1d(x, "x")
    m = int(m_win)
    if m <= 0:
        raise ValueError("Panjang jendela M harus positif.")
    buf = np.zeros(m, dtype=np.float64)
    pos = 0
    acc = 0.0
    y = np.zeros_like(xa)
    for idx, val in enumerate(xa):
        acc += val - buf[pos]
        buf[pos] = val
        pos = (pos + 1) % m
        y[idx] = acc / m
    return y


def moving_average_kernel(m_win: int) -> np.ndarray:
    m = int(m_win)
    if m <= 0:
        raise ValueError("M harus positif.")
    return np.ones(m, dtype=np.float64) / float(m)


def roughness(x: np.ndarray) -> float:
    """Roughness = simpangan baku beda-sampel (Slide 81)."""
    xa = _validate_1d(x, "x")
    if xa.size < 3:
        return 0.0
    return float(np.std(np.diff(xa), ddof=1))


def evaluate_ma_valid_interior(x: np.ndarray, m_win: int) -> dict:
    """
    Evaluasi trade-off moving average panjang ganjil M pada interior valid yang selaras:
    y_valid dibandingkan terhadap x[d : N - d] dengan d = (M - 1) // 2 (Slide 81 & 137).
    """
    xa = _validate_1d(x, "x")
    m = int(m_win)
    if m < 3 or m % 2 == 0:
        raise ValueError("M harus bilangan bulat ganjil >= 3.")
    if xa.size <= m:
        raise ValueError(f"Panjang sinyal ({xa.size}) harus lebih besar dari M ({m}).")
    d = (m - 1) // 2
    h = moving_average_kernel(m)
    y_valid = signal.convolve(xa, h, mode="valid")
    x_interior = xa[d : xa.size - d]
    r_orig = roughness(x_interior)
    r_filt = roughness(y_valid)
    r_ratio = r_filt / r_orig if r_orig > 1e-15 else 0.0
    rms_change = float(np.sqrt(np.mean((y_valid - x_interior) ** 2)))
    return {
        "M": m,
        "delay_samples": d,
        "roughness_orig": r_orig,
        "roughness_filt": r_filt,
        "roughness_ratio": r_ratio,
        "rms_change": rms_change,
        "y_valid": y_valid,
        "x_interior": x_interior,
    }


# ==============================================================================
# BLOK C: DFT, rFFT SATU SISI, PERIODOGRAM PSD, DAN DAYA PITA
# ==============================================================================
def dft_direct(x: np.ndarray) -> np.ndarray:
    """DFT langsung O(N^2) mengikuti konvensi NumPy (forward tanpa 1/N, Slide 88 & 113)."""
    xa = _validate_1d(x, "x")
    n = xa.size
    out = np.zeros(n, dtype=np.complex128)
    for k in range(n):
        acc = 0.0 + 0.0j
        for j in range(n):
            acc += xa[j] * np.exp(-2j * np.pi * k * j / n)
        out[k] = acc
    return out


def idft_direct(X: np.ndarray) -> np.ndarray:
    """Inverse DFT langsung O(N^2) dengan faktor 1/N (Slide 89)."""
    Xa = np.asarray(X, dtype=np.complex128)
    if Xa.ndim != 1 or Xa.size == 0:
        raise ValueError("Input X harus 1D tak-kosong.")
    n = Xa.size
    out = np.zeros(n, dtype=np.complex128)
    for j in range(n):
        acc = 0.0 + 0.0j
        for k in range(n):
            acc += Xa[k] * np.exp(2j * np.pi * k * j / n)
        out[j] = acc / n
    return out


def rfft_single_sided(
    x: np.ndarray,
    fs: float = 1.0,
    window_name: str = "hann",
    detrend_mode: str | None = None,
    nfft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Spektrum amplitudo satu sisi dengan coherent gain (Slide 99, 108, 114).
    DC dan Nyquist (bila N genap) TIDAK digandakan.
    """
    xa = _validate_1d(x, "x")
    n = xa.size
    if detrend_mode == "mean":
        xa = xa - float(np.mean(xa))
    elif detrend_mode == "linear":
        xa = signal.detrend(xa, type="linear")

    w = _get_window(window_name, n)

    n_trans = int(nfft) if nfft is not None else n
    if n_trans < n:
        raise ValueError("nfft tidak boleh lebih kecil dari N.")

    X = np.fft.rfft(xa * w, n=n_trans)
    freqs = np.fft.rfftfreq(n_trans, d=1.0 / float(fs))
    amp = np.abs(X) / float(np.sum(w))
    if n_trans % 2 == 0:
        amp[1:-1] *= 2.0
    else:
        amp[1:] *= 2.0
    return freqs, amp


def periodogram_psd(
    x: np.ndarray,
    fs: float = 1.0,
    window_name: str = "hann",
    detrend_mode: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Periodogram PSD satu sisi berskala density: 1 / (fs * sum(w^2)) (Slide 111 & 139).
    Sesuai dengan `scipy.signal.periodogram(..., scaling='density')`.
    """
    xa = _validate_1d(x, "x")
    n = xa.size
    if detrend_mode == "mean":
        xa = xa - float(np.mean(xa))
    elif detrend_mode == "linear":
        xa = signal.detrend(xa, type="linear")

    w = _get_window(window_name, n)

    X = np.fft.rfft(xa * w)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    pxx = (np.abs(X) ** 2) / (float(fs) * float(np.sum(w ** 2)))
    if n % 2 == 0:
        pxx[1:-1] *= 2.0
    else:
        pxx[1:] *= 2.0
    return freqs, pxx


def band_power_db(
    freqs: np.ndarray,
    pxx_filt: np.ndarray,
    pxx_orig: np.ndarray,
    f_low: float,
    f_high: float,
) -> tuple[float, float, float]:
    """Menghitung P_B = integral PSD pada [f_low, f_high] dan perubahan Delta P_B (dB) (Slide 140)."""
    mask = (freqs >= float(f_low)) & (freqs <= float(f_high))
    if np.sum(mask) < 2:
        raise ValueError("Rentang frekuensi pita mengandung kurang dari 2 bin.")
    pb_orig = float(np.trapezoid(pxx_orig[mask], freqs[mask]))
    pb_filt = float(np.trapezoid(pxx_filt[mask], freqs[mask]))
    delta_db = float(10.0 * np.log10(max(pb_filt, 1e-30) / max(pb_orig, 1e-30)))
    return pb_orig, pb_filt, delta_db


# ==============================================================================
# EKSTENSI DASHBOARD STUDIO: BASELINE, MULTI-FILTER, WELCH, STFT, & FREQZ
# ==============================================================================
def _get_window(name: str, n: int) -> np.ndarray:
    w_name = name.lower()
    if w_name == "rect":
        return np.ones(n, dtype=np.float64)
    if w_name == "hann":
        return hann(n, sym=False)
    if w_name == "hamming":
        return hamming(n, sym=False)
    if w_name == "blackman":
        return blackman(n, sym=False)
    raise ValueError(f"Window '{name}' tidak dikenal.")


def apply_baseline(x: np.ndarray, mode: str = "none", n_base: int = 10) -> np.ndarray:
    xa = _validate_1d(x, "x")
    m = mode.lower()
    if m == "none":
        return xa.copy()
    k = min(max(1, int(n_base)), xa.size)
    y0 = float(np.mean(xa[:k]))
    if m == "diff":
        return xa - y0
    if m == "rel":
        return (xa - y0) / (y0 if abs(y0) > 1e-12 else 1.0)
    if m == "zscore":
        return z_score(xa)
    if m == "minmax":
        lo, hi = float(np.min(xa)), float(np.max(xa))
        span = hi - lo if (hi - lo) > 1e-12 else 1.0
        return (xa - lo) / span
    return xa.copy()


def apply_detrend(x: np.ndarray, mode: str = "none") -> np.ndarray:
    xa = _validate_1d(x, "x")
    if mode == "mean":
        return xa - float(np.mean(xa))
    if mode == "linear" and xa.size >= 3:
        return signal.detrend(xa, type="linear")
    return xa.copy()


def hampel_filter(x: np.ndarray, k: int = 7, n_sigma: float = 3.0) -> np.ndarray:
    xa = _validate_1d(x, "x")
    y = xa.copy()
    half = max(1, int(k) // 2)
    n = xa.size
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = xa[lo:hi]
        med = float(np.median(seg))
        mad = 1.4826 * float(np.median(np.abs(seg - med)))
        if mad > 1e-12 and abs(xa[i] - med) > float(n_sigma) * mad:
            y[i] = med
    return y


def apply_filter_engine(
    x: np.ndarray,
    engine: str = "ma",
    m_win: int = 21,
    order: int = 4,
    cutoff_norm: float = 0.16,
    n_sigma: float = 3.0,
    causal: bool = False,
) -> dict:
    """
    Menjalankan mesin filter pilihan dan mengembalikan:
      y: array hasil sepanjang N (None/NaN tidak ada; padding tepi dijelaskan secara eksplisit)
      y_valid: interior valid untuk MA/Gaussian atau penuh untuk IIR/SG/Median
      delay_samples: perkiraan delay kausal (sampel)
      b, a: koefisien filter linear (jika relevan untuk plot |H(e^jw)|)
    """
    xa = _validate_1d(x, "x")
    n = xa.size
    eng = engine.lower()
    m = max(3, int(m_win))
    if m % 2 == 0:
        m += 1
    m = min(m, n if n % 2 == 1 else max(3, n - 1))

    if eng == "none" or n < 5:
        return {"y": xa.copy(), "delay": 0.0, "b": np.array([1.0]), "a": np.array([1.0])}

    if eng == "ma":
        h = moving_average_kernel(m)
        if causal:
            y = running_sum_ma(xa, m)
        else:
            d = (m - 1) // 2
            padded = np.pad(xa, d, mode="edge")
            y = signal.convolve(padded, h, mode="valid")
        return {"y": y, "delay": float((m - 1) // 2), "b": h, "a": np.array([1.0])}

    if eng == "gaussian":
        d = (m - 1) // 2
        sigma = max(0.5, m / 5.0)
        k_grid = np.arange(-d, d + 1, dtype=np.float64)
        h = np.exp(-0.5 * (k_grid / sigma) ** 2)
        h /= np.sum(h)
        if causal:
            y = signal.lfilter(h, [1.0], xa)
        else:
            padded = np.pad(xa, d, mode="edge")
            y = signal.convolve(padded, h, mode="valid")
        return {"y": y, "delay": float(d), "b": h, "a": np.array([1.0])}

    if eng == "savgol":
        w = max(5, m)
        w = min(w, n if n % 2 == 1 else n - 1)
        poly = min(2, w - 2)
        y = signal.savgol_filter(xa, window_length=w, polyorder=poly)
        coeffs = signal.savgol_coeffs(w, poly)
        return {"y": y, "delay": 0.0, "b": coeffs, "a": np.array([1.0])}

    if eng == "butter":
        ord_i = max(1, min(6, int(order)))
        wn = max(0.01, min(0.95, float(cutoff_norm)))
        b, a = signal.butter(N=ord_i, Wn=wn, btype="low")
        if causal or n <= 3 * max(len(a), len(b)):
            zi = signal.lfilter_zi(b, a) * xa[0]
            y, _ = signal.lfilter(b, a, xa, zi=zi)
            _, gd = signal.group_delay((b, a), w=64)
            delay_est = float(np.median(gd[:16])) if len(gd) else 0.0
        else:
            y = signal.filtfilt(b, a, xa)
            delay_est = 0.0
        return {"y": y, "delay": delay_est, "b": b, "a": a}

    if eng == "median":
        k_med = min(m, n if n % 2 == 1 else n - 1)
        k_med = max(3, k_med)
        y = signal.medfilt(xa, kernel_size=k_med)
        return {"y": y, "delay": 0.0, "b": np.array([1.0]), "a": np.array([1.0])}

    if eng == "hampel":
        y = hampel_filter(xa, k=m, n_sigma=n_sigma)
        return {"y": y, "delay": 0.0, "b": np.array([1.0]), "a": np.array([1.0])}

    if eng == "ewma":
        alpha = 2.0 / (float(m) + 1.0)
        b = np.array([alpha], dtype=np.float64)
        a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)
        if causal or n <= 12:
            zi = signal.lfilter_zi(b, a) * xa[0]
            y, _ = signal.lfilter(b, a, xa, zi=zi)
            delay_est = (1.0 - alpha) / max(alpha, 1e-6)
        else:
            y = signal.filtfilt(b, a, xa)
            delay_est = 0.0
        return {"y": y, "delay": round(float(delay_est), 2), "b": b, "a": a}

    if eng == "bessel":
        ord_i = max(1, min(6, int(order)))
        wn = max(0.01, min(0.95, float(cutoff_norm)))
        b, a = signal.bessel(N=ord_i, Wn=wn, btype="low", norm="phase")
        if causal or n <= 3 * max(len(a), len(b)):
            zi = signal.lfilter_zi(b, a) * xa[0]
            y, _ = signal.lfilter(b, a, xa, zi=zi)
            _, gd = signal.group_delay((b, a), w=64)
            delay_est = float(np.median(gd[:16])) if len(gd) else 0.0
        else:
            y = signal.filtfilt(b, a, xa)
            delay_est = 0.0
        return {"y": y, "delay": round(float(delay_est), 2), "b": b, "a": a}

    if eng == "notch":
        wn = max(0.02, min(0.95, float(cutoff_norm)))
        q_fac = max(2.0, float(m) / 3.0)
        b, a = signal.iirnotch(w0=wn, Q=q_fac)
        if causal or n <= 12:
            zi = signal.lfilter_zi(b, a) * xa[0]
            y, _ = signal.lfilter(b, a, xa, zi=zi)
            delay_est = 1.0
        else:
            y = signal.filtfilt(b, a, xa)
            delay_est = 0.0
        return {"y": y, "delay": delay_est, "b": b, "a": a}

    raise ValueError(f"Engine filter '{engine}' tidak dikenal.")


def compute_spectrum(
    x: np.ndarray,
    fs: float = 1.0,
    method: str = "periodogram",
    window_name: str = "hann",
    detrend_mode: str = "linear",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Menghitung spektrum sesuai metode pilihan ('periodogram', 'welch', 'rfft')."""
    xa = _validate_1d(x, "x")
    meth = method.lower()
    if meth == "periodogram":
        xd = apply_detrend(xa, detrend_mode)
        w = _get_window(window_name, xd.size)
        X = np.fft.rfft(xd * w)
        freqs = np.fft.rfftfreq(xd.size, d=1.0 / float(fs))
        pxx = (np.abs(X) ** 2) / (float(fs) * float(np.sum(w ** 2)))
        if xd.size % 2 == 0:
            pxx[1:-1] *= 2.0
        else:
            pxx[1:] *= 2.0
        return freqs, pxx, "PSD (unit^2 / freq)"
    if meth == "welch":
        nperseg = min(128, max(16, xa.size // 4))
        w = _get_window(window_name, nperseg)
        det_arg = detrend_mode if detrend_mode in ("constant", "linear") else ("constant" if detrend_mode == "mean" else False)
        freqs, pxx = signal.welch(xa, fs=float(fs), window=w, nperseg=nperseg, detrend=det_arg, scaling="density")
        return freqs, pxx, "Welch PSD (unit^2 / freq)"
    if meth == "rfft":
        freqs, amp = rfft_single_sided(xa, fs=fs, window_name=window_name, detrend_mode=detrend_mode)
        return freqs, amp, "Amplitudo Satu Sisi"
    raise ValueError(f"Metode spektrum '{method}' tidak dikenal.")


def compute_stft_grid(x: np.ndarray, fs: float = 1.0, max_t: int = 80, max_f: int = 40) -> dict:
    xa = _validate_1d(x, "x")
    nperseg = min(64, max(16, xa.size // 8))
    if xa.size < 32:
        return {"t": [], "f": [], "z_db": []}
    f, t, Zxx = signal.stft(apply_detrend(xa, "linear"), fs=float(fs), window="hann", nperseg=nperseg, noverlap=int(nperseg * 0.75))
    mag_db = 20.0 * np.log10(np.maximum(np.abs(Zxx), 1e-6))
    st_t = max(1, len(t) // max_t)
    st_f = max(1, len(f) // max_f)
    return {
        "t": [round(float(v), 3) for v in t[::st_t]],
        "f": [round(float(v), 4) for v in f[::st_f]],
        "z_db": [[round(float(val), 2) for val in row[::st_t]] for row in mag_db[::st_f]],
    }


# ==============================================================================
# EKSTENSI V3: KINETIKA ADSORPSI, DIAGNOSTIK FILTER, PCA/SILHOUETTE, & ESP32 HIL
# ==============================================================================
def compute_kinetics(y: np.ndarray, dt: float = 1.0, m_win: int = 11) -> dict:
    """Menghitung laju adsorpsi/desorpsi dy/dt dan percepatan d2y/dt2 secara mulus."""
    ya = _validate_1d(y, "y")
    n = ya.size
    step_dt = max(float(dt), 1e-6)
    if n >= 7:
        w = min(max(5, int(m_win) | 1), n if n % 2 == 1 else n - 1)
        poly = min(2, w - 2)
        dy = signal.savgol_filter(ya, window_length=w, polyorder=poly, deriv=1, delta=step_dt)
        d2y = signal.savgol_filter(ya, window_length=w, polyorder=poly, deriv=2, delta=step_dt) if w >= 5 else np.gradient(dy, step_dt)
    elif n >= 2:
        dy = np.gradient(ya, step_dt)
        d2y = np.gradient(dy, step_dt)
    else:
        dy = np.zeros_like(ya)
        d2y = np.zeros_like(ya)
    idx_up = int(np.argmax(dy)) if n else 0
    idx_dn = int(np.argmin(dy)) if n else 0
    return {
        "dy_dt": dy,
        "d2y_dt2": d2y,
        "max_ads_rate": round(float(dy[idx_up]), 6) if n else 0.0,
        "max_ads_idx": idx_up,
        "max_des_rate": round(float(dy[idx_dn]), 6) if n else 0.0,
        "max_des_idx": idx_dn,
    }


def compute_filter_diagnostics(b: np.ndarray, a: np.ndarray, fs: float = 1.0, n_imp: int = 41) -> dict:
    """Menghitung respons magnitudo (dB), fasa terurai (derajat), impuls h[n], dan step s[n]."""
    w_hz, h_resp = signal.freqz(b, a, worN=160, fs=float(fs))
    mag_db = [round(float(20.0 * np.log10(max(abs(v), 1e-6))), 2) for v in h_resp]
    phase_deg = [round(float(v), 2) for v in np.degrees(np.unwrap(np.angle(h_resp)))]
    imp_x = np.zeros(max(8, int(n_imp)), dtype=np.float64)
    imp_x[0] = 1.0
    h_imp = signal.lfilter(b, a, imp_x)
    s_step = np.cumsum(h_imp)
    return {
        "freqs": [round(float(v), 5) for v in w_hz],
        "mag_db": mag_db,
        "phase_deg": phase_deg,
        "imp_n": list(range(len(h_imp))),
        "impulse": [round(float(v), 5) for v in h_imp],
        "step": [round(float(v), 5) for v in s_step],
    }


def extract_channel_features(mat: np.ndarray, cols: list[str], dt: float = 1.0) -> list[dict]:
    """Mengekstraksi 12 fitur fisik, kinetik, dan statistik E-Nose untuk setiap kanal."""
    n_rows, n_cols = mat.shape
    step_dt = max(float(dt), 1e-6)
    k_base = min(max(1, n_rows // 20), 15, n_rows)
    out = []
    for ci in range(min(n_cols, len(cols))):
        arr = np.asarray(mat[:, ci], dtype=np.float64)
        y0 = float(np.mean(arr[:k_base]))
        p_max = float(np.max(arr))
        p_min = float(np.min(arr))
        delta_r = p_max - y0
        rel_r = delta_r / (abs(y0) if abs(y0) > 1e-9 else 1.0)
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if n_rows > 1 else 0.0
        rgh = roughness(arr) if n_rows >= 3 else 0.0
        auc = float(np.trapezoid(arr, dx=step_dt)) if n_rows >= 2 else 0.0
        dy = np.gradient(arr, step_dt) if n_rows >= 2 else np.zeros(1)
        max_slp = float(np.max(np.abs(dy)))
        centered = arr - mu
        m3 = float(np.mean(centered ** 3)) / (sd ** 3) if sd > 1e-12 else 0.0
        m4 = float(np.mean(centered ** 4)) / (sd ** 4) - 3.0 if sd > 1e-12 else 0.0
        rms = float(np.sqrt(np.mean(arr ** 2)))
        crest = float(np.max(np.abs(arr))) / rms if rms > 1e-12 else 0.0
        out.append({
            "channel": cols[ci],
            "y0": round(y0, 4),
            "peak_max": round(p_max, 4),
            "peak_min": round(p_min, 4),
            "delta_r": round(delta_r, 4),
            "rel_resp": round(rel_r, 4),
            "mean": round(mu, 4),
            "std": round(sd, 4),
            "roughness": round(rgh, 5),
            "auc": round(auc, 3),
            "max_slope": round(max_slp, 5),
            "skewness": round(m3, 3),
            "kurtosis": round(m4, 3),
            "crest_factor": round(crest, 3),
        })
    return out


def compute_silhouette_score(coords: np.ndarray, labels: list[str]) -> float | None:
    """Menghitung Silhouette Coefficient murni dengan NumPy pada ruang fitur/PCA."""
    n = len(labels)
    if n < 6 or coords.shape[0] != n:
        return None
    lbl_arr = np.asarray(labels)
    uniq = np.unique(lbl_arr)
    if len(uniq) < 2 or len(uniq) >= n:
        return None
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    s_vals = []
    for i in range(n):
        own = lbl_arr == lbl_arr[i]
        own_cnt = int(np.sum(own))
        if own_cnt <= 1:
            s_vals.append(0.0)
            continue
        a_i = float(np.sum(dist[i, own])) / (own_cnt - 1)
        b_i = float("inf")
        for u in uniq:
            if u == lbl_arr[i]:
                continue
            other = lbl_arr == u
            if np.any(other):
                b_i = min(b_i, float(np.mean(dist[i, other])))
        denom = max(a_i, b_i)
        s_vals.append((b_i - a_i) / denom if denom > 1e-12 else 0.0)
    return round(float(np.mean(s_vals)), 4)


def compute_pca_svd(
    X: np.ndarray,
    labels: list[str],
    feature_names: list[str],
    sample_names: list[str] | None = None,
    max_points: int = 320,
) -> dict:
    """PCA berbasis SVD murni (Z-score per kanal) + Loadings sensor + Silhouette Score."""
    Xa = np.asarray(X, dtype=np.float64)
    if Xa.ndim != 2 or Xa.shape[0] < 3 or Xa.shape[1] < 2:
        return {"points": [], "explained_pct": [100.0, 0.0, 0.0], "loadings": [], "silhouette": None}
    if Xa.shape[0] > max_points:
        idx = np.linspace(0, Xa.shape[0] - 1, max_points, dtype=int)
        Xa = Xa[idx]
        labels = [labels[i] for i in idx]
        if sample_names:
            sample_names = [sample_names[i] for i in idx]

    mu = np.mean(Xa, axis=0)
    sd = np.std(Xa, axis=0)
    sd[sd < 1e-12] = 1.0
    Xz = (Xa - mu) / sd
    U, S, Vt = np.linalg.svd(Xz, full_matrices=False)
    eig = (S ** 2) / max(1, Xa.shape[0] - 1)
    tot_var = float(np.sum(eig)) or 1.0
    exp_pct = [round(float(v / tot_var * 100.0), 2) for v in eig[:3]]
    while len(exp_pct) < 3:
        exp_pct.append(0.0)

    scores = U * S
    pc1 = scores[:, 0]
    pc2 = scores[:, 1] if scores.shape[1] > 1 else np.zeros(Xa.shape[0])
    pc3 = scores[:, 2] if scores.shape[1] > 2 else np.zeros(Xa.shape[0])

    sil = compute_silhouette_score(np.column_stack([pc1, pc2]), labels)
    points = []
    for i in range(Xa.shape[0]):
        points.append({
            "x": round(float(pc1[i]), 4),
            "y": round(float(pc2[i]), 4),
            "z": round(float(pc3[i]), 4),
            "label": str(labels[i]),
            "name": sample_names[i] if sample_names and i < len(sample_names) else f"#{i}",
        })

    loadings = []
    for fi in range(min(len(feature_names), Vt.shape[1])):
        l1 = float(Vt[0, fi])
        l2 = float(Vt[1, fi]) if Vt.shape[0] > 1 else 0.0
        loadings.append({
            "channel": feature_names[fi],
            "pc1": round(l1, 4),
            "pc2": round(l2, 4),
            "importance": round(float(np.hypot(l1, l2)), 4),
        })
    loadings.sort(key=lambda r: r["importance"], reverse=True)
    return {
        "points": points,
        "explained_pct": exp_pct,
        "loadings": loadings[:16],
        "silhouette": sil,
        "n_points": len(points),
        "n_features": int(Xa.shape[1]),
    }


def simulate_esp32s3_hil(x_raw: np.ndarray, y_float_causal: np.ndarray, m_win: int = 21, fs: float = 1.0) -> dict:
    """
    Mensimulasikan jalur akuisisi hardware ESP32-S3:
      1. Kuantisasi SAR ADC 12-bit (0..4095)
      2. Ring-Buffer Moving Average integer O(1) (i32 accumulator)
      3. Fixed-Point Q15 Exponential Moving Average (i32/i16)
      4. Audit SQNR ADC, RMSE fixed vs float64, beban SRAM & siklus CPU Xtensa LX7 @ 240 MHz.
    """
    xa = _validate_1d(x_raw, "x_raw")
    n = xa.size
    m = max(3, min(int(m_win), n))
    vmin, vmax = float(np.min(xa)), float(np.max(xa))
    span = vmax - vmin if (vmax - vmin) > 1e-12 else 1.0

    # 1. Kuantisasi ADC 12-bit (4096 level)
    adc_u12 = np.clip(np.round(((xa - vmin) / span) * 4095.0), 0, 4095).astype(np.int32)
    x_adc_phys = vmin + (adc_u12.astype(np.float64) / 4095.0) * span
    q_err = xa - x_adc_phys
    p_sig = float(np.mean((xa - np.mean(xa)) ** 2)) or 1e-12
    p_qnoise = float(np.mean(q_err ** 2))
    sqnr_db = float(10.0 * np.log10(p_sig / max(p_qnoise, 1e-18)))

    # 2. Integer O(1) Ring-Buffer Moving Average pada kode ADC 12-bit
    ring = np.zeros(m, dtype=np.int64)
    acc = 0
    head = 0
    count = 0
    ma_codes = np.zeros(n, dtype=np.float64)
    for i in range(n):
        val = int(adc_u12[i])
        if count < m:
            acc += val
            ring[head] = val
            count += 1
            head = (head + 1) % m
            ma_codes[i] = acc // count
        else:
            acc += val - int(ring[head])
            ring[head] = val
            head = (head + 1) % m
            ma_codes[i] = acc // m
    y_fixed_ma = vmin + (ma_codes / 4095.0) * span

    # 3. Fixed-Point Q15 EWMA: y_q15 = (alpha_q15 * x_q15 + (32768 - alpha_q15) * y_q15) >> 15
    alpha_f = 2.0 / (float(m) + 1.0)
    alpha_q15 = max(1, min(32767, int(round(alpha_f * 32768.0))))
    beta_q15 = 32768 - alpha_q15
    x_q15 = (adc_u12 << 3)  # 12-bit -> 15-bit unsigned range 0..32760
    y_acc_q15 = int(x_q15[0])
    ewma_q15 = np.zeros(n, dtype=np.float64)
    for i in range(n):
        y_acc_q15 = (alpha_q15 * int(x_q15[i]) + beta_q15 * y_acc_q15 + 16384) >> 15
        ewma_q15[i] = y_acc_q15 / 8.0
    y_fixed_ewma = vmin + (ewma_q15 / 4095.0) * span

    # Perbandingan dengan referensi float64 kausal MA (konvensi warm-up identik 1..M)
    csum_f = np.cumsum(np.insert(xa, 0, 0.0))
    y_ref_ma = np.empty(n, dtype=np.float64)
    for i in range(n):
        cnt_i = i + 1 if i + 1 < m else m
        y_ref_ma[i] = (csum_f[i + 1] - csum_f[i + 1 - cnt_i]) / float(cnt_i)
    diff_fixed = y_fixed_ma - y_ref_ma
    rmse_fixed = float(np.sqrt(np.mean(diff_fixed ** 2)))
    max_err_fixed = float(np.max(np.abs(diff_fixed)))

    # Estimasi memori SRAM & beban siklus Xtensa LX7 (240 MHz)
    sram_ring_bytes = m * 2 + 24
    sram_lut_bytes = n * 2
    cycles_per_sample = 22  # load + sub + add + store + modulo + div/shift
    cpu_load_pct = (cycles_per_sample * float(fs) / 240_000_000.0) * 100.0

    return {
        "adc_u12": adc_u12,
        "x_adc_phys": x_adc_phys,
        "y_fixed_ma": y_fixed_ma,
        "y_fixed_ewma": y_fixed_ewma,
        "y_float_ma": y_ref_ma,
        "sqnr_db": round(sqnr_db, 2),
        "rmse_fixed_vs_float": round(rmse_fixed, 6),
        "max_err_fixed_vs_float": round(max_err_fixed, 6),
        "sram_ring_bytes": int(sram_ring_bytes),
        "sram_lut_bytes": int(sram_lut_bytes),
        "sram_pct_of_512kb": round((sram_ring_bytes + sram_lut_bytes) / (512 * 1024) * 100.0, 4),
        "alpha_q15": int(alpha_q15),
        "cycles_per_sample": int(cycles_per_sample),
        "cpu_load_pct_240mhz": round(cpu_load_pct, 7),
        "vmin": round(vmin, 6),
        "vmax": round(vmax, 6),
    }

