"""
test_sps.py — Pengujian unit sintetis & analitis sesuai Slide 119–120 & 151–152:
Menjalankan verifikasi numerik terhadap jawaban analitis, menyimpan bukti ke
`results/python_tests.json` dan `results/benchmark_python.csv`.
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy import signal

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE_DIR))

import sps_core as sc  # noqa: E402


def run_all_tests() -> dict:
    rng = np.random.default_rng(2026)
    x64 = rng.standard_normal(64)
    h9 = rng.standard_normal(9)

    tests = []

    # 1. Manual convolution [1,2,3]*[1,-1,2] == [1,1,3,1,6] & direct vs NumPy (64, 9)
    y_manual = sc.convolve_direct(np.array([1.0, 2.0, 3.0]), np.array([1.0, -1.0, 2.0]))
    err_manual = float(np.max(np.abs(y_manual - np.array([1.0, 1.0, 3.0, 1.0, 6.0]))))
    y_dir = sc.convolve_direct(x64, h9)
    y_np = np.convolve(x64, h9, mode="full")
    err_conv_np = float(np.max(np.abs(y_dir - y_np)))
    assert err_manual < 1e-12 and err_conv_np < 1e-12
    tests.append({"test": "Konvolusi manual vs NumPy (N=64, M=9, seed=2026)", "max_abs_error": err_conv_np, "passed": True})

    # 2. FFT convolution vs direct (L >= N + M - 1)
    L = 128
    y_fft = np.fft.ifft(np.fft.fft(x64, n=L) * np.fft.fft(h9, n=L)).real[: len(x64) + len(h9) - 1]
    err_fft_conv = float(np.max(np.abs(y_fft - y_dir)))
    assert err_fft_conv < 1e-12
    tests.append({"test": "Konvolusi FFT (L=128) vs langsung", "max_abs_error": err_fft_conv, "passed": True})

    # 3. 4-point DFT [1,0,-1,0] == [0,2,0,2] & direct DFT vs NumPy FFT (N=64)
    X4 = sc.dft_direct(np.array([1.0, 0.0, -1.0, 0.0]))
    err_dft4 = float(np.max(np.abs(X4 - np.array([0.0, 2.0, 0.0, 2.0]))))
    X_dir = sc.dft_direct(x64)
    X_np = np.fft.fft(x64)
    err_dft_np = float(np.max(np.abs(X_dir - X_np)))
    assert err_dft4 < 1e-12 and err_dft_np < 1e-10
    tests.append({"test": "DFT langsung vs NumPy FFT (N=64)", "max_abs_error": err_dft_np, "passed": True})

    # 4. DFT-IDFT roundtrip
    x_rec = sc.idft_direct(X_dir)
    err_roundtrip = float(np.max(np.abs(x_rec.real - x64)))
    assert err_roundtrip < 1e-10
    tests.append({"test": "DFT-IDFT roundtrip", "max_abs_error": err_roundtrip, "passed": True})

    # 5. Parseval theorem
    e_time = float(np.sum(np.abs(x64) ** 2))
    e_freq = float(np.sum(np.abs(X_dir) ** 2) / len(x64))
    err_parseval = abs(e_time - e_freq) / e_time
    assert err_parseval < 1e-12
    tests.append({"test": "Teorema Parseval (galat relatif)", "max_abs_error": err_parseval, "passed": True})

    # 6. Running sum O(1) vs scipy.signal.lfilter
    m_win = 9
    y_run = sc.running_sum_ma(x64, m_win)
    y_lf = signal.lfilter(np.ones(m_win) / m_win, [1.0], x64)
    err_run = float(np.max(np.abs(y_run - y_lf)))
    assert err_run < 1e-12
    tests.append({"test": "Running sum O(1) vs lfilter (M=9)", "max_abs_error": err_run, "passed": True})

    # 7. Two-tone + DC amplitude check (Slide 97-99 & 114, even & odd N)
    N_ev, fs_ev = 256, 256.0
    n_ev = np.arange(N_ev)
    sig_ev = 1.2 + 2.0 * np.cos(2 * np.pi * 16 * n_ev / fs_ev + 0.4) + 0.7 * np.sin(2 * np.pi * 48 * n_ev / fs_ev)
    f_ev, a_ev = sc.rfft_single_sided(sig_ev, fs=fs_ev, window_name="hann", detrend_mode=None)
    err_amp_ev = float(max(abs(a_ev[0] - 1.2), abs(a_ev[16] - 2.0), abs(a_ev[48] - 0.7)))

    N_odd, fs_odd = 255, 255.0
    n_odd = np.arange(N_odd)
    sig_odd = 1.2 + 2.0 * np.cos(2 * np.pi * 15 * n_odd / fs_odd)
    f_odd, a_odd = sc.rfft_single_sided(sig_odd, fs=fs_odd, window_name="rect", detrend_mode=None)
    err_amp_odd = float(max(abs(a_odd[0] - 1.2), abs(a_odd[15] - 2.0)))
    assert err_amp_ev < 1e-10 and err_amp_odd < 1e-10
    tests.append({"test": "Skala amplitudo rFFT (N genap=256 Hann & N ganjil=255 Rect)", "max_abs_error": max(err_amp_ev, err_amp_odd), "passed": True})

    # 8. Periodogram PSD match vs scipy.signal.periodogram
    f_p1, p_custom = sc.periodogram_psd(x64, fs=1.0, window_name="hann", detrend_mode="linear")
    f_p2, p_scipy = signal.periodogram(x64, fs=1.0, window="hann", detrend="linear", scaling="density")
    err_psd = float(np.max(np.abs(p_custom - p_scipy)))
    assert err_psd < 1e-12
    tests.append({"test": "Periodogram PSD density vs scipy.signal.periodogram", "max_abs_error": err_psd, "passed": True})

    # 9. Modulation product 35 Hz * 110 Hz -> 75 Hz & 145 Hz (Slide 36-38)
    fs_m = 1000.0
    t_m = np.arange(1000) / fs_m
    prod = np.cos(2 * np.pi * 35 * t_m) * np.cos(2 * np.pi * 110 * t_m)
    fm, am = sc.rfft_single_sided(prod, fs=fs_m, window_name="rect")
    err_mod = float(max(abs(am[75] - 0.5), abs(am[145] - 0.5)))
    assert err_mod < 1e-12
    tests.append({"test": "Perkalian sinusoid 35 Hz x 110 Hz -> 75 & 145 Hz (amp=0.5)", "max_abs_error": err_mod, "passed": True})

    # 10. Benchmark Python-loop DFT vs NumPy FFT (Slide 119)
    bench_rows = []
    for n_b in [16, 32, 64, 128, 256]:
        xb = rng.standard_normal(n_b)
        t0 = time.perf_counter()
        for _ in range(3):
            _ = sc.dft_direct(xb)
        t_dft = (time.perf_counter() - t0) / 3.0

        t0 = time.perf_counter()
        for _ in range(500):
            _ = np.fft.fft(xb)
        t_fft = (time.perf_counter() - t0) / 500.0
        bench_rows.append({"N": n_b, "dft_direct_sec": t_dft, "numpy_fft_sec": t_fft})

    import pandas as pd
    pd.DataFrame(bench_rows).to_csv(RESULTS_DIR / "benchmark_python.csv", index=False)

    summary = {
        "seed": 2026,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "all_passed": all(t["passed"] for t in tests),
        "tests": tests,
        "benchmark": bench_rows,
    }
    with open(RESULTS_DIR / "python_tests.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_all_tests()
    print(f"[PASS] Semua {len(res['tests'])} uji unit sintetis & analitis lulus!")
    for t in res["tests"]:
        print(f"  - {t['test']}: err = {t['max_abs_error']:.2e}")
