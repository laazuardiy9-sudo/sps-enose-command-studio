"""
verify_rust_output.py — Kontrak pengujian lintas bahasa Python vs Rust (Slide 153 & 159):
|y_R - y_P| <= atol + rtol * |y_P|
Mengecek apakah compiler Rust (`rustc`) tersedia; jika tersedia, menjalankan kompilasi,
unit tests, dan verifikasi numerik terhadap `sps_core.py`. Jika belum tersedia, mencatat
status secara jujur (Slide 152).
"""

from __future__ import annotations
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
sys.path.insert(0, str(CODE_DIR))

import sps_core as sc  # noqa: E402


def verify(atol: float = 1e-10, rtol: float = 1e-10) -> dict:
    rustc = shutil.which("rustc")
    sig_csv = DATA_DIR / "signal_for_rust.csv"
    if not sig_csv.exists():
        return {"status": "missing_input", "rustc_found": bool(rustc)}

    df_in = pd.read_csv(sig_csv)
    x = df_in.iloc[:, -1].to_numpy(dtype=np.float64)
    h21 = sc.moving_average_kernel(21)
    y_py_causal = sc.convolve_mode(x, h21, mode="causal")
    y_py_valid = sc.convolve_mode(x, h21, mode="valid")

    if not rustc:
        status = {
            "rustc_found": False,
            "status": "not_executed_no_compiler",
            "message": "Compiler Rust (rustc) tidak tersedia di lingkungan ini; sps.rs dan 10 unit test siap dikompilasi lokal.",
            "python_reference_samples": int(len(x)),
        }
        with open(RESULTS_DIR / "rust_verification.json", "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)
        return status

    test_bin = ROOT_DIR / ("sps_tests.exe" if sys.platform.startswith("win") else "sps_tests")
    cli_bin = ROOT_DIR / ("sps_rust.exe" if sys.platform.startswith("win") else "sps_rust")
    out_csv = RESULTS_DIR / "rust_verified_output.csv"

    subprocess.run([rustc, "--edition=2021", "--test", str(CODE_DIR / "sps.rs"), "-o", str(test_bin)], check=True)
    subprocess.run([str(test_bin)], check=True)
    subprocess.run([rustc, "--edition=2021", "-O", str(CODE_DIR / "sps.rs"), "-o", str(cli_bin)], check=True)
    subprocess.run([str(cli_bin), str(sig_csv), str(out_csv)], check=True)

    df_r = pd.read_csv(out_csv)
    y_r_causal = df_r["causal_ma21"].to_numpy(dtype=np.float64)
    err_causal = float(np.max(np.abs(y_r_causal - y_py_causal)))
    ok_causal = bool(np.allclose(y_r_causal, y_py_causal, rtol=rtol, atol=atol))

    valid_mask = df_r["valid_ma21_or_nan"].notna()
    y_r_valid = df_r.loc[valid_mask, "valid_ma21_or_nan"].to_numpy(dtype=np.float64)
    err_valid = float(np.max(np.abs(y_r_valid - y_py_valid)))
    ok_valid = bool(np.allclose(y_r_valid, y_py_valid, rtol=rtol, atol=atol))

    status = {
        "rustc_found": True,
        "status": "verified" if (ok_causal and ok_valid) else "mismatch",
        "max_error_causal_ma21": err_causal,
        "max_error_valid_ma21": err_valid,
        "atol": atol,
        "rtol": rtol,
    }
    with open(RESULTS_DIR / "rust_verification.json", "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    return status


if __name__ == "__main__":
    res = verify()
    print(json.dumps(res, indent=2))
