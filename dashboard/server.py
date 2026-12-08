"""
dashboard/server.py — Backend Studio Interaktif E-Nose SPS (Zero External Web Dependencies)
Menyediakan API analitik lengkap untuk seluruh 8 dataset dalam `Datasets.zip`:
  - /api/catalog     : Katalog semua 8 dataset, hierarki Tahun/Bulan/Hari/Jam, & 12 Case Presets.
  - /api/explore     : Pipeline DSP dinamis (Baseline, Detrend, 7 Filter Engines, Spectral FFT/PSD/Welch,
                       STFT Spectrogram, Multi-Channel Overlay, & Tabel Data terpaginasi).
  - /api/calendar    : Agregasi temporal Per Tahun -> Per Bulan -> Per Hari -> Per Jam.
  - /api/summary     : Audit arsip, uji unit Python & status kontrak Rust, lintas-lembar D2, & D1 35 kondisi.
  - /api/export_csv  : Unduh data hasil olahan / slice saat ini sebagai CSV.
  - /api/export_rust : Hasilkan kode konstanta Rust `i16` LUT siap pakai untuk ESP32-S3.

Pemakaian:
    python dashboard/server.py
"""

from __future__ import annotations
import io
import json
import os
import sys
import threading
import time
import urllib.parse
import webbrowser
import zipfile
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import signal

SERVER_BOOT_TS = time.time()
REQUEST_LOCK = threading.Lock()
REQUEST_COUNT = 0
LAST_ENDPOINT = "/"

DASH_DIR = Path(__file__).resolve().parent
ROOT_DIR = DASH_DIR.parent
CODE_DIR = ROOT_DIR / "code"
RESULTS_DIR = ROOT_DIR / "results"
ARCHIVE_PATH = ROOT_DIR.parent / "Datasets.zip"
sys.path.insert(0, str(CODE_DIR))

import sps_core as sc  # noqa: E402


def win_safe(p: Path) -> str:
    s = str(p.resolve())
    if sys.platform.startswith("win") and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


CHEM_NAMES = {
    "anqi": "Ammonia (anqi)",
    "ben": "Benzene (ben)",
    "bingtong": "Acetone (bingtong)",
    "jiaben": "Toluene (jiaben)",
    "jiaquan": "Formaldehyde (jiaquan)",
    "silvyixi": "Tetrachloroethylene (silvyixi)",
    "siqingfunan": "Tetrahydrofuran (siqingfunan)",
    "yibingcun": "Isopropanol (yibingcun)",
    "yichun": "Ethanol (yichun)",
    "yiquan": "Acetaldehyde (yiquan)",
    "yisuan": "Acetic acid (yisuan)",
    "yisuanyizhi": "Ethyl acetate (yisuanyizhi)",
    "zhengdingan": "n-Butylamine (zhengdingan)",
    "zhengjiwan": "n-Hexane (zhengjiwan)",
}


# ==============================================================================
# IN-MEMORY DATA LOADERS & METADATA INDEXING (CEPAT & NON-DESTRUKTIF)
# ==============================================================================
@lru_cache(maxsize=1)
def get_zip_names() -> list[str]:
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        return [n for n in zf.namelist() if "__MACOSX" not in n and not n.endswith("/") and "/._" not in n]


@lru_cache(maxsize=1)
def get_d1_df() -> pd.DataFrame:
    entry = [n for n in get_zip_names() if "Private Dataset mix NH3H2.csv" in n][0]
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        with zf.open(entry) as f:
            return pd.read_csv(f)


@lru_cache(maxsize=1)
def get_d2_sheets() -> dict[str, pd.DataFrame]:
    entry = [n for n in get_zip_names() if "e-nose_dataset_12_beef_cuts.xlsx" in n][0]
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        with zf.open(entry) as f:
            xl = pd.ExcelFile(io.BytesIO(f.read()))
            return {sh: xl.parse(sh) for sh in xl.sheet_names}


@lru_cache(maxsize=64)
def get_d3_csv(filename: str) -> pd.DataFrame:
    matches = [n for n in get_zip_names() if "MOS-Based Gas" in n and n.endswith("/" + filename)]
    if not matches:
        raise FileNotFoundError(filename)
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        with zf.open(matches[0]) as f:
            df = pd.read_csv(f)
    sp = df["value"].astype(str).str.split(":", n=1, expand=True)
    df["sample_id"] = sp[0]
    df["val_str"] = sp[1]
    df["ts"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return df


@lru_cache(maxsize=1)
def get_d3_calendar_index() -> list[dict]:
    files = sorted([n for n in get_zip_names() if "MOS-Based Gas" in n and n.endswith(".csv")])
    rows = []
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        for entry in files:
            parts = entry.split("/")
            commodity, fname = parts[-2], parts[-1]
            sensor = fname.split("-")[0]
            with zf.open(entry) as f:
                df = pd.read_csv(f)
            ts = pd.to_datetime(df["created_at"], utc=True, errors="coerce").dropna()
            sp = df["value"].astype(str).str.split(":", n=1, expand=True)
            lbl_col = "label" if "label" in df.columns else ("level" if "level" in df.columns else None)
            lbls = sorted(df[lbl_col].dropna().astype(str).unique().tolist()) if lbl_col else []
            rows.append({
                "commodity": commodity,
                "filename": fname,
                "sensor": sensor,
                "rows": int(len(df)),
                "years": sorted(ts.dt.strftime("%Y").unique().tolist()),
                "months": sorted(ts.dt.strftime("%Y-%m").unique().tolist()),
                "days": sorted(ts.dt.strftime("%Y-%m-%d").unique().tolist()),
                "hours": sorted(ts.dt.strftime("%H").unique().tolist()),
                "objects": list(dict.fromkeys(sp[0].tolist())),
                "labels": lbls,
            })
    return rows


@lru_cache(maxsize=1)
def get_cal_index() -> list[dict]:
    files = sorted([n for n in get_zip_names() if "Calibration" in n and n.endswith(".txt") and "readme" not in n.lower()])
    items = []
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        for entry in files:
            stem = Path(entry).stem
            parts = stem.split("-")
            date_raw = parts[0] if len(parts) >= 3 and len(parts[0]) == 8 and parts[0].isdigit() else "00000000"
            chem = parts[1] if len(parts) >= 3 else "unknown"
            conc = parts[2] if len(parts) >= 3 else ""
            batch = "Batch 1 (Des21/Jan22)" if "jiaozhun/" in entry else "Batch 2 (Apr/Mei22)"
            year = date_raw[:4]
            month = f"{date_raw[:4]}-{date_raw[4:6]}"
            day = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:8]}"
            hour_str = "00"
            time_hm = ""
            try:
                with zf.open(entry) as f_head:
                    first_toks = f_head.readline().decode("utf-8", errors="ignore").strip().split()
                    if len(first_toks) >= 4 and ":" in first_toks[3]:
                        t_parts = first_toks[3].split(":")
                        hour_str = t_parts[0].zfill(2)
                        time_hm = f"{hour_str}:{t_parts[1].zfill(2)}"
            except Exception:
                pass
            items.append({
                "entry": entry,
                "filename": Path(entry).name,
                "stem": stem,
                "batch": batch,
                "year": year,
                "month": month,
                "day": day,
                "hour": hour_str,
                "time_hm": time_hm,
                "chemical": chem,
                "chem_label": CHEM_NAMES.get(chem, chem),
                "conc": conc,
            })
    return items


@lru_cache(maxsize=64)
def load_cal_file(filename: str) -> pd.DataFrame:
    matches = [it for it in get_cal_index() if it["filename"] == filename]
    if not matches:
        matches = get_cal_index()[:1]
    entry = matches[0]["entry"]
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        with zf.open(entry) as f:
            df = pd.read_csv(f, sep=r"\s+", header=None)
    # Kolom: 0=idx, 1=id, 2=YYYY/M/D, 3=HH:MM:SS, 4=code, 5..11=env(7), 12..50=G01..G39(39), 51..55=extra
    cols = ["seq_id", "rec_id", "date_str", "time_str", "tag"]
    cols += [f"Env{i}" for i in range(1, 8)]
    cols += [f"G{i:02d}" for i in range(1, 40)]
    while len(cols) < df.shape[1]:
        cols.append(f"Meta{len(cols)}")
    df.columns = cols[: df.shape[1]]
    df["dt_parsed"] = pd.to_datetime(df["date_str"].astype(str) + " " + df["time_str"].astype(str), errors="coerce")
    return df


@lru_cache(maxsize=1)
def get_pork_index() -> list[dict]:
    files = sorted([n for n in get_zip_names() if "Data_Pork_Adulteration/" in n and n.endswith(".csv")])
    return [{"filename": Path(n).name, "entry": n, "cls": Path(n).stem.split("_")[0]} for n in files]


@lru_cache(maxsize=64)
def load_pork_file(filename: str) -> pd.DataFrame:
    matches = [p for p in get_pork_index() if p["filename"] == filename]
    entry = matches[0]["entry"] if matches else get_pork_index()[0]["entry"]
    cols = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138", "Temp_C", "RH_pct"]
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        with zf.open(entry) as f:
            return pd.read_csv(f, header=None, names=cols)


@lru_cache(maxsize=1)
def get_explosives_data() -> tuple[np.ndarray, list[str]]:
    h5_p = ROOT_DIR.parent / "Datasets" / "Datasets" / "Mixed explosives dataset" / "mixed_explosives_dataset" / "sensors_data_augmented.h5"
    lbl_p = ROOT_DIR.parent / "Datasets" / "Datasets" / "Mixed explosives dataset" / "mixed_explosives_dataset" / "binary_labels_augmented.txt"
    with h5py.File(win_safe(h5_p), "r") as hf:
        arr = np.array(hf["dataset_1"])
    lbls = [l.strip() for l in Path(win_safe(lbl_p)).read_text(encoding="utf-8").splitlines() if l.strip()]
    return arr, lbls


@lru_cache(maxsize=1)
def get_polymer_df() -> pd.DataFrame:
    entry = [n for n in get_zip_names() if "Multi-Task Spiking" in n and n.endswith(".xlsx")][0]
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        with zf.open(entry) as f:
            raw = pd.read_excel(io.BytesIO(f.read()))
    num = raw.iloc[1:].apply(pd.to_numeric, errors="coerce").dropna(how="all").reset_index(drop=True)
    num = num.ffill().bfill() / 1000.0  # kOhm
    num.columns = [f"IDA{i // 7 + 1}_S{i % 7 + 1}" for i in range(num.shape[1])]
    return num


@lru_cache(maxsize=1)
def get_staircase_data() -> tuple[np.ndarray, np.ndarray]:
    ob_d = [n for n in get_zip_names() if "Staircase" in n and n.endswith("data.xlsx")][0]
    ob_l = [n for n in get_zip_names() if "Staircase" in n and n.endswith("label.xlsx")][0]
    with zipfile.ZipFile(win_safe(ARCHIVE_PATH), "r") as zf:
        with zf.open(ob_d) as f:
            df_d = pd.read_excel(io.BytesIO(f.read()), header=None).to_numpy(dtype=np.float64)
        with zf.open(ob_l) as f:
            df_l = pd.read_excel(io.BytesIO(f.read()), header=None).to_numpy(dtype=np.int64).ravel()
    return df_d, df_l


@lru_cache(maxsize=1)
def get_static_summary() -> dict:
    metrics = json.loads((RESULTS_DIR / "analysis_metrics.json").read_text(encoding="utf-8"))
    tests = json.loads((RESULTS_DIR / "python_tests.json").read_text(encoding="utf-8"))
    rust_status = json.loads((RESULTS_DIR / "rust_verification.json").read_text(encoding="utf-8")) if (RESULTS_DIR / "rust_verification.json").exists() else {}
    d1_groups = pd.read_csv(RESULTS_DIR / "nh3h2_group_counts.csv").to_dict(orient="records")
    d1_all350 = pd.read_csv(RESULTS_DIR / "nh3h2_all_groups_filter.csv")
    d1_feat_summary = (
        d1_all350.groupby("feature", sort=False)["roughness_ratio"]
        .agg(["min", "median", "max"])
        .reset_index()
        .to_dict(orient="records")
    )
    d2_time = pd.read_csv(RESULTS_DIR / "beef_time_audit.csv").to_dict(orient="records")
    d2_cross = pd.read_csv(RESULTS_DIR / "beef_cross_cut_filter.csv").to_dict(orient="records")
    d3_audit = pd.read_csv(RESULTS_DIR / "fruit_all40_audit.csv").to_dict(orient="records")
    other5 = pd.read_csv(RESULTS_DIR / "other5_audit.csv").to_dict(orient="records")
    return {
        "metrics": metrics,
        "tests": tests,
        "rust_status": rust_status,
        "d1_groups": d1_groups,
        "d1_feat_summary": d1_feat_summary,
        "d2_time": d2_time,
        "d2_cross": d2_cross,
        "d3_audit": d3_audit,
        "other5": other5,
    }


def get_catalog() -> dict:
    s = get_static_summary()
    cal = get_cal_index()
    d3 = get_d3_calendar_index()
    pork = get_pork_index()
    _, exp_lbls = get_explosives_data()
    _, ob_lbls = get_staircase_data()

    presets = [
        {
            "id": "d1_corr",
            "title": "1. D1 NH3-H2 (75,75): Korelasi F8 vs F9 & Z-Score",
            "desc": "Analisis multikanal & trade-off MA M=21 tanpa mengarang satuan Hz.",
            "params": {"dataset": "nh3h2", "record_key": "11", "ch_a": "feature 8", "ch_b": "feature 9", "filter": "ma", "M": 21, "baseline": "zscore", "spec_method": "periodogram"},
        },
        {
            "id": "d1_leak",
            "title": "2. D1 Kontra-Contoh Kebocoran Batas & Anomali (180,2)",
            "desc": "Memperlihatkan pasangan (180,2) serta efek salah menyambung filter antar-kondisi.",
            "params": {"dataset": "nh3h2", "record_key": "16", "ch_a": "feature 8", "ch_b": "feature 9", "filter": "ma", "M": 21, "baseline": "none", "include_leak": 1},
        },
        {
            "id": "d2_inside",
            "title": "3. D2 Beef 1.Inside-Outside: PSD & Band Power -24.73 dB",
            "desc": "Periode cuplik Ts=1 menit, Nyquist 0.5 cycles/min, valid interior M=21.",
            "params": {"dataset": "beef", "record_key": "1.Inside-Outside", "ch_a": "MQ135", "ch_b": "MQ136", "filter": "ma", "M": 21, "baseline": "none", "causal": 2, "band_low": 0.1, "band_high": 0.5},
        },
        {
            "id": "d2_tenderloin",
            "title": "4. D2 Beef Tenderloin Hari 1 vs Hari 2 (37 Jam Pembusukan)",
            "desc": "Membandingkan penghalusan Savitzky-Golay terhadap fase kualitas 1..4.",
            "params": {"dataset": "beef", "record_key": "4.Tenderloin", "ch_a": "MQ135", "ch_b": "MQ3", "filter": "savgol", "M": 31, "baseline": "rel", "n_base": 30},
        },
        {
            "id": "d3_apple_gas",
            "title": "5. D3 Fruit Apple MQ135: Audit Timestamp Irregular",
            "desc": "Menunjukkan selisih dt tidak seragam (median 68s, maks 70.7 jam) & seluruh sesi apple1.",
            "params": {"dataset": "fruit", "record_key": "mq135-gas-apple.csv", "object_id": "apple1", "session": "all", "filter": "none"},
        },
        {
            "id": "d3_apple_nir",
            "title": "6. D3 Fruit AS7263 NIR: 6 Komponen Optik (Bukan Waktu)",
            "desc": "Menampilkan 6 kanal optik channel_1..6 tanpa FFT temporal.",
            "params": {"dataset": "fruit", "record_key": "as7263-nir-apple.csv", "object_id": "apple1", "filter": "none"},
        },
        {
            "id": "cal_spike",
            "title": "7. Calibration (Apr 2022): Dropout Impulsif & Filter Median",
            "desc": "Rekaman 2022-04-19 siqingfunan-100ppm-1 dengan spike impulsif pada kanal G31.",
            "params": {"dataset": "calibration", "year": "2022", "month": "2022-04", "day": "2022-04-19", "record_key": "20220419-siqingfunan-100ppm-1.txt", "ch_a": "G31", "ch_b": "G01", "filter": "median", "M": 7},
        },
        {
            "id": "cal_batch1",
            "title": "8. Calibration (Des 2021): Ammonia 100ppm Batch 1",
            "desc": "Pengukuran Desember 2021 untuk membandingkan pola drift antar-tahun/bulan.",
            "params": {"dataset": "calibration", "year": "2021", "month": "2021-12", "day": "2021-12-10", "record_key": "20211210-anqi-100ppm-1.txt", "ch_a": "G01", "ch_b": "G06", "filter": "hampel", "M": 9},
        },
        {
            "id": "exp_phase",
            "title": "9. Explosives MOX4: Fasa Filter Kausal vs Zero-Phase",
            "desc": "Filter Butterworth kausal menggeser puncak ~9s; filtfilt mempertahankan waktu puncak.",
            "params": {"dataset": "explosives", "record_key": "3", "ch_a": "MOX4", "ch_b": "MOX1", "filter": "butter", "order": 4, "cutoff": 0.06, "causal": 2},
        },
        {
            "id": "poly_stft",
            "title": "10. Polymer Array (31.7 Jam): 47 Siklus & STFT",
            "desc": "Spektrogram waktu-frekuensi menampilkan pita 1.5 siklus/jam (periode 40 menit).",
            "params": {"dataset": "polymer", "ch_a": "IDA1_S1", "ch_b": "IDA1_S2", "filter": "savgol", "M": 9, "include_stft": 1},
        },
        {
            "id": "pork_mq",
            "title": "11. Pork Quality Arduino MQ135 vs MQ2 (Ts=2s)",
            "desc": "Kuantisasi ADC Arduino pada 8 sensor gas & keharusan tidak menjumlahkan Temp_C/RH_pct.",
            "params": {"dataset": "pork", "record_key": "", "ch_a": "MQ135", "ch_b": "MQ2", "filter": "savgol", "M": 15, "baseline": "diff"},
        },
        {
            "id": "staircase_v",
            "title": "12. Staircase Thermal OB: Profil 15 Tegangan (2.4V–5.2V)",
            "desc": "Kurva non-temporal berbasis sumbu tegangan pemanas (cycles/Volt, bukan Hz).",
            "params": {"dataset": "staircase_ob", "record_key": "0", "ch_a": "MOS_01", "ch_b": "MOS_02", "filter": "none", "baseline": "none"},
        },
    ]

    return {
        "presets": presets,
        "datasets": {
            "nh3h2": {
                "name": "D1: NH3-H2 Mixture (52.535 baris)",
                "has_calendar": False,
                "time_mode": "index_blocks",
                "time_note": "Tanpa tanggal/Ts di CSV asli (Slide 156) -> pilih Rezim Gas & Sub-Blok Indeks Sampel.",
                "labels": ["Rezim Campuran Gas", "Tingkat Total ppm", "Kuartil Baris (N=1501)", "Sub-Blok 300 Sampel"],
                "years": [
                    {"v": "all", "t": "Semua 35 Grup"},
                    {"v": "pure_nh3", "t": "NH3 Murni (H2=0)"},
                    {"v": "pure_h2", "t": "H2 Murni (NH3=0)"},
                    {"v": "bal", "t": "Seimbang 1:1"},
                    {"v": "anom", "t": "Anomali (180, 2)"},
                ],
                "months": [
                    {"v": "all", "t": "Semua ppm (75–350)"},
                    {"v": "low", "t": "Rendah (<= 75 ppm)"},
                    {"v": "mid", "t": "Menengah (150–200)"},
                    {"v": "high", "t": "Tinggi (300–350)"},
                ],
                "days": [
                    {"v": "all", "t": "Full 1.501 Sampel"},
                    {"v": "q1", "t": "Kuartil 1 (0–375)"},
                    {"v": "q2", "t": "Kuartil 2 (375–750)"},
                    {"v": "q3", "t": "Kuartil 3 (750–1125)"},
                    {"v": "q4", "t": "Kuartil 4 (1125–1501)"},
                ],
                "hours": [
                    {"v": "all", "t": "Semua Blok (0–1501)"},
                    {"v": "b0", "t": "Blok 1 (0–300)"},
                    {"v": "b1", "t": "Blok 2 (300–600)"},
                    {"v": "b2", "t": "Blok 3 (600–900)"},
                    {"v": "b3", "t": "Blok 4 (900–1200)"},
                    {"v": "b4", "t": "Blok 5 (1200–1501)"},
                ],
                "records": [{"key": str(g["Label"]), "label": f"#{g['Label']} (NH3={g['Gas A']}, H2={g['Gas B']})", "ga": g["Gas A"], "gb": g["Gas B"]} for g in s["d1_groups"]],
                "channels": [f"feature {i}" for i in range(1, 11)],
            },
            "beef": {
                "name": "D2: Beef Cuts Spoilage (12 lembar x 2.220 mnt)",
                "has_calendar": False,
                "has_elapsed_days": True,
                "time_mode": "duration_hours",
                "time_note": "Durasi kontinu 2.220 menit (37 Jam, Ts=1 mnt) -> filter Fase, Shift 6-Jam, Hari 1/2, & Jam 00–36.",
                "labels": ["Fase Pembusukan", "Shift 6-Jam", "Hari Eksperimen", "Jam Spesifik (00–36)"],
                "years": [
                    {"v": "all", "t": "Full 37 Jam (2220 mnt)"},
                    {"v": "f1", "t": "Awal Segar (0–12 Jam)"},
                    {"v": "f2", "t": "Transisi (12–24 Jam)"},
                    {"v": "f3", "t": "Lanjut/Busuk (24–37 Jam)"},
                ],
                "months": [
                    {"v": "all", "t": "Semua Shift (0–37j)"},
                    {"v": "s0", "t": "Shift 1 (Jam 00–05)"},
                    {"v": "s1", "t": "Shift 2 (Jam 06–11)"},
                    {"v": "s2", "t": "Shift 3 (Jam 12–17)"},
                    {"v": "s3", "t": "Shift 4 (Jam 18–23)"},
                    {"v": "s4", "t": "Shift 5 (Jam 24–29)"},
                    {"v": "s5", "t": "Shift 6 (Jam 30–36)"},
                ],
                "days": [
                    {"v": "all", "t": "Semua Hari (Hari 1 & 2)"},
                    {"v": "Day 1 (0-24h)", "t": "Hari 1 (Jam 00–23 / 1440m)"},
                    {"v": "Day 2 (24-37h)", "t": "Hari 2 (Jam 24–36 / 780m)"},
                ],
                "hours": [{"v": "all", "t": "Semua 37 Jam (00..36)"}] + [{"v": str(h), "t": f"Jam {h:02d} (Mnt {h*60+1}–{min(2220,(h+1)*60)})"} for h in range(37)],
                "records": [{"key": sh, "label": sh} for sh in get_d2_sheets().keys()],
                "channels": ["MQ135", "MQ136", "MQ137", "MQ138", "MQ2", "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9", "TVC"],
            },
            "fruit": {
                "name": "D3: Fruits & Veg Quality (40 CSV, 2025)",
                "has_calendar": True,
                "time_mode": "calendar",
                "time_note": "Kalender UTC Real (Agustus–November 2025, 55 Tanggal, Jam 03:00–19:00 UTC)!",
                "labels": ["Tahun Kalender", "Bulan (2025)", "Tanggal / Hari (UTC)", "Jam Akuisisi (UTC)"],
                "records": [{"key": r["filename"], "label": f"{r['commodity']} - {r['filename']}", "commodity": r["commodity"], "sensor": r["sensor"], "years": r["years"], "months": r["months"], "days": r["days"], "hours": r["hours"], "objects": r["objects"]} for r in d3],
                "years": sorted({y for r in d3 for y in r["years"]}),
                "months": sorted({m for r in d3 for m in r["months"]}),
                "days": sorted({d for r in d3 for d in r["days"]}),
                "hours": sorted({h for r in d3 for h in r["hours"]}),
            },
            "calibration": {
                "name": "4. Calibration Chemicals (419 TXT, 2021-2022)",
                "has_calendar": True,
                "time_mode": "calendar",
                "time_note": "Kalender Real 1 Hz (Des 2021 – Mei 2022, 24 Tanggal, Jam 09:00–20:00) + Mode Tren Multi-Hari!",
                "labels": ["Tahun (2021–2022)", "Bulan Akuisisi", "Tanggal / Hari", "Jam Akuisisi (09–20)"],
                "years": sorted({it["year"] for it in cal if it["year"] != "0000"}),
                "months": sorted({it["month"] for it in cal if it["year"] != "0000"}),
                "days": sorted({it["day"] for it in cal if it["year"] != "0000"}),
                "hours": sorted({it["hour"] for it in cal if it["year"] != "0000" and it["hour"] != "00"}),
                "chemicals": sorted({it["chemical"] for it in cal}),
                "records": [
                    {"key": "__ALL_TIMELINE__", "label": "📊 TREN LINTAS-WAKTU (Gabungkan Semua File Terfilter per Tanggal/Jam)", "year": "all", "month": "all", "day": "all", "hour": "all", "chemical": "all", "batch": "Multi-File"}
                ] + [
                    {"key": it["filename"], "label": f"{it['day']} {it['time_hm']} | {it['chem_label']} {it['conc']} ({it['filename']})", "year": it["year"], "month": it["month"], "day": it["day"], "hour": it["hour"], "chemical": it["chemical"], "batch": it["batch"]}
                    for it in cal
                ],
                "channels": [f"G{i:02d}" for i in range(1, 40)] + [f"Env{i}" for i in range(1, 8)],
            },
            "pork": {
                "name": "5. Pork Adulteration (420 CSV, Ts=2s)",
                "has_calendar": False,
                "time_mode": "transient_sec",
                "time_note": "Rekaman transien 120 detik (Ts=2s, tanpa tanggal) -> pilih Kelas, Menit, Fase, & Jendela 20s.",
                "labels": ["Kelas Campuran", "Menit Rekaman", "Fase Transien Gas", "Jendela Waktu (20 dtk)"],
                "years": [{"v": "all", "t": "Semua Kelas"}] + [{"v": c, "t": f"Kelas {c}"} for c in sorted({p["cls"] for p in pork})],
                "months": [
                    {"v": "all", "t": "Full 2 Menit (0–120s)"},
                    {"v": "m1", "t": "Menit 1 (0–60 dtk)"},
                    {"v": "m2", "t": "Menit 2 (60–120 dtk)"},
                ],
                "days": [
                    {"v": "all", "t": "Semua Fase (0–120s)"},
                    {"v": "p1", "t": "Injeksi Awal (0–40 dtk)"},
                    {"v": "p2", "t": "Transisi (40–80 dtk)"},
                    {"v": "p3", "t": "Steady-State (80–120 dtk)"},
                ],
                "hours": [
                    {"v": "all", "t": "Semua Jendela (0–120s)"},
                    {"v": "w0", "t": "0 – 20 detik"},
                    {"v": "w1", "t": "20 – 40 detik"},
                    {"v": "w2", "t": "40 – 60 detik"},
                    {"v": "w3", "t": "60 – 80 detik"},
                    {"v": "w4", "t": "80 – 100 detik"},
                    {"v": "w5", "t": "100 – 120 detik"},
                ],
                "records": [{"key": p["filename"], "label": f"{p['cls']} - {p['filename']}", "cls": p["cls"]} for p in pork],
                "channels": ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138", "Temp_C", "RH_pct"],
            },
            "explosives": {
                "name": "6. Mixed Explosives (420 HDF5, Ts=1s)",
                "has_calendar": False,
                "time_mode": "transient_sec",
                "time_note": "Rekaman transien MOX 300 detik (5 menit, Ts=1s) -> pilih Kelas, Paruh, Menit 1–5, & Jendela 30s.",
                "labels": ["Label Sampel", "Paruh Rekaman", "Menit ke- (1–5)", "Jendela Waktu (30 dtk)"],
                "years": [{"v": "all", "t": "Semua 420 Sampel"}] + [{"v": c, "t": c} for c in sorted(set(exp_lbls))],
                "months": [
                    {"v": "all", "t": "Full 300 Detik"},
                    {"v": "h1", "t": "Paruh Awal (0–150 dtk)"},
                    {"v": "h2", "t": "Paruh Akhir (150–300 dtk)"},
                ],
                "days": [
                    {"v": "all", "t": "Semua 5 Menit"},
                    {"v": "m0", "t": "Menit 1 (0–60 dtk)"},
                    {"v": "m1", "t": "Menit 2 (60–120 dtk)"},
                    {"v": "m2", "t": "Menit 3 (120–180 dtk)"},
                    {"v": "m3", "t": "Menit 4 (180–240 dtk)"},
                    {"v": "m4", "t": "Menit 5 (240–300 dtk)"},
                ],
                "hours": [{"v": "all", "t": "Semua Jendela (0–300s)"}] + [{"v": f"w{i}", "t": f"{i*30} – {(i+1)*30} detik"} for i in range(10)],
                "records": [{"key": str(i), "label": f"Sample #{i:03d} ({exp_lbls[i]})", "cls": exp_lbls[i]} for i in range(len(exp_lbls))],
                "channels": ["MOX1", "MOX2", "MOX3", "MOX4", "MOX5", "MOX6", "Temp"],
            },
            "polymer": {
                "name": "7. Polymer Vapour Array (56 ch, 31.7 jam)",
                "has_calendar": False,
                "has_elapsed_days": True,
                "time_mode": "duration_hours",
                "time_note": "Durasi kontinu 31.7 jam (47 siklus uap, Ts=30s) -> filter Kuarter, Siklus, Hari 1/2, & Jam 00–31.",
                "labels": ["Kuarter Durasi", "Kelompok Siklus Uap", "Hari Eksperimen", "Jam Spesifik (00–31)"],
                "years": [
                    {"v": "all", "t": "Full 31.7 Jam"},
                    {"v": "q1", "t": "Kuarter 1 (0–8 Jam)"},
                    {"v": "q2", "t": "Kuarter 2 (8–16 Jam)"},
                    {"v": "q3", "t": "Kuarter 3 (16–24 Jam)"},
                    {"v": "q4", "t": "Kuarter 4 (24–31.7 Jam)"},
                ],
                "months": [
                    {"v": "all", "t": "Semua 47 Siklus"},
                    {"v": "c1", "t": "Siklus 1–12 (0–8j)"},
                    {"v": "c2", "t": "Siklus 13–24 (8–16j)"},
                    {"v": "c3", "t": "Siklus 25–36 (16–24j)"},
                    {"v": "c4", "t": "Siklus 37–47 (24–31.7j)"},
                ],
                "days": [
                    {"v": "all", "t": "Semua Hari (Hari 1 & 2)"},
                    {"v": "Day 1 (0-24h)", "t": "Hari 1 (0–24 Jam)"},
                    {"v": "Day 2 (24-31.7h)", "t": "Hari 2 (24–31.7 Jam)"},
                ],
                "hours": [{"v": "all", "t": "Semua 32 Jam (00..31)"}] + [{"v": str(h), "t": f"Jam {h:02d} ({h}:00–{h+1}:00)"} for h in range(32)],
                "records": [{"key": "full_31h", "label": "Full 31.7h (47 Exposure Cycles)"}],
                "channels": list(get_polymer_df().columns),
            },
            "staircase_ob": {
                "name": "8. Staircase Thermal OB (99 x 30 MOS x 15 V)",
                "has_calendar": False,
                "time_mode": "voltage_steps",
                "time_note": "Profil 15 Tegangan Pemanas (2.4V–5.2V, bukan waktu) -> filter Kelas Odor & Zona Termal.",
                "labels": ["Kelas Odor", "Zona Suhu Pemanas", "Paruh Tangga V", "Fokus Tegangan"],
                "years": [{"v": "all", "t": "Semua Kelas Odor"}] + [{"v": f"o{int(u)}", "t": f"Odor Kelas {int(u)}"} for u in sorted(np.unique(ob_lbls))],
                "months": [
                    {"v": "all", "t": "Full 2.4V – 5.2V"},
                    {"v": "vlow", "t": "Suhu Rendah (2.4–3.2V)"},
                    {"v": "vmid", "t": "Suhu Sedang (3.4–4.2V)"},
                    {"v": "vhigh", "t": "Suhu Tinggi (4.4–5.2V)"},
                ],
                "days": [
                    {"v": "all", "t": "Semua 15 Langkah"},
                    {"v": "s1", "t": "Tangga Awal (2.4–3.8V)"},
                    {"v": "s2", "t": "Tangga Akhir (3.8–5.2V)"},
                ],
                "hours": [
                    {"v": "all", "t": "Full 15 Titik Tegangan"},
                    {"v": "pk", "t": "Zona Aktif Puncak (3.0–4.6V)"},
                ],
                "records": [{"key": str(i), "label": f"Sampel #{i:02d} (Odor {int(ob_lbls[i])})", "odor": f"o{int(ob_lbls[i])}"} for i in range(len(ob_lbls))],
                "channels": [f"MOS_{i:02d}" for i in range(1, 31)],
            },
        },
    }


# ==============================================================================
# UNIFIED EXPLORER & DSP PIPELINE API (/api/explore)
# ==============================================================================
def _aggregate_series(x_vals: np.ndarray, ts_series: pd.Series | None, mat: np.ndarray, cols: list[str], agg_mode: str, fs_orig: float) -> tuple[np.ndarray, list[str], np.ndarray, float, str]:
    """Agregasi temporal (raw / minute / hour / day) sesuai permintaan pengguna."""
    mode = agg_mode.lower()
    if mode == "raw" or mat.shape[0] < 10:
        x_lbls = [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in ts_series] if ts_series is not None else [str(round(float(v), 4)) for v in x_vals]
        return x_vals, x_lbls, mat, fs_orig, mode

    df_tmp = pd.DataFrame(mat, columns=cols)
    if ts_series is not None:
        df_tmp["__ts"] = ts_series.values
        if mode == "minute":
            grp_key = df_tmp["__ts"].dt.strftime("%Y-%m-%d %H:%M")
            new_fs = 1.0 / 60.0
        elif mode == "hour":
            grp_key = df_tmp["__ts"].dt.strftime("%Y-%m-%d %H:00")
            new_fs = 1.0 / 3600.0
        else:  # day
            grp_key = df_tmp["__ts"].dt.strftime("%Y-%m-%d")
            new_fs = 1.0 / 86400.0
        agg = df_tmp.groupby(grp_key, sort=True)[cols].mean()
        new_x = np.arange(len(agg), dtype=np.float64)
        return new_x, list(agg.index), agg.to_numpy(dtype=np.float64), new_fs, mode
    else:
        # Elapsed seconds / minutes -> kelompokkan per menit atau jam
        if mode == "hour" and fs_orig > 0:
            step_n = max(1, int(round(3600.0 * fs_orig))) if fs_orig < 1.0 else max(1, int(round(3600.0 * fs_orig)))
            # Untuk D2 fs_orig = 1/60 Hz -> 60 sampel = 1 jam; Polymer Ts=30s -> 120 sampel = 1 jam
            samples_per_hour = max(2, int(round(3600.0 * fs_orig))) if fs_orig <= 0.1 else max(2, int(round(60.0 * fs_orig)))
            grp_id = np.arange(len(df_tmp)) // samples_per_hour
            agg = df_tmp.groupby(grp_id)[cols].mean()
            new_x = np.arange(len(agg), dtype=np.float64)
            return new_x, [f"Jam {i}" for i in range(len(agg))], agg.to_numpy(dtype=np.float64), 1.0 / 3600.0, "hour"
        elif mode == "day":
            samples_per_day = max(2, int(round(86400.0 * fs_orig))) if fs_orig <= 0.1 else max(2, len(df_tmp) // 2)
            grp_id = np.arange(len(df_tmp)) // samples_per_day
            agg = df_tmp.groupby(grp_id)[cols].mean()
            new_x = np.arange(len(agg), dtype=np.float64)
            return new_x, [f"Hari {i+1}" for i in range(len(agg))], agg.to_numpy(dtype=np.float64), 1.0 / 86400.0, "day"
        return x_vals, [str(round(float(v), 4)) for v in x_vals], mat, fs_orig, "raw"


def handle_explore(qs: dict[str, list[str]]) -> dict:
    def p_str(k: str, d: str) -> str:
        return qs.get(k, [d])[0]

    def p_int(k: str, d: int) -> int:
        try:
            return int(qs.get(k, [str(d)])[0])
        except Exception:
            return d

    def p_float(k: str, d: float) -> float:
        try:
            return float(qs.get(k, [str(d)])[0])
        except Exception:
            return d

    dataset = p_str("dataset", "nh3h2")
    record_key = p_str("record_key", "")
    year_f = p_str("year", "all")
    month_f = p_str("month", "all")
    day_f = p_str("day", "all")
    hour_f = p_str("hour", "all")
    chem_f = p_str("chemical", "all")
    obj_id = p_str("object_id", "")
    session_f = p_str("session", "all")
    quality_f = p_str("quality_label", "all")
    time_agg = p_str("time_agg", "raw")
    start_idx = p_int("start_idx", 0)
    end_idx = p_int("end_idx", -1)

    ch_a = p_str("ch_a", "")
    ch_b = p_str("ch_b", "")
    baseline = p_str("baseline", "none")
    n_base = p_int("n_base", 10)
    detrend = p_str("detrend", "none")
    filt_eng = p_str("filter", "ma")
    m_win = p_int("M", 21)
    order = p_int("order", 4)
    cutoff = p_float("cutoff", 0.16)
    n_sigma = p_float("n_sigma", 3.0)
    causal_mode = p_int("causal", 0)  # 0=centered/zero-phase, 1=causal, 2=both
    filt_b_eng = p_str("filter_b", "off")
    m_win_b = p_int("M_b", 21)
    spec_method = p_str("spec_method", "periodogram")
    window_name = p_str("window", "hann")
    band_low = p_float("band_low", 0.1)
    band_high = p_float("band_high", 0.5)
    include_stft = p_int("include_stft", 0) == 1
    include_leak = p_int("include_leak", 0) == 1
    page = max(1, p_int("page", 1))
    page_size = max(10, min(100, p_int("page_size", 25)))

    # ------------------------------------------------------------------
    # LOAD DATASET SESUAI PILIHAN & FILTER KALENDER / WAKTU
    # ------------------------------------------------------------------
    ts_series = None
    bg_labels = None
    extra_guardrail = []
    leak_demo = None
    available_objects = []
    available_sessions = []
    available_hours = []
    sat_count = 0
    dup_count = 0

    if dataset == "nh3h2":
        df_full = get_d1_df()
        lbl = int(record_key) if record_key.isdigit() else 11
        sub = df_full[df_full["Label"] == lbl].reset_index(drop=True)
        if sub.empty:
            sub = df_full[df_full["Label"] == 11].reset_index(drop=True)
        cols = [f"feature {i}" for i in range(1, 11)]
        if ch_a not in cols:
            ch_a = "feature 8"
        if ch_b not in cols:
            ch_b = "feature 9"
        mat = sub[cols].to_numpy(dtype=np.float64)
        x_vals = np.arange(len(sub), dtype=np.float64)
        # Sub-slicing adaptif berbasis Kuartil (day_f) atau Sub-Blok 300 sampel (hour_f)
        if day_f in ("q1", "q2", "q3", "q4"):
            qi = int(day_f[1]) - 1
            q_len = max(1, len(x_vals) // 4)
            q_lo, q_hi = qi * q_len, (len(x_vals) if qi == 3 else (qi + 1) * q_len)
            mat, x_vals = mat[q_lo:q_hi], x_vals[q_lo:q_hi]
        if hour_f in ("b0", "b1", "b2", "b3", "b4") and len(x_vals) >= 300:
            bi = int(hour_f[1])
            b_lo, b_hi = bi * 300, min(len(x_vals), (bi + 1) * 300 + (1 if bi == 4 else 0))
            if b_hi > b_lo + 4:
                mat, x_vals = mat[b_lo:b_hi], x_vals[b_lo:b_hi]
        fs = 1.0
        x_label = "Stored row index n"
        freq_unit = "cycles/stored-sample"
        hz_valid = False
        dup_count = int(sub.duplicated().sum())
        rec_title = f"D1 NH3-H2 | Label #{sub['Label'].iloc[0]} (Gas A={sub['Gas A'].iloc[0]}, Gas B={sub['Gas B'].iloc[0]})"
        audit_msg = "Timestamp/Ts tidak didokumentasikan -> sumbu datar = Stored row index n, spektrum = cycles/stored-sample (BUKAN Hz)."
        if include_leak:
            idx_end = int(df_full.index[df_full["Label"] == lbl][-1])
            lo, hi = max(0, idx_end - 60), min(len(df_full), idx_end + 61)
            seg = df_full[ch_a].iloc[lo:hi].to_numpy(dtype=np.float64)
            wrong = sc.convolve_mode(seg, sc.moving_average_kernel(max(3, m_win | 1)), mode="same")
            leak_demo = {
                "x": list(range(lo, hi)),
                "recorded": [round(float(v), 5) for v in seg],
                "wrong": [round(float(v), 5) for v in wrong],
                "boundary": int(idx_end),
            }

    elif dataset == "beef":
        sheets = get_d2_sheets()
        sh = record_key if record_key in sheets else "1.Inside-Outside"
        df = sheets[sh].copy()
        cols = ["MQ135", "MQ136", "MQ137", "MQ138", "MQ2", "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9", "TVC"]
        if ch_a not in cols:
            ch_a = "MQ135"
        if ch_b not in cols:
            ch_b = "MQ136"
        # Filter Fase (year_f), Shift 6-Jam (month_f), Hari 1/2 (day_f), Jam 00..36 (hour_f), & Kualitas
        if year_f == "f1":
            df = df[df["Minute"] <= 720]
        elif year_f == "f2":
            df = df[(df["Minute"] > 720) & (df["Minute"] <= 1440)]
        elif year_f == "f3":
            df = df[df["Minute"] > 1440]
        if month_f in ("s0", "s1", "s2", "s3", "s4", "s5"):
            si = int(month_f[1])
            df = df[(df["Minute"] > si * 360) & (df["Minute"] <= (si + 1) * 360 + (60 if si == 5 else 0))]
        if day_f == "Day 1 (0-24h)":
            df = df[df["Minute"] <= 1440]
        elif day_f == "Day 2 (24-37h)":
            df = df[df["Minute"] > 1440]
        if hour_f != "all" and hour_f.isdigit():
            h_num = int(hour_f)
            sub_h = df[(df["Minute"] > h_num * 60) & (df["Minute"] <= (h_num + 1) * 60)]
            if not sub_h.empty:
                df = sub_h
        if quality_f != "all" and quality_f.isdigit():
            sub_q = df[df["Label"] == int(quality_f)]
            if not sub_q.empty:
                df = sub_q
        if df.empty:
            df = sheets[sh].copy()
        df = df.reset_index(drop=True)
        available_hours = [str(h) for h in range(37)]
        mat = df[cols].to_numpy(dtype=np.float64)
        x_vals = df["Minute"].to_numpy(dtype=np.float64)
        bg_labels = df["Label"].to_numpy(dtype=np.int64)
        fs = 1.0  # 1 sampel/menit
        x_label = "Time (min) [Ts = 1 min]"
        freq_unit = "cycles/min"
        hz_valid = True
        rec_title = f"D2 Beef Cuts | {sh} ({len(df)} menit)"
        audit_msg = "Audit waktu valid: selisih Minute = 1 menit (fs = 1/60 Hz, Nyquist = 0.5 cycles/min). Label 1:Excellent..4:Spoiled."

    elif dataset == "fruit":
        d3_idx = get_d3_calendar_index()
        fn = record_key if any(r["filename"] == record_key for r in d3_idx) else "mq135-gas-apple.csv"
        df = get_d3_csv(fn).copy()
        if year_f != "all":
            df = df[df["ts"].dt.strftime("%Y") == year_f]
        if month_f != "all":
            df = df[df["ts"].dt.strftime("%Y-%m") == month_f]
        if day_f != "all":
            df = df[df["ts"].dt.strftime("%Y-%m-%d") == day_f]
        available_objects = list(dict.fromkeys(df["sample_id"].tolist()))
        if not available_objects:
            df = get_d3_csv(fn).copy()
            available_objects = list(dict.fromkeys(df["sample_id"].tolist()))
            extra_guardrail.append("Filter tanggal kosong pada file ini; menampilkan seluruh objek file.")
        chosen_obj = obj_id if obj_id in available_objects else available_objects[0]
        sub = df[df["sample_id"] == chosen_obj].sort_values("ts").reset_index(drop=True)

        is_nir = "as7263" in fn.lower()
        available_hours = [f"{int(h):02d}" for h in sorted(sub["ts"].dropna().dt.hour.unique())]
        if is_nir:
            if hour_f != "all" and hour_f.isdigit():
                sub_h = sub[sub["ts"].dt.hour == int(hour_f)]
                if not sub_h.empty:
                    sub = sub_h.reset_index(drop=True)
            vmat = sub["val_str"].str.split(",", expand=True).apply(pd.to_numeric, errors="coerce").fillna(0.0)
            cols = [f"channel_{i}" for i in range(1, vmat.shape[1] + 1)]
            mat = vmat.to_numpy(dtype=np.float64)
            ts_series = sub["ts"]
            x_vals = np.arange(len(sub), dtype=np.float64)
            fs = 1.0
            x_label = f"Pengukuran berurutan '{chosen_obj}' (6 komponen NIR)"
            freq_unit = "cycles/measurement (Bukan Hz)"
            hz_valid = False
            audit_msg = "File NIR AS7263 memuat 6 komponen optik (channel_1..6) per pengukuran; panjang gelombang tiap kolom tidak dirinci di dokumen sumber."
        else:
            sub["val_num"] = pd.to_numeric(sub["val_str"], errors="coerce")
            sub = sub.dropna(subset=["val_num", "ts"]).reset_index(drop=True)
            available_hours = [f"{int(h):02d}" for h in sorted(sub["ts"].dropna().dt.hour.unique())]
            dt_s = sub["ts"].diff().dt.total_seconds().fillna(0.0)
            seg_ids = (dt_s > 1800).cumsum() + 1
            sub["session"] = seg_ids
            available_sessions = [str(s) for s in sorted(sub["session"].unique())]
            if session_f != "all" and session_f.isdigit() and int(session_f) in sub["session"].values:
                sub = sub[sub["session"] == int(session_f)].reset_index(drop=True)
            if hour_f != "all" and hour_f.isdigit():
                sub_h = sub[sub["ts"].dt.hour == int(hour_f)]
                if not sub_h.empty:
                    sub = sub_h.reset_index(drop=True)
            cols = [fn.split("-")[0].upper()]
            mat = sub[["val_num"]].to_numpy(dtype=np.float64)
            ts_series = sub["ts"]
            x_vals = (sub["ts"] - sub["ts"].iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64) if len(sub) else np.array([0.0])
            dt_arr = np.diff(x_vals)
            dt_med = float(np.median(dt_arr)) if len(dt_arr) else 68.0
            fs = 1.0 / max(dt_med, 1.0)
            x_label = "Waktu relatif (detik UTC)"
            freq_unit = "cycles/sample (Irregular dt!)"
            hz_valid = False
            audit_msg = f"D3 Audit: Timestamp tidak seragam (dt median ~ {dt_med:.1f}s); objek & sesi dipisah agar tidak terjadi pencampuran."
        if ch_a not in cols:
            ch_a = cols[0]
        if ch_b not in cols:
            ch_b = cols[min(1, len(cols) - 1)]
        rec_title = f"D3 Fruits/Veg | {fn} ({chosen_obj}, {len(sub)} baris)"

    elif dataset == "calibration":
        cal_idx = [it for it in get_cal_index() if it["year"] != "0000"]
        pre_hour = [
            it for it in cal_idx
            if (year_f == "all" or it["year"] == year_f)
            and (month_f == "all" or it["month"] == month_f)
            and (day_f == "all" or it["day"] == day_f)
            and (chem_f == "all" or it["chemical"] == chem_f)
        ]
        if not pre_hour:
            pre_hour = cal_idx
        available_hours = sorted({it["hour"] for it in pre_hour if it["hour"] != "00"})
        filtered = [it for it in pre_hour if hour_f == "all" or it["hour"] == hour_f.zfill(2)]
        if not filtered:
            filtered = pre_hour

        cols = [f"G{i:02d}" for i in range(1, 40)] + [f"Env{i}" for i in range(1, 8)]
        if ch_a not in cols:
            ch_a = "G31"
        if ch_b not in cols:
            ch_b = "G01"

        if record_key == "__ALL_TIMELINE__" and len(filtered) >= 3:
            # Mode Tren Lintas-Waktu (Per Rekaman/Hari/Bulan/Tahun 2021-2022)
            step_f = max(1, len(filtered) // 80)
            chosen_list = sorted(filtered[::step_f], key=lambda r: (r["day"], r["time_hm"], r["filename"]))
            rows_tl, ts_tl = [], []
            for it in chosen_list:
                dfc = load_cal_file(it["filename"])
                avail_c = [c for c in cols if c in dfc.columns]
                mdf = dfc[avail_c].apply(pd.to_numeric, errors="coerce")
                sat_count += int((mdf < -1000).sum().sum())
                mdf_clean = mdf.mask(mdf < -1000).ffill().bfill().fillna(0.0)
                vec = np.percentile(mdf_clean.to_numpy(dtype=np.float64), 85, axis=0)
                if len(vec) == len(cols):
                    rows_tl.append(vec)
                    ts_val = pd.to_datetime(f"{it['day']} {it['time_hm'] or '12:00'}:00", errors="coerce")
                    ts_tl.append(ts_val)
            mat = np.array(rows_tl, dtype=np.float64)
            ts_series = pd.Series(ts_tl)
            x_vals = np.arange(len(rows_tl), dtype=np.float64)
            fs = 1.0
            x_label = f"Urutan Rekaman Kronologis ({chosen_list[0]['day']} s/d {chosen_list[-1]['day']})"
            freq_unit = "cycles/recording (Non-Uniform Date)"
            hz_valid = False
            chem_tag = CHEM_NAMES.get(chem_f, "Semua 14 Kimia") if chem_f != "all" else "Semua 14 Kimia"
            rec_title = f"Calibration Tren Lintas-Waktu | {chem_tag} ({len(rows_tl)} Rekaman: {chosen_list[0]['day']} -> {chosen_list[-1]['day']})"
            audit_msg = f"Tren multi-tanggal/tahun ({len(rows_tl)} file terfilter). Jarak antar-file tidak seragam -> sumbu spektrum dalam cycles/recording (Slide 156)."
        else:
            match = [it for it in filtered if it["filename"] == record_key]
            chosen = match[0] if match else filtered[0]
            df = load_cal_file(chosen["filename"]).copy()
            cols = [c for c in cols if c in df.columns]
            if hour_f != "all" and hour_f.isdigit() and "dt_parsed" in df.columns:
                sub_h = df[df["dt_parsed"].dt.hour == int(hour_f)]
                if len(sub_h) >= 5:
                    df = sub_h.reset_index(drop=True)
            mat_df = df[cols].apply(pd.to_numeric, errors="coerce")
            sat_count = int((mat_df < -1000).sum().sum())
            mat = mat_df.ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
            ts_series = df["dt_parsed"] if "dt_parsed" in df.columns and df["dt_parsed"].notna().all() else None
            x_vals = np.arange(len(df), dtype=np.float64)
            fs = 1.0
            x_label = "Waktu (detik, Ts=1s)"
            freq_unit = "Hz"
            hz_valid = True
            rec_title = f"Calibration | {chosen['day']} {chosen['time_hm']} • {chosen['chem_label']} {chosen['conc']} ({chosen['batch']})"
            audit_msg = f"Timestamp real 1 Hz ({chosen['day']} {chosen['time_hm']}). Sel saturasi (< -1000): {sat_count}. Gunakan Median/Hampel untuk dropout impulsif."

    elif dataset == "pork":
        pork_idx = get_pork_index()
        if year_f != "all":
            pork_sub = [p for p in pork_idx if p["cls"] == year_f]
            if pork_sub:
                pork_idx = pork_sub
        fn = record_key if any(p["filename"] == record_key for p in pork_idx) else pork_idx[0]["filename"]
        df = load_pork_file(fn)
        cols = list(df.columns)
        if ch_a not in cols:
            ch_a = "MQ135"
        if ch_b not in cols:
            ch_b = "MQ2"
        mat = df[cols].to_numpy(dtype=np.float64)
        x_vals = np.arange(len(df), dtype=np.float64) * 2.0
        if month_f == "m1":
            mask_t = x_vals <= 60.0
            mat, x_vals = mat[mask_t], x_vals[mask_t]
        elif month_f == "m2":
            mask_t = x_vals >= 60.0
            mat, x_vals = mat[mask_t], x_vals[mask_t]
        if day_f in ("p1", "p2", "p3"):
            pi = int(day_f[1]) - 1
            mask_t = (x_vals >= pi * 40.0) & (x_vals <= (pi + 1) * 40.0)
            if np.sum(mask_t) >= 4:
                mat, x_vals = mat[mask_t], x_vals[mask_t]
        if hour_f in ("w0", "w1", "w2", "w3", "w4", "w5"):
            wi = int(hour_f[1])
            mask_t = (x_vals >= wi * 20.0) & (x_vals <= (wi + 1) * 20.0)
            if np.sum(mask_t) >= 4:
                mat, x_vals = mat[mask_t], x_vals[mask_t]
        fs = 0.5
        x_label = "Waktu (detik, Ts=2s)"
        freq_unit = "Hz"
        hz_valid = True
        rec_title = f"Pork Adulteration | {fn} ({len(x_vals)} sampel)"
        audit_msg = "8 sensor MQ (ADC Arduino terkuantisasi) + Temp_C & RH_pct (satuan berbeda, tidak dijumlahkan langsung!)."

    elif dataset == "explosives":
        arr, lbls = get_explosives_data()
        idx_e = int(record_key) if record_key.isdigit() else 3
        idx_e = idx_e % arr.shape[0]
        cols = ["MOX1", "MOX2", "MOX3", "MOX4", "MOX5", "MOX6", "Temp"]
        if ch_a not in cols:
            ch_a = "MOX4"
        if ch_b not in cols:
            ch_b = "MOX1"
        mat = arr[idx_e, :7, :].T.astype(np.float64)
        x_vals = np.arange(mat.shape[0], dtype=np.float64)
        if month_f == "h1":
            mat, x_vals = mat[:150], x_vals[:150]
        elif month_f == "h2":
            mat, x_vals = mat[150:], x_vals[150:]
        if day_f in ("m0", "m1", "m2", "m3", "m4"):
            mi = int(day_f[1])
            mask_t = (x_vals >= mi * 60.0) & (x_vals <= (mi + 1) * 60.0)
            if np.sum(mask_t) >= 6:
                mat, x_vals = mat[mask_t], x_vals[mask_t]
        if hour_f.startswith("w") and hour_f[1:].isdigit():
            wi = int(hour_f[1:])
            mask_t = (x_vals >= wi * 30.0) & (x_vals <= (wi + 1) * 30.0)
            if np.sum(mask_t) >= 6:
                mat, x_vals = mat[mask_t], x_vals[mask_t]
        fs = 1.0
        x_label = "Waktu (detik, Ts=1s)"
        freq_unit = "Hz"
        hz_valid = True
        rec_title = f"Mixed Explosives | Sample #{idx_e:03d} ({lbls[idx_e]}, {len(x_vals)}s)"
        audit_msg = "Transien MOX cepat (Ts=1s). Perhatikan perbedaan fasa antara Butterworth kausal vs filtfilt zero-phase!"

    elif dataset == "polymer":
        df = get_polymer_df().copy()
        cols = list(df.columns)
        if ch_a not in cols:
            ch_a = "IDA1_S1"
        if ch_b not in cols:
            ch_b = "IDA1_S2"
        t_hours = np.arange(len(df), dtype=np.float64) * 30.0 / 3600.0
        df["__h"] = t_hours
        if year_f in ("q1", "q2", "q3", "q4"):
            qi = int(year_f[1]) - 1
            df = df[(df["__h"] >= qi * 8.0) & (df["__h"] <= (qi + 1) * 8.0)]
        if month_f in ("c1", "c2", "c3", "c4"):
            ci = int(month_f[1]) - 1
            df = df[(df["__h"] >= ci * 8.0) & (df["__h"] <= (ci + 1) * 8.0)]
        if day_f == "Day 1 (0-24h)":
            df = df[df["__h"] <= 24.0]
        elif day_f == "Day 2 (24-31.7h)":
            df = df[df["__h"] > 24.0]
        if hour_f != "all" and hour_f.isdigit():
            h_num = int(hour_f)
            sub_h = df[(df["__h"] >= h_num) & (df["__h"] < h_num + 1)]
            if not sub_h.empty:
                df = sub_h
        if df.empty:
            df = get_polymer_df().copy()
            df["__h"] = t_hours
        available_hours = [str(h) for h in range(32)]
        x_vals = df["__h"].to_numpy(dtype=np.float64) * 3600.0
        mat = df[cols].to_numpy(dtype=np.float64)
        fs = 1.0 / 30.0
        x_label = "Waktu (detik, Ts=30s | 31.7 jam total)"
        freq_unit = "Hz"
        hz_valid = True
        rec_title = f"Polymer Array | 56 Kanal IDA ({len(df)} sampel)"
        audit_msg = "47 siklus paparan 20 menit + pembersihan 20 menit (periode 40 menit = 1.5 siklus/jam)."

    else:  # staircase_ob
        arr_ob, lbls_ob = get_staircase_data()
        idx_o = int(record_key) if record_key.isdigit() else 0
        idx_o = idx_o % len(arr_ob)
        cols = [f"MOS_{i:02d}" for i in range(1, 31)]
        if ch_a not in cols:
            ch_a = "MOS_01"
        if ch_b not in cols:
            ch_b = "MOS_02"
        mat = arr_ob[idx_o].reshape(30, 15).T.astype(np.float64)
        x_vals = 2.4 + np.arange(15, dtype=np.float64) * 0.2
        if month_f == "vlow":
            mat, x_vals = mat[:5], x_vals[:5]
        elif month_f == "vmid":
            mat, x_vals = mat[5:10], x_vals[5:10]
        elif month_f == "vhigh":
            mat, x_vals = mat[10:], x_vals[10:]
        if day_f == "s1" and len(x_vals) >= 8:
            mat, x_vals = mat[:8], x_vals[:8]
        elif day_f == "s2" and len(x_vals) >= 8:
            mat, x_vals = mat[-8:], x_vals[-8:]
        if hour_f == "pk" and len(x_vals) >= 12:
            mat, x_vals = mat[3:12], x_vals[3:12]
        fs = 5.0  # per Volt
        x_label = "Tegangan Pemanas (V) — BUKAN WAKTU"
        freq_unit = "cycles/Volt"
        hz_valid = False
        rec_title = f"Staircase Thermal OB | Sampel #{idx_o:02d} (Odor {int(lbls_ob[idx_o])})"
        audit_msg = "Sumbu datar adalah 15 langkah tegangan pemanas (2.4V–5.2V), BUKAN deret waktu."

    # ------------------------------------------------------------------
    # AGREGASI TEMPORAL & SLICING RENTANG INDEKS
    # ------------------------------------------------------------------
    x_vals, x_labels_str, mat, fs, used_agg = _aggregate_series(x_vals, ts_series, mat, cols, time_agg, fs)
    n_total = mat.shape[0]
    lo = max(0, min(start_idx, max(0, n_total - 2)))
    hi = n_total if end_idx < 0 or end_idx > n_total or end_idx <= lo else end_idx

    mat = mat[lo:hi]
    x_vals = x_vals[lo:hi]
    x_labels_str = x_labels_str[lo:hi]
    if bg_labels is not None:
        bg_labels = bg_labels[lo:hi]

    idx_a = cols.index(ch_a)
    idx_b = cols.index(ch_b)
    xa_raw = mat[:, idx_a]
    xb_raw = mat[:, idx_b]

    # ------------------------------------------------------------------
    # PIPELINE DSP STUDIO (BASELINE -> DETREND -> FILTER -> SPEKTRUM)
    # ------------------------------------------------------------------
    xa_base = sc.apply_baseline(xa_raw, baseline, n_base)
    xb_base = sc.apply_baseline(xb_raw, baseline, n_base)
    xa_proc = sc.apply_detrend(xa_base, detrend)
    xb_proc = sc.apply_detrend(xb_base, detrend)

    res_center = sc.apply_filter_engine(xa_proc, engine=filt_eng, m_win=m_win, order=order, cutoff_norm=cutoff, n_sigma=n_sigma, causal=False)
    res_causal = sc.apply_filter_engine(xa_proc, engine=filt_eng, m_win=m_win, order=order, cutoff_norm=cutoff, n_sigma=n_sigma, causal=True)

    y_main = res_causal["y"] if causal_mode == 1 else res_center["y"]
    y_causal_opt = res_causal["y"] if causal_mode == 2 else None
    delay_val = res_causal["delay"] if causal_mode in (1, 2) else res_center["delay"]
    residual = xa_proc - y_main

    # Roughness & RMS metrik
    r_orig = sc.roughness(xa_proc)
    r_filt = sc.roughness(y_main)
    rough_ratio = r_filt / r_orig if r_orig > 1e-15 else 1.0
    rms_change = float(np.sqrt(np.mean((xa_proc - y_main) ** 2)))

    # Kombinasi multi-kanal & korelasi
    corr_ab = float(np.corrcoef(xa_proc, xb_proc)[0, 1]) if (len(xa_proc) > 2 and np.std(xa_proc) > 1e-12 and np.std(xb_proc) > 1e-12) else 0.0
    combo_avg = 0.5 * (xa_proc + xb_proc)
    combo_diff = xa_proc - xb_proc

    # Spektrum & Band Power Delta P_B
    if len(xa_proc) >= 8:
        f_sp, sp_orig, sp_y_lbl = sc.compute_spectrum(xa_proc, fs=fs, method=spec_method, window_name=window_name, detrend_mode="linear" if detrend == "none" else "none")
        _, sp_filt, _ = sc.compute_spectrum(y_main, fs=fs, method=spec_method, window_name=window_name, detrend_mode="linear" if detrend == "none" else "none")
        f_nyq = float(f_sp[-1])
        bl = min(max(0.0, band_low), f_nyq * 0.8)
        bh = min(max(bl + f_nyq * 0.05, band_high), f_nyq)
        try:
            pb_o, pb_f, dpb = sc.band_power_db(f_sp, sp_filt, sp_orig, bl, bh)
        except Exception:
            pb_o, pb_f, dpb = 0.0, 0.0, 0.0
    else:
        f_sp, sp_orig, sp_filt, sp_y_lbl = np.array([0.0]), np.array([0.0]), np.array([0.0]), "N/A"
        pb_o, pb_f, dpb = 0.0, 0.0, 0.0

    # Respons diagnostik filter lengkap (|H| dB, Fasa, Impuls h[n], Step s[n])
    filt_diag = sc.compute_filter_diagnostics(res_center["b"], res_center["a"], fs=fs, n_imp=min(45, max(15, m_win + 6)))

    # Duel Filter B opsional (Perbandingan A vs B pada sinyal & spektrum yang sama)
    pipeline_b = None
    if filt_b_eng and filt_b_eng != "off":
        res_b = sc.apply_filter_engine(xa_proc, engine=filt_b_eng, m_win=m_win_b, order=order, cutoff_norm=cutoff, n_sigma=n_sigma, causal=(causal_mode == 1))
        yb = res_b["y"]
        rb = sc.roughness(yb) / r_orig if r_orig > 1e-15 else 1.0
        rmsb = float(np.sqrt(np.mean((xa_proc - yb) ** 2)))
        sp_b_arr = []
        dpb_b = 0.0
        if len(xa_proc) >= 8:
            _, sp_b_full, _ = sc.compute_spectrum(yb, fs=fs, method=spec_method, window_name=window_name, detrend_mode="linear" if detrend == "none" else "none")
            try:
                _, _, dpb_b = sc.band_power_db(f_sp, sp_b_full, sp_orig, bl, bh)
            except Exception:
                dpb_b = 0.0
            step_spec_tmp = max(1, len(f_sp) // 300)
            sp_b_arr = [float(v) for v in sp_b_full[::step_spec_tmp]]
        step_plot_tmp = max(1, len(x_vals) // 600)
        pipeline_b = {
            "engine": filt_b_eng,
            "M": m_win_b,
            "y": [round(float(v), 5) for v in yb[::step_plot_tmp]],
            "spec": sp_b_arr,
            "roughness_ratio": round(rb, 4),
            "rms_change": round(rmsb, 4),
            "delta_pb_db": round(dpb_b, 2),
            "delay": round(float(res_b["delay"]), 2),
        }

    # Trade-off M=5..101 (Slide)
    tradeoff = []
    for mc in [5, 11, 21, 51, 101]:
        if len(xa_proc) > mc + 2:
            ev = sc.evaluate_ma_valid_interior(xa_proc, mc)
            tradeoff.append({"M": mc, "delay": ev["delay_samples"], "roughness_ratio": round(ev["roughness_ratio"], 4), "rms": round(ev["rms_change"], 4)})

    # Downsample untuk kelancaran plot JSON (tetap <= 600 titik per kurva)
    step_plot = max(1, len(x_vals) // 600)
    step_spec = max(1, len(f_sp) // 300)

    # Kinetika adsorpsi/desorpsi (dy/dt dan d2y/dt2)
    dt_est = float(np.median(np.diff(x_vals))) if len(x_vals) >= 2 else (1.0 / max(fs, 1e-6))
    if dt_est <= 0:
        dt_est = 1.0 / max(fs, 1e-6)
    kin = sc.compute_kinetics(y_main, dt=dt_est, m_win=max(7, min(21, m_win)))
    kinetics_chart = {
        "dy_dt": [round(float(v), 6) for v in kin["dy_dt"][::step_plot]],
        "d2y_dt2": [round(float(v), 6) for v in kin["d2y_dt2"][::step_plot]],
        "max_ads_rate": kin["max_ads_rate"],
        "max_ads_x": round(float(x_vals[kin["max_ads_idx"]]), 3) if len(x_vals) else 0.0,
        "max_des_rate": kin["max_des_rate"],
        "max_des_x": round(float(x_vals[kin["max_des_idx"]]), 3) if len(x_vals) else 0.0,
    }

    # Multi-channel overlay (maks 6 kanal pertama)
    multi_series = {}
    for c_name in cols[:6]:
        ci = cols.index(c_name)
        arr_c = sc.apply_baseline(mat[:, ci], baseline, n_base)
        multi_series[c_name] = [round(float(v), 5) for v in arr_c[::step_plot]]

    # Matriks Korelasi Multikanal + Radar Odor Fingerprint + Fitur 12-Dimensi
    # Pilih kanal sensor gas utama (hindari pencampuran Temp/RH/TVC pada radar bila memungkinkan)
    gas_cols = [c for c in cols if not c.startswith("Env") and c not in ("Temp_C", "RH_pct", "TVC", "Temp")]
    if len(gas_cols) < 2:
        gas_cols = list(cols)
    if len(gas_cols) > 16:
        stds = [float(np.std(mat[:, cols.index(c)])) for c in gas_cols]
        top_idx = np.argsort(stds)[::-1][:16]
        corr_cols = [gas_cols[i] for i in sorted(top_idx)]
    else:
        corr_cols = gas_cols
    corr_sub = np.column_stack([mat[:, cols.index(c)] for c in corr_cols]) if corr_cols else mat[:, :1]
    if corr_sub.shape[1] >= 2 and corr_sub.shape[0] >= 3:
        with np.errstate(invalid="ignore", divide="ignore"):
            cmat = np.corrcoef(corr_sub, rowvar=False)
            cmat = np.nan_to_num(cmat, nan=0.0)
    else:
        cmat = np.eye(corr_sub.shape[1])
    corr_matrix = {
        "channels": corr_cols,
        "z": [[round(float(val), 3) for val in row] for row in cmat],
    }

    # Radar Odor Fingerprint (3 Fase: Awal 15%, Puncak Respons, Akhir 15%) dinormalisasi [0, 1]
    radar_cols = corr_cols[:12]
    radar_base, radar_peak, radar_tail = [], [], []
    n_r = mat.shape[0]
    k_seg = max(1, n_r // 7)
    for cn in radar_cols:
        arr_rc = mat[:, cols.index(cn)]
        lo_v, hi_v = float(np.min(arr_rc)), float(np.max(arr_rc))
        sp_v = (hi_v - lo_v) if (hi_v - lo_v) > 1e-12 else 1.0
        norm_rc = (arr_rc - lo_v) / sp_v
        radar_base.append(round(float(np.mean(norm_rc[:k_seg])), 4))
        pk_idx = int(np.argmax(np.abs(arr_rc - np.mean(arr_rc[:k_seg]))))
        p_lo, p_hi = max(0, pk_idx - 2), min(n_r, pk_idx + 3)
        radar_peak.append(round(float(np.mean(norm_rc[p_lo:p_hi])), 4))
        radar_tail.append(round(float(np.mean(norm_rc[-k_seg:])), 4))
    radar_profile = {
        "channels": radar_cols,
        "baseline_phase": radar_base,
        "peak_phase": radar_peak,
        "tail_phase": radar_tail,
    }

    channel_features = sc.extract_channel_features(mat[:, :min(24, len(cols))], cols[:min(24, len(cols))], dt=dt_est)

    # Simulator Hardware-in-the-Loop ESP32-S3 (12-bit ADC + Integer RingMA + Q15 EWMA)
    hil = sc.simulate_esp32s3_hil(xa_raw, res_causal["y"], m_win=m_win, fs=fs)
    esp32_hil = {
        "x": [round(float(v), 4) for v in x_vals[::step_plot]],
        "adc_u12": [int(v) for v in hil["adc_u12"][::step_plot]],
        "y_fixed_ma": [round(float(v), 5) for v in hil["y_fixed_ma"][::step_plot]],
        "y_fixed_ewma": [round(float(v), 5) for v in hil["y_fixed_ewma"][::step_plot]],
        "y_float_ma": [round(float(v), 5) for v in hil["y_float_ma"][::step_plot]],
        "metrics": {k: v for k, v in hil.items() if not isinstance(v, np.ndarray)},
    }

    # Deteksi Spike (MAD > 3.5 sigma) & Laju Drift Linear
    med_x = float(np.median(xa_raw))
    mad_x = 1.4826 * float(np.median(np.abs(xa_raw - med_x)))
    if mad_x > 1e-12:
        spike_mask = np.abs(xa_raw - y_main) > (3.5 * mad_x)
    else:
        spike_mask = np.zeros(len(xa_raw), dtype=bool)
    spike_indices = [int(i) for i in np.where(spike_mask)[0][:25]]
    drift_slope = float(np.polyfit(x_vals, xa_raw, 1)[0]) if len(x_vals) >= 3 else 0.0
    anomalies = {
        "spike_count": int(np.sum(spike_mask)),
        "spike_sample_indices": spike_indices,
        "drift_slope_per_unit_x": round(drift_slope, 6),
        "saturations_lt_neg1000": sat_count,
        "duplicates": dup_count,
    }

    # STFT jika diminta
    stft_data = sc.compute_stft_grid(y_main, fs=fs) if include_stft else None

    # Tabel terpaginasi + statistik kolom
    p_start = (page - 1) * page_size
    p_end = min(len(x_vals), p_start + page_size)
    show_cols = cols[: min(8, len(cols))]
    table_rows = []
    for ri in range(p_start, p_end):
        row_d = {"idx": int(lo + ri), "time_or_x": x_labels_str[ri], f"{ch_a}_filt": round(float(y_main[ri]), 5)}
        for cn in show_cols:
            row_d[cn] = round(float(mat[ri, cols.index(cn)]), 5)
        table_rows.append(row_d)

    col_stats = []
    for cn in cols[:12]:
        arr_s = mat[:, cols.index(cn)]
        col_stats.append({
            "col": cn,
            "mean": round(float(np.mean(arr_s)), 4),
            "std": round(float(np.std(arr_s, ddof=1)) if len(arr_s) > 1 else 0.0, 4),
            "min": round(float(np.min(arr_s)), 4),
            "max": round(float(np.max(arr_s)), 4),
        })

    dt_audit = None
    if dataset == "fruit":
        df_d3_all = get_d3_csv(fn)
        dt_raw = df_d3_all["ts"].dropna().diff().dropna().dt.total_seconds().to_numpy(dtype=np.float64)
        st_dt = max(1, len(dt_raw) // 350)
        dt_audit = [round(float(v), 2) for v in dt_raw[::st_dt]]

    return {
        "dataset": dataset,
        "title": rec_title,
        "dt_audit": dt_audit,
        "audit": {
            "message": audit_msg,
            "hz_valid": hz_valid,
            "freq_unit": freq_unit,
            "fs": fs,
            "duplicates": dup_count,
            "saturations_lt_neg1000": sat_count,
            "agg_used": used_agg,
            "warnings": extra_guardrail,
        },
        "selectors": {
            "channels": cols,
            "ch_a": ch_a,
            "ch_b": ch_b,
            "available_objects": available_objects,
            "available_sessions": available_sessions,
            "available_hours": available_hours,
            "n_total_before_slice": int(n_total),
            "start_idx": int(lo),
            "end_idx": int(hi),
        },
        "kpis": {
            "n_samples": int(len(xa_proc)),
            "n_channels": int(len(cols)),
            "mean": round(float(np.mean(y_main)), 4),
            "std": round(float(np.std(y_main, ddof=1)) if len(y_main) > 1 else 0.0, 4),
            "min": round(float(np.min(y_main)), 4),
            "max": round(float(np.max(y_main)), 4),
            "roughness_ratio": round(rough_ratio, 4),
            "delay_samples": round(delay_val, 2),
            "rms_change": round(rms_change, 4),
            "delta_pb_db": round(dpb, 2),
            "corr_ab": round(corr_ab, 5),
        },
        "signal_chart": {
            "x": [round(float(v), 4) for v in x_vals[::step_plot]],
            "x_labels": x_labels_str[::step_plot],
            "x_title": x_label,
            "raw": [round(float(v), 5) for v in xa_proc[::step_plot]],
            "filtered": [round(float(v), 5) for v in y_main[::step_plot]],
            "causal": [round(float(v), 5) for v in y_causal_opt[::step_plot]] if y_causal_opt is not None else None,
            "residual": [round(float(v), 5) for v in residual[::step_plot]],
            "bg_labels": [int(v) for v in bg_labels[::step_plot]] if bg_labels is not None else None,
            "multi": multi_series,
        },
        "spectrum_chart": {
            "freqs": [round(float(v), 6) for v in f_sp[::step_spec]],
            "orig": [float(v) for v in sp_orig[::step_spec]],
            "filt": [float(v) for v in sp_filt[::step_spec]],
            "x_title": f"Frekuensi ({freq_unit})",
            "y_title": sp_y_lbl,
            "band_low": band_low,
            "band_high": band_high,
            "pb_orig": round(pb_o, 5),
            "pb_filt": round(pb_f, 5),
            "delta_pb_db": round(dpb, 2),
        },
        "filter_response": filt_diag,
        "pipeline_b": pipeline_b,
        "kinetics": kinetics_chart,
        "multichannel": {
            "corr_matrix": corr_matrix,
            "radar_profile": radar_profile,
            "channel_features": channel_features,
        },
        "esp32_hil": esp32_hil,
        "anomalies": anomalies,
        "combo_chart": {
            "x": [round(float(v), 4) for v in x_vals[::step_plot]],
            "avg": [round(float(v), 5) for v in combo_avg[::step_plot]],
            "diff": [round(float(v), 5) for v in combo_diff[::step_plot]],
            "scatter_a": [round(float(v), 5) for v in xa_proc[::step_plot]],
            "scatter_b": [round(float(v), 5) for v in xb_proc[::step_plot]],
            "stft": stft_data,
        },
        "tradeoff": tradeoff,
        "leak_demo": leak_demo,
        "table": {
            "page": page,
            "page_size": page_size,
            "total_rows": int(len(x_vals)),
            "total_pages": max(1, (len(x_vals) + page_size - 1) // page_size),
            "rows": table_rows,
            "col_stats": col_stats,
        },
    }


# ==============================================================================
# KALENDER & AGREGATOR TEMPORAL (PER TAHUN / BULAN / HARI / JAM)
# ==============================================================================
@lru_cache(maxsize=16)
def handle_calendar(dataset: str, year: str = "all", month: str = "all") -> dict:
    if dataset == "calibration":
        cal = get_cal_index()
        sub = [it for it in cal if it["year"] != "0000" and (year == "all" or it["year"] == year) and (month == "all" or it["month"] == month)]
        by_month: dict[str, int] = {}
        by_day: dict[str, dict] = {}
        for it in sub:
            by_month[it["month"]] = by_month.get(it["month"], 0) + 1
            d = by_day.setdefault(it["day"], {"day": it["day"], "month": it["month"], "year": it["year"], "batch": it["batch"], "files": 0, "chemicals": set(), "sample_file": it["filename"]})
            d["files"] += 1
            d["chemicals"].add(it["chemical"])
        days_list = [
            {
                "day": v["day"], "month": v["month"], "year": v["year"], "batch": v["batch"],
                "files": v["files"], "unique_chemicals": len(v["chemicals"]), "sample_file": v["sample_file"],
            }
            for v in sorted(by_day.values(), key=lambda r: r["day"])
        ]
        # Agregasi matriks Hari x Bahan Kimia untuk Bulan terpilih
        chems_sorted = sorted({it["chemical"] for it in sub})
        matrix = []
        for d in days_list:
            row_c = {"day": d["day"]}
            for c in chems_sorted:
                row_c[c] = sum(1 for it in sub if it["day"] == d["day"] and it["chemical"] == c)
            matrix.append(row_c)
        return {
            "dataset": "calibration",
            "title": "Kalender Akuisisi Calibration Chemicals (Desember 2021 – Mei 2022)",
            "years": sorted({it["year"] for it in cal if it["year"] != "0000"}),
            "months": sorted({it["month"] for it in cal if it["year"] != "0000"}),
            "by_month": [{"label": k, "count": v} for k, v in sorted(by_month.items())],
            "days": days_list,
            "chemicals": chems_sorted,
            "day_chem_matrix": matrix,
        }

    elif dataset == "fruit":
        d3 = get_d3_calendar_index()
        by_month: dict[str, int] = {}
        by_day: dict[str, dict] = {}
        for r in d3:
            for m in r["months"]:
                if year == "all" or m.startswith(year):
                    by_month[m] = by_month.get(m, 0) + 1
            for day in r["days"]:
                if (year == "all" or day.startswith(year)) and (month == "all" or day.startswith(month)):
                    d = by_day.setdefault(day, {"day": day, "month": day[:7], "year": day[:4], "files": 0, "commodities": set(), "sample_file": r["filename"]})
                    d["files"] += 1
                    d["commodities"].add(r["commodity"])
        days_list = [
            {
                "day": v["day"], "month": v["month"], "year": v["year"], "batch": "UTC Log",
                "files": v["files"], "unique_chemicals": len(v["commodities"]), "sample_file": v["sample_file"],
            }
            for v in sorted(by_day.values(), key=lambda r: r["day"])
        ]
        return {
            "dataset": "fruit",
            "title": "Kalender Akuisisi D3 Fruits & Vegetables (Agustus – November 2025)",
            "years": sorted({y for r in d3 for y in r["years"]}),
            "months": sorted({m for r in d3 for m in r["months"]}),
            "by_month": [{"label": k, "count": v} for k, v in sorted(by_month.items())],
            "days": days_list,
        }

    elif dataset == "beef":
        sheets = get_d2_sheets()
        df = sheets["1.Inside-Outside"]
        df_h = df.copy()
        df_h["hour"] = (df_h["Minute"] - 1) // 60
        hourly = df_h.groupby("hour")["MQ135"].agg(["count", "mean", "min", "max"]).reset_index()
        return {
            "dataset": "beef",
            "title": "Timeline 37 Jam Pembusukan Daging (D2: Hari 1 Jam 0–23 vs Hari 2 Jam 24–36)",
            "years": ["N/A (Durasi 37 jam)"],
            "months": ["N/A"],
            "by_month": [{"label": "Hari 1 (0–24h)", "count": 1440}, {"label": "Hari 2 (24–37h)", "count": 780}],
            "days": [
                {
                    "day": f"Jam {int(r['hour']):02d} ({'Hari 1' if r['hour'] < 24 else 'Hari 2'})",
                    "month": "Menit " + str(int(r['hour']*60 + 1)) + ".." + str(int((r['hour']+1)*60)),
                    "year": f"Mean MQ135={r['mean']:.2f}",
                    "batch": f"Min {r['min']:.2f} / Max {r['max']:.2f}",
                    "files": int(r["count"]),
                    "unique_chemicals": 11,
                    "sample_file": "1.Inside-Outside",
                    "hour_num": int(r["hour"]),
                }
                for _, r in hourly.iterrows()
            ],
        }

    else:
        return {
            "dataset": dataset,
            "title": f"Ringkasan Temporal ({dataset})",
            "years": ["N/A"],
            "months": ["N/A"],
            "by_month": [],
            "days": [],
        }


def build_rust_lut_snippet(explore_res: dict) -> str:
    arr = np.array(explore_res["signal_chart"]["filtered"], dtype=np.float64)
    vmin, vmax = float(np.min(arr)), float(np.max(arr))
    span = max(vmax - vmin, 1e-12)
    q = np.round(((arr - vmin) / span) * 65534.0 - 32767.0).astype(np.int16)
    vals = ", ".join(str(int(v)) for v in q)
    hil_m = explore_res.get("esp32_hil", {}).get("metrics", {})
    alpha_q15 = hil_m.get("alpha_q15", 2979)
    return f"""//! Modul Firmware DSP E-Nose ESP32-S3 (`#![no_std]` Compatible)
//! Dibangkitkan otomatis oleh SPS E-Nose Studio v3.0
//! Rekaman : {explore_res['title']}
//! Kanal   : {explore_res['selectors']['ch_a']} | Satuan Spektrum: {explore_res['audit']['freq_unit']}
#![allow(dead_code)]

pub const LUT_LEN: usize = {len(q)};
pub const LUT_FS: f32 = {explore_res['audit']['fs']:.6f}_f32;
pub const LUT_MIN: f32 = {vmin:.6f}_f32;
pub const LUT_MAX: f32 = {vmax:.6f}_f32;
pub const EWMA_ALPHA_Q15: i32 = {alpha_q15}; // Q15 fixed-point alpha

/// Konversi kode SAR ADC 12-bit ESP32-S3 (0..4095) ke besaran fisik sensor
#[inline]
pub fn adc12_to_physical(code: u16) -> f32 {{
    let clamped = if code > 4095 {{ 4095 }} else {{ code }} as f32;
    LUT_MIN + (clamped / 4095.0_f32) * (LUT_MAX - LUT_MIN)
}}

/// Filter Moving Average O(1) berbasis Ring-Buffer Integer (Bebas Drift Float!)
pub struct RingBufferMA<const M: usize> {{
    buf: [i32; M],
    head: usize,
    count: usize,
    acc: i64,
}}

impl<const M: usize> RingBufferMA<M> {{
    pub const fn new() -> Self {{
        Self {{ buf: [0; M], head: 0, count: 0, acc: 0 }}
    }}

    #[inline]
    pub fn update(&mut self, x: i32) -> i32 {{
        if self.count < M {{
            self.acc += x as i64;
            self.buf[self.head] = x;
            self.count += 1;
            self.head = (self.head + 1) % M;
            (self.acc / (self.count as i64)) as i32
        }} else {{
            self.acc += (x as i64) - (self.buf[self.head] as i64);
            self.buf[self.head] = x;
            self.head = (self.head + 1) % M;
            (self.acc / (M as i64)) as i32
        }}
    }}
}}

/// Filter Exponential Moving Average Fixed-Point Q15 (Hanya 4 byte RAM per kanal!)
pub struct Q15EwmaFilter {{
    state_q15: i32,
    initialized: bool,
}}

impl Q15EwmaFilter {{
    pub const fn new() -> Self {{
        Self {{ state_q15: 0, initialized: false }}
    }}

    #[inline]
    pub fn update_adc12(&mut self, adc_code: u16) -> u16 {{
        let x_q15 = ((adc_code.min(4095)) as i32) << 3;
        if !self.initialized {{
            self.state_q15 = x_q15;
            self.initialized = true;
        }} else {{
            let beta = 32768 - EWMA_ALPHA_Q15;
            self.state_q15 = (EWMA_ALPHA_Q15 * x_q15 + beta * self.state_q15 + 16384) >> 15;
        }}
        (self.state_q15 >> 3) as u16
    }}
}}

pub static SIGNAL_I16_LUT: [i16; {len(q)}] = [
    {vals}
];
"""


def build_gnuplot_script(explore_res: dict) -> str:
    sc_d = explore_res["signal_chart"]
    sp_d = explore_res["spectrum_chart"]
    kin_d = explore_res.get("kinetics", {})
    hil_d = explore_res.get("esp32_hil", {})
    dy = kin_d.get("dy_dt") or [0.0] * len(sc_d["x"])
    y_fix = hil_d.get("y_fixed_ma") or sc_d["filtered"]

    data_lines = []
    for i in range(len(sc_d["x"])):
        dy_i = dy[i] if i < len(dy) else 0.0
        fx_i = y_fix[i] if i < len(y_fix) else sc_d["filtered"][i]
        data_lines.append(f"{sc_d['x'][i]} {sc_d['raw'][i]} {sc_d['filtered'][i]} {sc_d['residual'][i]} {dy_i} {fx_i}")

    spec_lines = []
    for i in range(len(sp_d["freqs"])):
        spec_lines.append(f"{sp_d['freqs'][i]} {max(sp_d['orig'][i], 1e-12)} {max(sp_d['filt'][i], 1e-12)}")

    safe_title = explore_res["title"].replace('"', "'")
    return f"""# ============================================================================
# Skrip Gnuplot 5+ Mandiri (Data Inline $SPS_DATA & $SPS_SPEC)
# Jalankan langsung: gnuplot -p sps_{explore_res['dataset']}.gp
# Rekaman: {safe_title}
# ============================================================================
set encoding utf8
set terminal qt size 1280,820 font "Segoe UI,10" title "SPS E-Nose Gnuplot Studio"
set grid lc rgb "#cbd5e1" lw 0.8

$SPS_DATA << EOD
# x raw filtered residual dy_dt esp32_fixed_ma
{chr(10).join(data_lines)}
EOD

$SPS_SPEC << EOD
# freq orig_psd filt_psd
{chr(10).join(spec_lines)}
EOD

set multiplot layout 2,2 title "{safe_title} ({explore_res['selectors']['ch_a']})" font "Segoe UI,12"

# Panel 1: Sinyal Asli vs Terfilter vs Fixed-Point ESP32-S3
set title "1. Domain Waktu/Indeks: Raw vs Filter Digital vs ESP32-S3 Fixed-Point"
set xlabel "{sc_d['x_title']}"
set ylabel "Respons ({explore_res['selectors']['ch_a']})"
plot $SPS_DATA u 1:2 w l lc rgb "#94a3b8" lw 1.2 title "Raw/Processed", \\
     $SPS_DATA u 1:3 w l lc rgb "#10b981" lw 2.2 title "Filtered Float64", \\
     $SPS_DATA u 1:6 w l dt 2 lc rgb "#2563eb" lw 1.6 title "ESP32-S3 12-bit RingMA"

# Panel 2: Kinetika Adsorpsi & Desorpsi (dy/dt)
set title "2. Kinetika Transien Sensor Gas (Laju dy/dt)"
set xlabel "{sc_d['x_title']}"
set ylabel "dy/dt"
plot $SPS_DATA u 1:5 w l lc rgb "#f59e0b" lw 1.8 title "Turunan Pertama dy/dt"

# Panel 3: Spektrum Daya (Skala Logaritmik)
set title "3. Evaluasi Spektral ({sp_d['y_title']}, Delta P_B = {sp_d['delta_pb_db']} dB)"
set xlabel "{sp_d['x_title']}"
set ylabel "{sp_d['y_title']}"
set logscale y
plot $SPS_SPEC u 1:2 w l lc rgb "#3b82f6" lw 1.5 title "Original", \\
     $SPS_SPEC u 1:3 w l lc rgb "#10b981" lw 2.0 title "Filtered"
unset logscale y

# Panel 4: Residu Penghalusan
set title "4. Residu Filter (Orig - Filtered; Bukan Bukti SNR!)"
set xlabel "{sc_d['x_title']}"
set ylabel "Residu"
plot $SPS_DATA u 1:4 w l lc rgb "#ef4444" lw 1.3 title "Residu"

unset multiplot
pause -1 "Tekan Enter untuk menutup jendela Gnuplot..."
"""


@lru_cache(maxsize=24)
def handle_chemometrics(dataset: str, record_key: str = "") -> dict:
    """Menghitung PCA 2D/3D (SVD), Loadings Sensor, dan Silhouette Coefficient lintas 8 dataset."""
    if dataset == "nh3h2":
        df = get_d1_df()
        fcols = [f"feature {i}" for i in range(1, 11)]
        rows, lbls, names = [], [], []
        for g_lbl, grp in df.groupby("Label"):
            ga, gb = float(grp["Gas A"].iloc[0]), float(grp["Gas B"].iloc[0])
            idx = np.linspace(0, len(grp) - 1, 9, dtype=int)
            sub = grp.iloc[idx]
            if ga == 180.0 and gb == 2.0:
                cat = "Anomali (180,2)"
            elif gb == 0.0:
                cat = "NH3 Murni"
            elif ga == 0.0:
                cat = "H2 Murni"
            elif abs(ga - gb) < 1e-6:
                cat = "Campuran Seimbang (1:1)"
            elif ga > gb:
                cat = "Dominan NH3"
            else:
                cat = "Dominan H2"
            for r_i, (_, row) in enumerate(sub.iterrows()):
                rows.append([float(row[c]) for c in fcols])
                lbls.append(cat)
                names.append(f"L#{int(g_lbl)}({ga:g},{gb:g})@{idx[r_i]}")
        pca = sc.compute_pca_svd(np.array(rows), lbls, fcols, names, max_points=315)
        pca["title"] = "PCA Kemometrika D1: 35 Campuran Gas NH3–H2 (10 Kanal Fitur)"
        pca["subtitle"] = "Pemisahan rezim konsentrasi NH3 murni, H2 murni, campuran 1:1, dan grup (180,2)."
        return pca

    if dataset == "beef":
        sheets = get_d2_sheets()
        sh = record_key if record_key in sheets else "1.Inside-Outside"
        df = sheets[sh]
        gcols = ["MQ135", "MQ136", "MQ137", "MQ138", "MQ2", "MQ3", "MQ4", "MQ5", "MQ6", "MQ8", "MQ9"]
        qmap = {1: "1: Excellent", 2: "2: Good", 3: "3: Acceptable", 4: "4: Spoiled"}
        idx = np.linspace(0, len(df) - 1, 260, dtype=int)
        sub = df.iloc[idx]
        X = sub[gcols].to_numpy(dtype=np.float64)
        lbls = [qmap.get(int(v), str(v)) if "Label" in sub.columns else "Trajectory" for v in (sub["Label"] if "Label" in sub.columns else np.ones(len(sub)))]
        names = [f"{sh} mnt-{int(m)}" for m in sub["Minute"]]
        pca = sc.compute_pca_svd(X, lbls, gcols, names, max_points=260)
        pca["title"] = f"PCA Lintasan Pembusukan D2 Beef ({sh}, 11 Sensor MQ)"
        pca["subtitle"] = "Lintasan ruang keadaan 2.220 menit melintasi kelas kualitas 1 (Excellent) hingga 4 (Spoiled)."
        return pca

    if dataset == "calibration":
        cal = [it for it in get_cal_index() if it["year"] != "0000"]
        # Ambil maks 8 file per bahan kimia agar seimbang & cepat (14 kimia x ~8 = ~112 rekaman)
        by_chem: dict[str, list[dict]] = {}
        for it in cal:
            by_chem.setdefault(it["chemical"], []).append(it)
        gcols = [f"G{i:02d}" for i in range(1, 40)]
        rows, lbls, names = [], [], []
        for chem, items in sorted(by_chem.items()):
            step = max(1, len(items) // 8)
            for it in items[::step][:8]:
                dfc = load_cal_file(it["filename"])
                avail_g = [c for c in gcols if c in dfc.columns]
                mat_c = dfc[avail_g].apply(pd.to_numeric, errors="coerce").replace(-9999, np.nan).dropna(how="all")
                if mat_c.empty:
                    continue
                # Gunakan respons tengah-puncak (persentil 85 dikurangi baseline awal)
                q85 = np.nanpercentile(mat_c.to_numpy(dtype=np.float64), 85, axis=0)
                base0 = np.nanmean(mat_c.iloc[:min(25, len(mat_c))].to_numpy(dtype=np.float64), axis=0)
                vec = np.nan_to_num(q85 - base0, nan=0.0)
                if len(vec) == len(gcols):
                    rows.append(vec)
                    lbls.append(CHEM_NAMES.get(chem, chem).split(" (")[0])
                    names.append(f"{it['day']} {it['stem']}")
        pca = sc.compute_pca_svd(np.array(rows), lbls, gcols, names, max_points=140)
        pca["title"] = "PCA & Koefisien Silhouette 14 Uap Kimia (39 Sensor Gas G01–G39)"
        pca["subtitle"] = "Replikasi langsung konsep paper sumber: evaluasi separabilitas klaster uap kimia berbasis Silhouette."
        return pca

    if dataset == "fruit":
        d3_idx = get_d3_calendar_index()
        fn = record_key if any(r["filename"] == record_key for r in d3_idx) else "as7263-nir-apple.csv"
        if not fn.startswith("as7263"):
            comm = fn.split("-")[-1].replace(".csv", "")
            cand = f"as7263-nir-{comm}.csv"
            if any(r["filename"] == cand for r in d3_idx):
                fn = cand
            else:
                fn = "as7263-nir-apple.csv"
        df = get_d3_csv(fn)
        parts = df["val_str"].astype(str).str.split(",", expand=True).apply(pd.to_numeric, errors="coerce")
        valid = parts.dropna()
        fcols = [f"NIR_ch{i+1}" for i in range(valid.shape[1])]
        lbl_col = "label" if "label" in df.columns else ("level" if "level" in df.columns else None)
        lbls = df.loc[valid.index, lbl_col].astype(str).tolist() if lbl_col else df.loc[valid.index, "sample_id"].astype(str).tolist()
        names = (df.loc[valid.index, "sample_id"].astype(str) + " " + df.loc[valid.index, "created_at"].astype(str).str.slice(0, 10)).tolist()
        pca = sc.compute_pca_svd(valid.to_numpy(dtype=np.float64), lbls, fcols, names, max_points=240)
        pca["title"] = f"PCA Spektral 6-Kanal Optik AS7263 ({fn})"
        pca["subtitle"] = "Pengelompokan tanda tangan spektral NIR berdasarkan label mutu/objek buah & sayur."
        return pca

    if dataset == "pork":
        p_idx = get_pork_index()
        gcols = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138"]
        step = max(1, len(p_idx) // 120)
        rows, lbls, names = [], [], []
        for it in p_idx[::step][:120]:
            dfp = load_pork_file(it["filename"])
            rows.append(dfp[gcols].mean(axis=0).to_numpy(dtype=np.float64))
            lbls.append(f"Kelas {it['cls']}")
            names.append(it["filename"])
        pca = sc.compute_pca_svd(np.array(rows), lbls, gcols, names, max_points=120)
        pca["title"] = "PCA Pemalsuan Daging Babi (8 Sensor MQ Tanpa Pencampuran Temp/RH)"
        pca["subtitle"] = "Vektor rata-rata 8 kanal MQ lintas 120 sampel rekaman (Temp_C & RH_pct dipisah sesuai guardrail)."
        return pca

    if dataset == "explosives":
        arr, elbls = get_explosives_data()
        gcols = ["MOX1", "MOX2", "MOX3", "MOX4", "MOX5", "MOX6"]
        step = max(1, arr.shape[0] // 180)
        rows, lbls, names = [], [], []
        for i in range(0, arr.shape[0], step):
            # Selisih puncak terhadap awal pada 6 kanal MOX
            seg = arr[i, :6, :].astype(np.float64)
            vec = np.max(seg, axis=1) - seg[:, 0]
            rows.append(vec)
            lbls.append(str(elbls[i]))
            names.append(f"Sample #{i:03d}")
        pca = sc.compute_pca_svd(np.array(rows), lbls, gcols, names, max_points=180)
        pca["title"] = "PCA Deteksi Bahan Peledak Campuran (6 Sensor MOX, Amplitudo Transien)"
        pca["subtitle"] = "Pemisahan respons puncak transien MOX1–MOX6 terhadap label kelas sampel."
        return pca

    if dataset == "polymer":
        df = get_polymer_df()
        cols = list(df.columns)
        idx = np.linspace(0, len(df) - 1, 260, dtype=int)
        sub = df.iloc[idx]
        hrs = idx * 30.0 / 3600.0
        lbls = [f"Kuarter {min(4, int(h // 8) + 1)} ({int(h//8)*8}-{min(32,(int(h//8)+1)*8)}j)" for h in hrs]
        names = [f"t={h:.2f} jam" for h in hrs]
        pca = sc.compute_pca_svd(sub.to_numpy(dtype=np.float64), lbls, cols, names, max_points=260)
        pca["title"] = "PCA Evolusi Drift & Siklus Uap 31.7 Jam (56 Kanal Polymer Array)"
        pca["subtitle"] = "Proyeksi 56 kanal interdigitated electrode melintasi 4 kuarter waktu eksperimen."
        return pca

    # staircase_ob
    arr_ob, lbls_ob = get_staircase_data()
    # Ringkas rata-rata 15 langkah tegangan per masing-masing dari 30 sensor MOS -> 30 fitur fisik
    X_30 = arr_ob.reshape(len(arr_ob), 30, 15).mean(axis=2)
    fcols = [f"MOS_{i:02d}" for i in range(1, 31)]
    lbls = [f"Odor {int(v)}" for v in lbls_ob]
    names = [f"Sampel #{i:02d}" for i in range(len(arr_ob))]
    pca = sc.compute_pca_svd(X_30, lbls, fcols, names, max_points=99)
    pca["title"] = "PCA Staircase Thermal Modulation Artificial OB (99 Sampel x 30 MOS)"
    pca["subtitle"] = "Klasifikasi kelas bau berdasarkan respons termal terintegrasi pada 30 kanal MOS."
    return pca


def handle_compare(qs: dict[str, list[str]]) -> dict:
    """Membandingkan dua rekaman (mis. Batch 2021 vs 2022, atau 2 potongan daging) secara berdampingan."""
    ds = str(qs.get("dataset", ["beef"])[0])
    rec1 = str(qs.get("rec1", [""])[0])
    rec2 = str(qs.get("rec2", [""])[0])
    ch = str(qs.get("ch", [""])[0])
    filt = str(qs.get("filter", ["ma"])[0])
    m_val = str(qs.get("M", ["21"])[0])
    base = str(qs.get("baseline", ["none"])[0])

    q1 = {"dataset": [ds], "record_key": [rec1], "ch_a": [ch], "filter": [filt], "M": [m_val], "baseline": [base]}
    q2 = {"dataset": [ds], "record_key": [rec2], "ch_a": [ch], "filter": [filt], "M": [m_val], "baseline": [base]}
    r1 = handle_explore(q1)
    r2 = handle_explore(q2)

    y1 = np.array(r1["signal_chart"]["filtered"], dtype=np.float64)
    y2 = np.array(r2["signal_chart"]["filtered"], dtype=np.float64)
    n_common = min(len(y1), len(y2), 400)
    if n_common >= 4:
        i1 = np.linspace(0, len(y1) - 1, n_common, dtype=int)
        i2 = np.linspace(0, len(y2) - 1, n_common, dtype=int)
        y1_a, y2_a = y1[i1], y2[i2]
        corr_12 = float(np.corrcoef(y1_a, y2_a)[0, 1]) if (np.std(y1_a) > 1e-12 and np.std(y2_a) > 1e-12) else 0.0
        rms_diff = float(np.sqrt(np.mean((y1_a - y2_a) ** 2)))
        mean_drift = float(np.mean(y2_a) - np.mean(y1_a))
        prog_x = [round(float(v), 2) for v in np.linspace(0.0, 100.0, n_common)]
    else:
        y1_a, y2_a = y1, y2
        corr_12, rms_diff, mean_drift = 0.0, 0.0, 0.0
        prog_x = list(range(len(y1_a)))

    return {
        "dataset": ds,
        "channel": r1["selectors"]["ch_a"],
        "rec1": {"key": rec1, "title": r1["title"], "kpis": r1["kpis"], "y": [round(float(v), 5) for v in y1_a], "spec": r1["spectrum_chart"]},
        "rec2": {"key": rec2, "title": r2["title"], "kpis": r2["kpis"], "y": [round(float(v), 5) for v in y2_a], "spec": r2["spectrum_chart"]},
        "progress_pct": prog_x,
        "comparison": {
            "shape_correlation": round(corr_12, 5),
            "mean_drift_2_minus_1": round(mean_drift, 5),
            "rms_difference": round(rms_diff, 5),
            "roughness_delta": round(r2["kpis"]["roughness_ratio"] - r1["kpis"]["roughness_ratio"], 4),
        },
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _send_bytes(self, payload: bytes, ctype: str, code: int = 200, extra_headers: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, obj: dict, code: int = 200) -> None:
        self._send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", code)

    def do_GET(self) -> None:
        global REQUEST_COUNT, LAST_ENDPOINT
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        with REQUEST_LOCK:
            REQUEST_COUNT += 1
            LAST_ENDPOINT = parsed.path
        try:
            if parsed.path in ("/", "/index.html"):
                self._send_bytes((DASH_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif parsed.path == "/snapshot.js":
                snap = DASH_DIR / "snapshot.js"
                self._send_bytes(snap.read_bytes() if snap.exists() else b"window.SPS_SNAPSHOT={};", "application/javascript; charset=utf-8")
            elif parsed.path == "/api/health":
                self._send_json({
                    "status": "online",
                    "version": "3.0.0",
                    "pid": os.getpid(),
                    "uptime_sec": round(time.time() - SERVER_BOOT_TS, 1),
                    "requests_served": REQUEST_COUNT,
                    "last_endpoint": LAST_ENDPOINT,
                    "python_version": sys.version.split()[0],
                    "archive_found": ARCHIVE_PATH.exists(),
                    "archive_files": len(get_zip_names()) if ARCHIVE_PATH.exists() else 0,
                })
            elif parsed.path == "/api/summary":
                self._send_json(get_static_summary())
            elif parsed.path == "/api/catalog":
                self._send_json(get_catalog())
            elif parsed.path == "/api/explore":
                self._send_json(handle_explore(qs))
            elif parsed.path == "/api/chemometrics":
                ds = qs.get("dataset", ["nh3h2"])[0]
                rk = qs.get("record_key", [""])[0]
                self._send_json(handle_chemometrics(ds, rk))
            elif parsed.path == "/api/compare":
                self._send_json(handle_compare(qs))
            elif parsed.path == "/api/calendar":
                ds = qs.get("dataset", ["calibration"])[0]
                yr = qs.get("year", ["all"])[0]
                mo = qs.get("month", ["all"])[0]
                self._send_json(handle_calendar(ds, yr, mo))
            elif parsed.path == "/api/export_csv":
                res = handle_explore(qs)
                sc_d = res["signal_chart"]
                kin_d = res.get("kinetics", {})
                dy = kin_d.get("dy_dt") or [0.0] * len(sc_d["x"])
                lines = [f"# {res['title']} | fs={res['audit']['fs']} | unit={res['audit']['freq_unit']}"]
                lines.append("x,label,raw_processed,filtered_main,residual,dy_dt")
                for i in range(len(sc_d["x"])):
                    dy_v = dy[i] if i < len(dy) else 0.0
                    lines.append(f"{sc_d['x'][i]},\"{sc_d['x_labels'][i]}\",{sc_d['raw'][i]},{sc_d['filtered'][i]},{sc_d['residual'][i]},{dy_v}")
                self._send_bytes("\n".join(lines).encode("utf-8"), "text/csv; charset=utf-8", 200, {"Content-Disposition": f"attachment; filename=\"sps_{res['dataset']}_export.csv\""})
            elif parsed.path == "/api/export_features_csv":
                res = handle_explore(qs)
                feats = res.get("multichannel", {}).get("channel_features", [])
                cols_f = ["channel", "y0", "peak_max", "peak_min", "delta_r", "rel_resp", "mean", "std", "roughness", "auc", "max_slope", "skewness", "kurtosis", "crest_factor"]
                lines = [",".join(cols_f)]
                for r in feats:
                    lines.append(",".join(str(r.get(c, "")) for c in cols_f))
                self._send_bytes("\n".join(lines).encode("utf-8"), "text/csv; charset=utf-8", 200, {"Content-Disposition": f"attachment; filename=\"enose_features_{res['dataset']}.csv\""})
            elif parsed.path == "/api/export_rust":
                res = handle_explore(qs)
                rust_code = build_rust_lut_snippet(res)
                self._send_bytes(rust_code.encode("utf-8"), "text/plain; charset=utf-8", 200, {"Content-Disposition": f"attachment; filename=\"esp32s3_enose_{res['dataset']}.rs\""})
            elif parsed.path == "/api/export_gnuplot":
                res = handle_explore(qs)
                gp_code = build_gnuplot_script(res)
                self._send_bytes(gp_code.encode("utf-8"), "text/plain; charset=utf-8", 200, {"Content-Disposition": f"attachment; filename=\"sps_{res['dataset']}_multiplot.gp\""})
            else:
                self._send_json({"error": "Not found"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)


def run_server(port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    url = f"http://127.0.0.1:{port}"
    print("=" * 68, flush=True)
    print(f" E-NOSE SPS COMMAND STUDIO v3.0 aktif di: {url} (PID={os.getpid()})", flush=True)
    print(" Tekan Ctrl+C atau tutup SPS_ENose_Studio.exe untuk berhenti.", flush=True)
    print("=" * 68, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    p_num = 8765
    for idx_a, arg in enumerate(sys.argv):
        if arg == "--port" and idx_a + 1 < len(sys.argv) and sys.argv[idx_a + 1].isdigit():
            p_num = int(sys.argv[idx_a + 1])
    run_server(port=p_num, open_browser="--no-browser" not in sys.argv)
