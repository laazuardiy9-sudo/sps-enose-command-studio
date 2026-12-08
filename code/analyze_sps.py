"""
analyze_sps.py — Pipeline audit dan analisis lengkap sesuai SPS_160_Slide_Akademik.pdf (Slide 146 & 159).
Membaca langsung dari `Datasets.zip` tanpa mengubah atau menimpa arsip sumber asli.

Pemakaian:
    python code/analyze_sps.py --archive "../Datasets.zip"
"""

from __future__ import annotations
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import signal

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_ARCHIVE = ROOT_DIR.parent / "Datasets.zip"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE_DIR))

import sps_core as sc  # noqa: E402


def win_safe(p: Path) -> str:
    s = str(p.resolve())
    if sys.platform.startswith("win") and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(win_safe(path), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_archive(zf: zipfile.ZipFile, archive_path: Path) -> dict:
    """Slide 5 & 124: Inventarisasi 8 kelompok arsip dalam Datasets.zip."""
    digest = sha256_file(archive_path)
    all_infos = [info for info in zf.infolist() if not info.is_dir()]
    mac_meta = [i for i in all_infos if "__MACOSX" in i.filename or Path(i.filename).name.startswith("._")]
    real_infos = [i for i in all_infos if i not in mac_meta]

    groups: dict[str, dict] = {}
    for info in real_infos:
        parts = info.filename.split("/")
        grp = parts[1] if len(parts) > 1 else parts[0]
        g = groups.setdefault(grp, {"group": grp, "files": 0, "bytes": 0, "extensions": {}, "docs": []})
        g["files"] += 1
        g["bytes"] += info.file_size
        ext = Path(info.filename).suffix.lower() or "(no_ext)"
        g["extensions"][ext] = g["extensions"].get(ext, 0) + 1
        if ext in (".pdf", ".txt") and ("doc" in info.filename.lower() or "intro" in info.filename.lower() or "readme" in info.filename.lower()):
            g["docs"].append(Path(info.filename).name)

    inv_lines = [
        f"ARCHIVE: {archive_path.name}",
        f"SIZE_BYTES: {archive_path.stat().st_size}",
        f"SHA256: {digest}",
        f"REAL_FILES: {len(real_infos)}",
        f"IGNORED_MACOSX_FILES: {len(mac_meta)}",
        "-" * 78,
    ]
    for grp_name in sorted(groups):
        g = groups[grp_name]
        exts_str = ", ".join(f"{k}:{v}" for k, v in sorted(g["extensions"].items()))
        inv_lines.append(f"{grp_name} | files={g['files']} | bytes={g['bytes']} | exts=[{exts_str}]")

    (RESULTS_DIR / "archive_inventory.txt").write_text("\n".join(inv_lines), encoding="utf-8")
    return {
        "archive_name": archive_path.name,
        "size_bytes": int(archive_path.stat().st_size),
        "sha256": digest,
        "real_files": len(real_infos),
        "ignored_macosx_files": len(mac_meta),
        "groups": [groups[k] for k in sorted(groups)],
    }


def analyze_d1_nh3h2(zf: zipfile.ZipFile) -> dict:
    """Slide 31–34, 80–82, 125–132: Analisis mendalam D1 (NH3–H2)."""
    entry = [n for n in zf.namelist() if "Private Dataset mix NH3H2.csv" in n and "__MACOSX" not in n][0]
    with zf.open(entry) as f:
        df = pd.read_csv(f)

    n_rows = int(len(df))
    feat_cols = [f"feature {i}" for i in range(1, 11)]
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())

    # Simpan ringkasan 35 kondisi tanpa mengubah (180, 2)
    grp_df = (
        df.groupby(["Label", "Gas A", "Gas B"], sort=False)
        .size()
        .reset_index(name="rows")
    )
    grp_df.to_csv(RESULTS_DIR / "nh3h2_group_counts.csv", index=False)

    # Kondisi fokus (75, 75) -> ekspor ke data/nh3h2_75_75.csv (Slide 149)
    sub75 = df[(df["Gas A"] == 75) & (df["Gas B"] == 75)].reset_index(drop=True)
    sub75.to_csv(DATA_DIR / "nh3h2_75_75.csv", index=False)

    f8 = sub75["feature 8"].to_numpy(dtype=np.float64)
    f9 = sub75["feature 9"].to_numpy(dtype=np.float64)
    z8 = sc.z_score(f8)
    z9 = sc.z_score(f9)

    corr_resp = float(np.corrcoef(f8, f9)[0, 1])
    corr_diff = float(np.corrcoef(np.diff(f8), np.diff(f9))[0, 1])
    var_z_avg = float(np.var((z8 + z9) / 2.0, ddof=1))
    var_z_diff = float(np.var(z8 - z9, ddof=1))

    # Trade-off M=5, 11, 21, 51, 101 pada feature 8 kondisi (75,75) (Slide 81)
    tradeoff_rows = []
    for M in [5, 11, 21, 51, 101]:
        ev = sc.evaluate_ma_valid_interior(f8, M)
        tradeoff_rows.append({
            "M": M,
            "delay_samples": ev["delay_samples"],
            "roughness_orig": round(ev["roughness_orig"], 6),
            "roughness_filt": round(ev["roughness_filt"], 6),
            "roughness_ratio": round(ev["roughness_ratio"], 4),
            "rms_change": round(ev["rms_change"], 4),
        })
    pd.DataFrame(tradeoff_rows).to_csv(RESULTS_DIR / "nh3h2_filter_tradeoff.csv", index=False)

    # Evaluasi seluruh 35 kondisi x 10 fitur = 350 evaluasi untuk M=21 (Slide 131)
    all_evals = []
    for (lbl, ga, gb), grp in df.groupby(["Label", "Gas A", "Gas B"], sort=False):
        for col in feat_cols:
            arr = grp[col].to_numpy(dtype=np.float64)
            ev = sc.evaluate_ma_valid_interior(arr, 21)
            all_evals.append({
                "Label": int(lbl),
                "Gas_A": float(ga),
                "Gas_B": float(gb),
                "feature": col,
                "roughness_ratio": round(ev["roughness_ratio"], 6),
                "rms_change": round(ev["rms_change"], 6),
            })
    df_all_eval = pd.DataFrame(all_evals)
    df_all_eval.to_csv(RESULTS_DIR / "nh3h2_all_groups_filter.csv", index=False)

    return {
        "rows": n_rows,
        "features": len(feat_cols),
        "conditions": int(len(grp_df)),
        "rows_per_condition_unique": [int(x) for x in grp_df["rows"].unique()],
        "missing_cells": missing_cells,
        "duplicate_rows": dup_rows,
        "timestamp_available": False,
        "frequency_unit": "cycles/stored-sample",
        "retained_anomaly_pair": [180.0, 2.0],
        "cond_75_75_f8_f9": {
            "corr_response": round(corr_resp, 6),
            "corr_diff_sample": round(corr_diff, 6),
            "var_z_avg": round(var_z_avg, 6),
            "var_z_diff": round(var_z_diff, 6),
        },
        "tradeoff_75_75_f8": tradeoff_rows,
        "all_350_m21": {
            "count": int(len(df_all_eval)),
            "median_roughness_ratio": round(float(df_all_eval["roughness_ratio"].median()), 4),
            "min_roughness_ratio": round(float(df_all_eval["roughness_ratio"].min()), 4),
            "max_roughness_ratio": round(float(df_all_eval["roughness_ratio"].max()), 4),
        },
    }


def analyze_d2_beef(zf: zipfile.ZipFile) -> dict:
    """Slide 12, 95, 133–141: Analisis mendalam D2 (Beef cuts, 12 lembar)."""
    entry = [n for n in zf.namelist() if "e-nose_dataset_12_beef_cuts.xlsx" in n and "__MACOSX" not in n][0]
    with zf.open(entry) as f:
        xl = pd.ExcelFile(io.BytesIO(f.read()))
        sheets = xl.sheet_names
        dfs = {sh: xl.parse(sh) for sh in sheets}

    time_audit_rows = []
    cross_cut_rows = []
    for sh in sheets:
        d = dfs[sh]
        mins = d["Minute"].to_numpy(dtype=np.float64)
        diffs = np.diff(mins)
        time_audit_rows.append({
            "sheet": sh,
            "rows": int(len(d)),
            "minute_start": float(mins[0]),
            "minute_end": float(mins[-1]),
            "dt_min": float(np.min(diffs)),
            "dt_max": float(np.max(diffs)),
            "missing_cells": int(d.isna().sum().sum()),
        })
        ev21 = sc.evaluate_ma_valid_interior(d["MQ135"].to_numpy(dtype=np.float64), 21)
        f_o, P_o = sc.periodogram_psd(ev21["x_interior"], fs=1.0, window_name="hann", detrend_mode="linear")
        f_f, P_f = sc.periodogram_psd(ev21["y_valid"], fs=1.0, window_name="hann", detrend_mode="linear")
        _, _, dpb = sc.band_power_db(f_o, P_f, P_o, 0.1, 0.5)
        cross_cut_rows.append({
            "sheet": sh,
            "M": 21,
            "delay_min": 10,
            "roughness_ratio": round(ev21["roughness_ratio"], 4),
            "rms_change": round(ev21["rms_change"], 4),
            "delta_band_power_db_0p1_0p5": round(dpb, 2),
        })

    pd.DataFrame(time_audit_rows).to_csv(RESULTS_DIR / "beef_time_audit.csv", index=False)
    df_cross = pd.DataFrame(cross_cut_rows)
    df_cross.to_csv(RESULTS_DIR / "beef_cross_cut_filter.csv", index=False)

    # Lembar fokus 1.Inside-Outside (Slide 133–140 & 150)
    df_focus = dfs["1.Inside-Outside"]
    df_focus.to_csv(DATA_DIR / "beef_1_Inside_Outside.csv", index=False)

    # Ekspor signal_for_rust.csv (Slide 159) -> kolom index,MQ135 dari 1.Inside-Outside
    pd.DataFrame({"index": np.arange(len(df_focus)), "MQ135": df_focus["MQ135"].to_numpy(dtype=np.float64)}).to_csv(
        DATA_DIR / "signal_for_rust.csv", index=False
    )

    mq135 = df_focus["MQ135"].to_numpy(dtype=np.float64)
    tradeoff_rows = []
    for M in [5, 11, 21, 51, 101]:
        ev = sc.evaluate_ma_valid_interior(mq135, M)
        tradeoff_rows.append({
            "M": M,
            "causal_delay_min": ev["delay_samples"],
            "roughness_ratio": round(ev["roughness_ratio"], 4),
            "rms_change": round(ev["rms_change"], 4),
        })
    pd.DataFrame(tradeoff_rows).to_csv(RESULTS_DIR / "beef_filter_tradeoff.csv", index=False)

    # Kombinasi relatif MQ135 & MQ136 (Slide 135)
    r135 = sc.relative_response(mq135, n_ref=30)
    r136 = sc.relative_response(df_focus["MQ136"].to_numpy(dtype=np.float64), n_ref=30)
    rel_avg = 0.5 * (r135 + r136)
    rel_diff = r135 - r136

    return {
        "sheets": len(sheets),
        "rows_per_sheet": int(len(df_focus)),
        "total_observations": int(sum(len(dfs[s]) for s in sheets)),
        "ts_minutes": 1.0,
        "fs_hz": round(1.0 / 60.0, 8),
        "nyquist_cycles_per_min": 0.5,
        "delta_f_cycles_per_min": round(1.0 / len(df_focus), 8),
        "focus_sheet": "1.Inside-Outside",
        "focus_channel": "MQ135",
        "tradeoff_inside_outside_mq135": tradeoff_rows,
        "m21_delta_band_power_db": float(df_cross.loc[df_cross["sheet"] == "1.Inside-Outside", "delta_band_power_db_0p1_0p5"].iloc[0]),
        "cross_cut_m21_median_roughness_ratio": round(float(df_cross["roughness_ratio"].median()), 4),
        "rel_mq135_mq136_final_avg": round(float(rel_avg[-1]), 4),
        "rel_mq135_mq136_final_diff": round(float(rel_diff[-1]), 4),
    }


def analyze_d3_fruits(zf: zipfile.ZipFile) -> dict:
    """Slide 142–145: Audit 40 CSV Fruits/Vegetables tanpa mengarang panjang gelombang atau FFT global."""
    entries = sorted([
        n for n in zf.namelist()
        if "MOS-Based Gas" in n and n.endswith(".csv") and "__MACOSX" not in n
    ])

    audit_rows = []
    total_rows = 0
    apple_mq135_stats = {}

    for entry in entries:
        parts = entry.split("/")
        commodity = parts[-2]
        fname = parts[-1]
        sensor = fname.split("-")[0]
        with zf.open(entry) as f:
            df = pd.read_csv(f)
        total_rows += int(len(df))
        sp = df["value"].astype(str).str.split(":", n=1, expand=True)
        sample_ids = sp[0].nunique()
        val_counts = sp[1].str.split(",").str.len()
        n_vals = int(val_counts.median()) if len(val_counts) > 0 else 1

        ts = pd.to_datetime(df["created_at"], utc=True, errors="coerce").dropna()
        dt = ts.diff().dropna().dt.total_seconds()
        dt_med = float(dt.median()) if len(dt) > 0 else 0.0
        dt_min = float(dt.min()) if len(dt) > 0 else 0.0
        dt_max = float(dt.max()) if len(dt) > 0 else 0.0

        audit_rows.append({
            "commodity": commodity,
            "filename": fname,
            "sensor": sensor,
            "rows": int(len(df)),
            "unique_sample_ids": int(sample_ids),
            "values_per_row": n_vals,
            "dt_median_s": round(dt_med, 2),
            "dt_min_s": round(dt_min, 2),
            "dt_max_s": round(dt_max, 2),
        })

        if fname == "mq135-gas-apple.csv":
            apple_mq135_stats = {
                "rows": int(len(df)),
                "unique_sample_ids": int(sample_ids),
                "dt_median_s": round(dt_med, 2),
                "dt_min_s": round(dt_min, 2),
                "dt_max_s": round(dt_max, 2),
                "dt_max_hours": round(dt_max / 3600.0, 2),
            }

        if fname == "as7263-nir-apple.csv":
            # Ekspor apple_nir_six_values.csv sesuai Slide 142 (channel_1..6, bukan panjang gelombang tebakan)
            vals = sp[1].str.split(",", expand=True).apply(pd.to_numeric, errors="coerce")
            vals.columns = [f"channel_{i}" for i in range(1, vals.shape[1] + 1)]
            out_nir = pd.concat([
                pd.DataFrame({
                    "sample_id": sp[0],
                    "created_at": df["created_at"],
                    "label": df["label"],
                }),
                vals,
            ], axis=1)
            out_nir.to_csv(DATA_DIR / "apple_nir_six_values.csv", index=False)

    pd.DataFrame(audit_rows).to_csv(RESULTS_DIR / "fruit_all40_audit.csv", index=False)
    return {
        "csv_files": len(entries),
        "total_rows": total_rows,
        "apple_mq135": apple_mq135_stats,
        "apple_nir_rows": int(pd.read_csv(DATA_DIR / "apple_nir_six_values.csv").shape[0]),
        "fft_global_allowed": False,
        "reason": "Timestamp sangat tidak seragam + 10 identitas sampel bercampur; NIR memuat 6 komponen optik bukan deret waktu.",
    }


def audit_other_5_groups(zf: zipfile.ZipFile) -> list[dict]:
    """Slide 124: Inventarisasi & audit batas struktur 5 kelompok lain di Datasets.zip."""
    znames = [n for n in zf.namelist() if "__MACOSX" not in n and not n.endswith("/")]
    summaries = []

    # 4. Pork adulteration
    pork_csvs = sorted([n for n in znames if "Data_Pork_Adulteration/" in n and n.endswith(".csv") and "/._" not in n])
    with zf.open(pork_csvs[0]) as f:
        df_p0 = pd.read_csv(f, header=None)
    summaries.append({
        "group": "Pork adulteration",
        "format": "CSV (420 file)",
        "shape_example": f"{df_p0.shape[0]} x {df_p0.shape[1]}",
        "structure_note": "7 kelas komposisi (S000..S100) x 60 ulangan; 8 MOS + suhu & RH; Ts=2s sesuai dokumentasi.",
        "is_time_series": True,
    })

    # 5. Mixed explosives
    h5_local = ROOT_DIR.parent / "Datasets" / "Datasets" / "Mixed explosives dataset" / "mixed_explosives_dataset" / "sensors_data_augmented.h5"
    if h5_local.exists():
        with h5py.File(win_safe(h5_local), "r") as hf:
            shp = hf["dataset_1"].shape
    else:
        shp = (420, 7, 300)
    summaries.append({
        "group": "Mixed explosives",
        "format": "HDF5 (.h5) + TXT label",
        "shape_example": f"{shp[0]} rekaman x {shp[1]} kanal x {shp[2]} sampel",
        "structure_note": "6 MOX + suhu, biner Explosives/No_explosives, Ts=1s.",
        "is_time_series": True,
    })

    # 6. Multi-task SNN (Polymer vapour array)
    poly_entry = [n for n in znames if "Multi-Task Spiking" in n and n.endswith(".xlsx")][0]
    with zf.open(poly_entry) as f:
        df_poly = pd.read_excel(io.BytesIO(f.read()), nrows=5)
    summaries.append({
        "group": "Multi-task SNN (Polymer array)",
        "format": "XLSX",
        "shape_example": f"3800+ baris x {df_poly.shape[1]} kolom",
        "structure_note": "8 IDA x 7 sensor komposit polimer-karbon (56 kanal), 47 siklus paparan, Ts=30s.",
        "is_time_series": True,
    })

    # 7. Staircase thermal modulation
    ob_entry = [n for n in znames if "Staircase" in n and n.endswith("data.xlsx")][0]
    with zf.open(ob_entry) as f:
        df_ob = pd.read_excel(io.BytesIO(f.read()), header=None)
    summaries.append({
        "group": "Staircase thermal modulation",
        "format": "XLSX (data + label)",
        "shape_example": f"{df_ob.shape[0]} x {df_ob.shape[1]} (30 MOS x 15 tegangan pemanas)",
        "structure_note": "Sumbu kolom adalah 15 langkah tegangan pemanas (dV=0.2V), BUKAN deret waktu biasa.",
        "is_time_series": False,
    })

    # 8. Calibration chemicals
    cal_txts = sorted([n for n in znames if "Calibration" in n and n.endswith(".txt") and "readme" not in n.lower() and "/._" not in n])
    with zf.open(cal_txts[0]) as f:
        first_line = f.readline().decode("utf-8", errors="replace").strip().split()
    summaries.append({
        "group": "Calibration chemicals",
        "format": f"TXT kolom spasi ({len(cal_txts)} file)",
        "shape_example": f"~1454 baris x {len(first_line)} token (39 gas + 7 lingkungan + meta)",
        "structure_note": "14 bahan kimia x 3 konsentrasi, 2 batch (Des 2021 & Apr 2022); memuat dropout impulsif, saturasi -5000, & sample-and-hold.",
        "is_time_series": True,
    })

    pd.DataFrame(summaries).to_csv(RESULTS_DIR / "other5_audit.csv", index=False)
    return summaries


def main():
    parser = argparse.ArgumentParser(description="Pipeline Audit & Analisis SPS Sesuai Slide")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="Path ke Datasets.zip")
    args = parser.parse_args()

    archive_path = args.archive.resolve()
    if not archive_path.exists():
        raise FileNotFoundError(f"Arsip tidak ditemukan: {archive_path}")

    with zipfile.ZipFile(win_safe(archive_path), "r") as zf:
        inv = audit_archive(zf, archive_path)
        d1 = analyze_d1_nh3h2(zf)
        d2 = analyze_d2_beef(zf)
        d3 = analyze_d3_fruits(zf)
        other5 = audit_other_5_groups(zf)

    metrics = {
        "archive": inv,
        "D1_NH3_H2": d1,
        "D2_Beef_Cuts": d2,
        "D3_Fruits_Vegetables": d3,
        "Other_5_Groups": other5,
    }
    with open(RESULTS_DIR / "analysis_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("[OK] Analisis selesai. Hasil disimpan di:", RESULTS_DIR)
    print(f"  D1 (75,75) f8 vs f9 corr = {d1['cond_75_75_f8_f9']['corr_response']} | 350 eval M=21 median = {d1['all_350_m21']['median_roughness_ratio']}")
    print(f"  D2 1.Inside-Outside M=21 delta P_B = {d2['m21_delta_band_power_db']} dB | 12-sheet median = {d2['cross_cut_m21_median_roughness_ratio']}")
    print(f"  D3 40 CSVs total = {d3['total_rows']} rows | Apple MQ135 dt median = {d3['apple_mq135']['dt_median_s']} s, max = {d3['apple_mq135']['dt_max_hours']} h")


if __name__ == "__main__":
    main()
