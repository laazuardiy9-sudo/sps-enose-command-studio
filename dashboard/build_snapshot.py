"""Membuat dashboard/snapshot.js & mirror ke docs/ untuk GitHub Pages Live-DSP."""
import json
import shutil
import sys
from pathlib import Path

DASH_DIR = Path(__file__).resolve().parent
ROOT_DIR = DASH_DIR.parent
DOCS_DIR = ROOT_DIR / "docs"
sys.path.insert(0, str(DASH_DIR))

import server as srv  # noqa: E402


def build():
    cat = srv.get_catalog()
    summary = srv.get_static_summary()
    presets_data = {}
    for p in cat["presets"]:
        qs = {k: [str(v)] for k, v in p["params"].items()}
        qs["include_stft"] = ["1"]
        res = srv.handle_explore(qs)
        if p["params"].get("baseline", "none") != "none":
            qs_raw = {k: [str(v)] for k, v in p["params"].items()}
            qs_raw["baseline"] = ["none"]
            res_raw = srv.handle_explore(qs_raw)
            res["_raw_unscaled"] = res_raw["signal_chart"]["raw"]
        presets_data[p["id"]] = res

    # Precompute Multi-Date Calibration Timeline (__ALL_TIMELINE__) for GitHub Pages
    presets_data["cal_timeline"] = srv.handle_explore({
        "dataset": ["calibration"],
        "record_key": ["__ALL_TIMELINE__"],
        "ch_a": ["G01"],
        "ch_b": ["G06"],
        "filter": ["ma"],
        "M": ["5"],
        "include_stft": ["1"],
    })

    # Precompute 4 Cross-Time / Drift Comparisons for Tab 3 on GitHub Pages
    compares = {
        "cal_drift": srv.handle_compare({"dataset": ["calibration"], "rec1": ["20211210-anqi-100ppm-1.txt"], "rec2": ["20220426-anqi-100ppm-1.txt"], "ch": ["G01"], "baseline": ["none"]}),
        "beef_cuts": srv.handle_compare({"dataset": ["beef"], "rec1": ["1.Inside-Outside"], "rec2": ["4.Tenderloin"], "ch": ["MQ135"], "baseline": ["none"]}),
        "d1_anom": srv.handle_compare({"dataset": ["nh3h2"], "rec1": ["11"], "rec2": ["16"], "ch": ["feature 8"], "baseline": ["zscore"]}),
        "fruit_ab": srv.handle_compare({"dataset": ["fruit"], "rec1": ["mq135-gas-apple.csv"], "rec2": ["mq135-gas-banana.csv"], "ch": ["MQ135"], "baseline": ["none"]}),
    }

    cals = {
        "calibration": srv.handle_calendar("calibration"),
        "fruit": srv.handle_calendar("fruit"),
        "beef": srv.handle_calendar("beef"),
    }
    chemo = {ds_k: srv.handle_chemometrics(ds_k) for ds_k in cat["datasets"].keys()}

    snap = {
        "catalog": cat,
        "summary": summary,
        "presets_data": presets_data,
        "compares": compares,
        "calendars": cals,
        "chemometrics": chemo,
    }
    out = DASH_DIR / "snapshot.js"
    out.write_text("window.SPS_SNAPSHOT = " + json.dumps(snap) + ";\n", encoding="utf-8")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    idx_src = DASH_DIR / "index.html"
    if idx_src.exists():
        shutil.copy2(idx_src, DOCS_DIR / "index.html")
    shutil.copy2(out, DOCS_DIR / "snapshot.js")

    print(f"[OK] Snapshot v3 tersimpan: {out} ({out.stat().st_size / 1024:.1f} KB) & disalin ke {DOCS_DIR}")


if __name__ == "__main__":
    build()
