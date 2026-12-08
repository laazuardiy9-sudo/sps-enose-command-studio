"""
STEP 3/4 BRIDGE: Penangkap Data Akuisisi Ulang USB-Serial dari ESP32-S3 ke Berkas `.dat` GNUplot.
Contoh pemakaian saat ESP32-S3 terhubung ke USB:
    python capture_esp32_serial.py --port COM5 --baud 115200 --samples 301
"""

import argparse
import sys
import time
from pathlib import Path

OUT_DAT = Path(__file__).resolve().parent / "esp32_reacquired.dat"


def capture_from_serial(port: str, baud: int, max_samples: int):
    try:
        import serial  # pip install pyserial
    except ImportError:
        print("Paket 'pyserial' belum terpasang. Jalankan: pip install pyserial")
        sys.exit(1)

    print(f"[SERIAL] Membuka koneksi ke ESP32-S3 di {port} ({baud} bps)...")
    count = 0
    with serial.Serial(port, baud, timeout=2.0) as ser, open(OUT_DAT, "w", encoding="utf-8") as f:
        f.write(f"# Captured from ESP32-S3 ({port} @ {baud} bps) at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("# idx time_s raw_reacquired despiked_median filtered_butter4 ref_lut residual\n")
        f.flush()
        while count < max_samples:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line or raw_line.startswith("#"):
                continue
            parts = raw_line.split()
            if len(parts) >= 5:
                f.write(raw_line + "\n")
                f.flush()
                count += 1
                if count % 25 == 0:
                    print(f"  Terkumpul {count}/{max_samples} sampel...")
    print(f"[SELESAI] Data tersimpan di {OUT_DAT}. Jalankan GNUplot: gnuplot -p plot_enose_static.gp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ESP32-S3 Serial Logger untuk GNUplot")
    parser.add_argument("--port", default="COM5", help="Port serial ESP32-S3 (mis. COM5 atau /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate UART/USB-Serial")
    parser.add_argument("--samples", type=int, default=301, help="Jumlah sampel yang direkam")
    args = parser.parse_args()
    capture_from_serial(args.port, args.baud, args.samples)
