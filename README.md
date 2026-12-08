# SPS E-Nose Command Studio v3.0 — Multi-Dataset Signal Processing, Chemometrics PCA & ESP32-S3 HIL

**Penulis:** Muhammad Iqbal Lazuardi (NRP: `2042251073`)  
**Mata Kuliah:** Sistem Pengolahan Sinyal (SPS)  
**Basis Metodologi:** `SPS_160_Slide_Akademik.pdf` (Slide 1–160, termasuk 8 Guardrail Slide 156)  
**Akses Live Dashboard (GitHub Pages):** **[https://laazuardiy9-sudo.github.io/sps-enose-command-studio/](https://laazuardiy9-sudo.github.io/sps-enose-command-studio/)** *(otomatis aktif setelah publish ke GitHub Pages dari branch `main` folder `/docs`)*

---

## Ringkasan Eksekutif

Repositori ini mengimplementasikan pipeline analisis sinyal digital terpadu untuk **8 kelompok dataset Electronic Nose (`914` berkas nyata dalam arsip terverifikasi SHA-256)** dari tahap pra-pemrosesan Python, ekstraksi fitur kemometrika (**PCA + Koefisien Silhouette**), simulasi mikrokontroler **ESP32-S3 (`12-bit SAR ADC` + `Q15 EWMA` + `RingBufferMA<M>` integer $O(1)$)**, pembangkitan kode **Rust `#![no_std]`** & skrip **Gnuplot 5+**, hingga aplikasi kontrol desktop Windows **`.exe`** dan **Web Dashboard Live JS DSP** yang berjalan langsung di browser via **GitHub Pages**.

![Overview 8 Dataset E-Nose](report/figures/fig1_overview_8_datasets.png)

---

## Fitur Utama Dashboard (`docs/index.html` & `dashboard/server.py`)

1. **Tab 1 — Signal Lab & Osiloskop Streaming Real-Time:**
   - **10 Mesin Filter Digital:** `None`, `Moving Average FIR`, `Savitzky-Golay`, `Gaussian`, `EWMA O(1)`, `IIR Butterworth`, `IIR Bessel`, `IIR Notch`, `Median`, dan `Hampel (MAD)`.
   - **Duel Filter A vs B:** Membandingkan dua pipeline filter sekaligus pada sinyal domain waktu dan spektrum daya (`Roughness Ratio`, `RMS Change`, `Delta P_B`, dan `Delay Kausal`).
   - **Kinetika Transien ($\mathrm{d}y/\mathrm{d}t$, $\mathrm{d}^2y/\mathrm{d}t^2$) & Inspektor Arsitektur Filter** (`|H(f)| dB`, fasa terurai, respons impuls $h[n]$, dan step $s[n]$).
   - **Hierarki Waktu Adaptif Tanpa `N/A`:** Kalender real (`Tahun`, `Bulan`, `Tanggal`, `Jam 09:00–20:00` pada *Calibration 2021–2022* dan `2025 UTC` pada *D3 Fruits*), mode **`__ALL_TIMELINE__`** (tren lintas-tanggal), serta pengirisan fase/shift/blok adaptif pada seluruh 8 dataset.
2. **Tab 2 — Array E-Nose, Polar Radar & Kemometrika PCA:**
   - Proyeksi **2D PCA (SVD)** pada seluruh 8 dataset lengkap dengan **Silhouette Coefficient** & **Top Sensor Loadings**.
   - **Polar Radar "Odor Fingerprint"** (fase Baseline vs Puncak vs Akhir), **Matriks Korelasi Antar-Sensor** interaktif, serta **Ekstraksi 12 Fitur Fisik/Kinetik E-Nose** siap ekspor `.csv`.
3. **Tab 3 — Studio Komparasi Lintas-Waktu & Drift Antar-Batch:**
   - Mengukur korelasi bentuk ($r_{12}$), pergeseran *drift* rata-rata, selisih RMS, dan perbandingan spektrum antar-tahun (mis. *Ammonia Des 2021 vs Apr 2022*: $r_{12} = 0{,}94348$, drift $-16{,}97813$) maupun antar potongan daging sapi.
4. **Tab 4 — Kalender Pengukuran (Tahun / Bulan / Tanggal / Jam):**
   - Peta matriks **24 Hari $\times$ 14 Bahan Kimia** (*Calibration 2021–2022*), **55 Hari UTC** (*D3 Buah & Sayur*), dan garis waktu **37 Jam** (*D2 Beef*).
5. **Tab 5 — Simulator ESP32-S3 HIL, Rust `#![no_std]`, & Gnuplot 5+:**
   - Simulasi akurat kuantisasi 12-bit (`0..4095`), **Integer RingBufferMA**, **Q15 EWMA**, audit `SQNR`, jejak SRAM (% dari 512 KB), serta ekspor langsung file `.rs` dan skrip `.gp` mandiri (`$SPS_DATA`).
6. **Tab 6–8 — Audit 8 Dataset, Tabel Data, 9 Uji Sintetis & Guardrail Slide 156.**

---

## Ringkasan Hasil Terverifikasi

### A. 9 Uji Unit Sintetis & Analitis ([`code/test_sps.py`](code/test_sps.py) / [`results/python_tests.json`](results/python_tests.json))
| Pengujian Numerik | Galat Maks Absolut | Status |
| :--- | :---: | :---: |
| Konvolusi manual vs NumPy ($N=64, M=9$, seed=2026) | `4.44e-16` | LULUS |
| Konvolusi FFT ($L=128$) vs langsung | `1.78e-15` | LULUS |
| DFT langsung vs NumPy FFT ($N=64$) | `3.36e-13` | LULUS |
| DFT–IDFT roundtrip | `1.87e-14` | LULUS |
| Teorema Parseval (galat relatif) | `0.00e+00` | LULUS |
| Running sum $O(1)$ vs `lfilter` ($M=9$) | `4.44e-16` | LULUS |
| Skala amplitudo rFFT ($N=256$ Hann & $N=255$ Rect) | `4.44e-16` | LULUS |
| Periodogram PSD density vs `scipy.signal.periodogram` | `4.00e-15` | LULUS |
| Perkalian sinusoid $35\text{ Hz} \times 110\text{ Hz} \rightarrow 75\text{ \& }145\text{ Hz}$ | `7.77e-16` | LULUS |

### B. Audit 8 Kelompok Dataset ([`results/analysis_metrics.json`](results/analysis_metrics.json))
- **D1 NH$_3$--H$_2$ Mixture (`52.535` baris, `35` grup):** `feature 8` vs `feature 9` pada `(75,75)` berkorelasi $r = 0{,}998608$; median *roughness ratio* MA ($M=21$) di 350 evaluasi $= 0{,}8769$. Pasangan anomali `(180,2)` & `34` baris duplikat dipertahankan dan diaudit dalam satuan `cycles/stored-sample`.
- **D2 Beef Cuts (`12` lembar $\times$ `2.220` menit):** Pada `1.Inside-Outside MQ135` ($M=21$, 2.200 sampel interior valid), *roughness ratio* $= 0{,}0921$, delay kausal $= 10\text{ menit}$, RMS perubahan $= 0{,}2299$, dan $\Delta P_B = -24{,}73\text{ dB}$ pada pita $[0{,}1; 0{,}5]\text{ cycles/min}$. Median *roughness ratio* lintas 12 potongan daging $= 0{,}0905$.
- **D3 Fruits & Veg (`40` CSV, `18.174` baris, 2025 UTC):** Audit `dt` mengungkap jarak antar-sampel tidak seragam (*Apple MQ135* $\Delta t$ median $= 68{,}0\text{ s}$, maks $= 254.640{,}0\text{ s} = 70{,}73\text{ jam}$), sehingga FFT global dilarang dan objek/sesi dipisah.
- **Calibration (`419` TXT, 2021–2022), Pork (`420` CSV, $T_s=2\text{ s}$), Explosives (`420` HDF5, $T_s=1\text{ s}$), Polymer Array (`3.800+` baris, $T_s=30\text{ s}$), & Staircase OB (`99` $\times$ `30 MOS` $\times$ `15 V`, `cycles/Volt`).**

### C. Kepatuhan 8 Guardrail Metodologis (Slide 156)
1. **Tanpa Hz fiktif** pada dataset tanpa $T_s$ terverifikasi (*D1 NH3-H2* dan *Staircase Thermal OB*).
2. **Tidak mengklaim SNR penghalusan** pada data sensor nyata tanpa referensi bebas derau (hanya melaporkan *roughness ratio*, delay, RMS, dan $\Delta P_B$; nilai `SQNR` hanya dilaporkan khusus untuk simulasi kuantisasi SAR ADC 12-bit).
3. **Tanpa kebocoran batas** saat filtering antar-kondisi (divisualisasikan pada kontra-contoh D1).
4. **Status Rust transparan:** Karena kompilator `rustc`/`cargo` tidak terpasang pada lingkungan eksekusi saat ini (`rustc_found: false`), eksekusi lintas-bahasa dicatat sebagai `not_executed_no_compiler` di [`results/rust_verification.json`](results/rust_verification.json), sementara kode Rust dan `2.220` sampel referensi Python siap dikompilasi.

---

## Struktur Repositori

```text
sps_slide_project/
├── SPS_ENose_Studio.exe             # Aplikasi Desktop Control Center 64-bit (.NET WinForms)
├── AKTIFKAN_SPS_STUDIO.ps1          # Skrip PowerShell aktivator otomatis (.EXE + Server)
├── PUBLISH_TO_GITHUB.ps1            # Skrip publikasi otomatis ke GitHub + GitHub Pages
├── BUKA_DASHBOARD.bat               # Peluncur cepat Windows
├── requirements.txt                 # Dependensi Python (NumPy, SciPy, Pandas, Matplotlib, OpenPyXL, h5py)
├── code/
│   ├── sps_core.py                  # Mesin DSP, filter, PSD/rFFT/Welch, STFT, PCA/Silhouette, HIL
│   ├── test_sps.py                  # 9 Uji unit sintetis & benchmark DFT vs FFT
│   ├── analyze_sps.py               # Pipeline audit arsip Datasets.zip
│   ├── sps.rs                       # Implementasi Rust murni & 10 unit test
│   └── verify_rust_output.py        # Verifikator kontrak lintas-bahasa Python <-> Rust
├── dashboard/
│   ├── server.py                    # Backend REST API Python lokal (914 file on-demand)
│   ├── index.html                   # UI Command Studio v3.0 (8 Tab, Osiloskop, PCA, Radar, HIL)
│   ├── build_snapshot.py            # Generator snapshot.js & cermin otomatis ke docs/
│   └── snapshot.js                  # Snapshot data terverifikasi untuk mode statis/offline
├── docs/                            # Mirror GitHub Pages (index.html + snapshot.js)
├── desktop/SPS_ENose_Studio.cs      # Kode sumber C# aplikasi Windows .EXE
├── firmware_esp32s3/                # Crate Rust #![no_std] ESP32-S3 + LUT D2 terkuantisasi
├── gnuplot/                         # Skrip Gnuplot 5+ ($SPS_DATA) & capture serial Python
├── report/
│   ├── Laporan_SPS_ENose_2042251073.tex  # Laporan akademik LaTeX patuh Slide 156
│   └── figures/                     # 6 figur analisis resolusi tinggi (.png)
├── data/                            # Sampel CSV terisolasi hasil ekstraksi
└── results/                         # Log audit JSON & CSV terverifikasi
```

---

## Cara Menjalankan Secara Lokal

### Opsi 1 — Mode Web Langsung (Tanpa Instalasi)
Buka tautan **GitHub Pages** di bagian atas atau buka berkas [`docs/index.html`](docs/index.html) di browser. Mode ini otomatis memuat snapshot terverifikasi kedelapan dataset dan menjalankan mesin DSP/HIL interaktif secara penuh di JavaScript.

### Opsi 2 — Mode Studio Desktop Native (`.EXE` via PowerShell)
```powershell
pip install -r requirements.txt
powershell -NoProfile -ExecutionPolicy Bypass -File .\AKTIFKAN_SPS_STUDIO.ps1
```
*(Letakkan arsip `Datasets.zip` satu tingkat di atas folder ini apabila ingin menjelajah keseluruhan `914` berkas mentah secara on-demand.)*

### Opsi 3 — Pengujian Unit & Ekspor Plot Gnuplot / Rust
```powershell
python code/test_sps.py
python code/analyze_sps.py
gnuplot -p gnuplot/sps_beef_multiplot.gp
```

