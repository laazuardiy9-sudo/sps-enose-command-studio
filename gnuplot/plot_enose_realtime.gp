# ==============================================================================
# STEP 4B: Skrip GNUplot Real-Time Live Streaming saat ESP32-S3 Mengirim Data
# Jalankan bersamaan dengan `capture_esp32_serial.py`:
#   gnuplot plot_enose_realtime.gp
# ==============================================================================

set datafile commentschars "#"
set title "LIVE MONITOR: Akuisisi Ulang E-Nose ESP32-S3 (Rust Real-Time Filter)" font ",12"
set xlabel "Waktu (detik)"
set ylabel "Respons Sensor"
set grid
set key top right

plot "esp32_reacquired.dat" using 2:3 with lines lw 1.0 lc rgb "#94a3b8" title "Raw ADC", \
     "esp32_reacquired.dat" using 2:6 with lines lw 2.0 lc rgb "#059669" title "Referensi LUT", \
     "esp32_reacquired.dat" using 2:5 with lines lw 1.8 lc rgb "#dc2626" title "Filtered ESP32-S3"

pause 0.5
reread
