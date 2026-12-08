# ==============================================================================
# STEP 4A: Skrip GNUplot Statis (Resolusi Tinggi PNG + Jendela Interaktif)
# Jalankan dari folder `gnuplot`:
#   gnuplot -p plot_enose_static.gp
# ==============================================================================

set datafile commentschars "#"
set grid xtics ytics lw 0.8 lc rgb "#cbd5e1"
set key top right box opaque

# 1. Simpan ke PNG resolusi tinggi
set terminal pngcairo size 1280,760 enhanced font "Segoe UI,10"
set output "gnuplot_esp32_enose_result.png"

set multiplot layout 2,1 title "Akuisisi Ulang Sensor E-Nose pada ESP32-S3 (Rust DSP Engine -> GNUplot)" font ",13"

# Panel Atas: Perbandingan Sinyal
set ylabel "Respons Sensor (V / Rasio)"
set xlabel ""
plot "esp32_reacquired.dat" using 2:3 with lines lw 1.2 lc rgb "#94a3b8" title "Raw ADC ESP32-S3 (Derau + Spike)", \
     "esp32_reacquired.dat" using 2:4 with lines lw 1.4 lc rgb "#f59e0b" title "MedianFilter<7> (Despiked)", \
     "esp32_reacquired.dat" using 2:6 with lines lw 2.4 lc rgb "#059669" title "Referensi LUT Flash ROM (i16 -> f32)", \
     "esp32_reacquired.dat" using 2:5 with lines lw 1.8 dt 2 lc rgb "#dc2626" title "DF-II-T Butterworth Orde-4 (Real-Time)"

# Panel Bawah: Residu Pelacakan
set xlabel "Waktu Akuisisi (detik)"
set ylabel "Residu (Filtered - Ref)"
plot "esp32_reacquired.dat" using 2:7 with lines lw 1.4 lc rgb "#2563eb" title "Galat/Residu Akuisisi Ulang", \
     0 with lines lw 1.0 dt 3 lc rgb "#334155" notitle

unset multiplot
set output
print "Grafik GNUplot berhasil disimpan ke: gnuplot_esp32_enose_result.png"
