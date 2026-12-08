//! Implementasi algoritma DSP `no_std` (Zero-Heap) untuk ESP32-S3:
//! 1. Rekonstruksi Kuantisasi Fixed-Point `i16 -> f32`
//! 2. Filter Non-Linear Median Geser (`MedianFilter<K>`) penghapus spike ADC
//! 3. Filter Konvolusi FIR / Savitzky-Golay (`FirFilter<M>`) berbasis ring buffer
//! 4. Filter IIR Butterworth Orde-4 Direct Form II Transposed (`Df2tIirOrder4`)
//! 5. Algoritma Goertzel & FFT Radix-2 Cooley-Tukey iteratif

use core::f32::consts::PI;

/// Mengembalikan nilai fisis `f32` dari sampel terkuantisasi `i16` [-32767, 32767].
#[inline]
pub fn dequantize_i16(q: i16, scale_min: f32, scale_max: f32) -> f32 {
    let span = scale_max - scale_min;
    (((q as f32) + 32767.0) / 65534.0) * span + scale_min
}

/// Mengkuantisasi pembacaan sensor `f32` ke `i16` [-32767, 32767] untuk transmisi/penyimpanan hemat.
#[inline]
pub fn quantize_f32_to_i16(val: f32, scale_min: f32, scale_max: f32) -> i16 {
    let span = if (scale_max - scale_min).abs() < 1e-12 {
        1.0
    } else {
        scale_max - scale_min
    };
    let mut norm = (val - scale_min) / span;
    if norm < 0.0 {
        norm = 0.0;
    } else if norm > 1.0 {
        norm = 1.0;
    }
    let mapped = norm * 65534.0 - 32767.0;
    if mapped >= 0.0 {
        (mapped + 0.5) as i16
    } else {
        (mapped - 0.5) as i16
    }
}

/// Filter Median Geser tanpa alokasi heap (`K` ganjil, mis. `K = 7`).
/// Efektif menghapus dropout/spike impulsif ADC sebelum masuk ke filter linear.
#[derive(Clone, Debug)]
pub struct MedianFilter<const K: usize> {
    buf: [f32; K],
    head: usize,
    filled: bool,
}

impl<const K: usize> MedianFilter<K> {
    pub const fn new(init_val: f32) -> Self {
        Self {
            buf: [init_val; K],
            head: 0,
            filled: false,
        }
    }

    pub fn push(&mut self, x: f32) -> f32 {
        if !self.filled {
            self.buf = [x; K];
            self.filled = true;
        }
        self.buf[self.head] = x;
        self.head = (self.head + 1) % K;

        // Salin ke stack & lakukan insertion sort (sangat cepat untuk K <= 15 di Xtensa LX7)
        let mut sorted = self.buf;
        let mut i = 1;
        while i < K {
            let key = sorted[i];
            let mut j = i;
            while j > 0 && sorted[j - 1] > key {
                sorted[j] = sorted[j - 1];
                j -= 1;
            }
            sorted[j] = key;
            i += 1;
        }
        sorted[K / 2]
    }
}

/// Filter Konvolusi FIR / Savitzky-Golay real-time berbasis circular buffer `[f32; M]`.
#[derive(Clone, Debug)]
pub struct FirFilter<const M: usize> {
    coeffs: [f32; M],
    buf: [f32; M],
    head: usize,
    initialized: bool,
}

impl<const M: usize> FirFilter<M> {
    pub const fn new(coeffs: [f32; M]) -> Self {
        Self {
            coeffs,
            buf: [0.0; M],
            head: 0,
            initialized: false,
        }
    }

    pub fn update(&mut self, x: f32) -> f32 {
        if !self.initialized {
            self.buf = [x; M];
            self.initialized = true;
        }
        self.buf[self.head] = x;
        let mut acc = 0.0_f32;
        let mut k = 0;
        while k < M {
            let idx = (self.head + M - k) % M;
            acc += self.coeffs[k] * self.buf[idx];
            k += 1;
        }
        self.head = (self.head + 1) % M;
        acc
    }
}

/// Filter IIR Orde-4 Bentuk Langsung II Tertransposisi (Direct Form II Transposed / DF-II-T).
/// Hanya membutuhkan 4 register state `z[0..4]` per kanal sensor!
#[derive(Clone, Debug)]
pub struct Df2tIirOrder4 {
    b: [f32; 5],
    a: [f32; 5],
    z: [f32; 4],
    initialized: bool,
}

impl Df2tIirOrder4 {
    pub const fn new(b: [f32; 5], a: [f32; 5]) -> Self {
        Self {
            b,
            a,
            z: [0.0; 4],
            initialized: false,
        }
    }

    /// Mengatur state awal tunak (steady-state step input) agar tidak muncul transien di t = 0.
    pub fn reset_steady_state(&mut self, x0: f32) {
        // Jumlah kondisi tunak untuk filter lolos-rendah dengan penguatan DC = 1
        let mut z_ss = [0.0_f32; 4];
        z_ss[3] = self.b[4] - self.a[4];
        z_ss[2] = (self.b[3] - self.a[3]) + z_ss[3];
        z_ss[1] = (self.b[2] - self.a[2]) + z_ss[2];
        z_ss[0] = (self.b[1] - self.a[1]) + z_ss[1];
        self.z = [z_ss[0] * x0, z_ss[1] * x0, z_ss[2] * x0, z_ss[3] * x0];
        self.initialized = true;
    }

    #[inline]
    pub fn update(&mut self, x: f32) -> f32 {
        if !self.initialized {
            self.reset_steady_state(x);
        }
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x + self.z[1] - self.a[1] * y;
        self.z[1] = self.b[2] * x + self.z[2] - self.a[2] * y;
        self.z[2] = self.b[3] * x + self.z[3] - self.a[3] * y;
        self.z[3] = self.b[4] * x - self.a[4] * y;
        y
    }
}

/// Konvolusi linear langsung mode `Same` pada buffer statis (padanan `dsp.convolve` di Python).
pub fn convolve_same(x: &[f32], h: &[f32], out: &mut [f32]) {
    let n = x.len();
    let m = h.len();
    let half = (m - 1) / 2;
    for i in 0..n {
        let mut sum = 0.0_f32;
        for k in 0..m {
            let idx = (i + half) as isize - (k as isize);
            let sample = if idx < 0 {
                x[0]
            } else if (idx as usize) >= n {
                x[n - 1]
            } else {
                x[idx as usize]
            };
            sum += h[k] * sample;
        }
        out[i] = sum;
    }
}

/// Algoritma Goertzel O(N) untuk mengevaluasi magnitudo 1 bin DFT ke-`k_bin` di mikrokontroler.
/// Menggunakan pendekatan Taylor/trigonometri ringan atau koefisien `2*cos(2*pi*k/N)` yang dipra-hitung.
pub fn goertzel_power_precomputed(x: &[f32], coeff_2cos: f32) -> f32 {
    let mut s_prev = 0.0_f32;
    let mut s_prev2 = 0.0_f32;
    for &sample in x {
        let s = sample + coeff_2cos * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    s_prev2 * s_prev2 + s_prev * s_prev - coeff_2cos * s_prev * s_prev2
}

/// Bilangan kompleks ringan `no_std` untuk FFT Radix-2 di ESP32-S3.
#[derive(Copy, Clone, Debug)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

impl Complex32 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self { re: self.re - rhs.re, im: self.im - rhs.im }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub fn mag_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

/// Aproksimasi `sin` & `cos` cepat (Bhaskara/Minimax) agar FFT tetap bekerja pada `no_std` tanpa `libm`.
#[inline]
fn fast_sin_cos(mut rad: f32) -> (f32, f32) {
    let two_pi = 2.0 * PI;
    while rad > PI {
        rad -= two_pi;
    }
    while rad < -PI {
        rad += two_pi;
    }
    // Polinomial ganjil/genap presisi tinggi pada [-pi, pi]
    let sin_approx = {
        let b = 4.0 / PI;
        let c = -4.0 / (PI * PI);
        let y = b * rad + c * rad * rad.abs();
        0.225 * (y * y.abs() - y) + y
    };
    let mut cos_rad = rad + 0.5 * PI;
    if cos_rad > PI {
        cos_rad -= two_pi;
    }
    let cos_approx = {
        let b = 4.0 / PI;
        let c = -4.0 / (PI * PI);
        let y = b * cos_rad + c * cos_rad * cos_rad.abs();
        0.225 * (y * y.abs() - y) + y
    };
    (sin_approx, cos_approx)
}

/// FFT Radix-2 Cooley-Tukey iteratif in-place (`buf.len()` wajib pangkat dua, mis. 64, 128, 256, 512).
pub fn fft_radix2_inplace(buf: &mut [Complex32]) {
    let n = buf.len();
    if n <= 1 || (n & (n - 1)) != 0 {
        return;
    }
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            buf.swap(i, j);
        }
    }
    let mut size = 2;
    while size <= n {
        let half = size / 2;
        let angle_step = -2.0 * PI / (size as f32);
        let (ws_im, ws_re) = fast_sin_cos(angle_step);
        let w_step = Complex32 { re: ws_re, im: ws_im };

        let mut start = 0;
        while start < n {
            let mut w = Complex32 { re: 1.0, im: 0.0 };
            for k in 0..half {
                let u = buf[start + k];
                let t = buf[start + k + half].mul(w);
                buf[start + k] = u.add(t);
                buf[start + k + half] = u.sub(t);
                w = w.mul(w_step);
            }
            start += size;
        }
        size *= 2;
    }
}
