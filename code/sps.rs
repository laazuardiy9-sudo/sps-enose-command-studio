//! sps.rs — Implementasi Rust mandiri tanpa dependency eksternal sesuai SPS_160_Slide_Akademik.pdf
//! (Slide 43, 75, 76, 115, 152, 153).
//!
//! Kompilasi & uji di sistem dengan toolchain Rust terpasang:
//!   rustc --edition=2021 --test code/sps.rs -o sps_tests && ./sps_tests
//!   rustc --edition=2021 -O code/sps.rs -o sps_rust && ./sps_rust data/signal_for_rust.csv

use std::env;
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};

pub fn combine_linear(x: &[f64], z: &[f64], a: f64, b: f64) -> Vec<f64> {
    assert_eq!(x.len(), z.len(), "Panjang array harus sama");
    assert!(!x.is_empty(), "Input tidak boleh kosong");
    x.iter().zip(z.iter()).map(|(&xi, &zi)| a * xi + b * zi).collect()
}

pub fn z_score(x: &[f64]) -> Vec<f64> {
    assert!(x.len() >= 2, "Minimal 2 sampel");
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = var.sqrt();
    if sd <= 1e-15 {
        return vec![0.0; x.len()];
    }
    x.iter().map(|&v| (v - mean) / sd).collect()
}

pub fn convolve_kernel(x: &[f64], h: &[f64]) -> Vec<f64> {
    assert!(!x.is_empty() && !h.is_empty(), "Input dan kernel tidak boleh kosong");
    let mut y = vec![0.0_f64; x.len() + h.len() - 1];
    for (i, &xi) in x.iter().enumerate() {
        for (j, &hj) in h.iter().enumerate() {
            y[i + j] += xi * hj;
        }
    }
    y
}

pub fn convolve_valid(x: &[f64], h: &[f64]) -> Vec<f64> {
    assert!(x.len() >= h.len(), "Panjang x harus >= panjang kernel h");
    let full = convolve_kernel(x, h);
    let m = h.len();
    full[(m - 1)..x.len()].to_vec()
}

pub struct RunningMean {
    buffer: Vec<f64>,
    position: usize,
    sum: f64,
}

impl RunningMean {
    pub fn new(m: usize) -> Self {
        assert!(m > 0, "Panjang jendela M harus positif");
        Self {
            buffer: vec![0.0; m],
            position: 0,
            sum: 0.0,
        }
    }

    pub fn update(&mut self, value: f64) -> f64 {
        self.sum += value - self.buffer[self.position];
        self.buffer[self.position] = value;
        self.position = (self.position + 1) % self.buffer.len();
        self.sum / (self.buffer.len() as f64)
    }
}

pub fn dft_kernel(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    assert!(n > 0, "Input tidak boleh kosong");
    let mut out = vec![(0.0_f64, 0.0_f64); n];
    for (k, bin) in out.iter_mut().enumerate() {
        for (j, &value) in x.iter().enumerate() {
            let p = -2.0 * PI * (k as f64) * (j as f64) / (n as f64);
            bin.0 += value * p.cos();
            bin.1 += value * p.sin();
        }
    }
    out
}

pub fn idft_kernel(x_freq: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let n = x_freq.len();
    assert!(n > 0, "Input tidak boleh kosong");
    let mut out = vec![(0.0_f64, 0.0_f64); n];
    for (j, sample) in out.iter_mut().enumerate() {
        for (k, &(re, im)) in x_freq.iter().enumerate() {
            let p = 2.0 * PI * (k as f64) * (j as f64) / (n as f64);
            sample.0 += re * p.cos() - im * p.sin();
            sample.1 += re * p.sin() + im * p.cos();
        }
        sample.0 /= n as f64;
        sample.1 /= n as f64;
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Pemakaian: {} <path_ke_signal_for_rust.csv> [output_csv]", args[0]);
        std::process::exit(1);
    }
    let in_path = &args[1];
    let out_path = if args.len() >= 3 {
        args[2].clone()
    } else {
        "results/rust_verified_output.csv".to_string()
    };

    let file = File::open(in_path).expect("Gagal membuka input CSV");
    let reader = BufReader::new(file);
    let mut sig = Vec::new();
    for line in reader.lines() {
        let l = line.expect("Gagal baca baris");
        let t = l.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("index") || t.starts_with("row") {
            continue;
        }
        let cols: Vec<&str> = t.split(',').collect();
        let val: f64 = cols[cols.len() - 1].trim().parse().expect("Gagal parse f64");
        sig.push(val);
    }

    let m = 21_usize;
    let kernel = vec![1.0 / (m as f64); m];
    let conv_full = convolve_kernel(&sig, &kernel);
    let conv_val = convolve_valid(&sig, &kernel);

    let mut rm = RunningMean::new(m);
    let causal: Vec<f64> = sig.iter().map(|&v| rm.update(v)).collect();

    let mut out = File::create(&out_path).expect("Gagal membuat file output");
    writeln!(out, "index,raw,causal_ma21,valid_ma21_or_nan,full_ma21_head").unwrap();
    let d = (m - 1) / 2;
    for i in 0..sig.len() {
        let val_str = if i >= d && (i - d) < conv_val.len() {
            format!("{:.12}", conv_val[i - d])
        } else {
            "NaN".to_string()
        };
        writeln!(
            out,
            "{},{:.12},{:.12},{},{:.12}",
            i, sig[i], causal[i], val_str, conv_full[i]
        )
        .unwrap();
    }
    println!("Rust memproses {} sampel -> {}", sig.len(), out_path);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn test_01_linear_add_sub() {
        let y = combine_linear(&[1.0, 2.0, 3.0], &[3.0, 1.0, -1.0], 1.0, 1.0);
        assert_eq!(y, vec![4.0, 3.0, 2.0]);
    }

    #[test]
    fn test_02_convolve_manual() {
        let y = convolve_kernel(&[1.0, 2.0, 3.0], &[1.0, -1.0, 2.0]);
        assert_eq!(y, vec![1.0, 1.0, 3.0, 1.0, 6.0]);
    }

    #[test]
    fn test_03_impulse_identity() {
        let x = [2.5, -1.0, 4.0, 0.5];
        let y = convolve_kernel(&x, &[1.0]);
        assert_eq!(y, x);
    }

    #[test]
    fn test_04_commutativity() {
        let a = [1.0, 2.0, -3.0, 4.0];
        let b = [0.5, -1.5, 2.0];
        let ab = convolve_kernel(&a, &b);
        let ba = convolve_kernel(&b, &a);
        for (u, v) in ab.iter().zip(ba.iter()) {
            assert!(approx(*u, *v, 1e-12));
        }
    }

    #[test]
    fn test_05_dc_gain_smoothing() {
        let h = [0.25, 0.5, 0.25];
        let x = [10.0; 8];
        let y = convolve_valid(&x, &h);
        for v in y {
            assert!(approx(v, 10.0, 1e-12));
        }
    }

    #[test]
    fn test_06_running_mean_vs_causal_conv() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let h = [1.0 / 3.0; 3];
        let full = convolve_kernel(&x, &h);
        let mut rm = RunningMean::new(3);
        let run: Vec<f64> = x.iter().map(|&v| rm.update(v)).collect();
        for i in 0..x.len() {
            assert!(approx(run[i], full[i], 1e-12));
        }
    }

    #[test]
    fn test_07_dft_4pt() {
        let out = dft_kernel(&[1.0, 0.0, -1.0, 0.0]);
        let expected = [(0.0, 0.0), (2.0, 0.0), (0.0, 0.0), (2.0, 0.0)];
        for ((r, im), (er, eim)) in out.iter().zip(expected.iter()) {
            assert!(approx(*r, *er, 1e-12) && approx(*im, *eim, 1e-12));
        }
    }

    #[test]
    fn test_08_dft_idft_roundtrip() {
        let x = [1.5, -0.5, 2.25, 3.0, -1.25, 0.75];
        let spec = dft_kernel(&x);
        let rec = idft_kernel(&spec);
        for (xi, (ri, imi)) in x.iter().zip(rec.iter()) {
            assert!(approx(*xi, *ri, 1e-11) && approx(0.0, *imi, 1e-11));
        }
    }

    #[test]
    fn test_09_parseval_energy() {
        let x = [1.0, -2.0, 3.0, 0.5, -1.5];
        let spec = dft_kernel(&x);
        let et: f64 = x.iter().map(|v| v * v).sum();
        let ef: f64 = spec.iter().map(|(r, im)| r * r + im * im).sum::<f64>() / (x.len() as f64);
        assert!(approx(et, ef, 1e-11));
    }

    #[test]
    fn test_10_zscore_zero_mean() {
        let z = z_score(&[10.0, 12.0, 14.0, 16.0]);
        let m: f64 = z.iter().sum::<f64>() / (z.len() as f64);
        assert!(approx(m, 0.0, 1e-12));
    }
}
