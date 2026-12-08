#![cfg_attr(not(feature = "std"), no_std)]
//! # Crate `rust_esp32s3_enose`
//! Pustaka Pengolahan Sinyal Digital (DSP) Electronic Nose berbasis `no_std` untuk **ESP32-S3**.
//! Seluruh komputasi dirancang menggunakan `f32` (memanfaatkan FPU hardware single-precision
//! Xtensa LX7 pada ESP32-S3) dan tabel referensi terkuantisasi `i16` di Flash ROM tanpa alokasi heap.

pub mod dsp;
pub mod esp32s3_firmware;
pub mod generated_lut;
