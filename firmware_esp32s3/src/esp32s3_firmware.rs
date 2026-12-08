//! # Modul Akuisisi Ulang ESP32-S3 (Rust Embedded -> Serial Stream -> GNUplot)
//!
//! Modul ini menyediakan struktur `EnoseAcquisitionNode` yang menggabungkan:
//! 1. Pembacaan profil referensi yang telah dioptimasi di Python (`generated_lut`).
//! 2. Pemfilteran *real-time* pembacaan ADC 12-bit ESP32-S3 (`0..4095` -> tegangan/rasio `Rs/R0`)
//!    menggunakan `MedianFilter<7>` + `Df2tIirOrder4` (Butterworth Orde-4).
//! 3. Pemformatan baris keluaran UART/USB-Serial untuk ditangkap langsung oleh **GNUplot**.
//!
//! ## Contoh Integrasi pada `main.rs` Firmware ESP32-S3 (`esp-idf-hal` / `esp-hal`)
//! ```rust,ignore
//! // Konfigurasi ADC1 pada GPIO1..GPIO8 ESP32-S3 untuk Larik Sensor MOS (MQ-2, MQ-4, MQ-135, dst.)
//! let mut node = EnoseAcquisitionNode::new_default();
//! let mut sample_idx: usize = 0;
//! loop {
//!     let raw_mv: u16 = adc1.read(&mut mq135_pin).unwrap();
//!     let sensor_val: f32 = (raw_mv as f32) / 1000.0; // Konversi mV -> Volt / Rasio
//!     let out = node.step_sample(sample_idx, sensor_val);
//!     // Format kolom spasi untuk GNUplot: time_s raw_sensor filtered_esp32 ref_lut residual
//!     println!("{:.3} {:.5} {:.5} {:.5} {:.5}",
//!         out.time_s, out.raw_val, out.filtered_val, out.ref_val, out.residual);
//!     sample_idx += 1;
//!     FreeRtos::delay_ms(out.period_ms);
//! }
//! ```

use crate::dsp::{dequantize_i16, Df2tIirOrder4, MedianFilter};
use crate::generated_lut::{
    IIR_BUTTER4_A, IIR_BUTTER4_B, NH3H2_CHANNELS, NH3H2_FS_HZ, NH3H2_I16_LUT, NH3H2_SAMPLES,
    NH3H2_SCALE_MAX, NH3H2_SCALE_MIN,
};

/// Hasil pemrosesan satu cuplikan waktu di ESP32-S3 yang dikirim ke port Serial untuk GNUplot.
#[derive(Copy, Clone, Debug)]
pub struct SerialTelemetryFrame {
    pub sample_idx: usize,
    pub time_s: f32,
    pub period_ms: u32,
    pub raw_val: f32,
    pub despiked_val: f32,
    pub filtered_val: f32,
    pub ref_val: f32,
    pub residual: f32,
}

/// Mesin pemroses sinyal real-time untuk satu kanal fokus pada ESP32-S3.
pub struct EnoseAcquisitionNode {
    median: MedianFilter<7>,
    iir: Df2tIirOrder4,
    focus_channel: usize,
    fs_hz: f32,
}

impl EnoseAcquisitionNode {
    pub fn new(focus_channel: usize) -> Self {
        let ch = if focus_channel < NH3H2_CHANNELS {
            focus_channel
        } else {
            0
        };
        Self {
            median: MedianFilter::<7>::new(1.0),
            iir: Df2tIirOrder4::new(IIR_BUTTER4_B, IIR_BUTTER4_A),
            focus_channel: ch,
            fs_hz: NH3H2_FS_HZ,
        }
    }

    pub fn new_default() -> Self {
        Self::new(4) // Kanal fokus: feature_5 / MQ135
    }

    /// Memproses satu sampel baru dari ADC ESP32-S3 dan membandingkannya dengan LUT Flash ROM.
    pub fn step_sample(&mut self, sample_idx: usize, raw_adc_val: f32) -> SerialTelemetryFrame {
        let lut_idx = sample_idx % NH3H2_SAMPLES;
        let q_ref = NH3H2_I16_LUT[lut_idx][self.focus_channel];
        let ref_val = dequantize_i16(q_ref, NH3H2_SCALE_MIN, NH3H2_SCALE_MAX);

        let despiked = self.median.push(raw_adc_val);
        let filtered = self.iir.update(despiked);
        let dt = 1.0 / self.fs_hz;

        SerialTelemetryFrame {
            sample_idx,
            time_s: (sample_idx as f32) * dt,
            period_ms: (dt * 1000.0) as u32,
            raw_val: raw_adc_val,
            despiked_val: despiked,
            filtered_val: filtered,
            ref_val,
            residual: filtered - ref_val,
        }
    }
}
