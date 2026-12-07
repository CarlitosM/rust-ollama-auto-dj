//! Streaming, dependency-free music analysis for decoded mono PCM.
//!
//! `TrackAnalyzer` intentionally keeps no source PCM after it has contributed
//! to an FFT frame.  The only audio buffer is the 2,048-sample overlap needed
//! to make the next frame; final decisions use the much smaller feature curve.

use std::fmt;

use crate::decode::{DecodedAudioInfo, TARGET_SAMPLE_RATE};

const FFT_SIZE: usize = 2_048;
const HOP_SIZE: usize = 512;
const SPECTRUM_BINS: usize = FFT_SIZE / 2 + 1;
const MIN_BPM: f32 = 60.0;
const MAX_BPM: f32 = 200.0;

/// A recoverable analyzer configuration or decode-data error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalyzeError {
    /// Analysis is calibrated for the decoder's fixed music-analysis rate.
    UnsupportedSampleRate { expected: u32, actual: u32 },
    /// The decoder metadata describes a different sample clock.
    SampleRateMismatch {
        analyzer_rate: u32,
        decoded_rate: u32,
    },
    /// The callback stream and decoder metadata disagree about its length.
    SampleCountMismatch { received: usize, decoded: usize },
}

impl fmt::Display for AnalyzeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSampleRate { expected, actual } => write!(
                f,
                "TrackAnalyzer requires {expected} Hz PCM, received {actual} Hz"
            ),
            Self::SampleRateMismatch {
                analyzer_rate,
                decoded_rate,
            } => write!(
                f,
                "analyzer was configured for {analyzer_rate} Hz but decoded metadata reports {decoded_rate} Hz"
            ),
            Self::SampleCountMismatch { received, decoded } => write!(
                f,
                "analyzer received {received} samples but decoded metadata reports {decoded}"
            ),
        }
    }
}

impl std::error::Error for AnalyzeError {}

/// A BPM estimate in the requested DJ tempo range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoEstimate {
    pub bpm: f32,
    pub confidence: f32,
}

/// A beat or downbeat timestamp.  Confidence reflects local onset support.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedEvent {
    pub time_secs: f64,
    pub confidence: f32,
}

/// The meters this first version can distinguish.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Meter {
    ThreeFour,
    FourFour,
}

impl Meter {
    pub fn beats_per_bar(self) -> usize {
        match self {
            Self::ThreeFour => 3,
            Self::FourFour => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ThreeFour => "3/4",
            Self::FourFour => "4/4",
        }
    }
}

/// A meter decision and its separation from competing bar hypotheses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeterEstimate {
    pub meter: Meter,
    pub confidence: f32,
}

/// Major and minor key modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyMode {
    Major,
    Minor,
}

impl KeyMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Major => "major",
            Self::Minor => "minor",
        }
    }
}

/// Global key estimate. `pitch_class` uses C = 0 through B = 11.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyEstimate {
    pub pitch_class: u8,
    pub mode: KeyMode,
    /// Canonical sharp spelling, such as `C# minor`.
    pub name: String,
    /// Standard DJ Camelot notation, such as `12A`.
    pub camelot: String,
    pub confidence: f32,
}

/// One normalized loudness value from the feature-frame curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyPoint {
    pub time_secs: f64,
    /// A robustly normalized value in the inclusive range 0..=1.
    pub value: f32,
}

/// The semantic type of a detected structural region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    Intro,
    Outro,
    Breakdown,
    Drop,
}

/// A time range in the track. Drops may have equal start and end times.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionMarker {
    pub kind: SectionKind,
    pub start_secs: f64,
    pub end_secs: f64,
    pub confidence: f32,
}

/// Compact per-frame spectral band distribution and vocal-band tonality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralFrame {
    pub time_secs: f64,
    /// Fraction of band power in 20..250 Hz.
    pub low_ratio: f32,
    /// Fraction of band power in 250..2,000 Hz.
    pub mid_ratio: f32,
    /// Fraction of band power in 2,000..8,000 Hz.
    pub high_ratio: f32,
    /// Fraction of band power in the 300..3,400 Hz vocal formant range.
    pub vocal_ratio: f32,
    /// Vocal-band spectral tonality (`1.0 - spectral_flatness`), in `0.0..=1.0`.
    pub vocal_tonality: f32,
    /// Normalized spectral-flux onset strength, in `0.0..=1.0`.
    pub onset: f32,
}

/// Offline decisions derived from streaming frame features.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackAnalysis {
    pub duration_secs: f64,
    pub bpm: Option<TempoEstimate>,
    pub beats: Vec<TimedEvent>,
    pub downbeats: Vec<TimedEvent>,
    pub meter: Option<MeterEstimate>,
    pub key: Option<KeyEstimate>,
    pub energy_curve: Vec<EnergyPoint>,
    pub spectral_frames: Vec<SpectralFrame>,
    pub intro: Option<SectionMarker>,
    pub outro: Option<SectionMarker>,
    pub breakdowns: Vec<SectionMarker>,
    pub drops: Vec<SectionMarker>,
}

#[derive(Debug, Clone, Copy)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    fn magnitude(self) -> f32 {
        self.re.mul_add(self.re, self.im * self.im).sqrt()
    }
}

#[derive(Debug, Clone)]
struct FeatureFrame {
    offset_samples: u64,
    rms: f32,
    low: f32,
    mid: f32,
    high: f32,
    vocal_power: f32,
    vocal_tonality: f32,
    flux: f32,
    chroma: [f32; 12],
}

impl FeatureFrame {
    fn time_secs(&self, sample_rate: u32) -> f64 {
        self.offset_samples as f64 / sample_rate as f64
    }
}

/// Incrementally extracts compact feature frames from mono PCM.
pub struct TrackAnalyzer {
    sample_rate: u32,
    received_samples: usize,
    next_frame_offset: u64,
    // Never contains more than one analysis window. It is retained only to
    // bridge arbitrary callback chunk boundaries.
    overlap: Vec<f32>,
    previous_spectrum: Vec<f32>,
    frames: Vec<FeatureFrame>,
}

impl TrackAnalyzer {
    /// Creates an analyzer for the decoder's fixed 22,050 Hz output stream.
    pub fn new(sample_rate: u32) -> Result<Self, AnalyzeError> {
        if sample_rate != TARGET_SAMPLE_RATE {
            return Err(AnalyzeError::UnsupportedSampleRate {
                expected: TARGET_SAMPLE_RATE,
                actual: sample_rate,
            });
        }

        Ok(Self {
            sample_rate,
            received_samples: 0,
            next_frame_offset: 0,
            overlap: Vec::with_capacity(FFT_SIZE),
            previous_spectrum: vec![0.0; SPECTRUM_BINS],
            frames: Vec::new(),
        })
    }

    /// Adds another decoded PCM chunk. Arbitrary chunk boundaries produce the
    /// same feature frames and final result as a single chunk.
    pub fn push_samples(&mut self, mono: &[f32]) {
        self.received_samples = self.received_samples.saturating_add(mono.len());
        let mut source = mono;

        while !source.is_empty() {
            let capacity = FFT_SIZE - self.overlap.len();
            let take = capacity.min(source.len());
            self.overlap.extend(
                source[..take]
                    .iter()
                    .map(|sample| if sample.is_finite() { *sample } else { 0.0 }),
            );
            source = &source[take..];

            if self.overlap.len() == FFT_SIZE {
                self.process_frame();
                self.overlap.drain(..HOP_SIZE);
                self.next_frame_offset += HOP_SIZE as u64;
            }
        }
    }

    /// Validates the decode metadata and converts the collected features into
    /// advisory musical and structural estimates.
    pub fn finish(self, decoded: &DecodedAudioInfo) -> Result<TrackAnalysis, AnalyzeError> {
        if decoded.sample_rate != self.sample_rate {
            return Err(AnalyzeError::SampleRateMismatch {
                analyzer_rate: self.sample_rate,
                decoded_rate: decoded.sample_rate,
            });
        }
        if decoded.sample_count != self.received_samples {
            return Err(AnalyzeError::SampleCountMismatch {
                received: self.received_samples,
                decoded: decoded.sample_count,
            });
        }

        let duration_secs = decoded.sample_count as f64 / self.sample_rate as f64;
        let onsets = normalized_onsets(&self.frames);
        let bpm = estimate_tempo(&onsets, self.sample_rate);
        let beats = bpm
            .map(|tempo| {
                build_beat_grid(
                    &self.frames,
                    &onsets,
                    tempo,
                    duration_secs,
                    self.sample_rate,
                )
            })
            .unwrap_or_default();
        let meter_decision = infer_meter(&self.frames, &onsets, &beats, self.sample_rate);
        let downbeats = meter_decision
            .map(|(estimate, phase)| select_downbeats(&beats, estimate, phase))
            .unwrap_or_default();
        let meter = meter_decision.map(|(estimate, _)| estimate);
        let key = estimate_key(&self.frames);
        let energy_curve = make_energy_curve(&self.frames, self.sample_rate);
        let spectral_frames = make_spectral_frames(&self.frames, &onsets, self.sample_rate);
        let (intro, outro, breakdowns, drops) =
            detect_structure(&energy_curve, &onsets, duration_secs, self.sample_rate);

        Ok(TrackAnalysis {
            duration_secs,
            bpm,
            beats,
            downbeats,
            meter,
            key,
            energy_curve,
            spectral_frames,
            intro,
            outro,
            breakdowns,
            drops,
        })
    }

    fn process_frame(&mut self) {
        debug_assert_eq!(self.overlap.len(), FFT_SIZE);
        let mut values = vec![Complex::ZERO; FFT_SIZE];
        let mut sum_squares = 0.0f32;
        for (index, (&sample, value)) in self.overlap.iter().zip(&mut values).enumerate() {
            sum_squares += sample * sample;
            let phase = std::f32::consts::TAU * index as f32 / (FFT_SIZE - 1) as f32;
            let hann = 0.5 - 0.5 * phase.cos();
            value.re = sample * hann;
        }
        fft_in_place(&mut values);

        let mut low = 0.0f32;
        let mut mid = 0.0f32;
        let mut high = 0.0f32;
        let mut vocal_power = 0.0f64;
        let mut vocal_log_power_sum = 0.0f64;
        let mut vocal_bin_count = 0usize;
        let mut flux = 0.0f32;
        let mut chroma = [0.0f32; 12];
        // The spectrum history starts empty, so the first frame would otherwise
        // look like an onset as large as the whole spectrum and scale every
        // later onset down. Seed the history and leave that frame's flux at 0.
        let record_flux = !self.frames.is_empty();
        for (bin, value) in values.iter().take(SPECTRUM_BINS).enumerate() {
            let magnitude = value.magnitude();
            let power = magnitude * magnitude;
            let frequency = bin as f32 * self.sample_rate as f32 / FFT_SIZE as f32;
            if (20.0..250.0).contains(&frequency) {
                low += power;
            } else if (250.0..2_000.0).contains(&frequency) {
                mid += power;
            } else if (2_000.0..8_000.0).contains(&frequency) {
                high += power;
            }
            if (300.0..3_400.0).contains(&frequency) {
                let p = f64::from(power);
                vocal_power += p;
                vocal_log_power_sum += p.max(1e-20).ln();
                vocal_bin_count += 1;
            }
            if record_flux {
                flux += (magnitude - self.previous_spectrum[bin]).max(0.0);
            }
            self.previous_spectrum[bin] = magnitude;

            if (55.0..=5_000.0).contains(&frequency) && power.is_finite() {
                let midi = 69.0 + 12.0 * (frequency / 440.0).log2();
                let pitch_class = midi.round().rem_euclid(12.0) as usize;
                chroma[pitch_class] += power;
            }
        }

        let vocal_tonality = if vocal_bin_count > 0 && vocal_power > 1e-12 {
            let arithmetic_mean = vocal_power / vocal_bin_count as f64;
            let geometric_mean = (vocal_log_power_sum / vocal_bin_count as f64).exp();
            let flatness = (geometric_mean / arithmetic_mean).clamp(0.0, 1.0);
            (1.0 - flatness) as f32
        } else {
            0.0
        };

        self.frames.push(FeatureFrame {
            offset_samples: self.next_frame_offset,
            rms: (sum_squares / FFT_SIZE as f32).sqrt(),
            low,
            mid,
            high,
            vocal_power: vocal_power as f32,
            vocal_tonality,
            flux,
            chroma,
        });
    }
}

/// An in-place radix-2 Cooley-Tukey FFT. The forward transform uses the usual
/// negative phase convention; callers use magnitudes, so no scaling is needed.
fn fft_in_place(values: &mut [Complex]) {
    let length = values.len();
    debug_assert!(length.is_power_of_two());

    let mut reversed = 0usize;
    for index in 1..length {
        let mut bit = length >> 1;
        while reversed & bit != 0 {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed ^= bit;
        if index < reversed {
            values.swap(index, reversed);
        }
    }

    let mut size = 2usize;
    while size <= length {
        let half = size / 2;
        let theta = -std::f32::consts::TAU / size as f32;
        let step = Complex {
            re: theta.cos(),
            im: theta.sin(),
        };
        for block_start in (0..length).step_by(size) {
            let mut twiddle = Complex { re: 1.0, im: 0.0 };
            for index in 0..half {
                let even = values[block_start + index];
                let odd_input = values[block_start + index + half];
                let odd = Complex {
                    re: twiddle.re.mul_add(odd_input.re, -twiddle.im * odd_input.im),
                    im: twiddle.re.mul_add(odd_input.im, twiddle.im * odd_input.re),
                };
                values[block_start + index] = Complex {
                    re: even.re + odd.re,
                    im: even.im + odd.im,
                };
                values[block_start + index + half] = Complex {
                    re: even.re - odd.re,
                    im: even.im - odd.im,
                };
                twiddle = Complex {
                    re: twiddle.re.mul_add(step.re, -twiddle.im * step.im),
                    im: twiddle.re.mul_add(step.im, twiddle.im * step.re),
                };
            }
        }
        size *= 2;
    }
}

fn normalized_onsets(frames: &[FeatureFrame]) -> Vec<f32> {
    let maximum = frames
        .iter()
        .map(|frame| frame.flux)
        .filter(|value| value.is_finite())
        .fold(0.0f32, f32::max);
    if maximum <= 1e-9 {
        return vec![0.0; frames.len()];
    }
    frames
        .iter()
        .map(|frame| (frame.flux / maximum).clamp(0.0, 1.0))
        .collect()
}

fn estimate_tempo(onsets: &[f32], sample_rate: u32) -> Option<TempoEstimate> {
    let frame_rate = sample_rate as f32 / HOP_SIZE as f32;
    let minimum_lag = (frame_rate * 60.0 / MAX_BPM).ceil() as usize;
    let maximum_lag = (frame_rate * 60.0 / MIN_BPM).floor() as usize;
    if onsets.len() < maximum_lag.saturating_mul(2) {
        return None;
    }

    let total_energy: f32 = onsets.iter().map(|value| value * value).sum();
    if total_energy < 1e-5 {
        return None;
    }

    let mut scores = vec![0.0f32; maximum_lag + 1];
    for lag in minimum_lag..=maximum_lag {
        let product: f32 = onsets[lag..]
            .iter()
            .zip(&onsets[..onsets.len() - lag])
            .map(|(later, earlier)| later * earlier)
            .sum();
        scores[lag] = product / total_energy;
    }

    let raw_best_score = (minimum_lag..=maximum_lag)
        .map(|lag| scores[lag])
        .fold(0.0f32, f32::max);
    // Autocorrelation is deliberately ambiguous between a pulse period and
    // its multiples. Adjacent onset-peak spacing resolves that half/double
    // ambiguity while autocorrelation remains the primary estimate.
    let peaks = onset_peaks(onsets, frame_rate);
    let mut blended = vec![0.0f32; maximum_lag + 1];
    for lag in minimum_lag..=maximum_lag {
        let autocorrelation = scores[lag] / raw_best_score.max(1e-9);
        let spacing_support = peak_spacing_support(&peaks, lag as f32);
        blended[lag] = 0.55 * autocorrelation + 0.45 * spacing_support;
    }
    let (best_lag, best_score) = (minimum_lag..=maximum_lag)
        .map(|lag| (lag, blended[lag]))
        .max_by(|left, right| left.1.total_cmp(&right.1))?;
    if best_score < 0.06 {
        return None;
    }

    let nearby_exclusion = 1usize;
    let runner_up = (minimum_lag..=maximum_lag)
        .filter(|lag| lag.abs_diff(best_lag) > nearby_exclusion)
        .map(|lag| blended[lag])
        .fold(0.0f32, f32::max);
    // Refine the lag that the blended score actually selected. Raw
    // autocorrelation neighbors can sit on a different peak.
    let refinement = if best_lag > minimum_lag && best_lag < maximum_lag {
        let left = blended[best_lag - 1];
        let center = blended[best_lag];
        let right = blended[best_lag + 1];
        let denominator = left - 2.0 * center + right;
        if center >= left && center >= right && denominator.abs() > 1e-6 {
            (0.5 * (left - right) / denominator).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let lag = best_lag as f32 + refinement;
    let bpm = (60.0 * frame_rate / lag).clamp(MIN_BPM, MAX_BPM);
    let separation = ((best_score - runner_up) / best_score.max(1e-6)).clamp(0.0, 1.0);
    let confidence = (0.55 * scores[best_lag] + 0.45 * separation).clamp(0.0, 1.0);

    Some(TempoEstimate { bpm, confidence })
}

fn onset_peaks(onsets: &[f32], frame_rate: f32) -> Vec<usize> {
    let minimum_gap = (frame_rate * 0.15).ceil() as usize;
    let mut peaks = Vec::new();
    for index in 1..onsets.len().saturating_sub(1) {
        if onsets[index] < 0.12
            || onsets[index] < onsets[index - 1]
            || onsets[index] < onsets[index + 1]
        {
            continue;
        }
        if let Some(&previous) = peaks.last() {
            if index - previous < minimum_gap {
                if onsets[index] > onsets[previous] {
                    peaks.pop();
                    peaks.push(index);
                }
                continue;
            }
        }
        peaks.push(index);
    }
    peaks
}

fn peak_spacing_support(peaks: &[usize], lag: f32) -> f32 {
    if peaks.len() < 2 {
        return 0.0;
    }
    let tolerance = (lag * 0.20).max(1.5);
    peaks
        .windows(2)
        .map(|pair| {
            let distance = (pair[1] - pair[0]) as f32;
            (1.0 - (distance - lag).abs() / tolerance).clamp(0.0, 1.0)
        })
        .sum::<f32>()
        / (peaks.len() - 1) as f32
}

fn build_beat_grid(
    frames: &[FeatureFrame],
    onsets: &[f32],
    tempo: TempoEstimate,
    duration_secs: f64,
    sample_rate: u32,
) -> Vec<TimedEvent> {
    let frame_rate = sample_rate as f32 / HOP_SIZE as f32;
    let interval_frames = frame_rate * 60.0 / tempo.bpm;
    let peaks = onset_peaks(onsets, frame_rate);
    if peaks.len() < 3 {
        return Vec::new();
    }

    let mut score = vec![0.0f32; peaks.len()];
    let mut previous = vec![None; peaks.len()];
    let tolerance = (interval_frames * 0.30).max(1.5);
    for current in 0..peaks.len() {
        score[current] = onsets[peaks[current]];
        for candidate in (0..current).rev() {
            let distance = (peaks[current] - peaks[candidate]) as f32;
            if distance > interval_frames + tolerance {
                break;
            }
            if distance < interval_frames - tolerance {
                continue;
            }
            let timing_penalty = ((distance - interval_frames) / tolerance).powi(2) * 0.8;
            let candidate_score = score[candidate] + onsets[peaks[current]] - timing_penalty;
            if candidate_score > score[current] {
                score[current] = candidate_score;
                previous[current] = Some(candidate);
            }
        }
    }

    let mut best = score
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .expect("non-empty peak list");
    let mut path = Vec::new();
    loop {
        path.push(peaks[best]);
        if let Some(next) = previous[best] {
            best = next;
        } else {
            break;
        }
    }
    path.reverse();
    if path.len() < 3 {
        return Vec::new();
    }

    let period = 60.0 / tempo.bpm as f64;
    let peak_offsets: Vec<f64> = path
        .iter()
        .map(|&index| frames[index].time_secs(sample_rate).rem_euclid(period))
        .collect();
    let mut beats = Vec::new();
    let mut time = circular_median(&peak_offsets, period);
    while time < duration_secs {
        let frame_index = ((time * sample_rate as f64 / HOP_SIZE as f64).round() as usize)
            .min(onsets.len().saturating_sub(1));
        let local_onset = nearby_max(onsets, frame_index, 1);
        beats.push(TimedEvent {
            time_secs: time.max(0.0),
            confidence: (tempo.confidence * (0.55 + 0.45 * local_onset)).clamp(0.0, 1.0),
        });
        time += period;
    }
    beats
}

/// Median of phases on a circle of circumference `period`.
///
/// A linear median of `time mod period` flips when a cluster straddles 0.
/// Unwrapping across the largest gap keeps that cluster contiguous.
fn circular_median(offsets: &[f64], period: f64) -> f64 {
    if offsets.is_empty() || !(period.is_finite() && period > 0.0) {
        return 0.0;
    }
    let mut sorted: Vec<f64> = offsets
        .iter()
        .copied()
        .map(|offset| offset.rem_euclid(period))
        .collect();
    sorted.sort_by(|left, right| left.total_cmp(right));
    let count = sorted.len();
    let mut largest_gap = 0.0;
    let mut cluster_start = 0usize;
    for index in 0..count {
        let next = if index + 1 == count {
            sorted[0] + period
        } else {
            sorted[index + 1]
        };
        let gap = next - sorted[index];
        if gap > largest_gap {
            largest_gap = gap;
            cluster_start = (index + 1) % count;
        }
    }
    let mut unwrapped = Vec::with_capacity(count);
    for step in 0..count {
        let index = (cluster_start + step) % count;
        let mut value = sorted[index];
        if index < cluster_start {
            value += period;
        }
        unwrapped.push(value);
    }
    unwrapped[count / 2].rem_euclid(period)
}

fn nearby_max(values: &[f32], center: usize, radius: usize) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let start = center.saturating_sub(radius);
    let end = (center + radius + 1).min(values.len());
    values[start..end].iter().copied().fold(0.0, f32::max)
}

fn infer_meter(
    frames: &[FeatureFrame],
    onsets: &[f32],
    beats: &[TimedEvent],
    sample_rate: u32,
) -> Option<(MeterEstimate, usize)> {
    if beats.len() < 9 || frames.is_empty() {
        return None;
    }
    let maximum_low = frames.iter().map(|frame| frame.low).fold(0.0f32, f32::max);
    let maximum_rms = frames.iter().map(|frame| frame.rms).fold(0.0f32, f32::max);
    if maximum_low <= 1e-9 && maximum_rms <= 1e-9 {
        return None;
    }

    let accents: Vec<f32> = beats
        .iter()
        .map(|beat| {
            let index = ((beat.time_secs * sample_rate as f64 / HOP_SIZE as f64).round() as usize)
                .min(frames.len() - 1);
            let low = frames[index].low / maximum_low.max(1e-9);
            let energy = frames[index].rms / maximum_rms.max(1e-9);
            0.65 * nearby_max(onsets, index, 1) + 0.25 * low + 0.10 * energy
        })
        .collect();

    let mut hypotheses = Vec::new();
    for meter in [Meter::ThreeFour, Meter::FourFour] {
        let beats_per_bar = meter.beats_per_bar();
        for phase in 0..beats_per_bar {
            let mut downbeat_sum = 0.0;
            let mut downbeat_count = 0usize;
            let mut other_sum = 0.0;
            let mut other_count = 0usize;
            for (index, accent) in accents.iter().enumerate() {
                if index % beats_per_bar == phase {
                    downbeat_sum += accent;
                    downbeat_count += 1;
                } else {
                    other_sum += accent;
                    other_count += 1;
                }
            }
            let downbeat_mean = downbeat_sum / downbeat_count as f32;
            let other_mean = other_sum / other_count as f32;
            hypotheses.push((meter, phase, (downbeat_mean - other_mean).max(0.0)));
        }
    }
    hypotheses.sort_by(|left, right| right.2.total_cmp(&left.2));
    let (meter, phase, score) = *hypotheses.first()?;
    if score < 0.035 {
        return None;
    }
    let runner_up = hypotheses.get(1).map(|item| item.2).unwrap_or(0.0);
    let confidence = (score / (score + 0.20) * 0.65
        + ((score - runner_up) / score.max(1e-6)).clamp(0.0, 1.0) * 0.35)
        .clamp(0.0, 1.0);
    Some((MeterEstimate { meter, confidence }, phase))
}

fn select_downbeats(
    beats: &[TimedEvent],
    estimate: MeterEstimate,
    phase: usize,
) -> Vec<TimedEvent> {
    let beats_per_bar = estimate.meter.beats_per_bar();
    let phase = phase % beats_per_bar;
    beats
        .iter()
        .enumerate()
        .filter(|(index, _)| index % beats_per_bar == phase)
        .map(|(_, beat)| TimedEvent {
            time_secs: beat.time_secs,
            confidence: (beat.confidence * (0.65 + 0.35 * estimate.confidence)).clamp(0.0, 1.0),
        })
        .collect()
}

const MAJOR_PROFILE: [f32; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const MINOR_PROFILE: [f32; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

fn estimate_key(frames: &[FeatureFrame]) -> Option<KeyEstimate> {
    if frames.len() < 8 {
        return None;
    }
    let mut chroma = [0.0f32; 12];
    let mut total_weight = 0.0;
    for frame in frames {
        let frame_chroma: f32 = frame.chroma.iter().sum();
        if frame_chroma <= 1e-8 || frame.rms <= 1e-7 {
            continue;
        }
        // Normalize each frame before weighting, so one loud kick cannot
        // dominate a track's harmonic balance.
        for (target, source) in chroma.iter_mut().zip(frame.chroma) {
            *target += source / frame_chroma * frame.rms;
        }
        total_weight += frame.rms;
    }
    if total_weight <= 1e-6 {
        return None;
    }

    let mut candidates = Vec::with_capacity(24);
    for pitch_class in 0..12u8 {
        candidates.push((
            pitch_class,
            KeyMode::Major,
            rotated_profile_correlation(&chroma, &MAJOR_PROFILE, pitch_class),
        ));
        candidates.push((
            pitch_class,
            KeyMode::Minor,
            rotated_profile_correlation(&chroma, &MINOR_PROFILE, pitch_class),
        ));
    }
    candidates.sort_by(|left, right| right.2.total_cmp(&left.2));
    let (pitch_class, mode, score) = *candidates.first()?;
    if score <= 0.03 {
        return None;
    }
    let runner_up = candidates
        .get(1)
        .map(|candidate| candidate.2)
        .unwrap_or(-1.0);
    let confidence = ((score - runner_up) / (1.0 - runner_up).max(1e-6)).clamp(0.0, 1.0);
    let pitch_name = sharp_pitch_name(pitch_class);
    Some(KeyEstimate {
        pitch_class,
        mode,
        name: format!("{pitch_name} {}", mode.name()),
        camelot: camelot(pitch_class, mode).to_owned(),
        confidence,
    })
}

fn rotated_profile_correlation(chroma: &[f32; 12], profile: &[f32; 12], root: u8) -> f32 {
    let chroma_mean = chroma.iter().sum::<f32>() / 12.0;
    let profile_mean = profile.iter().sum::<f32>() / 12.0;
    let mut numerator = 0.0;
    let mut chroma_energy = 0.0;
    let mut profile_energy = 0.0;
    for pitch_class in 0..12 {
        let chroma_centered = chroma[pitch_class] - chroma_mean;
        let profile_centered = profile[(pitch_class + 12 - root as usize) % 12] - profile_mean;
        numerator += chroma_centered * profile_centered;
        chroma_energy += chroma_centered * chroma_centered;
        profile_energy += profile_centered * profile_centered;
    }
    numerator / (chroma_energy * profile_energy).sqrt().max(1e-9)
}

const MAJOR_CAMELOT_NUMBERS: [u8; 12] = [8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1];
const MINOR_CAMELOT_NUMBERS: [u8; 12] = [5, 12, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10];

pub(crate) fn sharp_pitch_name(pitch_class: u8) -> &'static str {
    [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ][pitch_class as usize % 12]
}

pub(crate) fn camelot_number(pitch_class: u8, mode: KeyMode) -> u8 {
    let index = pitch_class as usize % 12;
    match mode {
        KeyMode::Major => MAJOR_CAMELOT_NUMBERS[index],
        KeyMode::Minor => MINOR_CAMELOT_NUMBERS[index],
    }
}

pub(crate) fn pitch_class_from_camelot(number: u8, mode: KeyMode) -> Option<u8> {
    let table = match mode {
        KeyMode::Major => &MAJOR_CAMELOT_NUMBERS,
        KeyMode::Minor => &MINOR_CAMELOT_NUMBERS,
    };
    table
        .iter()
        .position(|&entry| entry == number)
        .map(|index| index as u8)
}

pub(crate) fn camelot(pitch_class: u8, mode: KeyMode) -> &'static str {
    const MAJOR: [&str; 12] = [
        "8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B",
    ];
    const MINOR: [&str; 12] = [
        "5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A",
    ];
    match mode {
        KeyMode::Major => MAJOR[pitch_class as usize % 12],
        KeyMode::Minor => MINOR[pitch_class as usize % 12],
    }
}

fn make_spectral_frames(
    frames: &[FeatureFrame],
    onsets: &[f32],
    sample_rate: u32,
) -> Vec<SpectralFrame> {
    frames
        .iter()
        .enumerate()
        .map(|(index, frame)| {
            let total = (frame.low + frame.mid + frame.high).max(0.0);
            let (low_ratio, mid_ratio, high_ratio, vocal_ratio) = if total > 1e-12 {
                (
                    (frame.low / total).clamp(0.0, 1.0),
                    (frame.mid / total).clamp(0.0, 1.0),
                    (frame.high / total).clamp(0.0, 1.0),
                    (frame.vocal_power / total).clamp(0.0, 1.0),
                )
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            SpectralFrame {
                time_secs: frame.time_secs(sample_rate),
                low_ratio,
                mid_ratio,
                high_ratio,
                vocal_ratio,
                vocal_tonality: frame.vocal_tonality.clamp(0.0, 1.0),
                onset: onsets.get(index).copied().unwrap_or(0.0).clamp(0.0, 1.0),
            }
        })
        .collect()
}

fn make_energy_curve(frames: &[FeatureFrame], sample_rate: u32) -> Vec<EnergyPoint> {
    if frames.is_empty() {
        return Vec::new();
    }
    let loudness: Vec<f32> = frames
        .iter()
        .map(|frame| (1.0 + frame.rms.max(0.0) * 12.0).ln())
        .collect();
    let smoothed = smooth(&loudness, 3);
    let lower = quantile(&smoothed, 0.10);
    let upper = quantile(&smoothed, 0.90);
    let span = upper - lower;
    let silent = upper <= 1e-6;
    frames
        .iter()
        .zip(smoothed)
        .map(|(frame, value)| EnergyPoint {
            time_secs: frame.time_secs(sample_rate),
            value: if span > 1e-6 {
                ((value - lower) / span).clamp(0.0, 1.0)
            } else if silent {
                0.0
            } else {
                0.5
            },
        })
        .collect()
}

fn smooth(values: &[f32], radius: usize) -> Vec<f32> {
    values
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let start = index.saturating_sub(radius);
            let end = (index + radius + 1).min(values.len());
            values[start..end].iter().sum::<f32>() / (end - start) as f32
        })
        .collect()
}

fn quantile(values: &[f32], fraction: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f32> = values
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|left, right| left.total_cmp(right));
    let position = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower as f32)
}

fn detect_structure(
    energy: &[EnergyPoint],
    onsets: &[f32],
    duration_secs: f64,
    sample_rate: u32,
) -> (
    Option<SectionMarker>,
    Option<SectionMarker>,
    Vec<SectionMarker>,
    Vec<SectionMarker>,
) {
    let frame_rate = sample_rate as f32 / HOP_SIZE as f32;
    let minimum_region = (frame_rate * 2.0).ceil() as usize;
    if duration_secs < 8.0 || energy.len() < minimum_region * 3 {
        return (None, None, Vec::new(), Vec::new());
    }
    let values: Vec<f32> = energy.iter().map(|point| point.value).collect();
    let maximum = values.iter().copied().fold(0.0f32, f32::max);
    let minimum = values.iter().copied().fold(1.0f32, f32::min);
    if maximum - minimum < 0.25 || maximum < 0.40 {
        return (None, None, Vec::new(), Vec::new());
    }

    let low_threshold = 0.35;
    let intro_end = values
        .iter()
        .take_while(|value| **value <= low_threshold)
        .count();
    let outro_length = values
        .iter()
        .rev()
        .take_while(|value| **value <= low_threshold)
        .count();
    let intro = (intro_end >= minimum_region).then(|| SectionMarker {
        kind: SectionKind::Intro,
        start_secs: 0.0,
        end_secs: boundary_time(energy, intro_end),
        confidence: boundary_confidence(&values[..intro_end], onsets, 0, intro_end),
    });
    let outro = (outro_length >= minimum_region).then(|| {
        let start = energy.len() - outro_length;
        SectionMarker {
            kind: SectionKind::Outro,
            start_secs: energy[start].time_secs,
            end_secs: duration_secs,
            confidence: boundary_confidence(&values[start..], onsets, start, energy.len()),
        }
    });

    let search_start = intro_end.min(energy.len());
    let search_end = energy.len().saturating_sub(outro_length);
    let mut breakdowns = Vec::new();
    let mut drops = Vec::new();
    let mut cursor = search_start;
    while cursor < search_end {
        if values[cursor] > low_threshold {
            cursor += 1;
            continue;
        }
        let start = cursor;
        while cursor < search_end && values[cursor] <= low_threshold {
            cursor += 1;
        }
        let end = cursor;
        if end - start < minimum_region {
            continue;
        }
        let context = minimum_region.min(start.saturating_sub(search_start));
        let following = minimum_region.min(search_end.saturating_sub(end));
        if context == 0 || following == 0 {
            continue;
        }
        let before = mean(&values[start - context..start]);
        let after = mean(&values[end..end + following]);
        let low = mean(&values[start..end]);
        if before < 0.48 || after < 0.48 {
            continue;
        }
        let contrast = ((before + after) * 0.5 - low).clamp(0.0, 1.0);
        if contrast < 0.25 {
            continue;
        }
        let confidence =
            (contrast * 0.75 + (end - start) as f32 / (frame_rate * 8.0) * 0.25).clamp(0.0, 1.0);
        breakdowns.push(SectionMarker {
            kind: SectionKind::Breakdown,
            start_secs: energy[start].time_secs,
            end_secs: boundary_time(energy, end),
            confidence,
        });
        let reentry_onset = nearby_max(onsets, end.min(onsets.len().saturating_sub(1)), 2);
        drops.push(SectionMarker {
            kind: SectionKind::Drop,
            start_secs: boundary_time(energy, end),
            end_secs: boundary_time(energy, end),
            confidence: (0.70 * contrast + 0.30 * reentry_onset).clamp(0.0, 1.0),
        });
    }
    (intro, outro, breakdowns, drops)
}

fn boundary_time(energy: &[EnergyPoint], index: usize) -> f64 {
    energy
        .get(index)
        .map(|point| point.time_secs)
        .or_else(|| energy.last().map(|point| point.time_secs))
        .unwrap_or(0.0)
}

fn boundary_confidence(values: &[f32], onsets: &[f32], start: usize, end: usize) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let low_energy = 1.0 - mean(values);
    let onset_density = onsets
        .get(start..end.min(onsets.len()))
        .map(mean)
        .unwrap_or(0.0);
    (0.70 * low_energy + 0.30 * (1.0 - onset_density)).clamp(0.0, 1.0)
}

fn mean(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(sample_count: usize) -> DecodedAudioInfo {
        DecodedAudioInfo {
            sample_count,
            sample_rate: TARGET_SAMPLE_RATE,
            original_sample_rate: TARGET_SAMPLE_RATE,
            original_channels: 1,
            duration_secs: sample_count as f64 / TARGET_SAMPLE_RATE as f64,
        }
    }

    fn analyze_in_chunks(samples: &[f32], chunks: &[usize]) -> TrackAnalysis {
        let mut analyzer = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        let mut offset = 0;
        for &chunk in chunks {
            if offset == samples.len() {
                break;
            }
            let end = (offset + chunk).min(samples.len());
            analyzer.push_samples(&samples[offset..end]);
            offset = end;
        }
        if offset < samples.len() {
            analyzer.push_samples(&samples[offset..]);
        }
        analyzer.finish(&info(samples.len())).unwrap()
    }

    fn click_track(bpm: f32, meter: usize, seconds: f32) -> Vec<f32> {
        let length = (seconds * TARGET_SAMPLE_RATE as f32) as usize;
        let mut samples = vec![0.0; length];
        let beat_period = 60.0 / bpm;
        let beats = (seconds / beat_period).ceil() as usize;
        for beat in 0..beats {
            let start = (beat as f32 * beat_period * TARGET_SAMPLE_RATE as f32).round() as usize;
            let amplitude = if beat % meter == 0 { 1.0 } else { 0.45 };
            for index in 0..120usize {
                if start + index >= samples.len() {
                    break;
                }
                let envelope = 1.0 - index as f32 / 120.0;
                samples[start + index] += amplitude * envelope;
            }
        }
        samples
    }

    fn chord(root_hz: f32, minor: bool, seconds: f32) -> Vec<f32> {
        let length = (seconds * TARGET_SAMPLE_RATE as f32) as usize;
        let third = if minor { 3.0 } else { 4.0 };
        (0..length)
            .map(|index| {
                let time = index as f32 / TARGET_SAMPLE_RATE as f32;
                let root = (std::f32::consts::TAU * root_hz * time).sin();
                let third =
                    (std::f32::consts::TAU * root_hz * 2.0_f32.powf(third / 12.0) * time).sin();
                let fifth = (std::f32::consts::TAU * root_hz * 1.5 * time).sin();
                0.22 * root + 0.18 * third + 0.16 * fifth
            })
            .collect()
    }

    #[test]
    fn fft_places_a_sine_at_its_expected_bin() {
        let bin = 37usize;
        let mut values: Vec<Complex> = (0..FFT_SIZE)
            .map(|index| Complex {
                re: (std::f32::consts::TAU * bin as f32 * index as f32 / FFT_SIZE as f32).sin(),
                im: 0.0,
            })
            .collect();
        fft_in_place(&mut values);
        let strongest = values[..SPECTRUM_BINS]
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.magnitude().total_cmp(&right.1.magnitude()))
            .map(|(index, _)| index);
        assert_eq!(strongest, Some(bin));
    }

    #[test]
    fn chroma_maps_c_natural_to_pitch_class_zero() {
        let samples: Vec<f32> = (0..(FFT_SIZE * 2))
            .map(|index| {
                (std::f32::consts::TAU * 261.625_58 * index as f32 / TARGET_SAMPLE_RATE as f32)
                    .sin()
            })
            .collect();
        let mut analyzer = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        analyzer.push_samples(&samples);
        let strongest = analyzer.frames[0]
            .chroma
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index);
        assert_eq!(strongest, Some(0));
    }

    #[test]
    fn feature_frame_offsets_are_independent_of_chunk_boundaries() {
        let samples = vec![0.1; FFT_SIZE + HOP_SIZE + 17];
        let mut whole = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        whole.push_samples(&samples);
        let mut fragmented = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        for chunk in samples.chunks(73) {
            fragmented.push_samples(chunk);
        }
        let expected = vec![0, HOP_SIZE as u64];
        assert_eq!(
            whole
                .frames
                .iter()
                .map(|frame| frame.offset_samples)
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            fragmented
                .frames
                .iter()
                .map(|frame| frame.offset_samples)
                .collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn final_analysis_is_invariant_to_pcm_chunk_partitions() {
        let samples = click_track(120.0, 4, 12.0);
        let whole = analyze_in_chunks(&samples, &[samples.len()]);
        let fragmented = analyze_in_chunks(&samples, &[1, 7, 511, 19, 4_096, 83]);
        assert_eq!(whole, fragmented);
    }

    #[test]
    fn click_track_recovers_bpm_and_grid() {
        let samples = click_track(120.0, 4, 20.0);
        let analysis = analyze_in_chunks(&samples, &[3_333]);
        let tempo = analysis.bpm.expect("tempo should be available");
        assert!((tempo.bpm - 120.0).abs() < 4.0, "got {} BPM", tempo.bpm);
        assert!((analysis.beats.len() as i32 - 40).abs() <= 2);
    }

    #[test]
    fn accented_clicks_select_three_and_four_four_downbeats() {
        for (meter_beats, expected) in [(3usize, Meter::ThreeFour), (4usize, Meter::FourFour)] {
            let samples = click_track(120.0, meter_beats, 24.0);
            let analysis = analyze_in_chunks(&samples, &[1_111, 77]);
            assert_eq!(
                analysis.meter.map(|estimate| estimate.meter),
                Some(expected)
            );
            assert!(!analysis.downbeats.is_empty());
        }
    }

    #[test]
    fn harmonic_chords_report_major_minor_and_camelot() {
        let c_major = analyze_in_chunks(&chord(261.625_58, false, 5.0), &[2_048]);
        let c_minor = analyze_in_chunks(&chord(261.625_58, true, 5.0), &[317]);
        let major = c_major.key.expect("major key");
        let minor = c_minor.key.expect("minor key");
        assert_eq!(
            (major.name.as_str(), major.camelot.as_str()),
            ("C major", "8B")
        );
        assert_eq!(
            (minor.name.as_str(), minor.camelot.as_str()),
            ("C minor", "5A")
        );
    }

    #[test]
    fn envelope_track_gets_normalized_energy_and_structure() {
        let segments = [
            (5.0, 0.03),
            (10.0, 0.75),
            (4.0, 0.04),
            (8.0, 0.90),
            (5.0, 0.03),
        ];
        let mut samples = Vec::new();
        let mut offset = 0usize;
        for (seconds, amplitude) in segments {
            let length = (seconds * TARGET_SAMPLE_RATE as f32) as usize;
            for index in 0..length {
                let time = (offset + index) as f32 / TARGET_SAMPLE_RATE as f32;
                samples.push(amplitude * (std::f32::consts::TAU * 110.0 * time).sin());
            }
            offset += length;
        }
        let analysis = analyze_in_chunks(&samples, &[997]);
        assert!(
            analysis
                .energy_curve
                .iter()
                .all(|point| (0.0..=1.0).contains(&point.value))
        );
        assert!(analysis.intro.is_some());
        assert!(analysis.outro.is_some());
        assert!(!analysis.breakdowns.is_empty());
        assert!(!analysis.drops.is_empty());
    }

    #[test]
    fn silence_short_audio_and_metadata_errors_are_graceful() {
        let silence = vec![0.0; TARGET_SAMPLE_RATE as usize * 10];
        let analysis = analyze_in_chunks(&silence, &[512]);
        assert!(analysis.bpm.is_none());
        assert!(analysis.key.is_none());
        assert!(analysis.beats.is_empty());
        assert!(analysis.intro.is_none());

        let short = vec![0.1; FFT_SIZE - 1];
        let short_analysis = analyze_in_chunks(&short, &[short.len()]);
        assert!(short_analysis.energy_curve.is_empty());
        assert!(TrackAnalyzer::new(44_100).is_err());

        let mut analyzer = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        analyzer.push_samples(&[0.0; 16]);
        let mut mismatch = info(15);
        assert!(matches!(
            analyzer.finish(&mismatch),
            Err(AnalyzeError::SampleCountMismatch { .. })
        ));
        let analyzer = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        mismatch.sample_count = 0;
        mismatch.sample_rate = 44_100;
        assert!(matches!(
            analyzer.finish(&mismatch),
            Err(AnalyzeError::SampleRateMismatch { .. })
        ));
    }

    #[test]
    fn opening_frame_does_not_become_the_onset_scale() {
        let mut samples = vec![0.75; FFT_SIZE];
        let burst_at = FFT_SIZE + HOP_SIZE * 8;
        samples.resize(burst_at + 200, 0.0);
        for index in 0..80 {
            samples[burst_at + index] = 1.0;
        }
        let mut analyzer = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        analyzer.push_samples(&samples);

        assert_eq!(analyzer.frames[0].flux, 0.0);
        let later_peak = analyzer.frames[1..]
            .iter()
            .map(|frame| frame.flux)
            .fold(0.0, f32::max);
        assert!(later_peak > 0.0, "later burst should still produce flux");
        let onsets = normalized_onsets(&analyzer.frames);
        assert_eq!(onsets[0], 0.0);
        assert!(onsets.iter().any(|onset| *onset > 0.5));
    }

    #[test]
    fn click_track_recovers_a_tempo_away_from_120() {
        let samples = click_track(93.0, 4, 24.0);
        let analysis = analyze_in_chunks(&samples, &[2_048, 777]);
        let tempo = analysis.bpm.expect("tempo should be available");
        assert!((tempo.bpm - 93.0).abs() < 4.0, "got {} BPM", tempo.bpm);
        let expected_beats = (24.0_f64 * 93.0 / 60.0).round() as i32;
        assert!((analysis.beats.len() as i32 - expected_beats).abs() <= 2);
    }

    #[test]
    fn downbeats_keep_the_meter_phase_when_onset_energy_disagrees() {
        // Kick beats carry the low-band and RMS accent that meter inference
        // uses. The backbeat is a stronger onset with almost as much low-band
        // energy, which is the score `select_downbeats` used to search for on
        // its own. Those two formulas pick different phases here.
        let spacing = 20usize;
        let beat_count = 16usize;
        let mut frames: Vec<FeatureFrame> = (0..beat_count * spacing)
            .map(|index| FeatureFrame {
                offset_samples: (index * HOP_SIZE) as u64,
                rms: 0.05,
                low: 0.05,
                mid: 0.0,
                high: 0.0,
                vocal_power: 0.0,
                vocal_tonality: 0.0,
                flux: 0.0,
                chroma: [0.0; 12],
            })
            .collect();
        let mut onsets = vec![0.0; frames.len()];
        let beats: Vec<TimedEvent> = (0..beat_count)
            .map(|beat| {
                let index = beat * spacing;
                let (onset, low, rms) = match beat % 4 {
                    0 => (0.50, 1.0, 1.0),
                    2 => (0.72, 0.80, 0.0),
                    _ => (0.10, 0.10, 0.10),
                };
                frames[index].low = low;
                frames[index].rms = rms;
                onsets[index] = onset;
                TimedEvent {
                    time_secs: index as f64 * HOP_SIZE as f64 / TARGET_SAMPLE_RATE as f64,
                    confidence: 1.0,
                }
            })
            .collect();

        let kick_onset_low = onset_plus_low(&onsets, &frames, spacing, 0);
        let backbeat_onset_low = onset_plus_low(&onsets, &frames, spacing, 2);
        assert!(
            backbeat_onset_low > kick_onset_low,
            "onset-plus-low should prefer the backbeat in this fixture"
        );

        let (estimate, phase) =
            infer_meter(&frames, &onsets, &beats, TARGET_SAMPLE_RATE).expect("meter");
        assert_eq!(estimate.meter, Meter::FourFour);
        assert_eq!(phase, 0);
        let downbeats = select_downbeats(&beats, estimate, phase);
        let expected: Vec<f64> = beats.iter().step_by(4).map(|beat| beat.time_secs).collect();
        let actual: Vec<f64> = downbeats.iter().map(|beat| beat.time_secs).collect();
        assert_eq!(actual, expected);
    }

    fn onset_plus_low(
        onsets: &[f32],
        frames: &[FeatureFrame],
        spacing: usize,
        phase: usize,
    ) -> f32 {
        let mut sum = 0.0;
        let mut count = 0usize;
        let mut beat = phase;
        while beat * spacing < frames.len() {
            let index = beat * spacing;
            sum += onsets[index] + frames[index].low;
            count += 1;
            beat += 4;
        }
        sum / count as f32
    }

    #[test]
    fn circular_median_follows_a_cluster_that_crosses_zero() {
        let period = 0.5;
        let median = circular_median(&[0.02, 0.04, 0.47, 0.49], period);
        assert!(
            (median - 0.02).abs() < 1e-9,
            "median landed at {median}, outside the cluster"
        );
        let interior = circular_median(&[0.10, 0.12, 0.11], period);
        assert!((interior - 0.11).abs() < 1e-9);
    }

    #[test]
    fn vocal_tonality_distinguishes_harmonic_voice_band_from_noise() {
        let len = TARGET_SAMPLE_RATE as usize * 2;
        let harmonic: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / TARGET_SAMPLE_RATE as f32;
                0.35 * (std::f32::consts::TAU * 600.0 * t).sin()
                    + 0.25 * (std::f32::consts::TAU * 1_200.0 * t).sin()
            })
            .collect();
        let harmonic_analysis = analyze_in_chunks(&harmonic, &[2_048]);
        let mean_harmonic_tonality = harmonic_analysis
            .spectral_frames
            .iter()
            .map(|f| f.vocal_tonality)
            .sum::<f32>()
            / harmonic_analysis.spectral_frames.len() as f32;
        assert!(
            mean_harmonic_tonality > 0.75,
            "expected high tonality for harmonic signal, got {mean_harmonic_tonality}"
        );

        // Deterministic pseudo-random broadband noise via LCG.
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let noise: Vec<f32> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((seed >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0;
                u * 0.4
            })
            .collect();
        let noise_analysis = analyze_in_chunks(&noise, &[2_048]);
        let mean_noise_tonality = noise_analysis
            .spectral_frames
            .iter()
            .map(|f| f.vocal_tonality)
            .sum::<f32>()
            / noise_analysis.spectral_frames.len() as f32;
        assert!(
            mean_noise_tonality < 0.45,
            "expected low tonality for broadband noise, got {mean_noise_tonality}"
        );
    }
}
