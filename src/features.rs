//! Compact classification descriptors derived from raw `TrackAnalysis`.
//!
//! Converts dense streaming frame curves, beat/downbeat timestamps, and
//! structural markers into fixed-shape DJ descriptors:
//! - vocal density estimate (with intro/outro vocal fractions),
//! - mixability score and sub-score breakdown,
//! - bar/phrase structure summary and transition cue points,
//! - Camelot harmonic compatibility candidates,
//!
//! with optional `TrackMeta` tag fallbacks when audio detection is unavailable.

use std::fmt;

use crate::analyze::{
    EnergyPoint, KeyEstimate, KeyMode, Meter, SectionMarker, SpectralFrame, TimedEvent,
    TrackAnalysis, camelot, camelot_number, pitch_class_from_camelot, sharp_pitch_name,
};
use crate::ingest::TrackMeta;

const FALLBACK_TAG_CONFIDENCE: f32 = 0.65;
const FALLBACK_END_ZONE_SECS: f64 = 16.0;
const VOCAL_MODULATION_RADIUS_FRAMES: usize = 10;
const VOCAL_SMOOTH_RADIUS_FRAMES: usize = 7;

// ---------------------------------------------------------------------------
// Public descriptor types
// ---------------------------------------------------------------------------

/// Indicates whether an estimate came from audio DSP or metadata tag fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueSource {
    AudioAnalysis,
    TagFallback,
}

impl ValueSource {
    pub fn name(self) -> &'static str {
        match self {
            Self::AudioAnalysis => "audio",
            Self::TagFallback => "tag",
        }
    }
}

/// Coarse DJ tempo bucket for classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempoBand {
    Downtempo,
    Midtempo,
    HouseTechno,
    Fast,
    BreakbeatDnb,
}

impl TempoBand {
    pub fn from_bpm(bpm: f32) -> Self {
        if bpm < 100.0 {
            Self::Downtempo
        } else if bpm < 118.0 {
            Self::Midtempo
        } else if bpm < 135.0 {
            Self::HouseTechno
        } else if bpm < 160.0 {
            Self::Fast
        } else {
            Self::BreakbeatDnb
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Downtempo => "downtempo (<100)",
            Self::Midtempo => "midtempo (100-118)",
            Self::HouseTechno => "house/techno (118-135)",
            Self::Fast => "fast (135-160)",
            Self::BreakbeatDnb => "breakbeat/dnb (160+)",
        }
    }
}

/// Compact tempo descriptor with source provenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoDescriptor {
    pub bpm: f32,
    pub confidence: f32,
    pub band: TempoBand,
    pub source: ValueSource,
}

/// Compact key descriptor with source provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyDescriptor {
    pub estimate: KeyEstimate,
    pub source: ValueSource,
}

/// Mean spectral energy share across DJ frequency bands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralBalance {
    pub low_mean: f32,
    pub mid_mean: f32,
    pub high_mean: f32,
    pub vocal_mean: f32,
}

/// Compact energy and transient statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergySummary {
    pub mean: f32,
    pub peak: f32,
    pub p10: f32,
    pub p90: f32,
    pub dynamic_range: f32,
    pub onset_density: f32,
    pub spectral_balance: SpectralBalance,
}

/// Coarse vocal density classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VocalDensityLevel {
    Instrumental,
    Sparse,
    Moderate,
    Dense,
}

impl VocalDensityLevel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Instrumental => "instrumental",
            Self::Sparse => "sparse",
            Self::Moderate => "moderate",
            Self::Dense => "dense",
        }
    }
}

/// Estimated vocal activity across the full track and mix zones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VocalDensityEstimate {
    /// Overall vocal density in `0.0..=1.0`.
    pub score: f32,
    pub level: VocalDensityLevel,
    /// Fraction of track frames classified as vocal-active (`0.0..=1.0`).
    pub active_fraction: f32,
    /// Fraction of intro frames (or opening fallback zone) with vocal activity.
    pub intro_vocal_fraction: f32,
    /// Fraction of outro frames (or closing fallback zone) with vocal activity.
    pub outro_vocal_fraction: f32,
    pub confidence: f32,
}

/// Coarse DJ mixability tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixabilityTier {
    Low,
    Medium,
    High,
}

impl MixabilityTier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Component sub-scores contributing to overall mixability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixabilityBreakdown {
    pub beat_stability: f32,
    pub runway_score: f32,
    pub harmonic_clarity: f32,
    pub vocal_headroom: f32,
    pub structural_clarity: f32,
}

/// Overall DJ mixability score and rationale breakdown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixabilitySummary {
    /// Composite score in `0.0..=1.0`.
    pub score: f32,
    pub tier: MixabilityTier,
    pub breakdown: MixabilityBreakdown,
}

/// Semantic role of a structural section in the track timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhraseRole {
    Intro,
    Main,
    Breakdown,
    Drop,
    Outro,
}

impl PhraseRole {
    pub fn short_code(self) -> &'static str {
        match self {
            Self::Intro => "I",
            Self::Main => "M",
            Self::Breakdown => "B",
            Self::Drop => "D",
            Self::Outro => "O",
        }
    }
}

/// A compact structural segment annotated with bar indices and local energy.
///
/// `Drop` entries represent point cue events (`start_secs == end_secs`) at
/// post-breakdown re-entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhraseSection {
    pub role: PhraseRole,
    pub start_secs: f64,
    pub end_secs: f64,
    /// Zero-based start bar index, when bar timing is known.
    pub start_bar: Option<usize>,
    /// Exclusive end bar index, when bar timing is known.
    pub end_bar: Option<usize>,
    pub bar_count: Option<usize>,
    pub mean_energy: f32,
    pub vocal_density: f32,
    pub confidence: f32,
}

/// Compact summary of bar grid, phrase lengths, and transition cue points.
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseStructureSummary {
    pub total_bars: usize,
    pub beats_per_bar: Option<usize>,
    pub bar_duration_secs: Option<f64>,
    pub dominant_phrase_bars: Option<usize>,
    pub phrase_alignment_score: f32,
    pub intro_bars: Option<usize>,
    pub outro_bars: Option<usize>,
    pub breakdown_count: usize,
    pub drop_count: usize,
    pub mix_in_secs: Option<f64>,
    pub mix_out_secs: Option<f64>,
    pub form_label: String,
    pub sections: Vec<PhraseSection>,
}

/// Camelot / circle-of-fifths harmonic relationship to the track's key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarmonicRelation {
    SameKey,
    Relative,
    DominantFifth,
    SubdominantFourth,
    DiagonalMoodShift,
    ParallelMode,
    WholeStepBoost,
}

impl HarmonicRelation {
    pub fn name(self) -> &'static str {
        match self {
            Self::SameKey => "same key",
            Self::Relative => "relative major/minor",
            Self::DominantFifth => "+1 fifth (energy up)",
            Self::SubdominantFourth => "-1 fourth (energy down)",
            Self::DiagonalMoodShift => "diagonal mood shift",
            Self::ParallelMode => "parallel major/minor",
            Self::WholeStepBoost => "+2 whole-step boost",
        }
    }
}

/// A harmonically compatible target key for mixing.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicCandidate {
    pub camelot: String,
    pub key_name: String,
    pub pitch_class: u8,
    pub mode: KeyMode,
    pub relation: HarmonicRelation,
    /// Pure theoretical Camelot compatibility in `0.0..=1.0`.
    pub compatibility_score: f32,
    /// Confidence-adjusted compatibility (`compatibility_score * compatibility_confidence`).
    pub effective_score: f32,
}

/// Ranked harmonic compatibility candidates derived from the track's key.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicCompatibilitySummary {
    pub primary_key: Option<KeyDescriptor>,
    pub compatibility_confidence: f32,
    pub candidates: Vec<HarmonicCandidate>,
}

/// Complete compact descriptor set for track classification.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackFeatures {
    pub duration_secs: f64,
    pub tempo: Option<TempoDescriptor>,
    pub meter: Option<Meter>,
    pub meter_confidence: f32,
    pub key: Option<KeyDescriptor>,
    pub energy: EnergySummary,
    pub vocal_density: VocalDensityEstimate,
    pub mixability: MixabilitySummary,
    pub phrase_structure: PhraseStructureSummary,
    pub harmonic_compatibility: HarmonicCompatibilitySummary,
}

impl TrackFeatures {
    /// Formats a concise multi-line descriptor block for classification or LLM prompts.
    pub fn to_classification_summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for TrackFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tempo = self
            .tempo
            .map(|t| {
                format!(
                    "{:.1} BPM [{}] ({:.0}%, {})",
                    t.bpm,
                    t.band.name(),
                    t.confidence * 100.0,
                    t.source.name()
                )
            })
            .unwrap_or_else(|| "unknown".to_owned());
        let meter = self
            .meter
            .map(|m| format!("{} ({:.0}%)", m.name(), self.meter_confidence * 100.0))
            .unwrap_or_else(|| "unknown".to_owned());
        let key = self
            .key
            .as_ref()
            .map(|k| {
                format!(
                    "{} / {} ({:.0}%, {})",
                    k.estimate.name,
                    k.estimate.camelot,
                    k.estimate.confidence * 100.0,
                    k.source.name()
                )
            })
            .unwrap_or_else(|| "unknown".to_owned());
        let phrase_bars = self
            .phrase_structure
            .dominant_phrase_bars
            .map(|bars| format!("{bars}-bar phrases"))
            .unwrap_or_else(|| "unphrased".to_owned());
        let harmonic_list = if self.harmonic_compatibility.candidates.is_empty() {
            "none".to_owned()
        } else {
            self.harmonic_compatibility
                .candidates
                .iter()
                .take(5)
                .map(|c| {
                    format!(
                        "{} {} [{}] ({:.2}/{:.2})",
                        c.camelot,
                        c.key_name,
                        c.relation.name(),
                        c.compatibility_score,
                        c.effective_score
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };

        writeln!(
            f,
            "Duration: {:.1}s | Tempo: {} | Meter: {} | Key: {}",
            self.duration_secs, tempo, meter, key
        )?;
        writeln!(
            f,
            "Energy: mean={:.2}, peak={:.2}, range={:.2}, bands(L/M/H)={:.2}/{:.2}/{:.2}, onset={:.2}",
            self.energy.mean,
            self.energy.peak,
            self.energy.dynamic_range,
            self.energy.spectral_balance.low_mean,
            self.energy.spectral_balance.mid_mean,
            self.energy.spectral_balance.high_mean,
            self.energy.onset_density,
        )?;
        writeln!(
            f,
            "Vocals: {} (score={:.2}, active={:.0}%, intro={:.0}%, outro={:.0}%, conf={:.0}%)",
            self.vocal_density.level.name(),
            self.vocal_density.score,
            self.vocal_density.active_fraction * 100.0,
            self.vocal_density.intro_vocal_fraction * 100.0,
            self.vocal_density.outro_vocal_fraction * 100.0,
            self.vocal_density.confidence * 100.0,
        )?;
        writeln!(
            f,
            "Mixability: {} ({:.2}) [beat={:.2}, runway={:.2}, key={:.2}, vocal_headroom={:.2}, structure={:.2}]",
            self.mixability.tier.name(),
            self.mixability.score,
            self.mixability.breakdown.beat_stability,
            self.mixability.breakdown.runway_score,
            self.mixability.breakdown.harmonic_clarity,
            self.mixability.breakdown.vocal_headroom,
            self.mixability.breakdown.structural_clarity,
        )?;
        writeln!(
            f,
            "Phrases: {} bars ({}, align={:.2}), form=[{}], breakdowns={}, drops={}",
            self.phrase_structure.total_bars,
            phrase_bars,
            self.phrase_structure.phrase_alignment_score,
            self.phrase_structure.form_label,
            self.phrase_structure.breakdown_count,
            self.phrase_structure.drop_count,
        )?;
        write!(
            f,
            "Harmonic candidates (conf={:.0}%): {}",
            self.harmonic_compatibility.compatibility_confidence * 100.0,
            harmonic_list
        )
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Converts raw `TrackAnalysis` (with optional `TrackMeta` tag fallback) into
/// compact descriptors for DJ classification.
pub fn extract_features(analysis: &TrackAnalysis, meta: Option<&TrackMeta>) -> TrackFeatures {
    let duration_secs = resolve_duration(analysis, meta);
    let tempo = resolve_tempo(analysis, meta);
    let key = resolve_key(analysis, meta);
    let energy = summarize_energy(&analysis.energy_curve, &analysis.spectral_frames);
    let (vocal_density, smoothed_vocal) = estimate_vocal_density(analysis, duration_secs, &energy);
    let phrase_structure =
        summarize_phrase_structure(analysis, duration_secs, tempo.as_ref(), &smoothed_vocal);
    let mixability = score_mixability(
        analysis,
        duration_secs,
        tempo.as_ref(),
        key.as_ref(),
        &energy,
        &vocal_density,
        &phrase_structure,
    );
    let harmonic_compatibility = summarize_harmonic_candidates(key.as_ref());

    TrackFeatures {
        duration_secs,
        tempo,
        meter: analysis.meter.map(|m| m.meter),
        meter_confidence: analysis.meter.map(|m| m.confidence).unwrap_or(0.0),
        key,
        energy,
        vocal_density,
        mixability,
        phrase_structure,
        harmonic_compatibility,
    }
}

// ---------------------------------------------------------------------------
// Metadata fallbacks
// ---------------------------------------------------------------------------

fn resolve_duration(analysis: &TrackAnalysis, meta: Option<&TrackMeta>) -> f64 {
    if analysis.duration_secs.is_finite() && analysis.duration_secs > 0.0 {
        return analysis.duration_secs;
    }
    meta.and_then(|m| m.duration_secs)
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(0.0)
}

fn resolve_tempo(analysis: &TrackAnalysis, meta: Option<&TrackMeta>) -> Option<TempoDescriptor> {
    if let Some(bpm) = analysis.bpm {
        return Some(TempoDescriptor {
            bpm: bpm.bpm,
            confidence: bpm.confidence.clamp(0.0, 1.0),
            band: TempoBand::from_bpm(bpm.bpm),
            source: ValueSource::AudioAnalysis,
        });
    }
    meta.and_then(|m| m.bpm)
        .filter(|bpm| bpm.is_finite() && *bpm > 0.0)
        .map(|bpm| {
            let bpm = bpm as f32;
            TempoDescriptor {
                bpm,
                confidence: FALLBACK_TAG_CONFIDENCE,
                band: TempoBand::from_bpm(bpm),
                source: ValueSource::TagFallback,
            }
        })
}

fn resolve_key(analysis: &TrackAnalysis, meta: Option<&TrackMeta>) -> Option<KeyDescriptor> {
    if let Some(key) = analysis.key.as_ref() {
        return Some(KeyDescriptor {
            estimate: key.clone(),
            source: ValueSource::AudioAnalysis,
        });
    }
    meta.and_then(|m| m.key.as_deref())
        .and_then(parse_key_tag)
        .map(|estimate| KeyDescriptor {
            estimate,
            source: ValueSource::TagFallback,
        })
}

/// Parses common DJ key tag formats (`"8A"`, `"12B"`, `"Am"`, `"F# minor"`, `"Bb"`, `"Cmaj"`).
fn parse_key_tag(raw: &str) -> Option<KeyEstimate> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some((pitch_class, mode)) = parse_camelot_tag(trimmed) {
        return Some(build_key_estimate(
            pitch_class,
            mode,
            FALLBACK_TAG_CONFIDENCE,
        ));
    }

    let mut chars = trimmed.chars();
    let root = match chars.next()?.to_ascii_uppercase() {
        'C' => 0i32,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return None,
    };

    let rest_raw = chars.as_str();
    let (accidental, suffix_raw) = if let Some(rest) = rest_raw
        .strip_prefix('#')
        .or_else(|| rest_raw.strip_prefix('♯'))
    {
        (1i32, rest)
    } else if let Some(rest) = rest_raw
        .strip_prefix('b')
        .or_else(|| rest_raw.strip_prefix('♭'))
    {
        (-1i32, rest)
    } else {
        (0i32, rest_raw)
    };

    let suffix_trimmed = suffix_raw.trim();
    let mode = match suffix_trimmed {
        "" | "M" => KeyMode::Major,
        "m" => KeyMode::Minor,
        other => match other.to_ascii_lowercase().as_str() {
            "maj" | "major" => KeyMode::Major,
            "min" | "minor" => KeyMode::Minor,
            _ => return None,
        },
    };

    let pitch_class = (root + accidental).rem_euclid(12) as u8;
    Some(build_key_estimate(
        pitch_class,
        mode,
        FALLBACK_TAG_CONFIDENCE,
    ))
}

fn parse_camelot_tag(trimmed: &str) -> Option<(u8, KeyMode)> {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 2 || bytes.len() > 3 {
        return None;
    }
    let last = (*bytes.last()?).to_ascii_uppercase();
    let mode = match last {
        b'A' => KeyMode::Minor,
        b'B' => KeyMode::Major,
        _ => return None,
    };
    let num_str = std::str::from_utf8(&bytes[..bytes.len() - 1]).ok()?;
    let number: u8 = num_str.parse().ok()?;
    if !(1..=12).contains(&number) {
        return None;
    }
    let pitch_class = pitch_class_from_camelot(number, mode)?;
    Some((pitch_class, mode))
}

fn build_key_estimate(pitch_class: u8, mode: KeyMode, confidence: f32) -> KeyEstimate {
    let pitch_name = sharp_pitch_name(pitch_class);
    KeyEstimate {
        pitch_class,
        mode,
        name: format!("{pitch_name} {}", mode.name()),
        camelot: camelot(pitch_class, mode).to_owned(),
        confidence,
    }
}

// ---------------------------------------------------------------------------
// Energy & spectral balance
// ---------------------------------------------------------------------------

fn summarize_energy(
    energy_curve: &[EnergyPoint],
    spectral_frames: &[SpectralFrame],
) -> EnergySummary {
    let values: Vec<f32> = energy_curve
        .iter()
        .map(|p| p.value)
        .filter(|v| v.is_finite())
        .collect();
    let mean = mean(&values);
    let peak = values.iter().copied().fold(0.0f32, f32::max);
    let p10 = quantile(&values, 0.10);
    let p90 = quantile(&values, 0.90);
    let dynamic_range = (p90 - p10).clamp(0.0, 1.0);

    let spectral_balance = if spectral_frames.is_empty() {
        SpectralBalance {
            low_mean: 0.0,
            mid_mean: 0.0,
            high_mean: 0.0,
            vocal_mean: 0.0,
        }
    } else {
        let count = spectral_frames.len() as f32;
        SpectralBalance {
            low_mean: spectral_frames.iter().map(|f| f.low_ratio).sum::<f32>() / count,
            mid_mean: spectral_frames.iter().map(|f| f.mid_ratio).sum::<f32>() / count,
            high_mean: spectral_frames.iter().map(|f| f.high_ratio).sum::<f32>() / count,
            vocal_mean: spectral_frames.iter().map(|f| f.vocal_ratio).sum::<f32>() / count,
        }
    };

    let onset_density = if spectral_frames.is_empty() {
        0.0
    } else {
        spectral_frames.iter().map(|f| f.onset).sum::<f32>() / spectral_frames.len() as f32
    };

    EnergySummary {
        mean,
        peak,
        p10,
        p90,
        dynamic_range,
        onset_density,
        spectral_balance,
    }
}

// ---------------------------------------------------------------------------
// Vocal density estimation
// ---------------------------------------------------------------------------

fn estimate_vocal_density(
    analysis: &TrackAnalysis,
    duration_secs: f64,
    energy: &EnergySummary,
) -> (VocalDensityEstimate, Vec<f32>) {
    let n = analysis
        .spectral_frames
        .len()
        .min(analysis.energy_curve.len());
    if n == 0 || energy.peak < 0.05 {
        return (
            VocalDensityEstimate {
                score: 0.0,
                level: VocalDensityLevel::Instrumental,
                active_fraction: 0.0,
                intro_vocal_fraction: 0.0,
                outro_vocal_fraction: 0.0,
                confidence: 0.0,
            },
            Vec::new(),
        );
    }

    let vocal_envelope: Vec<f32> = (0..n)
        .map(|i| {
            let sf = analysis.spectral_frames[i];
            let e = analysis.energy_curve[i].value.clamp(0.0, 1.0);
            sf.vocal_ratio * (0.25 + 0.75 * e)
        })
        .collect();

    let raw_vocal: Vec<f32> = (0..n)
        .map(|i| {
            let sf = analysis.spectral_frames[i];
            let e = analysis.energy_curve[i].value.clamp(0.0, 1.0);
            let active_energy_gate = if e >= 0.08 { 1.0 } else { e / 0.08 };
            let band_gate = ((sf.vocal_ratio - 0.18) / 0.22).clamp(0.0, 1.0);
            let sub_bass_penalty = if sf.low_ratio > 0.65 {
                (1.0 - (sf.low_ratio - 0.65) / 0.35).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let tonality_gate = ((sf.vocal_tonality - 0.30) / 0.35).clamp(0.0, 1.0);

            // Syllabic temporal modulation (~0.49s window): distinguishes singing
            // and speech phrasing from static sustained synth pads.
            let win_start = i.saturating_sub(VOCAL_MODULATION_RADIUS_FRAMES);
            let win_end = (i + VOCAL_MODULATION_RADIUS_FRAMES + 1).min(n);
            let window = &vocal_envelope[win_start..win_end];
            let env_mean = mean(window);
            let mod_cv = if env_mean > 1e-4 {
                let mad =
                    window.iter().map(|v| (v - env_mean).abs()).sum::<f32>() / window.len() as f32;
                (mad / env_mean).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mod_factor = 0.20 + 0.80 * (mod_cv / 0.18).clamp(0.0, 1.0);

            (active_energy_gate * band_gate * sub_bass_penalty * tonality_gate * mod_factor)
                .clamp(0.0, 1.0)
        })
        .collect();

    let smoothed = smooth(&raw_vocal, VOCAL_SMOOTH_RADIUS_FRAMES);
    let active_threshold = 0.35;
    let active_count = smoothed.iter().filter(|&&v| v >= active_threshold).count();
    let active_fraction = active_count as f32 / n as f32;
    let mean_strength = mean(&smoothed);
    let score =
        (0.60 * active_fraction + 0.40 * (mean_strength * 1.25).clamp(0.0, 1.0)).clamp(0.0, 1.0);

    let level = if score < 0.12 {
        VocalDensityLevel::Instrumental
    } else if score < 0.35 {
        VocalDensityLevel::Sparse
    } else if score < 0.65 {
        VocalDensityLevel::Moderate
    } else {
        VocalDensityLevel::Dense
    };

    let fallback_span = (duration_secs * 0.25).min(FALLBACK_END_ZONE_SECS);
    let (intro_start, intro_end) = analysis
        .intro
        .as_ref()
        .map(|m| (m.start_secs, m.end_secs))
        .unwrap_or((0.0, fallback_span));
    let (outro_start, outro_end) = analysis
        .outro
        .as_ref()
        .map(|m| (m.start_secs, m.end_secs))
        .unwrap_or(((duration_secs - fallback_span).max(0.0), duration_secs));

    let intro_vocal_fraction = vocal_fraction_in_range(
        &analysis.spectral_frames[..n],
        &smoothed,
        intro_start,
        intro_end,
        active_threshold,
    );
    let outro_vocal_fraction = vocal_fraction_in_range(
        &analysis.spectral_frames[..n],
        &smoothed,
        outro_start,
        outro_end,
        active_threshold,
    );

    let duration_factor = if duration_secs > 0.0 {
        (duration_secs as f32 / 8.0).clamp(0.25, 1.0)
    } else {
        (n as f32 / 300.0).clamp(0.25, 1.0)
    };
    let confidence = (duration_factor * (0.4 + 0.6 * energy.peak)).clamp(0.0, 1.0);

    (
        VocalDensityEstimate {
            score,
            level,
            active_fraction,
            intro_vocal_fraction,
            outro_vocal_fraction,
            confidence,
        },
        smoothed,
    )
}

fn vocal_fraction_in_range(
    frames: &[SpectralFrame],
    smoothed_vocal: &[f32],
    start_secs: f64,
    end_secs: f64,
    threshold: f32,
) -> f32 {
    if end_secs <= start_secs {
        return 0.0;
    }
    let mut total = 0usize;
    let mut active = 0usize;
    for (frame, &val) in frames.iter().zip(smoothed_vocal) {
        if frame.time_secs >= start_secs && frame.time_secs <= end_secs {
            total += 1;
            if val >= threshold {
                active += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        active as f32 / total as f32
    }
}

// ---------------------------------------------------------------------------
// Phrase structure summarization
// ---------------------------------------------------------------------------

fn summarize_phrase_structure(
    analysis: &TrackAnalysis,
    duration_secs: f64,
    tempo: Option<&TempoDescriptor>,
    smoothed_vocal: &[f32],
) -> PhraseStructureSummary {
    let beats_per_bar = analysis
        .meter
        .map(|m| m.meter.beats_per_bar())
        .or_else(|| tempo.map(|_| 4));

    let bar_duration_secs = if analysis.downbeats.len() >= 2 {
        let mut spacings: Vec<f64> = analysis
            .downbeats
            .windows(2)
            .map(|pair| pair[1].time_secs - pair[0].time_secs)
            .filter(|dt| dt.is_finite() && *dt > 0.25)
            .collect();
        if spacings.is_empty() {
            None
        } else {
            spacings.sort_by(|a, b| a.total_cmp(b));
            Some(spacings[spacings.len() / 2])
        }
    } else if let (Some(t), Some(bpb)) = (tempo, beats_per_bar) {
        if t.bpm > 0.0 {
            Some(60.0 / f64::from(t.bpm) * bpb as f64)
        } else {
            None
        }
    } else {
        None
    };

    let total_bars = if !analysis.downbeats.is_empty() {
        analysis.downbeats.len()
    } else if let Some(bar_dur) = bar_duration_secs {
        if duration_secs > 0.0 && bar_dur > 0.0 {
            (duration_secs / bar_dur).round() as usize
        } else {
            0
        }
    } else {
        0
    };

    let sections =
        build_phrase_sections(analysis, duration_secs, bar_duration_secs, smoothed_vocal);

    let (dominant_phrase_bars, phrase_alignment_score) =
        infer_dominant_phrase_bars(analysis, duration_secs, bar_duration_secs, total_bars);

    let intro_bars = sections
        .iter()
        .find(|s| s.role == PhraseRole::Intro)
        .and_then(|s| s.bar_count);
    let outro_bars = sections
        .iter()
        .find(|s| s.role == PhraseRole::Outro)
        .and_then(|s| s.bar_count);

    let mix_in_secs = analysis
        .intro
        .as_ref()
        .map(|m| m.start_secs)
        .or_else(|| analysis.downbeats.first().map(|d| d.time_secs))
        .or_else(|| (duration_secs > 0.0).then_some(0.0));

    let mix_out_secs = analysis.outro.as_ref().map(|m| m.start_secs).or_else(|| {
        if let Some(bar_dur) = bar_duration_secs {
            let target_phrase = dominant_phrase_bars.unwrap_or(8) as f64;
            let candidate = duration_secs - target_phrase * bar_dur;
            if candidate > bar_dur * 2.0 {
                Some(snap_to_downbeat(candidate, &analysis.downbeats))
            } else {
                None
            }
        } else {
            None
        }
    });

    let form_label = format_form_label(&sections);

    PhraseStructureSummary {
        total_bars,
        beats_per_bar,
        bar_duration_secs,
        dominant_phrase_bars,
        phrase_alignment_score,
        intro_bars,
        outro_bars,
        breakdown_count: analysis.breakdowns.len(),
        drop_count: analysis.drops.len(),
        mix_in_secs,
        mix_out_secs,
        form_label,
        sections,
    }
}

fn build_phrase_sections(
    analysis: &TrackAnalysis,
    duration_secs: f64,
    bar_duration_secs: Option<f64>,
    smoothed_vocal: &[f32],
) -> Vec<PhraseSection> {
    if duration_secs <= 0.0 {
        return Vec::new();
    }

    let mut span_markers: Vec<(PhraseRole, f64, f64, f32)> = Vec::new();
    if let Some(intro) = analysis.intro.as_ref() {
        let start = intro.start_secs.clamp(0.0, duration_secs);
        let end = intro.end_secs.clamp(start, duration_secs);
        if end > start {
            span_markers.push((PhraseRole::Intro, start, end, intro.confidence));
        }
    }
    for bd in &analysis.breakdowns {
        let start = bd.start_secs.clamp(0.0, duration_secs);
        let end = bd.end_secs.clamp(start, duration_secs);
        if end > start {
            span_markers.push((PhraseRole::Breakdown, start, end, bd.confidence));
        }
    }
    if let Some(outro) = analysis.outro.as_ref() {
        let start = outro.start_secs.clamp(0.0, duration_secs);
        let end = outro.end_secs.clamp(start, duration_secs);
        if end > start {
            span_markers.push((PhraseRole::Outro, start, end, outro.confidence));
        }
    }
    span_markers.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut drops: Vec<&SectionMarker> = analysis.drops.iter().collect();
    drops.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    let mut drop_idx = 0usize;

    let mut sections = Vec::new();
    let mut cursor = 0.0f64;

    for (role, raw_start, raw_end, conf) in span_markers {
        let start = raw_start.max(cursor);
        let end = raw_end.max(start);
        if start - cursor > 0.5 {
            emit_pending_drops(
                &drops,
                &mut drop_idx,
                cursor,
                start,
                analysis,
                bar_duration_secs,
                smoothed_vocal,
                &mut sections,
            );
            sections.push(make_phrase_section(
                PhraseRole::Main,
                cursor,
                start,
                0.70,
                analysis,
                bar_duration_secs,
                smoothed_vocal,
            ));
        }
        emit_pending_drops(
            &drops,
            &mut drop_idx,
            cursor,
            start,
            analysis,
            bar_duration_secs,
            smoothed_vocal,
            &mut sections,
        );
        if end > start {
            sections.push(make_phrase_section(
                role,
                start,
                end,
                conf,
                analysis,
                bar_duration_secs,
                smoothed_vocal,
            ));
            cursor = end;
        }
    }

    if duration_secs - cursor > 0.5 {
        emit_pending_drops(
            &drops,
            &mut drop_idx,
            cursor,
            duration_secs,
            analysis,
            bar_duration_secs,
            smoothed_vocal,
            &mut sections,
        );
        sections.push(make_phrase_section(
            PhraseRole::Main,
            cursor,
            duration_secs,
            0.70,
            analysis,
            bar_duration_secs,
            smoothed_vocal,
        ));
    }

    while drop_idx < drops.len() {
        let drop = drops[drop_idx];
        let t = drop.start_secs.clamp(0.0, duration_secs);
        sections.push(make_phrase_section(
            PhraseRole::Drop,
            t,
            t,
            drop.confidence,
            analysis,
            bar_duration_secs,
            smoothed_vocal,
        ));
        drop_idx += 1;
    }

    sections
}

#[allow(clippy::too_many_arguments)]
fn emit_pending_drops(
    drops: &[&SectionMarker],
    drop_idx: &mut usize,
    _min_t: f64,
    max_t: f64,
    analysis: &TrackAnalysis,
    bar_duration_secs: Option<f64>,
    smoothed_vocal: &[f32],
    sections: &mut Vec<PhraseSection>,
) {
    while *drop_idx < drops.len() {
        let drop = drops[*drop_idx];
        if drop.start_secs <= max_t + 0.05 {
            sections.push(make_phrase_section(
                PhraseRole::Drop,
                drop.start_secs,
                drop.start_secs,
                drop.confidence,
                analysis,
                bar_duration_secs,
                smoothed_vocal,
            ));
            *drop_idx += 1;
        } else {
            break;
        }
    }
}

fn make_phrase_section(
    role: PhraseRole,
    start_secs: f64,
    end_secs: f64,
    confidence: f32,
    analysis: &TrackAnalysis,
    bar_duration_secs: Option<f64>,
    smoothed_vocal: &[f32],
) -> PhraseSection {
    let (start_bar, end_bar, bar_count) = if let Some(bar_dur) = bar_duration_secs {
        if bar_dur > 0.0 {
            let sb = bar_index_for_time(start_secs, &analysis.downbeats, bar_dur);
            let eb = if (end_secs - start_secs).abs() < 1e-6 {
                sb
            } else {
                bar_index_for_time(end_secs, &analysis.downbeats, bar_dur).max(sb + 1)
            };
            (Some(sb), Some(eb), Some(eb.saturating_sub(sb)))
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };

    let mean_energy = mean_energy_in_range(&analysis.energy_curve, start_secs, end_secs);
    let vocal_density = if (end_secs - start_secs).abs() < 1e-6 || smoothed_vocal.is_empty() {
        0.0
    } else {
        let n = smoothed_vocal.len().min(analysis.spectral_frames.len());
        vocal_fraction_in_range(
            &analysis.spectral_frames[..n],
            &smoothed_vocal[..n],
            start_secs,
            end_secs,
            0.35,
        )
    };

    PhraseSection {
        role,
        start_secs,
        end_secs,
        start_bar,
        end_bar,
        bar_count,
        mean_energy,
        vocal_density,
        confidence: confidence.clamp(0.0, 1.0),
    }
}

fn bar_index_for_time(time_secs: f64, downbeats: &[TimedEvent], bar_dur: f64) -> usize {
    if !downbeats.is_empty() {
        let mut best_idx = 0usize;
        let mut best_dist = f64::INFINITY;
        for (idx, db) in downbeats.iter().enumerate() {
            let d = (db.time_secs - time_secs).abs();
            if d < best_dist {
                best_dist = d;
                best_idx = idx;
            }
        }
        if time_secs > downbeats[best_idx].time_secs + bar_dur * 0.5 {
            best_idx + ((time_secs - downbeats[best_idx].time_secs) / bar_dur).round() as usize
        } else {
            best_idx
        }
    } else {
        (time_secs / bar_dur).round().max(0.0) as usize
    }
}

fn mean_energy_in_range(energy: &[EnergyPoint], start_secs: f64, end_secs: f64) -> f32 {
    if energy.is_empty() {
        return 0.0;
    }
    if (end_secs - start_secs).abs() < 1e-6 {
        return energy
            .iter()
            .min_by(|a, b| {
                (a.time_secs - start_secs)
                    .abs()
                    .total_cmp(&(b.time_secs - start_secs).abs())
            })
            .map(|p| p.value)
            .unwrap_or(0.0);
    }
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for p in energy {
        if p.time_secs >= start_secs && p.time_secs <= end_secs {
            sum += p.value;
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f32 }
}

fn infer_dominant_phrase_bars(
    analysis: &TrackAnalysis,
    duration_secs: f64,
    bar_duration_secs: Option<f64>,
    total_bars: usize,
) -> (Option<usize>, f32) {
    let Some(bar_dur) = bar_duration_secs else {
        return (None, 0.0);
    };
    if total_bars < 4 || bar_dur <= 0.0 {
        return (None, 0.0);
    }

    let mut boundaries = Vec::new();
    if let Some(intro) = analysis.intro.as_ref() {
        boundaries.push(intro.end_secs);
    }
    if let Some(outro) = analysis.outro.as_ref() {
        boundaries.push(outro.start_secs);
    }
    for bd in &analysis.breakdowns {
        boundaries.push(bd.start_secs);
        boundaries.push(bd.end_secs);
    }
    for drop in &analysis.drops {
        boundaries.push(drop.start_secs);
    }

    let bar_alignment = if !boundaries.is_empty() {
        let total_align: f32 = boundaries
            .iter()
            .map(|&t| {
                let dist = if !analysis.downbeats.is_empty() {
                    analysis
                        .downbeats
                        .iter()
                        .map(|d| (d.time_secs - t).abs())
                        .fold(f64::INFINITY, f64::min)
                } else {
                    let rem = t.rem_euclid(bar_dur);
                    rem.min(bar_dur - rem)
                };
                (1.0 - (dist / (bar_dur * 0.5)).min(1.0)) as f32
            })
            .sum();
        (total_align / boundaries.len() as f32).clamp(0.0, 1.0)
    } else if !analysis.downbeats.is_empty() {
        mean(
            &analysis
                .downbeats
                .iter()
                .map(|d| d.confidence)
                .collect::<Vec<_>>(),
        )
    } else {
        0.5
    };

    // Convert boundary times to bar offsets; if sparse, also detect top bar-level energy shifts.
    let mut boundary_bars: Vec<f64> = boundaries
        .iter()
        .map(|&t| t / bar_dur)
        .filter(|&b| b >= 1.0 && b * bar_dur < duration_secs - bar_dur * 0.5)
        .collect();

    if boundary_bars.is_empty() && total_bars >= 8 && !analysis.energy_curve.is_empty() {
        let mut jumps: Vec<(usize, f32)> = (1..total_bars)
            .map(|bar| {
                let prev = mean_energy_in_range(
                    &analysis.energy_curve,
                    (bar - 1) as f64 * bar_dur,
                    bar as f64 * bar_dur,
                );
                let curr = mean_energy_in_range(
                    &analysis.energy_curve,
                    bar as f64 * bar_dur,
                    (bar + 1) as f64 * bar_dur,
                );
                (bar, (curr - prev).abs())
            })
            .collect();
        jumps.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (bar, jump) in jumps.into_iter().take(4) {
            if jump > 0.12 {
                boundary_bars.push(bar as f64);
            }
        }
    }

    if boundary_bars.is_empty() {
        let default_phrase = if total_bars >= 16 { 8 } else { 4 };
        return (Some(default_phrase), bar_alignment);
    }

    let origin = analysis
        .downbeats
        .first()
        .map(|d| d.time_secs / bar_dur)
        .unwrap_or(0.0);

    let mut best_phrase = 8usize;
    let mut best_score = -1.0f64;
    for &candidate in &[4usize, 8, 16, 32] {
        if candidate > total_bars && candidate > 8 {
            continue;
        }
        let period = candidate as f64;
        let align_sum: f64 = boundary_bars
            .iter()
            .map(|&b| {
                let shifted = (b - origin).max(0.0);
                let rem = shifted.rem_euclid(period);
                let dist = rem.min(period - rem);
                (1.0 - (dist / 1.5).min(1.0)).clamp(0.0, 1.0)
            })
            .sum();
        let mean_align = align_sum / boundary_bars.len() as f64;
        // Slight prior favoring standard 8/16-bar phrasing over 4-bar multiples when both align.
        let prior = match candidate {
            8 | 16 => 0.04,
            32 => 0.02,
            _ => 0.0,
        };
        let total = mean_align + prior;
        if total > best_score {
            best_score = total;
            best_phrase = candidate;
        }
    }

    let phrase_align = ((0.6 * bar_alignment as f64 + 0.4 * (best_score - 0.04).clamp(0.0, 1.0))
        as f32)
        .clamp(0.0, 1.0);
    (Some(best_phrase), phrase_align)
}

fn snap_to_downbeat(time_secs: f64, downbeats: &[TimedEvent]) -> f64 {
    if downbeats.is_empty() {
        return time_secs;
    }
    downbeats
        .iter()
        .min_by(|a, b| {
            (a.time_secs - time_secs)
                .abs()
                .total_cmp(&(b.time_secs - time_secs).abs())
        })
        .map(|d| d.time_secs)
        .unwrap_or(time_secs)
}

fn format_form_label(sections: &[PhraseSection]) -> String {
    if sections.is_empty() {
        return "none".to_owned();
    }
    sections
        .iter()
        .map(|s| match (s.role, s.bar_count) {
            (PhraseRole::Drop, _) => "D".to_owned(),
            (role, Some(bars)) if bars > 0 => format!("{}({bars}b)", role.short_code()),
            (role, _) => format!(
                "{}({:.0}s)",
                role.short_code(),
                (s.end_secs - s.start_secs).round()
            ),
        })
        .collect::<Vec<_>>()
        .join("-")
}

// ---------------------------------------------------------------------------
// Mixability scoring
// ---------------------------------------------------------------------------

fn score_mixability(
    analysis: &TrackAnalysis,
    duration_secs: f64,
    tempo: Option<&TempoDescriptor>,
    key: Option<&KeyDescriptor>,
    energy: &EnergySummary,
    vocal: &VocalDensityEstimate,
    phrase: &PhraseStructureSummary,
) -> MixabilitySummary {
    let beat_stability = score_beat_stability(analysis, tempo);
    let runway_score = score_runway(analysis, duration_secs, vocal);
    let harmonic_clarity = key
        .map(|k| k.estimate.confidence)
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let vocal_headroom = (1.0
        - 0.70 * vocal.score
        - 0.30 * vocal.intro_vocal_fraction.max(vocal.outro_vocal_fraction))
    .clamp(0.0, 1.0);

    let dynamic_health = (1.0 - ((energy.dynamic_range - 0.45).abs() / 0.55)).clamp(0.20, 1.0);
    let structural_clarity =
        (0.60 * phrase.phrase_alignment_score + 0.40 * dynamic_health).clamp(0.0, 1.0);

    let mut score = (0.35 * beat_stability
        + 0.30 * runway_score
        + 0.15 * harmonic_clarity
        + 0.12 * vocal_headroom
        + 0.08 * structural_clarity)
        .clamp(0.0, 1.0);

    if analysis.bpm.is_none() && analysis.beats.len() < 4 {
        score = score.min(0.30);
    }

    let tier = if score >= 0.70 {
        MixabilityTier::High
    } else if score >= 0.45 {
        MixabilityTier::Medium
    } else {
        MixabilityTier::Low
    };

    MixabilitySummary {
        score,
        tier,
        breakdown: MixabilityBreakdown {
            beat_stability,
            runway_score,
            harmonic_clarity,
            vocal_headroom,
            structural_clarity,
        },
    }
}

fn score_beat_stability(analysis: &TrackAnalysis, tempo: Option<&TempoDescriptor>) -> f32 {
    let Some(t) = tempo else {
        return 0.0;
    };
    if t.source == ValueSource::TagFallback && analysis.beats.len() < 4 {
        return 0.35 * t.confidence;
    }
    if analysis.beats.len() < 4 {
        return (0.45 * t.confidence).clamp(0.0, 1.0);
    }

    let mean_beat_conf = mean(
        &analysis
            .beats
            .iter()
            .map(|b| b.confidence)
            .collect::<Vec<_>>(),
    );
    let intervals: Vec<f32> = analysis
        .beats
        .windows(2)
        .map(|w| (w[1].time_secs - w[0].time_secs) as f32)
        .filter(|dt| dt.is_finite() && *dt > 0.0)
        .collect();
    let grid_regularity = if intervals.len() >= 2 {
        let m = mean(&intervals);
        if m > 1e-4 {
            let mad =
                intervals.iter().map(|dt| (dt - m).abs()).sum::<f32>() / intervals.len() as f32;
            (1.0 - (mad / m) / 0.15).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.5
    };

    let meter_conf = analysis.meter.map(|m| m.confidence).unwrap_or(0.30);
    (0.40 * t.confidence + 0.30 * mean_beat_conf + 0.15 * grid_regularity + 0.15 * meter_conf)
        .clamp(0.0, 1.0)
}

fn score_runway(analysis: &TrackAnalysis, duration_secs: f64, vocal: &VocalDensityEstimate) -> f32 {
    let fallback_span = (duration_secs * 0.25).min(FALLBACK_END_ZONE_SECS);
    let intro_score = zone_runway(
        analysis.intro.as_ref(),
        vocal.intro_vocal_fraction,
        &analysis.beats,
        0.0,
        fallback_span,
    );
    let outro_score = zone_runway(
        analysis.outro.as_ref(),
        vocal.outro_vocal_fraction,
        &analysis.beats,
        (duration_secs - fallback_span).max(0.0),
        duration_secs,
    );
    (0.5 * intro_score + 0.5 * outro_score).clamp(0.0, 1.0)
}

fn zone_runway(
    marker: Option<&SectionMarker>,
    vocal_fraction: f32,
    beats: &[TimedEvent],
    fallback_start: f64,
    fallback_end: f64,
) -> f32 {
    if let Some(m) = marker {
        let dur = (m.end_secs - m.start_secs).max(0.0) as f32;
        let len_score = (dur / 16.0).clamp(0.0, 1.0);
        let vocal_clear = (1.0 - 0.75 * vocal_fraction).clamp(0.0, 1.0);
        return (0.50 * len_score + 0.25 * m.confidence + 0.25 * vocal_clear).clamp(0.0, 1.0);
    }

    if fallback_end <= fallback_start {
        return 0.0;
    }
    let has_beats = beats
        .iter()
        .any(|b| b.time_secs >= fallback_start && b.time_secs <= fallback_end);
    if has_beats {
        ((1.0 - vocal_fraction) * 0.40).clamp(0.0, 0.40)
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Harmonic compatibility candidates
// ---------------------------------------------------------------------------

fn summarize_harmonic_candidates(key: Option<&KeyDescriptor>) -> HarmonicCompatibilitySummary {
    let Some(key_desc) = key else {
        return HarmonicCompatibilitySummary {
            primary_key: None,
            compatibility_confidence: 0.0,
            candidates: Vec::new(),
        };
    };

    let primary = &key_desc.estimate;
    let conf = primary.confidence.clamp(0.0, 1.0);
    let num = camelot_number(primary.pitch_class, primary.mode);
    let other_mode = match primary.mode {
        KeyMode::Major => KeyMode::Minor,
        KeyMode::Minor => KeyMode::Major,
    };

    let diagonal = match primary.mode {
        KeyMode::Minor => (wrap_camelot(num as i32 - 1), KeyMode::Major),
        KeyMode::Major => (wrap_camelot(num as i32 + 1), KeyMode::Minor),
    };
    let parallel_num = camelot_number(primary.pitch_class, other_mode);

    let specs = [
        (num, primary.mode, HarmonicRelation::SameKey, 1.00f32),
        (num, other_mode, HarmonicRelation::Relative, 0.95),
        (
            wrap_camelot(num as i32 + 1),
            primary.mode,
            HarmonicRelation::DominantFifth,
            0.90,
        ),
        (
            wrap_camelot(num as i32 - 1),
            primary.mode,
            HarmonicRelation::SubdominantFourth,
            0.90,
        ),
        (
            diagonal.0,
            diagonal.1,
            HarmonicRelation::DiagonalMoodShift,
            0.78,
        ),
        (
            parallel_num,
            other_mode,
            HarmonicRelation::ParallelMode,
            0.72,
        ),
        (
            wrap_camelot(num as i32 + 2),
            primary.mode,
            HarmonicRelation::WholeStepBoost,
            0.68,
        ),
    ];

    let mut candidates = Vec::with_capacity(specs.len());
    for (cand_num, cand_mode, relation, compatibility_score) in specs {
        let Some(pitch_class) = pitch_class_from_camelot(cand_num, cand_mode) else {
            continue;
        };
        if candidates
            .iter()
            .any(|c: &HarmonicCandidate| c.pitch_class == pitch_class && c.mode == cand_mode)
        {
            continue;
        }
        candidates.push(HarmonicCandidate {
            camelot: camelot(pitch_class, cand_mode).to_owned(),
            key_name: format!("{} {}", sharp_pitch_name(pitch_class), cand_mode.name()),
            pitch_class,
            mode: cand_mode,
            relation,
            compatibility_score,
            effective_score: (compatibility_score * conf).clamp(0.0, 1.0),
        });
    }

    HarmonicCompatibilitySummary {
        primary_key: Some(key_desc.clone()),
        compatibility_confidence: conf,
        candidates,
    }
}

fn wrap_camelot(number: i32) -> u8 {
    ((number - 1).rem_euclid(12) + 1) as u8
}

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

fn mean(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

fn smooth(values: &[f32], radius: usize) -> Vec<f32> {
    values
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let start = index.saturating_sub(radius);
            let end = (index + radius + 1).min(values.len());
            mean(&values[start..end])
        })
        .collect()
}

fn quantile(values: &[f32], fraction: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let position = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower as f32)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::{MeterEstimate, SectionKind, TempoEstimate, TrackAnalyzer};
    use crate::decode::{DecodedAudioInfo, TARGET_SAMPLE_RATE};

    fn empty_analysis(duration_secs: f64) -> TrackAnalysis {
        TrackAnalysis {
            duration_secs,
            bpm: None,
            beats: Vec::new(),
            downbeats: Vec::new(),
            meter: None,
            key: None,
            energy_curve: Vec::new(),
            spectral_frames: Vec::new(),
            intro: None,
            outro: None,
            breakdowns: Vec::new(),
            drops: Vec::new(),
        }
    }

    fn synthetic_frames(
        duration_secs: f64,
        fps: usize,
        mut make_point: impl FnMut(f64, usize) -> (f32, SpectralFrame),
    ) -> (Vec<EnergyPoint>, Vec<SpectralFrame>) {
        let total = (duration_secs * fps as f64).round() as usize;
        let mut energy = Vec::with_capacity(total);
        let mut spectral = Vec::with_capacity(total);
        for i in 0..total {
            let t = i as f64 / fps as f64;
            let (e, mut sf) = make_point(t, i);
            sf.time_secs = t;
            energy.push(EnergyPoint {
                time_secs: t,
                value: e,
            });
            spectral.push(sf);
        }
        (energy, spectral)
    }

    fn make_beats(duration_secs: f64, bpm: f64, bpb: usize) -> (Vec<TimedEvent>, Vec<TimedEvent>) {
        let period = 60.0 / bpm;
        let mut beats = Vec::new();
        let mut downbeats = Vec::new();
        let mut t = 0.0;
        let mut idx = 0usize;
        while t < duration_secs {
            let ev = TimedEvent {
                time_secs: t,
                confidence: 0.9,
            };
            if idx.is_multiple_of(bpb) {
                downbeats.push(ev);
            }
            beats.push(ev);
            t += period;
            idx += 1;
        }
        (beats, downbeats)
    }

    #[test]
    fn harmonic_candidates_follow_camelot_wheel_and_wrap_around() {
        let mut analysis = empty_analysis(120.0);
        analysis.key = Some(build_key_estimate(0, KeyMode::Minor, 0.80)); // C minor = 5A
        let features = extract_features(&analysis, None);
        let hc = &features.harmonic_compatibility;

        assert!((hc.compatibility_confidence - 0.80).abs() < 1e-6);
        let summary: Vec<(&str, &str, HarmonicRelation)> = hc
            .candidates
            .iter()
            .map(|c| (c.camelot.as_str(), c.key_name.as_str(), c.relation))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("5A", "C minor", HarmonicRelation::SameKey),
                ("5B", "D# major", HarmonicRelation::Relative),
                ("6A", "G minor", HarmonicRelation::DominantFifth),
                ("4A", "F minor", HarmonicRelation::SubdominantFourth),
                ("4B", "G# major", HarmonicRelation::DiagonalMoodShift),
                ("8B", "C major", HarmonicRelation::ParallelMode),
                ("7A", "D minor", HarmonicRelation::WholeStepBoost),
            ]
        );
        assert!((hc.candidates[0].compatibility_score - 1.0).abs() < 1e-6);
        assert!((hc.candidates[0].effective_score - 0.80).abs() < 1e-6);

        // Wrap-around check at 12A (C# minor): +1 -> 1A, +2 -> 2A, -1 -> 11A, diag -> 11B
        analysis.key = Some(build_key_estimate(1, KeyMode::Minor, 1.0));
        let wrapped = extract_features(&analysis, None);
        let camelots: Vec<&str> = wrapped
            .harmonic_compatibility
            .candidates
            .iter()
            .map(|c| c.camelot.as_str())
            .collect();
        assert_eq!(camelots, vec!["12A", "12B", "1A", "11A", "11B", "3B", "2A"]);
    }

    #[test]
    fn key_and_bpm_fall_back_to_track_meta_tags() {
        let analysis = empty_analysis(200.0);
        let meta = TrackMeta {
            file_path: "/music/test.mp3".to_owned(),
            title: None,
            artist: None,
            album: None,
            genre: Some("House".to_owned()),
            track_number: None,
            year: None,
            duration_secs: Some(200.0),
            bpm: Some(124.0),
            key: Some("F#m".to_owned()),
            comment: None,
        };

        let features = extract_features(&analysis, Some(&meta));
        let tempo = features.tempo.expect("tag bpm fallback");
        assert!((tempo.bpm - 124.0).abs() < 1e-4);
        assert_eq!(tempo.source, ValueSource::TagFallback);
        assert_eq!(tempo.band, TempoBand::HouseTechno);

        let key = features.key.expect("tag key fallback");
        assert_eq!(key.source, ValueSource::TagFallback);
        assert_eq!(key.estimate.name, "F# minor");
        assert_eq!(key.estimate.camelot, "11A");
        assert!(!features.harmonic_compatibility.candidates.is_empty());

        // Camelot tag parsing and missing-everything handling
        assert_eq!(parse_key_tag("8B").unwrap().name, "C major");
        assert_eq!(parse_key_tag("Bb").unwrap().name, "A# major");
        assert_eq!(parse_key_tag("invalid-tag"), None);

        let empty = extract_features(&empty_analysis(0.0), None);
        assert!(empty.harmonic_compatibility.candidates.is_empty());
        assert_eq!(empty.harmonic_compatibility.compatibility_confidence, 0.0);
    }

    #[test]
    fn vocal_density_separates_modulated_vocals_from_drums_pads_and_noise() {
        // 1. Sub-bass + hi-hat instrumental
        let mut instrumental = empty_analysis(20.0);
        let (e1, sf1) = synthetic_frames(20.0, 43, |_, _| {
            (
                0.7,
                SpectralFrame {
                    time_secs: 0.0,
                    low_ratio: 0.72,
                    mid_ratio: 0.08,
                    high_ratio: 0.20,
                    vocal_ratio: 0.06,
                    vocal_tonality: 0.25,
                    onset: 0.3,
                },
            )
        });
        instrumental.energy_curve = e1;
        instrumental.spectral_frames = sf1;
        let inst_feat = extract_features(&instrumental, None);
        assert_eq!(
            inst_feat.vocal_density.level,
            VocalDensityLevel::Instrumental
        );
        assert!(inst_feat.vocal_density.score < 0.12);

        // 2. Static unmodulated synth pad
        let mut static_pad = empty_analysis(20.0);
        let (e2, sf2) = synthetic_frames(20.0, 43, |_, _| {
            (
                0.7,
                SpectralFrame {
                    time_secs: 0.0,
                    low_ratio: 0.15,
                    mid_ratio: 0.75,
                    high_ratio: 0.10,
                    vocal_ratio: 0.75,
                    vocal_tonality: 0.90,
                    onset: 0.02,
                },
            )
        });
        static_pad.energy_curve = e2;
        static_pad.spectral_frames = sf2;
        let pad_feat = extract_features(&static_pad, None);
        assert!(
            pad_feat.vocal_density.score < 0.20,
            "static pad should stay low, got {}",
            pad_feat.vocal_density.score
        );

        // 3. Modulated tonal vocal track (4 Hz syllabic envelope modulation)
        let mut vocal_track = empty_analysis(20.0);
        let (e3, sf3) = synthetic_frames(20.0, 43, |t, _| {
            let syllable = 0.5 + 0.45 * (std::f64::consts::TAU * 4.0 * t).sin() as f32;
            (
                syllable,
                SpectralFrame {
                    time_secs: 0.0,
                    low_ratio: 0.15,
                    mid_ratio: 0.70,
                    high_ratio: 0.15,
                    vocal_ratio: 0.65,
                    vocal_tonality: 0.85,
                    onset: 0.15,
                },
            )
        });
        vocal_track.energy_curve = e3;
        vocal_track.spectral_frames = sf3;
        let vocal_feat = extract_features(&vocal_track, None);
        assert_eq!(vocal_feat.vocal_density.level, VocalDensityLevel::Dense);
        assert!(vocal_feat.vocal_density.score >= 0.65);
    }

    #[test]
    fn mixability_rewards_steady_clean_dj_tracks_and_penalizes_beatless_or_vocal_intros() {
        let duration = 64.0;
        let (beats, downbeats) = make_beats(duration, 120.0, 4); // 1 bar = 2.0s, 32 bars
        let (e_clean, sf_clean) = synthetic_frames(duration, 43, |t, _| {
            let in_intro = t < 16.0;
            let in_outro = t >= 48.0;
            let vocal_ratio = if in_intro || in_outro { 0.05 } else { 0.55 };
            let mod_e = if in_intro || in_outro {
                0.25
            } else {
                0.55 + 0.35 * (std::f64::consts::TAU * 4.0 * t).sin() as f32
            };
            (
                mod_e,
                SpectralFrame {
                    time_secs: 0.0,
                    low_ratio: if in_intro || in_outro { 0.70 } else { 0.25 },
                    mid_ratio: 0.55,
                    high_ratio: 0.20,
                    vocal_ratio,
                    vocal_tonality: 0.80,
                    onset: 0.20,
                },
            )
        });

        let clean = TrackAnalysis {
            duration_secs: duration,
            bpm: Some(TempoEstimate {
                bpm: 120.0,
                confidence: 0.92,
            }),
            beats: beats.clone(),
            downbeats: downbeats.clone(),
            meter: Some(MeterEstimate {
                meter: Meter::FourFour,
                confidence: 0.88,
            }),
            key: Some(build_key_estimate(9, KeyMode::Minor, 0.85)),
            energy_curve: e_clean,
            spectral_frames: sf_clean,
            intro: Some(SectionMarker {
                kind: SectionKind::Intro,
                start_secs: 0.0,
                end_secs: 16.0,
                confidence: 0.90,
            }),
            outro: Some(SectionMarker {
                kind: SectionKind::Outro,
                start_secs: 48.0,
                end_secs: 64.0,
                confidence: 0.90,
            }),
            breakdowns: Vec::new(),
            drops: Vec::new(),
        };

        let clean_feat = extract_features(&clean, None);
        assert_eq!(clean_feat.mixability.tier, MixabilityTier::High);
        assert!(clean_feat.mixability.score >= 0.70);
        assert!(clean_feat.vocal_density.intro_vocal_fraction < 0.15);

        // Beatless ambient track gets capped low
        let beatless = empty_analysis(64.0);
        let beatless_feat = extract_features(&beatless, None);
        assert_eq!(beatless_feat.mixability.tier, MixabilityTier::Low);
        assert!(beatless_feat.mixability.score <= 0.30);

        // Vocal-heavy intro reduces runway and vocal headroom
        let mut vocal_intro = clean.clone();
        let (e_vi, sf_vi) = synthetic_frames(duration, 43, |t, _| {
            let mod_e = 0.55 + 0.40 * (std::f64::consts::TAU * 4.0 * t).sin() as f32;
            (
                mod_e,
                SpectralFrame {
                    time_secs: 0.0,
                    low_ratio: 0.15,
                    mid_ratio: 0.70,
                    high_ratio: 0.15,
                    vocal_ratio: 0.70,
                    vocal_tonality: 0.85,
                    onset: 0.20,
                },
            )
        });
        vocal_intro.energy_curve = e_vi;
        vocal_intro.spectral_frames = sf_vi;
        let vi_feat = extract_features(&vocal_intro, None);
        assert!(
            vi_feat.mixability.breakdown.runway_score
                < clean_feat.mixability.breakdown.runway_score
        );
        assert!(
            vi_feat.mixability.breakdown.vocal_headroom
                < clean_feat.mixability.breakdown.vocal_headroom
        );
    }

    #[test]
    fn phrase_structure_summarizes_bars_phrases_and_form() {
        let duration = 96.0; // 48 bars at 120 BPM 4/4 (2s/bar)
        let (beats, downbeats) = make_beats(duration, 120.0, 4);
        let (energy, spectral) = synthetic_frames(duration, 43, |t, _| {
            let e = if !(16.0..80.0).contains(&t) {
                0.2
            } else if (48.0..56.0).contains(&t) {
                0.25
            } else {
                0.85
            };
            (
                e,
                SpectralFrame {
                    time_secs: 0.0,
                    low_ratio: 0.4,
                    mid_ratio: 0.4,
                    high_ratio: 0.2,
                    vocal_ratio: 0.3,
                    vocal_tonality: 0.5,
                    onset: 0.2,
                },
            )
        });

        let analysis = TrackAnalysis {
            duration_secs: duration,
            bpm: Some(TempoEstimate {
                bpm: 120.0,
                confidence: 0.9,
            }),
            beats,
            downbeats,
            meter: Some(MeterEstimate {
                meter: Meter::FourFour,
                confidence: 0.9,
            }),
            key: None,
            energy_curve: energy,
            spectral_frames: spectral,
            intro: Some(SectionMarker {
                kind: SectionKind::Intro,
                start_secs: 0.0,
                end_secs: 16.0,
                confidence: 0.85,
            }),
            outro: Some(SectionMarker {
                kind: SectionKind::Outro,
                start_secs: 80.0,
                end_secs: 96.0,
                confidence: 0.85,
            }),
            breakdowns: vec![SectionMarker {
                kind: SectionKind::Breakdown,
                start_secs: 48.0,
                end_secs: 56.0,
                confidence: 0.80,
            }],
            drops: vec![SectionMarker {
                kind: SectionKind::Drop,
                start_secs: 56.0,
                end_secs: 56.0,
                confidence: 0.85,
            }],
        };

        let feat = extract_features(&analysis, None);
        let ps = &feat.phrase_structure;
        assert_eq!(ps.total_bars, 48);
        assert_eq!(ps.intro_bars, Some(8));
        assert_eq!(ps.outro_bars, Some(8));
        assert_eq!(ps.breakdown_count, 1);
        assert_eq!(ps.drop_count, 1);
        assert!(matches!(ps.dominant_phrase_bars, Some(4 | 8 | 16)));
        assert!(ps.phrase_alignment_score > 0.85);
        assert_eq!(ps.mix_in_secs, Some(0.0));
        assert_eq!(ps.mix_out_secs, Some(80.0));
        assert_eq!(ps.form_label, "I(8b)-M(16b)-B(4b)-D-M(12b)-O(8b)");
    }

    #[test]
    fn end_to_end_analyzer_to_features_pipeline() {
        let segments = [
            (6.0, 0.04, 110.0),
            (10.0, 0.70, 261.625_58),
            (4.0, 0.05, 110.0),
            (10.0, 0.80, 261.625_58),
            (6.0, 0.04, 110.0),
        ];
        let mut samples = Vec::new();
        let mut offset = 0usize;
        for (secs, amp, freq) in segments {
            let len = (secs * TARGET_SAMPLE_RATE as f32) as usize;
            for i in 0..len {
                let t = (offset + i) as f32 / TARGET_SAMPLE_RATE as f32;
                samples.push(amp * (std::f32::consts::TAU * freq * t).sin());
            }
            offset += len;
        }

        let mut analyzer = TrackAnalyzer::new(TARGET_SAMPLE_RATE).unwrap();
        for chunk in samples.chunks(2_048) {
            analyzer.push_samples(chunk);
        }
        let info = DecodedAudioInfo {
            sample_count: samples.len(),
            sample_rate: TARGET_SAMPLE_RATE,
            original_sample_rate: TARGET_SAMPLE_RATE,
            original_channels: 1,
            duration_secs: samples.len() as f64 / TARGET_SAMPLE_RATE as f64,
        };
        let analysis = analyzer.finish(&info).unwrap();
        let features = extract_features(&analysis, None);

        assert!((features.duration_secs - info.duration_secs).abs() < 1e-6);
        assert!(features.phrase_structure.breakdown_count >= 1);
        assert!(features.phrase_structure.drop_count >= 1);
        assert!(!features.to_classification_summary().is_empty());
    }
}
