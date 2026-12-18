//! Deterministic DJ mix-recipe engine.
//!
//! Maps a planner `ClassifierFeaturePacket`, full outgoing/incoming
//! `TrackFeatures`, and a validated `TransitionDecision` into an actionable,
//! deterministic `MixRecipe` specifying fade curves, 3-band EQ automation,
//! optional loop parameters, and echo/filter/drop-cut behavior.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::classifier::{ClassifierError, TransitionDecision, TransitionType};
use crate::features::{PhraseRole, TrackFeatures};
use crate::planner::{
    ClassifierFeaturePacket, TrackFeaturePacket, TrackWindow, TransitionWindow,
    window_activity_ratio,
};

const DEFAULT_BEATS_PER_BAR: u8 = 4;
const DEFAULT_FALLBACK_BPM: f32 = 120.0;
const PHRASE_BAR_CANDIDATES: [u8; 6] = [1, 2, 4, 8, 12, 16];

// ---------------------------------------------------------------------------
// Options & Errors
// ---------------------------------------------------------------------------

/// Configuration knobs for deterministic recipe generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineOptions {
    /// Optional beats-per-bar override. When `None`, derives from `TrackFeatures::meter`
    /// (defaulting to 4).
    pub beats_per_bar: Option<u8>,
    /// Snap classifier `blend_bars` (1..=16) to `[1, 2, 4, 8, 12, 16]`.
    pub quantize_to_phrases: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            beats_per_bar: None,
            quantize_to_phrases: true,
        }
    }
}

/// Errors returned when inputs cannot yield a valid deterministic mix recipe.
#[derive(Debug)]
pub enum TransitionEngineError {
    InvalidDecision(ClassifierError),
    NoTransitionWindows,
    InvalidInput(String),
}

impl From<ClassifierError> for TransitionEngineError {
    fn from(error: ClassifierError) -> Self {
        Self::InvalidDecision(error)
    }
}

impl fmt::Display for TransitionEngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDecision(error) => write!(f, "invalid transition decision: {error}"),
            Self::NoTransitionWindows => {
                write!(f, "classifier feature packet has no transition windows")
            }
            Self::InvalidInput(message) => write!(f, "invalid mix-recipe input: {message}"),
        }
    }
}

impl std::error::Error for TransitionEngineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidDecision(error) => Some(error),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Recipe data model
// ---------------------------------------------------------------------------

/// Volume crossfader curve shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FadeCurve {
    Linear,
    EqualPower,
    Exponential,
    SCurve,
    HardCut,
}

/// Outgoing and incoming deck volume fade automation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FadeSpec {
    pub outgoing_curve: FadeCurve,
    pub incoming_curve: FadeCurve,
    pub outgoing_start_gain: f32,
    pub outgoing_end_gain: f32,
    pub incoming_start_gain: f32,
    pub incoming_end_gain: f32,
    pub overlap_ratio: f32,
}

/// One normalized EQ automation breakpoint (`position` and `level` in `0.0..=1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EqPoint {
    pub position: f32,
    pub level: f32,
}

/// Three-band isolator/EQ breakpoint curves for one deck.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeckEqAutomation {
    pub low: Vec<EqPoint>,
    pub mid: Vec<EqPoint>,
    pub high: Vec<EqPoint>,
}

/// Paired EQ automation across outgoing and incoming decks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EqAutomation {
    pub outgoing: DeckEqAutomation,
    pub incoming: DeckEqAutomation,
    pub bass_swap_at: Option<f32>,
}

/// Target deck for a loop or filter move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeckTarget {
    Outgoing,
    Incoming,
}

/// Why the engine inserted a loop into a mix recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopReason {
    ExtendShortWindow,
    HoldInstrumentalGroove,
    EchoTailAnchor,
}

/// Deterministic loop specification in power-of-two bars.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoopPlan {
    pub deck: DeckTarget,
    pub length_bars: u8,
    pub start_secs: f64,
    pub repeats: u8,
    pub reason: LoopReason,
}

/// Tempo-synced delay division for echo-out moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EchoDivision {
    Quarter,
    ThreeEighths,
    Half,
    OneBeat,
}

/// Echo/delay tail parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EchoSpec {
    pub amount: f32,
    pub beat_division: EchoDivision,
    pub feedback: f32,
    pub tail_bars: u8,
}

/// Filter topology for transitional sweeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterType {
    HighPass,
    LowPass,
}

/// Resonant filter sweep over the transition window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FilterSweepSpec {
    pub deck: DeckTarget,
    pub filter_type: FilterType,
    pub start_cutoff_hz: f32,
    pub end_cutoff_hz: f32,
    pub resonance: f32,
}

/// Instant cut point, optionally preceded by echo or filter tension.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DropCutSpec {
    pub cut_at: f32,
    pub pre_cut_echo: bool,
    pub pre_cut_filter: bool,
}

/// Combined echo, filter, and drop-cut automation for the transition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EffectsAutomation {
    pub echo: Option<EchoSpec>,
    pub filter: Option<FilterSweepSpec>,
    pub drop_cut: Option<DropCutSpec>,
}

/// Complete deterministic recipe ready for an audio renderer/executor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixRecipe {
    pub transition_type: TransitionType,
    pub window_index: usize,
    pub window: TransitionWindow,
    pub outgoing_cue_secs: f64,
    pub incoming_cue_secs: f64,
    pub blend_bars: u8,
    pub duration_secs: f64,
    pub reference_bpm: f32,
    pub bar_duration_secs: f64,
    pub tempo_matched: bool,
    pub incoming_tempo_ratio: f32,
    pub fade: FadeSpec,
    pub eq: EqAutomation,
    pub loop_plan: Option<LoopPlan>,
    pub effects: EffectsAutomation,
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Maps planner features, full track descriptors, and a validated classifier
/// decision into a deterministic `MixRecipe` using default `EngineOptions`.
pub fn build_mix_recipe(
    packet: &ClassifierFeaturePacket,
    current_features: &TrackFeatures,
    candidate_features: &TrackFeatures,
    decision: &TransitionDecision,
) -> Result<MixRecipe, TransitionEngineError> {
    build_mix_recipe_with_options(
        packet,
        current_features,
        candidate_features,
        decision,
        &EngineOptions::default(),
    )
}

/// Same as [`build_mix_recipe`], with explicit [`EngineOptions`].
pub fn build_mix_recipe_with_options(
    packet: &ClassifierFeaturePacket,
    current_features: &TrackFeatures,
    candidate_features: &TrackFeatures,
    decision: &TransitionDecision,
    options: &EngineOptions,
) -> Result<MixRecipe, TransitionEngineError> {
    decision.validate()?;
    validate_options(options)?;
    validate_inputs(packet, current_features, candidate_features)?;

    let timing = resolve_timing(packet, current_features, candidate_features, options);
    let target_bars = resolve_target_bars(decision, options);
    let (window_index, window) = select_transition_window(
        packet,
        decision.transition_type,
        f64::from(target_bars) * timing.bar_duration_secs,
        timing.bar_duration_secs,
        current_features,
        candidate_features,
    );

    let out_vocal = local_vocal_density(current_features, window.outgoing, true);
    let in_vocal = local_vocal_density(candidate_features, window.incoming, false);

    let (blend_bars, duration_secs, loop_plan) = resolve_duration_and_loop(
        decision,
        target_bars,
        window,
        timing.bar_duration_secs,
        out_vocal,
        in_vocal,
    );

    let fade = select_fade_spec(packet, decision, out_vocal, in_vocal);
    let eq = select_eq_automation(
        decision,
        current_features,
        candidate_features,
        out_vocal,
        in_vocal,
    );
    let effects = select_effects(
        packet,
        decision,
        timing.reference_bpm,
        out_vocal,
        in_vocal,
        blend_bars,
    );

    Ok(MixRecipe {
        transition_type: decision.transition_type,
        window_index,
        window,
        outgoing_cue_secs: window.outgoing.start_secs,
        incoming_cue_secs: window.incoming.start_secs,
        blend_bars,
        duration_secs,
        reference_bpm: timing.reference_bpm,
        bar_duration_secs: timing.bar_duration_secs,
        tempo_matched: timing.tempo_matched,
        incoming_tempo_ratio: timing.incoming_tempo_ratio,
        fade,
        eq,
        loop_plan,
        effects,
    })
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

fn validate_options(options: &EngineOptions) -> Result<(), TransitionEngineError> {
    if let Some(bpb) = options.beats_per_bar
        && !(1..=16).contains(&bpb)
    {
        return Err(TransitionEngineError::InvalidInput(format!(
            "beats_per_bar must be in 1..=16, got {bpb}"
        )));
    }
    Ok(())
}

fn validate_inputs(
    packet: &ClassifierFeaturePacket,
    current_features: &TrackFeatures,
    candidate_features: &TrackFeatures,
) -> Result<(), TransitionEngineError> {
    if packet.transition_windows.is_empty() {
        return Err(TransitionEngineError::NoTransitionWindows);
    }
    for (idx, w) in packet.transition_windows.iter().enumerate() {
        validate_window(w.outgoing, "outgoing", idx)?;
        validate_window(w.incoming, "incoming", idx)?;
    }
    if !packet.compatibility_score.is_finite() {
        return Err(TransitionEngineError::InvalidInput(
            "compatibility_score must be finite".to_owned(),
        ));
    }
    for (name, val) in [
        ("compatibility.tempo", packet.compatibility.tempo),
        ("compatibility.harmonic", packet.compatibility.harmonic),
        ("compatibility.energy", packet.compatibility.energy),
        ("compatibility.mixability", packet.compatibility.mixability),
    ] {
        if let Some(v) = val
            && !v.is_finite()
        {
            return Err(TransitionEngineError::InvalidInput(format!(
                "{name} must be finite"
            )));
        }
    }
    validate_track_packet(&packet.current, "current")?;
    validate_track_packet(&packet.candidate, "candidate")?;
    validate_track_features(current_features, "current_features")?;
    validate_track_features(candidate_features, "candidate_features")?;
    Ok(())
}

fn validate_window(
    window: TrackWindow,
    side: &str,
    idx: usize,
) -> Result<(), TransitionEngineError> {
    if !window.start_secs.is_finite()
        || !window.end_secs.is_finite()
        || window.start_secs < 0.0
        || window.end_secs <= window.start_secs
    {
        return Err(TransitionEngineError::InvalidInput(format!(
            "transition_windows[{idx}].{side} must be finite with 0.0 <= start_secs < end_secs"
        )));
    }
    Ok(())
}

fn validate_track_packet(
    track: &TrackFeaturePacket,
    role: &str,
) -> Result<(), TransitionEngineError> {
    if let Some(bpm) = track.bpm
        && (!bpm.is_finite() || bpm <= 0.0)
    {
        return Err(TransitionEngineError::InvalidInput(format!(
            "{role}.bpm must be finite and positive"
        )));
    }
    for (name, val) in [
        ("energy_mean", track.energy_mean),
        ("energy_dynamic_range", track.energy_dynamic_range),
        ("vocal_density", track.vocal_density),
        ("mixability", track.mixability),
    ] {
        if !val.is_finite() {
            return Err(TransitionEngineError::InvalidInput(format!(
                "{role}.{name} must be finite"
            )));
        }
    }
    Ok(())
}

fn validate_track_features(
    features: &TrackFeatures,
    role: &str,
) -> Result<(), TransitionEngineError> {
    if !features.duration_secs.is_finite() || features.duration_secs < 0.0 {
        return Err(TransitionEngineError::InvalidInput(format!(
            "{role}.duration_secs must be finite and non-negative"
        )));
    }
    if let Some(tempo) = features.tempo
        && (!tempo.bpm.is_finite() || tempo.bpm <= 0.0)
    {
        return Err(TransitionEngineError::InvalidInput(format!(
            "{role}.tempo.bpm must be finite and positive"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Timing, phrase snapping, and window selection
// ---------------------------------------------------------------------------

struct ResolvedTiming {
    reference_bpm: f32,
    tempo_matched: bool,
    incoming_tempo_ratio: f32,
    bar_duration_secs: f64,
}

fn resolve_timing(
    packet: &ClassifierFeaturePacket,
    current_features: &TrackFeatures,
    candidate_features: &TrackFeatures,
    options: &EngineOptions,
) -> ResolvedTiming {
    let beats_per_bar = options
        .beats_per_bar
        .or_else(|| current_features.meter.map(|m| m.beats_per_bar() as u8))
        .or_else(|| candidate_features.meter.map(|m| m.beats_per_bar() as u8))
        .unwrap_or(DEFAULT_BEATS_PER_BAR);

    let current_bpm = packet
        .current
        .bpm
        .or_else(|| current_features.tempo.map(|t| t.bpm))
        .filter(|b| b.is_finite() && *b > 0.0);
    let candidate_bpm = packet
        .candidate
        .bpm
        .or_else(|| candidate_features.tempo.map(|t| t.bpm))
        .filter(|b| b.is_finite() && *b > 0.0);

    let (reference_bpm, tempo_matched, incoming_tempo_ratio) = match (current_bpm, candidate_bpm) {
        (Some(curr), Some(cand)) => {
            let best_mult = [0.5f32, 1.0, 2.0]
                .into_iter()
                .min_by(|a, b| (cand * a - curr).abs().total_cmp(&(cand * b - curr).abs()))
                .unwrap_or(1.0);
            (curr, true, curr / (cand * best_mult))
        }
        (Some(curr), None) => (curr, false, 1.0),
        (None, Some(cand)) => (cand, false, 1.0),
        (None, None) => (DEFAULT_FALLBACK_BPM, false, 1.0),
    };

    let bar_duration_secs = if options.beats_per_bar.is_none() {
        current_features
            .phrase_structure
            .bar_duration_secs
            .filter(|d| d.is_finite() && *d > 0.2)
            .unwrap_or_else(|| 60.0 / f64::from(reference_bpm) * f64::from(beats_per_bar))
    } else {
        60.0 / f64::from(reference_bpm) * f64::from(beats_per_bar)
    };

    ResolvedTiming {
        reference_bpm,
        tempo_matched,
        incoming_tempo_ratio,
        bar_duration_secs,
    }
}

fn resolve_target_bars(decision: &TransitionDecision, options: &EngineOptions) -> u8 {
    match decision.transition_type {
        TransitionType::LongBlend | TransitionType::BassSwap => {
            let raw = decision.controls.blend_bars.unwrap_or(8);
            if options.quantize_to_phrases {
                snap_to_phrase_bars(raw)
            } else {
                raw
            }
        }
        TransitionType::EchoOut => {
            let amount = decision.controls.effect_amount.unwrap_or(0.5);
            if amount >= 0.65 {
                4
            } else if amount >= 0.25 {
                2
            } else {
                1
            }
        }
    }
}

/// Snaps an arbitrary `1..=16` bar count to the nearest DJ phrase multiple
/// `[1, 2, 4, 8, 12, 16]`, preferring power-of-two lengths on ties.
pub fn snap_to_phrase_bars(bars: u8) -> u8 {
    *PHRASE_BAR_CANDIDATES
        .iter()
        .min_by(|&&a, &&b| {
            a.abs_diff(bars)
                .cmp(&b.abs_diff(bars))
                .then_with(|| phrase_preference_rank(b).cmp(&phrase_preference_rank(a)))
        })
        .unwrap_or(&8)
}

fn phrase_preference_rank(bars: u8) -> u8 {
    match bars {
        8 => 5,
        16 => 4,
        4 => 3,
        2 => 2,
        12 => 1,
        _ => 0,
    }
}

fn select_transition_window(
    packet: &ClassifierFeaturePacket,
    transition_type: TransitionType,
    target_secs: f64,
    minimum_blend_secs: f64,
    current_features: &TrackFeatures,
    candidate_features: &TrackFeatures,
) -> (usize, TransitionWindow) {
    let mut best_idx = 0usize;
    let mut best_key = (
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );

    for (idx, w) in packet.transition_windows.iter().enumerate() {
        let out_dur = w.outgoing.end_secs - w.outgoing.start_secs;
        let in_dur = w.incoming.end_secs - w.incoming.start_secs;
        let min_side = out_dur.min(in_dur);

        let cue_bonus = {
            let out_err = packet
                .current
                .mix_out_secs
                .map(|c| (w.outgoing.start_secs - c).abs())
                .unwrap_or(0.0);
            let in_err = packet
                .candidate
                .mix_in_secs
                .map(|c| (w.incoming.start_secs - c).abs())
                .unwrap_or(0.0);
            -(out_err + in_err)
        };
        let one_bar_available = match transition_type {
            TransitionType::EchoOut => out_dur >= minimum_blend_secs,
            TransitionType::LongBlend | TransitionType::BassSwap => min_side >= minimum_blend_secs,
        };
        let activity_score = f64::from(
            window_activity_ratio(current_features, w.outgoing)
                .unwrap_or(1.0)
                .min(window_activity_ratio(candidate_features, w.incoming).unwrap_or(1.0)),
        );

        let key = match transition_type {
            TransitionType::EchoOut => {
                let fits = u8::from(out_dur + 0.1 >= target_secs);
                (
                    f64::from(fits),
                    f64::from(u8::from(one_bar_available)),
                    activity_score,
                    out_dur,
                    cue_bonus,
                )
            }
            TransitionType::LongBlend | TransitionType::BassSwap => {
                let fits = u8::from(min_side + 0.25 >= target_secs);
                let coverage = min_side.min(target_secs);
                (
                    f64::from(u8::from(one_bar_available)),
                    activity_score,
                    f64::from(fits),
                    coverage,
                    cue_bonus,
                )
            }
        };

        if key > best_key {
            best_key = key;
            best_idx = idx;
        }
    }

    (best_idx, packet.transition_windows[best_idx])
}

fn local_vocal_density(features: &TrackFeatures, window: TrackWindow, is_outgoing: bool) -> f32 {
    let mut weighted_sum = 0.0f64;
    let mut overlap_total = 0.0f64;

    for section in &features.phrase_structure.sections {
        if section.role == PhraseRole::Drop {
            continue;
        }
        let overlap_start = section.start_secs.max(window.start_secs);
        let overlap_end = section.end_secs.min(window.end_secs);
        if overlap_end > overlap_start {
            let weight = overlap_end - overlap_start;
            weighted_sum += f64::from(section.vocal_density.clamp(0.0, 1.0)) * weight;
            overlap_total += weight;
        }
    }

    if overlap_total > 0.0 {
        return (weighted_sum / overlap_total) as f32;
    }

    let zone_fallback = if is_outgoing {
        features.vocal_density.outro_vocal_fraction
    } else {
        features.vocal_density.intro_vocal_fraction
    };
    if zone_fallback > 0.0 || features.vocal_density.confidence > 0.0 {
        zone_fallback.clamp(0.0, 1.0)
    } else {
        features.vocal_density.score.clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Loop length & duration resolution
// ---------------------------------------------------------------------------

fn resolve_duration_and_loop(
    decision: &TransitionDecision,
    target_bars: u8,
    window: TransitionWindow,
    bar_duration_secs: f64,
    out_vocal: f32,
    in_vocal: f32,
) -> (u8, f64, Option<LoopPlan>) {
    let out_dur = window.outgoing.end_secs - window.outgoing.start_secs;
    let in_dur = window.incoming.end_secs - window.incoming.start_secs;

    if decision.transition_type == TransitionType::EchoOut {
        let effect_amount = decision.controls.effect_amount.unwrap_or(0.0);
        let out_bars_avail = out_dur / bar_duration_secs;
        let loop_plan = if (1.0..2.0).contains(&out_bars_avail) && effect_amount >= 0.60 {
            Some(LoopPlan {
                deck: DeckTarget::Outgoing,
                length_bars: 1,
                start_secs: window.outgoing.start_secs,
                repeats: target_bars.max(1),
                reason: LoopReason::EchoTailAnchor,
            })
        } else {
            None
        };
        return (
            target_bars,
            f64::from(target_bars) * bar_duration_secs,
            loop_plan,
        );
    }

    // Gradual blends: LongBlend & BassSwap
    let out_bars_avail = out_dur / bar_duration_secs;
    let in_bars_avail = in_dur / bar_duration_secs;
    let min_bars_avail = out_bars_avail.min(in_bars_avail);
    let target_f = f64::from(target_bars);

    if min_bars_avail + 0.25 < target_f {
        if min_bars_avail >= 1.0 {
            let (deck, start_secs, avail) = if out_bars_avail <= in_bars_avail {
                (
                    DeckTarget::Outgoing,
                    window.outgoing.start_secs,
                    out_bars_avail,
                )
            } else {
                (
                    DeckTarget::Incoming,
                    window.incoming.start_secs,
                    in_bars_avail,
                )
            };
            let length_bars = largest_power_of_two_fitting(avail, 8);
            let repeats = ((target_f / f64::from(length_bars)).ceil() as u8).clamp(1, 16);
            return (
                target_bars,
                target_f * bar_duration_secs,
                Some(LoopPlan {
                    deck,
                    length_bars,
                    start_secs,
                    repeats,
                    reason: LoopReason::ExtendShortWindow,
                }),
            );
        }

        // Shorter window cannot fit even a single bar: clamp cleanly without looping.
        let clamped_dur = out_dur.min(in_dur).max(0.01);
        return (1, clamped_dur, None);
    }

    // Both windows fit `target_bars`; add a groove loop when vocal density is high
    // to hold a clean phrase during overlap.
    if target_bars >= 4 && (out_vocal >= 0.55 || in_vocal >= 0.55) {
        let (deck, start_secs, avail) = if in_vocal >= out_vocal && in_bars_avail >= 2.0 {
            (
                DeckTarget::Incoming,
                window.incoming.start_secs,
                in_bars_avail,
            )
        } else if out_bars_avail >= 2.0 {
            (
                DeckTarget::Outgoing,
                window.outgoing.start_secs,
                out_bars_avail,
            )
        } else {
            return (target_bars, target_f * bar_duration_secs, None);
        };
        let max_loop = if target_bars >= 8 { 4 } else { 2 };
        let length_bars = largest_power_of_two_fitting(avail, max_loop);
        if length_bars >= 2 {
            let repeats = (target_bars / length_bars).max(1);
            return (
                target_bars,
                target_f * bar_duration_secs,
                Some(LoopPlan {
                    deck,
                    length_bars,
                    start_secs,
                    repeats,
                    reason: LoopReason::HoldInstrumentalGroove,
                }),
            );
        }
    }

    (target_bars, target_f * bar_duration_secs, None)
}

fn largest_power_of_two_fitting(available_bars: f64, max_bars: u8) -> u8 {
    for candidate in [8u8, 4, 2, 1] {
        if candidate <= max_bars && f64::from(candidate) <= available_bars + 0.05 {
            return candidate;
        }
    }
    1
}

// ---------------------------------------------------------------------------
// Fade curve selection
// ---------------------------------------------------------------------------

fn select_fade_spec(
    packet: &ClassifierFeaturePacket,
    decision: &TransitionDecision,
    out_vocal: f32,
    in_vocal: f32,
) -> FadeSpec {
    match decision.transition_type {
        TransitionType::EchoOut => {
            let hard_incoming = packet.candidate.energy_mean >= 0.55;
            FadeSpec {
                outgoing_curve: FadeCurve::Exponential,
                incoming_curve: if hard_incoming {
                    FadeCurve::HardCut
                } else {
                    FadeCurve::EqualPower
                },
                outgoing_start_gain: 1.0,
                outgoing_end_gain: 0.0,
                incoming_start_gain: if hard_incoming { 1.0 } else { 0.0 },
                incoming_end_gain: 1.0,
                overlap_ratio: if hard_incoming { 0.35 } else { 0.50 },
            }
        }
        TransitionType::LongBlend => {
            let energy_close = packet.compatibility.energy.unwrap_or(0.5) >= 0.75;
            let low_vocals = out_vocal.max(in_vocal) < 0.35;
            let (outgoing_curve, incoming_curve) = if energy_close && low_vocals {
                (FadeCurve::EqualPower, FadeCurve::EqualPower)
            } else {
                (FadeCurve::SCurve, FadeCurve::EqualPower)
            };
            FadeSpec {
                outgoing_curve,
                incoming_curve,
                outgoing_start_gain: 1.0,
                outgoing_end_gain: 0.0,
                incoming_start_gain: 0.20,
                incoming_end_gain: 1.0,
                overlap_ratio: 1.0,
            }
        }
        TransitionType::BassSwap => {
            let dense_mix =
                packet.current.energy_mean >= 0.75 && packet.candidate.energy_mean >= 0.75;
            FadeSpec {
                outgoing_curve: FadeCurve::SCurve,
                incoming_curve: if dense_mix {
                    FadeCurve::Linear
                } else {
                    FadeCurve::EqualPower
                },
                outgoing_start_gain: 1.0,
                outgoing_end_gain: 0.0,
                incoming_start_gain: 0.0,
                incoming_end_gain: 1.0,
                overlap_ratio: 1.0,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3-band EQ automation
// ---------------------------------------------------------------------------

fn select_eq_automation(
    decision: &TransitionDecision,
    current_features: &TrackFeatures,
    candidate_features: &TrackFeatures,
    out_vocal: f32,
    in_vocal: f32,
) -> EqAutomation {
    let vocal_clash = out_vocal >= 0.35 && in_vocal >= 0.35;
    let bright_highs = current_features.energy.spectral_balance.high_mean >= 0.30
        && candidate_features.energy.spectral_balance.high_mean >= 0.30;
    let in_high_start = if bright_highs { 0.65 } else { 0.75 };

    match decision.transition_type {
        TransitionType::EchoOut => EqAutomation {
            outgoing: DeckEqAutomation {
                low: vec![pt(0.0, 1.0), pt(0.35, 0.0), pt(1.0, 0.0)],
                mid: vec![pt(0.0, 1.0), pt(0.60, 0.45), pt(1.0, 0.0)],
                high: vec![pt(0.0, 1.0), pt(0.80, 0.65), pt(1.0, 0.0)],
            },
            incoming: flat_unity_eq(),
            bass_swap_at: None,
        },
        TransitionType::LongBlend => {
            let (out_mid, in_mid) = long_blend_mid_eq(vocal_clash);
            EqAutomation {
                outgoing: DeckEqAutomation {
                    low: vec![pt(0.0, 1.0), pt(0.42, 0.85), pt(0.58, 0.0), pt(1.0, 0.0)],
                    mid: out_mid,
                    high: vec![pt(0.0, 1.0), pt(0.65, 0.55), pt(1.0, 0.0)],
                },
                incoming: DeckEqAutomation {
                    low: vec![pt(0.0, 0.25), pt(0.35, 0.55), pt(0.55, 1.0), pt(1.0, 1.0)],
                    mid: in_mid,
                    high: vec![pt(0.0, in_high_start), pt(0.50, 0.90), pt(1.0, 1.0)],
                },
                bass_swap_at: Some(0.5),
            }
        }
        TransitionType::BassSwap => {
            let swap = decision
                .controls
                .bass_swap_position
                .unwrap_or(0.5)
                .clamp(0.10, 0.90);
            let pre = (swap - 0.04).max(0.0);
            let post = (swap + 0.04).min(1.0);
            let (out_mid, in_mid) = complementary_mid_eq(vocal_clash);

            EqAutomation {
                outgoing: DeckEqAutomation {
                    low: vec![pt(0.0, 1.0), pt(pre, 1.0), pt(post, 0.0), pt(1.0, 0.0)],
                    mid: out_mid,
                    high: vec![pt(0.0, 1.0), pt(0.70, 0.55), pt(1.0, 0.0)],
                },
                incoming: DeckEqAutomation {
                    low: vec![pt(0.0, 0.0), pt(pre, 0.0), pt(post, 1.0), pt(1.0, 1.0)],
                    mid: in_mid,
                    high: vec![pt(0.0, in_high_start), pt(0.45, 0.90), pt(1.0, 1.0)],
                },
                bass_swap_at: Some(swap),
            }
        }
    }
}

fn flat_unity_eq() -> DeckEqAutomation {
    let flat = vec![pt(0.0, 1.0), pt(1.0, 1.0)];
    DeckEqAutomation {
        low: flat.clone(),
        mid: flat.clone(),
        high: flat,
    }
}

fn complementary_mid_eq(vocal_clash: bool) -> (Vec<EqPoint>, Vec<EqPoint>) {
    if vocal_clash {
        (
            vec![pt(0.0, 1.0), pt(0.35, 0.45), pt(0.70, 0.20), pt(1.0, 0.0)],
            vec![pt(0.0, 0.25), pt(0.40, 0.35), pt(0.70, 0.85), pt(1.0, 1.0)],
        )
    } else {
        (
            vec![pt(0.0, 1.0), pt(0.50, 0.65), pt(1.0, 0.0)],
            vec![pt(0.0, 0.40), pt(0.50, 0.75), pt(1.0, 1.0)],
        )
    }
}

fn long_blend_mid_eq(vocal_clash: bool) -> (Vec<EqPoint>, Vec<EqPoint>) {
    if vocal_clash {
        (
            vec![pt(0.0, 1.0), pt(0.40, 0.45), pt(0.75, 0.20), pt(1.0, 0.0)],
            vec![pt(0.0, 0.50), pt(0.40, 0.70), pt(0.75, 0.92), pt(1.0, 1.0)],
        )
    } else {
        (
            vec![pt(0.0, 1.0), pt(0.50, 0.60), pt(1.0, 0.0)],
            vec![pt(0.0, 0.65), pt(0.50, 0.90), pt(1.0, 1.0)],
        )
    }
}

fn pt(position: f32, level: f32) -> EqPoint {
    EqPoint { position, level }
}

// ---------------------------------------------------------------------------
// Echo / filter / drop-cut behavior
// ---------------------------------------------------------------------------

fn select_effects(
    packet: &ClassifierFeaturePacket,
    decision: &TransitionDecision,
    reference_bpm: f32,
    out_vocal: f32,
    in_vocal: f32,
    blend_bars: u8,
) -> EffectsAutomation {
    let low_harmonic = packet.compatibility.harmonic.is_some_and(|h| h < 0.65);
    let energy_drop = packet.current.energy_mean - packet.candidate.energy_mean > 0.20;

    match decision.transition_type {
        TransitionType::EchoOut => {
            let amount = decision
                .controls
                .effect_amount
                .unwrap_or(0.5)
                .clamp(0.0, 1.0);
            let beat_division = if reference_bpm >= 140.0 {
                EchoDivision::Half
            } else if reference_bpm >= 115.0 {
                EchoDivision::ThreeEighths
            } else if reference_bpm >= 95.0 {
                EchoDivision::OneBeat
            } else {
                EchoDivision::Quarter
            };
            let echo = (amount > 0.05).then_some(EchoSpec {
                amount,
                beat_division,
                feedback: (0.25 + 0.55 * amount).clamp(0.0, 0.85),
                tail_bars: blend_bars.max(1),
            });
            let use_filter = amount >= 0.45 || out_vocal >= 0.40;
            let filter = use_filter.then_some(FilterSweepSpec {
                deck: DeckTarget::Outgoing,
                filter_type: FilterType::HighPass,
                start_cutoff_hz: 60.0,
                end_cutoff_hz: 2_400.0,
                resonance: 0.30,
            });
            let drop_cut = (packet.candidate.energy_mean >= 0.55).then_some(DropCutSpec {
                cut_at: 0.35,
                pre_cut_echo: echo.is_some(),
                pre_cut_filter: filter.is_some(),
            });
            EffectsAutomation {
                echo,
                filter,
                drop_cut,
            }
        }
        TransitionType::LongBlend => {
            let filter = (low_harmonic || energy_drop).then_some(FilterSweepSpec {
                deck: DeckTarget::Outgoing,
                filter_type: FilterType::HighPass,
                start_cutoff_hz: 40.0,
                end_cutoff_hz: 900.0,
                resonance: 0.20,
            });
            EffectsAutomation {
                echo: None,
                filter,
                drop_cut: None,
            }
        }
        TransitionType::BassSwap => {
            let vocal_clash = out_vocal >= 0.40 && in_vocal >= 0.40;
            let filter = (vocal_clash || low_harmonic).then_some(FilterSweepSpec {
                deck: DeckTarget::Outgoing,
                filter_type: FilterType::HighPass,
                start_cutoff_hz: 40.0,
                end_cutoff_hz: 1_100.0,
                resonance: 0.25,
            });
            EffectsAutomation {
                echo: None,
                filter,
                drop_cut: None,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::{KeyEstimate, KeyMode, Meter};
    use crate::classifier::TransitionControls;
    use crate::features::{
        EnergySummary, HarmonicCompatibilitySummary, KeyDescriptor, MixabilityBreakdown,
        MixabilitySummary, MixabilityTier, PhraseSection, PhraseStructureSummary, SpectralBalance,
        TempoBand, TempoDescriptor, ValueSource, VocalDensityEstimate, VocalDensityLevel,
    };
    use crate::planner::CompatibilityBreakdown;

    fn track_packet(path: &str, bpm: Option<f32>, energy: f32, vocal: f32) -> TrackFeaturePacket {
        TrackFeaturePacket {
            file_path: path.to_owned(),
            title: None,
            artist: None,
            bpm,
            camelot_key: Some("8A".to_owned()),
            energy_mean: energy,
            energy_dynamic_range: 0.3,
            vocal_density: vocal,
            mixability: 0.85,
            mix_in_secs: Some(0.0),
            mix_out_secs: Some(120.0),
        }
    }

    fn track_features(
        bpm: Option<f32>,
        meter: Option<Meter>,
        vocal_score: f32,
        intro_vocal: f32,
        outro_vocal: f32,
        sections: Vec<PhraseSection>,
    ) -> TrackFeatures {
        let bpb = meter.map(|m| m.beats_per_bar()).unwrap_or(4);
        let bar_dur = bpm.map(|b| 60.0 / f64::from(b) * bpb as f64);
        TrackFeatures {
            duration_secs: 180.0,
            tempo: bpm.map(|b| TempoDescriptor {
                bpm: b,
                confidence: 0.9,
                band: TempoBand::from_bpm(b),
                source: ValueSource::AudioAnalysis,
            }),
            meter,
            meter_confidence: 0.9,
            key: Some(KeyDescriptor {
                estimate: KeyEstimate {
                    pitch_class: 9,
                    mode: KeyMode::Minor,
                    name: "A minor".to_owned(),
                    camelot: "8A".to_owned(),
                    confidence: 0.85,
                },
                source: ValueSource::AudioAnalysis,
            }),
            energy: EnergySummary {
                mean: 0.6,
                peak: 0.9,
                p10: 0.2,
                p90: 0.8,
                dynamic_range: 0.6,
                onset_density: 0.2,
                spectral_balance: SpectralBalance {
                    low_mean: 0.4,
                    mid_mean: 0.4,
                    high_mean: 0.2,
                    vocal_mean: 0.2,
                },
            },
            vocal_density: VocalDensityEstimate {
                score: vocal_score,
                level: VocalDensityLevel::Moderate,
                active_fraction: vocal_score,
                intro_vocal_fraction: intro_vocal,
                outro_vocal_fraction: outro_vocal,
                confidence: 0.9,
            },
            mixability: MixabilitySummary {
                score: 0.85,
                tier: MixabilityTier::High,
                breakdown: MixabilityBreakdown {
                    beat_stability: 0.9,
                    runway_score: 0.9,
                    harmonic_clarity: 0.85,
                    vocal_headroom: 0.8,
                    structural_clarity: 0.85,
                },
            },
            phrase_structure: PhraseStructureSummary {
                total_bars: 90,
                beats_per_bar: Some(bpb),
                bar_duration_secs: bar_dur,
                dominant_phrase_bars: Some(8),
                phrase_alignment_score: 0.9,
                intro_bars: Some(8),
                outro_bars: Some(8),
                breakdown_count: 0,
                drop_count: 0,
                mix_in_secs: Some(0.0),
                mix_out_secs: Some(120.0),
                form_label: "I(8b)-M(74b)-O(8b)".to_owned(),
                sections,
            },
            harmonic_compatibility: HarmonicCompatibilitySummary {
                primary_key: None,
                compatibility_confidence: 0.85,
                candidates: Vec::new(),
            },
        }
    }

    fn base_packet(windows: Vec<TransitionWindow>) -> ClassifierFeaturePacket {
        ClassifierFeaturePacket {
            current: track_packet("/music/a.flac", Some(120.0), 0.6, 0.1),
            candidate: track_packet("/music/b.flac", Some(120.0), 0.6, 0.1),
            compatibility: CompatibilityBreakdown {
                tempo: Some(1.0),
                harmonic: Some(0.95),
                energy: Some(0.9),
                mixability: Some(0.85),
            },
            compatibility_score: 0.92,
            transition_windows: windows,
        }
    }

    fn long_window() -> TransitionWindow {
        TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 120.0,
                end_secs: 152.0, // 16 bars at 120 BPM
            },
            incoming: TrackWindow {
                start_secs: 0.0,
                end_secs: 32.0, // 16 bars at 120 BPM
            },
        }
    }

    #[test]
    fn recipe_is_deterministic_and_validates_inputs() {
        let packet = base_packet(vec![long_window()]);
        let curr = track_features(Some(120.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let cand = track_features(Some(120.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let decision = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(8),
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: 0.9,
        };

        let first = build_mix_recipe(&packet, &curr, &cand, &decision).unwrap();
        let second = build_mix_recipe(&packet, &curr, &cand, &decision).unwrap();
        assert_eq!(first, second);
        assert!(serde_json::to_string(&first).is_ok());

        // Invalid decision
        let bad_decision = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(4),
                bass_swap_position: None,
                effect_amount: Some(0.5),
            },
            confidence: 0.8,
        };
        assert!(matches!(
            build_mix_recipe(&packet, &curr, &cand, &bad_decision),
            Err(TransitionEngineError::InvalidDecision(_))
        ));

        // Empty windows
        let empty = base_packet(vec![]);
        assert!(matches!(
            build_mix_recipe(&empty, &curr, &cand, &decision),
            Err(TransitionEngineError::NoTransitionWindows)
        ));

        // Invalid beats_per_bar
        let bad_opts = EngineOptions {
            beats_per_bar: Some(0),
            quantize_to_phrases: true,
        };
        assert!(matches!(
            build_mix_recipe_with_options(&packet, &curr, &cand, &decision, &bad_opts),
            Err(TransitionEngineError::InvalidInput(_))
        ));
    }

    #[test]
    fn selects_best_fitting_window_and_handles_half_time_tempo_matching() {
        let short = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 100.0,
                end_secs: 104.0, // 2 bars
            },
            incoming: TrackWindow {
                start_secs: 0.0,
                end_secs: 4.0,
            },
        };
        let fitting = long_window();
        let mut packet = base_packet(vec![short, fitting]);
        packet.current.bpm = Some(120.0);
        packet.candidate.bpm = Some(60.0); // half-time

        let curr = track_features(Some(120.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let cand = track_features(Some(60.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let decision = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(8),
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: 0.9,
        };

        let recipe = build_mix_recipe(&packet, &curr, &cand, &decision).unwrap();
        assert_eq!(recipe.window_index, 1);
        assert!(recipe.tempo_matched);
        assert!((recipe.incoming_tempo_ratio - 1.0).abs() < 1e-6);
        assert!((recipe.bar_duration_secs - 2.0).abs() < 1e-6);
        assert_eq!(recipe.blend_bars, 8);
        assert!((recipe.duration_secs - 16.0).abs() < 1e-6);
        assert_eq!(recipe.loop_plan, None);

        packet.candidate.bpm = Some(240.0); // double-time
        let cand = track_features(Some(240.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let recipe = build_mix_recipe(&packet, &curr, &cand, &decision).unwrap();
        assert!((recipe.incoming_tempo_ratio - 1.0).abs() < 1e-6);
    }

    #[test]
    fn echo_out_prefers_a_one_bar_window_over_a_cue_near_sub_bar_window() {
        let short = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 120.0,
                end_secs: 120.5,
            },
            incoming: TrackWindow {
                start_secs: 0.0,
                end_secs: 0.5,
            },
        };
        let one_bar = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 100.0,
                end_secs: 102.0,
            },
            incoming: TrackWindow {
                start_secs: 20.0,
                end_secs: 22.0,
            },
        };
        let packet = base_packet(vec![short, one_bar]);
        let current = track_features(Some(120.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let candidate = track_features(Some(120.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let decision = TransitionDecision {
            transition_type: TransitionType::EchoOut,
            controls: TransitionControls {
                blend_bars: None,
                bass_swap_position: None,
                effect_amount: Some(0.7),
            },
            confidence: 0.9,
        };

        let recipe = build_mix_recipe(&packet, &current, &candidate, &decision).unwrap();

        assert_eq!(recipe.window_index, 1);
        assert!(recipe.duration_secs >= recipe.bar_duration_secs);
        assert!(recipe.loop_plan.is_some());
        assert!(window_activity_ratio(&current, one_bar.outgoing).is_none());
    }

    #[test]
    fn echo_out_prefers_the_more_active_window_after_fit_and_one_bar_checks() {
        let quiet_cue_near = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 120.0,
                end_secs: 152.0,
            },
            incoming: TrackWindow {
                start_secs: 0.0,
                end_secs: 32.0,
            },
        };
        let active_farther = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 112.0,
                end_secs: 120.0,
            },
            incoming: TrackWindow {
                start_secs: 16.0,
                end_secs: 24.0,
            },
        };
        let packet = base_packet(vec![quiet_cue_near, active_farther]);
        let section = |role, start_secs, end_secs, mean_energy| PhraseSection {
            role,
            start_secs,
            end_secs,
            start_bar: None,
            end_bar: None,
            bar_count: None,
            mean_energy,
            vocal_density: 0.1,
            confidence: 0.9,
        };
        let current = track_features(
            Some(120.0),
            Some(Meter::FourFour),
            0.1,
            0.1,
            0.1,
            vec![
                section(PhraseRole::Main, 16.0, 120.0, 0.8),
                section(PhraseRole::Outro, 120.0, 152.0, 0.05),
            ],
        );
        let candidate = track_features(
            Some(120.0),
            Some(Meter::FourFour),
            0.1,
            0.1,
            0.1,
            vec![
                section(PhraseRole::Intro, 0.0, 16.0, 0.05),
                section(PhraseRole::Main, 16.0, 152.0, 0.8),
            ],
        );
        let decision = TransitionDecision {
            transition_type: TransitionType::EchoOut,
            controls: TransitionControls {
                blend_bars: None,
                bass_swap_position: None,
                effect_amount: Some(0.7),
            },
            confidence: 0.9,
        };

        assert!(
            window_activity_ratio(&current, active_farther.outgoing)
                > window_activity_ratio(&current, quiet_cue_near.outgoing)
        );
        let recipe = build_mix_recipe(&packet, &current, &candidate, &decision).unwrap();

        assert_eq!(recipe.window_index, 1);
        assert_eq!(recipe.window, active_farther);
        assert_eq!(recipe.duration_secs, 8.0);
        assert!(recipe.duration_secs > 0.0);
        assert_eq!(recipe.loop_plan, None);
    }

    #[test]
    fn long_blend_prefers_active_phrase_windows_and_introduces_the_incoming_deck_early() {
        let windows = vec![
            TransitionWindow {
                outgoing: TrackWindow {
                    start_secs: 120.0,
                    end_secs: 152.0,
                },
                incoming: TrackWindow {
                    start_secs: 0.0,
                    end_secs: 16.0,
                },
            },
            TransitionWindow {
                outgoing: TrackWindow {
                    start_secs: 116.0,
                    end_secs: 120.0,
                },
                incoming: TrackWindow {
                    start_secs: 16.0,
                    end_secs: 48.0,
                },
            },
        ];
        let packet = base_packet(windows);

        let mut active_main = PhraseSection {
            role: PhraseRole::Main,
            start_secs: 16.0,
            end_secs: 120.0,
            start_bar: None,
            end_bar: None,
            bar_count: None,
            mean_energy: 0.8,
            vocal_density: 0.1,
            confidence: 0.9,
        };
        let mut quiet_outro = active_main;
        quiet_outro.role = PhraseRole::Outro;
        quiet_outro.start_secs = 120.0;
        quiet_outro.end_secs = 152.0;
        quiet_outro.mean_energy = 0.05;
        let current = track_features(
            Some(120.0),
            Some(Meter::FourFour),
            0.1,
            0.1,
            0.1,
            vec![active_main, quiet_outro],
        );

        let mut quiet_intro = active_main;
        quiet_intro.role = PhraseRole::Intro;
        quiet_intro.start_secs = 0.0;
        quiet_intro.end_secs = 16.0;
        quiet_intro.mean_energy = 0.05;
        active_main.end_secs = 48.0;
        let candidate = track_features(
            Some(120.0),
            Some(Meter::FourFour),
            0.1,
            0.1,
            0.1,
            vec![quiet_intro, active_main],
        );
        let decision = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(2),
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: 0.9,
        };

        let recipe = build_mix_recipe(&packet, &current, &candidate, &decision).unwrap();

        assert_eq!(recipe.window_index, 1);
        assert_eq!(recipe.outgoing_cue_secs, 116.0);
        assert_eq!(recipe.incoming_cue_secs, 16.0);
        assert_eq!(recipe.blend_bars, 2);
        assert_eq!(recipe.fade.incoming_start_gain, 0.20);
        assert_eq!(recipe.eq.incoming.low[0].level, 0.25);
        assert!(recipe.eq.incoming.mid[0].level > 0.4);
    }

    #[test]
    fn phrase_quantization_and_meter_affect_duration() {
        let packet = base_packet(vec![long_window()]);
        let curr_3_4 = track_features(Some(120.0), Some(Meter::ThreeFour), 0.1, 0.1, 0.1, vec![]);
        let cand = track_features(Some(120.0), Some(Meter::ThreeFour), 0.1, 0.1, 0.1, vec![]);
        let decision = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(7),
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: 0.85,
        };

        let snapped = build_mix_recipe(&packet, &curr_3_4, &cand, &decision).unwrap();
        assert_eq!(snapped.blend_bars, 8);
        assert!((snapped.duration_secs - 12.0).abs() < 1e-6); // 8 * 1.5s/bar in 3/4
        assert!((snapped.bar_duration_secs - 1.5).abs() < 1e-6);

        let exact_opts = EngineOptions {
            beats_per_bar: None,
            quantize_to_phrases: false,
        };
        let exact =
            build_mix_recipe_with_options(&packet, &curr_3_4, &cand, &decision, &exact_opts)
                .unwrap();
        assert_eq!(exact.blend_bars, 7);
        assert!((exact.duration_secs - 10.5).abs() < 1e-6);
    }

    #[test]
    fn fade_curves_and_eq_respond_to_local_section_vocals_and_bass_swap() {
        // Track A has vocals overall (0.7) ONLY in Main, while Outro (120..152s) is instrumental (0.05).
        let out_sections = vec![
            PhraseSection {
                role: PhraseRole::Main,
                start_secs: 16.0,
                end_secs: 120.0,
                start_bar: Some(8),
                end_bar: Some(60),
                bar_count: Some(52),
                mean_energy: 0.8,
                vocal_density: 0.85,
                confidence: 0.9,
            },
            PhraseSection {
                role: PhraseRole::Outro,
                start_secs: 120.0,
                end_secs: 152.0,
                start_bar: Some(60),
                end_bar: Some(76),
                bar_count: Some(16),
                mean_energy: 0.5,
                vocal_density: 0.05,
                confidence: 0.9,
            },
        ];
        let curr_clean_outro = track_features(
            Some(120.0),
            Some(Meter::FourFour),
            0.7,
            0.1,
            0.05,
            out_sections,
        );
        let cand_clean_intro =
            track_features(Some(120.0), Some(Meter::FourFour), 0.6, 0.05, 0.1, vec![]);

        let mut packet = base_packet(vec![long_window()]);
        packet.current.vocal_density = 0.7;
        packet.candidate.vocal_density = 0.6;
        let long_blend = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(8),
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: 0.9,
        };

        let clean_recipe =
            build_mix_recipe(&packet, &curr_clean_outro, &cand_clean_intro, &long_blend).unwrap();
        assert_eq!(clean_recipe.fade.outgoing_curve, FadeCurve::EqualPower);
        assert_eq!(clean_recipe.fade.incoming_curve, FadeCurve::EqualPower);
        assert_eq!(clean_recipe.fade.incoming_start_gain, 0.20);
        assert_eq!(clean_recipe.eq.incoming.low[0].level, 0.25);
        assert_eq!(clean_recipe.effects.filter, None);

        // Now both outro and intro have heavy vocals -> SCurve + mid-scoop EQ
        let curr_vocal_outro =
            track_features(Some(120.0), Some(Meter::FourFour), 0.7, 0.1, 0.65, vec![]);
        let cand_vocal_intro =
            track_features(Some(120.0), Some(Meter::FourFour), 0.7, 0.65, 0.1, vec![]);
        let clash_recipe =
            build_mix_recipe(&packet, &curr_vocal_outro, &cand_vocal_intro, &long_blend).unwrap();
        assert_eq!(clash_recipe.fade.outgoing_curve, FadeCurve::SCurve);
        assert!(clash_recipe.eq.outgoing.mid[1].level < 0.5);

        // BassSwap swaps low EQ precisely around bass_swap_position
        let bass_swap = TransitionDecision {
            transition_type: TransitionType::BassSwap,
            controls: TransitionControls {
                blend_bars: Some(8),
                bass_swap_position: Some(0.75),
                effect_amount: None,
            },
            confidence: 0.9,
        };
        let swap_recipe =
            build_mix_recipe(&packet, &curr_clean_outro, &cand_clean_intro, &bass_swap).unwrap();
        assert_eq!(swap_recipe.eq.bass_swap_at, Some(0.75));
        assert_eq!(swap_recipe.eq.incoming.low[1].level, 0.0);
        assert_eq!(swap_recipe.eq.incoming.low[2].level, 1.0);
        assert!((swap_recipe.eq.incoming.low[1].position - 0.71).abs() < 1e-5);
    }

    #[test]
    fn short_window_triggers_power_of_two_loop_extension() {
        let tight = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 120.0,
                end_secs: 152.0, // 16 bars
            },
            incoming: TrackWindow {
                start_secs: 0.0,
                end_secs: 8.0, // only 4 bars
            },
        };
        let packet = base_packet(vec![tight]);
        let curr = track_features(Some(120.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let cand = track_features(Some(120.0), Some(Meter::FourFour), 0.1, 0.1, 0.1, vec![]);
        let decision = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(16),
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: 0.9,
        };

        let recipe = build_mix_recipe(&packet, &curr, &cand, &decision).unwrap();
        let lp = recipe.loop_plan.expect("short incoming window should loop");
        assert_eq!(lp.deck, DeckTarget::Incoming);
        assert_eq!(lp.length_bars, 4);
        assert_eq!(lp.repeats, 4);
        assert_eq!(lp.reason, LoopReason::ExtendShortWindow);
    }

    #[test]
    fn echo_out_produces_an_audible_effect_transition() {
        let packet = base_packet(vec![long_window()]);
        let curr = track_features(Some(126.0), Some(Meter::FourFour), 0.2, 0.1, 0.2, vec![]);
        let cand = track_features(Some(126.0), Some(Meter::FourFour), 0.2, 0.1, 0.2, vec![]);

        let echo = TransitionDecision {
            transition_type: TransitionType::EchoOut,
            controls: TransitionControls {
                blend_bars: None,
                bass_swap_position: None,
                effect_amount: Some(0.75),
            },
            confidence: 0.9,
        };
        let echo_recipe = build_mix_recipe(&packet, &curr, &cand, &echo).unwrap();
        assert_eq!(echo_recipe.fade.outgoing_curve, FadeCurve::Exponential);
        assert_eq!(echo_recipe.blend_bars, 4);
        assert!(echo_recipe.duration_secs > 0.0);
        assert_eq!(echo_recipe.eq.outgoing.low[1], pt(0.35, 0.0));
        let echo_spec = echo_recipe.effects.echo.expect("echo spec");
        assert_eq!(echo_spec.beat_division, EchoDivision::ThreeEighths);
        assert!(echo_recipe.effects.filter.is_some());
        assert!(echo_recipe.effects.drop_cut.is_some());
    }
}
