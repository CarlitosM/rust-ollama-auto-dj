//! Deterministic next-track ranking and transition candidate generation.
//!
//! The planner consumes precomputed track descriptors. It does not decode
//! audio or invoke a classifier; it prepares typed feature packets for one.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::features::{HarmonicCandidate, KeyDescriptor, PhraseRole, PhraseSection, TrackFeatures};
use crate::ingest::TrackMeta;

const TEMPO_WEIGHT: f32 = 0.40;
const HARMONIC_WEIGHT: f32 = 0.30;
const ENERGY_WEIGHT: f32 = 0.20;
const MIXABILITY_WEIGHT: f32 = 0.10;
const MAX_CUE_SHIFT_BARS: f64 = 16.0;
const OUTGOING_ALTERNATIVE_BARS: [u8; 5] = [1, 2, 4, 8, 16];

/// A library track paired with its already-computed descriptors.
#[derive(Debug, Clone, Copy)]
pub struct PlannerTrack<'a> {
    pub metadata: &'a TrackMeta,
    pub features: &'a TrackFeatures,
}

/// A time range on one track, in seconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrackWindow {
    pub start_secs: f64,
    pub end_secs: f64,
}

/// A pair of track-relative windows that can be used to explore a blend.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransitionWindow {
    pub outgoing: TrackWindow,
    pub incoming: TrackWindow,
}

/// Compatibility components are optional where a descriptor is unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CompatibilityBreakdown {
    pub tempo: Option<f32>,
    pub harmonic: Option<f32>,
    pub energy: Option<f32>,
    pub mixability: Option<f32>,
}

impl CompatibilityBreakdown {
    /// Weighted mean over available components; returns `None` if all are missing.
    pub fn score(self) -> Option<f32> {
        let components = [
            (self.tempo, TEMPO_WEIGHT),
            (self.harmonic, HARMONIC_WEIGHT),
            (self.energy, ENERGY_WEIGHT),
            (self.mixability, MIXABILITY_WEIGHT),
        ];
        let mut weighted_sum = 0.0;
        let mut weight_sum = 0.0;
        for (value, weight) in components {
            if let Some(value) = value.filter(|v| v.is_finite()) {
                weighted_sum += value.clamp(0.0, 1.0) * weight;
                weight_sum += weight;
            }
        }
        (weight_sum > 0.0).then(|| (weighted_sum / weight_sum).clamp(0.0, 1.0))
    }
}

/// Ranked next-track option, with its score explanation and feasible cue pairs.
#[derive(Debug, Clone)]
pub struct RankedTrack<'a> {
    pub track: PlannerTrack<'a>,
    pub score: f32,
    pub compatibility: CompatibilityBreakdown,
    pub transition_windows: Vec<TransitionWindow>,
}

/// Classifier-facing identity and compact musical feature summary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrackFeaturePacket {
    pub file_path: String,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub bpm: Option<f32>,
    pub camelot_key: Option<String>,
    pub energy_mean: f32,
    pub energy_dynamic_range: f32,
    pub vocal_density: f32,
    pub mixability: f32,
    pub mix_in_secs: Option<f64>,
    pub mix_out_secs: Option<f64>,
}

/// Typed pairwise packet for a future transition classifier.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassifierFeaturePacket {
    pub current: TrackFeaturePacket,
    pub candidate: TrackFeaturePacket,
    pub compatibility: CompatibilityBreakdown,
    pub compatibility_score: f32,
    pub transition_windows: Vec<TransitionWindow>,
}

/// Rank possible next tracks and derive transition windows from existing cues.
///
/// Tracks with the current track's path are excluded. Candidates with no
/// comparable features remain eligible if at least one score component exists.
pub fn rank_next_tracks<'a>(
    current: PlannerTrack<'a>,
    candidates: &[PlannerTrack<'a>],
) -> Vec<RankedTrack<'a>> {
    let mut seen_paths = HashSet::new();
    let mut ranked = Vec::new();

    for &candidate in candidates {
        if candidate.metadata.file_path == current.metadata.file_path
            || !seen_paths.insert(candidate.metadata.file_path.as_str())
        {
            continue;
        }

        let compatibility = compare_features(current.features, candidate.features);
        let Some(score) = compatibility.score() else {
            continue;
        };
        ranked.push(RankedTrack {
            track: candidate,
            score,
            compatibility,
            transition_windows: transition_windows(current.features, candidate.features),
        });
    }

    ranked.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.track.metadata.file_path.cmp(&b.track.metadata.file_path))
    });
    ranked
}

/// Build packets from ranked options for downstream classifier evaluation.
pub fn create_feature_packets(
    current: PlannerTrack<'_>,
    ranked: &[RankedTrack<'_>],
) -> Vec<ClassifierFeaturePacket> {
    ranked
        .iter()
        .map(|option| ClassifierFeaturePacket {
            current: feature_packet(current),
            candidate: feature_packet(option.track),
            compatibility: option.compatibility,
            compatibility_score: option.score,
            transition_windows: option.transition_windows.clone(),
        })
        .collect()
}

fn compare_features(current: &TrackFeatures, candidate: &TrackFeatures) -> CompatibilityBreakdown {
    CompatibilityBreakdown {
        tempo: match (current.tempo, candidate.tempo) {
            (Some(current), Some(candidate)) => tempo_compatibility(current.bpm, candidate.bpm),
            _ => None,
        },
        harmonic: harmonic_compatibility(current, candidate),
        energy: energy_compatibility(current, candidate),
        mixability: finite_unit(candidate.mixability.score),
    }
}

fn tempo_compatibility(current_bpm: f32, candidate_bpm: f32) -> Option<f32> {
    if !current_bpm.is_finite()
        || !candidate_bpm.is_finite()
        || current_bpm <= 0.0
        || candidate_bpm <= 0.0
    {
        return None;
    }

    let ratio = candidate_bpm / current_bpm;
    let adjusted = [ratio, ratio * 2.0, ratio * 0.5]
        .into_iter()
        .filter(|value| value.is_finite())
        .min_by(|a, b| (a - 1.0).abs().total_cmp(&(b - 1.0).abs()))?;
    Some((1.0 - (adjusted - 1.0).abs()).clamp(0.0, 1.0))
}

fn harmonic_compatibility(current: &TrackFeatures, candidate: &TrackFeatures) -> Option<f32> {
    let current_key = current.key.as_ref()?;
    let candidate_key = candidate.key.as_ref()?;
    let forward = harmonic_match(&current.harmonic_compatibility.candidates, candidate_key);
    let reverse = harmonic_match(&candidate.harmonic_compatibility.candidates, current_key);
    match (forward, reverse) {
        (Some(a), Some(b)) => Some((a + b) * 0.5),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

fn harmonic_match(candidates: &[HarmonicCandidate], target: &KeyDescriptor) -> Option<f32> {
    candidates
        .iter()
        .find(|candidate| candidate.camelot == target.estimate.camelot)
        .and_then(|candidate| finite_unit(candidate.effective_score))
}

fn energy_compatibility(current: &TrackFeatures, candidate: &TrackFeatures) -> Option<f32> {
    let current_mean = finite_unit(current.energy.mean)?;
    let candidate_mean = finite_unit(candidate.energy.mean)?;
    let current_range = finite_unit(current.energy.dynamic_range)?;
    let candidate_range = finite_unit(candidate.energy.dynamic_range)?;
    let difference =
        0.7 * (current_mean - candidate_mean).abs() + 0.3 * (current_range - candidate_range).abs();
    Some((1.0 - difference).clamp(0.0, 1.0))
}

fn finite_unit(value: f32) -> Option<f32> {
    value.is_finite().then(|| value.clamp(0.0, 1.0))
}

fn transition_windows(outgoing: &TrackFeatures, incoming: &TrackFeatures) -> Vec<TransitionWindow> {
    let outgoing_windows = cue_windows(outgoing, PhraseRole::Outro, true);
    let incoming_windows = cue_windows(incoming, PhraseRole::Intro, false);
    let mut windows = Vec::new();

    for outgoing in &outgoing_windows {
        for incoming in &incoming_windows {
            windows.push(TransitionWindow {
                outgoing: *outgoing,
                incoming: *incoming,
            });
        }
    }
    windows.sort_by(|a, b| {
        let activity = |window: &TransitionWindow| {
            window_activity_ratio(outgoing, window.outgoing)
                .unwrap_or(1.0)
                .min(window_activity_ratio(incoming, window.incoming).unwrap_or(1.0))
        };
        activity(b).total_cmp(&activity(a))
    });
    windows
}

/// Estimate a window's phrase-section energy relative to the track average.
pub fn window_activity_ratio(features: &TrackFeatures, window: TrackWindow) -> Option<f32> {
    if !window.start_secs.is_finite()
        || !window.end_secs.is_finite()
        || window.end_secs <= window.start_secs
    {
        return None;
    }

    let track_mean = features.energy.mean;
    if !track_mean.is_finite() || track_mean <= f32::EPSILON {
        return None;
    }

    let mut weighted_energy = 0.0f64;
    let mut covered_secs = 0.0f64;
    for section in &features.phrase_structure.sections {
        if !section.mean_energy.is_finite() || section.end_secs <= section.start_secs {
            continue;
        }
        let overlap_start = window.start_secs.max(section.start_secs);
        let overlap_end = window.end_secs.min(section.end_secs);
        if overlap_end > overlap_start {
            let overlap_secs = overlap_end - overlap_start;
            weighted_energy += f64::from(section.mean_energy.max(0.0)) * overlap_secs;
            covered_secs += overlap_secs;
        }
    }
    if covered_secs <= 0.0 {
        return None;
    }

    Some(((weighted_energy / covered_secs) as f32 / track_mean).clamp(0.0, 2.0))
}

fn cue_windows(features: &TrackFeatures, role: PhraseRole, outgoing: bool) -> Vec<TrackWindow> {
    let duration = features.duration_secs;
    if !duration.is_finite() || duration <= 0.0 {
        return Vec::new();
    }

    let cue = if outgoing {
        features.phrase_structure.mix_out_secs
    } else {
        features.phrase_structure.mix_in_secs
    }
    .filter(|time| time.is_finite() && *time >= 0.0 && *time < duration);

    let sections: Vec<&PhraseSection> = features
        .phrase_structure
        .sections
        .iter()
        .filter(|section| {
            section.start_secs.is_finite()
                && section.end_secs.is_finite()
                && section.start_secs >= 0.0
                && section.end_secs <= duration
                && section.end_secs > section.start_secs
        })
        .collect();

    let mut windows = Vec::new();
    if let Some(cue) = cue {
        let matching_sections: Vec<_> = sections
            .iter()
            .filter(|section| {
                section.role == role && section.start_secs <= cue && cue < section.end_secs
            })
            .collect();
        if matching_sections.is_empty() && outgoing {
            windows.push(TrackWindow {
                start_secs: cue,
                end_secs: duration,
            });
        } else {
            for section in matching_sections {
                windows.push(TrackWindow {
                    start_secs: cue,
                    end_secs: section.end_secs,
                });
            }
        }

        if let Some(bar_duration) = features
            .phrase_structure
            .bar_duration_secs
            .filter(|bar| bar.is_finite() && *bar > 0.0)
        {
            let max_shift_secs = bar_duration * MAX_CUE_SHIFT_BARS;
            for section in sections
                .iter()
                .filter(|section| section.role == PhraseRole::Main)
            {
                if outgoing {
                    let cue_after_section = cue - section.end_secs;
                    if cue_after_section >= 0.0 && cue_after_section <= max_shift_secs {
                        for bars in OUTGOING_ALTERNATIVE_BARS {
                            let start_secs = section.end_secs - bar_duration * f64::from(bars);
                            if start_secs >= section.start_secs && start_secs < section.end_secs {
                                windows.push(TrackWindow {
                                    start_secs,
                                    end_secs: section.end_secs,
                                });
                            }
                        }
                    }
                } else {
                    let cue_to_section = section.start_secs - cue;
                    if cue_to_section >= 0.0 && cue_to_section <= max_shift_secs {
                        windows.push(TrackWindow {
                            start_secs: section.start_secs,
                            end_secs: section.end_secs,
                        });
                    }
                }
            }
        }
    } else {
        windows.extend(
            sections
                .iter()
                .filter(|section| section.role == role)
                .map(|section| TrackWindow {
                    start_secs: section.start_secs,
                    end_secs: section.end_secs,
                }),
        );
    }

    windows.sort_by(|a, b| {
        a.start_secs
            .total_cmp(&b.start_secs)
            .then_with(|| a.end_secs.total_cmp(&b.end_secs))
    });
    windows.dedup();
    windows
        .into_iter()
        .filter(|window| window.start_secs < window.end_secs)
        .collect()
}

fn feature_packet(track: PlannerTrack<'_>) -> TrackFeaturePacket {
    TrackFeaturePacket {
        file_path: track.metadata.file_path.clone(),
        title: track.metadata.title.clone(),
        artist: track.metadata.artist.clone(),
        bpm: track.features.tempo.map(|tempo| tempo.bpm),
        camelot_key: track
            .features
            .key
            .as_ref()
            .map(|key| key.estimate.camelot.clone()),
        energy_mean: track.features.energy.mean,
        energy_dynamic_range: track.features.energy.dynamic_range,
        vocal_density: track.features.vocal_density.score,
        mixability: track.features.mixability.score,
        mix_in_secs: track.features.phrase_structure.mix_in_secs,
        mix_out_secs: track.features.phrase_structure.mix_out_secs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::{KeyEstimate, KeyMode, Meter};
    use crate::features::{
        EnergySummary, HarmonicCompatibilitySummary, HarmonicRelation, MixabilityBreakdown,
        MixabilitySummary, MixabilityTier, PhraseStructureSummary, SpectralBalance, TempoBand,
        TempoDescriptor, ValueSource, VocalDensityEstimate, VocalDensityLevel,
    };

    fn metadata(path: &str) -> TrackMeta {
        TrackMeta {
            file_path: path.to_owned(),
            title: Some(path.to_owned()),
            artist: Some("Test Artist".to_owned()),
            album: None,
            genre: None,
            track_number: None,
            year: None,
            duration_secs: None,
            bpm: None,
            key: None,
            comment: None,
        }
    }

    fn features(
        bpm: Option<f32>,
        key: Option<(&str, u8, KeyMode, f32)>,
        energy: f32,
        dynamic_range: f32,
        mixability: f32,
        cues: Option<(f64, f64)>,
    ) -> TrackFeatures {
        let key = key.map(|(camelot, pitch_class, mode, confidence)| KeyDescriptor {
            estimate: KeyEstimate {
                pitch_class,
                mode,
                name: format!("{} {}", pitch_class, mode.name()),
                camelot: camelot.to_owned(),
                confidence,
            },
            source: ValueSource::AudioAnalysis,
        });
        let harmonic_candidates = key
            .as_ref()
            .map(|key| {
                vec![HarmonicCandidate {
                    camelot: key.estimate.camelot.clone(),
                    key_name: key.estimate.name.clone(),
                    pitch_class: key.estimate.pitch_class,
                    mode: key.estimate.mode,
                    relation: HarmonicRelation::SameKey,
                    compatibility_score: 1.0,
                    effective_score: key.estimate.confidence,
                }]
            })
            .unwrap_or_default();
        let tempo = bpm.map(|bpm| TempoDescriptor {
            bpm,
            confidence: 0.9,
            band: TempoBand::from_bpm(bpm),
            source: ValueSource::AudioAnalysis,
        });

        TrackFeatures {
            duration_secs: 120.0,
            tempo,
            meter: Some(Meter::FourFour),
            meter_confidence: 0.9,
            key: key.clone(),
            energy: EnergySummary {
                mean: energy,
                peak: energy,
                p10: 0.0,
                p90: dynamic_range,
                dynamic_range,
                onset_density: 0.2,
                spectral_balance: SpectralBalance {
                    low_mean: 0.4,
                    mid_mean: 0.4,
                    high_mean: 0.2,
                    vocal_mean: 0.2,
                },
            },
            vocal_density: VocalDensityEstimate {
                score: 0.2,
                level: VocalDensityLevel::Sparse,
                active_fraction: 0.2,
                intro_vocal_fraction: 0.1,
                outro_vocal_fraction: 0.1,
                confidence: 0.8,
            },
            mixability: MixabilitySummary {
                score: mixability,
                tier: MixabilityTier::High,
                breakdown: MixabilityBreakdown {
                    beat_stability: 0.9,
                    runway_score: 0.9,
                    harmonic_clarity: 0.9,
                    vocal_headroom: 0.9,
                    structural_clarity: 0.9,
                },
            },
            phrase_structure: PhraseStructureSummary {
                total_bars: 64,
                beats_per_bar: Some(4),
                bar_duration_secs: Some(2.0),
                dominant_phrase_bars: Some(8),
                phrase_alignment_score: 0.9,
                intro_bars: Some(8),
                outro_bars: Some(8),
                breakdown_count: 0,
                drop_count: 0,
                mix_in_secs: cues.map(|pair| pair.0),
                mix_out_secs: cues.map(|pair| pair.1),
                form_label: String::new(),
                sections: Vec::new(),
            },
            harmonic_compatibility: HarmonicCompatibilitySummary {
                primary_key: key,
                compatibility_confidence: 0.9,
                candidates: harmonic_candidates,
            },
        }
    }

    fn phrase(role: PhraseRole, start_secs: f64, end_secs: f64) -> PhraseSection {
        PhraseSection {
            role,
            start_secs,
            end_secs,
            start_bar: None,
            end_bar: None,
            bar_count: None,
            mean_energy: 0.5,
            vocal_density: 0.1,
            confidence: 0.9,
        }
    }

    fn track<'a>(metadata: &'a TrackMeta, features: &'a TrackFeatures) -> PlannerTrack<'a> {
        PlannerTrack { metadata, features }
    }

    #[test]
    fn tempo_compatibility_accepts_half_and_double_time() {
        assert_eq!(tempo_compatibility(120.0, 60.0), Some(1.0));
        assert_eq!(tempo_compatibility(120.0, 240.0), Some(1.0));
        assert_eq!(tempo_compatibility(120.0, 132.0), Some(0.9));
        assert_eq!(tempo_compatibility(0.0, 120.0), None);
    }

    #[test]
    fn ranking_is_descending_and_breaks_ties_by_path() {
        let current_meta = metadata("/library/current.flac");
        let current_features = features(
            Some(120.0),
            Some(("8A", 0, KeyMode::Minor, 0.9)),
            0.5,
            0.3,
            0.8,
            None,
        );
        let a_meta = metadata("/library/a.flac");
        let a_features = features(
            Some(120.0),
            Some(("8A", 0, KeyMode::Minor, 0.9)),
            0.5,
            0.3,
            0.8,
            None,
        );
        let z_meta = metadata("/library/z.flac");
        let z_features = features(
            Some(120.0),
            Some(("8A", 0, KeyMode::Minor, 0.9)),
            0.5,
            0.3,
            0.8,
            None,
        );
        let slow_meta = metadata("/library/slow.flac");
        let slow_features = features(Some(80.0), None, 0.9, 0.8, 0.2, None);

        let ranked = rank_next_tracks(
            track(&current_meta, &current_features),
            &[
                track(&z_meta, &z_features),
                track(&slow_meta, &slow_features),
                track(&a_meta, &a_features),
                track(&current_meta, &current_features),
            ],
        );

        assert_eq!(
            ranked
                .iter()
                .map(|candidate| candidate.track.metadata.file_path.as_str())
                .collect::<Vec<_>>(),
            vec!["/library/a.flac", "/library/z.flac", "/library/slow.flac"]
        );
        assert!(ranked[0].score > ranked[2].score);
    }

    #[test]
    fn missing_tempo_and_key_are_reported_without_invalid_scores() {
        let current_meta = metadata("/library/current.flac");
        let current_features = features(None, None, 0.5, 0.3, 0.8, None);
        let candidate_meta = metadata("/library/candidate.flac");
        let candidate_features = features(None, None, 0.5, 0.3, 0.8, None);

        let ranked = rank_next_tracks(
            track(&current_meta, &current_features),
            &[track(&candidate_meta, &candidate_features)],
        );

        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].compatibility.tempo, None);
        assert_eq!(ranked[0].compatibility.harmonic, None);
        assert!(ranked[0].score.is_finite());
        assert!((0.0..=1.0).contains(&ranked[0].score));
    }

    #[test]
    fn windows_pair_outro_and_intro_cues_and_require_incoming_structure() {
        let mut outgoing = features(None, None, 0.5, 0.3, 0.8, Some((0.0, 80.0)));
        outgoing.phrase_structure.sections = vec![phrase(PhraseRole::Outro, 80.0, 120.0)];
        let mut incoming = features(None, None, 0.5, 0.3, 0.8, Some((0.0, 80.0)));
        incoming.phrase_structure.sections = vec![phrase(PhraseRole::Intro, 0.0, 16.0)];
        let windows = transition_windows(&outgoing, &incoming);
        assert_eq!(
            windows,
            vec![TransitionWindow {
                outgoing: TrackWindow {
                    start_secs: 80.0,
                    end_secs: 120.0,
                },
                incoming: TrackWindow {
                    start_secs: 0.0,
                    end_secs: 16.0,
                },
            }]
        );

        incoming.phrase_structure.sections.clear();
        assert!(transition_windows(&outgoing, &incoming).is_empty());
    }

    #[test]
    fn windows_include_active_adjacent_main_phrases_and_rank_them_first() {
        let mut outgoing = features(None, None, 0.5, 0.3, 0.8, Some((0.0, 80.0)));
        let mut outgoing_main = phrase(PhraseRole::Main, 16.0, 80.0);
        outgoing_main.mean_energy = 0.8;
        let mut quiet_outro = phrase(PhraseRole::Outro, 80.0, 120.0);
        quiet_outro.mean_energy = 0.05;
        outgoing.phrase_structure.sections = vec![outgoing_main, quiet_outro];

        let mut incoming = features(None, None, 0.5, 0.3, 0.8, Some((0.0, 80.0)));
        let mut quiet_intro = phrase(PhraseRole::Intro, 0.0, 16.0);
        quiet_intro.mean_energy = 0.05;
        let mut incoming_main = phrase(PhraseRole::Main, 16.0, 120.0);
        incoming_main.mean_energy = 0.8;
        incoming.phrase_structure.sections = vec![quiet_intro, incoming_main];

        let windows = transition_windows(&outgoing, &incoming);
        let active_pair = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 76.0,
                end_secs: 80.0,
            },
            incoming: TrackWindow {
                start_secs: 16.0,
                end_secs: 120.0,
            },
        };
        let quiet_pair = TransitionWindow {
            outgoing: TrackWindow {
                start_secs: 80.0,
                end_secs: 120.0,
            },
            incoming: TrackWindow {
                start_secs: 0.0,
                end_secs: 16.0,
            },
        };

        assert!(windows.contains(&active_pair));
        assert!(windows.contains(&quiet_pair));
        assert!(
            windows.iter().position(|window| *window == active_pair)
                < windows.iter().position(|window| *window == quiet_pair)
        );
        assert!(
            window_activity_ratio(&outgoing, active_pair.outgoing)
                > window_activity_ratio(&outgoing, quiet_pair.outgoing)
        );
    }

    #[test]
    fn classifier_packets_include_identity_scores_and_transition_windows() {
        let current_meta = metadata("/library/current.flac");
        let mut current_features = features(
            Some(120.0),
            Some(("8A", 0, KeyMode::Minor, 0.9)),
            0.5,
            0.3,
            0.8,
            Some((0.0, 80.0)),
        );
        current_features.phrase_structure.sections = vec![phrase(PhraseRole::Outro, 80.0, 120.0)];
        let candidate_meta = metadata("/library/candidate.flac");
        let mut candidate_features = features(
            Some(120.0),
            Some(("8A", 0, KeyMode::Minor, 0.9)),
            0.5,
            0.3,
            0.8,
            Some((0.0, 80.0)),
        );
        candidate_features.phrase_structure.sections = vec![phrase(PhraseRole::Intro, 0.0, 16.0)];
        let current = track(&current_meta, &current_features);
        let ranked = rank_next_tracks(current, &[track(&candidate_meta, &candidate_features)]);
        let packets = create_feature_packets(current, &ranked);

        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].current.file_path, "/library/current.flac");
        assert_eq!(packets[0].candidate.file_path, "/library/candidate.flac");
        assert_eq!(packets[0].candidate.camelot_key.as_deref(), Some("8A"));
        assert_eq!(packets[0].transition_windows, ranked[0].transition_windows);
        assert_eq!(packets[0].compatibility_score, ranked[0].score);
    }
}
