use std::{
    collections::HashMap,
    error::Error,
    ffi::OsString,
    io,
    path::{Path, PathBuf},
};

use crate::{
    analyze::{TrackAnalysis, TrackAnalyzer},
    classifier::{ClassificationResult, OllamaClassifier, TransitionDecision, TransitionType},
    decode, features,
    ingest::{self, IngestLevel, TrackMeta},
    planner::{self, PlannerTrack},
    renderer, transition_engine,
};

#[cfg(test)]
use crate::planner::ClassifierFeaturePacket;

const CLI_USAGE: &str = "Usage: rust-ollama-auto-dj [--gui | [--transition-type auto|long_blend|bass_swap|echo_out] <music_folder> [output.wav]]";

#[derive(Debug, Clone)]
pub struct PipelineOptions {
    pub music_folder: PathBuf,
    pub output_path: PathBuf,
    pub transition_type_override: Option<TransitionType>,
}

/// Summary of one planned transition, pairing the classifier result with the applied recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedTransition {
    pub outgoing_track: String,
    pub incoming_track: String,
    pub classifier_type: TransitionType,
    pub classifier_confidence: f32,
    pub applied_type: TransitionType,
    pub override_requested: bool,
    pub duration_secs: f64,
    pub blend_bars: u8,
    pub bass_swap_at: Option<f32>,
    pub echo_amount: Option<f32>,
    pub outgoing_cue_secs: f64,
    pub incoming_cue_secs: f64,
}

impl PlannedTransition {
    pub fn overridden(&self) -> bool {
        self.applied_type != self.classifier_type
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressLevel {
    Info,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineEvent {
    pub level: ProgressLevel,
    pub message: String,
}

impl PipelineEvent {
    fn info(message: impl Into<String>) -> Self {
        Self {
            level: ProgressLevel::Info,
            message: message.into(),
        }
    }

    fn warning(message: impl Into<String>) -> Self {
        Self {
            level: ProgressLevel::Warning,
            message: message.into(),
        }
    }
}

#[derive(Clone)]
struct PlannedEdge {
    classifier_decision: TransitionDecision,
    override_requested: bool,
    recipe: transition_engine::MixRecipe,
}

struct MixPlan {
    track_indices: Vec<usize>,
    edges: Vec<PlannedEdge>,
}

#[derive(Clone)]
struct SearchState {
    track_indices: Vec<usize>,
    edges: Vec<PlannedEdge>,
}

fn parse_transition_type_arg(value: &str) -> Result<Option<TransitionType>, String> {
    let trimmed = value.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    trimmed
        .parse::<TransitionType>()
        .map(Some)
        .map_err(|_| {
            format!(
                "Invalid transition type {value:?}. Expected one of: auto, long_blend, bass_swap, echo_out"
            )
        })
}

pub fn parse_cli_args(mut args: impl Iterator<Item = OsString>) -> Result<PipelineOptions, String> {
    let mut transition_type_override: Option<TransitionType> = None;
    let mut seen_transition_type = false;
    let mut positional: Vec<OsString> = Vec::new();

    while let Some(arg) = args.next() {
        if arg == "--transition-type" {
            if seen_transition_type {
                return Err(CLI_USAGE.to_owned());
            }
            let Some(raw_value) = args.next() else {
                return Err(format!("Missing value for --transition-type. {CLI_USAGE}"));
            };
            let value = raw_value
                .to_str()
                .ok_or_else(|| format!("Invalid UTF-8 value for --transition-type. {CLI_USAGE}"))?;
            transition_type_override = parse_transition_type_arg(value)?;
            seen_transition_type = true;
            continue;
        }
        if let Some(text) = arg.to_str() {
            if let Some(value) = text.strip_prefix("--transition-type=") {
                if seen_transition_type {
                    return Err(CLI_USAGE.to_owned());
                }
                transition_type_override = parse_transition_type_arg(value)?;
                seen_transition_type = true;
                continue;
            }
            if text.starts_with("--") {
                return Err(format!("Unknown option {text:?}. {CLI_USAGE}"));
            }
        }
        positional.push(arg);
    }

    let mut positional = positional.into_iter();
    let Some(music_folder) = positional.next() else {
        return Err(CLI_USAGE.to_owned());
    };
    let output_path = positional
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("mix.wav"));
    if positional.next().is_some() {
        return Err(CLI_USAGE.to_owned());
    }
    Ok(PipelineOptions {
        music_folder: music_folder.into(),
        output_path,
        transition_type_override,
    })
}

pub async fn run_pipeline(
    options: PipelineOptions,
    report: &mut dyn FnMut(PipelineEvent),
) -> Result<renderer::RenderSummary, Box<dyn Error + Send + Sync>> {
    run_pipeline_with_transitions(options, report, &mut |_| {}).await
}

pub async fn run_pipeline_with_transitions(
    options: PipelineOptions,
    report: &mut dyn FnMut(PipelineEvent),
    on_transition: &mut dyn FnMut(PlannedTransition),
) -> Result<renderer::RenderSummary, Box<dyn Error + Send + Sync>> {
    let mut tracks = ingest::ingest_folder_with_reporter(&options.music_folder, &mut |event| {
        let level = match event.level {
            IngestLevel::Info => ProgressLevel::Info,
            IngestLevel::Warning => ProgressLevel::Warning,
        };
        report(PipelineEvent {
            level,
            message: event.message,
        });
    })?;
    if tracks.is_empty() {
        return Err(other_error("no readable audio tracks were found"));
    }
    tracks.sort_by(|left, right| left.file_path.cmp(&right.file_path));
    report(PipelineEvent::info(format!(
        "Analyzing {} tracks",
        tracks.len()
    )));
    if let Some(override_type) = options.transition_type_override {
        report(PipelineEvent::info(format!(
            "Mix type override: {} (classifier will still run and report its recommendation)",
            override_type.label()
        )));
    }

    let descriptors = analyze_tracks(&tracks, report)?;
    let plan = if tracks.len() == 1 {
        MixPlan {
            track_indices: vec![0],
            edges: Vec::new(),
        }
    } else {
        let classifier = OllamaClassifier::from_env()?;
        build_renderable_plan(
            &tracks,
            &descriptors,
            &classifier,
            options.transition_type_override,
            report,
        )
        .await?
    };

    report(PipelineEvent::info("Planned sequence:"));
    for (position, &index) in plan.track_indices.iter().enumerate() {
        report(PipelineEvent::info(format!(
            "  {}. {}",
            position + 1,
            display_track(&tracks[index])
        )));
    }
    for (index, edge) in plan.edges.iter().enumerate() {
        let outgoing_index = plan.track_indices[index];
        let incoming_index = plan.track_indices[index + 1];
        let outgoing = &tracks[outgoing_index];
        let incoming = &tracks[incoming_index];
        let outgoing_features = &descriptors[outgoing_index];
        let incoming_features = &descriptors[incoming_index];
        let (description, quiet_window) =
            describe_transition(edge, outgoing_features, incoming_features);
        report(PipelineEvent::info(format!(
            "  Transition {} -> {}: {}",
            display_track(outgoing),
            display_track(incoming),
            description,
        )));
        on_transition(PlannedTransition {
            outgoing_track: display_track(outgoing).to_owned(),
            incoming_track: display_track(incoming).to_owned(),
            classifier_type: edge.classifier_decision.transition_type,
            classifier_confidence: edge.classifier_decision.confidence,
            applied_type: edge.recipe.transition_type,
            override_requested: edge.override_requested,
            duration_secs: edge.recipe.duration_secs,
            blend_bars: edge.recipe.blend_bars,
            bass_swap_at: edge.recipe.eq.bass_swap_at,
            echo_amount: edge.recipe.effects.echo.map(|echo| echo.amount),
            outgoing_cue_secs: edge.recipe.outgoing_cue_secs,
            incoming_cue_secs: edge.recipe.incoming_cue_secs,
        });
        if quiet_window {
            report(PipelineEvent::warning(
                "selected phrase window is quiet relative to its track average; the blend may be subtle.",
            ));
        }
    }

    let ordered_paths: Vec<PathBuf> = plan
        .track_indices
        .iter()
        .map(|&index| PathBuf::from(&tracks[index].file_path))
        .collect();
    let recipes: Vec<_> = plan.edges.iter().map(|edge| edge.recipe.clone()).collect();
    let rendered = renderer::render_sequence(&ordered_paths, &recipes, &options.output_path)?;
    report(PipelineEvent::info(format!(
        "Exported {} frames ({} Hz stereo PCM16) to {}",
        rendered.frames_written,
        rendered.sample_rate,
        rendered.output_path.display()
    )));
    Ok(rendered)
}

fn format_edge_decision(edge: &PlannedEdge) -> String {
    let classifier_label = edge.classifier_decision.transition_type.label();
    let confidence_pct = edge.classifier_decision.confidence * 100.0;
    let applied_label = edge.recipe.transition_type.label();
    let outcome = if edge.override_requested {
        if edge.recipe.transition_type != edge.classifier_decision.transition_type {
            format!("override {applied_label}")
        } else {
            format!("selected {applied_label} (matches classifier)")
        }
    } else {
        format!("applied {applied_label}")
    };
    let mut details = Vec::new();
    if let Some(swap) = edge.recipe.eq.bass_swap_at {
        details.push(format!("swap {:.0}%", swap * 100.0));
    }
    if let Some(echo) = edge.recipe.effects.echo {
        details.push(format!("effect {:.0}%", echo.amount * 100.0));
    }
    let detail_suffix = if details.is_empty() {
        String::new()
    } else {
        format!(" ({})", details.join(", "))
    };
    format!("Classifier: {classifier_label} ({confidence_pct:.0}%) -> {outcome}{detail_suffix}")
}

fn describe_transition(
    edge: &PlannedEdge,
    outgoing_features: &features::TrackFeatures,
    incoming_features: &features::TrackFeatures,
) -> (String, bool) {
    let recipe = &edge.recipe;
    let outgoing_activity =
        planner::window_activity_ratio(outgoing_features, recipe.window.outgoing);
    let incoming_activity =
        planner::window_activity_ratio(incoming_features, recipe.window.incoming);
    let activity_label = |activity: Option<f32>| {
        activity
            .map(|ratio| format!("{:.0}% avg", ratio * 100.0))
            .unwrap_or_else(|| "unavailable".to_owned())
    };
    let quiet_window = outgoing_activity.is_some_and(|ratio| ratio < 0.5)
        || incoming_activity.is_some_and(|ratio| ratio < 0.5);

    (
        format!(
            "{}; {:.2}s ({:.2} bars); outgoing cue {:.2}s, window {:.2}-{:.2}s ({}); incoming cue {:.2}s, window {:.2}-{:.2}s ({})",
            format_edge_decision(edge),
            recipe.duration_secs,
            recipe.duration_secs / recipe.bar_duration_secs,
            recipe.outgoing_cue_secs,
            recipe.window.outgoing.start_secs,
            recipe.window.outgoing.end_secs,
            activity_label(outgoing_activity),
            recipe.incoming_cue_secs,
            recipe.window.incoming.start_secs,
            recipe.window.incoming.end_secs,
            activity_label(incoming_activity),
        ),
        quiet_window,
    )
}

fn analyze_tracks(
    tracks: &[TrackMeta],
    report: &mut dyn FnMut(PipelineEvent),
) -> Result<Vec<features::TrackFeatures>, Box<dyn Error + Send + Sync>> {
    tracks
        .iter()
        .enumerate()
        .map(|(index, metadata)| {
            report(PipelineEvent::info(format!(
                "  [{}/{}] {}",
                index + 1,
                tracks.len(),
                display_track(metadata)
            )));
            let mut analyzer = TrackAnalyzer::new(decode::TARGET_SAMPLE_RATE)?;
            let decoded = decode::decode_file(Path::new(&metadata.file_path), |samples| {
                analyzer.push_samples(samples);
            })?;
            let analysis: TrackAnalysis = analyzer.finish(&decoded)?;
            Ok(features::extract_features(&analysis, Some(metadata)))
        })
        .collect()
}

#[cfg(test)]
fn build_structural_plan(
    tracks: &[TrackMeta],
    descriptors: &[features::TrackFeatures],
) -> Result<(Vec<usize>, Vec<ClassifierFeaturePacket>), io::Error> {
    if tracks.len() != descriptors.len() {
        return Err(io::Error::other(
            "track metadata and feature counts do not match",
        ));
    }
    if tracks.is_empty() {
        return Err(io::Error::other("no tracks are available to sequence"));
    }

    let mut starts: Vec<usize> = (0..tracks.len()).collect();
    starts.sort_by(|&left, &right| tracks[left].file_path.cmp(&tracks[right].file_path));
    for start in starts {
        let mut path = vec![start];
        let mut packets = Vec::with_capacity(tracks.len().saturating_sub(1));
        let remaining: Vec<usize> = (0..tracks.len()).filter(|&index| index != start).collect();
        if extend_structural_plan(tracks, descriptors, remaining, &mut path, &mut packets) {
            return Ok((path, packets));
        }
    }
    Err(io::Error::other(
        "no complete sequence with usable transition windows exists",
    ))
}

#[cfg(test)]
fn extend_structural_plan(
    tracks: &[TrackMeta],
    descriptors: &[features::TrackFeatures],
    remaining: Vec<usize>,
    path: &mut Vec<usize>,
    packets: &mut Vec<ClassifierFeaturePacket>,
) -> bool {
    if remaining.is_empty() {
        return true;
    }
    let current_index = *path.last().expect("a structural path always has a start");
    let current = PlannerTrack {
        metadata: &tracks[current_index],
        features: &descriptors[current_index],
    };
    let candidates: Vec<_> = remaining
        .iter()
        .map(|&index| PlannerTrack {
            metadata: &tracks[index],
            features: &descriptors[index],
        })
        .collect();

    for next in planner::rank_next_tracks(current, &candidates)
        .into_iter()
        .filter(|candidate| !candidate.transition_windows.is_empty())
    {
        let next_index = remaining
            .iter()
            .copied()
            .find(|&index| tracks[index].file_path == next.track.metadata.file_path)
            .expect("ranked candidates were constructed from remaining tracks");
        let packet = planner::create_feature_packets(current, std::slice::from_ref(&next))
            .pop()
            .expect("a ranked candidate always produces a feature packet");
        let next_remaining: Vec<_> = remaining
            .iter()
            .copied()
            .filter(|&index| index != next_index)
            .collect();
        path.push(next_index);
        packets.push(packet);
        if extend_structural_plan(tracks, descriptors, next_remaining, path, packets) {
            return true;
        }
        path.pop();
        packets.pop();
    }
    false
}

fn resolve_edge_decision(
    result: &ClassificationResult,
    override_type: Option<TransitionType>,
) -> (TransitionDecision, bool) {
    match override_type {
        Some(target) => (
            result.decision.with_override(target, &result.all_controls),
            true,
        ),
        None => (result.decision.clone(), false),
    }
}

async fn build_renderable_plan(
    tracks: &[TrackMeta],
    descriptors: &[features::TrackFeatures],
    classifier: &OllamaClassifier,
    transition_type_override: Option<TransitionType>,
    report: &mut dyn FnMut(PipelineEvent),
) -> Result<MixPlan, Box<dyn Error + Send + Sync>> {
    if tracks.len() != descriptors.len() {
        return Err(other_error(
            "track metadata and feature counts do not match",
        ));
    }
    if tracks.is_empty() {
        return Err(other_error("no tracks are available to sequence"));
    }

    let mut starts: Vec<usize> = (0..tracks.len()).collect();
    starts.sort_by(|&left, &right| tracks[left].file_path.cmp(&tracks[right].file_path));
    let mut states: Vec<SearchState> = starts
        .into_iter()
        .rev()
        .map(|start| SearchState {
            track_indices: vec![start],
            edges: Vec::with_capacity(tracks.len().saturating_sub(1)),
        })
        .collect();
    let mut classified_edges: HashMap<(usize, usize), PlannedEdge> = HashMap::new();

    while let Some(state) = states.pop() {
        if state.track_indices.len() == tracks.len() {
            return Ok(MixPlan {
                track_indices: state.track_indices,
                edges: state.edges,
            });
        }

        let current_index = *state
            .track_indices
            .last()
            .expect("search states have a start");
        let current = PlannerTrack {
            metadata: &tracks[current_index],
            features: &descriptors[current_index],
        };
        let remaining: Vec<usize> = (0..tracks.len())
            .filter(|index| !state.track_indices.contains(index))
            .collect();
        let candidates: Vec<_> = remaining
            .iter()
            .map(|&index| PlannerTrack {
                metadata: &tracks[index],
                features: &descriptors[index],
            })
            .collect();
        let ranked: Vec<_> = planner::rank_next_tracks(current, &candidates)
            .into_iter()
            .filter(|candidate| !candidate.transition_windows.is_empty())
            .collect();

        for next in ranked.into_iter().rev() {
            let next_index = remaining
                .iter()
                .copied()
                .find(|&index| tracks[index].file_path == next.track.metadata.file_path)
                .expect("ranked candidates were constructed from remaining tracks");
            let edge = if let Some(cached) = classified_edges.get(&(current_index, next_index)) {
                cached.clone()
            } else {
                let packet = planner::create_feature_packets(current, std::slice::from_ref(&next))
                    .pop()
                    .expect("a ranked candidate always produces a feature packet");
                report(PipelineEvent::info(format!(
                    "Classifying transition: {} -> {}",
                    display_track(&tracks[current_index]),
                    display_track(&tracks[next_index])
                )));
                let classification = classifier.classify_detailed(&packet).await?;
                let (applied_decision, override_requested) =
                    resolve_edge_decision(&classification, transition_type_override);
                let recipe = transition_engine::build_mix_recipe(
                    &packet,
                    &descriptors[current_index],
                    &descriptors[next_index],
                    &applied_decision,
                )?;
                let edge = PlannedEdge {
                    classifier_decision: classification.decision,
                    override_requested,
                    recipe,
                };
                report(PipelineEvent::info(format!(
                    "  {}; {:.1}s over {} bar(s), outgoing {:.1}-{:.1}s, incoming {:.1}-{:.1}s",
                    format_edge_decision(&edge),
                    edge.recipe.duration_secs,
                    edge.recipe.blend_bars,
                    edge.recipe.window.outgoing.start_secs,
                    edge.recipe.window.outgoing.end_secs,
                    edge.recipe.window.incoming.start_secs,
                    edge.recipe.window.incoming.end_secs,
                )));
                classified_edges.insert((current_index, next_index), edge.clone());
                edge
            };

            let mut next_state = state.clone();
            next_state.track_indices.push(next_index);
            next_state.edges.push(edge);
            let next_recipes: Vec<_> = next_state
                .edges
                .iter()
                .map(|edge| edge.recipe.clone())
                .collect();
            if renderer::validate_recipe_order(&next_recipes, renderer::OUTPUT_SAMPLE_RATE).is_ok()
            {
                states.push(next_state);
            }
        }
    }

    Err(other_error(
        "no complete renderable sequence exists after validating transition runway",
    ))
}

fn display_track(metadata: &TrackMeta) -> &str {
    metadata
        .title
        .as_deref()
        .filter(|title| !title.trim().is_empty())
        .unwrap_or(&metadata.file_path)
}

fn other_error(message: &str) -> Box<dyn Error + Send + Sync> {
    Box::new(io::Error::other(message.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        analyze::Meter,
        features::{
            EnergySummary, HarmonicCompatibilitySummary, MixabilityBreakdown, MixabilitySummary,
            MixabilityTier, PhraseRole, PhraseSection, PhraseStructureSummary, SpectralBalance,
            TempoBand, TempoDescriptor, ValueSource, VocalDensityEstimate, VocalDensityLevel,
        },
    };

    fn metadata(path: &str) -> TrackMeta {
        TrackMeta {
            file_path: path.to_owned(),
            title: None,
            artist: None,
            album: None,
            genre: None,
            track_number: None,
            year: None,
            duration_secs: Some(120.0),
            bpm: None,
            key: None,
            comment: None,
        }
    }

    fn features(energy: f32) -> features::TrackFeatures {
        features::TrackFeatures {
            duration_secs: 120.0,
            tempo: Some(TempoDescriptor {
                bpm: 120.0,
                confidence: 0.9,
                band: TempoBand::from_bpm(120.0),
                source: ValueSource::AudioAnalysis,
            }),
            meter: Some(Meter::FourFour),
            meter_confidence: 0.9,
            key: None,
            energy: EnergySummary {
                mean: energy,
                peak: energy,
                p10: 0.0,
                p90: 0.8,
                dynamic_range: 0.4,
                onset_density: 0.2,
                spectral_balance: SpectralBalance {
                    low_mean: 0.4,
                    mid_mean: 0.4,
                    high_mean: 0.2,
                    vocal_mean: 0.1,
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
                score: 0.8,
                tier: MixabilityTier::High,
                breakdown: MixabilityBreakdown {
                    beat_stability: 0.8,
                    runway_score: 0.8,
                    harmonic_clarity: 0.8,
                    vocal_headroom: 0.8,
                    structural_clarity: 0.8,
                },
            },
            phrase_structure: PhraseStructureSummary {
                total_bars: 60,
                beats_per_bar: Some(4),
                bar_duration_secs: Some(2.0),
                dominant_phrase_bars: Some(8),
                phrase_alignment_score: 0.9,
                intro_bars: Some(8),
                outro_bars: Some(8),
                breakdown_count: 0,
                drop_count: 0,
                mix_in_secs: Some(0.0),
                mix_out_secs: Some(80.0),
                form_label: String::new(),
                sections: vec![
                    PhraseSection {
                        role: PhraseRole::Intro,
                        start_secs: 0.0,
                        end_secs: 20.0,
                        start_bar: None,
                        end_bar: None,
                        bar_count: None,
                        mean_energy: energy,
                        vocal_density: 0.1,
                        confidence: 0.9,
                    },
                    PhraseSection {
                        role: PhraseRole::Outro,
                        start_secs: 80.0,
                        end_secs: 120.0,
                        start_bar: None,
                        end_bar: None,
                        bar_count: None,
                        mean_energy: energy,
                        vocal_density: 0.1,
                        confidence: 0.9,
                    },
                ],
            },
            harmonic_compatibility: HarmonicCompatibilitySummary {
                primary_key: None,
                compatibility_confidence: 0.0,
                candidates: Vec::new(),
            },
        }
    }

    #[test]
    fn cli_accepts_folder_and_optional_output_path() {
        let default = parse_cli_args([OsString::from("music")].into_iter()).unwrap();
        assert_eq!(default.music_folder, PathBuf::from("music"));
        assert_eq!(default.output_path, PathBuf::from("mix.wav"));
        assert_eq!(default.transition_type_override, None);

        let configured =
            parse_cli_args([OsString::from("music"), OsString::from("session.wav")].into_iter())
                .unwrap();
        assert_eq!(configured.output_path, PathBuf::from("session.wav"));
        assert_eq!(configured.transition_type_override, None);
    }

    #[test]
    fn cli_accepts_transition_type_flag_and_rejects_invalid_values() {
        let flag_before = parse_cli_args(
            [
                OsString::from("--transition-type"),
                OsString::from("bass_swap"),
                OsString::from("music"),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(
            flag_before.transition_type_override,
            Some(TransitionType::BassSwap)
        );
        assert_eq!(flag_before.music_folder, PathBuf::from("music"));
        assert_eq!(flag_before.output_path, PathBuf::from("mix.wav"));

        let flag_equals = parse_cli_args(
            [
                OsString::from("music"),
                OsString::from("out.wav"),
                OsString::from("--transition-type=echo_out"),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(
            flag_equals.transition_type_override,
            Some(TransitionType::EchoOut)
        );
        assert_eq!(flag_equals.output_path, PathBuf::from("out.wav"));

        let auto = parse_cli_args(
            [
                OsString::from("--transition-type"),
                OsString::from("auto"),
                OsString::from("music"),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(auto.transition_type_override, None);

        assert!(parse_cli_args([OsString::from("--transition-type")].into_iter()).is_err());
        assert!(
            parse_cli_args(
                [
                    OsString::from("--transition-type"),
                    OsString::from("cut"),
                    OsString::from("music"),
                ]
                .into_iter()
            )
            .is_err()
        );
        assert!(
            parse_cli_args(
                [
                    OsString::from("--transition-type=auto"),
                    OsString::from("--transition-type=echo_out"),
                    OsString::from("music"),
                ]
                .into_iter()
            )
            .is_err()
        );
        assert!(
            parse_cli_args([OsString::from("--unknown"), OsString::from("music")].into_iter())
                .is_err()
        );
    }

    #[test]
    fn resolve_edge_decision_and_description_report_classifier_and_override() {
        use crate::classifier::{ClassifiedControls, TransitionControls};

        let result = ClassificationResult {
            decision: TransitionDecision {
                transition_type: TransitionType::LongBlend,
                controls: TransitionControls {
                    blend_bars: Some(8),
                    bass_swap_position: None,
                    effect_amount: None,
                },
                confidence: 0.9,
            },
            all_controls: ClassifiedControls {
                blend_bars: Some(8),
                bass_swap_position: Some(0.5),
                effect_amount: Some(0.75),
            },
        };

        let (auto_decision, auto_override) = resolve_edge_decision(&result, None);
        assert!(!auto_override);
        assert_eq!(auto_decision.transition_type, TransitionType::LongBlend);

        let (override_decision, is_override) =
            resolve_edge_decision(&result, Some(TransitionType::EchoOut));
        assert!(is_override);
        assert_eq!(override_decision.transition_type, TransitionType::EchoOut);
        assert_eq!(override_decision.controls.effect_amount, Some(0.75));

        let (matching_override, matching_flag) =
            resolve_edge_decision(&result, Some(TransitionType::LongBlend));
        assert!(matching_flag);
        assert_eq!(matching_override.transition_type, TransitionType::LongBlend);

        let curr_meta = metadata("/library/a.flac");
        let cand_meta = metadata("/library/b.flac");
        let curr_features = features(0.5);
        let cand_features = features(0.5);
        let current = PlannerTrack {
            metadata: &curr_meta,
            features: &curr_features,
        };
        let ranked = planner::rank_next_tracks(
            current,
            &[PlannerTrack {
                metadata: &cand_meta,
                features: &cand_features,
            }],
        );
        let packet = planner::create_feature_packets(current, &ranked)
            .pop()
            .unwrap();
        let recipe = transition_engine::build_mix_recipe(
            &packet,
            &curr_features,
            &cand_features,
            &override_decision,
        )
        .unwrap();
        let edge = PlannedEdge {
            classifier_decision: result.decision.clone(),
            override_requested: is_override,
            recipe,
        };
        let (description, _) = describe_transition(&edge, &curr_features, &cand_features);
        assert!(description.contains("Classifier: Long Blend (90%)"));
        assert!(description.contains("override Echo Out"));
        assert!(description.contains("effect 75%"));

        let matching_recipe = transition_engine::build_mix_recipe(
            &packet,
            &curr_features,
            &cand_features,
            &matching_override,
        )
        .unwrap();
        let matching_edge = PlannedEdge {
            classifier_decision: result.decision,
            override_requested: matching_flag,
            recipe: matching_recipe,
        };
        let formatted_match = format_edge_decision(&matching_edge);
        assert!(formatted_match.contains("Classifier: Long Blend (90%)"));
        assert!(formatted_match.contains("selected Long Blend (matches classifier)"));
    }

    #[test]
    fn cli_rejects_missing_folder_and_extra_arguments() {
        assert!(parse_cli_args(std::iter::empty()).is_err());
        assert!(
            parse_cli_args(
                [
                    OsString::from("music"),
                    OsString::from("mix.wav"),
                    OsString::from("extra"),
                ]
                .into_iter()
            )
            .is_err()
        );
    }

    #[test]
    fn structural_plan_starts_by_path_and_ranks_compatible_candidates() {
        let tracks = vec![
            metadata("/library/c.flac"),
            metadata("/library/b.flac"),
            metadata("/library/a.flac"),
        ];
        let descriptors = vec![features(0.9), features(0.5), features(0.5)];

        let (track_indices, packets) = build_structural_plan(&tracks, &descriptors).unwrap();
        assert_eq!(track_indices, [2, 1, 0]);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].current.file_path, "/library/a.flac");
        assert_eq!(packets[0].candidate.file_path, "/library/b.flac");
        assert_eq!(packets[1].current.file_path, "/library/b.flac");
        assert_eq!(packets[1].candidate.file_path, "/library/c.flac");
    }

    #[test]
    fn structural_plan_backtracks_and_can_leave_the_first_path_track_for_last() {
        let tracks = vec![
            metadata("/library/a.flac"),
            metadata("/library/b.flac"),
            metadata("/library/c.flac"),
        ];
        let mut a_features = features(0.5);
        a_features.phrase_structure.mix_out_secs = None;
        a_features
            .phrase_structure
            .sections
            .retain(|section| section.role != PhraseRole::Outro);
        let descriptors = vec![a_features, features(0.5), features(0.5)];

        let (track_indices, packets) = build_structural_plan(&tracks, &descriptors).unwrap();
        assert_eq!(track_indices, [1, 2, 0]);
        assert_eq!(
            packets
                .iter()
                .map(|packet| packet.candidate.file_path.as_str())
                .collect::<Vec<_>>(),
            vec!["/library/c.flac", "/library/a.flac"]
        );
    }
}
