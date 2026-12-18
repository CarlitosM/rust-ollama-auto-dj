//! Deterministic offline audio rendering from source tracks and mix recipes.

use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::{
    decode::decode_stereo_file_with_target_rate,
    export::{ExportError, WavExporter},
    transition_engine::{
        DeckEqAutomation, DeckTarget, EchoDivision, FadeCurve, FilterType, LoopPlan, MixRecipe,
    },
};

pub const OUTPUT_SAMPLE_RATE: u32 = 44_100;
const WSOLA_WINDOW_FRAMES: usize = 2_048;
const WSOLA_OVERLAP_FRAMES: usize = 512;
const WSOLA_SEARCH_FRAMES: usize = 128;

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub sample_rate: u32,
    pub overwrite: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            sample_rate: OUTPUT_SAMPLE_RATE,
            overwrite: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderSummary {
    pub output_path: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames_written: u64,
}

#[derive(Debug)]
pub enum RendererError {
    Io(std::io::Error),
    Decode(String),
    Wav(hound::Error),
    EmptySequence,
    RecipeCount { tracks: usize, recipes: usize },
    InvalidOptions(String),
    InvalidRecipe { index: usize, reason: String },
    OutputAliasesInput(PathBuf),
    OutputExists(PathBuf),
}

impl std::fmt::Display for RendererError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "renderer I/O error: {error}"),
            Self::Decode(error) => write!(f, "audio decode error: {error}"),
            Self::Wav(error) => write!(f, "WAV output error: {error}"),
            Self::EmptySequence => write!(f, "cannot render an empty track sequence"),
            Self::RecipeCount { tracks, recipes } => write!(
                f,
                "a sequence of {tracks} tracks requires {} recipes, got {recipes}",
                tracks.saturating_sub(1)
            ),
            Self::InvalidOptions(reason) => write!(f, "invalid render options: {reason}"),
            Self::InvalidRecipe { index, reason } => {
                write!(f, "invalid recipe {index}: {reason}")
            }
            Self::OutputAliasesInput(path) => {
                write!(f, "output path aliases an input track: {}", path.display())
            }
            Self::OutputExists(path) => {
                write!(f, "output already exists: {}", path.display())
            }
        }
    }
}

impl std::error::Error for RendererError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Wav(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for RendererError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<hound::Error> for RendererError {
    fn from(error: hound::Error) -> Self {
        Self::Wav(error)
    }
}

impl From<ExportError> for RendererError {
    fn from(error: ExportError) -> Self {
        match error {
            ExportError::Io(error) => Self::Io(error),
            ExportError::Wav(error) => Self::Wav(error),
            ExportError::OutputExists(path) => Self::OutputExists(path),
            ExportError::InvalidSampleRate => {
                Self::InvalidOptions("sample_rate must be greater than zero".to_owned())
            }
            ExportError::InvalidExtension(path) => Self::InvalidOptions(format!(
                "WAV output path must use the .wav extension: {}",
                path.display()
            )),
            ExportError::InvalidInterleavedSamples => Self::InvalidOptions(
                "renderer produced an invalid number of stereo samples".to_owned(),
            ),
        }
    }
}

#[derive(Debug, Clone)]
struct StereoAudio {
    samples: Vec<f32>,
}

impl StereoAudio {
    fn frames(&self) -> usize {
        self.samples.len() / 2
    }

    fn frame(&self, index: usize) -> [f32; 2] {
        [self.samples[index * 2], self.samples[index * 2 + 1]]
    }
}

/// Render all source tracks in order, applying exactly one recipe between
/// each adjacent pair. Existing output files are not overwritten by default.
pub fn render_sequence<P: AsRef<Path>>(
    tracks: &[P],
    recipes: &[MixRecipe],
    output_path: impl AsRef<Path>,
) -> Result<RenderSummary, RendererError> {
    render_sequence_with_options(tracks, recipes, output_path, &RenderOptions::default())
}

pub fn render_sequence_with_options<P: AsRef<Path>>(
    tracks: &[P],
    recipes: &[MixRecipe],
    output_path: impl AsRef<Path>,
    options: &RenderOptions,
) -> Result<RenderSummary, RendererError> {
    validate_sequence(tracks, recipes, options)?;
    validate_recipe_order(recipes, options.sample_rate)?;
    let output_path = crate::export::wav_path(output_path.as_ref())?;
    validate_output_path(tracks, &output_path, options.overwrite)?;

    let mut writer = WavExporter::create(&output_path, options.sample_rate, options.overwrite)?;

    let mut current = decode_stereo(tracks[0].as_ref(), options.sample_rate)?;
    let mut current_cursor = 0usize;

    for (index, recipe) in recipes.iter().enumerate() {
        let next = decode_stereo(tracks[index + 1].as_ref(), options.sample_rate)?;
        validate_recipe(
            recipe,
            index,
            current.frames(),
            next.frames(),
            options.sample_rate,
        )?;

        let outgoing_cue = seconds_to_frame(recipe.outgoing_cue_secs, options.sample_rate);
        if outgoing_cue < current_cursor {
            return Err(RendererError::InvalidRecipe {
                index,
                reason: format!(
                    "outgoing cue precedes already-rendered source position ({outgoing_cue} < {current_cursor} frames)"
                ),
            });
        }
        writer.write_interleaved_stereo(
            &slice_audio(&current, current_cursor, outgoing_cue).samples,
        )?;

        let (transition_audio, incoming_cursor) =
            render_transition(&current, &next, recipe, options.sample_rate, index)?;
        writer.write_interleaved_stereo(&transition_audio.samples)?;

        if let Some(next_recipe) = recipes.get(index + 1) {
            let next_outgoing =
                seconds_to_frame(next_recipe.outgoing_cue_secs, options.sample_rate);
            if incoming_cursor > next_outgoing {
                return Err(RendererError::InvalidRecipe {
                    index,
                    reason: format!(
                        "incoming transition consumes past the next outgoing cue ({incoming_cursor} > {next_outgoing} frames)"
                    ),
                });
            }
            writer.write_interleaved_stereo(
                &slice_audio(&next, incoming_cursor, next_outgoing).samples,
            )?;
        } else {
            writer.write_interleaved_stereo(
                &slice_audio(&next, incoming_cursor, next.frames()).samples,
            )?;
        }

        current = next;
        current_cursor = if let Some(next_recipe) = recipes.get(index + 1) {
            seconds_to_frame(next_recipe.outgoing_cue_secs, options.sample_rate)
        } else {
            current.frames()
        };
    }

    if recipes.is_empty() {
        writer.write_interleaved_stereo(&current.samples)?;
    }

    let exported = writer.finish()?;
    Ok(RenderSummary {
        output_path: exported.output_path,
        sample_rate: exported.sample_rate,
        channels: exported.channels,
        frames_written: exported.frames_written,
    })
}

/// Verify that every incoming transition leaves enough source audio for the
/// following transition's outgoing cue. This is independent of decoding and
/// lets a planner reject an invalid recipe chain before rendering files.
pub fn validate_recipe_order(recipes: &[MixRecipe], sample_rate: u32) -> Result<(), RendererError> {
    if sample_rate == 0 {
        return Err(RendererError::InvalidOptions(
            "sample_rate must be greater than zero".to_owned(),
        ));
    }

    for (index, pair) in recipes.windows(2).enumerate() {
        let incoming_cursor = incoming_source_cursor(&pair[0], sample_rate);
        let next_outgoing = seconds_to_frame(pair[1].outgoing_cue_secs, sample_rate);
        if incoming_cursor > next_outgoing {
            return Err(RendererError::InvalidRecipe {
                index,
                reason: format!(
                    "incoming transition consumes past the next outgoing cue ({incoming_cursor} > {next_outgoing} frames)"
                ),
            });
        }
    }
    Ok(())
}

fn incoming_source_cursor(recipe: &MixRecipe, sample_rate: u32) -> usize {
    let incoming_start = seconds_to_frame(recipe.window.incoming.start_secs, sample_rate);
    if recipe.duration_secs <= 0.0 {
        return incoming_start;
    }

    let target_frames = seconds_to_frame(recipe.duration_secs, sample_rate).max(1);
    let incoming_speed = recipe.incoming_tempo_ratio;
    let mut cursor = match recipe
        .loop_plan
        .filter(|plan| plan.deck == DeckTarget::Incoming)
    {
        Some(plan) => seconds_to_frame(
            plan.start_secs
                + recipe.bar_duration_secs
                    * f64::from(plan.length_bars)
                    * f64::from(incoming_speed),
            sample_rate,
        ),
        None => incoming_start
            .saturating_add((target_frames as f64 * f64::from(incoming_speed)).ceil() as usize),
    };
    if let Some(echo) = recipe.effects.echo {
        let tail_frames = seconds_to_frame(
            recipe.bar_duration_secs * f64::from(echo.tail_bars),
            sample_rate,
        );
        cursor =
            cursor.saturating_add((tail_frames as f64 * f64::from(incoming_speed)).ceil() as usize);
    }
    cursor
}

fn validate_sequence<P: AsRef<Path>>(
    tracks: &[P],
    recipes: &[MixRecipe],
    options: &RenderOptions,
) -> Result<(), RendererError> {
    if tracks.is_empty() {
        return Err(RendererError::EmptySequence);
    }
    if recipes.len() != tracks.len().saturating_sub(1) {
        return Err(RendererError::RecipeCount {
            tracks: tracks.len(),
            recipes: recipes.len(),
        });
    }
    if options.sample_rate == 0 {
        return Err(RendererError::InvalidOptions(
            "sample_rate must be greater than zero".to_owned(),
        ));
    }
    Ok(())
}

fn validate_output_path<P: AsRef<Path>>(
    tracks: &[P],
    output: &Path,
    overwrite: bool,
) -> Result<(), RendererError> {
    let output_resolved = crate::export::resolve_wav_path(output)?;
    for track in tracks {
        let input = fs::canonicalize(track.as_ref())?;
        if input == output_resolved {
            return Err(RendererError::OutputAliasesInput(input));
        }
    }
    if output.exists() && !overwrite {
        return Err(RendererError::OutputExists(output.to_owned()));
    }
    Ok(())
}

fn decode_stereo(path: &Path, target_rate: u32) -> Result<StereoAudio, RendererError> {
    let mut samples = Vec::new();
    decode_stereo_file_with_target_rate(path, target_rate, |chunk| {
        samples.extend_from_slice(chunk);
    })
    .map_err(|error| RendererError::Decode(error.to_string()))?;
    Ok(StereoAudio { samples })
}

fn validate_recipe(
    recipe: &MixRecipe,
    index: usize,
    outgoing_frames: usize,
    incoming_frames: usize,
    sample_rate: u32,
) -> Result<(), RendererError> {
    for (name, value) in [
        ("outgoing cue", recipe.outgoing_cue_secs),
        ("incoming cue", recipe.incoming_cue_secs),
        ("outgoing window start", recipe.window.outgoing.start_secs),
        ("outgoing end", recipe.window.outgoing.end_secs),
        ("incoming window start", recipe.window.incoming.start_secs),
        ("incoming end", recipe.window.incoming.end_secs),
        ("duration", recipe.duration_secs),
        ("reference BPM", f64::from(recipe.reference_bpm)),
        ("bar duration", recipe.bar_duration_secs),
        (
            "incoming tempo ratio",
            f64::from(recipe.incoming_tempo_ratio),
        ),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(RendererError::InvalidRecipe {
                index,
                reason: format!("{name} must be finite and non-negative"),
            });
        }
    }
    if recipe.window.outgoing.end_secs <= recipe.window.outgoing.start_secs
        || recipe.window.incoming.end_secs <= recipe.window.incoming.start_secs
    {
        return Err(RendererError::InvalidRecipe {
            index,
            reason: "transition windows must have positive duration".to_owned(),
        });
    }
    if recipe.duration_secs <= 0.0 {
        return Err(RendererError::InvalidRecipe {
            index,
            reason: "transition duration must be positive; direct cuts are not supported"
                .to_owned(),
        });
    }
    if seconds_to_frame(recipe.outgoing_cue_secs, sample_rate)
        != seconds_to_frame(recipe.window.outgoing.start_secs, sample_rate)
        || seconds_to_frame(recipe.incoming_cue_secs, sample_rate)
            != seconds_to_frame(recipe.window.incoming.start_secs, sample_rate)
    {
        return Err(RendererError::InvalidRecipe {
            index,
            reason: "recipe cue times must match the corresponding transition window starts"
                .to_owned(),
        });
    }
    if recipe.window.outgoing.end_secs * f64::from(sample_rate) > outgoing_frames as f64 + 1.0
        || recipe.window.incoming.end_secs * f64::from(sample_rate) > incoming_frames as f64 + 1.0
    {
        return Err(RendererError::InvalidRecipe {
            index,
            reason: "transition window extends beyond decoded source audio".to_owned(),
        });
    }
    if recipe.duration_secs > 0.0
        && (recipe.incoming_tempo_ratio <= 0.0 || recipe.incoming_tempo_ratio > 4.0)
    {
        return Err(RendererError::InvalidRecipe {
            index,
            reason: "incoming tempo ratio must be in (0.0, 4.0]".to_owned(),
        });
    }
    if recipe.duration_secs > 0.0
        && (recipe.reference_bpm <= 0.0 || recipe.bar_duration_secs <= 0.0)
    {
        return Err(RendererError::InvalidRecipe {
            index,
            reason: "reference BPM and bar duration must be positive for a non-empty transition"
                .to_owned(),
        });
    }
    Ok(())
}

fn render_transition(
    outgoing: &StereoAudio,
    incoming: &StereoAudio,
    recipe: &MixRecipe,
    sample_rate: u32,
    recipe_index: usize,
) -> Result<(StereoAudio, usize), RendererError> {
    let incoming_start = seconds_to_frame(recipe.window.incoming.start_secs, sample_rate);
    if recipe.duration_secs <= 0.0 {
        return Ok((empty_audio(), incoming_start));
    }
    let target_frames = seconds_to_frame(recipe.duration_secs, sample_rate).max(1);
    let outgoing_start = seconds_to_frame(recipe.window.outgoing.start_secs, sample_rate);
    let outgoing_end = seconds_to_frame(recipe.window.outgoing.end_secs, sample_rate);
    let incoming_end = seconds_to_frame(recipe.window.incoming.end_secs, sample_rate);
    let incoming_speed = recipe.incoming_tempo_ratio;
    let (out_region, _) = apply_loop(
        outgoing,
        recipe.loop_plan,
        LoopRenderContext {
            deck: DeckTarget::Outgoing,
            sample_rate,
            bar_duration_secs: recipe.bar_duration_secs,
            playback_rate: 1.0,
            window: outgoing_start..outgoing_end,
            recipe_index,
        },
    )?;
    let (in_region, incoming_loop_end) = apply_loop(
        incoming,
        recipe.loop_plan,
        LoopRenderContext {
            deck: DeckTarget::Incoming,
            sample_rate,
            bar_duration_secs: recipe.bar_duration_secs,
            playback_rate: incoming_speed,
            window: incoming_start..incoming_end,
            recipe_index,
        },
    )?;

    let required_outgoing = target_frames;
    let required_incoming = (target_frames as f64 * f64::from(incoming_speed)).ceil() as usize;
    if out_region.frames() < required_outgoing {
        return Err(RendererError::InvalidRecipe {
            index: recipe_index,
            reason: "outgoing window or loop does not contain enough source frames".to_owned(),
        });
    }
    if in_region.frames() < required_incoming {
        return Err(RendererError::InvalidRecipe {
            index: recipe_index,
            reason: format!(
                "incoming window or loop provides {} source frames but the requested tempo ratio requires {required_incoming}",
                in_region.frames()
            ),
        });
    }

    let outgoing_stem = wsola_to_frames(&out_region, 1.0, target_frames);
    let incoming_stem = wsola_to_frames(&in_region, incoming_speed, target_frames);

    let mut outgoing_stem = apply_eq(&outgoing_stem, &recipe.eq.outgoing, sample_rate);
    let mut incoming_stem = apply_eq(&incoming_stem, &recipe.eq.incoming, sample_rate);
    if let Some(filter) = recipe.effects.filter {
        match filter.deck {
            DeckTarget::Outgoing => apply_filter_sweep(&mut outgoing_stem, filter, sample_rate),
            DeckTarget::Incoming => apply_filter_sweep(&mut incoming_stem, filter, sample_rate),
        }
    }
    let mut faded_outgoing = Vec::with_capacity(target_frames * 2);
    let mut incoming_gains = Vec::with_capacity(target_frames);
    for frame_index in 0..target_frames {
        let position = if target_frames <= 1 {
            1.0
        } else {
            frame_index as f32 / (target_frames - 1) as f32
        };
        let mut out_gain = fade_gain(
            recipe.fade.outgoing_curve,
            recipe.fade.outgoing_start_gain,
            recipe.fade.outgoing_end_gain,
            position,
        );
        let in_gain = fade_gain(
            recipe.fade.incoming_curve,
            recipe.fade.incoming_start_gain,
            recipe.fade.incoming_end_gain,
            position,
        );
        if let Some(drop_cut) = recipe.effects.drop_cut
            && position >= drop_cut.cut_at.clamp(0.0, 1.0)
        {
            out_gain = 0.0;
        }
        for channel in 0..2 {
            faded_outgoing.push(outgoing_stem.samples[frame_index * 2 + channel] * out_gain);
        }
        incoming_gains.push(in_gain);
    }

    let source_frames_consumed = required_incoming;
    let mut incoming_cursor = match incoming_loop_end {
        Some(loop_end) => loop_end,
        _ => incoming_start
            .saturating_add(source_frames_consumed)
            .min(incoming.frames()),
    };
    let echo_tail_frames = recipe.effects.echo.map_or(0, |echo| {
        seconds_to_frame(
            recipe.bar_duration_secs * f64::from(echo.tail_bars),
            sample_rate,
        )
    });
    let outgoing_with_echo = if let Some(echo) = recipe.effects.echo {
        apply_echo_with_tail(
            &StereoAudio {
                samples: faded_outgoing,
            },
            echo,
            recipe.reference_bpm,
            sample_rate,
            echo_tail_frames,
        )
    } else {
        StereoAudio {
            samples: faded_outgoing,
        }
    };
    let output_frames = outgoing_with_echo.frames();
    let tail_frames = output_frames.saturating_sub(target_frames);
    let incoming_tail =
        audio_at_playback_rate(incoming, incoming_cursor, incoming_speed, tail_frames);
    incoming_cursor = incoming_cursor
        .saturating_add((tail_frames as f64 * f64::from(incoming_speed)).ceil() as usize)
        .min(incoming.frames());

    let mut mixed = Vec::with_capacity(output_frames * 2);
    for frame_index in 0..output_frames {
        for channel in 0..2 {
            let incoming_sample = if frame_index < target_frames {
                incoming_stem.samples[frame_index * 2 + channel] * incoming_gains[frame_index]
            } else {
                incoming_tail.samples[(frame_index - target_frames) * 2 + channel]
                    * recipe.fade.incoming_end_gain
            };
            mixed.push(
                (outgoing_with_echo.samples[frame_index * 2 + channel] + incoming_sample)
                    .clamp(-1.0, 1.0),
            );
        }
    }
    Ok((StereoAudio { samples: mixed }, incoming_cursor))
}

struct LoopRenderContext {
    deck: DeckTarget,
    sample_rate: u32,
    bar_duration_secs: f64,
    playback_rate: f32,
    window: std::ops::Range<usize>,
    recipe_index: usize,
}

fn apply_loop(
    source: &StereoAudio,
    loop_plan: Option<LoopPlan>,
    context: LoopRenderContext,
) -> Result<(StereoAudio, Option<usize>), RendererError> {
    let Some(plan) = loop_plan.filter(|plan| plan.deck == context.deck) else {
        return Ok((
            slice_audio(source, context.window.start, context.window.end),
            None,
        ));
    };
    if plan.length_bars == 0
        || plan.repeats == 0
        || !plan.start_secs.is_finite()
        || plan.start_secs < 0.0
        || !context.bar_duration_secs.is_finite()
        || context.bar_duration_secs <= 0.0
        || !context.playback_rate.is_finite()
        || context.playback_rate <= 0.0
    {
        return Err(RendererError::InvalidRecipe {
            index: context.recipe_index,
            reason: "loop start, length, repeats, bar duration, and playback rate must be valid"
                .to_owned(),
        });
    }
    let loop_start = seconds_to_frame(plan.start_secs, context.sample_rate);
    let source_duration_secs =
        context.bar_duration_secs * f64::from(plan.length_bars) * f64::from(context.playback_rate);
    let loop_end = seconds_to_frame(plan.start_secs + source_duration_secs, context.sample_rate);
    if loop_start < context.window.start || loop_end > context.window.end || loop_end <= loop_start
    {
        return Err(RendererError::InvalidRecipe {
            index: context.recipe_index,
            reason: "loop region must be a positive-length range inside its transition window"
                .to_owned(),
        });
    }
    let loop_region = slice_audio(source, loop_start, loop_end);
    let loop_frames = loop_region.frames();
    let target_frames = loop_frames.saturating_mul(usize::from(plan.repeats));
    let mut samples = Vec::with_capacity(target_frames * 2);
    for index in 0..target_frames {
        let source = index % loop_frames;
        let frame = loop_region.frame(source);
        samples.extend_from_slice(&frame);
    }
    Ok((StereoAudio { samples }, Some(loop_end)))
}

fn wsola_to_frames(input: &StereoAudio, speed: f32, target_frames: usize) -> StereoAudio {
    if target_frames == 0 {
        return empty_audio();
    }
    if input.frames() == 0 {
        return StereoAudio {
            samples: vec![0.0; target_frames * 2],
        };
    }
    if input.frames() < WSOLA_WINDOW_FRAMES || (speed - 1.0).abs() < 0.001 {
        return linear_map_to_frames(input, speed, target_frames);
    }

    let window = WSOLA_WINDOW_FRAMES.min(input.frames());
    let overlap = WSOLA_OVERLAP_FRAMES.min(window / 2).max(1);
    let synthesis_hop = window - overlap;
    let mut output = Vec::with_capacity(target_frames * 2);
    append_source_window(&mut output, input, 0, window);

    while output.len() / 2 < target_frames {
        let output_frames = output.len() / 2;
        let expected = ((output_frames - overlap) as f64 * f64::from(speed)).round() as usize;
        let max_start = input.frames().saturating_sub(window);
        let start = best_wsola_start(
            &output,
            input,
            output_frames,
            expected.min(max_start),
            WSOLA_SEARCH_FRAMES.min(max_start),
            overlap,
            max_start,
        );
        let old_len = output.len() / 2;
        for frame_index in 0..overlap {
            let t = frame_index as f32 / overlap as f32;
            let outgoing_gain = (t * std::f32::consts::FRAC_PI_2).cos();
            let incoming_gain = (t * std::f32::consts::FRAC_PI_2).sin();
            let source = input.frame(start + frame_index);
            let dest = old_len - overlap + frame_index;
            for channel in 0..2 {
                output[dest * 2 + channel] =
                    output[dest * 2 + channel] * outgoing_gain + source[channel] * incoming_gain;
            }
        }
        append_source_window(&mut output, input, start + overlap, synthesis_hop);
    }
    output.truncate(target_frames * 2);
    StereoAudio { samples: output }
}

fn best_wsola_start(
    output: &[f32],
    input: &StereoAudio,
    output_frames: usize,
    expected: usize,
    search: usize,
    overlap: usize,
    max_start: usize,
) -> usize {
    let low = expected.saturating_sub(search);
    let high = expected.saturating_add(search).min(max_start);
    let reference_start = output_frames.saturating_sub(overlap);
    let mut best = expected.min(max_start);
    let mut best_score = f64::NEG_INFINITY;
    for start in low..=high {
        let mut dot = 0.0f64;
        let mut norm_a = 0.0f64;
        let mut norm_b = 0.0f64;
        for offset in 0..overlap {
            for channel in 0..2 {
                let a = f64::from(output[(reference_start + offset) * 2 + channel]);
                let b = f64::from(input.samples[(start + offset) * 2 + channel]);
                dot += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
        }
        let score = dot / (norm_a * norm_b).sqrt().max(1e-12);
        if score > best_score {
            best_score = score;
            best = start;
        }
    }
    best
}

fn append_source_window(output: &mut Vec<f32>, input: &StereoAudio, start: usize, frames: usize) {
    let last = input.frame(input.frames() - 1);
    for offset in 0..frames {
        let source_index = start.saturating_add(offset).min(input.frames() - 1);
        let frame = if source_index < input.frames() {
            input.frame(source_index)
        } else {
            last
        };
        output.extend_from_slice(&frame);
    }
}

fn linear_map_to_frames(input: &StereoAudio, speed: f32, target_frames: usize) -> StereoAudio {
    let mut samples = Vec::with_capacity(target_frames * 2);
    for frame in 0..target_frames {
        let position = frame as f64 * f64::from(speed);
        let low = (position.floor() as usize).min(input.frames() - 1);
        let high = (low + 1).min(input.frames() - 1);
        let fraction = (position - low as f64) as f32;
        let a = input.frame(low);
        let b = input.frame(high);
        for channel in 0..2 {
            samples.push(a[channel] + (b[channel] - a[channel]) * fraction);
        }
    }
    StereoAudio { samples }
}

fn apply_eq(input: &StereoAudio, eq: &DeckEqAutomation, sample_rate: u32) -> StereoAudio {
    let mut output = Vec::with_capacity(input.samples.len());
    let mut low_state = [0.0f32; 2];
    let mut mid_state = [0.0f32; 2];
    let low_alpha = one_pole_alpha(250.0, sample_rate);
    let mid_alpha = one_pole_alpha(2_000.0, sample_rate);

    for frame_index in 0..input.frames() {
        let position = frame_index as f32 / input.frames().saturating_sub(1).max(1) as f32;
        let low_gain = automation_at(&eq.low, position);
        let mid_gain = automation_at(&eq.mid, position);
        let high_gain = automation_at(&eq.high, position);
        let frame = input.frame(frame_index);
        for channel in 0..2 {
            low_state[channel] += low_alpha * (frame[channel] - low_state[channel]);
            mid_state[channel] += mid_alpha * (frame[channel] - mid_state[channel]);
            let low = low_state[channel];
            let mid = mid_state[channel] - low_state[channel];
            let high = frame[channel] - mid_state[channel];
            output.push(low * low_gain + mid * mid_gain + high * high_gain);
        }
    }
    StereoAudio { samples: output }
}

fn automation_at(points: &[crate::transition_engine::EqPoint], position: f32) -> f32 {
    if points.is_empty() {
        return 1.0;
    }
    if position <= points[0].position {
        return points[0].level.clamp(0.0, 1.0);
    }
    for pair in points.windows(2) {
        if position <= pair[1].position {
            let span = pair[1].position - pair[0].position;
            let t = if span.abs() < f32::EPSILON {
                1.0
            } else {
                ((position - pair[0].position) / span).clamp(0.0, 1.0)
            };
            return pair[0].level + (pair[1].level - pair[0].level) * t;
        }
    }
    points
        .last()
        .map(|point| point.level.clamp(0.0, 1.0))
        .unwrap_or(1.0)
}

fn fade_gain(curve: FadeCurve, start: f32, end: f32, position: f32) -> f32 {
    let x = position.clamp(0.0, 1.0);
    let shaped = match curve {
        FadeCurve::Linear => x,
        FadeCurve::EqualPower if end < start => 1.0 - (x * std::f32::consts::FRAC_PI_2).cos(),
        FadeCurve::EqualPower => (x * std::f32::consts::FRAC_PI_2).sin(),
        FadeCurve::Exponential if end < start => 1.0 - (1.0 - x) * (1.0 - x),
        FadeCurve::Exponential => x * x,
        FadeCurve::SCurve => x * x * (3.0 - 2.0 * x),
        FadeCurve::HardCut => f32::from(x >= 1.0),
    };
    start + (end - start) * shaped
}

fn apply_echo_with_tail(
    audio: &StereoAudio,
    echo: crate::transition_engine::EchoSpec,
    bpm: f32,
    sample_rate: u32,
    tail_frames: usize,
) -> StereoAudio {
    if !bpm.is_finite() || bpm <= 0.0 || echo.amount <= 0.0 {
        return audio.clone();
    }
    let beat_frames = f64::from(sample_rate) * 60.0 / f64::from(bpm);
    let division = match echo.beat_division {
        EchoDivision::Quarter => 0.25,
        EchoDivision::ThreeEighths => 0.75,
        EchoDivision::Half => 0.5,
        EchoDivision::OneBeat => 1.0,
    };
    let delay = (beat_frames * division).round() as usize;
    let output_frames = audio.frames().saturating_add(tail_frames);
    if delay == 0 || delay >= output_frames {
        return audio.clone();
    }
    let feedback = echo.feedback.clamp(0.0, 0.95);
    let amount = echo.amount.clamp(0.0, 1.0);
    let mut wet = vec![0.0f32; output_frames * 2];
    let mut samples = Vec::with_capacity(output_frames * 2);
    for frame in 0..output_frames {
        for channel in 0..2 {
            let index = frame * 2 + channel;
            let dry = if frame < audio.frames() {
                audio.samples[index]
            } else {
                0.0
            };
            let delayed_input = if frame >= delay && frame - delay < audio.frames() {
                audio.samples[(frame - delay) * 2 + channel]
            } else {
                0.0
            };
            let delayed_wet = if frame >= delay {
                wet[(frame - delay) * 2 + channel]
            } else {
                0.0
            };
            wet[index] = delayed_input + feedback * delayed_wet;
            samples.push((dry + amount * wet[index]).clamp(-1.0, 1.0));
        }
    }
    StereoAudio { samples }
}

fn apply_filter_sweep(
    audio: &mut StereoAudio,
    filter: crate::transition_engine::FilterSweepSpec,
    sample_rate: u32,
) {
    #[derive(Clone, Copy, Default)]
    struct BiquadState {
        x1: f32,
        x2: f32,
        y1: f32,
        y2: f32,
    }
    let mut states = [BiquadState::default(); 2];
    for frame_index in 0..audio.frames() {
        let position = frame_index as f32 / audio.frames().saturating_sub(1).max(1) as f32;
        let dry_wet = position * position * (3.0 - 2.0 * position);
        let cutoff = if filter.start_cutoff_hz > 0.0 && filter.end_cutoff_hz > 0.0 {
            filter.start_cutoff_hz * (filter.end_cutoff_hz / filter.start_cutoff_hz).powf(position)
        } else {
            filter.end_cutoff_hz.max(filter.start_cutoff_hz).max(1.0)
        };
        let omega = std::f32::consts::TAU * cutoff.clamp(1.0, sample_rate as f32 * 0.45)
            / sample_rate as f32;
        let cosine = omega.cos();
        let sine = omega.sin();
        let q = 0.707 + filter.resonance.clamp(0.0, 1.0) * 7.293;
        let alpha = sine / (2.0 * q);
        let a0 = 1.0 + alpha;
        let (b0, b1, b2) = match filter.filter_type {
            FilterType::LowPass => (
                (1.0 - cosine) * 0.5 / a0,
                (1.0 - cosine) / a0,
                (1.0 - cosine) * 0.5 / a0,
            ),
            FilterType::HighPass => (
                (1.0 + cosine) * 0.5 / a0,
                -(1.0 + cosine) / a0,
                (1.0 + cosine) * 0.5 / a0,
            ),
        };
        let a1 = -2.0 * cosine / a0;
        let a2 = (1.0 - alpha) / a0;
        for (channel, state) in states.iter_mut().enumerate() {
            let index = frame_index * 2 + channel;
            let sample = audio.samples[index];
            let filtered =
                b0 * sample + b1 * state.x1 + b2 * state.x2 - a1 * state.y1 - a2 * state.y2;
            state.x2 = state.x1;
            state.x1 = sample;
            state.y2 = state.y1;
            state.y1 = filtered;
            audio.samples[index] = sample + (filtered - sample) * dry_wet;
        }
    }
}

fn one_pole_alpha(cutoff_hz: f32, sample_rate: u32) -> f32 {
    let cutoff = cutoff_hz.clamp(1.0, sample_rate as f32 * 0.45);
    1.0 - (-std::f32::consts::TAU * cutoff / sample_rate as f32).exp()
}

fn audio_at_playback_rate(
    source: &StereoAudio,
    start_frame: usize,
    source_frames_per_output_frame: f32,
    output_frames: usize,
) -> StereoAudio {
    let start_frame = start_frame.min(source.frames());
    let available_frames = source.frames() - start_frame;
    let mut samples = Vec::with_capacity(output_frames * 2);
    for frame in 0..output_frames {
        let position = frame as f64 * f64::from(source_frames_per_output_frame);
        let low_index = position.floor() as usize;
        if low_index >= available_frames {
            samples.extend_from_slice(&[0.0, 0.0]);
            continue;
        }
        let high_index = (low_index + 1).min(available_frames - 1);
        let fraction = (position - low_index as f64) as f32;
        let low = source.frame(start_frame + low_index);
        let high = source.frame(start_frame + high_index);
        for channel in 0..2 {
            samples.push(low[channel] + (high[channel] - low[channel]) * fraction);
        }
    }
    StereoAudio { samples }
}

fn slice_audio(audio: &StereoAudio, start: usize, end: usize) -> StereoAudio {
    let start = start.min(audio.frames());
    let end = end.min(audio.frames()).max(start);
    StereoAudio {
        samples: audio.samples[start * 2..end * 2].to_vec(),
    }
}

fn empty_audio() -> StereoAudio {
    StereoAudio {
        samples: Vec::new(),
    }
}

fn seconds_to_frame(seconds: f64, sample_rate: u32) -> usize {
    (seconds * f64::from(sample_rate)).round().max(0.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transition_engine::{
        DeckEqAutomation, EffectsAutomation, EqAutomation, EqPoint, FadeSpec, LoopPlan, MixRecipe,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir() -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust-ollama-auto-dj-renderer-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    fn write_test_wav(path: &Path, sample_rate: u32, seconds: f32, left: f32, right: f32) {
        let frames = (sample_rate as f32 * seconds) as usize;
        write_test_wav_with_sample(path, sample_rate, frames, |_| (left, right));
    }

    fn write_test_wav_with_sample(
        path: &Path,
        sample_rate: u32,
        frames: usize,
        mut sample_at: impl FnMut(usize) -> (f32, f32),
    ) {
        let mut writer = hound::WavWriter::create(
            path,
            hound::WavSpec {
                channels: 2,
                sample_rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        for frame in 0..frames {
            let (left, right) = sample_at(frame);
            writer.write_sample(test_float_to_i16(left)).unwrap();
            writer.write_sample(test_float_to_i16(right)).unwrap();
        }
        writer.finalize().unwrap();
    }

    fn test_float_to_i16(sample: f32) -> i16 {
        (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16
    }

    fn flat_eq(level: f32) -> DeckEqAutomation {
        let points = vec![
            EqPoint {
                position: 0.0,
                level,
            },
            EqPoint {
                position: 1.0,
                level,
            },
        ];
        DeckEqAutomation {
            low: points.clone(),
            mid: points.clone(),
            high: points,
        }
    }

    fn recipe() -> MixRecipe {
        MixRecipe {
            transition_type: crate::classifier::TransitionType::LongBlend,
            window_index: 0,
            window: crate::planner::TransitionWindow {
                outgoing: crate::planner::TrackWindow {
                    start_secs: 1.0,
                    end_secs: 2.0,
                },
                incoming: crate::planner::TrackWindow {
                    start_secs: 0.0,
                    end_secs: 1.5,
                },
            },
            outgoing_cue_secs: 1.0,
            incoming_cue_secs: 0.0,
            blend_bars: 2,
            duration_secs: 1.0,
            reference_bpm: 120.0,
            bar_duration_secs: 2.0,
            tempo_matched: true,
            incoming_tempo_ratio: 1.0,
            fade: FadeSpec {
                outgoing_curve: FadeCurve::Linear,
                incoming_curve: FadeCurve::Linear,
                outgoing_start_gain: 1.0,
                outgoing_end_gain: 0.0,
                incoming_start_gain: 0.0,
                incoming_end_gain: 1.0,
                overlap_ratio: 1.0,
            },
            eq: EqAutomation {
                outgoing: flat_eq(1.0),
                incoming: flat_eq(1.0),
                bass_swap_at: None,
            },
            loop_plan: None,
            effects: EffectsAutomation {
                echo: None,
                filter: None,
                drop_cut: None,
            },
        }
    }

    #[test]
    fn recipe_order_rejects_an_incoming_transition_that_passes_the_next_cue() {
        let first = recipe();
        let mut second = recipe();
        second.outgoing_cue_secs = 0.5;

        assert!(matches!(
            validate_recipe_order(&[first.clone(), second.clone()], OUTPUT_SAMPLE_RATE),
            Err(RendererError::InvalidRecipe { index: 0, .. })
        ));

        second.outgoing_cue_secs = 1.0;
        assert!(validate_recipe_order(&[first, second], OUTPUT_SAMPLE_RATE).is_ok());
    }

    #[test]
    fn fade_curves_progress_from_start_gain_to_end_gain() {
        for curve in [
            FadeCurve::Linear,
            FadeCurve::EqualPower,
            FadeCurve::Exponential,
            FadeCurve::SCurve,
        ] {
            let values: Vec<_> = (0..=100)
                .map(|step| fade_gain(curve, 1.0, 0.0, step as f32 / 100.0))
                .collect();
            assert!((values[0] - 1.0).abs() < 1e-6);
            assert!(values[100].abs() < 1e-6);
            assert!(values.windows(2).all(|pair| pair[0] >= pair[1]));
        }
        let equal_power_mid = fade_gain(FadeCurve::EqualPower, 1.0, 0.0, 0.5);
        assert!((equal_power_mid - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn wsola_is_deterministic_and_returns_the_requested_frame_count() {
        let input = StereoAudio {
            samples: (0..5_000)
                .flat_map(|frame| {
                    let sample = (std::f32::consts::TAU * frame as f32 / 100.0).sin() * 0.5;
                    [sample, -sample]
                })
                .collect(),
        };
        let first = wsola_to_frames(&input, 0.75, 6_000);
        let second = wsola_to_frames(&input, 0.75, 6_000);
        assert_eq!(first.frames(), 6_000);
        assert_eq!(first.samples, second.samples);
        assert!(
            first
                .samples
                .as_chunks::<2>()
                .0
                .iter()
                .all(|[left, right]| (left + right).abs() < 1e-5)
        );
    }

    #[test]
    fn render_sequence_mixes_both_sources_and_resumes_after_the_overlap() {
        let dir = temp_dir();
        let first = dir.join("first.wav");
        let second = dir.join("second.wav");
        let output = dir.join("mix.wav");
        write_test_wav(&first, OUTPUT_SAMPLE_RATE, 3.0, 0.25, -0.25);
        write_test_wav_with_sample(
            &second,
            OUTPUT_SAMPLE_RATE,
            3 * OUTPUT_SAMPLE_RATE as usize,
            |frame| {
                let sample = if frame < OUTPUT_SAMPLE_RATE as usize {
                    0.1
                } else {
                    0.4
                };
                (sample, sample)
            },
        );

        let mut short_blend = recipe();
        short_blend.fade.incoming_start_gain = 0.20;
        short_blend.eq.incoming = flat_eq(0.25);
        let summary =
            render_sequence(&[&first, &second], &[short_blend], &output).expect("render succeeds");
        assert_eq!(summary.frames_written, 4 * u64::from(OUTPUT_SAMPLE_RATE));

        let mut reader = hound::WavReader::open(&output).unwrap();
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(reader.spec().sample_rate, OUTPUT_SAMPLE_RATE);
        assert_eq!(reader.spec().bits_per_sample, 16);
        assert_eq!(reader.spec().sample_format, hound::SampleFormat::Int);
        let samples: Vec<i16> = reader.samples::<i16>().map(Result::unwrap).collect();
        let left_at = |seconds: f32| {
            f32::from(samples[(seconds * OUTPUT_SAMPLE_RATE as f32) as usize * 2])
                / f32::from(i16::MAX)
        };
        assert!((left_at(0.5) - 0.25).abs() < 0.01);
        assert!((left_at(1.0) - 0.255).abs() < 0.01);
        assert!((left_at(1.5) - 0.14).abs() < 0.02);
        assert!((left_at(2.0) - 0.4).abs() < 0.01);
        assert_eq!(u64::from(reader.duration()), summary.frames_written);

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn render_single_track_and_rejects_bad_sequences_or_existing_output() {
        let dir = temp_dir();
        let source = dir.join("source.wav");
        let output = dir.join("single.wav");
        write_test_wav(&source, OUTPUT_SAMPLE_RATE, 0.25, 0.2, -0.2);

        let summary = render_sequence(&[&source], &[], &output).unwrap();
        assert_eq!(summary.frames_written, OUTPUT_SAMPLE_RATE as u64 / 4);
        assert!(matches!(
            render_sequence::<&Path>(&[], &[], dir.join("empty.wav")),
            Err(RendererError::EmptySequence)
        ));
        assert!(matches!(
            render_sequence(&[&source, &source], &[], dir.join("bad.wav")),
            Err(RendererError::RecipeCount { .. })
        ));
        assert!(matches!(
            render_sequence(&[&source], &[], &output),
            Err(RendererError::OutputExists(_))
        ));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn renderer_uses_wav_extension_policy_from_exporter() {
        let dir = temp_dir();
        let source = dir.join("source.wav");
        let output_without_extension = dir.join("mix");
        write_test_wav(&source, OUTPUT_SAMPLE_RATE, 0.25, 0.2, -0.2);

        let summary =
            render_sequence(&[&source], &[], &output_without_extension).expect("render succeeds");
        assert_eq!(summary.output_path, dir.join("mix.wav"));
        assert!(summary.output_path.exists());
        assert!(matches!(
            render_sequence(&[&source], &[], dir.join("mix.mp3")),
            Err(RendererError::InvalidOptions(_))
        ));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn render_rejects_output_path_that_aliases_an_input() {
        let dir = temp_dir();
        let source = dir.join("source.wav");
        write_test_wav(&source, OUTPUT_SAMPLE_RATE, 0.25, 0.2, -0.2);
        assert!(matches!(
            render_sequence(&[&source], &[], &source),
            Err(RendererError::OutputAliasesInput(_))
        ));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn loop_repeats_are_applied_to_the_selected_deck_only() {
        let source = StereoAudio {
            samples: (0..100)
                .flat_map(|index| [index as f32, -(index as f32)])
                .collect(),
        };
        let loop_plan = Some(LoopPlan {
            deck: DeckTarget::Incoming,
            length_bars: 1,
            start_secs: 4.0,
            repeats: 2,
            reason: crate::transition_engine::LoopReason::ExtendShortWindow,
        });
        let sample_rate = 1;
        assert_eq!(
            apply_loop(
                &source,
                loop_plan,
                LoopRenderContext {
                    deck: DeckTarget::Outgoing,
                    sample_rate,
                    bar_duration_secs: 4.0,
                    playback_rate: 1.0,
                    window: 0..100,
                    recipe_index: 0,
                }
            )
            .unwrap()
            .0
            .samples,
            source.samples
        );
        let looped = apply_loop(
            &source,
            loop_plan,
            LoopRenderContext {
                deck: DeckTarget::Incoming,
                sample_rate,
                bar_duration_secs: 4.0,
                playback_rate: 1.0,
                window: 0..100,
                recipe_index: 0,
            },
        );
        assert_eq!(
            looped.unwrap().0.samples,
            [
                4.0, -4.0, 5.0, -5.0, 6.0, -6.0, 7.0, -7.0, 4.0, -4.0, 5.0, -5.0, 6.0, -6.0, 7.0,
                -7.0
            ]
        );
    }

    #[test]
    fn incoming_loop_uses_meter_duration_and_tempo_ratio_for_source_span() {
        let source = StereoAudio {
            samples: (0..100)
                .flat_map(|index| [index as f32, -(index as f32)])
                .collect(),
        };
        let loop_plan = Some(LoopPlan {
            deck: DeckTarget::Incoming,
            length_bars: 1,
            start_secs: 10.0,
            repeats: 2,
            reason: crate::transition_engine::LoopReason::ExtendShortWindow,
        });
        let (looped, loop_end) = apply_loop(
            &source,
            loop_plan,
            LoopRenderContext {
                deck: DeckTarget::Incoming,
                sample_rate: 1,
                bar_duration_secs: 3.0,
                playback_rate: 2.0,
                window: 0..100,
                recipe_index: 0,
            },
        )
        .unwrap();
        assert_eq!(loop_end, Some(16));
        assert_eq!(looped.frames(), 12);
        assert_eq!(looped.frame(0), [10.0, -10.0]);
        assert_eq!(looped.frame(3), [13.0, -13.0]);
        assert_eq!(looped.frame(6), [10.0, -10.0]);
    }

    #[test]
    fn echo_quarter_and_one_beat_have_distinct_delays_and_feedback_decays() {
        let mut impulse = vec![0.0; 500];
        impulse[0] = 1.0;
        let audio = StereoAudio {
            samples: impulse
                .iter()
                .flat_map(|sample| [*sample, *sample])
                .collect(),
        };
        let echo = |beat_division| crate::transition_engine::EchoSpec {
            amount: 0.5,
            beat_division,
            feedback: 0.5,
            tail_bars: 2,
        };
        let quarter = apply_echo_with_tail(&audio, echo(EchoDivision::Quarter), 120.0, 100, 100);
        let beat = apply_echo_with_tail(&audio, echo(EchoDivision::OneBeat), 120.0, 100, 100);
        assert!((quarter.frame(13)[0] - 0.5).abs() < 1e-6);
        assert!((quarter.frame(26)[0] - 0.25).abs() < 1e-6);
        assert!((beat.frame(50)[0] - 0.5).abs() < 1e-6);
        assert_eq!(quarter.frames(), audio.frames() + 100);
    }

    #[test]
    fn echo_tail_survives_drop_cut_and_incoming_continues_under_it() {
        let outgoing = StereoAudio {
            samples: vec![0.4; 300 * 2],
        };
        let incoming = StereoAudio {
            samples: vec![0.2; 300 * 2],
        };
        let mut recipe = recipe();
        recipe.duration_secs = 1.0;
        recipe.effects.echo = Some(crate::transition_engine::EchoSpec {
            amount: 0.8,
            beat_division: EchoDivision::Quarter,
            feedback: 0.5,
            tail_bars: 1,
        });
        recipe.effects.drop_cut = Some(crate::transition_engine::DropCutSpec {
            cut_at: 0.35,
            pre_cut_echo: true,
            pre_cut_filter: false,
        });

        let (rendered, incoming_cursor) =
            render_transition(&outgoing, &incoming, &recipe, 100, 0).unwrap();
        assert_eq!(rendered.frames(), 300);
        assert_eq!(incoming_cursor, incoming.frames());
        assert!(rendered.frame(104)[0] > 0.2001);
        assert!(rendered.frame(104)[1] > 0.2001);
    }

    #[test]
    fn renderer_rejects_mismatched_cues_and_insufficient_incoming_frames() {
        let mut invalid = recipe();
        invalid.outgoing_cue_secs = 1.1;
        assert!(matches!(
            validate_recipe(
                &invalid,
                0,
                3 * OUTPUT_SAMPLE_RATE as usize,
                3 * OUTPUT_SAMPLE_RATE as usize,
                OUTPUT_SAMPLE_RATE
            ),
            Err(RendererError::InvalidRecipe { .. })
        ));

        let mut direct_cut = recipe();
        direct_cut.duration_secs = 0.0;
        assert!(matches!(
            validate_recipe(
                &direct_cut,
                0,
                3 * OUTPUT_SAMPLE_RATE as usize,
                3 * OUTPUT_SAMPLE_RATE as usize,
                OUTPUT_SAMPLE_RATE
            ),
            Err(RendererError::InvalidRecipe { .. })
        ));

        let mut fast = recipe();
        fast.incoming_tempo_ratio = 2.0;
        assert!(matches!(
            validate_recipe(
                &fast,
                0,
                3 * OUTPUT_SAMPLE_RATE as usize,
                3 * OUTPUT_SAMPLE_RATE as usize,
                OUTPUT_SAMPLE_RATE
            ),
            Ok(())
        ));
        let incoming = StereoAudio {
            samples: vec![0.0; (OUTPUT_SAMPLE_RATE as usize * 3) * 2],
        };
        let outgoing = incoming.clone();
        let mut short_window = fast;
        short_window.window.incoming.end_secs = 1.5;
        assert!(matches!(
            render_transition(&outgoing, &incoming, &short_window, OUTPUT_SAMPLE_RATE, 0),
            Err(RendererError::InvalidRecipe { .. })
        ));
    }

    #[test]
    fn filter_sweep_starts_dry_and_uses_resonance() {
        let input = StereoAudio {
            samples: (0..256)
                .flat_map(|frame| {
                    let value = (std::f32::consts::TAU * frame as f32 / 32.0).sin();
                    [value, value]
                })
                .collect(),
        };
        let filter = |resonance| crate::transition_engine::FilterSweepSpec {
            deck: DeckTarget::Outgoing,
            filter_type: FilterType::LowPass,
            start_cutoff_hz: 300.0,
            end_cutoff_hz: 300.0,
            resonance,
        };
        let mut low_resonance = input.clone();
        let mut high_resonance = input.clone();
        apply_filter_sweep(&mut low_resonance, filter(0.0), 8_000);
        apply_filter_sweep(&mut high_resonance, filter(1.0), 8_000);
        assert_eq!(low_resonance.frame(0), input.frame(0));
        assert_eq!(high_resonance.frame(0), input.frame(0));
        assert!(low_resonance.samples != high_resonance.samples);
    }
}
