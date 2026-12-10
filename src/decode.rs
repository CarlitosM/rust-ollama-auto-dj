use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Standard sample rate for music analysis and feature extraction (Hz).
pub const TARGET_SAMPLE_RATE: u32 = 22_050;

/// The maximum number of output frames per decode callback.
const OUTPUT_CHUNK_SIZE: usize = 4_096;

/// The odd number of taps lets the FIR filter be centered on a source sample.
const FIR_TAPS: usize = 129;
const FIR_HALF_TAPS: u64 = (FIR_TAPS as u64 - 1) / 2;

/// Metadata for an audio stream emitted through a decode callback.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudioInfo {
    /// Number of mono samples emitted at `sample_rate`.
    pub sample_count: usize,
    /// Output sample rate in Hz.
    pub sample_rate: u32,
    /// Source sample rate before resampling.
    pub original_sample_rate: u32,
    /// Source channel count before equal-weight downmixing.
    pub original_channels: usize,
    /// Duration represented by the emitted output samples, in seconds.
    pub duration_secs: f64,
}

/// Metadata for stereo PCM emitted at a requested sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedStereoAudioInfo {
    /// Number of stereo frames emitted at `sample_rate`.
    pub frame_count: usize,
    pub sample_rate: u32,
    pub original_sample_rate: u32,
    pub original_channels: usize,
    pub duration_secs: f64,
}

#[derive(Debug)]
pub enum DecodeError {
    Io(std::io::Error),
    Symphonia(symphonia::core::errors::Error),
    NoAudioTrack,
    MissingCodecParams,
    EmptyAudio,
    UnsupportedChannels(usize),
    /// A target rate of zero has no meaningful sample clock.
    ZeroTargetSampleRate,
    /// The demuxer or decoder needs to be reset, as happens for chained Ogg streams.
    StreamResetRequired,
    /// A later packet changed the source stream format after audio was already emitted.
    AudioFormatChanged {
        expected_sample_rate: u32,
        expected_channels: usize,
        actual_sample_rate: u32,
        actual_channels: usize,
    },
}

impl From<std::io::Error> for DecodeError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<symphonia::core::errors::Error> for DecodeError {
    fn from(error: symphonia::core::errors::Error) -> Self {
        map_symphonia_error(error)
    }
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "IO error: {error}"),
            Self::Symphonia(error) => write!(f, "Symphonia decoding error: {error}"),
            Self::NoAudioTrack => write!(f, "No supported audio track found"),
            Self::MissingCodecParams => write!(f, "Missing audio codec parameters"),
            Self::EmptyAudio => write!(f, "Audio file contains no playable samples"),
            Self::UnsupportedChannels(channels) => write!(
                f,
                "Stereo decode supports mono or stereo sources, got {channels} channels"
            ),
            Self::ZeroTargetSampleRate => write!(f, "Target sample rate must be greater than zero"),
            Self::StreamResetRequired => write!(
                f,
                "Audio stream reset is required; chained or changed streams are unsupported"
            ),
            Self::AudioFormatChanged {
                expected_sample_rate,
                expected_channels,
                actual_sample_rate,
                actual_channels,
            } => write!(
                f,
                "Audio format changed from {expected_sample_rate} Hz/{expected_channels} channels \
                 to {actual_sample_rate} Hz/{actual_channels} channels"
            ),
        }
    }
}

impl std::error::Error for DecodeError {}

fn map_symphonia_error(error: Error) -> DecodeError {
    match error {
        Error::ResetRequired => DecodeError::StreamResetRequired,
        other => DecodeError::Symphonia(other),
    }
}

/// Downmix an interleaved multi-channel packet into a reusable mono buffer.
fn downmix_to_mono_into(interleaved: &[f32], channels: usize, mono: &mut Vec<f32>) {
    mono.clear();

    if channels == 1 {
        mono.extend_from_slice(interleaved);
        return;
    }

    let frames = interleaved.len() / channels;
    mono.reserve(frames);
    let inverse_channels = 1.0 / channels as f32;

    for frame in interleaved.chunks_exact(channels) {
        mono.push(frame.iter().sum::<f32>() * inverse_channels);
    }
}

/// Stateful, windowed-sinc resampler which retains only its FIR source window.
///
/// Source positions are represented as integer numerator/denominator pairs:
/// output sample `n` is evaluated at `n * from_rate / to_rate`. This avoids
/// cumulative floating-point timing drift while the floating-point work is
/// confined to FIR coefficient evaluation.
struct StreamingFirResampler {
    from_rate: u32,
    to_rate: u32,
    channels: usize,
    passthrough: bool,
    pending: VecDeque<f32>,
    pending_start: u64,
    input_frames: u64,
    next_output: u64,
    output_chunk: Vec<f32>,
}

impl StreamingFirResampler {
    fn new(from_rate: u32, to_rate: u32, channels: usize) -> Self {
        debug_assert!(from_rate > 0);
        debug_assert!(to_rate > 0);
        debug_assert!(channels > 0);

        Self {
            from_rate,
            to_rate,
            channels,
            // Avoid even the small pass-band change of a 95%-Nyquist FIR when
            // no sample-rate conversion is needed.
            passthrough: from_rate == to_rate,
            pending: VecDeque::with_capacity((FIR_TAPS + 2) * channels),
            pending_start: 0,
            input_frames: 0,
            next_output: 0,
            output_chunk: Vec::with_capacity(OUTPUT_CHUNK_SIZE * channels),
        }
    }

    fn push<F>(&mut self, input: &[f32], on_samples: &mut F)
    where
        F: FnMut(&[f32]),
    {
        if self.passthrough {
            debug_assert_eq!(input.len() % self.channels, 0);
            let frames = input.len() / self.channels;
            self.input_frames += frames as u64;
            self.next_output += frames as u64;
            for chunk in input.chunks(OUTPUT_CHUNK_SIZE * self.channels) {
                on_samples(chunk);
            }
            return;
        }

        // Appending and draining one source frame at a time keeps `pending`
        // bounded even if a decoder happens to return an unusually large packet.
        let mut frame_samples = vec![0.0f32; self.channels];
        let mut weighted_sums = vec![0.0f64; self.channels];
        for frame in input.chunks_exact(self.channels) {
            self.pending.extend(frame.iter().copied());
            self.input_frames += 1;
            self.emit_ready(on_samples, &mut frame_samples, &mut weighted_sums);
        }
    }

    fn finish<F>(&mut self, on_samples: &mut F)
    where
        F: FnMut(&[f32]),
    {
        if self.passthrough {
            self.flush(on_samples);
            return;
        }

        let output_len = rounded_output_length(self.input_frames, self.from_rate, self.to_rate);
        let mut frame = vec![0.0f32; self.channels];
        let mut weighted_sums = vec![0.0f64; self.channels];
        while self.next_output < output_len {
            self.filter_output(&mut frame, &mut weighted_sums);
            self.next_output += 1;
            self.emit_samples(&frame, on_samples);
            self.discard_unused_history();
        }
        self.flush(on_samples);
    }

    fn output_count(&self) -> usize {
        usize::try_from(self.next_output).expect("decoded sample count does not fit usize")
    }

    fn emit_ready<F>(&mut self, on_samples: &mut F, frame: &mut [f32], weighted_sums: &mut [f64])
    where
        F: FnMut(&[f32]),
    {
        loop {
            // Even with a complete FIR window, an output position cannot be
            // emitted until the source frames received so far round to an
            // output stream that includes it. This matters for very small,
            // highly downsampled streams.
            let known_output_len =
                rounded_output_length(self.input_frames, self.from_rate, self.to_rate);
            if self.next_output >= known_output_len {
                break;
            }

            let (center, _) = self.next_position();
            // A non-finalized sample needs the complete right half of the FIR
            // window. The left endpoint can already be replicated.
            if center.saturating_add(FIR_HALF_TAPS) >= self.input_frames {
                break;
            }

            self.filter_output(frame, weighted_sums);
            self.next_output += 1;
            self.emit_samples(frame, on_samples);
            self.discard_unused_history();
        }
    }

    fn next_position(&self) -> (u64, f64) {
        let numerator = u128::from(self.next_output) * u128::from(self.from_rate);
        let denominator = u128::from(self.to_rate);
        let center = numerator / denominator;
        let phase = (numerator % denominator) as f64 / self.to_rate as f64;
        (
            u64::try_from(center).expect("source position does not fit u64"),
            phase,
        )
    }

    fn filter_output(&self, output: &mut [f32], weighted_sums: &mut [f64]) {
        debug_assert!(!self.pending.is_empty());
        let (center, phase) = self.next_position();
        let cutoff =
            0.475 * f64::from(self.from_rate.min(self.to_rate)) / f64::from(self.from_rate);
        weighted_sums.fill(0.0);
        let mut coefficient_sum = 0.0f64;
        for tap in -(FIR_HALF_TAPS as i64)..=(FIR_HALF_TAPS as i64) {
            let distance = phase - tap as f64;
            let coefficient = low_pass_coefficient(cutoff, distance, tap);
            let source_index = center as i128 + tap as i128;
            for (channel, sum) in weighted_sums.iter_mut().enumerate() {
                *sum += f64::from(self.sample_at(source_index, channel)) * coefficient;
            }
            coefficient_sum += coefficient;
        }
        // Per-sample normalization makes a constant signal remain constant,
        // including where replicated endpoint samples occur.
        for (sample, sum) in output.iter_mut().zip(weighted_sums) {
            *sample = (*sum / coefficient_sum) as f32;
        }
    }

    fn sample_at(&self, index: i128, channel: usize) -> f32 {
        if index < 0 {
            return self.pending[channel];
        }

        let index = index as u128;
        if index >= u128::from(self.input_frames) {
            return self.pending[self.pending.len() - self.channels + channel];
        }

        let index = u64::try_from(index).expect("source index does not fit u64");
        let frame_offset = index
            .checked_sub(self.pending_start)
            .expect("FIR history was discarded too early");
        let offset = usize::try_from(frame_offset).expect("FIR history offset does not fit usize")
            * self.channels
            + channel;
        self.pending[offset]
    }

    fn discard_unused_history(&mut self) {
        let (next_center, _) = self.next_position();
        let first_needed = next_center.saturating_sub(FIR_HALF_TAPS);
        while self.pending_start < first_needed {
            for _ in 0..self.channels {
                self.pending
                    .pop_front()
                    .expect("FIR history was empty while discarding");
            }
            self.pending_start += 1;
        }
    }

    fn emit_samples<F>(&mut self, samples: &[f32], on_samples: &mut F)
    where
        F: FnMut(&[f32]),
    {
        self.output_chunk.extend_from_slice(samples);
        if self.output_chunk.len() >= OUTPUT_CHUNK_SIZE * self.channels {
            on_samples(&self.output_chunk);
            self.output_chunk.clear();
        }
    }

    fn flush<F>(&mut self, on_samples: &mut F)
    where
        F: FnMut(&[f32]),
    {
        if !self.output_chunk.is_empty() {
            on_samples(&self.output_chunk);
            self.output_chunk.clear();
        }
    }
}

fn rounded_output_length(input_frames: u64, from_rate: u32, to_rate: u32) -> u64 {
    let scaled_frames = u128::from(input_frames) * u128::from(to_rate);
    let rounded = (scaled_frames + u128::from(from_rate) / 2) / u128::from(from_rate);
    u64::try_from(rounded).expect("resampled output length does not fit u64")
}

fn low_pass_coefficient(cutoff: f64, distance: f64, tap: i64) -> f64 {
    let normalized_tap = (tap + FIR_HALF_TAPS as i64) as f64 / (FIR_TAPS - 1) as f64;
    let window = 0.42 - 0.5 * (std::f64::consts::TAU * normalized_tap).cos()
        + 0.08 * (2.0 * std::f64::consts::TAU * normalized_tap).cos();
    let argument = 2.0 * cutoff * distance;
    let sinc = if argument.abs() < f64::EPSILON {
        1.0
    } else {
        (std::f64::consts::PI * argument).sin() / (std::f64::consts::PI * argument)
    };
    2.0 * cutoff * sinc * window
}

/// Decode an audio file, downmix it to mono, and resample to
/// [`TARGET_SAMPLE_RATE`]. Decoded PCM is delivered in borrowed chunks no
/// larger than 4,096 samples; it is never collected by this module.
pub fn decode_file<F>(path: &Path, on_samples: F) -> Result<DecodedAudioInfo, DecodeError>
where
    F: FnMut(&[f32]),
{
    decode_file_with_target_rate(path, TARGET_SAMPLE_RATE, on_samples)
}

/// Decode an audio file, downmix it to mono, and resample to
/// `target_sample_rate`. Decoded PCM is delivered in borrowed chunks no larger
/// than 4,096 samples; it is never collected by this module.
pub fn decode_file_with_target_rate<F>(
    path: &Path,
    target_sample_rate: u32,
    on_samples: F,
) -> Result<DecodedAudioInfo, DecodeError>
where
    F: FnMut(&[f32]),
{
    let (sample_count, original_sample_rate, original_channels) =
        decode_interleaved_with_target_rate(
            path,
            target_sample_rate,
            OutputChannels::Mono,
            on_samples,
        )?;
    Ok(DecodedAudioInfo {
        sample_count,
        sample_rate: target_sample_rate,
        original_sample_rate,
        original_channels,
        duration_secs: sample_count as f64 / target_sample_rate as f64,
    })
}

/// Decode an audio file as stereo and resample to `target_sample_rate`.
/// Mono sources are duplicated to both output channels; sources with more than
/// two channels are rejected because no renderer downmix policy is defined.
/// Callbacks receive no more than 4,096 interleaved stereo frames.
pub fn decode_stereo_file_with_target_rate<F>(
    path: &Path,
    target_sample_rate: u32,
    on_samples: F,
) -> Result<DecodedStereoAudioInfo, DecodeError>
where
    F: FnMut(&[f32]),
{
    let (frame_count, original_sample_rate, original_channels) =
        decode_interleaved_with_target_rate(
            path,
            target_sample_rate,
            OutputChannels::Stereo,
            on_samples,
        )?;
    Ok(DecodedStereoAudioInfo {
        frame_count,
        sample_rate: target_sample_rate,
        original_sample_rate,
        original_channels,
        duration_secs: frame_count as f64 / target_sample_rate as f64,
    })
}

#[derive(Clone, Copy)]
enum OutputChannels {
    Mono,
    Stereo,
}

fn decode_interleaved_with_target_rate<F>(
    path: &Path,
    target_sample_rate: u32,
    output_channels: OutputChannels,
    mut on_samples: F,
) -> Result<(usize, u32, usize), DecodeError>
where
    F: FnMut(&[f32]),
{
    // Validate before opening the file so callers receive a deterministic
    // configuration error even when their input path is invalid.
    if target_sample_rate == 0 {
        return Err(DecodeError::ZeroTargetSampleRate);
    }

    let file = File::open(path)?;
    let media_source = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|extension| extension.to_str()) {
        hint.with_extension(extension);
    }

    let mut format = symphonia::default::get_probe().probe(
        &hint,
        media_source,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;

    let track = format
        .default_track(TrackType::Audio)
        .or_else(|| format.first_track_known_codec(TrackType::Audio))
        .ok_or(DecodeError::NoAudioTrack)?;
    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or(DecodeError::MissingCodecParams)?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())?;

    let mut packet_samples = Vec::new();
    let mut converted_samples = Vec::new();
    let mut stream_format: Option<(u32, usize)> = None;
    let mut resampler: Option<StreamingFirResampler> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(Error::ResetRequired) => return Err(DecodeError::StreamResetRequired),
            Err(Error::IoError(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(error) => return Err(map_symphonia_error(error)),
        };

        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_buffer) => {
                let spec = audio_buffer.spec();
                let current_format = (spec.rate(), spec.channels().count());
                if current_format.0 == 0 || current_format.1 == 0 {
                    return Err(DecodeError::MissingCodecParams);
                }

                if let Some((expected_rate, expected_channels)) = stream_format {
                    if current_format != (expected_rate, expected_channels) {
                        return Err(DecodeError::AudioFormatChanged {
                            expected_sample_rate: expected_rate,
                            expected_channels,
                            actual_sample_rate: current_format.0,
                            actual_channels: current_format.1,
                        });
                    }
                } else {
                    stream_format = Some(current_format);
                    let channels = match output_channels {
                        OutputChannels::Mono => 1,
                        OutputChannels::Stereo => 2,
                    };
                    resampler = Some(StreamingFirResampler::new(
                        current_format.0,
                        target_sample_rate,
                        channels,
                    ));
                }

                packet_samples.resize(audio_buffer.samples_interleaved(), 0.0);
                audio_buffer.copy_to_slice_interleaved(&mut packet_samples);
                match output_channels {
                    OutputChannels::Mono => downmix_to_mono_into(
                        &packet_samples,
                        current_format.1,
                        &mut converted_samples,
                    ),
                    OutputChannels::Stereo => {
                        if current_format.1 > 2 {
                            return Err(DecodeError::UnsupportedChannels(current_format.1));
                        }
                        interleaved_to_stereo_into(
                            &packet_samples,
                            current_format.1,
                            &mut converted_samples,
                        );
                    }
                }
                resampler
                    .as_mut()
                    .expect("resampler is initialized with the first decoded buffer")
                    .push(&converted_samples, &mut on_samples);
            }
            Err(Error::ResetRequired) => return Err(DecodeError::StreamResetRequired),
            Err(Error::IoError(_)) | Err(Error::DecodeError(_)) => continue,
            Err(error) => return Err(map_symphonia_error(error)),
        }
    }

    let (original_sample_rate, original_channels) = stream_format.ok_or(DecodeError::EmptyAudio)?;
    let resampler = resampler
        .as_mut()
        .expect("resampler is initialized with the first decoded buffer");
    if resampler.input_frames == 0 {
        return Err(DecodeError::EmptyAudio);
    }
    resampler.finish(&mut on_samples);
    Ok((
        resampler.output_count(),
        original_sample_rate,
        original_channels,
    ))
}

fn interleaved_to_stereo_into(interleaved: &[f32], channels: usize, stereo: &mut Vec<f32>) {
    stereo.clear();
    if channels == 1 {
        stereo.reserve(interleaved.len() * 2);
        for &sample in interleaved {
            stereo.extend_from_slice(&[sample, sample]);
        }
    } else {
        stereo.extend_from_slice(interleaved);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resample_for_test(
        input: &[f32],
        from_rate: u32,
        to_rate: u32,
        chunks: &[usize],
    ) -> Vec<f32> {
        let mut resampler = StreamingFirResampler::new(from_rate, to_rate, 1);
        let mut output = Vec::new();
        let mut offset = 0;

        for &chunk_len in chunks {
            if offset == input.len() {
                break;
            }
            let end = (offset + chunk_len).min(input.len());
            resampler.push(&input[offset..end], &mut |chunk| {
                output.extend_from_slice(chunk)
            });
            offset = end;
        }
        if offset < input.len() {
            resampler.push(&input[offset..], &mut |chunk| {
                output.extend_from_slice(chunk)
            });
        }
        resampler.finish(&mut |chunk| output.extend_from_slice(chunk));
        output
    }

    #[test]
    fn downmix_mono_passthrough() {
        let input = [0.1, -0.2, 0.5, 0.9];
        let mut output = Vec::new();
        downmix_to_mono_into(&input, 1, &mut output);
        assert_eq!(output, input);
    }

    #[test]
    fn downmix_stereo_averages_channels() {
        let input = [1.0, 0.0, 0.5, 0.5, -0.5, 0.5];
        let mut output = Vec::new();
        downmix_to_mono_into(&input, 2, &mut output);
        assert_eq!(output, [0.5, 0.5, 0.0]);
    }

    #[test]
    fn downmix_multichannel_averages_all() {
        let input = [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let mut output = Vec::new();
        downmix_to_mono_into(&input, 4, &mut output);
        assert_eq!(output, [2.5, -2.5]);
    }

    #[test]
    fn fir_identity_rate_preserves_samples() {
        let input: Vec<f32> = (0..1_000)
            .map(|index| ((index as f32 * 0.137).sin() * 0.7) + 0.1)
            .collect();
        let output = resample_for_test(&input, 44_100, 44_100, &[17, 80, 3]);
        assert_eq!(output, input);
    }

    #[test]
    fn fir_preserves_dc_and_output_length() {
        let input = vec![0.75; 1_000];
        for (from_rate, to_rate) in [(22_050, 44_100), (44_100, 22_050)] {
            let output = resample_for_test(&input, from_rate, to_rate, &[31]);
            assert_eq!(
                output.len(),
                rounded_output_length(input.len() as u64, from_rate, to_rate) as usize
            );
            assert!(output.iter().all(|sample| (sample - 0.75).abs() < 1e-6));
        }
    }

    #[test]
    fn fir_exact_one_second_output_length() {
        let input = vec![0.0; 44_100];
        let output = resample_for_test(&input, 44_100, 22_050, &[997]);
        assert_eq!(output.len(), 22_050);
    }

    #[test]
    fn fir_never_emits_past_the_rounded_output_length() {
        // With an arbitrary but valid very-low target rate, the FIR lookahead
        // becomes available before a single rounded output sample is due.
        let input = vec![0.0; 65];
        let output = resample_for_test(&input, 1_000, 2, &[65]);
        assert!(output.is_empty());
    }

    #[test]
    fn fir_is_invariant_to_input_chunk_boundaries() {
        let input: Vec<f32> = (0..4_321)
            .map(|index| {
                let phase = index as f32 / 44_100.0;
                (std::f32::consts::TAU * 1_000.0 * phase).sin()
                    + 0.25 * (std::f32::consts::TAU * 3_000.0 * phase).sin()
            })
            .collect();
        let all_at_once = resample_for_test(&input, 44_100, 22_050, &[input.len()]);
        let fragmented = resample_for_test(&input, 44_100, 22_050, &[1, 17, 3, 241, 19, 800]);
        assert_eq!(all_at_once.len(), fragmented.len());
        assert!(
            all_at_once
                .iter()
                .zip(fragmented)
                .all(|(left, right)| (left - right).abs() < 1e-7)
        );
    }

    #[test]
    fn fir_replicates_endpoints_when_flushing() {
        let output = resample_for_test(&[0.375], 44_100, 22_050, &[1]);
        assert_eq!(output, [0.375]);
    }

    #[test]
    fn fir_suppresses_high_frequency_downsampling_alias() {
        let input: Vec<f32> = (0..44_100)
            .map(|index| (std::f32::consts::TAU * 15_000.0 * index as f32 / 44_100.0).sin())
            .collect();
        let output = resample_for_test(&input, 44_100, 22_050, &[257]);

        // A 15 kHz source tone would fold to 7.05 kHz at 22.05 kHz without
        // low-pass filtering. Ignore the FIR's brief endpoint transient.
        let start = FIR_TAPS;
        let end = output.len() - FIR_TAPS;
        let mut sine = 0.0f64;
        let mut cosine = 0.0f64;
        for (index, &sample) in output[start..end].iter().enumerate() {
            let n = (index + start) as f64;
            let phase = std::f64::consts::TAU * 7_050.0 * n / 22_050.0;
            sine += f64::from(sample) * phase.sin();
            cosine += f64::from(sample) * phase.cos();
        }
        let count = (end - start) as f64;
        let alias_amplitude = 2.0 * (sine.mul_add(sine, cosine * cosine)).sqrt() / count;
        assert!(
            alias_amplitude < 0.02,
            "alias amplitude was {alias_amplitude}"
        );
    }

    #[test]
    fn stereo_fir_resampling_preserves_channels_and_suppresses_aliasing() {
        let frames = 48_000;
        let mut input = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            let phase = frame as f32 / 48_000.0;
            input.push((std::f32::consts::TAU * 1_000.0 * phase).sin());
            input.push((std::f32::consts::TAU * 23_000.0 * phase).sin());
        }

        let mut resampler = StreamingFirResampler::new(48_000, 44_100, 2);
        let mut output = Vec::new();
        resampler.push(&input, &mut |chunk| output.extend_from_slice(chunk));
        resampler.finish(&mut |chunk| output.extend_from_slice(chunk));

        assert_eq!(output.len() / 2, 44_100);
        let edge = FIR_TAPS * 2;
        let output_frames = output[edge..output.len() - edge].as_chunks::<2>().0;
        let right = output_frames
            .iter()
            .map(|[_, right]| f64::from(*right))
            .collect::<Vec<_>>();
        let rms =
            (right.iter().map(|sample| sample * sample).sum::<f64>() / right.len() as f64).sqrt();
        assert!(rms < 0.05, "out-of-band tone RMS was {rms}");
        let left_rms = output_frames
            .iter()
            .map(|[left, _]| f64::from(*left).powi(2))
            .sum::<f64>()
            / right.len() as f64;
        assert!(left_rms.sqrt() > 0.6);
    }

    #[test]
    fn zero_target_rate_is_rejected_before_opening_the_file() {
        let result = decode_file_with_target_rate(Path::new("does-not-exist.wav"), 0, |_| {});
        assert!(matches!(result, Err(DecodeError::ZeroTargetSampleRate)));
    }

    #[test]
    fn reset_errors_map_to_the_explicit_stream_error() {
        assert!(matches!(
            map_symphonia_error(Error::ResetRequired),
            DecodeError::StreamResetRequired
        ));
    }

    /// Create an in-memory PCM 16-bit WAV file containing a 440 Hz sine wave.
    fn create_test_wav(sample_rate: u32, channels: u16, total_frames: u32) -> Vec<u8> {
        let bits_per_sample: u16 = 16;
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * u32::from(block_align);
        let data_size = total_frames * u32::from(block_align);
        let riff_size = 36 + data_size;
        let mut bytes = Vec::with_capacity(44 + data_size as usize);

        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_size.to_le_bytes());

        for frame in 0..total_frames {
            let time = frame as f32 / sample_rate as f32;
            let sample = (std::f32::consts::TAU * 440.0 * time).sin();
            let pcm = (sample * 30_000.0) as i16;
            for _ in 0..channels {
                bytes.extend_from_slice(&pcm.to_le_bytes());
            }
        }

        bytes
    }

    #[test]
    fn decoding_streams_bounded_callback_chunks_and_returns_metadata() {
        let wav_data = create_test_wav(44_100, 2, 44_100);
        let temp_path = std::env::temp_dir().join(format!(
            "streaming_decode_test_{}_{}.wav",
            std::process::id(),
            std::thread::current().name().unwrap_or("unnamed")
        ));
        std::fs::write(&temp_path, wav_data).expect("write synthetic WAV");

        let mut callback_sizes = Vec::new();
        let mut max_amplitude = 0.0f32;
        let result = decode_file(&temp_path, |chunk| {
            callback_sizes.push(chunk.len());
            max_amplitude = chunk
                .iter()
                .fold(max_amplitude, |maximum, sample| maximum.max(sample.abs()));
        });
        std::fs::remove_file(&temp_path).expect("remove synthetic WAV");

        let info = result.expect("synthetic WAV decode should succeed");
        assert_eq!(info.sample_rate, TARGET_SAMPLE_RATE);
        assert_eq!(info.original_sample_rate, 44_100);
        assert_eq!(info.original_channels, 2);
        assert_eq!(info.sample_count, TARGET_SAMPLE_RATE as usize);
        assert!((info.duration_secs - 1.0).abs() < f64::EPSILON);
        assert!(callback_sizes.len() > 1);
        assert!(callback_sizes.iter().all(|&size| size <= OUTPUT_CHUNK_SIZE));
        assert_eq!(callback_sizes.into_iter().sum::<usize>(), info.sample_count);
        assert!(max_amplitude > 0.5);
    }

    #[test]
    fn stereo_decode_resamples_and_preserves_channel_separation() {
        let path = std::env::temp_dir().join(format!(
            "stereo_decode_test_{}_{}.wav",
            std::process::id(),
            std::thread::current().name().unwrap_or("unnamed")
        ));
        let mut writer = hound::WavWriter::create(
            &path,
            hound::WavSpec {
                channels: 2,
                sample_rate: 48_000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        for _ in 0..4_800 {
            writer.write_sample(8_000i16).unwrap();
            writer.write_sample(-16_000i16).unwrap();
        }
        writer.finalize().unwrap();

        let mut decoded = Vec::new();
        let info = decode_stereo_file_with_target_rate(&path, 44_100, |chunk| {
            decoded.extend_from_slice(chunk);
        })
        .unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(info.frame_count, 4_410);
        assert_eq!(info.original_sample_rate, 48_000);
        assert_eq!(info.original_channels, 2);
        assert_eq!(decoded.len(), info.frame_count * 2);
        assert!(decoded.as_chunks::<2>().0.iter().all(|[left, right]| {
            (*left - 8_000.0 / 32_768.0).abs() < 0.01 && (*right + 16_000.0 / 32_768.0).abs() < 0.01
        }));
    }
}
