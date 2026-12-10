//! WAV export for rendered stereo PCM audio.

use std::{
    fs::{self, File, OpenOptions},
    io::BufWriter,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, PartialEq)]
pub struct WavExportSummary {
    pub output_path: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames_written: u64,
}

#[derive(Debug)]
pub enum ExportError {
    Io(std::io::Error),
    Wav(hound::Error),
    InvalidSampleRate,
    InvalidExtension(PathBuf),
    OutputExists(PathBuf),
    InvalidInterleavedSamples,
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "WAV export I/O error: {error}"),
            Self::Wav(error) => write!(f, "WAV export error: {error}"),
            Self::InvalidSampleRate => write!(f, "WAV sample rate must be greater than zero"),
            Self::InvalidExtension(path) => write!(
                f,
                "WAV export path must use the .wav extension: {}",
                path.display()
            ),
            Self::OutputExists(path) => {
                write!(
                    f,
                    "WAV export destination already exists: {}",
                    path.display()
                )
            }
            Self::InvalidInterleavedSamples => {
                write!(f, "stereo PCM input must contain an even number of samples")
            }
        }
    }
}

impl std::error::Error for ExportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Wav(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ExportError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<hound::Error> for ExportError {
    fn from(error: hound::Error) -> Self {
        Self::Wav(error)
    }
}

pub fn wav_path(path: &Path) -> Result<PathBuf, ExportError> {
    let mut output = path.to_owned();
    match output.extension().and_then(|extension| extension.to_str()) {
        None => {
            output.set_extension("wav");
        }
        Some(extension) if extension.eq_ignore_ascii_case("wav") => {}
        Some(_) => return Err(ExportError::InvalidExtension(output)),
    }
    Ok(output)
}

pub fn resolve_wav_path(path: &Path) -> Result<PathBuf, ExportError> {
    let output = wav_path(path)?;
    if output.exists() {
        return fs::canonicalize(output).map_err(ExportError::Io);
    }
    let file_name = output
        .file_name()
        .ok_or_else(|| ExportError::InvalidExtension(output.clone()))?;
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(fs::canonicalize(parent)?.join(file_name))
}

pub struct WavExporter {
    writer: Option<hound::WavWriter<BufWriter<File>>>,
    output_guard: OutputGuard,
    sample_rate: u32,
    frames_written: u64,
}

impl WavExporter {
    pub fn create(
        path: impl AsRef<Path>,
        sample_rate: u32,
        overwrite: bool,
    ) -> Result<Self, ExportError> {
        if sample_rate == 0 {
            return Err(ExportError::InvalidSampleRate);
        }
        let output_path = resolve_wav_path(path.as_ref())?;
        let mut output_guard = OutputGuard::create(&output_path, overwrite)?;
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let writer = hound::WavWriter::new(
            BufWriter::new(output_guard.file.take().expect("output file is open")),
            spec,
        )?;
        Ok(Self {
            writer: Some(writer),
            output_guard,
            sample_rate,
            frames_written: 0,
        })
    }

    pub fn output_path(&self) -> &Path {
        &self.output_guard.path
    }

    pub fn write_interleaved_stereo(&mut self, samples: &[f32]) -> Result<(), ExportError> {
        if !samples.len().is_multiple_of(2) {
            return Err(ExportError::InvalidInterleavedSamples);
        }
        let writer = self.writer.as_mut().expect("writer exists until finish");
        for &sample in samples {
            writer.write_sample(float_to_i16(sample))?;
        }
        self.frames_written += (samples.len() / 2) as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<WavExportSummary, ExportError> {
        let writer = self.writer.take().expect("writer exists until finish");
        writer.finalize()?;
        self.output_guard.commit();
        Ok(WavExportSummary {
            output_path: self.output_guard.path.clone(),
            sample_rate: self.sample_rate,
            channels: 2,
            frames_written: self.frames_written,
        })
    }
}

struct OutputGuard {
    path: PathBuf,
    file: Option<File>,
    committed: bool,
}

impl OutputGuard {
    fn create(path: &Path, overwrite: bool) -> Result<Self, ExportError> {
        let mut options = OpenOptions::new();
        options.write(true).create(true);
        if overwrite {
            options.truncate(true);
        } else {
            options.create_new(true);
        }
        let file = match options.open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(ExportError::OutputExists(path.to_owned()));
            }
            Err(error) => return Err(ExportError::Io(error)),
        };
        Ok(Self {
            path: path.to_owned(),
            file: Some(file),
            committed: false,
        })
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for OutputGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn float_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir() -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust-ollama-auto-dj-export-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn export_writes_stereo_pcm16_and_appends_missing_extension() {
        let dir = temp_dir();
        let output = dir.join("mix");
        let mut exporter = WavExporter::create(&output, 44_100, false).unwrap();
        exporter
            .write_interleaved_stereo(&[0.5, -0.5, 1.0, -1.0])
            .unwrap();
        let summary = exporter.finish().unwrap();

        assert_eq!(summary.output_path, dir.join("mix.wav"));
        assert_eq!(summary.frames_written, 2);
        let mut reader = hound::WavReader::open(&summary.output_path).unwrap();
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(reader.spec().sample_rate, 44_100);
        assert_eq!(reader.spec().bits_per_sample, 16);
        assert_eq!(
            reader
                .samples::<i16>()
                .map(Result::unwrap)
                .collect::<Vec<_>>(),
            [16_384, -16_384, i16::MAX, i16::MIN + 1]
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn export_rejects_other_extensions_and_odd_sample_counts() {
        let dir = temp_dir();
        assert!(matches!(
            WavExporter::create(dir.join("mix.mp3"), 44_100, false),
            Err(ExportError::InvalidExtension(_))
        ));
        let output = dir.join("incomplete.wav");
        let mut exporter = WavExporter::create(&output, 44_100, false).unwrap();
        assert!(matches!(
            exporter.write_interleaved_stereo(&[0.1]),
            Err(ExportError::InvalidInterleavedSamples)
        ));
        drop(exporter);
        assert!(!output.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn export_obeys_overwrite_policy_and_rejects_zero_rate() {
        let dir = temp_dir();
        let output = dir.join("mix.wav");
        assert!(matches!(
            WavExporter::create(&output, 0, false),
            Err(ExportError::InvalidSampleRate)
        ));
        WavExporter::create(&output, 44_100, false)
            .unwrap()
            .finish()
            .unwrap();
        assert!(matches!(
            WavExporter::create(&output, 44_100, false),
            Err(ExportError::OutputExists(_))
        ));
        WavExporter::create(&output, 48_000, true)
            .unwrap()
            .finish()
            .unwrap();
        assert_eq!(
            hound::WavReader::open(output).unwrap().spec().sample_rate,
            48_000
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
