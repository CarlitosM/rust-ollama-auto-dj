//! Ollama-backed classification of proposed track transitions.
//!
//! The classifier receives a planner packet and returns a validated
//! recommendation. It does not execute audio changes or modify the playlist.

use std::{collections::BTreeMap, fmt, str::FromStr, time::Duration};

use ollama_rs::{
    Ollama,
    generation::systemone::{
        SystemOneAnswer,
        request::{Question, SystemOneRequest},
    },
};
use serde::{Deserialize, Serialize};

use crate::planner::{ClassifierFeaturePacket, TrackFeaturePacket, TrackWindow};

const DEFAULT_ENDPOINT: &str = "http://localhost:11434";
const DEFAULT_MODEL: &str = "tev1";
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(90);
const BASS_SWAP_CRITERIA: [&str; 5] = [
    "0.00 (beginning)",
    "0.25 (early)",
    "0.50 (middle)",
    "0.75 (late)",
    "1.00 (end)",
];
const EFFECT_AMOUNT_CRITERIA: [&str; 5] = [
    "0.00 (none)",
    "0.25 (subtle)",
    "0.50 (moderate)",
    "0.75 (strong)",
    "1.00 (maximum)",
];
const BASS_SWAP_MAX_SCORE: f64 = (BASS_SWAP_CRITERIA.len() - 1) as f64;
const EFFECT_AMOUNT_MAX_SCORE: f64 = (EFFECT_AMOUNT_CRITERIA.len() - 1) as f64;

/// Ollama endpoint, model, and request timeout.
#[derive(Debug, Clone)]
pub struct ClassifierConfig {
    pub endpoint: String,
    pub model: String,
    pub timeout: Duration,
}

impl Default for ClassifierConfig {
    fn default() -> Self {
        Self {
            endpoint: DEFAULT_ENDPOINT.to_owned(),
            model: DEFAULT_MODEL.to_owned(),
            timeout: DEFAULT_TIMEOUT,
        }
    }
}

impl ClassifierConfig {
    /// Read optional `OLLAMA_HOST` and `OLLAMA_MODEL` overrides.
    pub fn from_env() -> Result<Self, ClassifierError> {
        let defaults = Self::default();
        Ok(Self {
            endpoint: env_setting("OLLAMA_HOST", &defaults.endpoint)?,
            model: env_setting("OLLAMA_MODEL", &defaults.model)?,
            ..defaults
        })
    }
}

/// A recommended technique for blending the outgoing and incoming tracks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionType {
    LongBlend,
    BassSwap,
    EchoOut,
}

impl TransitionType {
    pub const ALL: [Self; 3] = [Self::LongBlend, Self::BassSwap, Self::EchoOut];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LongBlend => "long_blend",
            Self::BassSwap => "bass_swap",
            Self::EchoOut => "echo_out",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LongBlend => "Long Blend",
            Self::BassSwap => "Bass Swap",
            Self::EchoOut => "Echo Out",
        }
    }
}

impl fmt::Display for TransitionType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for TransitionType {
    type Err = ClassifierError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "long_blend" => Ok(Self::LongBlend),
            "bass_swap" => Ok(Self::BassSwap),
            "echo_out" => Ok(Self::EchoOut),
            other => Err(ClassifierError::InvalidDecision(format!(
                "unknown transition type {other:?}"
            ))),
        }
    }
}

/// Optional bounded mixer controls parsed across all transition types from one response.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClassifiedControls {
    pub blend_bars: Option<u8>,
    pub bass_swap_position: Option<f32>,
    pub effect_amount: Option<f32>,
}

/// Full parsed result of a single classifier call, keeping optional controls for overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassificationResult {
    pub decision: TransitionDecision,
    pub all_controls: ClassifiedControls,
}

/// Bounded mixer controls. Fields not applicable to the selected type must be `None`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionControls {
    pub blend_bars: Option<u8>,
    pub bass_swap_position: Option<f32>,
    pub effect_amount: Option<f32>,
}

/// A typed recommendation returned by the classifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionDecision {
    pub transition_type: TransitionType,
    pub controls: TransitionControls,
    pub confidence: f32,
}

impl TransitionDecision {
    /// Check numeric bounds and ensure controls match the selected technique.
    pub fn validate(&self) -> Result<(), ClassifierError> {
        if !is_unit_interval(self.confidence) {
            return Err(ClassifierError::InvalidDecision(
                "confidence must be finite and in 0.0..=1.0".to_owned(),
            ));
        }

        let controls = &self.controls;
        match self.transition_type {
            TransitionType::LongBlend => {
                require_blend_bars(controls.blend_bars)?;
                require_absent(controls.bass_swap_position, "bass_swap_position")?;
                require_absent(controls.effect_amount, "effect_amount")?;
            }
            TransitionType::BassSwap => {
                require_blend_bars(controls.blend_bars)?;
                require_unit_interval(controls.bass_swap_position, "bass_swap_position")?;
                require_absent(controls.effect_amount, "effect_amount")?;
            }
            TransitionType::EchoOut => {
                require_absent(controls.blend_bars, "blend_bars")?;
                require_absent(controls.bass_swap_position, "bass_swap_position")?;
                require_unit_interval(controls.effect_amount, "effect_amount")?;
            }
        }
        Ok(())
    }

    /// Build a validated decision for `override_type`, reusing classifier-suggested
    /// controls when available and falling back to neutral defaults otherwise.
    pub fn with_override(
        &self,
        override_type: TransitionType,
        suggested: &ClassifiedControls,
    ) -> Self {
        let blend_bars = suggested
            .blend_bars
            .filter(|bars| (1..=16).contains(bars))
            .unwrap_or(8);
        let bass_swap_position = suggested
            .bass_swap_position
            .filter(|&value| is_unit_interval(value))
            .unwrap_or(0.5);
        let effect_amount = suggested
            .effect_amount
            .filter(|&value| is_unit_interval(value))
            .unwrap_or(0.5);

        let controls = match override_type {
            TransitionType::LongBlend => TransitionControls {
                blend_bars: Some(blend_bars),
                bass_swap_position: None,
                effect_amount: None,
            },
            TransitionType::BassSwap => TransitionControls {
                blend_bars: Some(blend_bars),
                bass_swap_position: Some(bass_swap_position),
                effect_amount: None,
            },
            TransitionType::EchoOut => TransitionControls {
                blend_bars: None,
                bass_swap_position: None,
                effect_amount: Some(effect_amount),
            },
        };
        let confidence = if is_unit_interval(self.confidence) {
            self.confidence
        } else {
            0.0
        };
        Self {
            transition_type: override_type,
            controls,
            confidence,
        }
    }
}

/// Async Ollama client for transition classification.
pub struct OllamaClassifier {
    client: Ollama,
    model: String,
    timeout: Duration,
    questions: BTreeMap<String, Question>,
}

impl OllamaClassifier {
    pub fn from_env() -> Result<Self, ClassifierError> {
        Self::new(ClassifierConfig::from_env()?)
    }

    pub fn new(config: ClassifierConfig) -> Result<Self, ClassifierError> {
        if config.model.trim().is_empty() {
            return Err(ClassifierError::Configuration(
                "OLLAMA_MODEL must not be empty".to_owned(),
            ));
        }
        if config.timeout.is_zero() {
            return Err(ClassifierError::Configuration(
                "request timeout must be greater than zero".to_owned(),
            ));
        }
        let endpoint = normalize_endpoint(&config.endpoint)?;
        let client = Ollama::try_new(endpoint.as_str())
            .map_err(|error| ClassifierError::Configuration(error.to_string()))?;

        Ok(Self {
            client,
            model: config.model,
            timeout: config.timeout,
            questions: build_questions(),
        })
    }

    /// Ask Ollama to classify a planner-proposed transition and validate its answer.
    pub async fn classify(
        &self,
        packet: &ClassifierFeaturePacket,
    ) -> Result<TransitionDecision, ClassifierError> {
        self.classify_detailed(packet)
            .await
            .map(|result| result.decision)
    }

    /// Ask Ollama to classify a transition and retain optional controls for all styles.
    pub async fn classify_detailed(
        &self,
        packet: &ClassifierFeaturePacket,
    ) -> Result<ClassificationResult, ClassifierError> {
        validate_packet(packet)?;

        let state = serde_json::to_value(packet).map_err(ClassifierError::InputSerialization)?;
        let request = SystemOneRequest::new(&self.model, state, self.questions.clone());

        let response = tokio::time::timeout(self.timeout, self.client.system_one(request))
            .await
            .map_err(|_| ClassifierError::Timeout(self.timeout))?
            .map_err(|error| ClassifierError::Ollama(error.to_string()))?;

        classification_from_answers(&response.answers)
    }
}

fn build_questions() -> BTreeMap<String, Question> {
    BTreeMap::from([
        (
            "transition_type".to_owned(),
            Question::choice(
                "Choose an audible transition style for the two tracks and proposed cue windows. Do not choose a direct cut.",
                [
                    ("long_blend", "A gradual, sustained overlap between tracks."),
                    (
                        "bass_swap",
                        "A gradual overlap with a deliberate low-frequency handoff.",
                    ),
                    (
                        "echo_out",
                        "An echo effect on the outgoing track before the handoff.",
                    ),
                ],
            ),
        ),
        (
            "blend_bars".to_owned(),
            Question::choice(
                "For a gradual blend, choose a phrase-aligned length from 1 to 16 bars.",
                (1..=16).map(|bars| (format!("{bars:02}"), format!("{bars} bars"))),
            ),
        ),
        (
            "bass_swap_position".to_owned(),
            Question::score(
                "Choose where in the blend to hand off the bass: 0 is the beginning, 4 is the end.",
                BASS_SWAP_CRITERIA,
            ),
        ),
        (
            "effect_amount".to_owned(),
            Question::score(
                "Choose echo effect amount: 0 is none, 4 is strongest.",
                EFFECT_AMOUNT_CRITERIA,
            ),
        ),
    ])
}

fn normalize_endpoint(endpoint: &str) -> Result<String, ClassifierError> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        return Err(ClassifierError::Configuration(
            "OLLAMA_HOST must not be empty".to_owned(),
        ));
    }
    if trimmed.contains(char::is_whitespace) {
        return Err(ClassifierError::Configuration(format!(
            "OLLAMA_HOST must not contain whitespace: {trimmed:?}"
        )));
    }
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        if !(scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")) {
            return Err(ClassifierError::Configuration(format!(
                "OLLAMA_HOST must use http or https scheme, got {scheme:?}"
            )));
        }
        if rest.is_empty() {
            return Err(ClassifierError::Configuration(
                "OLLAMA_HOST is missing a host".to_owned(),
            ));
        }
        Ok(trimmed.to_owned())
    } else {
        Ok(format!("http://{trimmed}"))
    }
}

fn validate_packet(packet: &ClassifierFeaturePacket) -> Result<(), ClassifierError> {
    if packet.transition_windows.is_empty() {
        return Err(ClassifierError::NoTransitionWindows);
    }
    for (index, window) in packet.transition_windows.iter().enumerate() {
        validate_window(window.outgoing, "outgoing", index)?;
        validate_window(window.incoming, "incoming", index)?;
    }
    if !packet.compatibility_score.is_finite() {
        return Err(ClassifierError::InvalidInput(
            "compatibility_score must be finite".to_owned(),
        ));
    }
    for (name, value) in [
        ("compatibility.tempo", packet.compatibility.tempo),
        ("compatibility.harmonic", packet.compatibility.harmonic),
        ("compatibility.energy", packet.compatibility.energy),
        ("compatibility.mixability", packet.compatibility.mixability),
    ] {
        if let Some(v) = value
            && !v.is_finite()
        {
            return Err(ClassifierError::InvalidInput(format!(
                "{name} must be finite"
            )));
        }
    }
    validate_track_packet(&packet.current, "current")?;
    validate_track_packet(&packet.candidate, "candidate")?;
    Ok(())
}

fn validate_window(window: TrackWindow, side: &str, index: usize) -> Result<(), ClassifierError> {
    if !window.start_secs.is_finite()
        || !window.end_secs.is_finite()
        || window.start_secs < 0.0
        || window.end_secs <= window.start_secs
    {
        return Err(ClassifierError::InvalidInput(format!(
            "transition_windows[{index}].{side} must be finite with 0.0 <= start_secs < end_secs"
        )));
    }
    Ok(())
}

fn validate_track_packet(track: &TrackFeaturePacket, role: &str) -> Result<(), ClassifierError> {
    if let Some(bpm) = track.bpm
        && (!bpm.is_finite() || bpm <= 0.0)
    {
        return Err(ClassifierError::InvalidInput(format!(
            "{role}.bpm must be finite and positive"
        )));
    }
    for (name, value) in [
        ("energy_mean", track.energy_mean),
        ("energy_dynamic_range", track.energy_dynamic_range),
        ("vocal_density", track.vocal_density),
        ("mixability", track.mixability),
    ] {
        if !value.is_finite() {
            return Err(ClassifierError::InvalidInput(format!(
                "{role}.{name} must be finite"
            )));
        }
    }
    for (name, value) in [
        ("mix_in_secs", track.mix_in_secs),
        ("mix_out_secs", track.mix_out_secs),
    ] {
        if let Some(v) = value
            && (!v.is_finite() || v < 0.0)
        {
            return Err(ClassifierError::InvalidInput(format!(
                "{role}.{name} must be finite and non-negative"
            )));
        }
    }
    Ok(())
}

fn env_setting(name: &str, default: &str) -> Result<String, ClassifierError> {
    match std::env::var(name) {
        Ok(value) => Ok(value),
        Err(std::env::VarError::NotPresent) => Ok(default.to_owned()),
        Err(std::env::VarError::NotUnicode(_)) => Err(ClassifierError::Configuration(format!(
            "{name} is not valid Unicode"
        ))),
    }
}

fn classification_from_answers(
    answers: &std::collections::BTreeMap<String, SystemOneAnswer>,
) -> Result<ClassificationResult, ClassifierError> {
    let decision = decision_from_answers(answers)?;
    let all_controls = ClassifiedControls {
        blend_bars: decision
            .controls
            .blend_bars
            .or_else(|| blend_bars_answer(answers).ok()),
        bass_swap_position: decision.controls.bass_swap_position.or_else(|| {
            normalized_score_answer(answers, "bass_swap_position", BASS_SWAP_MAX_SCORE).ok()
        }),
        effect_amount: decision.controls.effect_amount.or_else(|| {
            normalized_score_answer(answers, "effect_amount", EFFECT_AMOUNT_MAX_SCORE).ok()
        }),
    };
    Ok(ClassificationResult {
        decision,
        all_controls,
    })
}

fn decision_from_answers(
    answers: &std::collections::BTreeMap<String, SystemOneAnswer>,
) -> Result<TransitionDecision, ClassifierError> {
    let (transition_name, confidence) = choice_answer(answers, "transition_type")?;
    let transition_type = match transition_name {
        "long_blend" => TransitionType::LongBlend,
        "bass_swap" => TransitionType::BassSwap,
        "echo_out" => TransitionType::EchoOut,
        unknown => {
            return Err(ClassifierError::InvalidDecision(format!(
                "unknown transition type {unknown:?}"
            )));
        }
    };

    let controls = match transition_type {
        TransitionType::LongBlend => TransitionControls {
            blend_bars: Some(blend_bars_answer(answers)?),
            bass_swap_position: None,
            effect_amount: None,
        },
        TransitionType::BassSwap => TransitionControls {
            blend_bars: Some(blend_bars_answer(answers)?),
            bass_swap_position: Some(normalized_score_answer(
                answers,
                "bass_swap_position",
                BASS_SWAP_MAX_SCORE,
            )?),
            effect_amount: None,
        },
        TransitionType::EchoOut => TransitionControls {
            blend_bars: None,
            bass_swap_position: None,
            effect_amount: Some(normalized_score_answer(
                answers,
                "effect_amount",
                EFFECT_AMOUNT_MAX_SCORE,
            )?),
        },
    };
    // Keep decision confidence anchored on transition_type so choices with
    // different control counts remain directly comparable.
    let decision = TransitionDecision {
        transition_type,
        controls,
        confidence: confidence as f32,
    };
    decision.validate()?;
    Ok(decision)
}

fn choice_answer<'a>(
    answers: &'a std::collections::BTreeMap<String, SystemOneAnswer>,
    name: &str,
) -> Result<(&'a str, f64), ClassifierError> {
    match answers.get(name) {
        Some(SystemOneAnswer::Choice {
            choice, confidence, ..
        }) if is_unit_interval_f64(*confidence) => Ok((choice, *confidence)),
        Some(SystemOneAnswer::Choice { confidence, .. }) => {
            Err(ClassifierError::InvalidClassifierScore {
                answer: format!("{name} confidence"),
                value: *confidence,
            })
        }
        Some(_) => Err(ClassifierError::UnexpectedAnswerType(name.to_owned())),
        None => Err(ClassifierError::MissingAnswer(name.to_owned())),
    }
}

fn blend_bars_answer(
    answers: &std::collections::BTreeMap<String, SystemOneAnswer>,
) -> Result<u8, ClassifierError> {
    let (choice, _) = choice_answer(answers, "blend_bars")?;
    let bars = choice.parse::<u8>().map_err(|_| {
        ClassifierError::InvalidDecision(format!("blend_bars choice {choice:?} is not an integer"))
    })?;
    if (1..=16).contains(&bars) {
        Ok(bars)
    } else {
        Err(ClassifierError::InvalidDecision(format!(
            "blend_bars choice must be in 1..=16, got {bars}"
        )))
    }
}

fn normalized_score_answer(
    answers: &std::collections::BTreeMap<String, SystemOneAnswer>,
    name: &str,
    max_score: f64,
) -> Result<f32, ClassifierError> {
    Ok((score_answer(answers, name, max_score)? / max_score) as f32)
}

fn score_answer(
    answers: &std::collections::BTreeMap<String, SystemOneAnswer>,
    name: &str,
    max_score: f64,
) -> Result<f64, ClassifierError> {
    match answers.get(name) {
        Some(SystemOneAnswer::Score { confidence, .. }) if !is_unit_interval_f64(*confidence) => {
            Err(ClassifierError::InvalidClassifierScore {
                answer: format!("{name} confidence"),
                value: *confidence,
            })
        }
        Some(SystemOneAnswer::Score { score, .. })
            if score.is_finite() && (0.0..=max_score).contains(score) =>
        {
            Ok(*score)
        }
        Some(SystemOneAnswer::Score { score, .. }) => {
            Err(ClassifierError::InvalidClassifierScore {
                answer: name.to_owned(),
                value: *score,
            })
        }
        Some(_) => Err(ClassifierError::UnexpectedAnswerType(name.to_owned())),
        None => Err(ClassifierError::MissingAnswer(name.to_owned())),
    }
}

fn require_blend_bars(value: Option<u8>) -> Result<(), ClassifierError> {
    if matches!(value, Some(1..=16)) {
        Ok(())
    } else {
        Err(ClassifierError::InvalidDecision(
            "blend_bars must be present and in 1..=16 for this transition".to_owned(),
        ))
    }
}

fn require_unit_interval(value: Option<f32>, name: &str) -> Result<(), ClassifierError> {
    if value.is_some_and(is_unit_interval) {
        Ok(())
    } else {
        Err(ClassifierError::InvalidDecision(format!(
            "{name} must be present, finite, and in 0.0..=1.0 for this transition"
        )))
    }
}

fn require_absent<T>(value: Option<T>, name: &str) -> Result<(), ClassifierError> {
    if value.is_none() {
        Ok(())
    } else {
        Err(ClassifierError::InvalidDecision(format!(
            "{name} is not used by this transition"
        )))
    }
}

fn is_unit_interval(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn is_unit_interval_f64(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

#[derive(Debug)]
pub enum ClassifierError {
    Configuration(String),
    NoTransitionWindows,
    InvalidInput(String),
    InputSerialization(serde_json::Error),
    Ollama(String),
    Timeout(Duration),
    MissingAnswer(String),
    UnexpectedAnswerType(String),
    InvalidClassifierScore { answer: String, value: f64 },
    InvalidDecision(String),
}

impl std::fmt::Display for ClassifierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Configuration(message) => write!(f, "classifier configuration error: {message}"),
            Self::NoTransitionWindows => {
                write!(f, "classifier input has no proposed transition windows")
            }
            Self::InvalidInput(message) => {
                write!(f, "invalid classifier input packet: {message}")
            }
            Self::InputSerialization(error) => {
                write!(f, "cannot serialize classifier input: {error}")
            }
            Self::Ollama(error) => write!(f, "Ollama request failed: {error}"),
            Self::Timeout(duration) => {
                write!(f, "Ollama request timed out after {duration:?}")
            }
            Self::MissingAnswer(name) => write!(f, "Ollama omitted the {name} answer"),
            Self::UnexpectedAnswerType(name) => {
                write!(f, "Ollama returned an unexpected answer type for {name}")
            }
            Self::InvalidClassifierScore { answer, value } => {
                write!(f, "Ollama returned invalid {answer} score {value}")
            }
            Self::InvalidDecision(message) => {
                write!(f, "invalid classifier decision: {message}")
            }
        }
    }
}

impl std::error::Error for ClassifierError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InputSerialization(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        collections::BTreeMap,
        io::{Read, Write},
        net::TcpListener,
        thread,
    };

    use ollama_rs::generation::systemone::SystemOneAnswer;

    use crate::planner::{
        CompatibilityBreakdown, TrackFeaturePacket, TrackWindow, TransitionWindow,
    };

    fn packet() -> ClassifierFeaturePacket {
        let track = |file_path: &str| TrackFeaturePacket {
            file_path: file_path.to_owned(),
            title: None,
            artist: None,
            bpm: Some(120.0),
            camelot_key: Some("8A".to_owned()),
            energy_mean: 0.6,
            energy_dynamic_range: 0.3,
            vocal_density: 0.1,
            mixability: 0.8,
            mix_in_secs: Some(0.0),
            mix_out_secs: Some(80.0),
        };
        ClassifierFeaturePacket {
            current: track("/music/current.flac"),
            candidate: track("/music/next.flac"),
            compatibility: CompatibilityBreakdown {
                tempo: Some(1.0),
                harmonic: Some(0.9),
                energy: Some(0.8),
                mixability: Some(0.7),
            },
            compatibility_score: 0.9,
            transition_windows: vec![TransitionWindow {
                outgoing: TrackWindow {
                    start_secs: 80.0,
                    end_secs: 120.0,
                },
                incoming: TrackWindow {
                    start_secs: 0.0,
                    end_secs: 16.0,
                },
            }],
        }
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 1024];
        let mut header_end = None;
        let mut content_length = 0usize;

        loop {
            let n = stream.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            buffer.extend_from_slice(&chunk[..n]);
            if header_end.is_none()
                && let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n")
            {
                let end = pos + 4;
                header_end = Some(end);
                let headers = String::from_utf8_lossy(&buffer[..end]);
                for line in headers.lines() {
                    if let Some((name, value)) = line.split_once(':')
                        && name.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().unwrap_or(0);
                    }
                }
            }
            if let Some(end) = header_end
                && buffer.len() >= end + content_length
            {
                break;
            }
        }
        String::from_utf8_lossy(&buffer).into_owned()
    }

    fn mock_ollama(
        status: &'static str,
        body: String,
        delay: Duration,
    ) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_http_request(&mut stream);
            thread::sleep(delay);
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            request
        });
        (endpoint, server)
    }

    fn choice_answer(choice: &str, confidence: f64) -> SystemOneAnswer {
        SystemOneAnswer::Choice {
            choice: choice.to_owned(),
            probabilities: BTreeMap::new(),
            confidence,
        }
    }

    fn score_answer(score: f64) -> SystemOneAnswer {
        SystemOneAnswer::Score {
            score,
            legend: BTreeMap::new(),
            probabilities: BTreeMap::new(),
            confidence: 0.8,
        }
    }

    fn answers_for(transition_type: &str) -> BTreeMap<String, SystemOneAnswer> {
        BTreeMap::from([
            (
                "transition_type".to_owned(),
                choice_answer(transition_type, 0.9),
            ),
            ("blend_bars".to_owned(), choice_answer("08", 0.8)),
            ("bass_swap_position".to_owned(), score_answer(2.0)),
            ("effect_amount".to_owned(), score_answer(3.0)),
        ])
    }

    #[test]
    fn answer_mapping_builds_only_audible_transitions() {
        let long_blend = decision_from_answers(&answers_for("long_blend")).unwrap();
        assert_eq!(long_blend.transition_type, TransitionType::LongBlend);
        assert_eq!(long_blend.controls.blend_bars, Some(8));

        let bass_swap = decision_from_answers(&answers_for("bass_swap")).unwrap();
        assert_eq!(bass_swap.controls.blend_bars, Some(8));
        assert_eq!(bass_swap.controls.bass_swap_position, Some(0.5));

        let echo_out = decision_from_answers(&answers_for("echo_out")).unwrap();
        assert_eq!(echo_out.controls.effect_amount, Some(0.75));
        assert_eq!(echo_out.confidence, 0.9);

        assert!(matches!(
            decision_from_answers(&answers_for("cut")),
            Err(ClassifierError::InvalidDecision(_))
        ));
    }

    #[test]
    fn answer_mapping_rejects_missing_unknown_and_out_of_range_values() {
        let mut missing_control = answers_for("long_blend");
        missing_control.remove("blend_bars");
        assert!(matches!(
            decision_from_answers(&missing_control),
            Err(ClassifierError::MissingAnswer(name)) if name == "blend_bars"
        ));

        let mut wrong_type = answers_for("long_blend");
        wrong_type.insert("transition_type".to_owned(), score_answer(1.0));
        assert!(matches!(
            decision_from_answers(&wrong_type),
            Err(ClassifierError::UnexpectedAnswerType(name)) if name == "transition_type"
        ));

        let mut invalid_score = answers_for("bass_swap");
        invalid_score.insert("bass_swap_position".to_owned(), score_answer(5.0));
        assert!(matches!(
            decision_from_answers(&invalid_score),
            Err(ClassifierError::InvalidClassifierScore { answer, .. }) if answer == "bass_swap_position"
        ));

        assert!(matches!(
            decision_from_answers(&answers_for("unexpected")),
            Err(ClassifierError::InvalidDecision(_))
        ));
    }

    fn system_one_response(transition_type: &str) -> String {
        serde_json::json!({
            "model": "tev1",
            "answers": {
                "transition_type": {
                    "type": "choice",
                    "choice": transition_type,
                    "probabilities": {"long_blend": 0.9, "bass_swap": 0.05, "echo_out": 0.05},
                    "confidence": 0.9
                },
                "blend_bars": {
                    "type": "choice",
                    "choice": "08",
                    "probabilities": {"08": 0.8, "04": 0.2},
                    "confidence": 0.8
                },
                "bass_swap_position": {
                    "type": "score",
                    "score": 2.0,
                    "legend": {},
                    "probabilities": {},
                    "confidence": 0.8
                },
                "effect_amount": {
                    "type": "score",
                    "score": 3.0,
                    "legend": {},
                    "probabilities": {},
                    "confidence": 0.8
                }
            },
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })
        .to_string()
    }

    #[test]
    fn defaults_use_local_ollama_and_tev1() {
        let config = ClassifierConfig::default();
        assert_eq!(config.endpoint, DEFAULT_ENDPOINT);
        assert_eq!(config.model, DEFAULT_MODEL);
        assert_eq!(config.timeout, DEFAULT_TIMEOUT);
    }

    #[test]
    fn classifier_rejects_invalid_configuration() {
        let config = ClassifierConfig {
            endpoint: "not a url".to_owned(),
            ..ClassifierConfig::default()
        };
        assert!(matches!(
            OllamaClassifier::new(config),
            Err(ClassifierError::Configuration(_))
        ));

        let config = ClassifierConfig {
            timeout: Duration::ZERO,
            ..ClassifierConfig::default()
        };
        assert!(matches!(
            OllamaClassifier::new(config),
            Err(ClassifierError::Configuration(_))
        ));
    }

    #[tokio::test]
    async fn ollama_api_errors_are_returned_to_the_caller() {
        let (endpoint, server) = mock_ollama(
            "404 Not Found",
            r#"{"error":"model not found"}"#.to_owned(),
            Duration::ZERO,
        );
        let config = ClassifierConfig {
            endpoint,
            ..ClassifierConfig::default()
        };
        let classifier = OllamaClassifier::new(config).unwrap();

        let result = classifier.classify(&packet()).await;
        let request = server.join().unwrap();

        assert!(matches!(result, Err(ClassifierError::Ollama(_))));
        assert!(request.starts_with("POST /v1/systemone "));
    }

    #[tokio::test]
    async fn classifier_reads_a_system_one_response() {
        let (endpoint, server) =
            mock_ollama("200 OK", system_one_response("long_blend"), Duration::ZERO);
        let config = ClassifierConfig {
            endpoint,
            ..ClassifierConfig::default()
        };
        let classifier = OllamaClassifier::new(config).unwrap();

        let decision = classifier.classify(&packet()).await.unwrap();
        let request = server.join().unwrap();

        assert!(request.starts_with("POST /v1/systemone "));
        let (_, body) = request.split_once("\r\n\r\n").unwrap();
        let payload: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(payload["model"], "tev1");
        assert_eq!(
            payload["state"]["current"]["file_path"],
            "/music/current.flac"
        );
        let blend_criteria = payload["questions"]["blend_bars"]["criteria"]
            .as_object()
            .unwrap();
        let keys: Vec<&str> = blend_criteria.keys().map(String::as_str).collect();
        assert_eq!(keys.first().copied(), Some("01"));
        assert_eq!(keys.last().copied(), Some("16"));
        assert_eq!(keys.len(), 16);

        assert_eq!(decision.transition_type, TransitionType::LongBlend);
        assert_eq!(decision.controls.blend_bars, Some(8));
        assert_eq!(decision.confidence, 0.9);
    }

    #[tokio::test]
    async fn classifier_enforces_its_request_timeout() {
        let (endpoint, server) = mock_ollama(
            "200 OK",
            system_one_response("long_blend"),
            Duration::from_millis(100),
        );
        let config = ClassifierConfig {
            endpoint,
            timeout: Duration::from_millis(10),
            ..ClassifierConfig::default()
        };
        let classifier = OllamaClassifier::new(config).unwrap();

        let result = classifier.classify(&packet()).await;
        let _request = server.join().unwrap();

        assert!(matches!(result, Err(ClassifierError::Timeout(_))));
    }

    #[tokio::test]
    async fn classifier_rejects_packets_without_transition_windows() {
        let classifier = OllamaClassifier::new(ClassifierConfig::default()).unwrap();
        let mut packet = packet();
        packet.transition_windows.clear();

        assert!(matches!(
            classifier.classify(&packet).await,
            Err(ClassifierError::NoTransitionWindows)
        ));
    }

    #[test]
    fn endpoint_normalization_handles_bare_hosts_and_rejects_bad_schemes() {
        assert_eq!(
            normalize_endpoint(" localhost:11434 ").unwrap(),
            "http://localhost:11434"
        );
        assert_eq!(
            normalize_endpoint("https://ollama.example.com:11434").unwrap(),
            "https://ollama.example.com:11434"
        );
        assert!(matches!(
            normalize_endpoint(""),
            Err(ClassifierError::Configuration(_))
        ));
        assert!(matches!(
            normalize_endpoint("ftp://localhost:11434"),
            Err(ClassifierError::Configuration(_))
        ));
        let bare = ClassifierConfig {
            endpoint: "localhost:11434".to_owned(),
            ..ClassifierConfig::default()
        };
        assert!(OllamaClassifier::new(bare).is_ok());
    }

    #[test]
    fn transition_decision_validate_rejects_incompatible_and_out_of_bounds_controls() {
        let mut invalid_conf = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: None,
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: f32::NAN,
        };
        assert!(matches!(
            invalid_conf.validate(),
            Err(ClassifierError::InvalidDecision(_))
        ));
        invalid_conf.confidence = 0.8;
        invalid_conf.controls.blend_bars = Some(17);
        assert!(matches!(
            invalid_conf.validate(),
            Err(ClassifierError::InvalidDecision(_))
        ));

        let bad_bars = TransitionDecision {
            transition_type: TransitionType::LongBlend,
            controls: TransitionControls {
                blend_bars: Some(17),
                bass_swap_position: None,
                effect_amount: None,
            },
            confidence: 0.9,
        };
        assert!(matches!(
            bad_bars.validate(),
            Err(ClassifierError::InvalidDecision(_))
        ));
    }

    #[test]
    fn score_answer_rejects_invalid_score_confidence_and_nan() {
        let mut bad_conf = answers_for("bass_swap");
        bad_conf.insert(
            "bass_swap_position".to_owned(),
            SystemOneAnswer::Score {
                score: 2.0,
                legend: BTreeMap::new(),
                probabilities: BTreeMap::new(),
                confidence: f64::NAN,
            },
        );
        assert!(matches!(
            decision_from_answers(&bad_conf),
            Err(ClassifierError::InvalidClassifierScore { answer, .. }) if answer == "bass_swap_position confidence"
        ));

        let mut nan_score = answers_for("echo_out");
        nan_score.insert("effect_amount".to_owned(), score_answer(f64::NAN));
        assert!(matches!(
            decision_from_answers(&nan_score),
            Err(ClassifierError::InvalidClassifierScore { answer, .. }) if answer == "effect_amount"
        ));
    }

    #[tokio::test]
    async fn classifier_rejects_invalid_windows_and_non_finite_packet_fields() {
        let classifier = OllamaClassifier::new(ClassifierConfig::default()).unwrap();

        let mut bad_window = packet();
        bad_window.transition_windows[0].outgoing.end_secs = 80.0;
        assert!(matches!(
            classifier.classify(&bad_window).await,
            Err(ClassifierError::InvalidInput(_))
        ));

        let mut nan_bpm = packet();
        nan_bpm.current.bpm = Some(f32::NAN);
        assert!(matches!(
            classifier.classify(&nan_bpm).await,
            Err(ClassifierError::InvalidInput(_))
        ));
    }

    #[test]
    fn transition_type_string_and_label_helpers_round_trip() {
        for transition_type in TransitionType::ALL {
            assert_eq!(
                TransitionType::from_str(transition_type.as_str()).unwrap(),
                transition_type
            );
            assert_eq!(
                TransitionType::from_str(&transition_type.as_str().to_ascii_uppercase()).unwrap(),
                transition_type
            );
            assert_eq!(transition_type.to_string(), transition_type.label());
        }
        assert!(TransitionType::from_str("cut").is_err());
    }

    #[test]
    fn classification_from_answers_retains_optional_controls_for_overrides() {
        let mut answers = answers_for("long_blend");
        let result = classification_from_answers(&answers).unwrap();
        assert_eq!(result.decision.transition_type, TransitionType::LongBlend);
        assert_eq!(result.all_controls.blend_bars, Some(8));
        assert_eq!(result.all_controls.bass_swap_position, Some(0.5));
        assert_eq!(result.all_controls.effect_amount, Some(0.75));

        let bass_override = result
            .decision
            .with_override(TransitionType::BassSwap, &result.all_controls);
        bass_override.validate().unwrap();
        assert_eq!(bass_override.transition_type, TransitionType::BassSwap);
        assert_eq!(bass_override.controls.blend_bars, Some(8));
        assert_eq!(bass_override.controls.bass_swap_position, Some(0.5));
        assert_eq!(bass_override.controls.effect_amount, None);
        assert_eq!(bass_override.confidence, 0.9);

        let echo_override = result
            .decision
            .with_override(TransitionType::EchoOut, &result.all_controls);
        echo_override.validate().unwrap();
        assert_eq!(echo_override.transition_type, TransitionType::EchoOut);
        assert_eq!(echo_override.controls.blend_bars, None);
        assert_eq!(echo_override.controls.bass_swap_position, None);
        assert_eq!(echo_override.controls.effect_amount, Some(0.75));

        // Missing or invalid unused controls still allow classification and fall back cleanly.
        answers.remove("bass_swap_position");
        answers.insert("effect_amount".to_owned(), score_answer(9.0));
        let partial = classification_from_answers(&answers).unwrap();
        assert_eq!(partial.all_controls.bass_swap_position, None);
        assert_eq!(partial.all_controls.effect_amount, None);

        let fallback_bass = partial
            .decision
            .with_override(TransitionType::BassSwap, &partial.all_controls);
        fallback_bass.validate().unwrap();
        assert_eq!(fallback_bass.controls.bass_swap_position, Some(0.5));

        let fallback_echo = partial
            .decision
            .with_override(TransitionType::EchoOut, &partial.all_controls);
        fallback_echo.validate().unwrap();
        assert_eq!(fallback_echo.controls.effect_amount, Some(0.5));
    }

    #[tokio::test]
    async fn classifier_reports_malformed_json_responses() {
        let (endpoint, server) = mock_ollama("200 OK", "not json".to_owned(), Duration::ZERO);
        let config = ClassifierConfig {
            endpoint,
            ..ClassifierConfig::default()
        };
        let classifier = OllamaClassifier::new(config).unwrap();

        let result = classifier.classify(&packet()).await;
        let _request = server.join().unwrap();

        assert!(matches!(result, Err(ClassifierError::Ollama(_))));
    }
}
