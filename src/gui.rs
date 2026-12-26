use std::{
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver},
    thread,
    time::Duration,
};

use gpui::{
    App, Context, FocusHandle, Focusable, KeyDownEvent, Render, ScrollHandle, Window,
    WindowOptions, div, prelude::*, px, rgb,
};
use rust_ollama_auto_dj::{
    classifier::TransitionType,
    pipeline::{self, PipelineEvent, PipelineOptions, PlannedTransition, ProgressLevel},
};

const MIX_TYPE_OPTIONS: [(Option<TransitionType>, &str); 4] = [
    (None, "Auto (Classifier)"),
    (Some(TransitionType::LongBlend), "Long Blend"),
    (Some(TransitionType::BassSwap), "Bass Swap"),
    (Some(TransitionType::EchoOut), "Echo Out"),
];

enum UiMessage {
    Progress(PipelineEvent),
    PlannedTransition(PlannedTransition),
    Finished(Result<(), String>),
}

#[derive(Clone, Copy)]
enum FolderTarget {
    Input,
    Output,
}

#[derive(Clone, Copy)]
enum LogLevel {
    Info,
    Warning,
    Error,
}

struct LogEntry {
    level: LogLevel,
    message: String,
}

impl LogEntry {
    fn info(message: impl Into<String>) -> Self {
        Self {
            level: LogLevel::Info,
            message: message.into(),
        }
    }

    fn warning(message: impl Into<String>) -> Self {
        Self {
            level: LogLevel::Warning,
            message: format!("Warning: {}", message.into()),
        }
    }

    fn error(message: impl Into<String>) -> Self {
        Self {
            level: LogLevel::Error,
            message: message.into(),
        }
    }

    fn color(&self) -> gpui::Rgba {
        match self.level {
            LogLevel::Info => rgb(0xe8e8e8),
            LogLevel::Warning => rgb(0xf2c94c),
            LogLevel::Error => rgb(0xff6b6b),
        }
    }
}

struct MainView {
    input_folder: Option<PathBuf>,
    output_folder: Option<PathBuf>,
    filename: String,
    filename_focus: FocusHandle,
    mix_type: Option<TransitionType>,
    running: bool,
    classifier_results: Vec<PlannedTransition>,
    results_scroll: ScrollHandle,
    logs: Vec<LogEntry>,
    logs_scroll: ScrollHandle,
}

impl MainView {
    fn new(cx: &mut Context<Self>) -> Self {
        Self {
            input_folder: None,
            output_folder: None,
            filename: "mix.wav".to_owned(),
            filename_focus: cx.focus_handle(),
            mix_type: None,
            running: false,
            classifier_results: Vec::new(),
            results_scroll: ScrollHandle::new(),
            logs: Vec::new(),
            logs_scroll: ScrollHandle::new(),
        }
    }

    fn set_mix_type(&mut self, mix_type: Option<TransitionType>, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        self.mix_type = mix_type;
        cx.notify();
    }

    fn push_log(&mut self, entry: LogEntry) {
        self.logs.push(entry);
        self.logs_scroll.scroll_to_bottom();
    }

    fn pick_folder(&mut self, target: FolderTarget, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        cx.spawn(async move |this, cx| {
            let Some(handle) = rfd::AsyncFileDialog::new().pick_folder().await else {
                return;
            };
            let path = handle.path().to_path_buf();
            let _ = this.update(cx, |view, cx| {
                if view.running {
                    return;
                }
                match target {
                    FolderTarget::Input => view.input_folder = Some(path),
                    FolderTarget::Output => view.output_folder = Some(path),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn choose_input(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.pick_folder(FolderTarget::Input, cx);
    }

    fn choose_output(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        self.pick_folder(FolderTarget::Output, cx);
    }

    fn start(&mut self, _: &gpui::ClickEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.running {
            return;
        }

        let Some(input_folder) = self.input_folder.clone() else {
            self.push_log(LogEntry::error("Error: select an input folder first."));
            cx.notify();
            return;
        };
        let Some(output_folder) = self.output_folder.clone() else {
            self.push_log(LogEntry::error("Error: select an output folder first."));
            cx.notify();
            return;
        };

        match output_path(&output_folder, &self.filename) {
            Ok(output_path) => self.start_pipeline(input_folder, output_path, cx),
            Err(error) => {
                self.push_log(LogEntry::error(format!("Error: {error}")));
                cx.notify();
            }
        }
    }

    fn start_pipeline(
        &mut self,
        input_folder: PathBuf,
        output_path: PathBuf,
        cx: &mut Context<Self>,
    ) {
        self.classifier_results.clear();
        self.logs.clear();
        self.push_log(LogEntry::info("Starting mix pipeline..."));
        self.running = true;

        let options = PipelineOptions {
            music_folder: input_folder,
            output_path,
            transition_type_override: self.mix_type,
        };
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let result = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| error.to_string())
                .and_then(|runtime| {
                    runtime
                        .block_on(pipeline::run_pipeline_with_transitions(
                            options,
                            &mut |event| {
                                let _ = sender.send(UiMessage::Progress(event));
                            },
                            &mut |transition| {
                                let _ = sender.send(UiMessage::PlannedTransition(transition));
                            },
                        ))
                        .map(|_| ())
                        .map_err(|error| error.to_string())
                });
            let _ = sender.send(UiMessage::Finished(result));
        });

        self.poll_worker(receiver, cx);
        cx.notify();
    }

    fn poll_worker(&self, receiver: Receiver<UiMessage>, cx: &mut Context<Self>) {
        let view = cx.weak_entity();
        cx.spawn(async move |_this, cx| {
            loop {
                let mut finished = false;
                let mut disconnected = false;
                loop {
                    match receiver.try_recv() {
                        Ok(message) => {
                            finished |= matches!(message, UiMessage::Finished(_));
                            if view
                                .update(cx, |view, cx| view.handle_worker_message(message, cx))
                                .is_err()
                            {
                                return;
                            }
                        }
                        Err(mpsc::TryRecvError::Empty) => break,
                        Err(mpsc::TryRecvError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
                if finished {
                    return;
                }
                if disconnected {
                    let _ = view.update(cx, |view, cx| {
                        view.handle_worker_message(
                            UiMessage::Finished(Err("mix worker stopped unexpectedly".to_owned())),
                            cx,
                        )
                    });
                    return;
                }
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
            }
        })
        .detach();
    }

    fn handle_worker_message(&mut self, message: UiMessage, cx: &mut Context<Self>) {
        match message {
            UiMessage::Progress(event) => {
                let entry = match event.level {
                    ProgressLevel::Info => LogEntry::info(event.message),
                    ProgressLevel::Warning => LogEntry::warning(event.message),
                };
                self.push_log(entry);
            }
            UiMessage::PlannedTransition(transition) => {
                self.classifier_results.push(transition);
                self.results_scroll.scroll_to_bottom();
            }
            UiMessage::Finished(Ok(())) => {
                self.running = false;
            }
            UiMessage::Finished(Err(error)) => {
                self.push_log(LogEntry::error(format!("Mix pipeline failed: {error}")));
                self.running = false;
            }
        }
        cx.notify();
    }

    fn append_filename_character(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        let modifiers = event.keystroke.modifiers;
        if event.keystroke.key == "backspace" {
            self.filename.pop();
        } else if !modifiers.control && !modifiers.alt && !modifiers.platform {
            if let Some(character) = &event.keystroke.key_char {
                if !character.chars().any(char::is_control) {
                    self.filename.push_str(character);
                }
            }
        }
        cx.notify();
    }
}

impl Focusable for MainView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.filename_focus.clone()
    }
}

impl Render for MainView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let input_label = self
            .input_folder
            .as_deref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "Select an input folder".to_owned());
        let output_label = self
            .output_folder
            .as_deref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "Select an output folder".to_owned());
        let filename_focused = self.filename_focus.is_focused(window);

        let picker_bg = if self.running {
            rgb(0x282c32)
        } else {
            rgb(0x343941)
        };
        let picker_text = if self.running {
            rgb(0x888d96)
        } else {
            rgb(0xe8e8e8)
        };

        div()
            .size_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_4()
            .bg(rgb(0x17191d))
            .text_color(rgb(0xe8e8e8))
            .child(div().text_size(px(24.)).child("Rust Ollama Auto DJ"))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .id("choose-input")
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .bg(picker_bg)
                            .text_color(picker_text)
                            .child("Choose input folder")
                            .on_click(cx.listener(Self::choose_input)),
                    )
                    .child(div().flex_1().min_w(px(0.)).child(input_label)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .id("choose-output")
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .bg(picker_bg)
                            .text_color(picker_text)
                            .child("Choose output folder")
                            .on_click(cx.listener(Self::choose_output)),
                    )
                    .child(div().flex_1().min_w(px(0.)).child(output_label)),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child("WAV filename")
                    .child(
                        div()
                            .id("filename")
                            .track_focus(&self.filename_focus)
                            .on_click(cx.listener(|this, _, window, cx| {
                                window.focus(&this.filename_focus, cx);
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                this.append_filename_character(event, cx);
                            }))
                            .px_2()
                            .py_1()
                            .min_w(px(260.))
                            .border_1()
                            .rounded_md()
                            .border_color(if filename_focused {
                                rgb(0x74a7ff)
                            } else {
                                rgb(0x555a64)
                            })
                            .child(self.filename.clone()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .flex_wrap()
                            .gap_2()
                            .child("Mix type")
                            .children(MIX_TYPE_OPTIONS.into_iter().enumerate().map(
                                |(index, (option, label))| {
                                    let selected = self.mix_type == option;
                                    let bg = if self.running {
                                        if selected {
                                            rgb(0x284768)
                                        } else {
                                            rgb(0x282c32)
                                        }
                                    } else if selected {
                                        rgb(0x2463a5)
                                    } else {
                                        rgb(0x343941)
                                    };
                                    let text = if self.running {
                                        rgb(0x888d96)
                                    } else {
                                        rgb(0xe8e8e8)
                                    };
                                    div()
                                        .id(("mix-type", index))
                                        .px_3()
                                        .py_1()
                                        .rounded_md()
                                        .bg(bg)
                                        .text_color(text)
                                        .child(label)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.set_mix_type(option, cx);
                                        }))
                                },
                            )),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(rgb(0x9aa0aa))
                            .child(mix_type_hint(self.mix_type)),
                    ),
            )
            .child(
                div()
                    .id("start")
                    .px_4()
                    .py_2()
                    .rounded_md()
                    .bg(if self.running {
                        rgb(0x44484f)
                    } else {
                        rgb(0x2463a5)
                    })
                    .child(if self.running { "Running..." } else { "Start" })
                    .on_click(cx.listener(Self::start)),
            )
            .child(div().text_size(px(16.)).child("Classifier results"))
            .child(
                div()
                    .id("classifier-results")
                    .min_h(px(72.))
                    .max_h(px(160.))
                    .overflow_y_scroll()
                    .track_scroll(&self.results_scroll)
                    .p_2()
                    .border_1()
                    .rounded_md()
                    .border_color(rgb(0x555a64))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .children(if self.classifier_results.is_empty() {
                        vec![
                            div()
                                .text_color(rgb(0x888d96))
                                .child("No transitions classified yet.")
                                .into_any_element(),
                        ]
                    } else {
                        self.classifier_results
                            .iter()
                            .map(|transition| {
                                let (applied_summary, applied_color) =
                                    format_applied_summary(transition);
                                div()
                                    .flex()
                                    .flex_col()
                                    .p_2()
                                    .rounded_md()
                                    .bg(rgb(0x22252b))
                                    .child(format!(
                                        "{} -> {}",
                                        transition.outgoing_track, transition.incoming_track
                                    ))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_wrap()
                                            .gap_3()
                                            .text_size(px(13.))
                                            .child(
                                                div()
                                                    .text_color(rgb(0xc8cdd6))
                                                    .child(format_classifier_summary(transition)),
                                            )
                                            .child(
                                                div()
                                                    .text_color(applied_color)
                                                    .child(applied_summary),
                                            ),
                                    )
                                    .into_any_element()
                            })
                            .collect()
                    }),
            )
            .child(div().text_size(px(16.)).child("Running information"))
            .child(
                div()
                    .id("logs")
                    .flex_1()
                    .min_h(px(120.))
                    .overflow_y_scroll()
                    .track_scroll(&self.logs_scroll)
                    .p_2()
                    .border_1()
                    .rounded_md()
                    .border_color(rgb(0x555a64))
                    .flex()
                    .flex_col()
                    .children(
                        self.logs.iter().map(|entry| {
                            div().text_color(entry.color()).child(entry.message.clone())
                        }),
                    ),
            )
    }
}

fn mix_type_hint(selection: Option<TransitionType>) -> &'static str {
    match selection {
        None => "Uses the Ollama classifier recommendation.",
        Some(_) => "Classifier still runs and reports its recommendation for every transition.",
    }
}

fn format_classifier_summary(transition: &PlannedTransition) -> String {
    format!(
        "Classifier: {} ({:.0}%)",
        transition.classifier_type.label(),
        transition.classifier_confidence * 100.0
    )
}

fn format_applied_summary(transition: &PlannedTransition) -> (String, gpui::Rgba) {
    let label = transition.applied_type.label();
    let (status, color) = if transition.override_requested {
        if transition.overridden() {
            (format!("Applied: {label} (override)"), rgb(0xf2c94c))
        } else {
            (
                format!("Applied: {label} (selected, matches classifier)"),
                rgb(0x6fcf97),
            )
        }
    } else {
        (format!("Applied: {label}"), rgb(0x74a7ff))
    };

    let mut details = vec![format!(
        "{:.1}s, {} bar(s)",
        transition.duration_secs, transition.blend_bars
    )];
    if let Some(swap) = transition.bass_swap_at {
        details.push(format!("swap @ {:.0}%", swap * 100.0));
    }
    if let Some(amount) = transition.echo_amount {
        details.push(format!("effect {:.0}%", amount * 100.0));
    }
    (format!("{status} | {}", details.join(", ")), color)
}

fn output_path(folder: &Path, filename: &str) -> Result<PathBuf, String> {
    let filename = filename.trim();
    let path = Path::new(filename);
    if filename.is_empty()
        || filename == "."
        || filename == ".."
        || filename.contains('/')
        || filename.contains('\\')
        || path.file_name().and_then(|name| name.to_str()) != Some(filename)
    {
        return Err("enter a filename without directory components".to_owned());
    }

    if filename.starts_with('.') && !filename[1..].contains('.') {
        return Err("enter a filename stem before the extension".to_owned());
    }

    let output_name = if path.extension().is_none() {
        format!("{filename}.wav")
    } else if path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
    {
        filename.to_owned()
    } else {
        return Err("the output filename must use the .wav extension".to_owned());
    };

    Ok(folder.join(output_name))
}

pub fn run() {
    #[cfg(all(
        any(target_os = "linux", target_os = "freebsd"),
        not(target_env = "ohos")
    ))]
    let app = gpui_platform::linux(gpui::WindowingModes::WAYLAND | gpui::WindowingModes::X11);

    #[cfg(not(all(
        any(target_os = "linux", target_os = "freebsd"),
        not(target_env = "ohos")
    )))]
    let app = gpui_platform::application();

    app.run(|cx| {
        let open_task = cx.open_window(WindowOptions::default(), |_, cx| cx.new(MainView::new));
        cx.spawn(async move |_cx| {
            if let Err(error) = open_task.await {
                eprintln!("Failed to open window: {error:#}");
            }
        })
        .detach();
        cx.activate(true);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_path_adds_wav_extension_and_keeps_it_inside_folder() {
        let folder = Path::new("/music/mixes");

        assert_eq!(
            output_path(folder, "session").unwrap(),
            PathBuf::from("/music/mixes/session.wav")
        );
        assert_eq!(
            output_path(folder, "session.WAV").unwrap(),
            PathBuf::from("/music/mixes/session.WAV")
        );
    }

    #[test]
    fn output_path_rejects_directory_components_and_non_wav_extensions() {
        let folder = Path::new("/music/mixes");

        assert!(output_path(folder, "../outside.wav").is_err());
        assert!(output_path(folder, "session.mp3").is_err());
        assert!(output_path(folder, ".wav").is_err());
        assert!(output_path(folder, ".mp3").is_err());
        assert!(output_path(folder, " ").is_err());
    }

    #[test]
    fn transition_result_formatting_shows_classifier_and_override_state() {
        let transition = PlannedTransition {
            outgoing_track: "Track A".to_owned(),
            incoming_track: "Track B".to_owned(),
            classifier_type: TransitionType::LongBlend,
            classifier_confidence: 0.9,
            applied_type: TransitionType::BassSwap,
            override_requested: true,
            duration_secs: 16.0,
            blend_bars: 8,
            bass_swap_at: Some(0.5),
            echo_amount: None,
            outgoing_cue_secs: 80.0,
            incoming_cue_secs: 0.0,
        };
        assert_eq!(
            format_classifier_summary(&transition),
            "Classifier: Long Blend (90%)"
        );
        let (applied, color) = format_applied_summary(&transition);
        assert_eq!(
            applied,
            "Applied: Bass Swap (override) | 16.0s, 8 bar(s), swap @ 50%"
        );
        assert_eq!(color, rgb(0xf2c94c));
        assert!(mix_type_hint(Some(TransitionType::BassSwap)).contains("Classifier still runs"));
    }
}
