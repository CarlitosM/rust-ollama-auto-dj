# Agent and Engineering Guide

## Purpose

`rust-ollama-auto-dj` is a Rust application that turns a folder of music into a single DJ mix. It discovers tracks, extracts audio and tag features, uses Ollama to choose transition styles, builds deterministic mix recipes, and renders a stereo PCM16 WAV file.

The project provides both a command-line interface and an optional GPUI desktop interface. The Rust library is exposed by `src/lib.rs`; `src/main.rs` is only the executable entry point.

## Repository Structure

```text
Cargo.toml       # Package metadata, features, dependencies
Cargo.lock       # Locked dependency graph
src/
  main.rs        # CLI/GUI entry point
  lib.rs         # Public library module exports
  pipeline.rs    # End-to-end orchestration
  ingest.rs      # Folder discovery, metadata extraction, SQLite catalog
  decode.rs      # Symphonia decoding and sample-rate conversion
  analyze.rs     # Offline tempo, meter, key, energy, spectral, and structure analysis
  features.rs    # Analysis-to-DJ-feature extraction
  planner.rs     # Track ranking and transition-window candidates
  classifier.rs  # Ollama request/response and transition decision validation
  transition_engine.rs
                 # Deterministic MixRecipe creation
  renderer.rs    # Audio transition execution and WAV rendering
  export.rs      # WAV path and file-writing safety
  gui.rs          # GPUI desktop interface
target/          # Generated Cargo output; gitignored
```

Tests are embedded in the source modules with `#[cfg(test)]`; there is currently no separate `tests/` directory.

## Architecture and Data Flow

```text
Music folder
  -> ingest::ingest_folder_with_reporter
  -> TrackMeta list
  -> decode + TrackAnalyzer
  -> TrackAnalysis
  -> features::extract_features
  -> ranked next-track candidates + transition windows
  -> Ollama ClassificationResult
  -> optional transition-type override
  -> classified/applied transition report
  -> deterministic MixRecipe
  -> renderer::render_sequence
  -> 44.1 kHz stereo PCM16 WAV
```

### Entry Points

- `src/main.rs`
  - Parses the CLI or launches the GUI.
  - CLI: `rust-ollama-auto-dj [--transition-type auto|long_blend|bass_swap|echo_out] <music_folder> [output.wav]`
  - `--transition-type` and `--transition-type=<value>` are both accepted.
  - `auto` leaves transition selection to Ollama; the three concrete values override Ollama's selected type for every rendered edge.
  - GUI: `rust-ollama-auto-dj --gui`
  - The GUI and GPUI dependencies are enabled by the default `gui` feature.
  - `--gui` requires the `gui` feature; otherwise the executable reports that support is disabled.
- `src/pipeline.rs`
  - Owns orchestration and progress reporting.
  - `run_pipeline` is the primary end-to-end library API.
  - `PipelineOptions` carries the optional `transition_type_override`.
  - `run_pipeline_with_transitions` additionally reports each `PlannedTransition` through a callback.
  - It sorts tracks, handles the one-track case, searches valid renderable sequences, logs planned transitions, and renders the result.
  - The sequence search keeps Ollama's original recommendation separate from the applied override decision.

### Module Responsibilities

- `ingest.rs`: recursively discovers audio files, skips hidden and symlinked directories/files, extracts Lofty tags, and persists the library catalog. Supported extensions are `mp3`, `flac`, `ogg`, `wav`, `aac`, and `m4a`. The catalog is stored at `~/.rust-ollama-auto-dj/library.db`.
- `decode.rs`: decodes with Symphonia, supports mono/stereo rendering, and resamples to a target rate. The analysis pipeline uses a 22,050 Hz mono stream; rendering uses 44,100 Hz stereo.
- `analyze.rs`: performs incremental FFT-based feature extraction and estimates tempo, 3/4 or 4/4 meter, Camelot/key, energy, spectral bands, structure, and phrase-related events.
- `features.rs`: converts raw analysis plus track tags into stable DJ descriptors such as tempo, key, vocal density, energy, phrase sections, mixability, and harmonic candidates.
- `planner.rs`: compares track features, ranks candidates deterministically, and derives feasible outgoing/incoming phrase windows. It does not call Ollama or decode audio.
- `classifier.rs`: sends compact `ClassifierFeaturePacket` data to Ollama and validates the returned transition decision. `TransitionType` supports long blend, bass swap, and echo-out decisions. `ClassificationResult` retains the classifier's optional blend, bass-swap, and effect controls so an override can reuse them; `TransitionDecision::with_override` applies neutral defaults when a reused value is unavailable.
- `transition_engine.rs`: turns a classifier decision and feature packets into a typed `MixRecipe` with fade curves, EQ automation, loops, echo/filter/effect automation, cues, and bar durations.
- `renderer.rs`: validates and executes the ordered mix recipes. It decodes sources, tempo-matches tracks, performs WSOLA/linear retiming where required, applies fades/EQ/effects, and writes the output.
- `export.rs`: centralizes `.wav` path resolution and guarded, non-destructive output writes.
- `gui.rs`: provides GPUI folder selection and filename controls, allows auto/Long Blend/Bass Swap/Echo Out selection, runs the pipeline in a worker thread, and polls progress and per-edge classifier results for the UI.

## Key External State and Configuration

- Ollama endpoint: `OLLAMA_HOST`, default `http://localhost:11434`. Bare hosts are normalized to HTTP.
- Ollama model: `OLLAMA_MODEL`, default `tev1`.
- Ollama request timeout: 90 seconds. It is not currently configurable through an environment variable.
- SQLite catalog: `~/.rust-ollama-auto-dj/library.db`, created and updated from successful folder scans.
- Output: default CLI output is `mix.wav`; GUI filenames are defaulted to `mix.wav`. Existing output files are not overwritten by default.
- Audio rendering: output is 44,100 Hz, stereo, 16-bit PCM WAV.

Use environment values only for runtime integration; do not add credentials or secrets to source files.

## Build and Run

Run commands from the repository root.

```bash
cargo build
cargo test
cargo fmt -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo run -- [--transition-type auto|long_blend|bass_swap|echo_out] <music_folder> [output.wav]
cargo run -- --transition-type=bass_swap <music_folder> [output.wav]
cargo run -- --gui
cargo run --no-default-features -- [--transition-type auto|long_blend|bass_swap|echo_out] <music_folder> [output.wav]
```

The GUI feature is default. To verify CLI builds without GPUI dependencies, use `--no-default-features`.

## Test Conventions

- Tests are colocated with implementation in module source files.
- Use unit tests for pure parsing, feature calculations, validation, and file behavior.
- Use temporary directories/files for filesystem tests and clean them up.
- Use embedded SQLite in-memory databases for ingest persistence tests.
- Keep tests deterministic and avoid depending on a live Ollama server or real external music files.
- Run the smallest relevant test first when changing a module:

```bash
cargo test ingest::
cargo test pipeline::
cargo test classifier::
cargo test renderer::
```

The baseline suite currently passes 94 library/binary tests plus 3 GUI tests.

## Change Guidance

### Follow the Data Boundary

- Add source discovery or metadata changes in `ingest.rs`.
- Add decoding or resampling behavior in `decode.rs`.
- Add raw musical measurements in `analyze.rs`, then derive DJ-facing concepts in `features.rs`.
- Add candidate ranking or cue logic in `planner.rs`.
- Keep Ollama integration and response validation in `classifier.rs`.
- Add deterministic mix automation in `transition_engine.rs`; keep audio sample manipulation in `renderer.rs`.
- Keep CLI orchestration in `pipeline.rs` and executable setup in `main.rs`.
- Keep Ollama recommendation data and applied override decisions distinguishable in `pipeline.rs`.
- Keep GPUI view state, mix-type selection, and worker-result polling in `gui.rs`.

### Preserve Interfaces

- `src/lib.rs` is the public module map. Add new modules there when they must be usable outside the binary crate.
- Preserve progress callback behavior and typed error variants unless the task explicitly changes public behavior.
- Public `TrackMeta`, `TrackAnalysis`, `TrackFeatures`, `MixRecipe`, `PipelineOptions`, `PlannedTransition`, `ClassificationResult`, and `RenderSummary` structures are cross-module contracts; update downstream validation and tests when fields change.
- Overrides are presentation and recipe decisions, not sequence-search decisions. Preserve the original Ollama decision in `PlannedEdge.classifier_decision` and `PlannedTransition.classifier_type`.
- Preserve no-overwrite output behavior unless an explicit `RenderOptions.overwrite` or CLI behavior change is requested.

### Validation Workflow

1. Start with `src/lib.rs` and `src/pipeline.rs` to locate the relevant stage.
2. Trace the exact public types and functions involved rather than searching only by terminology.
3. Make the smallest module-local change that preserves the pipeline contract.
4. Add or update focused tests in the same source module.
5. Run formatting and the relevant test module.
6. Run `cargo test` and the feature-appropriate build for broader changes.
7. Do not modify or delete `target/` as source work; it is generated build output.
