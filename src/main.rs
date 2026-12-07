use rust_ollama_auto_dj::{analyze, decode, features, ingest};

fn main() {
    let music_dir = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("Usage: rust-ollama-auto-dj <music_folder>");
        std::process::exit(1);
    });

    match ingest::ingest_folder(std::path::Path::new(&music_dir)) {
        Ok(tracks) => {
            println!("Ingested {} tracks:", tracks.len());
            for t in &tracks {
                println!(
                    "  {} — {} / {}",
                    t.title.as_deref().unwrap_or("(untitled)"),
                    t.artist.as_deref().unwrap_or("(unknown)"),
                    t.album.as_deref().unwrap_or("(no album)"),
                );
            }

            if let Some(first) = tracks.first() {
                println!("\nDecoding first track: {}", first.file_path);
                let mut analyzer = match analyze::TrackAnalyzer::new(decode::TARGET_SAMPLE_RATE) {
                    Ok(analyzer) => analyzer,
                    Err(error) => {
                        eprintln!("  Analyzer setup failed: {error}");
                        return;
                    }
                };
                match decode::decode_file(std::path::Path::new(&first.file_path), |samples| {
                    analyzer.push_samples(samples);
                }) {
                    Ok(audio) => {
                        println!(
                            "  Decoded: {:.2}s, {} samples ({} -> {} Hz, {} -> 1 ch)",
                            audio.duration_secs,
                            audio.sample_count,
                            audio.original_sample_rate,
                            audio.sample_rate,
                            audio.original_channels,
                        );
                        match analyzer.finish(&audio) {
                            Ok(analysis) => {
                                print_analysis_summary(&analysis);
                                let descriptors = features::extract_features(&analysis, Some(first));
                                println!("  Descriptors:\n{}", indent_block(&descriptors.to_classification_summary(), "    "));
                            }
                            Err(error) => eprintln!("  Analysis failed: {error}"),
                        }
                    }
                    Err(e) => eprintln!("  Decode failed: {e}"),
                }
            }
        }
        Err(e) => {
            eprintln!("Ingest failed: {e}");
            std::process::exit(1);
        }
    }
}

fn print_analysis_summary(analysis: &analyze::TrackAnalysis) {
    let bpm = analysis
        .bpm
        .map(|estimate| {
            format!(
                "{:.1} BPM ({:.0}%)",
                estimate.bpm,
                estimate.confidence * 100.0
            )
        })
        .unwrap_or_else(|| "unknown BPM".to_owned());
    let key = analysis
        .key
        .as_ref()
        .map(|estimate| format!("{} / {}", estimate.name, estimate.camelot))
        .unwrap_or_else(|| "unknown key".to_owned());
    let meter = analysis
        .meter
        .map(|estimate| estimate.meter.name())
        .unwrap_or("unknown meter");
    println!(
        "  Analysis: {bpm}; {key}; {meter}; {} beats / {} downbeats",
        analysis.beats.len(),
        analysis.downbeats.len(),
    );
    println!(
        "  Structure: intro={}, outro={}, {} breakdown(s), {} drop(s)",
        analysis.intro.is_some(),
        analysis.outro.is_some(),
        analysis.breakdowns.len(),
        analysis.drops.len(),
    );
}

fn indent_block(text: &str, prefix: &str) -> String {
    text.lines()
        .map(|line| format!("{prefix}{line}"))
        .collect::<Vec<_>>()
        .join("\n")
}
