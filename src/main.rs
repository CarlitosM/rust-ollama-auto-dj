use std::ffi::OsString;

use rust_ollama_auto_dj::pipeline::{self, PipelineEvent, ProgressLevel};

#[cfg(feature = "gui")]
mod gui;

fn main() {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|argument| argument == "--gui") {
        if args.len() != 1 {
            eprintln!("Usage: rust-ollama-auto-dj --gui");
            std::process::exit(2);
        }

        #[cfg(feature = "gui")]
        {
            gui::run();
            return;
        }

        #[cfg(not(feature = "gui"))]
        {
            eprintln!("GUI support is not enabled. Rebuild with `--features gui`.");
            std::process::exit(2);
        }
    }

    let options = match pipeline::parse_cli_args(args.into_iter()) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("Failed to initialize async runtime: {error}");
            std::process::exit(1);
        }
    };

    let mut report = |event: PipelineEvent| match event.level {
        ProgressLevel::Info => println!("{}", event.message),
        ProgressLevel::Warning => eprintln!("Warning: {}", event.message),
    };
    if let Err(error) = runtime.block_on(pipeline::run_pipeline(options, &mut report)) {
        eprintln!("Mix pipeline failed: {error}");
        std::process::exit(1);
    }
}
