use std::path::{Path, PathBuf};

use lofty::file::{AudioFile, TaggedFileExt};
use lofty::tag::{Accessor, ItemKey};
use rusqlite::{Connection, Statement};

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

/// Represents a single track's metadata extracted from an audio file.
#[derive(Debug, Clone)]
pub struct TrackMeta {
    pub file_path: String,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub genre: Option<String>,
    pub track_number: Option<u32>,
    pub year: Option<u32>,
    pub duration_secs: Option<f64>,
    pub bpm: Option<f64>,
    pub key: Option<String>,
    pub comment: Option<String>,
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum IngestError {
    Io(std::io::Error),
    Db(rusqlite::Error),
}

impl From<std::io::Error> for IngestError {
    fn from(e: std::io::Error) -> Self {
        IngestError::Io(e)
    }
}

impl From<rusqlite::Error> for IngestError {
    fn from(e: rusqlite::Error) -> Self {
        IngestError::Db(e)
    }
}

impl std::fmt::Display for IngestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IngestError::Io(e) => write!(f, "IO error: {e}"),
            IngestError::Db(e) => write!(f, "Database error: {e}"),
        }
    }
}

impl std::error::Error for IngestError {}

// ---------------------------------------------------------------------------
// Progress reporting
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestLevel {
    Info,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestEvent {
    pub level: IngestLevel,
    pub message: String,
}

impl IngestEvent {
    fn info(message: impl Into<String>) -> Self {
        Self {
            level: IngestLevel::Info,
            message: message.into(),
        }
    }

    fn warning(message: impl Into<String>) -> Self {
        Self {
            level: IngestLevel::Warning,
            message: message.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Audio file discovery
// ---------------------------------------------------------------------------

const AUDIO_EXTENSIONS: &[&str] = &["mp3", "flac", "ogg", "wav", "aac", "m4a"];

/// Recursively discover audio files under `dir`, skipping hidden directories.
fn discover_audio_files(
    dir: &Path,
    report: &mut dyn FnMut(IngestEvent),
) -> Result<Vec<PathBuf>, IngestError> {
    let metadata = std::fs::metadata(dir)?;
    if !metadata.is_dir() {
        return Err(IngestError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} is not a directory", dir.display()),
        )));
    }

    let mut results = Vec::new();
    walk_dir(dir, &mut results, true, report)?;
    Ok(results)
}

fn walk_dir(
    dir: &Path,
    results: &mut Vec<PathBuf>,
    is_root: bool,
    report: &mut dyn FnMut(IngestEvent),
) -> Result<(), IngestError> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            if is_root {
                return Err(IngestError::Io(e));
            }
            report(IngestEvent::warning(format!(
                "cannot read {}: {e}",
                dir.display()
            )));
            return Ok(());
        }
    };

    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => {
                report(IngestEvent::warning(format!(
                    "cannot read an entry in {}: {e}",
                    dir.display()
                )));
                continue;
            }
        };

        let path = entry.path();
        let file_type = match entry.file_type() {
            Ok(file_type) => file_type,
            Err(e) => {
                report(IngestEvent::warning(format!(
                    "cannot inspect {}: {e}",
                    path.display()
                )));
                continue;
            }
        };

        // `DirEntry::file_type` does not follow symlinks. Ignore them before
        // considering recursion so a scan never escapes its selected tree.
        if file_type.is_symlink() {
            continue;
        }

        if file_type.is_dir() {
            // Skip hidden directories
            if !entry.file_name().to_string_lossy().starts_with('.') {
                walk_dir(&path, results, false, report)?;
            }
        } else if file_type.is_file() && is_audio_file(&path) {
            results.push(path);
        }
    }

    Ok(())
}

fn is_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| AUDIO_EXTENSIONS.contains(&e.to_lowercase().as_str()))
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Metadata extraction
// ---------------------------------------------------------------------------

const MIN_BPM: f64 = 20.0;
const MAX_BPM: f64 = 400.0;

/// Parse a BPM tag, accepting only finite values in the supported DJ range.
fn parse_bpm(value: &str) -> Option<f64> {
    let bpm = value.trim().parse::<f64>().ok()?;
    (bpm.is_finite() && (MIN_BPM..=MAX_BPM).contains(&bpm)).then_some(bpm)
}

/// Extract metadata from a single audio file using lofty.
/// Returns `None` if the file cannot be read or parsed, reporting warnings through `report`.
fn extract_metadata(path: &Path, report: &mut dyn FnMut(IngestEvent)) -> Option<TrackMeta> {
    let canonical = match std::fs::canonicalize(path) {
        Ok(p) => p,
        Err(e) => {
            report(IngestEvent::warning(format!(
                "cannot canonicalize {}: {e}",
                path.display()
            )));
            return None;
        }
    };

    let tagged_file = match lofty::probe::Probe::open(&canonical)
        .and_then(|probe| probe.guess_file_type()?.read())
    {
        Ok(f) => f,
        Err(e) => {
            report(IngestEvent::warning(format!(
                "cannot read tags from {}: {e}",
                canonical.display()
            )));
            return None;
        }
    };

    let props = tagged_file.properties();
    let tag = tagged_file
        .primary_tag()
        .or_else(|| tagged_file.first_tag());

    let (title, artist, album, genre, track_number, year, bpm, key, comment) = if let Some(t) = tag
    {
        let bpm = match t.get_string(ItemKey::Bpm) {
            Some(value) => match parse_bpm(value) {
                Some(bpm) => Some(bpm),
                None => {
                    report(IngestEvent::warning(format!(
                        "ignoring invalid BPM tag {:?} in {}",
                        value,
                        canonical.display()
                    )));
                    None
                }
            },
            None => None,
        };

        (
            t.title().map(|s| s.to_string()),
            t.artist().map(|s| s.to_string()),
            t.album().map(|s| s.to_string()),
            t.genre().map(|s| s.to_string()),
            t.track(),
            t.get_string(ItemKey::Year)
                .and_then(|s| s.parse::<u32>().ok()),
            bpm,
            t.get_string(ItemKey::InitialKey).map(|s| s.to_string()),
            t.comment().map(|s| s.to_string()),
        )
    } else {
        (None, None, None, None, None, None, None, None, None)
    };

    Some(TrackMeta {
        file_path: canonical.to_string_lossy().into_owned(),
        title,
        artist,
        album,
        genre,
        track_number,
        year,
        duration_secs: Some(props.duration().as_secs_f64()),
        bpm,
        key,
        comment,
    })
}

// ---------------------------------------------------------------------------
// Database
// ---------------------------------------------------------------------------

/// Database path: ~/.rust-ollama-auto-dj/library.db
fn db_path() -> Result<PathBuf, IngestError> {
    let home = std::env::var("HOME").map_err(|_| {
        IngestError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "HOME environment variable not set",
        ))
    })?;
    let dir = PathBuf::from(home).join(".rust-ollama-auto-dj");
    std::fs::create_dir_all(&dir)?;
    Ok(dir.join("library.db"))
}

/// Create the tracks table if it doesn't exist.
fn init_db(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS tracks (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path     TEXT    NOT NULL UNIQUE,
            title         TEXT,
            artist        TEXT,
            album         TEXT,
            genre         TEXT,
            track_number  INTEGER,
            year          INTEGER,
            duration_secs REAL,
            bpm           REAL,
            key           TEXT,
            comment       TEXT,
            updated_at    TEXT NOT NULL DEFAULT (datetime('now'))
        );",
    )
}

/// Conflict-update upsert for a track record keyed on file_path.
const UPSERT_TRACK_SQL: &str = "INSERT INTO tracks
            (file_path, title, artist, album, genre, track_number,
             year, duration_secs, bpm, key, comment, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, datetime('now'))
         ON CONFLICT(file_path) DO UPDATE SET
            title = excluded.title,
            artist = excluded.artist,
            album = excluded.album,
            genre = excluded.genre,
            track_number = excluded.track_number,
            year = excluded.year,
            duration_secs = excluded.duration_secs,
            bpm = excluded.bpm,
            key = excluded.key,
            comment = excluded.comment,
            updated_at = excluded.updated_at";

/// Insert a track or update its metadata without replacing its row.
fn upsert_track(statement: &mut Statement<'_>, track: &TrackMeta) -> rusqlite::Result<()> {
    statement.execute(rusqlite::params![
        &track.file_path,
        &track.title,
        &track.artist,
        &track.album,
        &track.genre,
        track.track_number,
        track.year,
        track.duration_secs,
        track.bpm,
        &track.key,
        &track.comment,
    ])?;
    Ok(())
}

/// Persist one scan's successfully extracted tracks atomically.
fn persist_tracks(conn: &mut Connection, tracks: &[TrackMeta]) -> rusqlite::Result<()> {
    let transaction = conn.transaction()?;
    {
        let mut statement = transaction.prepare(UPSERT_TRACK_SQL)?;
        for track in tracks {
            upsert_track(&mut statement, track)?;
        }
    }
    transaction.commit()
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Scan `music_dir` for audio files, extract metadata, and persist to SQLite.
/// Returns the full list of successfully ingested tracks.
pub fn ingest_folder(music_dir: &Path) -> Result<Vec<TrackMeta>, IngestError> {
    ingest_folder_with_reporter(music_dir, &mut |event| match event.level {
        IngestLevel::Info => println!("{}", event.message),
        IngestLevel::Warning => eprintln!("Warning: {}", event.message),
    })
}

pub fn ingest_folder_with_reporter(
    music_dir: &Path,
    report: &mut dyn FnMut(IngestEvent),
) -> Result<Vec<TrackMeta>, IngestError> {
    let files = discover_audio_files(music_dir, report)?;
    report(IngestEvent::info(format!(
        "Discovered {} audio files in {}",
        files.len(),
        music_dir.display()
    )));

    let tracks: Vec<_> = files
        .iter()
        .filter_map(|file| extract_metadata(file, report))
        .collect();

    let db = db_path()?;
    let mut conn = Connection::open(&db)?;
    init_db(&conn)?;
    persist_tracks(&mut conn, &tracks)?;

    Ok(tracks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temporary_directory(name: &str) -> PathBuf {
        let counter = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rust-ollama-auto-dj-{name}-{}-{counter}",
            std::process::id()
        ));
        std::fs::create_dir(&path).unwrap();
        path
    }

    fn track(file_path: &str, title: &str, bpm: f64) -> TrackMeta {
        TrackMeta {
            file_path: file_path.to_owned(),
            title: Some(title.to_owned()),
            artist: None,
            album: None,
            genre: None,
            track_number: None,
            year: None,
            duration_secs: None,
            bpm: Some(bpm),
            key: None,
            comment: None,
        }
    }

    #[test]
    fn bpm_parser_accepts_fractional_and_boundary_values() {
        assert_eq!(parse_bpm(" 128.5 "), Some(128.5));
        assert_eq!(parse_bpm("20"), Some(20.0));
        assert_eq!(parse_bpm("400.0"), Some(400.0));
    }

    #[test]
    fn bpm_parser_rejects_invalid_values() {
        for value in ["", "beats", "NaN", "inf", "-inf", "19.99", "400.01"] {
            assert_eq!(parse_bpm(value), None, "{value:?} should be rejected");
        }
    }

    #[test]
    fn discovery_rejects_non_directory_root() {
        let directory = temporary_directory("non-directory-root");
        let file = directory.join("track.mp3");
        std::fs::write(&file, []).unwrap();

        let error = discover_audio_files(&file, &mut |_| {}).unwrap_err();
        assert!(
            matches!(error, IngestError::Io(error) if error.kind() == std::io::ErrorKind::InvalidInput)
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn discovery_skips_symlinked_files_and_directories() {
        use std::os::unix::fs::symlink;

        let directory = temporary_directory("symlink-discovery");
        let outside = temporary_directory("symlink-target");
        let regular_file = directory.join("regular.mp3");
        let outside_file = outside.join("outside.mp3");
        let linked_file = directory.join("linked.mp3");
        let linked_directory = directory.join("linked-directory");

        std::fs::write(&regular_file, []).unwrap();
        std::fs::write(&outside_file, []).unwrap();
        symlink(&outside_file, &linked_file).unwrap();
        symlink(&outside, &linked_directory).unwrap();

        let files = discover_audio_files(&directory, &mut |_| {}).unwrap();
        assert_eq!(files, vec![regular_file]);

        std::fs::remove_dir_all(directory).unwrap();
        std::fs::remove_dir_all(outside).unwrap();
    }

    #[test]
    fn upsert_updates_metadata_without_changing_id() {
        let mut connection = Connection::open_in_memory().unwrap();
        init_db(&connection).unwrap();

        persist_tracks(
            &mut connection,
            &[track("/music/track.mp3", "Original", 120.5)],
        )
        .unwrap();
        let original_id: i64 = connection
            .query_row(
                "SELECT id FROM tracks WHERE file_path = ?1",
                ["/music/track.mp3"],
                |row| row.get(0),
            )
            .unwrap();

        persist_tracks(
            &mut connection,
            &[track("/music/track.mp3", "Updated", 121.25)],
        )
        .unwrap();
        let (updated_id, title, bpm): (i64, String, f64) = connection
            .query_row(
                "SELECT id, title, bpm FROM tracks WHERE file_path = ?1",
                ["/music/track.mp3"],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();

        assert_eq!(updated_id, original_id);
        assert_eq!(title, "Updated");
        assert_eq!(bpm, 121.25);
    }

    #[test]
    fn persisting_a_scan_writes_all_tracks() {
        let mut connection = Connection::open_in_memory().unwrap();
        init_db(&connection).unwrap();
        let tracks = vec![
            track("/music/one.mp3", "One", 120.0),
            track("/music/two.mp3", "Two", 128.5),
        ];

        persist_tracks(&mut connection, &tracks).unwrap();
        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM tracks", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 2);
    }

    #[test]
    fn failed_scan_persistence_rolls_back_every_track() {
        let mut connection = Connection::open_in_memory().unwrap();
        init_db(&connection).unwrap();
        connection
            .execute_batch(
                "CREATE TRIGGER reject_bad_track
                 BEFORE INSERT ON tracks
                 WHEN NEW.title = 'Rejected'
                 BEGIN
                    SELECT RAISE(ABORT, 'test rejection');
                 END;",
            )
            .unwrap();

        let tracks = vec![
            track("/music/one.mp3", "One", 120.0),
            track("/music/two.mp3", "Rejected", 128.5),
        ];
        assert!(persist_tracks(&mut connection, &tracks).is_err());

        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM tracks", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }
}
