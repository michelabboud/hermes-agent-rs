//! Safe publication of synthesized speech artifacts (plan 07 S11c).
//!
//! Reconstruction note: the Python references this task names
//! (`tools/tts_tool.py::_resolve_output_base` / `_media_tag` /
//! `_synthesize_chunks`, `speech/synthesis/delivery.py::
//! _build_audio_delivery_files`, `utils/path_safety.py::
//! has_unsafe_path_chars` / `has_traversal_component`) are not present
//! in this repository, so the behaviour is ported from the upstream
//! Python sources and narrowed per the plan: writes are confined to
//! the caller-supplied profile audio root (flat basename or absolute
//! path directly under the canonical root, ASCII basename charset, no
//! device names), publication never clobbers an existing file, and a
//! failed multi-part publish rolls back only its own new files. The
//! upstream control-character and media-directive error strings are
//! preserved verbatim; path escapes use one generic error (no path
//! echo, which could itself forge a `MEDIA:` tag). The published
//! extension is the sniffed container extension, never a suffix.

use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use hermes_media::media_files::generated_path;
use hermes_media::tts_delivery::{AudioContainer, StagedAudio, sniff_audio};

/// Upstream Python control-character error (`tts_tool._resolve_output_base`).
const CONTROL_ERROR: &str =
    "output_path contains control characters or line separators; use a plain filesystem path";
/// Upstream Python media-directive error (`tts_tool._resolve_output_base`).
const MEDIA_ERROR: &str = "output_path must not contain a media directive (MEDIA:<path>)";
/// Generic path-escape error (plan: never echo the requested path).
const ESCAPE_ERROR: &str = "speech output path escapes the profile audio cache";
/// Bytes read from the head of a staged file to re-verify its container.
const HEAD_BYTES: u64 = 128 * 1024;

/// Files published for one speech invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechArtifacts {
    /// Absolute artifact paths, in chunk order.
    pub files: Vec<PathBuf>,
    /// True only when every file was verified Ogg Opus voice audio.
    pub voice_compatible: bool,
}

/// Resolve the output base path under the profile audio `root`.
///
/// `root` is the active profile `cache/audio` directory. With no
/// requested path (or a blank one) the result is a generated
/// `tts_….<ext>` name under `root`. An explicit request must be a flat
/// basename or an absolute path directly under the canonical root,
/// with an ASCII letters/digits/dot/underscore/hyphen/space basename,
/// no control characters or line separators, no media directive, no
/// `..` component and no device name. Nothing is created or opened:
/// this only resolves and validates the path, before any provider I/O.
pub fn speech_output_base(
    root: &Path,
    requested: Option<&str>,
    preferred_ext: &str,
) -> Result<PathBuf, String> {
    refuse_symlinked_artifact_roots(root)?;
    let Some(requested) = requested else {
        return default_output_base(root, preferred_ext);
    };
    // Upstream order: control characters, then media directive, then
    // traversal/shape checks (their errors must never echo the path).
    if has_unsafe_path_chars(requested) {
        return Err(CONTROL_ERROR.to_string());
    }
    if requested.trim().is_empty() {
        return default_output_base(root, preferred_ext);
    }
    if contains_media_directive(requested) {
        return Err(MEDIA_ERROR.to_string());
    }
    let candidate = Path::new(requested);
    if candidate.is_absolute() {
        let name = candidate
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| ESCAPE_ERROR.to_string())?;
        validate_basename(name)?;
        let parent = candidate.parent().ok_or_else(|| ESCAPE_ERROR.to_string())?;
        if let Ok(meta) = fs::symlink_metadata(parent)
            && meta.file_type().is_symlink()
        {
            return Err(format!(
                "speech output dir {} is a symlink; refusing to follow it",
                parent.display()
            ));
        }
        if canonicalize_prefix(parent) != canonicalize_prefix(root) {
            return Err(ESCAPE_ERROR.to_string());
        }
        Ok(candidate.to_path_buf())
    } else {
        validate_basename(requested)?;
        let name = if candidate.extension().is_none() {
            format!("{requested}.{}", normalize_extension(preferred_ext)?)
        } else {
            requested.to_string()
        };
        Ok(root.join(name))
    }
}

/// Generated default output base (`tts_….<ext>`) under `root`.
fn default_output_base(root: &Path, preferred_ext: &str) -> Result<PathBuf, String> {
    let ext = normalize_extension(preferred_ext)?;
    generated_path(root, "tts", &ext).map_err(|e| e.to_string())
}

/// Normalize a preferred extension (optional leading dot stripped;
/// ASCII alphanumerics and underscore only, mirroring
/// `media_files::generated_path` tokens).
fn normalize_extension(ext: &str) -> Result<String, String> {
    let ext = ext.trim().trim_start_matches('.');
    let valid = !ext.is_empty()
        && ext.len() <= 64
        && ext.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if valid {
        Ok(ext.to_string())
    } else {
        Err(format!("invalid speech audio extension: {ext:?}"))
    }
}

/// Publish staged chunks under `base` without ever clobbering.
///
/// The artifact root (the parent of `base`) is validated and created
/// before a private staging `TempDir` is made inside it. Each chunk
/// is re-verified by magic bytes; the published extension is the
/// verified container extension. One chunk publishes as
/// `<stem>.<ext>`; several publish as `<stem>.part01.<ext>`, etc.
/// Copies land same-filesystem via `persist_noclobber`, so a final
/// symlink or existing file is never followed or overwritten. On any
/// failure only this invocation's newly published files are removed.
/// `voice_compatible` is true only when every chunk was staged as
/// voice and re-verifies as Ogg Opus.
pub fn publish_speech_audio(
    base: &Path,
    chunks: Vec<StagedAudio>,
) -> Result<SpeechArtifacts, String> {
    if chunks.is_empty() {
        return Err("no speech audio chunks to publish".to_string());
    }
    let base_name = base
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| ESCAPE_ERROR.to_string())?;
    validate_basename(base_name)?;
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ESCAPE_ERROR.to_string())?
        .to_string();
    let root = base
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let canon_root = ensure_artifact_root(&root)?;

    struct Prepared {
        source: PathBuf,
        destination: PathBuf,
        container: AudioContainer,
        voice: bool,
    }
    let multipart = chunks.len() > 1;
    let mut prepared: Vec<Prepared> = Vec::with_capacity(chunks.len());
    for (index, chunk) in chunks.iter().enumerate() {
        let meta = fs::symlink_metadata(&chunk.path)
            .map_err(|e| format!("speech chunk {} unavailable: {}", index + 1, e.kind()))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(format!("speech chunk {} is not a regular file", index + 1));
        }
        let container = sniff_audio(&read_head(&chunk.path)?);
        let Some(ext) = container.extension() else {
            return Err(format!(
                "speech chunk {} is not recognised audio",
                index + 1
            ));
        };
        let name = if multipart {
            format!("{stem}.part{:02}.{ext}", index + 1)
        } else {
            format!("{stem}.{ext}")
        };
        prepared.push(Prepared {
            source: chunk.path.clone(),
            destination: canon_root.join(name),
            container,
            voice: chunk.voice && container.is_voice_opus(),
        });
    }
    // Refuse any occupied destination before publishing anything.
    for item in &prepared {
        match fs::symlink_metadata(&item.destination) {
            Ok(_) => {
                return Err(format!(
                    "speech artifact already exists: {}",
                    item.destination.display()
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "inspect speech artifact {}: {}",
                    item.destination.display(),
                    e.kind()
                ));
            }
        }
    }

    let staging = private_tempdir_in(&canon_root)?;
    let mut published: Vec<PathBuf> = Vec::with_capacity(prepared.len());
    for item in &prepared {
        let step = (|| -> Result<(), String> {
            let mut temp = tempfile::NamedTempFile::new_in(staging.path())
                .map_err(|e| format!("create speech staging file: {}", e.kind()))?;
            let mut input = fs::File::open(&item.source).map_err(|e| {
                format!(
                    "open speech chunk {}: {}",
                    display_name(&item.source),
                    e.kind()
                )
            })?;
            std::io::copy(&mut input, &mut temp).map_err(|e| {
                format!(
                    "copy speech chunk {}: {}",
                    display_name(&item.source),
                    e.kind()
                )
            })?;
            temp.as_file_mut().sync_all().map_err(|e| {
                format!(
                    "sync speech artifact {}: {}",
                    item.destination.display(),
                    e.kind()
                )
            })?;
            let staged = temp.into_temp_path();
            match staged.persist_noclobber(&item.destination) {
                Ok(()) => Ok(()),
                Err(failure) => {
                    let kind = failure.error.kind();
                    if kind == std::io::ErrorKind::AlreadyExists {
                        Err(format!(
                            "speech artifact already exists: {}",
                            item.destination.display()
                        ))
                    } else {
                        Err(format!(
                            "could not publish speech artifact {}: {}",
                            item.destination.display(),
                            failure.error
                        ))
                    }
                }
            }
        })();
        if let Err(message) = step {
            return Err(with_rollback(&published, message));
        }
        published.push(item.destination.clone());
        if let Err(message) = verify_published(&item.destination, item.container) {
            return Err(with_rollback(&published, message));
        }
    }
    let voice_compatible = prepared.iter().all(|item| item.voice);
    Ok(SpeechArtifacts {
        files: published,
        voice_compatible,
    })
}

/// `MEDIA:<path>` lines for `artifacts`, voice-prefixed when verified.
///
/// Mirrors upstream `_media_tag`: one `MEDIA:<absolute path>` line per
/// file joined by newlines, prefixed with `[[audio_as_voice]]` only
/// for verified voice artifacts. JSON serialization stays with the
/// caller (S12); nothing here parses tool results.
pub fn artifact_media_tag(artifacts: &SpeechArtifacts) -> String {
    let media_tag = artifacts
        .files
        .iter()
        .map(|path| format!("MEDIA:{}", path.display()))
        .collect::<Vec<_>>()
        .join("\n");
    if artifacts.voice_compatible {
        format!("[[audio_as_voice]]\n{media_tag}")
    } else {
        media_tag
    }
}

/// True when `value` contains C0 controls, DEL, NEL or Unicode line
/// or paragraph separators (upstream `has_unsafe_path_chars`).
fn has_unsafe_path_chars(value: &str) -> bool {
    value.chars().any(|c| {
        matches!(
            c,
            '\u{0}'..='\u{1f}' | '\u{7f}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    })
}

/// True when `value` contains a media directive with the collector's
/// grammar (upstream `_MEDIA_DIRECTIVE_RE`): `media:` plus optional
/// whitespace and quote-ish characters, then a quoted payload, a
/// drive-absolute path, or an absolute/~ path.
fn contains_media_directive(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() < 6 {
        return false;
    }
    for start in 0..=bytes.len() - 6 {
        if !bytes[start..start + 6].eq_ignore_ascii_case(b"media:") {
            continue;
        }
        let mut i = start + 6;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            i += 1;
        }
        while i < bytes.len() && matches!(bytes[i], b'`' | b'\'' | b'"' | b'*' | b'_') {
            i += 1;
        }
        if i >= bytes.len() {
            continue;
        }
        let b = bytes[i];
        if b == b'\'' || b == b'"' || b == b'/' {
            return true;
        }
        if b.is_ascii_alphabetic()
            && bytes.get(i + 1) == Some(&b':')
            && matches!(bytes.get(i + 2), Some(b'/') | Some(b'\\'))
        {
            return true;
        }
        if b == b'~' && bytes.get(i + 1) == Some(&b'/') {
            return true;
        }
    }
    false
}

/// Validate one flat basename: single normal component, ASCII
/// letters/digits/dot/underscore/hyphen/space only, no `..`
/// component, no trailing dot or space, no device name. Control
/// characters and media directives keep their specific errors.
fn validate_basename(name: &str) -> Result<(), String> {
    if has_unsafe_path_chars(name) {
        return Err(CONTROL_ERROR.to_string());
    }
    if contains_media_directive(name) {
        return Err(MEDIA_ERROR.to_string());
    }
    let mut components = Path::new(name).components();
    let single =
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none();
    if !single || name.contains('\\') {
        return Err(ESCAPE_ERROR.to_string());
    }
    if name == ".." || name.ends_with('.') || name.ends_with(' ') {
        return Err(ESCAPE_ERROR.to_string());
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b' '))
    {
        return Err(ESCAPE_ERROR.to_string());
    }
    let stem = name.split('.').next().unwrap_or(name);
    if is_device_stem(&stem.to_ascii_uppercase()) {
        return Err(ESCAPE_ERROR.to_string());
    }
    Ok(())
}

/// Windows device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`,
/// `LPT1`–`LPT9`), matched case-insensitively on the part before the
/// first dot.
fn is_device_stem(upper_stem: &str) -> bool {
    if matches!(upper_stem, "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    let bytes = upper_stem.as_bytes();
    bytes.len() == 4
        && (upper_stem.starts_with("COM") || upper_stem.starts_with("LPT"))
        && matches!(bytes.get(3), Some(b) if b.is_ascii_digit() && *b != b'0')
}

/// Canonical form of `path`, resolving its nearest existing ancestor
/// and appending the non-existing remainder lexically. Creates
/// nothing.
fn canonicalize_prefix(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(path),
            Err(_) => return path.to_path_buf(),
        }
    };
    let mut ancestor = absolute.clone();
    let mut remainder: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match ancestor.canonicalize() {
            Ok(mut resolved) => {
                for name in remainder.iter().rev() {
                    resolved.push(name);
                }
                return resolved;
            }
            Err(_) => match ancestor.file_name().map(|n| n.to_os_string()) {
                Some(name) => {
                    remainder.push(name);
                    if !ancestor.pop() {
                        return absolute;
                    }
                }
                None => return absolute,
            },
        }
    }
}

/// Refuse a symlinked artifact root or its `cache` parent (the final
/// component of each, when it exists).
fn refuse_symlinked_artifact_roots(root: &Path) -> Result<(), String> {
    for candidate in std::iter::once(root).chain(root.parent()) {
        match fs::symlink_metadata(candidate) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "speech audio dir {} is a symlink; refusing to follow it",
                    candidate.display()
                ));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "inspect speech audio dir {}: {}",
                    candidate.display(),
                    e.kind()
                ));
            }
        }
    }
    Ok(())
}

/// Validate/create the owned artifact root (owner-only on Unix) and
/// return its canonical form. Runs before any staging tempdir.
fn ensure_artifact_root(root: &Path) -> Result<PathBuf, String> {
    refuse_symlinked_artifact_roots(root)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(root)
            .map_err(|e| format!("create speech audio dir {}: {}", root.display(), e.kind()))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(root)
            .map_err(|e| format!("create speech audio dir {}: {}", root.display(), e.kind()))?;
    }
    refuse_symlinked_artifact_roots(root)?;
    let meta = fs::symlink_metadata(root)
        .map_err(|e| format!("inspect speech audio dir {}: {}", root.display(), e.kind()))?;
    if !meta.is_dir() {
        return Err(format!(
            "speech audio path {} is not a directory",
            root.display()
        ));
    }
    root.canonicalize().map_err(|e| {
        format!(
            "speech audio dir {} unavailable: {}",
            root.display(),
            e.kind()
        )
    })
}

/// Read up to `HEAD_BYTES` from the head of `path`.
fn read_head(path: &Path) -> Result<Vec<u8>, String> {
    let file = fs::File::open(path)
        .map_err(|e| format!("open speech audio {}: {}", display_name(path), e.kind()))?;
    let mut head = Vec::new();
    file.take(HEAD_BYTES)
        .read_to_end(&mut head)
        .map_err(|e| format!("read speech audio {}: {}", display_name(path), e.kind()))?;
    Ok(head)
}

/// Verify a just-published file is a regular non-symlink file whose
/// container still sniffs as `expected`.
fn verify_published(path: &Path, expected: AudioContainer) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        format!(
            "inspect published speech artifact {}: {}",
            path.display(),
            e.kind()
        )
    })?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "published speech artifact {} is not a regular file",
            path.display()
        ));
    }
    if sniff_audio(&read_head(path)?) != expected {
        return Err(format!(
            "published speech artifact {} failed container verification",
            path.display()
        ));
    }
    Ok(())
}

/// Remove exactly `published` (this invocation's files); returns a
/// note describing any removal failure.
fn rollback(published: &[PathBuf]) -> String {
    let mut notes = Vec::new();
    for path in published {
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => notes.push(format!(
                "could not remove {} ({})",
                path.display(),
                e.kind()
            )),
        }
    }
    notes.join("; ")
}

/// Roll back `published`, then return `message` (with any removal
/// failure appended, never swallowed).
fn with_rollback(published: &[PathBuf], message: String) -> String {
    let note = rollback(published);
    if note.is_empty() {
        message
    } else {
        format!("{message}; {note}")
    }
}

/// Owner-only staging directory inside the artifact root.
fn private_tempdir_in(parent: &Path) -> Result<tempfile::TempDir, String> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("speech-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    builder.tempdir_in(parent).map_err(|e| {
        format!(
            "create speech staging dir in {}: {}",
            parent.display(),
            e.kind()
        )
    })
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn mp3_bytes(label: &str) -> Vec<u8> {
        let mut bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00".to_vec();
        bytes.extend_from_slice(label.as_bytes());
        bytes.resize(64, 0);
        bytes
    }

    fn ogg_opus_bytes() -> Vec<u8> {
        let mut packet = b"OpusHead".to_vec();
        packet.push(1);
        packet.push(1);
        packet.extend_from_slice(&0u16.to_le_bytes());
        packet.extend_from_slice(&48_000u32.to_le_bytes());
        packet.extend_from_slice(&0i16.to_le_bytes());
        packet.push(0);
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS\x00\x02");
        page.extend_from_slice(&[0u8; 8]);
        page.extend_from_slice(&1u32.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.push(packet.len() as u8);
        page.push(packet.len() as u8);
        page.extend_from_slice(&packet);
        page
    }

    #[test]
    fn speech_paths_refuse_escape_and_directive() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("cache").join("audio");
        fs::create_dir_all(&root).unwrap();
        let outside = tempfile::tempdir().unwrap();

        // Permitted flat basename maps under the root.
        assert_eq!(
            speech_output_base(&root, Some("memo.mp3"), "mp3").unwrap(),
            root.join("memo.mp3")
        );
        // Default names a generated tts file under the root.
        let default = speech_output_base(&root, None, "ogg").unwrap();
        assert_eq!(default.parent(), Some(root.as_path()));
        let default_name = default.file_name().unwrap().to_string_lossy().into_owned();
        assert!(default_name.starts_with("tts_"), "{default_name}");
        assert!(default_name.ends_with(".ogg"), "{default_name}");

        // Traversal escapes are refused generically.
        assert!(speech_output_base(&root, Some("../escape.mp3"), "mp3").is_err());
        assert!(speech_output_base(&root, Some("sub/memo.mp3"), "mp3").is_err());
        let abs_escape = root
            .join("..")
            .join("..")
            .join("escape.mp3")
            .to_string_lossy()
            .into_owned();
        assert!(speech_output_base(&root, Some(&abs_escape), "mp3").is_err());

        // Newline in the filename: upstream control-character error.
        let err = speech_output_base(&root, Some("memo\n.mp3"), "mp3").unwrap_err();
        assert!(err.contains("control characters"), "{err}");

        // Quoted MEDIA: directive: upstream media-directive error.
        let err = speech_output_base(&root, Some("\"MEDIA:/tmp/evil.mp3\""), "mp3").unwrap_err();
        assert!(err.contains("media directive"), "{err}");

        // No file was opened or created by any refused call above.
        assert!(!outside.path().join("evil.mp3").exists());
        assert!(!root.join("escape.mp3").exists());
        assert!(fs::symlink_metadata(root.join("memo\n.mp3")).is_err());

        #[cfg(unix)]
        {
            // Absolute path through a symlink out of the root is refused.
            let link = root.join("link");
            std::os::unix::fs::symlink(outside.path(), &link).unwrap();
            let via_link = link.join("evil.mp3").to_string_lossy().into_owned();
            assert!(speech_output_base(&root, Some(&via_link), "mp3").is_err());
            assert!(!outside.path().join("evil.mp3").exists());

            // A symlinked artifact root itself is refused.
            let alias = tmp.path().join("audio-alias");
            std::os::unix::fs::symlink(&root, &alias).unwrap();
            assert!(speech_output_base(&alias, Some("memo.mp3"), "mp3").is_err());
        }
    }

    #[test]
    fn speech_publish_never_clobbers_or_leaves_partial_set() {
        let tmp = tempfile::tempdir().unwrap();
        let audio_dir = tmp.path().join("cache").join("audio");
        fs::create_dir_all(&audio_dir).unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let chunk1 = scratch.path().join("chunk1.mp3");
        let chunk2 = scratch.path().join("chunk2.mp3");
        fs::write(&chunk1, mp3_bytes("one")).unwrap();
        fs::write(&chunk2, mp3_bytes("two")).unwrap();

        let base = audio_dir.join("memo.mp3");
        let existing = audio_dir.join("memo.part02.mp3");
        fs::write(&existing, b"ORIGINAL").unwrap();

        let result = publish_speech_audio(
            &base,
            vec![
                StagedAudio {
                    path: chunk1,
                    voice: false,
                },
                StagedAudio {
                    path: chunk2,
                    voice: false,
                },
            ],
        );
        assert!(result.is_err(), "{result:?}");
        // The pre-existing part keeps its bytes and no first part remains.
        assert_eq!(fs::read(&existing).unwrap(), b"ORIGINAL");
        assert!(fs::symlink_metadata(audio_dir.join("memo.part01.mp3")).is_err());
        let leftovers: Vec<_> = fs::read_dir(&audio_dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(leftovers, vec!["memo.part02.mp3".to_string()]);
    }

    #[test]
    fn speech_publish_and_media_tag() {
        let tmp = tempfile::tempdir().unwrap();
        let audio_dir = tmp.path().join("cache").join("audio");
        let scratch = tempfile::tempdir().unwrap();
        let opus = scratch.path().join("voice.ogg");
        let mp3 = scratch.path().join("tone.mp3");
        fs::write(&opus, ogg_opus_bytes()).unwrap();
        fs::write(&mp3, mp3_bytes("tone")).unwrap();
        let canon_audio = tmp.path().canonicalize().unwrap().join("cache/audio");

        // Single verified-voice chunk: extension follows the real
        // container (base said .mp3, bytes are Ogg Opus -> .ogg).
        let base = audio_dir.join("memo.mp3");
        let artifacts = publish_speech_audio(
            &base,
            vec![StagedAudio {
                path: opus.clone(),
                voice: true,
            }],
        )
        .unwrap();
        assert_eq!(artifacts.files, vec![canon_audio.join("memo.ogg")]);
        assert!(artifacts.voice_compatible);
        assert_eq!(
            artifact_media_tag(&artifacts),
            format!(
                "[[audio_as_voice]]\nMEDIA:{}",
                canon_audio.join("memo.ogg").display()
            )
        );

        // Multipart with one non-voice part: voice flag drops and each
        // part keeps its verified extension.
        let base = audio_dir.join("note.mp3");
        let artifacts = publish_speech_audio(
            &base,
            vec![
                StagedAudio {
                    path: opus,
                    voice: true,
                },
                StagedAudio {
                    path: mp3,
                    voice: false,
                },
            ],
        )
        .unwrap();
        assert_eq!(
            artifacts.files,
            vec![
                canon_audio.join("note.part01.ogg"),
                canon_audio.join("note.part02.mp3"),
            ]
        );
        assert!(!artifacts.voice_compatible);
        assert_eq!(
            artifact_media_tag(&artifacts),
            format!(
                "MEDIA:{}\nMEDIA:{}",
                canon_audio.join("note.part01.ogg").display(),
                canon_audio.join("note.part02.mp3").display()
            )
        );
        assert!(canon_audio.join("note.part01.ogg").is_file());
        assert!(canon_audio.join("note.part02.mp3").is_file());
    }
}
