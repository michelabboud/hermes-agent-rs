//! PowerPoint and legacy Office extraction through the operator-
//! provisioned `firecrawl-anydoc` Python converter (upstream
//! `tools/read_extract.py` `_extract_anydoc_bytes`, minus its
//! self-install: the interpreter is selected by
//! `HERMES_ANYDOC_PYTHON` at process launch and nothing is installed
//! on demand). Document bytes travel to the helper on stdin only;
//! the user path never enters argv, so a crafted filename cannot be
//! interpreted as code.

use std::ffi::OsString;
use std::path::Path;
use std::process::Stdio;
use std::sync::OnceLock;

use tokio::process::Command;

use super::pdf::{BoundedCaptureError, CAPTURE_TIMEOUT, capture_bounded_output};
use super::{MAX_DOCUMENT_BYTES, group_thousands};

/// Suffixes routed to the anydoc helper. DOCX and XLSX deliberately
/// stay on the native OOXML paths. (Upstream `ANYDOC_EXTENSIONS`
/// minus the separate-scope ODT/ODS/ODP/RTF/EPUB/PDF entries; PDF
/// stays on Poppler.)
pub(super) const ANYDOC_SUFFIXES: &[&str] = &[
    ".doc", ".docm", ".ppt", ".pps", ".pot", ".pptx", ".pptm", ".ppsx", ".ppsm", ".xls", ".xlsm",
    ".xlsb",
];

/// Constant helper script: import `anydoc` (upstream `_anydoc` does
/// `importlib.import_module("anydoc")`), read all of stdin, convert
/// with `to_markdown_bytes`, write UTF-8 stdout. Exit 75 = import
/// failure, 76 = conversion failure. Nothing user-controlled is
/// interpolated into the script.
const ANYDOC_SCRIPT: &str = r#"import sys
try:
    import anydoc
except Exception:
    sys.exit(75)
try:
    data = sys.stdin.buffer.read()
    text = anydoc.to_markdown_bytes(data)
    out = text.encode("utf-8") if isinstance(text, str) else b""
except Exception:
    sys.exit(76)
try:
    sys.stdout.buffer.write(out)
    sys.stdout.buffer.flush()
except Exception:
    sys.exit(76)
"#;

/// Import-failure teaching message: the interpreter lacks the pinned
/// converter (or cannot be launched at all).
const ANYDOC_MISSING_MESSAGE: &str =
    "This format needs firecrawl-anydoc 0.2.4 in HERMES_ANYDOC_PYTHON; convert it via terminal.";
/// Conversion-failure message for exit 76 and any other nonzero exit.
const ANYDOC_CONVERSION_FAILED_MESSAGE: &str =
    "Document conversion failed (malformed, encrypted, or unsupported input)";

/// Environment keys a converter child may inherit: the platform and
/// executable-lookup baseline from the existing scrubbed-subprocess
/// pattern (`mcp_tools` `SAFE_ENV_KEYS`), plus `XDG_*`. Provider
/// credentials (`*_API_KEY`, tokens, …) and `PYTHONPATH` never leak
/// into the child; `-I` additionally isolates the interpreter.
const SAFE_ENV_KEYS: [&str; 8] = [
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR",
];

/// Extract `bytes` (a whole PowerPoint/legacy Office document) to
/// Markdown text via the anydoc helper. `display` is the user-facing
/// path; it is never passed to the helper (bytes arrive on stdin).
/// Errors are model-facing strings for the `read_file` error wrapper.
pub(super) async fn extract_anydoc(bytes: &[u8], display: &str) -> Result<String, String> {
    extract_anydoc_with_python(bytes, display, &anydoc_python()).await
}

/// The interpreter selected for this process: `HERMES_ANYDOC_PYTHON`
/// when it names an absolute executable path, else `python3` resolved
/// on `PATH`. Captured once (the variable is process-launch state)
/// on first use.
fn anydoc_python() -> String {
    static PYTHON: OnceLock<String> = OnceLock::new();
    PYTHON
        .get_or_init(|| python_from_value(std::env::var("HERMES_ANYDOC_PYTHON").ok().as_deref()))
        .clone()
}

/// Honor only an absolute override; a relative or empty value falls
/// back to the PATH default instead of resolving against the cwd.
fn python_from_value(value: Option<&str>) -> String {
    match value {
        Some(value) if Path::new(value).is_absolute() => value.to_string(),
        _ => "python3".to_string(),
    }
}

/// Filter a parent environment down to the child allowlist
/// (`SAFE_ENV_KEYS` plus `XDG_*`).
fn select_child_env(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> Vec<(OsString, OsString)> {
    vars.into_iter()
        .filter(|(key, _)| {
            let key = key.to_string_lossy();
            SAFE_ENV_KEYS.iter().any(|safe| *safe == key.as_ref()) || key.starts_with("XDG_")
        })
        .collect()
}

/// Normalize converter output (upstream `_finalize_anydoc_text`
/// without the PDF coverage note, which does not apply here):
/// whitespace-only output is an error; otherwise exactly one
/// trailing newline.
fn finalize_anydoc_text(text: &str) -> Result<String, String> {
    if text.trim().is_empty() {
        return Err("Document contains no extractable text".to_string());
    }
    Ok(format!("{}\n", text.trim_end_matches('\n')))
}

async fn extract_anydoc_with_python(
    bytes: &[u8],
    _display: &str,
    python: &str,
) -> Result<String, String> {
    // No shell: the interpreter runs `-I -c <constant script>` and
    // the document bytes arrive on stdin. The display path stays
    // out of argv entirely. Stderr is null, as in the PDF path.
    // A launch failure (missing/unexecutable interpreter) reports
    // the same teaching message as an import failure: in both cases
    // `HERMES_ANYDOC_PYTHON` does not name a working converter.
    let mut command = Command::new(python);
    command
        .arg("-I")
        .arg("-c")
        .arg(ANYDOC_SCRIPT)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .env_clear()
        .envs(select_child_env(std::env::vars_os()))
        .kill_on_drop(true);
    let mut child = command
        .spawn()
        .map_err(|_| ANYDOC_MISSING_MESSAGE.to_string())?;
    let (status, buf) = capture_bounded_output(&mut child, Some(bytes.to_vec()), CAPTURE_TIMEOUT)
        .await
        .map_err(|error| match error {
            BoundedCaptureError::Timeout => format!(
                "document conversion timed out after {} seconds",
                CAPTURE_TIMEOUT.as_secs()
            ),
            BoundedCaptureError::Oversize => format!(
                "converted document text exceeds the {}-byte limit",
                group_thousands(MAX_DOCUMENT_BYTES as u64)
            ),
            BoundedCaptureError::Io(error) => {
                format!("document conversion failed: {error}")
            }
        })?;
    match status.code() {
        Some(0) => finalize_anydoc_text(&String::from_utf8_lossy(&buf)),
        Some(75) => Err(ANYDOC_MISSING_MESSAGE.to_string()),
        // 76 plus any other nonzero or signal exit: the script only
        // exits 76 for conversion problems, so anything else is
        // still a conversion failure from the caller's side.
        _ => Err(ANYDOC_CONVERSION_FAILED_MESSAGE.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use serde_json::json;

    use super::*;

    /// Fake converter executable: ignores its own argv (the real
    /// invocation is `-I -c <script>`), records argv beside itself,
    /// then acts on the stdin prefix — echo stdin as the Markdown
    /// body, or simulate exit 75/76/empty/oversize.
    const FAKE_SCRIPT: &str = r#"#!/usr/bin/env python3
import sys
try:
    with open(sys.argv[0] + ".argv", "w", encoding="utf-8") as fh:
        fh.write(repr(sys.argv))
except Exception:
    pass
data = sys.stdin.buffer.read()
if data.startswith(b"ANYDOC-IMPORT-FAIL"):
    sys.exit(75)
if data.startswith(b"ANYDOC-CONVERT-FAIL"):
    sys.exit(76)
if data.startswith(b"ANYDOC-EMPTY"):
    sys.stdout.buffer.write(b"  \n\t\n")
elif data.startswith(b"ANYDOC-OVERSIZE"):
    sys.stdout.buffer.write(b"x" * 52428901)
else:
    sys.stdout.buffer.write(data)
"#;

    fn write_fake_anydoc(dir: &Path) -> PathBuf {
        let path = dir.join("fake-anydoc-python");
        std::fs::write(&path, FAKE_SCRIPT).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        path
    }

    fn argv_record(fake: &Path) -> String {
        std::fs::read_to_string(format!("{}.argv", fake.display())).unwrap()
    }

    #[tokio::test]
    async fn legacy_suffixes_dispatch_to_anydoc() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_fake_anydoc(dir.path());
        // The handler path resolves the interpreter once per process;
        // this is the only test that reaches it (the wire tests below
        // pass their fake explicitly), and it sets the variable before
        // its first dispatch, so the capture sees the fake.
        // SAFETY: the variable is read only by `anydoc_python`, which
        // only this test triggers; no concurrent reader exists.
        unsafe { std::env::set_var("HERMES_ANYDOC_PYTHON", &fake) };
        for suffix in ANYDOC_SUFFIXES {
            let name = format!("deck{suffix}");
            std::fs::write(dir.path().join(&name), b"Slide one text").unwrap();
            let payload =
                super::super::read_file_payload(dir.path(), &json!({ "path": name })).await;
            assert_eq!(
                payload["extracted_document"],
                json!(true),
                "{name}: {payload}"
            );
            assert!(
                payload["content"]
                    .as_str()
                    .is_some_and(|content| content.contains("Slide one text")),
                "{name}: {payload}"
            );
        }
    }

    #[tokio::test]
    async fn anydoc_empty_output_fails() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_fake_anydoc(dir.path());
        let error =
            extract_anydoc_with_python(b"ANYDOC-EMPTY", "empty.pptx", &fake.to_string_lossy())
                .await
                .unwrap_err();
        assert_eq!(error, "Document contains no extractable text");
    }

    #[tokio::test]
    async fn anydoc_pipe_never_interprets_path_as_code() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_fake_anydoc(dir.path());
        let sentinel = dir.path().join("pwned");
        let evil_display = format!("deck.pptx'; touch '{}'; echo '", sentinel.display());
        let text =
            extract_anydoc_with_python(b"pipe body bytes", &evil_display, &fake.to_string_lossy())
                .await
                .unwrap();
        // Only the stdin bytes reached the helper: they echo back as
        // the document text, the injected command never ran, and the
        // recorded argv carries the constant script shape with no
        // trace of the display path.
        assert_eq!(text, "pipe body bytes\n");
        assert!(!sentinel.exists());
        let argv = argv_record(&fake);
        assert!(argv.contains("'-I'"), "{argv}");
        assert!(argv.contains("'-c'"), "{argv}");
        assert!(argv.contains("anydoc.to_markdown_bytes"), "{argv}");
        assert!(!argv.contains("touch"), "{argv}");
        assert!(
            !argv.contains(&sentinel.to_string_lossy().into_owned()),
            "{argv}"
        );
    }

    #[tokio::test]
    async fn anydoc_import_failure_message() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_fake_anydoc(dir.path());
        let error =
            extract_anydoc_with_python(b"ANYDOC-IMPORT-FAIL", "deck.pptx", &fake.to_string_lossy())
                .await
                .unwrap_err();
        assert_eq!(
            error,
            "This format needs firecrawl-anydoc 0.2.4 in HERMES_ANYDOC_PYTHON; \
             convert it via terminal."
        );
    }

    #[tokio::test]
    async fn anydoc_conversion_failure_message() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_fake_anydoc(dir.path());
        let error = extract_anydoc_with_python(
            b"ANYDOC-CONVERT-FAIL",
            "deck.pptx",
            &fake.to_string_lossy(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            error,
            "Document conversion failed (malformed, encrypted, or unsupported input)"
        );
    }

    #[tokio::test]
    async fn anydoc_normalizes_trailing_newlines() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_fake_anydoc(dir.path());
        let python = fake.to_string_lossy();
        let text = extract_anydoc_with_python(b"body text\n\n\n", "deck.pptx", &python)
            .await
            .unwrap();
        assert_eq!(text, "body text\n");
        let text = extract_anydoc_with_python(b"body text", "deck.pptx", &python)
            .await
            .unwrap();
        assert_eq!(text, "body text\n");
    }

    #[tokio::test]
    async fn anydoc_oversize_output_fails() {
        let dir = tempfile::tempdir().unwrap();
        let fake = write_fake_anydoc(dir.path());
        let error =
            extract_anydoc_with_python(b"ANYDOC-OVERSIZE", "deck.pptx", &fake.to_string_lossy())
                .await
                .unwrap_err();
        assert_eq!(
            error,
            "converted document text exceeds the 52,428,800-byte limit"
        );
    }

    #[test]
    fn finalize_rejects_whitespace_and_normalizes_newline() {
        assert_eq!(
            finalize_anydoc_text("  \n\t\n"),
            Err("Document contains no extractable text".to_string())
        );
        assert_eq!(finalize_anydoc_text("text"), Ok("text\n".to_string()));
        assert_eq!(finalize_anydoc_text("text\n\n\n"), Ok("text\n".to_string()));
        // Only '\n' is stripped (upstream `rstrip("\n")`): a trailing
        // carriage return survives ahead of the added newline.
        assert_eq!(finalize_anydoc_text("text\r\n"), Ok("text\r\n".to_string()));
    }

    #[test]
    fn anydoc_python_honors_only_absolute_override() {
        assert_eq!(
            python_from_value(Some("/opt/py/bin/python3")),
            "/opt/py/bin/python3"
        );
        assert_eq!(python_from_value(Some("relative/python")), "python3");
        assert_eq!(python_from_value(Some("")), "python3");
        assert_eq!(python_from_value(None), "python3");
    }

    #[test]
    fn anydoc_child_env_keeps_lookup_vars_drops_credentials() {
        let vars: Vec<(OsString, OsString)> = [
            ("PATH", "/usr/bin"),
            ("HOME", "/home/test"),
            ("XDG_RUNTIME_DIR", "/run/user/1000"),
            ("OPENAI_API_KEY", "secret"),
            ("FIRECRAWL_API_KEY", "secret"),
            ("HERMES_ANYDOC_PYTHON", "/opt/py/bin/python3"),
            ("PYTHONPATH", "/evil"),
        ]
        .into_iter()
        .map(|(key, value)| (OsString::from(key), OsString::from(value)))
        .collect();
        let kept: Vec<String> = select_child_env(vars)
            .into_iter()
            .map(|(key, _)| key.to_string_lossy().into_owned())
            .collect();
        assert_eq!(kept, ["PATH", "HOME", "XDG_RUNTIME_DIR"]);
    }
}
