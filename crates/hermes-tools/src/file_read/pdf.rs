//! Local PDF text extraction over Poppler `pdftotext`, ported from
//! Python `tools/read_extract.py` (`_pdf_page_texts`,
//! `_pdf_coverage_note`, `_gap_map`, `_needs_ocr_warning`). Upstream
//! anydoc Markdown layout and hosted OCR are excluded from this port:
//! Poppler supplies text and coverage, and a blank text layer renders
//! the upstream OCR guidance without uploading document bytes.

use std::io::Write;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};

use super::{MAX_DOCUMENT_BYTES, group_thousands};

/// Pages yielding fewer than this many trimmed characters count as empty
/// (Python `PDF_EMPTY_PAGE_CHARS`).
const EMPTY_PAGE_CHARS: usize = 20;
/// Coverage-warning thresholds (Python `PDF_COVERAGE_MIN_EMPTY`,
/// `PDF_COVERAGE_MIN_RATIO`, `PDF_COVERAGE_ABSOLUTE_EMPTY`).
const COVERAGE_MIN_EMPTY: usize = 2;
const COVERAGE_MIN_RATIO: f64 = 0.2;
const COVERAGE_ABSOLUTE_EMPTY: usize = 10;
/// Shared converter wall-clock budget (Python
/// `PDF_PAGE_SCAN_TIMEOUT`), reused by the anydoc helper.
pub(super) const CAPTURE_TIMEOUT: Duration = Duration::from_secs(20);
/// Gap-map entry cap (Python `PDF_GAP_MAP_MAX_ENTRIES`).
const GAP_MAP_MAX_ENTRIES: usize = 20;
/// Predecessor snippet width (Python `_GAP_CONTEXT_CHARS`).
const GAP_CONTEXT_CHARS: usize = 60;

/// Extract `bytes` (a whole PDF) to paginated text via `pdftotext`.
/// `display` is the user-facing path quoted in recovery commands; the
/// bytes themselves travel through a private temp file. Errors are
/// model-facing strings for the `read_file` error wrapper.
pub(crate) async fn extract_pdf(bytes: &[u8], display: &str) -> Result<String, String> {
    let mut temp = tempfile::NamedTempFile::new()
        .map_err(|error| format!("PDF text extraction failed: {error}"))?;
    temp.write_all(bytes)
        .map_err(|error| format!("PDF text extraction failed: {error}"))?;
    temp.flush()
        .map_err(|error| format!("PDF text extraction failed: {error}"))?;

    let mut child = Command::new("pdftotext")
        .arg("-enc")
        .arg("UTF-8")
        .arg(temp.path())
        .arg("-")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| "PDF text extraction requires pdftotext (Poppler)".to_string())?;

    let (status, buf) = match capture_bounded_output(&mut child, None, CAPTURE_TIMEOUT).await {
        Ok(pair) => pair,
        Err(BoundedCaptureError::Timeout) => {
            return Err("PDF text extraction timed out after 20 seconds".to_string());
        }
        Err(BoundedCaptureError::Oversize) => {
            return Err(format!(
                "extracted PDF text exceeds the {}-byte limit",
                group_thousands(MAX_DOCUMENT_BYTES as u64)
            ));
        }
        Err(BoundedCaptureError::Io(error)) => {
            return Err(format!("PDF text extraction failed: {error}"));
        }
    };
    if !status.success() {
        return Err("PDF is malformed or encrypted".to_string());
    }

    // `pdftotext` separates pages with form feeds and ends the stream
    // with a trailing separator segment; drop only that terminal one.
    let text = String::from_utf8_lossy(&buf).into_owned();
    let mut pages: Vec<String> = if text.is_empty() {
        Vec::new()
    } else {
        text.split('\u{c}').map(str::to_string).collect()
    };
    if pages.last().is_some_and(|last| last.trim().is_empty()) {
        pages.pop();
    }
    Ok(render_pdf_text(&pages, display))
}

/// How a bounded capture failed; callers map each variant to their
/// own model-facing message.
pub(super) enum BoundedCaptureError {
    Timeout,
    Oversize,
    Io(std::io::Error),
}

/// Drain `child`'s stdout under one deadline and the
/// `MAX_DOCUMENT_BYTES` cap (cap + 1 is read so oversize is told
/// from exactly-at-limit), optionally feeding `input` to its stdin
/// concurrently and closing stdin on completion. Input is owned
/// because the writer runs as a spawned task; the caller clones its
/// bounded bytes once. The child is killed and reaped on timeout,
/// oversize, or I/O error — past the cap the converter may be
/// blocked on the full pipe, so it must be killed, not awaited. A
/// broken pipe on the stdin writer is not an error: the child may
/// exit (e.g. import failure) without reading all input, and its
/// exit status decides the outcome.
pub(super) async fn capture_bounded_output(
    child: &mut Child,
    input: Option<Vec<u8>>,
    timeout: Duration,
) -> Result<(std::process::ExitStatus, Vec<u8>), BoundedCaptureError> {
    let deadline = tokio::time::Instant::now() + timeout;
    let mut capped = child
        .stdout
        .take()
        .expect("stdout piped")
        .take((MAX_DOCUMENT_BYTES + 1) as u64);
    let writer = input.map(|data| {
        let mut stdin = child.stdin.take().expect("stdin piped when input present");
        tokio::spawn(async move {
            let result = stdin.write_all(&data).await;
            if result.is_ok() {
                let _ = stdin.shutdown().await;
            }
            result
        })
    });
    let mut buf = Vec::new();
    match tokio::time::timeout_at(deadline, capped.read_to_end(&mut buf)).await {
        Err(_) => {
            if let Some(writer) = &writer {
                writer.abort();
            }
            child.kill().await.ok();
            child.wait().await.ok();
            return Err(BoundedCaptureError::Timeout);
        }
        Ok(Err(error)) => {
            if let Some(writer) = &writer {
                writer.abort();
            }
            child.kill().await.ok();
            child.wait().await.ok();
            return Err(BoundedCaptureError::Io(error));
        }
        Ok(Ok(_)) => {}
    }
    if buf.len() > MAX_DOCUMENT_BYTES {
        if let Some(writer) = &writer {
            writer.abort();
        }
        child.kill().await.ok();
        child.wait().await.ok();
        return Err(BoundedCaptureError::Oversize);
    }
    if let Some(writer) = writer {
        match tokio::time::timeout_at(deadline, writer).await {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(error))) if error.kind() == std::io::ErrorKind::BrokenPipe => {}
            Ok(Ok(Err(error))) => {
                child.kill().await.ok();
                child.wait().await.ok();
                return Err(BoundedCaptureError::Io(error));
            }
            // Writer panicked or was cancelled: stdin delivery is
            // best-effort here; the child status decides.
            Ok(Err(_)) => {}
            Err(_) => {
                child.kill().await.ok();
                child.wait().await.ok();
                return Err(BoundedCaptureError::Timeout);
            }
        }
    }
    let status = match tokio::time::timeout_at(deadline, child.wait()).await {
        Err(_) => {
            child.kill().await.ok();
            child.wait().await.ok();
            return Err(BoundedCaptureError::Timeout);
        }
        Ok(Err(error)) => return Err(BoundedCaptureError::Io(error)),
        Ok(Ok(status)) => status,
    };
    Ok((status, buf))
}

/// Render split pages (form-feed separator already removed) to the
/// extracted document text: trimmed pages joined with newlines plus the
/// coverage note, or the OCR warning when every page is blank.
pub(crate) fn render_pdf_text(pages: &[String], display: &str) -> String {
    if pages.iter().all(|page| page.trim().is_empty()) {
        let numbers: Vec<usize> = (1..=pages.len()).collect();
        return needs_ocr_warning(display, &numbers);
    }
    let note = coverage_note(pages, display);
    let body: Vec<&str> = pages.iter().map(|page| page.trim()).collect();
    format!("{note}{}\n", body.join("\n").trim_end_matches('\n'))
}

/// Warning header when many pages yielded no text, else `""`
/// (Python `_pdf_coverage_note`).
pub(crate) fn coverage_note(texts: &[String], display: &str) -> String {
    if texts.len() < 2 {
        return String::new();
    }
    let counts: Vec<usize> = texts
        .iter()
        .map(|page| page.trim().chars().count())
        .collect();
    let empty: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter(|(_, count)| **count < EMPTY_PAGE_CHARS)
        .map(|(index, _)| index + 1)
        .collect();
    let total = counts.len();
    let n_empty = empty.len();
    let enough =
        n_empty as f64 / total as f64 >= COVERAGE_MIN_RATIO || n_empty >= COVERAGE_ABSOLUTE_EMPTY;
    if n_empty < COVERAGE_MIN_EMPTY || !enough {
        return String::new();
    }
    format!(
        "[EXTRACTION COVERAGE WARNING: {n_empty} of {total} pages in this PDF yielded no text. \
         Those pages are likely scanned images (or blank) — their content is MISSING from the \
         extracted text below, even where section headers appear with empty bodies. Unreadable \
         gaps, each labeled with the last text extracted before it:\n\
         {}\n\
         Decide which gaps you actually need — do NOT OCR or render everything. For the gaps \
         that matter, render just that range with `pdftoppm -jpeg -r 150 -f <first> -l <last> {} \
         $TMPDIR/page` and inspect each image with the vision_analyze tool, or use the \
         ocr-and-documents skill (marker-pdf) for bulk OCR of large ranges.]\n",
        gap_map(&counts, texts, &empty),
        shell_quote(display)
    )
}

/// Per-gap breakdown labeled with the text before each gap
/// (Python `_gap_map`).
fn gap_map(counts: &[usize], texts: &[String], empty: &[usize]) -> String {
    // Sorted 1-based page numbers collapse into (start, end) runs;
    // consecutive pages share `page - index`.
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &page in empty {
        match ranges.last_mut() {
            Some(last) if page == last.1 + 1 => last.1 = page,
            _ => ranges.push((page, page)),
        }
    }
    let mut lines: Vec<String> = Vec::new();
    for &(start, end) in ranges.iter().take(GAP_MAP_MAX_ENTRIES) {
        let mut label = String::new();
        for prev in (0..start - 1).rev() {
            if counts[prev] >= EMPTY_PAGE_CHARS {
                let collapsed = texts[prev].split_whitespace().collect::<Vec<_>>().join(" ");
                let snippet: String = collapsed.chars().take(GAP_CONTEXT_CHARS).collect();
                label = format!(" — after \"{snippet}\" (p{})", prev + 1);
                break;
            }
        }
        let span = if start == end {
            format!("page {start}")
        } else {
            format!("pages {start}-{end}")
        };
        let n = end - start + 1;
        let plural = if n == 1 { "" } else { "s" };
        lines.push(format!("  {span} ({n} page{plural}){label}"));
    }
    if ranges.len() > GAP_MAP_MAX_ENTRIES {
        let rest = &ranges[GAP_MAP_MAX_ENTRIES..];
        let pages: usize = rest.iter().map(|(start, end)| end - start + 1).sum();
        lines.push(format!("  … {} more gaps ({pages} pages)", rest.len()));
    }
    lines.join("\n")
}

/// Whole-document scan signal (Python `_needs_ocr_warning` with no
/// hosted OCR attempt in this port).
fn needs_ocr_warning(display: &str, pages: &[usize]) -> String {
    let page_list = if pages.is_empty() {
        "unknown".to_string()
    } else {
        pages
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "[NEEDS OCR: pages {page_list} of this PDF are scanned images with no text layer — \
         their content is MISSING below. If the missing pages matter: render just those pages \
         with `pdftoppm -jpeg -r 150 -f <first> -l <last> {} $TMPDIR/page` and inspect via \
         vision_analyze, or check whether an OCR skill is available (skills_list).]\n",
        shell_quote(display)
    )
}

/// Quote a path for the recovery commands (Python `shlex.quote`).
fn shell_quote(path: &str) -> String {
    let safe = !path.is_empty()
        && path.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'_' | b'@' | b'%' | b'+' | b'=' | b':' | b',' | b'.' | b'/' | b'-'
                )
        });
    if safe {
        path.to_string()
    } else {
        format!("'{}'", path.replace('\'', "'\"'\"'"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn long_page(n: u32) -> String {
        format!("Page {n} carries plenty of extractable text for coverage.")
    }

    #[test]
    fn mixed_text_layers_emit_coverage_note() {
        let pages = vec![
            long_page(1),
            long_page(2),
            String::new(),
            "   ".to_string(),
            long_page(5),
            long_page(6),
            long_page(7),
            long_page(8),
            long_page(9),
            long_page(10),
        ];
        let note = coverage_note(&pages, "/tmp/doc.pdf");
        assert_eq!(
            note,
            "[EXTRACTION COVERAGE WARNING: 2 of 10 pages in this PDF yielded no text. \
             Those pages are likely scanned images (or blank) — their content is MISSING \
             from the extracted text below, even where section headers appear with empty \
             bodies. Unreadable gaps, each labeled with the last text extracted before it:\n\
             \x20\x20pages 3-4 (2 pages) — after \"Page 2 carries plenty of extractable text \
             for coverage.\" (p2)\n\
             Decide which gaps you actually need — do NOT OCR or render everything. \
             For the gaps that matter, render just that range with \
             `pdftoppm -jpeg -r 150 -f <first> -l <last> /tmp/doc.pdf $TMPDIR/page` \
             and inspect each image with the vision_analyze tool, or use the \
             ocr-and-documents skill (marker-pdf) for bulk OCR of large ranges.]\n"
        );

        // One short page of ten is below every threshold: no note.
        let mut mostly_full = Vec::new();
        for n in 1..=10u32 {
            mostly_full.push(if n == 3 { String::new() } else { long_page(n) });
        }
        assert_eq!(coverage_note(&mostly_full, "/tmp/doc.pdf"), "");
        // A single-page document never gets a coverage note either.
        assert_eq!(coverage_note(&[long_page(1)], "/tmp/doc.pdf"), "");

        // The full render prepends the note and joins trimmed pages.
        let rendered = render_pdf_text(&pages, "/tmp/doc.pdf");
        let body = "Page 1 carries plenty of extractable text for coverage.\n\
             Page 2 carries plenty of extractable text for coverage.\n\
             \n\
             \n\
             Page 5 carries plenty of extractable text for coverage.\n\
             Page 6 carries plenty of extractable text for coverage.\n\
             Page 7 carries plenty of extractable text for coverage.\n\
             Page 8 carries plenty of extractable text for coverage.\n\
             Page 9 carries plenty of extractable text for coverage.\n\
             Page 10 carries plenty of extractable text for coverage.\n";
        assert_eq!(rendered, format!("{note}{body}"));
    }

    #[test]
    fn empty_text_layers_emit_ocr_warning() {
        let pages = vec![String::new(), "  ".to_string(), "\n".to_string()];
        let rendered = render_pdf_text(&pages, "/tmp/doc.pdf");
        assert_eq!(
            rendered,
            "[NEEDS OCR: pages 1, 2, 3 of this PDF are scanned images with no text layer — \
             their content is MISSING below. If the missing pages matter: render just those \
             pages with `pdftoppm -jpeg -r 150 -f <first> -l <last> /tmp/doc.pdf $TMPDIR/page` \
             and inspect via vision_analyze, or check whether an OCR skill is available \
             (skills_list).]\n"
        );
    }
}
