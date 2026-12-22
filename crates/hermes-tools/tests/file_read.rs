//! `read_file` dispatch tests over throwaway TempDir files.
//! Every call goes through the real registry pipeline (coerce → check →
//! execute → envelope); no echo stubs stand in for the tool.

use std::path::Path;

use hermes_contracts::{ToolCall, ToolRegistry};
use hermes_tools::HermesToolRegistry;
use serde_json::{Value, json};
use tempfile::TempDir;

fn setup() -> (TempDir, HermesToolRegistry) {
    let dir = TempDir::new().unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_file_read().unwrap();
    (dir, registry)
}

fn write(dir: &Path, name: &str, content: &str) -> String {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&path, content).unwrap();
    path.to_string_lossy().into_owned()
}

async fn dispatch(registry: &HermesToolRegistry, name: &str, args: Value) -> Value {
    registry
        .dispatch(ToolCall {
            name: name.to_string(),
            arguments: args,
        })
        .await
        .unwrap()
}

#[tokio::test]
async fn whole_file_read() {
    let (dir, registry) = setup();
    let path = write(dir.path(), "notes.txt", "alpha\nbeta\ngamma\n");
    let out = dispatch(&registry, "read_file", json!({"path": path})).await;
    assert_eq!(out["is_error"], json!(false));
    assert_eq!(out["content"], json!("1|alpha\n2|beta\n3|gamma"));
    assert_eq!(out["total_lines"], json!(3));
    assert_eq!(out["file_size"], json!(17));
    assert_eq!(out["truncated"], json!(false));
    assert!(out.get("error").is_none(), "unexpected error: {out}");
}

#[tokio::test]
async fn window_read_with_pagination_hint() {
    let (dir, registry) = setup();
    let path = write(dir.path(), "notes.txt", "alpha\nbeta\ngamma\n");
    let out = dispatch(
        &registry,
        "read_file",
        json!({"path": path, "offset": 2, "limit": 1}),
    )
    .await;
    assert_eq!(out["content"], json!("2|beta"));
    assert_eq!(out["truncated"], json!(true));
    assert_eq!(
        out["hint"],
        json!("Use offset=3 to continue reading (showing 2-2 of 3 lines)")
    );
}

#[tokio::test]
async fn string_offset_and_limit_are_coerced() {
    let (dir, registry) = setup();
    let path = write(dir.path(), "notes.txt", "alpha\nbeta\ngamma\n");
    let out = dispatch(
        &registry,
        "read_file",
        json!({"path": path, "offset": "2", "limit": "1"}),
    )
    .await;
    assert_eq!(out["content"], json!("2|beta"));
    assert_eq!(out["is_error"], json!(false));
}

#[tokio::test]
async fn relative_path_resolves_under_base_dir() {
    let (dir, registry) = setup();
    write(dir.path(), "sub/inner.txt", "nested\n");
    let out = dispatch(&registry, "read_file", json!({"path": "sub/inner.txt"})).await;
    assert_eq!(out["content"], json!("1|nested"));
}

#[tokio::test]
async fn file_read_alias_dispatches() {
    let (dir, registry) = setup();
    let path = write(dir.path(), "notes.txt", "alpha\n");
    let out = dispatch(&registry, "file_read", json!({"path": path})).await;
    assert_eq!(out["content"], json!("1|alpha"));
    assert_eq!(out["is_error"], json!(false));
}

#[tokio::test]
async fn missing_file_is_error_result_with_suggestions() {
    let (dir, registry) = setup();
    write(dir.path(), "notes.md", "x\n");
    let missing = dir.path().join("note.md").to_string_lossy().into_owned();
    let out = dispatch(&registry, "read_file", json!({"path": missing})).await;
    assert_eq!(out["is_error"], json!(true));
    assert_eq!(out["not_found"], json!(true));
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .starts_with("File not found:")
    );
    let similar = out["similar_files"].as_array().expect("similar_files");
    assert!(
        similar
            .iter()
            .any(|p| p.as_str().unwrap().ends_with("notes.md")),
        "expected notes.md suggestion, got {similar:?}"
    );
}

#[tokio::test]
async fn directory_is_error_result() {
    let (dir, registry) = setup();
    std::fs::create_dir(dir.path().join("subdir")).unwrap();
    let target = dir.path().join("subdir").to_string_lossy().into_owned();
    let out = dispatch(&registry, "read_file", json!({"path": target})).await;
    assert_eq!(out["is_error"], json!(true));
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("not a regular file"),
        "{out}"
    );
}

#[tokio::test]
async fn binary_extension_is_error_result() {
    let (dir, registry) = setup();
    // Even text content is refused by extension, as in Python.
    let path = write(dir.path(), "image.png", "not really a png\n");
    let out = dispatch(&registry, "read_file", json!({"path": path})).await;
    assert_eq!(out["is_error"], json!(true));
    let error = out["error"].as_str().unwrap();
    assert!(error.contains("Cannot read binary file"), "{error}");
    assert!(error.contains("(.png)"), "{error}");
}

#[tokio::test]
async fn binary_content_sniff_is_error_result() {
    let (dir, registry) = setup();
    let path = dir.path().join("data.txt");
    std::fs::write(&path, b"\x89PNG\r\n\x1a\n\x00\x00payload").unwrap();
    let target = path.to_string_lossy().into_owned();
    let out = dispatch(&registry, "read_file", json!({"path": target})).await;
    assert_eq!(out["is_error"], json!(true));
    assert_eq!(out["is_binary"], json!(true));
    assert!(
        out["error"].as_str().unwrap().contains("PNG image data"),
        "{out}"
    );
}

#[tokio::test]
async fn empty_and_past_eof_reads() {
    let (dir, registry) = setup();
    let empty_path = write(dir.path(), "empty.txt", "");
    let out = dispatch(&registry, "read_file", json!({"path": empty_path})).await;
    assert_eq!(out["content"], json!(""));
    assert_eq!(out["hint"], json!("File is empty (0 bytes)."));

    let path = write(dir.path(), "notes.txt", "alpha\nbeta\n");
    let out = dispatch(&registry, "read_file", json!({"path": path, "offset": 99})).await;
    assert_eq!(out["content"], json!(""));
    assert!(
        out["hint"]
            .as_str()
            .unwrap()
            .contains("beyond the end of the file")
    );
}

#[tokio::test]
async fn tail_offset_reads_last_lines() {
    let (dir, registry) = setup();
    let path = write(dir.path(), "log.txt", "one\ntwo\nthree\nfour\n");
    let out = dispatch(&registry, "read_file", json!({"path": path, "offset": -2})).await;
    assert_eq!(out["content"], json!("3|three\n4|four"));
    assert_eq!(out["total_lines"], json!(4));
}

#[tokio::test]
async fn missing_path_argument_refused() {
    let (_dir, registry) = setup();
    let out = dispatch(&registry, "read_file", json!({})).await;
    assert_eq!(out["is_error"], json!(true));
    let error = out["error"].as_str().unwrap();
    assert!(
        error.contains("missing required argument(s): path"),
        "{error}"
    );
    assert!(error.contains("NOT invoked"), "{error}");
}

#[tokio::test]
async fn unknown_argument_warns_but_runs() {
    let (dir, registry) = setup();
    let path = write(dir.path(), "notes.txt", "alpha\n");
    let out = dispatch(&registry, "read_file", json!({"path": path, "bogus": 1})).await;
    assert_eq!(out["is_error"], json!(false));
    assert_eq!(out["content"], json!("1|alpha"));
    let warning = out["_warning"].as_str().expect("_warning stamped");
    assert!(
        warning.contains("bogus: not a parameter of read_file"),
        "{warning}"
    );
}

#[tokio::test]
async fn bom_is_stripped_on_first_line() {
    let (dir, registry) = setup();
    let path = dir.path().join("bom.txt");
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(b"hi\n");
    std::fs::write(&path, bytes).unwrap();
    let target = path.to_string_lossy().into_owned();
    let out = dispatch(&registry, "read_file", json!({"path": target})).await;
    assert_eq!(out["content"], json!("1|hi"));
}

/// Minimal two-page PDF with uncompressed text: page one holds a single
/// line, page two holds two lines. Xref byte offsets are computed from the
/// buffer length before each object. Each text line sits in its own text
/// block so Poppler renders line breaks deterministically.
fn two_page_pdf() -> Vec<u8> {
    let stream_one = "BT /F1 24 Tf 72 720 Td (First page holds one single line.) Tj ET";
    let stream_two = "BT /F1 24 Tf 72 720 Td (Second page opens the passage.) Tj ET\n\
         BT /F1 24 Tf 72 690 Td (Second page closes the passage.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        format!(
            "<< /Length {} >>\nstream\n{stream_one}\nendstream",
            stream_one.len()
        ),
        format!(
            "<< /Length {} >>\nstream\n{stream_two}\nendstream",
            stream_two.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", index + 1).as_bytes());
    }
    let xref_pos = buf.len();
    buf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for offset in &offsets {
        buf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n").as_bytes(),
    );
    buf
}

#[tokio::test]
async fn pdf_uses_extracted_line_offsets() {
    let (dir, registry) = setup();
    let bytes = two_page_pdf();
    let path = dir.path().join("doc.pdf");
    std::fs::write(&path, &bytes).unwrap();
    let target = path.to_string_lossy().into_owned();
    let out = dispatch(&registry, "read_file", json!({"path": target})).await;
    assert_eq!(out["is_error"], json!(false));
    assert_eq!(out["extracted_document"], json!(true));
    assert_eq!(out["file_size"], json!(bytes.len()));
    assert_eq!(
        out["content"],
        json!(
            "1|First page holds one single line.\n\
             2|Second page opens the passage.\n\
             3|Second page closes the passage."
        )
    );
    // Continuation: offset addresses the extracted line numbers.
    let out = dispatch(&registry, "read_file", json!({"path": target, "offset": 2})).await;
    assert_eq!(
        out["content"],
        json!("2|Second page opens the passage.\n3|Second page closes the passage.")
    );
    assert_eq!(out["extracted_document"], json!(true));
}

#[tokio::test]
async fn pdf_rejects_over_limit() {
    let (dir, registry) = setup();
    // Sparse: no disk blocks, reads back as zeros.
    let path = dir.path().join("big.pdf");
    std::fs::File::create(&path)
        .unwrap()
        .set_len(52_428_801)
        .unwrap();
    let target = path.to_string_lossy().into_owned();
    let out = dispatch(&registry, "read_file", json!({"path": target})).await;
    assert_eq!(out["is_error"], json!(true));
    let error = out["error"].as_str().unwrap();
    assert!(
        error.contains("Document too large to convert (52,428,801 bytes, limit is 52,428,800)"),
        "{error}"
    );
}

#[tokio::test]
async fn long_line_is_clamped() {
    let (dir, registry) = setup();
    let line = "x".repeat(2001);
    let path = write(dir.path(), "long.txt", &format!("{line}\n"));
    let out = dispatch(&registry, "read_file", json!({"path": path})).await;
    assert_eq!(out["truncated_lines"], json!(true));
    let content = out["content"].as_str().unwrap();
    assert!(content.starts_with("1|"));
    assert!(content.ends_with("... [truncated]"), "{content:.60}…");
    assert_eq!(content.chars().count(), 2 + 2000 + "... [truncated]".len());
}
