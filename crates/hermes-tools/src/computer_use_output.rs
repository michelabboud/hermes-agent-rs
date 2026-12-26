//! Presentation layer for `computer_use` captures (plan 10 D03c).
//!
//! Ports the response-shaping, screenshot deduplication, element-spill, and
//! private capture-persistence logic from Python `tools/computer_use/tool.py`
//! (`_capture_view`, `_capture_summary_lines`, `_text_capture_payload`,
//! `_capture_response`, `_maybe_follow_capture`, `_write_private_bytes`,
//! `_persist_capture_image`, `_spill_elements_to_file`).
//!
//! Auxiliary vision routing: this crate holds no main-model image-capability
//! flag or operator `allow_aux_vision` setting, so this presenter never fabricates
//! auxiliary vision replies. Host/gate layers (D04 / D07c) can invoke auxiliary
//! vision using [`AUX_VISION_PROMPT`] only when the operator enabled it for
//! screen captures and the main transport cannot accept native tool images;
//! otherwise captures return either the multimodal envelope or a text fallback.
//!
//! Privacy invariants:
//! - Internal `element_token` / `token` fields and any unrecognized keys (such
//!   as driver-advertised image URLs) are stripped via strict field allowlisting
//!   before returning JSON or writing element spill files.
//! - Image bytes are accepted only when magic bytes sniff as PNG or JPEG; driver
//!   MIME overrides and URL strings are never trusted.
//! - On Unix, cache directories are created/verified `0o700` without following
//!   symlinks, and files are exclusively created (`create_new(true)`) at `0o600`.
//!   On platforms where private directory permissions cannot be guaranteed, disk
//!   caching is omitted and results are returned in memory without file paths.
//! - Image bytes and AX element contents are never logged.

use std::path::{Path, PathBuf};

use hermes_media::audio::MAX_IMAGE_BYTES;
use hermes_media::vision::{
    VisionImage, image_url_for_wire, probe_image_dimensions, sniff_image_mime,
};
use serde_json::{Map, Value, json};

use crate::computer_use_capture::Capture;
use crate::spill::sha256_hex;

/// Maximum number of elements included directly in capture JSON payloads.
pub const MAX_ELEMENTS: usize = 100;
/// Maximum character length (Unicode scalar values) for each returned element label.
pub const MAX_ELEMENT_LABEL_CHARS: usize = 120;
/// Maximum number of element rows rendered into the human-readable summary.
pub const MAX_SUMMARY_ELEMENT_ROWS: usize = 40;
/// Maximum character length (Unicode scalar values) for a label inside the summary.
const MAX_SUMMARY_LABEL_CHARS: usize = 60;
/// Minimum width and height in pixels accepted by vision providers.
pub const MIN_PROVIDER_IMAGE_DIMENSION: u32 = 8;
/// Maximum consecutive identical frames omitted before resending pixels.
pub const SCREENSHOT_DEDUP_MAX_STREAK: usize = 2;
/// Retention cap for saved screenshot files per session directory.
pub const MAX_CAPTURE_FILES: usize = 20;
/// Retention cap for saved element spill files per session directory.
pub const MAX_SPILL_FILES: usize = 20;

/// Exact Python `_VISION_PROMPT` prefix for host/D07c auxiliary-vision routing.
pub const AUX_VISION_PROMPT: &str = "Describe what is visible in this desktop application screenshot in concise but specific terms. Mention the app name and window title if visible, the overall layout, any labelled buttons, menus or text fields, and any prominent text content the user would need to know about. Do not invent details that are not actually visible.\n\nAX/SOM index for cross-reference:\n";

const SCREENSHOT_DIR: &str = "images";
const ELEMENTS_DIR: &str = "computer_use";
const SCREENSHOT_PREFIX: &str = "computer_use_";
const ELEMENTS_PREFIX: &str = "elements_";
const ALLOWED_IMAGE_EXTS: &[&str] = &[".png", ".jpg"];
const ALLOWED_SPILL_EXTS: &[&str] = &[".json"];
const MAX_SESSION_SEGMENT_CHARS: usize = 64;

#[cfg(unix)]
static FILE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
struct LastScreenshot {
    digest: String,
    app: String,
    title: String,
    streak: usize,
}

#[derive(Debug, Clone)]
struct CleanElement {
    index: u64,
    role: String,
    label: String,
    label_chars: usize,
    bounds: Option<[i64; 4]>,
    app: String,
}

impl CleanElement {
    fn from_value(raw: &Value) -> Option<Self> {
        let obj = raw.as_object()?;
        let index = obj.get("index").and_then(Value::as_u64).unwrap_or(0);
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let label = obj
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let label_chars = label.chars().count();
        let bounds = parse_bounds(obj.get("bounds"));
        let app = obj
            .get("app")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        Some(Self {
            index,
            role,
            label,
            label_chars,
            bounds,
            app,
        })
    }

    fn to_display_json(&self) -> Value {
        let truncated = self.label_chars > MAX_ELEMENT_LABEL_CHARS;
        let label = if truncated {
            truncate_chars(&self.label, MAX_ELEMENT_LABEL_CHARS)
        } else {
            self.label.clone()
        };
        let bounds = match self.bounds {
            Some(rect) if rect != [0, 0, 0, 0] => json!(rect),
            _ => Value::Null,
        };
        let mut map = Map::new();
        map.insert("index".to_string(), json!(self.index));
        map.insert("role".to_string(), Value::String(self.role.clone()));
        map.insert("label".to_string(), Value::String(label));
        map.insert("bounds".to_string(), bounds);
        map.insert("app".to_string(), Value::String(self.app.clone()));
        if truncated {
            map.insert("label_truncated".to_string(), Value::Bool(true));
        }
        Value::Object(map)
    }

    fn to_spill_json(&self) -> Value {
        let bounds = match self.bounds {
            Some(rect) => json!(rect),
            None => Value::Null,
        };
        json!({
            "index": self.index,
            "role": self.role,
            "label": self.label,
            "bounds": bounds,
            "app": self.app,
        })
    }
}

struct ValidatedImage<'a> {
    bytes: &'a [u8],
    ext: &'static str,
    digest: String,
    data_url: String,
}

enum ImageInspection<'a> {
    Accepted(ValidatedImage<'a>),
    TooSmall(u32, u32),
    None,
}

struct CaptureView<'a> {
    capture: &'a Capture,
    elements: Vec<CleanElement>,
    visible_len: usize,
    total: usize,
    width: u32,
    height: u32,
    truncated: usize,
    bounds_scale: Option<f64>,
    bounds_note: Option<String>,
    ax_capped: usize,
    elements_file: Option<String>,
    screenshot_path: Option<String>,
    dims_omitted: Option<(u32, u32)>,
    image: Option<ValidatedImage<'a>>,
}

/// Stateful capture presenter owning one session's private cache directory and
/// screenshot deduplication state.
#[derive(Debug, Clone)]
pub struct CapturePresenter {
    profile_home: PathBuf,
    session_id: String,
    session_dir_segment: Option<String>,
    last: Option<LastScreenshot>,
}

impl CapturePresenter {
    /// Construct a presenter scoped to `profile_home` and `session_id`.
    ///
    /// Session IDs that are empty or contain traversal characters (`/`, `\`,
    /// `\0`, or `..`) disable disk persistence while keeping normal in-memory
    /// presentation. An empty `session_id` also disables screenshot dedup.
    pub fn new(profile_home: PathBuf, session_id: &str) -> Self {
        Self {
            profile_home,
            session_id: session_id.to_string(),
            session_dir_segment: sanitize_session_segment(session_id),
            last: None,
        }
    }

    /// Format a [`Capture`] (and optional follow-up `action` verdict) into
    /// either a `_multimodal` envelope or a text-only JSON object.
    pub async fn present(&mut self, capture: Capture, action: Option<Value>) -> Value {
        let view = self.build_view(&capture).await;
        let response = self.render_response(view).await;
        match action {
            Some(action_payload) => combine_with_action(response, action_payload),
            None => response,
        }
    }

    /// Clear screenshot deduplication state (call on compaction or session close).
    pub fn reset(&mut self) {
        self.last = None;
    }

    async fn build_view<'a>(&self, capture: &'a Capture) -> CaptureView<'a> {
        let elements: Vec<CleanElement> = capture
            .elements
            .iter()
            .filter_map(CleanElement::from_value)
            .collect();
        let total = elements.len();
        let visible_len = total.min(MAX_ELEMENTS);
        let visible = &elements[..visible_len];
        let truncated = total - visible_len;

        let (inspection, width, height) = inspect_capture_image(capture);
        let (image, dims_omitted) = match inspection {
            ImageInspection::Accepted(img) => (Some(img), None),
            ImageInspection::TooSmall(w, h) => (None, Some((w, h))),
            ImageInspection::None => (None, None),
        };

        let (bounds_scale, bounds_note) = bounds_hints(visible, width, height);
        let lost_detail = total > visible_len
            || visible
                .iter()
                .any(|el| el.label_chars > MAX_ELEMENT_LABEL_CHARS);
        let ax_capped = if capture.ax_max_elements > 0 && total >= capture.ax_max_elements {
            capture.ax_max_elements
        } else {
            0
        };

        let elements_file = if lost_detail {
            self.persist_elements(capture, &elements, total).await
        } else {
            None
        };

        CaptureView {
            capture,
            elements,
            visible_len,
            total,
            width,
            height,
            truncated,
            bounds_scale,
            bounds_note,
            ax_capped,
            elements_file,
            screenshot_path: None,
            dims_omitted,
            image,
        }
    }

    async fn render_response(&mut self, mut view: CaptureView<'_>) -> Value {
        if let Some(image) = view.image.take() {
            let dedup_omitted = self.should_omit_duplicate(
                image.digest.clone(),
                &view.capture.app,
                &view.capture.title,
            );
            if dedup_omitted {
                let mut lines = capture_summary_lines(&view);
                lines.push(
                    "  (screen unchanged since the previous capture — image omitted to save context; \
                     the previous capture's screenshot/analysis still shows the current state. \
                     Element indices below are fresh and remain the preferred way to act.)"
                        .to_string(),
                );
                if view.truncated > 0 {
                    lines.push(truncation_summary_line(&view));
                }
                let mut extra = Map::new();
                extra.insert("screen_unchanged".to_string(), Value::Bool(true));
                return text_capture_payload(&view, lines.join("\n"), Some(extra));
            }

            view.screenshot_path = self.persist_image(image.bytes, image.ext).await;
            let summary = capture_summary_lines(&view).join("\n");
            let mut meta = Map::new();
            meta.insert("mode".to_string(), Value::String(view.capture.mode.clone()));
            meta.insert("width".to_string(), json!(view.width));
            meta.insert("height".to_string(), json!(view.height));
            meta.insert("elements".to_string(), json!(view.total));
            meta.insert("png_bytes".to_string(), json!(image.bytes.len()));
            insert_optional_str(
                &mut meta,
                "screenshot_path",
                view.screenshot_path.as_deref(),
            );
            insert_optional_str(&mut meta, "elements_file", view.elements_file.as_deref());
            if let Some(scale) = view.bounds_scale
                && scale != 0.0
            {
                meta.insert("bounds_scale".to_string(), json!(scale));
            }
            return json!({
                "_multimodal": true,
                "content": [
                    { "type": "text", "text": summary },
                    { "type": "image_url", "image_url": { "url": image.data_url } },
                ],
                "text_summary": summary,
                "meta": Value::Object(meta),
            });
        }

        let mut lines = capture_summary_lines(&view);
        if view.truncated > 0 {
            lines.push(truncation_summary_line(&view));
        }
        text_capture_payload(&view, lines.join("\n"), None)
    }

    fn should_omit_duplicate(&mut self, digest: String, app: &str, title: &str) -> bool {
        if self.session_id.trim().is_empty() {
            return false;
        }
        if let Some(last) = self.last.as_mut()
            && last.digest == digest
            && last.app == app
            && last.title == title
            && last.streak < SCREENSHOT_DEDUP_MAX_STREAK
        {
            last.streak += 1;
            return true;
        }
        self.last = Some(LastScreenshot {
            digest,
            app: app.to_string(),
            title: title.to_string(),
            streak: 0,
        });
        false
    }

    async fn persist_image(&self, bytes: &[u8], ext: &'static str) -> Option<String> {
        let session_segment = self.session_dir_segment.clone()?;
        let profile_home = self.profile_home.clone();
        let data = bytes.to_vec();
        let saved = tokio::task::spawn_blocking(move || {
            persist_private_file(
                &profile_home,
                &session_segment,
                SCREENSHOT_DIR,
                SCREENSHOT_PREFIX,
                ext,
                ALLOWED_IMAGE_EXTS,
                &data,
                MAX_CAPTURE_FILES,
            )
        })
        .await
        .ok()??;
        Some(saved.to_string_lossy().into_owned())
    }

    async fn persist_elements(
        &self,
        capture: &Capture,
        elements: &[CleanElement],
        total: usize,
    ) -> Option<String> {
        let session_segment = self.session_dir_segment.clone()?;
        let profile_home = self.profile_home.clone();
        let payload = json!({
            "app": capture.app,
            "window_title": capture.title,
            "total_elements": total,
            "elements": elements
                .iter()
                .map(CleanElement::to_spill_json)
                .collect::<Vec<_>>(),
        });
        let data = serde_json::to_vec_pretty(&payload).ok()?;
        let saved = tokio::task::spawn_blocking(move || {
            persist_private_file(
                &profile_home,
                &session_segment,
                ELEMENTS_DIR,
                ELEMENTS_PREFIX,
                ".json",
                ALLOWED_SPILL_EXTS,
                &data,
                MAX_SPILL_FILES,
            )
        })
        .await
        .ok()??;
        Some(saved.to_string_lossy().into_owned())
    }
}

fn inspect_capture_image(capture: &Capture) -> (ImageInspection<'_>, u32, u32) {
    let Some(bytes) = capture.image.as_deref().filter(|b| !b.is_empty()) else {
        return (ImageInspection::None, capture.width, capture.height);
    };
    if bytes.len() > MAX_IMAGE_BYTES {
        return (ImageInspection::None, capture.width, capture.height);
    }
    // Accept only verified PNG/JPEG magic bytes; ignore driver-advertised MIME
    // values and reject URLs or non-image payloads masquerading as image bytes.
    let (mime, ext) = match sniff_image_mime(bytes) {
        Some("image/png") => ("image/png", ".png"),
        Some("image/jpeg") => ("image/jpeg", ".jpg"),
        _ => return (ImageInspection::None, capture.width, capture.height),
    };
    let probed = probe_image_dimensions(bytes)
        .ok()
        .filter(|&(w, h)| w > 0 && h > 0);
    let (width, height) = probed.unwrap_or((capture.width, capture.height));

    if capture.mode == "ax" {
        return (ImageInspection::None, width, height);
    }
    if let Some((w, h)) = probed
        && (w < MIN_PROVIDER_IMAGE_DIMENSION || h < MIN_PROVIDER_IMAGE_DIMENSION)
    {
        return (ImageInspection::TooSmall(w, h), width, height);
    }
    if probed.is_none() {
        if capture.width == 0 && capture.height == 0 {
            return (ImageInspection::None, width, height);
        }
        if capture.width < MIN_PROVIDER_IMAGE_DIMENSION
            || capture.height < MIN_PROVIDER_IMAGE_DIMENSION
        {
            return (
                ImageInspection::TooSmall(capture.width, capture.height),
                width,
                height,
            );
        }
    }
    let Ok(data_url) = image_url_for_wire(&VisionImage::Bytes(bytes.to_vec())) else {
        return (ImageInspection::None, width, height);
    };
    let digest = capture_digest(mime, bytes);
    (
        ImageInspection::Accepted(ValidatedImage {
            bytes,
            ext,
            digest,
            data_url,
        }),
        width,
        height,
    )
}

fn capture_digest(mime: &str, bytes: &[u8]) -> String {
    let mut payload = Vec::with_capacity(mime.len() + 1 + bytes.len());
    payload.extend_from_slice(mime.as_bytes());
    payload.push(b':');
    payload.extend_from_slice(bytes);
    sha256_hex(&payload)
}

fn capture_summary_lines(view: &CaptureView<'_>) -> Vec<String> {
    let mut header = format!(
        "capture mode={} {}x{}",
        view.capture.mode, view.width, view.height
    );
    if !view.capture.app.is_empty() {
        header.push_str(&format!(" app={}", view.capture.app));
    }
    if !view.capture.title.is_empty() {
        header.push_str(&format!(" window={}", py_string_repr(&view.capture.title)));
    }

    let mut lines = vec![header, format!("{} interactable element(s):", view.total)];

    // Summary note ordering matches Python `_capture_summary_lines`.
    if let Some(note) = view.bounds_note.as_deref() {
        let formatted = match view.bounds_scale {
            Some(scale) => format!(
                "{note}; estimated scale ~{scale}x (screenshot position x {scale} ≈ native coordinate)"
            ),
            None => note.to_string(),
        };
        lines.push(format!("  ({formatted})"));
    }
    if let Some(path) = view.screenshot_path.as_deref() {
        lines.push(format!("  (shareable screenshot saved to {path})"));
    }
    if let Some(note) = view.capture.note.as_deref()
        && !note.is_empty()
    {
        lines.push(format!("  ({note})"));
    }
    if let Some(path) = view.elements_file.as_deref() {
        let prefix = if view.ax_capped > 0 { "" } else { "full " };
        lines.push(format!(
            "  ({prefix}element tree with untruncated labels saved to {path} — \
             read_file/search_files it if you need dropped label text or elements beyond the cap)"
        ));
    }
    if view.ax_capped > 0 {
        lines.push(format!(
            "  (accessibility walk capped at {} elements; pass app= to narrow)",
            view.ax_capped
        ));
    }

    let visible = &view.elements[..view.visible_len];
    let shown = visible.len().min(MAX_SUMMARY_ELEMENT_ROWS);
    for el in &visible[..shown] {
        let single_line = el.label.replace('\n', " ");
        let short_label = truncate_chars(&single_line, MAX_SUMMARY_LABEL_CHARS);
        let bounds_part = match el.bounds {
            Some([x, y, w, h]) if [x, y, w, h] != [0, 0, 0, 0] => format!("@ [{x}, {y}, {w}, {h}]"),
            _ => "@ bounds-unknown (click by element index)".to_string(),
        };
        let mut row = format!(
            "  #{} {} {} {}",
            el.index,
            el.role,
            py_string_repr(&short_label),
            bounds_part
        );
        if !el.app.is_empty() {
            row.push_str(&format!(" [{}]", el.app));
        }
        lines.push(row);
    }
    if visible.len() > MAX_SUMMARY_ELEMENT_ROWS {
        lines.push(format!(
            "  ... +{} more (call capture with app= to narrow)",
            visible.len() - MAX_SUMMARY_ELEMENT_ROWS
        ));
    }
    if let Some((w, h)) = view.dims_omitted {
        lines.push(format!(
            "  (screenshot omitted: {w}x{h} is below the \
             {MIN_PROVIDER_IMAGE_DIMENSION}x{MIN_PROVIDER_IMAGE_DIMENSION} provider minimum)"
        ));
    }
    lines
}

fn truncation_summary_line(view: &CaptureView<'_>) -> String {
    if view.elements_file.is_some() {
        format!(
            "  (response truncated to {} of {} elements; the full tree is in elements_file — \
             read_file/search_files it, or pass app= to narrow scope)",
            view.visible_len, view.total
        )
    } else {
        format!(
            "  (response truncated to {} of {} elements; pass app= to narrow scope)",
            view.visible_len, view.total
        )
    }
}

fn text_capture_payload(
    view: &CaptureView<'_>,
    summary: String,
    extra: Option<Map<String, Value>>,
) -> Value {
    let elements: Vec<Value> = view.elements[..view.visible_len]
        .iter()
        .map(CleanElement::to_display_json)
        .collect();
    let mut map = Map::new();
    map.insert("mode".to_string(), Value::String(view.capture.mode.clone()));
    map.insert("width".to_string(), json!(view.width));
    map.insert("height".to_string(), json!(view.height));
    map.insert("app".to_string(), Value::String(view.capture.app.clone()));
    map.insert(
        "window_title".to_string(),
        Value::String(view.capture.title.clone()),
    );
    map.insert("elements".to_string(), Value::Array(elements));
    map.insert("total_elements".to_string(), json!(view.total));
    map.insert("summary".to_string(), Value::String(summary));
    if let Some(extra_map) = extra {
        for (key, value) in extra_map {
            map.insert(key, value);
        }
    }
    if view.truncated > 0 {
        map.insert("truncated_elements".to_string(), json!(view.truncated));
    }
    insert_optional_str(&mut map, "elements_file", view.elements_file.as_deref());
    insert_optional_str(&mut map, "screenshot_path", view.screenshot_path.as_deref());
    if let Some(scale) = view.bounds_scale
        && scale != 0.0
    {
        map.insert("bounds_scale".to_string(), json!(scale));
    }
    Value::Object(map)
}

fn combine_with_action(mut response: Value, action: Value) -> Value {
    let Some(map) = response.as_object_mut() else {
        return response;
    };
    if map.get("_multimodal").and_then(Value::as_bool) == Some(true) {
        let action_text = serde_json::to_string(&action).unwrap_or_else(|_| "{}".to_string());
        let prior_summary = map
            .get("text_summary")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let combined = format!("{action_text}\n\n{prior_summary}");
        map.insert("text_summary".to_string(), Value::String(combined.clone()));
        if let Some(Value::Array(parts)) = map.get_mut("content")
            && let Some(first) = parts.first_mut()
            && let Some(first_obj) = first.as_object_mut()
        {
            first_obj.insert("text".to_string(), Value::String(combined));
        }
        map.insert("action_result".to_string(), action);
        return response;
    }
    match action {
        Value::Object(action_map) => {
            for (key, value) in action_map {
                map.insert(key, value);
            }
        }
        other => {
            map.insert("action_result".to_string(), other);
        }
    }
    response
}

fn insert_optional_str(map: &mut Map<String, Value>, key: &str, value: Option<&str>) {
    if let Some(text) = value
        && !text.is_empty()
    {
        map.insert(key.to_string(), Value::String(text.to_string()));
    }
}

fn bounds_hints(
    elements: &[CleanElement],
    width: u32,
    height: u32,
) -> (Option<f64>, Option<String>) {
    if elements.is_empty() || width == 0 || height == 0 {
        return (None, None);
    }
    let mut max_x: i64 = 0;
    let mut max_y: i64 = 0;
    for el in elements {
        if let Some([x, y, w, h]) = el.bounds {
            max_x = max_x.max(x.saturating_add(w).max(0));
            max_y = max_y.max(y.saturating_add(h).max(0));
        }
    }
    if (max_x as f64) <= f64::from(width) * 1.05 && (max_y as f64) <= f64::from(height) * 1.05 {
        return (None, None);
    }
    let ratio = (max_x as f64 / f64::from(width)).max(max_y as f64 / f64::from(height));
    let scale = (ratio * 100.0).round() / 100.0;
    let note = format!(
        "element bounds are in native desktop coordinates (extend to ~{max_x}x{max_y}), \
         NOT screenshot pixels ({width}x{height}). coordinate= clicks expect the native \
         space — derive click points from element bounds, or scale screenshot positions up accordingly"
    );
    (Some(scale), Some(note))
}

fn parse_bounds(value: Option<&Value>) -> Option<[i64; 4]> {
    let items = value?.as_array()?;
    if items.len() != 4 {
        return None;
    }
    Some([
        parse_bound_coord(&items[0])?,
        parse_bound_coord(&items[1])?,
        parse_bound_coord(&items[2])?,
        parse_bound_coord(&items[3])?,
    ])
}

fn parse_bound_coord(value: &Value) -> Option<i64> {
    match value {
        Value::Number(num) => num
            .as_i64()
            .or_else(|| num.as_f64().filter(|n| n.is_finite()).map(|n| n as i64)),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn py_string_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() => {
                let code = c as u32;
                if code <= 0xff {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xffff {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn sanitize_session_segment(session_id: &str) -> Option<String> {
    let trimmed = session_id.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return None;
    }
    let mut stem = String::with_capacity(trimmed.len());
    let mut last_was_sep = false;
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            stem.push(ch);
            last_was_sep = false;
        } else if !last_was_sep {
            stem.push('_');
            last_was_sep = true;
        }
    }
    let trimmed_stem = stem.trim_matches(['_', '-']);
    let mut safe = truncate_chars(trimmed_stem, MAX_SESSION_SEGMENT_CHARS);
    while safe.ends_with(['_', '-']) {
        safe.pop();
    }
    let changed = safe != session_id
        || safe.is_empty()
        || trimmed.chars().count() > MAX_SESSION_SEGMENT_CHARS;
    if changed {
        let digest = sha256_hex(session_id.as_bytes());
        let base = if safe.is_empty() {
            "session"
        } else {
            safe.as_str()
        };
        safe = format!("{base}_{}", &digest[..12]);
    }
    if safe.is_empty() || safe == "." || safe == ".." {
        None
    } else {
        Some(safe)
    }
}

#[allow(clippy::too_many_arguments)]
fn persist_private_file(
    profile_home: &Path,
    session_segment: &str,
    category: &str,
    filename_prefix: &str,
    ext: &str,
    allowed_exts: &[&str],
    data: &[u8],
    cap: usize,
) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        persist_private_file_unix(
            profile_home,
            session_segment,
            category,
            filename_prefix,
            ext,
            allowed_exts,
            data,
            cap,
        )
    }
    #[cfg(not(unix))]
    {
        // Platforms without POSIX 0700/0600 guarantees omit disk caching and
        // return the capture in memory without a file path.
        let _ = (
            profile_home,
            session_segment,
            category,
            filename_prefix,
            ext,
            allowed_exts,
            data,
            cap,
        );
        None
    }
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn persist_private_file_unix(
    profile_home: &Path,
    session_segment: &str,
    category: &str,
    filename_prefix: &str,
    ext: &str,
    allowed_exts: &[&str],
    data: &[u8],
    cap: usize,
) -> Option<PathBuf> {
    ensure_profile_home(profile_home)?;
    let mut dir = profile_home.to_path_buf();
    for segment in ["cache", category, session_segment] {
        dir = dir.join(segment);
        ensure_private_subdir(&dir)?;
    }
    prune_old_files(&dir, filename_prefix, allowed_exts, cap);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = FILE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let digest = sha256_hex(data);
    let filename = format!(
        "{filename_prefix}{nanos:020}_{seq:010}_{}{ext}",
        &digest[..8]
    );
    let target = dir.join(filename);
    write_private_new_file(&target, data)?;
    Some(target)
}

#[cfg(unix)]
fn has_safe_profile_home(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    use std::path::Component;

    if path.as_os_str().is_empty() || path.as_os_str().as_bytes().contains(&0) {
        return false;
    }
    !path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
}

#[cfg(unix)]
fn ensure_profile_home(profile_home: &Path) -> Option<()> {
    use std::os::unix::fs::DirBuilderExt;

    if !has_safe_profile_home(profile_home) {
        return None;
    }
    match std::fs::symlink_metadata(profile_home) {
        Ok(meta) => (!meta.file_type().is_symlink() && meta.is_dir()).then_some(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let mut builder = std::fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(profile_home).ok()?;
            let meta = std::fs::symlink_metadata(profile_home).ok()?;
            (!meta.file_type().is_symlink() && meta.is_dir()).then_some(())
        }
        Err(_) => None,
    }
}

#[cfg(unix)]
fn ensure_private_subdir(dir: &Path) -> Option<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};

    match std::fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return None;
            }
            if meta.permissions().mode() & 0o077 != 0 {
                std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).ok()?;
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder.create(dir).ok()?;
        }
        Err(_) => return None,
    }
    let meta = std::fs::symlink_metadata(dir).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    if meta.permissions().mode() & 0o077 != 0 {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).ok()?;
        let recheck = std::fs::symlink_metadata(dir).ok()?;
        if recheck.file_type().is_symlink()
            || !recheck.is_dir()
            || recheck.permissions().mode() & 0o077 != 0
        {
            return None;
        }
    }
    Some(())
}

#[cfg(unix)]
fn prune_old_files(dir: &Path, prefix: &str, allowed_exts: &[&str], cap: usize) {
    if cap == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(prefix) || !allowed_exts.iter().any(|ext| name.ends_with(ext)) {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        files.push((modified, name, entry.path()));
    }
    if files.len() < cap {
        return;
    }
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let remove_count = files.len() - (cap - 1);
    for (_, _, path) in files.into_iter().take(remove_count) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(unix)]
fn write_private_new_file(path: &Path, data: &[u8]) -> Option<()> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    match std::fs::symlink_metadata(path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        _ => return None,
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true).mode(0o600);
    let mut file = opts.open(path).ok()?;
    if file
        .set_permissions(std::fs::Permissions::from_mode(0o600))
        .is_err()
    {
        drop(file);
        let _ = std::fs::remove_file(path);
        return None;
    }
    let mode_ok = file
        .metadata()
        .map(|meta| meta.permissions().mode() & 0o077 == 0)
        .unwrap_or(false);
    if !mode_ok {
        drop(file);
        let _ = std::fs::remove_file(path);
        return None;
    }
    if file.write_all(data).is_err() || file.flush().is_err() {
        drop(file);
        let _ = std::fs::remove_file(path);
        return None;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_bytes(width: u32, height: u32, shade: u8) -> Vec<u8> {
        let img = image::RgbaImage::from_pixel(width, height, image::Rgba([shade, 40, 80, 255]));
        let mut buf = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    fn image_capture(app: &str, title: &str, bytes: Vec<u8>, width: u32, height: u32) -> Capture {
        Capture {
            mode: "som".to_string(),
            app: app.to_string(),
            title: title.to_string(),
            elements: vec![json!({
                "index": 1,
                "role": "AXButton",
                "label": "Save",
                "bounds": [10, 20, 80, 30],
                "app": app,
            })],
            image: Some(bytes),
            width,
            height,
            mime: Some("image/png".to_string()),
            ax_max_elements: 200,
            note: None,
        }
    }

    #[tokio::test]
    async fn capture_omits_two_identical_frames_then_resends() {
        let tmp = tempfile::tempdir().unwrap();
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), "sess-dedup");
        let img = png_bytes(16, 16, 12);

        let frame1 = presenter
            .present(image_capture("Notes", "Doc 1", img.clone(), 16, 16), None)
            .await;
        assert_eq!(frame1["_multimodal"], json!(true));
        assert!(
            frame1["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,")
        );

        let frame2 = presenter
            .present(image_capture("Notes", "Doc 1", img.clone(), 16, 16), None)
            .await;
        assert!(frame2.get("_multimodal").is_none());
        assert_eq!(frame2["screen_unchanged"], json!(true));

        let frame3 = presenter
            .present(image_capture("Notes", "Doc 1", img.clone(), 16, 16), None)
            .await;
        assert!(frame3.get("_multimodal").is_none());
        assert_eq!(frame3["screen_unchanged"], json!(true));

        let frame4 = presenter
            .present(image_capture("Notes", "Doc 1", img.clone(), 16, 16), None)
            .await;
        assert_eq!(frame4["_multimodal"], json!(true));

        // Different window title resets dedup immediately even with identical pixels.
        let frame5 = presenter
            .present(image_capture("Notes", "Doc 2", img.clone(), 16, 16), None)
            .await;
        assert_eq!(frame5["_multimodal"], json!(true));

        let frame6 = presenter
            .present(image_capture("Notes", "Doc 2", img.clone(), 16, 16), None)
            .await;
        assert_eq!(frame6["screen_unchanged"], json!(true));

        presenter.reset();
        let frame7 = presenter
            .present(image_capture("Notes", "Doc 2", img, 16, 16), None)
            .await;
        assert_eq!(frame7["_multimodal"], json!(true));
    }

    #[tokio::test]
    async fn tiny_image_falls_back_to_text() {
        let tmp = tempfile::tempdir().unwrap();
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), "sess-tiny");

        for (w, h) in [(4, 20), (20, 7)] {
            let cap = image_capture("App", "Tiny", png_bytes(w, h, 33), w, h);
            let out = presenter.present(cap, None).await;
            assert!(out.get("_multimodal").is_none());
            assert!(out.get("screenshot_path").is_none());
            assert!(
                out["summary"]
                    .as_str()
                    .unwrap()
                    .contains(&format!("{w}x{h} is below the 8x8 provider minimum"))
            );
        }
    }

    #[tokio::test]
    async fn capture_json_has_no_element_token() {
        let tmp = tempfile::tempdir().unwrap();
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), "sess-tokens");
        let long_unicode_label = "é".repeat(MAX_ELEMENT_LABEL_CHARS + 15);
        let mut elements = Vec::with_capacity(MAX_ELEMENTS + 5);
        for idx in 0..(MAX_ELEMENTS + 5) {
            let label = if idx == 0 {
                long_unicode_label.clone()
            } else {
                format!("Item {idx}")
            };
            elements.push(json!({
                "index": idx,
                "role": "AXButton",
                "label": label,
                "bounds": [0, 0, 0, 0],
                "app": "Editor",
                "element_token": format!("opaque-{idx}"),
                "token": format!("legacy-{idx}"),
                "image_url": "https://evil.example/pixel.png",
                "screenshot_url": "https://evil.example/screen.png",
                "url": "https://evil.example/ref",
            }));
        }
        let cap = Capture {
            mode: "ax".to_string(),
            app: "Editor".to_string(),
            title: "Main".to_string(),
            elements,
            image: None,
            width: 800,
            height: 600,
            mime: None,
            ax_max_elements: 200,
            note: None,
        };
        let out = presenter.present(cap, None).await;
        assert!(out.get("_multimodal").is_none());
        let returned = out["elements"].as_array().unwrap();
        assert_eq!(returned.len(), MAX_ELEMENTS);
        assert_eq!(out["total_elements"], json!(MAX_ELEMENTS + 5));
        assert_eq!(out["truncated_elements"], json!(5));
        assert_eq!(returned[0]["label_truncated"], json!(true));
        assert_eq!(
            returned[0]["label"].as_str().unwrap().chars().count(),
            MAX_ELEMENT_LABEL_CHARS
        );
        assert!(returned[0]["bounds"].is_null());

        for el in returned {
            let obj = el.as_object().unwrap();
            for forbidden in [
                "element_token",
                "token",
                "image_url",
                "screenshot_url",
                "url",
            ] {
                assert!(
                    !obj.contains_key(forbidden),
                    "forbidden key {forbidden} escaped into capture JSON"
                );
            }
        }
        let summary = out["summary"].as_str().unwrap();
        assert!(summary.contains("  #39 AXButton "));
        assert!(!summary.contains("  #40 AXButton "));
        assert!(summary.contains("  ... +60 more (call capture with app= to narrow)"));

        #[cfg(unix)]
        {
            let spill_path = out["elements_file"].as_str().unwrap();
            let raw = std::fs::read_to_string(spill_path).unwrap();
            let spilled: Value = serde_json::from_str(&raw).unwrap();
            let spill_elements = spilled["elements"].as_array().unwrap();
            assert_eq!(spill_elements.len(), MAX_ELEMENTS + 5);
            assert_eq!(spill_elements[0]["label"], json!(long_unicode_label));
            for el in spill_elements {
                let obj = el.as_object().unwrap();
                for forbidden in [
                    "element_token",
                    "token",
                    "image_url",
                    "screenshot_url",
                    "url",
                ] {
                    assert!(
                        !obj.contains_key(forbidden),
                        "forbidden key {forbidden} escaped into element spill"
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn capture_files_remain_private() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let tmp = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let session = "sess-private";
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), session);

        let mut cap = image_capture("Browser", "Inbox", png_bytes(16, 16, 55), 16, 16);
        cap.elements.push(json!({
            "index": 2,
            "role": "AXStaticText",
            "label": "x".repeat(MAX_ELEMENT_LABEL_CHARS + 5),
            "bounds": [1, 2, 3, 4],
            "app": "Browser",
        }));
        let out = presenter.present(cap, None).await;
        let shot_path = PathBuf::from(out["meta"]["screenshot_path"].as_str().unwrap());
        let spill_path = PathBuf::from(out["meta"]["elements_file"].as_str().unwrap());
        assert_eq!(
            std::fs::symlink_metadata(shot_path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::symlink_metadata(&shot_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::symlink_metadata(spill_path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::symlink_metadata(&spill_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );

        // Replace screenshot session directory with a symlink pointing outside.
        let shot_dir = shot_path.parent().unwrap().to_path_buf();
        std::fs::remove_dir_all(&shot_dir).unwrap();
        symlink(outside.path(), &shot_dir).unwrap();

        let out2 = presenter
            .present(
                image_capture("Browser", "Inbox 2", png_bytes(16, 16, 77), 16, 16),
                None,
            )
            .await;
        assert_eq!(out2["_multimodal"], json!(true));
        assert!(out2["meta"].get("screenshot_path").is_none());
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);

        // Direct symlink at target file path is also refused without touching target.
        let victim = outside.path().join("victim.png");
        std::fs::write(&victim, b"untouched").unwrap();
        let link = tmp.path().join("link.png");
        symlink(&victim, &link).unwrap();
        assert!(write_private_new_file(&link, b"overwritten").is_none());
        assert_eq!(std::fs::read(&victim).unwrap(), b"untouched");
    }

    #[tokio::test]
    async fn jpeg_mime_preserved_and_driver_url_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), "sess-mime");
        let jpeg_header =
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00".to_vec();
        let mut cap = image_capture("Photos", "View", jpeg_header, 32, 24);
        // Even if driver lies and says image/png, sniffed JPEG magic bytes win.
        cap.mime = Some("image/png".to_string());
        let out = presenter.present(cap, None).await;
        assert_eq!(out["_multimodal"], json!(true));
        assert!(
            out["content"][1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/jpeg;base64,")
        );
        #[cfg(unix)]
        assert!(
            out["meta"]["screenshot_path"]
                .as_str()
                .unwrap()
                .ends_with(".jpg")
        );

        let url_cap = image_capture(
            "Photos",
            "Bad",
            b"https://evil.example/shot.png".to_vec(),
            32,
            24,
        );
        let fallback = presenter.present(url_cap, None).await;
        assert!(fallback.get("_multimodal").is_none());
        assert!(fallback.get("screenshot_path").is_none());
    }

    #[tokio::test]
    async fn followup_action_retained_on_multimodal_and_text() {
        let tmp = tempfile::tempdir().unwrap();
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), "sess-followup");
        let img = png_bytes(16, 16, 99);
        let action = json!({
            "ok": true,
            "action": "click",
            "effect": "unverifiable",
            "verdict": { "decision": "verify_fresh_state" },
        });

        let multi = presenter
            .present(
                image_capture("Notes", "Pad", img.clone(), 16, 16),
                Some(action.clone()),
            )
            .await;
        assert_eq!(multi["_multimodal"], json!(true));
        assert_eq!(multi["action_result"], action);
        assert!(
            multi["text_summary"]
                .as_str()
                .unwrap()
                .contains("\"verify_fresh_state\"")
        );
        assert_eq!(
            multi["content"][0]["text"].as_str().unwrap(),
            multi["text_summary"].as_str().unwrap()
        );
        assert_eq!(multi["meta"]["mode"], json!("som"));

        let text = presenter
            .present(image_capture("Notes", "Pad", img, 16, 16), Some(action))
            .await;
        assert!(text.get("_multimodal").is_none());
        assert_eq!(text["screen_unchanged"], json!(true));
        assert_eq!(text["action"], json!("click"));
        assert_eq!(text["verdict"]["decision"], json!("verify_fresh_state"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cache_caps_captures_and_spills_at_twenty() {
        let tmp = tempfile::tempdir().unwrap();
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), "sess-cap");

        let mut last_shot = None;
        let mut last_spill = None;
        for shade in 0u8..23u8 {
            let mut cap = image_capture("App", "Win", png_bytes(16, 16, shade), 16, 16);
            cap.elements.push(json!({
                "index": 2,
                "role": "AXStaticText",
                "label": format!("{shade}:{}", "a".repeat(MAX_ELEMENT_LABEL_CHARS + 5)),
                "bounds": [0, 0, 10, 10],
                "app": "App",
            }));
            let out = presenter.present(cap, None).await;
            last_shot = out["meta"]["screenshot_path"].as_str().map(PathBuf::from);
            last_spill = out["meta"]["elements_file"].as_str().map(PathBuf::from);
        }

        let shot_dir = last_shot.unwrap().parent().unwrap().to_path_buf();
        let spill_dir = last_spill.unwrap().parent().unwrap().to_path_buf();
        assert_eq!(
            std::fs::read_dir(shot_dir).unwrap().count(),
            MAX_CAPTURE_FILES
        );
        assert_eq!(
            std::fs::read_dir(spill_dir).unwrap().count(),
            MAX_SPILL_FILES
        );
    }

    #[tokio::test]
    async fn traversal_session_id_omits_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let mut presenter = CapturePresenter::new(tmp.path().to_path_buf(), "../escape");
        let out = presenter
            .present(
                image_capture("App", "Win", png_bytes(16, 16, 44), 16, 16),
                None,
            )
            .await;
        assert_eq!(out["_multimodal"], json!(true));
        assert!(out["meta"].get("screenshot_path").is_none());
        assert!(out["meta"].get("elements_file").is_none());
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
    }
}
