//! Inline image previews for composer attachments (09-G13).
//!
//! [`decode_inline_image`] validates and decodes one attached
//! local file (header-first bounds, no remote fetch), and
//! [`inline_image_lines`] renders a decoded grid as Ratatui
//! half-block spans. Half-block pairing and transparency rules
//! mirror the pet renderer (`pets::downscale_half_blocks` and
//! its ANSI encoder); only the span encoding is terminal-UI
//! specific. Unavailable, unsupported, or too-small views fall
//! back to the attachment filename badge.

use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};

/// Narrower views keep the filename badge (same legibility
/// floor as the pet renderer's `UNICODE_MIN_COLS`).
const MIN_INLINE_COLS: usize = 16;

/// Cached grids shrink to this longest side so per-frame fits
/// stay cheap; the original file is never touched.
const CACHED_GRID_SIDE: u32 = 256;

/// Preview rows at most, so one attachment cannot squeeze the
/// transcript off screen.
pub(super) const INLINE_PREVIEW_MAX_ROWS: usize = 8;

/// Refuse sides above this (mirrors the pet sprite bound).
const MAX_INLINE_SIDE: u32 = 4096;

/// Refuse canvases above this pixel count (mirrors the pet
/// sprite bound).
const MAX_INLINE_PIXELS: u64 = 16_777_216;

/// Refuse attached files above this size before reading.
const MAX_INLINE_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Alpha below which a half-block half shows the terminal
/// background (mirrors the pet renderer's threshold).
const TRANSPARENT_ALPHA: u8 = 32;

/// Decoded RGBA grid, row-major.
#[derive(Clone, Debug)]
pub(super) struct RgbGrid {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Cached preview state per attached path.
pub(super) enum ImagePreview {
    /// Decode worker running.
    Pending,
    /// Decoded grid, fitted per frame.
    Ready(RgbGrid),
    /// Missing, unsupported, or over budget (badge fallback).
    Failed,
}

/// Render one decoded grid as half-block lines fitting
/// `max_cols` x `max_rows`. Empty when the view is too narrow
/// to stay legible (the caller keeps the filename badge).
pub(super) fn inline_image_lines(
    grid: &RgbGrid,
    max_cols: usize,
    max_rows: usize,
) -> Vec<Line<'static>> {
    if max_cols < MIN_INLINE_COLS || max_rows == 0 || grid.width == 0 || grid.height == 0 {
        return Vec::new();
    }
    let cells =
        if grid.width as usize <= max_cols && grid.height as usize <= max_rows.saturating_mul(2) {
            pair_pixels_exact(grid)
        } else {
            fit_cells(grid, max_cols, max_rows)
        };
    cells
        .into_iter()
        .take(max_rows)
        .map(|row| {
            Line::from(
                row.iter()
                    .map(half_block_span)
                    .collect::<Vec<Span<'static>>>(),
            )
        })
        .collect()
}

/// Exact pairing for grids that already fit: no resampling, so
/// small fixtures render pixel-identical.
fn pair_pixels_exact(grid: &RgbGrid) -> Vec<Vec<crate::pets::HalfBlock>> {
    let width = grid.width as usize;
    let height = grid.height as usize;
    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let at = (y * width + x) * 4;
        grid.pixels
            .get(at..at + 4)
            .and_then(|slice| slice.try_into().ok())
            .unwrap_or([0, 0, 0, 0])
    };
    (0..height.div_ceil(2))
        .map(|row| {
            (0..width)
                .map(|col| crate::pets::HalfBlock {
                    top: pixel(col, row * 2),
                    bottom: if row * 2 + 1 < height {
                        pixel(col, row * 2 + 1)
                    } else {
                        [0, 0, 0, 0]
                    },
                })
                .collect()
        })
        .collect()
}

/// Area-sampled fit for grids larger than the view: columns
/// honor both the width and the row budget.
fn fit_cells(grid: &RgbGrid, max_cols: usize, max_rows: usize) -> Vec<Vec<crate::pets::HalfBlock>> {
    let cols_for_rows =
        (max_rows as u64 * 2 * u64::from(grid.width) / u64::from(grid.height.max(1))) as usize;
    let cols = max_cols
        .min(grid.width as usize)
        .min(cols_for_rows.max(1))
        .max(1);
    let frame = crate::pets::PetFrame {
        width: grid.width,
        height: grid.height,
        pixels: grid.pixels.clone(),
    };
    crate::pets::downscale_half_blocks(&frame, cols as u32)
}

/// One half-block span, mirroring the pet ANSI encoder: a
/// transparent half shows the terminal background, both
/// transparent is a blank.
fn half_block_span(cell: &crate::pets::HalfBlock) -> Span<'static> {
    let [tr, tg, tb, ta] = cell.top;
    let [br, bg, bb, ba] = cell.bottom;
    if ta < TRANSPARENT_ALPHA && ba < TRANSPARENT_ALPHA {
        return Span::raw(" ".to_owned());
    }
    if ba < TRANSPARENT_ALPHA {
        return Span::styled("▀".to_owned(), Style::default().fg(Color::Rgb(tr, tg, tb)));
    }
    if ta < TRANSPARENT_ALPHA {
        return Span::styled("▄".to_owned(), Style::default().fg(Color::Rgb(br, bg, bb)));
    }
    Span::styled(
        "▀".to_owned(),
        Style::default()
            .fg(Color::Rgb(tr, tg, tb))
            .bg(Color::Rgb(br, bg, bb)),
    )
}

/// Decode one attached local image after validating file size,
/// header dimensions, and pixel budget. Never fetches remotes.
/// The cached grid shrinks to [`CACHED_GRID_SIDE`]; callers that
/// need full resolution read the file themselves.
pub(super) fn decode_inline_image(path: &std::path::Path) -> Result<RgbGrid, String> {
    let meta =
        std::fs::metadata(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("not a file: {}", path.display()));
    }
    if meta.len() > MAX_INLINE_FILE_BYTES {
        return Err(format!(
            "{} is {} bytes: files above {MAX_INLINE_FILE_BYTES} bytes are refused",
            path.display(),
            meta.len()
        ));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    // PNG header-first bounds: an absurd canvas refuses before
    // any pixel buffer exists. Other formats fall through to
    // the decoder's own validation under the file-size cap.
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])
        && let Ok((width, height)) = crate::pets::png_ihdr_dimensions(&bytes)
    {
        check_inline_bounds(width, height)?;
    }
    let (width, height, pixels) =
        hermes_browser::image_meta::decode_rgba(&bytes).map_err(|e| e.to_string())?;
    check_inline_bounds(width, height)?;
    Ok(shrink_grid(RgbGrid {
        width,
        height,
        pixels,
    }))
}

fn check_inline_bounds(width: u32, height: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("image has zero dimensions".to_owned());
    }
    if width > MAX_INLINE_SIDE || height > MAX_INLINE_SIDE {
        return Err(format!(
            "image is {width}x{height}: sides above {MAX_INLINE_SIDE}px are refused"
        ));
    }
    if u64::from(width) * u64::from(height) > MAX_INLINE_PIXELS {
        return Err(format!("image is {width}x{height}: above the pixel budget"));
    }
    Ok(())
}

/// Shrink a decoded grid to [`CACHED_GRID_SIDE`] on its longest
/// side (nearest-neighbor; already-small grids pass through
/// untouched so fixtures stay exact).
fn shrink_grid(grid: RgbGrid) -> RgbGrid {
    let longest = grid.width.max(grid.height);
    if longest <= CACHED_GRID_SIDE || grid.width == 0 || grid.height == 0 {
        return grid;
    }
    let scale = f64::from(CACHED_GRID_SIDE) / f64::from(longest);
    let width = ((f64::from(grid.width) * scale).round() as u32).max(1);
    let height = ((f64::from(grid.height) * scale).round() as u32).max(1);
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let src_x = (u64::from(x) * u64::from(grid.width) / u64::from(width)) as usize;
            let src_y = (u64::from(y) * u64::from(grid.height) / u64::from(height)) as usize;
            let at = (src_y * grid.width as usize + src_x) * 4;
            pixels.extend_from_slice(grid.pixels.get(at..at + 4).unwrap_or(&[0, 0, 0, 0]));
        }
    }
    RgbGrid {
        width,
        height,
        pixels,
    }
}
