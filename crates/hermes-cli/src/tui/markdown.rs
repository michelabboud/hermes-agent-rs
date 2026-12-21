//! Pure Markdown block formatting for assistant transcript text (09-G5).
//!
//! [`markdown_blocks`] parses one assistant message into block-level
//! [`Line`]s: fenced code (bytes and indentation preserved), ATX
//! headings, thematic breaks, bulleted/numbered/task lists, block
//! quotes, GFM tables (aligned when they fit, wrapped cells without
//! text loss when narrow), and wrapped paragraphs. Inline markers
//! reuse the transcript's `inline_styled` so marker styling stays
//! identical between the block path and the legacy per-line path.
//!
//! Display width is counted in characters, exactly like the
//! transcript's `wrap_styled`, so block output wraps at the same
//! columns as the surrounding per-line rendering.

use super::{
    DIFF_ADDED, DIFF_ADDED_WORD, DIFF_REMOVED, DIFF_REMOVED_WORD, MUTED, SYNTAX_COMMENT,
    SYNTAX_NUMBER, StyledChars, TEXT, inline_styled, spans_from_styled, styled_text, wrap_styled,
};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

/// Render one assistant message as block-level lines (no transcript
/// gutter prefixes; the caller applies those). Pure: the same text
/// and width always produce the same lines, so a growing live
/// suffix never reflows already-rendered prefix rows.
pub(super) fn markdown_blocks(text: &str, width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut out = Vec::new();
    let mut fence: Option<String> = None;
    let mut table_run: Vec<&str> = Vec::new();
    for line in text.lines() {
        if let Some(lang) = fence.clone() {
            if is_closing_fence(line) {
                fence = None;
                continue;
            }
            push_code_line(&mut out, &lang, line, width);
            continue;
        }
        if !table_run.is_empty() && !is_table_row(line) {
            flush_table_run(&mut out, &table_run, width);
            table_run.clear();
        }
        if is_table_row(line) {
            table_run.push(line);
            continue;
        }
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            fence = Some(rest.trim().to_owned());
            push_fence_label(&mut out, rest.trim(), width);
            continue;
        }
        if trimmed.is_empty() {
            out.push(Line::raw(String::new()));
            continue;
        }
        if push_heading(&mut out, trimmed, width) {
            continue;
        }
        if push_rule(&mut out, trimmed, width) {
            continue;
        }
        if push_list_item(&mut out, line, trimmed, width) {
            continue;
        }
        if let Some(quoted) = trimmed.strip_prefix('>') {
            push_quoted(&mut out, quoted.trim_start(), width);
            continue;
        }
        push_paragraph(&mut out, line, width);
    }
    if !table_run.is_empty() {
        flush_table_run(&mut out, &table_run, width);
    }
    out
}

/// A fence closes only on a bare backtick run (CommonMark: no info
/// string), so fenced content may itself contain ` ```lang ` lines.
fn is_closing_fence(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() >= 3 && trimmed.chars().all(|ch| ch == '`')
}

/// A table-row candidate: pipe-delimited with a leading pipe (after
/// at most 3 indent spaces), outside fenced code. The run only
/// renders as a table when its second row is a delimiter row;
/// otherwise the lines fall through to normal rendering.
pub(super) fn is_table_row(line: &str) -> bool {
    let indent = line.len() - line.trim_start().len();
    if indent > 3 {
        return false;
    }
    let trimmed = line.trim_start();
    trimmed.starts_with('|') && trimmed[1..].contains('|')
}

/// Split a table row into trimmed cells, dropping the empty caps
/// from leading/trailing pipes.
fn split_cells(row: &str) -> Vec<String> {
    let mut cells: Vec<String> = row.split('|').map(|cell| cell.trim().to_owned()).collect();
    if cells.first().is_some_and(|cell| cell.is_empty()) {
        cells.remove(0);
    }
    if cells.last().is_some_and(|cell| cell.is_empty()) {
        cells.pop();
    }
    cells
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Align {
    Left,
    Center,
    Right,
}

/// Parse a GFM delimiter row (`| --- | :---: | ---: |`) into
/// per-column alignment, or `None` when it is not a delimiter row.
fn parse_delimiter(row: &str) -> Option<Vec<Align>> {
    let cells = split_cells(row);
    if cells.is_empty() {
        return None;
    }
    let mut aligns = Vec::with_capacity(cells.len());
    for cell in &cells {
        let left = cell.starts_with(':');
        let right = cell.ends_with(':');
        let dashes = cell.trim_matches(':');
        if dashes.len() < 3 || !dashes.chars().all(|ch| ch == '-') {
            return None;
        }
        aligns.push(match (left, right) {
            (true, true) => Align::Center,
            (false, true) => Align::Right,
            _ => Align::Left,
        });
    }
    Some(aligns)
}

fn flush_table_run(out: &mut Vec<Line<'static>>, run: &[&str], width: usize) {
    let rows: Vec<Vec<String>> = run.iter().map(|row| split_cells(row)).collect();
    let aligns = run.get(1).and_then(|row| parse_delimiter(row));
    let Some(aligns) = aligns else {
        for line in run {
            push_paragraph(out, line, width);
        }
        return;
    };
    let body: Vec<&[String]> = rows
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != 1)
        .map(|(_, row)| row.as_slice())
        .collect();
    render_table(out, body, &aligns, width);
}

fn render_table(
    out: &mut Vec<Line<'static>>,
    rows: Vec<&[String]>,
    aligns: &[Align],
    width: usize,
) {
    if rows.is_empty() {
        return;
    }
    let cols = rows
        .iter()
        .map(|row| row.len())
        .chain(std::iter::once(aligns.len()))
        .max()
        .unwrap_or(0);
    if cols == 0 {
        return;
    }
    let mut col_widths = vec![0usize; cols];
    for row in &rows {
        for (index, cell) in row.iter().enumerate() {
            col_widths[index] = col_widths[index].max(cell.chars().count());
        }
    }
    let total: usize = col_widths.iter().sum::<usize>() + 3 * cols + 1;
    if total > width {
        render_narrow_table(out, &rows, width);
        return;
    }
    let border = Style::default().fg(MUTED);
    for (row_index, row) in rows.iter().enumerate() {
        let mut spans = vec![Span::styled("│ ".to_owned(), border)];
        for (col, col_width) in col_widths.iter().enumerate() {
            if col > 0 {
                spans.push(Span::styled(" │ ".to_owned(), border));
            }
            let cell = row.get(col).map(String::as_str).unwrap_or("");
            let align = aligns.get(col).copied().unwrap_or(Align::Left);
            let padded = pad_cell(cell, *col_width, align);
            let style = if row_index == 0 {
                Style::default().fg(TEXT).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(TEXT)
            };
            spans.extend(spans_from_styled(&inline_styled(&padded, style, TEXT)));
        }
        spans.push(Span::styled(" │".to_owned(), border));
        out.push(Line::from(spans));
        if row_index == 0 {
            let mut sep = String::from("├");
            for (col, col_width) in col_widths.iter().enumerate() {
                if col > 0 {
                    sep.push('┼');
                }
                sep.push_str(&"─".repeat(col_width + 2));
            }
            sep.push('┤');
            out.push(Line::from(Span::styled(sep, border)));
        }
    }
}

fn pad_cell(cell: &str, width: usize, align: Align) -> String {
    let len = cell.chars().count();
    if len >= width {
        return cell.to_owned();
    }
    let pad = width - len;
    match align {
        Align::Left => format!("{cell}{}", " ".repeat(pad)),
        Align::Right => format!("{}{cell}", " ".repeat(pad)),
        Align::Center => {
            let left = pad / 2;
            format!("{}{cell}{}", " ".repeat(left), " ".repeat(pad - left))
        }
    }
}

/// Too-narrow fallback: every row keeps its delimiter-separated
/// text (`cell | cell`), wrapped to fit. Nothing is dropped.
fn render_narrow_table(out: &mut Vec<Line<'static>>, rows: &[&[String]], width: usize) {
    for row in rows {
        let joined = row.join(" | ");
        push_wrapped_body(
            out,
            inline_styled(&joined, Style::default().fg(TEXT), TEXT),
            width,
        );
    }
}

fn push_wrapped_body(out: &mut Vec<Line<'static>>, body: StyledChars, width: usize) {
    for segment in wrap_styled(body, width.max(1), false) {
        out.push(Line::from(spans_from_styled(&segment)));
    }
}

fn push_paragraph(out: &mut Vec<Line<'static>>, line: &str, width: usize) {
    push_wrapped_body(
        out,
        inline_styled(line, Style::default().fg(TEXT), TEXT),
        width,
    );
}

fn push_heading(out: &mut Vec<Line<'static>>, trimmed: &str, width: usize) -> bool {
    let hashes = trimmed.chars().take_while(|ch| *ch == '#').count();
    if hashes == 0 || hashes > 6 {
        return false;
    }
    if trimmed.len() != hashes && trimmed.as_bytes().get(hashes) != Some(&b' ') {
        return false;
    }
    let content = trimmed[hashes..].trim_start();
    let heading = Style::default().fg(TEXT).add_modifier(Modifier::BOLD);
    push_wrapped_body(out, inline_styled(content, heading, TEXT), width);
    true
}

fn push_rule(out: &mut Vec<Line<'static>>, trimmed: &str, width: usize) -> bool {
    if trimmed.len() < 3 || !trimmed.chars().all(|ch| "-*_".contains(ch)) {
        return false;
    }
    let bar = "─".repeat(width.clamp(1, 36));
    out.push(Line::from(Span::styled(bar, Style::default().fg(MUTED))));
    true
}

fn push_list_item(out: &mut Vec<Line<'static>>, line: &str, trimmed: &str, width: usize) -> bool {
    let indent_len = line.len() - trimmed.len();
    let indent = " ".repeat(indent_len / 2 * 2);
    let body_style = Style::default().fg(TEXT);
    if let Some(after) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("+ "))
    {
        let (marker, content) = if let Some(rest) = after.strip_prefix("[ ] ") {
            ("☐ ", rest)
        } else if let Some(rest) = after
            .strip_prefix("[x] ")
            .or_else(|| after.strip_prefix("[X] "))
        {
            ("☑ ", rest)
        } else {
            ("• ", after)
        };
        let mut body = styled_text(&indent, Style::default());
        body.extend(styled_text(marker, Style::default().fg(MUTED)));
        body.extend(inline_styled(content, body_style, TEXT));
        push_wrapped_body(out, body, width);
        return true;
    }
    let digits: usize = trimmed.chars().take_while(|ch| ch.is_ascii_digit()).count();
    if digits > 0 && trimmed[digits..].starts_with(". ") {
        let mut body = styled_text(&indent, Style::default());
        body.extend(styled_text(
            &format!("{}. ", &trimmed[..digits]),
            Style::default().fg(MUTED),
        ));
        body.extend(inline_styled(&trimmed[digits + 2..], body_style, TEXT));
        push_wrapped_body(out, body, width);
        return true;
    }
    false
}

fn push_quoted(out: &mut Vec<Line<'static>>, content: &str, width: usize) {
    let mut body = styled_text("│ ", Style::default().fg(MUTED));
    body.extend(inline_styled(content, Style::default().fg(TEXT), TEXT));
    push_wrapped_body(out, body, width);
}

fn push_fence_label(out: &mut Vec<Line<'static>>, lang: &str, width: usize) {
    let label = if lang.is_empty() {
        "─".to_owned()
    } else {
        format!("─ {lang}")
    };
    let mut body = styled_text("  ", Style::default());
    body.extend(styled_text(&label, Style::default().fg(MUTED)));
    for segment in wrap_styled(body, width.max(1), true) {
        out.push(Line::from(spans_from_styled(&segment)));
    }
}

/// Fenced code lines keep every byte and their indentation; only
/// overlong rows hard-wrap at the width.
fn push_code_line(out: &mut Vec<Line<'static>>, lang: &str, line: &str, width: usize) {
    let style = if lang == "diff" && line.starts_with('+') {
        Style::default().fg(DIFF_ADDED_WORD).bg(DIFF_ADDED)
    } else if lang == "diff" && line.starts_with('-') {
        Style::default().fg(DIFF_REMOVED_WORD).bg(DIFF_REMOVED)
    } else if line.trim_start().starts_with("//") {
        Style::default().fg(SYNTAX_COMMENT)
    } else {
        Style::default().fg(SYNTAX_NUMBER)
    };
    let mut body = styled_text("  ", Style::default());
    body.extend(styled_text(line, style));
    for segment in wrap_styled(body, width.max(1), true) {
        out.push(Line::from(spans_from_styled(&segment)));
    }
}
