//! Matrix `formatted_body` HTML handling.
//!
//! [`sanitize_matrix_html`] is the pure allowlist sanitizer, ported from
//! the Python `_MatrixHtmlSanitizer` (`adapter_html.py`): only the Matrix
//! tag subset survives, `script`/`style` content is dropped entirely, the
//! only surviving attributes are `a[href]` (http/https/matrix/mailto and
//! relative URLs) and `code[class="language-…"]`, and every event-handler
//! or style attribute is stripped. The parsing/cleaning itself is delegated
//! to `ammonia` (a maintained HTML5 parser/sanitizer) configured to that
//! allowlist, rather than a hand-rolled scanner.
//!
//! [`text_to_formatted_html`] renders one outbound plain-text chunk as a
//! safe `formatted_body`: the text is escaped first, so no markup in it can
//! survive, and newlines become `<br>`.

use ammonia::{Builder, UrlRelative};
use std::collections::{HashMap, HashSet};

/// Tags allowed in Matrix formatted bodies (mirrors the Python allowlist).
const MATRIX_TAGS: &[&str] = &[
    "a",
    "b",
    "blockquote",
    "br",
    "code",
    "del",
    "em",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "i",
    "li",
    "ol",
    "p",
    "pre",
    "s",
    "strike",
    "strong",
    "table",
    "tbody",
    "td",
    "th",
    "thead",
    "tr",
    "ul",
];

/// URL schemes allowed on `a[href]` (mirrors the Python `_safe_url`).
const ALLOWED_URL_SCHEMES: &[&str] = &["http", "https", "matrix", "mailto"];

/// Tags whose *contents* are dropped, not just the tags (Python skips
/// `script`/`style` bodies via its skip-depth counter).
const CLEAN_CONTENT_TAGS: &[&str] = &["script", "style"];

/// Sanitize untrusted (or Markdown-converted) HTML into a Matrix-safe
/// `formatted_body`. Never panics; malformed HTML is normalised by the
/// underlying HTML5 parser.
pub fn sanitize_matrix_html(html: &str) -> String {
    let tags: HashSet<&str> = MATRIX_TAGS.iter().copied().collect();
    let clean_content_tags: HashSet<&str> = CLEAN_CONTENT_TAGS.iter().copied().collect();
    let url_schemes: HashSet<&str> = ALLOWED_URL_SCHEMES.iter().copied().collect();
    let mut tag_attributes: HashMap<&str, HashSet<&str>> = HashMap::new();
    tag_attributes.insert("a", HashSet::from(["href"]));
    tag_attributes.insert("code", HashSet::from(["class"]));

    let mut builder = Builder::empty();
    builder
        .tags(tags)
        .clean_content_tags(clean_content_tags)
        .tag_attributes(tag_attributes)
        .url_schemes(url_schemes)
        // Python passes scheme-less hrefs through unchanged.
        .url_relative(UrlRelative::PassThrough)
        .link_rel(None)
        .strip_comments(true)
        .attribute_filter(|element, attribute, value| {
            if element == "code" && attribute == "class" {
                // Python: keep only `language-[A-Za-z0-9_+.-]{1,64}`.
                valid_language_class(value).then_some(std::borrow::Cow::Borrowed(value))
            } else {
                Some(std::borrow::Cow::Borrowed(value))
            }
        });
    builder.clean(html).to_string()
}

/// `language-` + 1..=64 chars of `[A-Za-z0-9_+.-]` (Python's regex).
fn valid_language_class(value: &str) -> bool {
    let Some(lang) = value.strip_prefix("language-") else {
        return false;
    };
    !lang.is_empty()
        && lang.len() <= 64
        && lang
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'+' | b'.' | b'-'))
}

/// Escape plain text for use as a Matrix `formatted_body`, turning
/// newlines into `<br>` line breaks. The input is treated as text, never
/// as HTML: any markup in it is escaped, not interpreted.
pub fn text_to_formatted_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '\n' => out.push_str("<br>\n"),
            '\r' => {}
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clean(html: &str) -> String {
        sanitize_matrix_html(html)
    }

    #[test]
    fn keeps_allowed_markup() {
        assert_eq!(
            clean("<p>Hello <b>world</b></p>"),
            "<p>Hello <b>world</b></p>"
        );
        assert_eq!(
            clean("<ul><li>one</li><li>two</li></ul>"),
            "<ul><li>one</li><li>two</li></ul>"
        );
        assert_eq!(
            clean(r#"<a href="https://example.org">link</a>"#),
            r#"<a href="https://example.org">link</a>"#
        );
        assert_eq!(
            clean(r#"<code class="language-rust">fn main() {}</code>"#),
            r#"<code class="language-rust">fn main() {}</code>"#
        );
        assert_eq!(
            clean("<blockquote><p>quoted</p></blockquote>"),
            "<blockquote><p>quoted</p></blockquote>"
        );
    }

    #[test]
    fn strips_script_and_style_with_contents() {
        assert_eq!(clean("<script>alert(1)</script>hello"), "hello");
        assert_eq!(clean("a<style>body{color:red}</style>b"), "ab");
        assert_eq!(clean("<SCRIPT SRC=x>evil()</SCRIPT>ok"), "ok");
        assert_eq!(clean("<p>x</p><script>unclosed"), "<p>x</p>");
        // HTML5 raw-text parsing: the first `</script>` closes the element
        // (scripts do not nest), so `y` is ordinary text. Python's
        // skip-depth counter yields "z" here; both are safe (no script
        // survives), and the HTML5 behaviour is the correct parse.
        assert_eq!(clean("<script><script>x</script>y</script>z"), "yz");
    }

    #[test]
    fn strips_event_handlers_and_other_attributes() {
        assert_eq!(clean(r#"<p onclick="evil()">hi</p>"#), "<p>hi</p>");
        assert_eq!(clean(r#"<b onmouseover='x'>bold</b>"#), "<b>bold</b>");
        assert_eq!(
            clean(r#"<a href="https://e.org" onclick="evil()">x</a>"#),
            r#"<a href="https://e.org">x</a>"#
        );
        assert_eq!(clean(r#"<p style="color:red">styled</p>"#), "<p>styled</p>");
        assert_eq!(clean(r#"<p id="x" class="y">attrs</p>"#), "<p>attrs</p>");
        assert_eq!(clean(r#"<img src="x" onerror="evil()">after"#), "after");
    }

    #[test]
    fn strips_dangerous_url_schemes() {
        for bad in [
            r#"<a href="javascript:alert(1)">x</a>"#,
            r#"<a href="JaVaScRiPt:alert(1)">x</a>"#,
            r#"<a href="data:text/html,<b>x</b>">x</a>"#,
            r#"<a href="vbscript:x">x</a>"#,
            r#"<a href="file:///etc/passwd">x</a>"#,
        ] {
            let out = clean(bad);
            assert!(!out.contains("href"), "{bad} -> {out}");
            assert!(out.contains(">x</a>"), "{bad} -> {out}");
        }
    }

    #[test]
    fn keeps_allowed_url_schemes_and_relative() {
        for good in [
            "https://example.org/a?b=1&amp;c=2",
            "http://e.org",
            "matrix:r/example.org",
            "mailto:a@b.org",
            "/relative/path",
            "#fragment",
        ] {
            let html = format!(r#"<a href="{good}">x</a>"#);
            let out = clean(&html);
            assert!(out.contains("href="), "{good} -> {out}");
        }
    }

    #[test]
    fn drops_non_allowlisted_tags_but_keeps_text() {
        assert_eq!(clean("<div><span>text</span></div>"), "text");
        assert_eq!(
            clean("<iframe src='https://evil'>fallback</iframe>tail"),
            "fallbacktail"
        );
        assert_eq!(clean("<form action='/x'><input value='v'>go</form>"), "go");
        assert_eq!(clean("<h7>seven</h7>"), "seven");
    }

    #[test]
    fn filters_code_class_to_language_only() {
        assert_eq!(
            clean(r#"<code class="not-language">x</code>"#),
            "<code>x</code>"
        );
        assert_eq!(
            clean(r#"<code class="language-">x</code>"#),
            "<code>x</code>"
        );
        assert_eq!(
            clean(r#"<code class="language-c++">x</code>"#),
            r#"<code class="language-c++">x</code>"#
        );
        let long = format!(r#"<code class="language-{}">x</code>"#, "a".repeat(65));
        assert_eq!(clean(&long), "<code>x</code>");
        let ok64 = format!(r#"<code class="language-{}">x</code>"#, "a".repeat(64));
        assert!(
            clean(&ok64).contains("language-"),
            "64-char language kept: {}",
            clean(&ok64)
        );
    }

    #[test]
    fn handles_nested_and_malformed_html_without_panic() {
        for nasty in [
            "<p><b>unclosed",
            "</p></b>stray closers",
            "<<<>>>",
            "<a href=>x</a>",
            "<a href=\"unterminated>x</a>",
            "<scr<script>ipt>alert(1)</scr</script>ipt>",
            "<svg><script>alert(1)</script></svg>after",
            "<math><mi//xlink:href=\"data:,x\" //>y</math>after",
            "<!-- comment --><p>real</p>",
            "<p/title=x>weird</p>",
            "\u{0}null\x01bytes",
            "<>".repeat(500).as_str(),
            "<b>".repeat(2000).as_str(),
        ] {
            let out = clean(nasty);
            let lower = out.to_ascii_lowercase();
            assert!(
                !lower.contains("<script"),
                "script tag leaked for {nasty:?}: {out}"
            );
            assert!(
                !lower.contains("onclick"),
                "handler leaked for {nasty:?}: {out}"
            );
            assert!(
                !lower.contains("onerror"),
                "handler leaked for {nasty:?}: {out}"
            );
            assert!(
                !lower.contains("javascript:"),
                "js url leaked for {nasty:?}: {out}"
            );
        }
    }

    #[test]
    fn escaped_text_survives_sanitizer() {
        let formatted = text_to_formatted_html("<script>alert(1)</script> & \"quotes\"");
        let out = clean(&formatted);
        assert!(
            !out.contains("<script"),
            "escaped script must stay text: {out}"
        );
        assert!(out.contains("&lt;script&gt;"), "{out}");
    }

    #[test]
    fn text_to_formatted_html_escapes_and_breaks_lines() {
        assert_eq!(
            text_to_formatted_html("a<b>&\"'"),
            "a&lt;b&gt;&amp;&quot;&#39;"
        );
        assert_eq!(text_to_formatted_html("line1\nline2"), "line1<br>\nline2");
        assert_eq!(text_to_formatted_html(""), "");
        assert_eq!(text_to_formatted_html("\r\n"), "<br>\n");
        // Already-markup input is text, not HTML.
        assert_eq!(
            text_to_formatted_html("<b>not bold</b>"),
            "&lt;b&gt;not bold&lt;/b&gt;"
        );
    }
}
