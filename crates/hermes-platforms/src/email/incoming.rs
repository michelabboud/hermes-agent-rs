//! Inbound email sender authentication (RFC 7601/8601) and bounded MIME
//! parsing backed by `mailparse`.
//!
//! Only the **first** `Authentication-Results` header may authorize a sender,
//! its `authserv-id` must strictly match the configured receiver pin, and all
//! domain alignment checks use exact ASCII lowercased equality (no
//! parent/subdomain relaxation). `Received-SPF` is never trusted.

use super::{PLATFORM, ParsedEmail};
use crate::common::malformed;
use hermes_gateway::AdapterError;
use mailparse::{
    DispositionType, MailAddr, MailHeader, MailHeaderMap, ParsedMail, addrparse_header,
    parse_headers, parse_mail,
};

/// Maximum MIME nesting depth allowed when extracting a message body.
pub const MAX_MIME_DEPTH: usize = 16;

/// Maximum total MIME parts inspected when extracting a message body.
pub const MAX_MIME_PARTS: usize = 128;

/// Maximum decoded body size in bytes returned by [`parse_message`].
pub const MAX_BODY_TEXT_BYTES: usize = 64 * 1024;

/// Verify sender authentication using only the **first**
/// `Authentication-Results` header and a pinned `authserv-id`.
///
/// Returns the canonical ASCII-lowercased sender address when the message has
/// exactly one `From` header containing exactly one single address, the first
/// `Authentication-Results` header matches `pin`, there are no duplicate
/// `dmarc` clauses, and at least one aligned `dmarc=pass`, `spf=pass`, or
/// `dkim=pass` clause succeeds.
pub fn authenticated_sender(raw_headers: &[u8], pin: &str) -> Result<String, AdapterError> {
    let normalized_pin = normalize_pin(pin)?;
    let (headers, _) = parse_headers(raw_headers)
        .map_err(|_| malformed(PLATFORM, "failed to parse email headers"))?;
    let (from_addr, from_domain, _) = extract_single_from(&headers)?;

    let ar_header = headers
        .get_first_header("Authentication-Results")
        .ok_or_else(|| malformed(PLATFORM, "missing Authentication-Results header"))?;
    let unfolded = unfold_header_raw(ar_header.get_value_raw())?;
    let clauses = split_ar_clauses(&unfolded)?;

    let Some((prefix, rest)) = clauses.split_first() else {
        return Err(malformed(
            PLATFORM,
            "missing Authentication-Results authserv-id",
        ));
    };
    if rest.is_empty() {
        return Err(malformed(
            PLATFORM,
            "missing Authentication-Results clauses",
        ));
    }

    let prefix_tokens: Vec<&str> = prefix.split_whitespace().collect();
    let Some(&authserv_id) = prefix_tokens.first() else {
        return Err(malformed(
            PLATFORM,
            "missing Authentication-Results authserv-id",
        ));
    };
    if authserv_id.contains('"')
        || prefix_tokens.len() > 2
        || prefix_tokens
            .get(1)
            .is_some_and(|v| !v.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(malformed(
            PLATFORM,
            "invalid Authentication-Results authserv-id",
        ));
    }
    if authserv_id.to_ascii_lowercase() != normalized_pin {
        return Err(malformed(
            PLATFORM,
            "Authentication-Results authserv-id mismatch",
        ));
    }

    let mut dmarc_count = 0usize;
    let mut aligned_pass = false;

    for raw_clause in rest {
        let Some(clause) = parse_clause(raw_clause)? else {
            continue;
        };
        match clause.method.as_str() {
            "dmarc" => {
                dmarc_count += 1;
                if dmarc_count > 1 {
                    return Err(malformed(PLATFORM, "duplicate dmarc clause"));
                }
                if clause.result == "pass" && dmarc_clause_aligned(&clause.props, &from_domain) {
                    aligned_pass = true;
                }
            }
            "spf" if clause.result == "pass" && spf_clause_aligned(&clause.props, &from_domain) => {
                aligned_pass = true;
            }
            "dkim"
                if clause.result == "pass" && dkim_clause_aligned(&clause.props, &from_domain) =>
            {
                aligned_pass = true;
            }
            _ => {}
        }
    }

    if aligned_pass {
        Ok(from_addr)
    } else {
        Err(malformed(PLATFORM, "sender authentication failed"))
    }
}

/// Parse a full RFC 5322 / MIME message, re-verify its single `From` address
/// matches `expected_from`, decode standard headers, and extract the body.
///
/// Attachments are skipped, the first non-attachment `text/plain` part wins
/// over any `text/html` fallback, tree traversal is bounded by
/// [`MAX_MIME_DEPTH`] and [`MAX_MIME_PARTS`], and decoded body text is capped
/// at [`MAX_BODY_TEXT_BYTES`] on a UTF-8 character boundary.
pub fn parse_message(raw: &[u8], expected_from: &str) -> Result<ParsedEmail, AdapterError> {
    let (expected_addr, _) = canonical_address(expected_from)?;
    let parsed =
        parse_mail(raw).map_err(|_| malformed(PLATFORM, "failed to parse email message"))?;
    let (sender_addr, _, sender_name) = extract_single_from(&parsed.headers)?;
    if sender_addr != expected_addr {
        return Err(malformed(
            PLATFORM,
            "message From does not match expected sender",
        ));
    }

    let mut bodies = BodySelection::default();
    let mut visited = 0usize;
    collect_bodies(&parsed, 0, &mut visited, &mut bodies)?;
    let body = bodies
        .plain
        .or(bodies.html)
        .map(|s| truncate_utf8_bytes(s, MAX_BODY_TEXT_BYTES))
        .unwrap_or_default();

    let header_value = |name: &str| {
        parsed
            .headers
            .get_first_value(name)
            .map(|v| v.trim().to_owned())
            .unwrap_or_default()
    };

    Ok(ParsedEmail {
        sender_addr,
        sender_name,
        subject: header_value("Subject"),
        message_id: header_value("Message-ID"),
        in_reply_to: header_value("In-Reply-To"),
        date: header_value("Date"),
        body,
    })
}

fn normalize_pin(pin: &str) -> Result<String, AdapterError> {
    let trimmed = pin.trim();
    if trimmed.is_empty()
        || trimmed.chars().any(|c| {
            c.is_whitespace() || c.is_control() || matches!(c, ';' | '(' | ')' | '"' | '\\' | '=')
        })
    {
        return Err(malformed(PLATFORM, "invalid authserv-id pin"));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn is_valid_local(local: &str) -> bool {
    !local.is_empty()
        && !local.chars().any(|c| {
            c.is_whitespace() || c.is_control() || matches!(c, '<' | '>' | ',' | ';' | '"' | '\\')
        })
}

fn is_valid_domain(domain: &str) -> bool {
    !domain.is_empty()
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !domain.contains("..")
        && !domain.chars().any(|c| {
            c.is_whitespace()
                || c.is_control()
                || matches!(
                    c,
                    '<' | '>'
                        | '@'
                        | ','
                        | ';'
                        | '"'
                        | '\''
                        | '\\'
                        | '('
                        | ')'
                        | '/'
                        | ':'
                        | '='
                        | '?'
                )
        })
}

fn canonical_address(raw: &str) -> Result<(String, String), AdapterError> {
    let trimmed = raw.trim();
    let Some((local, domain)) = trimmed.split_once('@') else {
        return Err(malformed(PLATFORM, "invalid From address"));
    };
    if !is_valid_local(local) || !is_valid_domain(domain) {
        return Err(malformed(PLATFORM, "invalid From address"));
    }
    let canon_domain = domain.to_ascii_lowercase();
    let canon_addr = format!("{}@{canon_domain}", local.to_ascii_lowercase());
    Ok((canon_addr, canon_domain))
}

fn extract_domain(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let (inner, require_at) = if let Some(rest) = trimmed.strip_prefix('<') {
        (rest.strip_suffix('>')?.trim(), true)
    } else {
        (trimmed, false)
    };
    if inner.is_empty() {
        return None;
    }
    let domain = if let Some((local, domain)) = inner.split_once('@') {
        if !is_valid_local(local) {
            return None;
        }
        domain
    } else if require_at {
        return None;
    } else {
        inner
    };
    if !is_valid_domain(domain) {
        return None;
    }
    Some(domain.to_ascii_lowercase())
}

fn extract_single_from(
    headers: &[MailHeader<'_>],
) -> Result<(String, String, String), AdapterError> {
    let from_headers = headers.get_all_headers("From");
    if from_headers.len() != 1 {
        return Err(malformed(PLATFORM, "expected exactly one From header"));
    }
    let parsed = addrparse_header(from_headers[0])
        .map_err(|_| malformed(PLATFORM, "invalid From header"))?;
    let [MailAddr::Single(info)] = parsed.as_slice() else {
        return Err(malformed(
            PLATFORM,
            "expected exactly one single From address",
        ));
    };
    let (canon_addr, canon_domain) = canonical_address(&info.addr)?;
    let display_name = info
        .display_name
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_owned();
    Ok((canon_addr, canon_domain, display_name))
}

fn unfold_header_raw(raw: &[u8]) -> Result<String, AdapterError> {
    let s = std::str::from_utf8(raw)
        .map_err(|_| malformed(PLATFORM, "invalid Authentication-Results encoding"))?;
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.next() != Some('\n') || !matches!(chars.peek(), Some(' ' | '\t')) {
                    return Err(malformed(
                        PLATFORM,
                        "malformed Authentication-Results folding",
                    ));
                }
                while matches!(chars.peek(), Some(' ' | '\t')) {
                    chars.next();
                }
                out.push(' ');
            }
            '\n' => {
                if !matches!(chars.peek(), Some(' ' | '\t')) {
                    return Err(malformed(
                        PLATFORM,
                        "malformed Authentication-Results folding",
                    ));
                }
                while matches!(chars.peek(), Some(' ' | '\t')) {
                    chars.next();
                }
                out.push(' ');
            }
            '\t' => out.push('\t'),
            c if c.is_control() => {
                return Err(malformed(
                    PLATFORM,
                    "invalid control character in Authentication-Results",
                ));
            }
            c => out.push(c),
        }
    }
    Ok(out)
}

/// Split an unfolded `Authentication-Results` header value on `;` outside
/// quoted strings and nested comments, replacing comments with spaces while
/// leaving quoted strings intact for clause tokenization.
fn split_ar_clauses(input: &str) -> Result<Vec<String>, AdapterError> {
    let mut clauses = Vec::new();
    let mut current = String::new();
    let mut in_quote = false;
    let mut escaped = false;
    let mut comment_depth = 0usize;

    for c in input.chars() {
        if escaped {
            if in_quote {
                current.push(c);
            }
            escaped = false;
            continue;
        }
        if in_quote {
            if c == '\\' {
                current.push(c);
                escaped = true;
            } else {
                current.push(c);
                if c == '"' {
                    in_quote = false;
                }
            }
            continue;
        }
        if comment_depth > 0 {
            match c {
                '\\' => escaped = true,
                '(' => comment_depth += 1,
                ')' => {
                    comment_depth -= 1;
                    if comment_depth == 0 {
                        current.push(' ');
                    }
                }
                _ => {}
            }
            continue;
        }
        match c {
            '(' => comment_depth = 1,
            ')' => {
                return Err(malformed(
                    PLATFORM,
                    "malformed Authentication-Results syntax",
                ));
            }
            '"' => {
                in_quote = true;
                current.push(c);
            }
            ';' => clauses.push(std::mem::take(&mut current)),
            _ => current.push(c),
        }
    }
    if escaped || in_quote || comment_depth != 0 {
        return Err(malformed(
            PLATFORM,
            "malformed Authentication-Results syntax",
        ));
    }
    clauses.push(current);
    Ok(clauses)
}

struct ClauseWord {
    text: String,
    quoted: bool,
}

enum ClauseToken {
    Word(ClauseWord),
    Eq,
}

fn tokenize_clause(clause: &str) -> Result<Vec<ClauseToken>, AdapterError> {
    let mut tokens = Vec::new();
    let mut chars = clause.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            continue;
        }
        if c == '=' {
            tokens.push(ClauseToken::Eq);
            continue;
        }
        if c == '"' {
            let mut text = String::new();
            let mut escaped = false;
            let mut closed = false;
            for qc in chars.by_ref() {
                if escaped {
                    text.push(qc);
                    escaped = false;
                } else if qc == '\\' {
                    escaped = true;
                } else if qc == '"' {
                    closed = true;
                    break;
                } else {
                    text.push(qc);
                }
            }
            if !closed || escaped {
                return Err(malformed(
                    PLATFORM,
                    "malformed Authentication-Results syntax",
                ));
            }
            if let Some(&next) = chars.peek()
                && !next.is_whitespace()
                && next != '='
            {
                return Err(malformed(
                    PLATFORM,
                    "malformed Authentication-Results syntax",
                ));
            }
            tokens.push(ClauseToken::Word(ClauseWord { text, quoted: true }));
            continue;
        }
        let mut text = String::new();
        text.push(c);
        while let Some(&next) = chars.peek() {
            if next.is_whitespace() || next == '=' {
                break;
            }
            if next == '"' {
                return Err(malformed(
                    PLATFORM,
                    "malformed Authentication-Results syntax",
                ));
            }
            text.push(next);
            chars.next();
        }
        tokens.push(ClauseToken::Word(ClauseWord {
            text,
            quoted: false,
        }));
    }
    Ok(tokens)
}

struct ParsedClause {
    method: String,
    result: String,
    props: Vec<(String, String)>,
}

fn normalize_method(raw: &str) -> String {
    if let Some((name, ver)) = raw.split_once('/')
        && !name.is_empty()
        && !ver.is_empty()
        && ver.bytes().all(|b| b.is_ascii_digit())
    {
        return name.to_ascii_lowercase();
    }
    raw.to_ascii_lowercase()
}

fn parse_clause(clause: &str) -> Result<Option<ParsedClause>, AdapterError> {
    let tokens = tokenize_clause(clause)?;
    if tokens.is_empty() {
        return Ok(None);
    }
    if let [ClauseToken::Word(word)] = tokens.as_slice()
        && !word.quoted
        && word.text.eq_ignore_ascii_case("none")
    {
        return Ok(None);
    }
    let mut iter = tokens.into_iter();
    let Some(ClauseToken::Word(method_word)) = iter.next() else {
        return Err(malformed(
            PLATFORM,
            "malformed Authentication-Results clause",
        ));
    };
    let Some(ClauseToken::Eq) = iter.next() else {
        return Err(malformed(
            PLATFORM,
            "malformed Authentication-Results clause",
        ));
    };
    let Some(ClauseToken::Word(result_word)) = iter.next() else {
        return Err(malformed(
            PLATFORM,
            "malformed Authentication-Results clause",
        ));
    };
    if method_word.quoted || result_word.quoted {
        return Err(malformed(
            PLATFORM,
            "malformed Authentication-Results clause",
        ));
    }

    let mut props = Vec::new();
    while let Some(tok) = iter.next() {
        let ClauseToken::Word(key_word) = tok else {
            return Err(malformed(
                PLATFORM,
                "malformed Authentication-Results clause",
            ));
        };
        if key_word.quoted {
            return Err(malformed(
                PLATFORM,
                "malformed Authentication-Results clause",
            ));
        }
        let Some(ClauseToken::Eq) = iter.next() else {
            return Err(malformed(
                PLATFORM,
                "malformed Authentication-Results clause",
            ));
        };
        let Some(ClauseToken::Word(val_word)) = iter.next() else {
            return Err(malformed(
                PLATFORM,
                "malformed Authentication-Results clause",
            ));
        };
        props.push((key_word.text.to_ascii_lowercase(), val_word.text));
    }

    Ok(Some(ParsedClause {
        method: normalize_method(&method_word.text),
        result: result_word.text.to_ascii_lowercase(),
        props,
    }))
}

fn all_domains_match(values: &[&str], from_domain: &str, require_present: bool) -> bool {
    if values.is_empty() {
        return !require_present;
    }
    values
        .iter()
        .all(|v| extract_domain(v).is_some_and(|d| d == from_domain))
}

fn dmarc_clause_aligned(props: &[(String, String)], from_domain: &str) -> bool {
    let header_from: Vec<&str> = props
        .iter()
        .filter(|(k, _)| k == "header.from")
        .map(|(_, v)| v.as_str())
        .collect();
    if header_from.len() > 1 {
        return false;
    }
    all_domains_match(&header_from, from_domain, false)
}

fn spf_clause_aligned(props: &[(String, String)], from_domain: &str) -> bool {
    let envelope: Vec<&str> = props
        .iter()
        .filter(|(k, _)| matches!(k.as_str(), "smtp.mailfrom" | "smtp.from" | "envelope-from"))
        .map(|(_, v)| v.as_str())
        .collect();
    all_domains_match(&envelope, from_domain, true)
}

fn dkim_clause_aligned(props: &[(String, String)], from_domain: &str) -> bool {
    let header_d: Vec<&str> = props
        .iter()
        .filter(|(k, _)| k == "header.d")
        .map(|(_, v)| v.as_str())
        .collect();
    if !header_d.is_empty() {
        return all_domains_match(&header_d, from_domain, true);
    }
    let header_from: Vec<&str> = props
        .iter()
        .filter(|(k, _)| k == "header.from")
        .map(|(_, v)| v.as_str())
        .collect();
    all_domains_match(&header_from, from_domain, true)
}

#[derive(Default)]
struct BodySelection {
    plain: Option<String>,
    html: Option<String>,
}

fn collect_bodies(
    part: &ParsedMail<'_>,
    depth: usize,
    visited: &mut usize,
    out: &mut BodySelection,
) -> Result<(), AdapterError> {
    if depth > MAX_MIME_DEPTH {
        return Err(malformed(PLATFORM, "MIME nesting depth exceeded"));
    }
    *visited += 1;
    if *visited > MAX_MIME_PARTS {
        return Err(malformed(PLATFORM, "MIME part count exceeded"));
    }
    if part.get_content_disposition().disposition == DispositionType::Attachment {
        return Ok(());
    }
    if part.ctype.mimetype.starts_with("multipart") {
        for sub in &part.subparts {
            collect_bodies(sub, depth + 1, visited, out)?;
        }
        return Ok(());
    }
    if part.ctype.mimetype == "text/plain" && out.plain.is_none() {
        let text = part
            .get_body()
            .map_err(|_| malformed(PLATFORM, "failed to decode text/plain body"))?;
        out.plain = Some(text);
    } else if part.ctype.mimetype == "text/html" && out.plain.is_none() && out.html.is_none() {
        let text = part
            .get_body()
            .map_err(|_| malformed(PLATFORM, "failed to decode text/html body"))?;
        out.html = Some(text);
    }
    Ok(())
}

fn truncate_utf8_bytes(mut s: String, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIN: &str = "mx.receiver.test";

    fn nested_multipart(nesting: usize) -> Vec<u8> {
        let mut msg = String::from("From: alice@example.test\r\n");
        for i in 0..nesting {
            msg.push_str(&format!(
                "Content-Type: multipart/mixed; boundary=b{i:03}\r\n\r\n--b{i:03}\r\n"
            ));
        }
        msg.push_str("Content-Type: text/plain\r\n\r\nleaf\r\n");
        for i in (0..nesting).rev() {
            msg.push_str(&format!("--b{i:03}--\r\n"));
        }
        msg.into_bytes()
    }

    fn flat_multipart(leaf_count: usize) -> Vec<u8> {
        let mut msg = String::from(
            "From: alice@example.test\r\nContent-Type: multipart/mixed; boundary=mix\r\n\r\n",
        );
        for i in 0..leaf_count {
            msg.push_str(&format!(
                "--mix\r\nContent-Type: text/plain\r\n\r\npart {i}\r\n"
            ));
        }
        msg.push_str("--mix--\r\n");
        msg.into_bytes()
    }

    #[test]
    fn sender_auth_pins_first_header_and_aligned_clause() {
        // Invalid/missing pins rejected.
        let valid_dmarc = b"From: Alice <Alice@Example.Test>\r\n\
            Authentication-Results: mx.receiver.test; dmarc=pass header.from=example.test\r\n\r\n";
        for bad_pin in [
            "",
            "   ",
            "mx receiver.test",
            "mx.receiver.test;",
            "mx\nreceiver.test",
            "mx\x00test",
        ] {
            assert!(
                matches!(
                    authenticated_sender(valid_dmarc, bad_pin),
                    Err(AdapterError::Malformed { .. })
                ),
                "pin {bad_pin:?} must be rejected"
            );
        }

        // Accepted: receiver-pinned DMARC with matching or omitted header.from,
        // case-insensitive domain/pin, trimmed pin, and RFC 8601 version.
        assert_eq!(
            authenticated_sender(valid_dmarc, "  MX.RECEIVER.TEST  ").expect("dmarc match"),
            "alice@example.test"
        );
        let omitted_from = b"From: alice@example.test\r\n\
            Authentication-Results: mx.receiver.test 1; dmarc=pass\r\n\r\n";
        assert_eq!(
            authenticated_sender(omitted_from, PIN).expect("dmarc without header.from"),
            "alice@example.test"
        );

        // Accepted: exact-aligned SPF variants.
        for spf_header in [
            "spf=pass smtp.mailfrom=alice@example.test",
            "spf=pass smtp.mailfrom=<Alice@EXAMPLE.TEST>",
            "spf=pass smtp.from=example.test",
            "spf=pass envelope-from=alice@example.test",
        ] {
            let raw = format!(
                "From: alice@example.test\r\nAuthentication-Results: {PIN}; {spf_header}\r\n\r\n"
            );
            assert_eq!(
                authenticated_sender(raw.as_bytes(), PIN).expect(spf_header),
                "alice@example.test"
            );
        }

        // Accepted: exact-aligned DKIM (folded, nested comments, escaped quotes,
        // versioned method, fallback to header.from, and multiple DKIM clauses).
        let dkim_complex = b"From: alice@example.test\r\n\
            Authentication-Results: mx.receiver.test (outer (inner \\) text) end);\r\n\
            \tdkim=pass header.d=esp.test;\r\n\
            \tdkim/1=pass reason=\"quoted \\\"dmarc=fail; )\\\" value\\\\\"\r\n\
            \theader.d=EXAMPLE.TEST\r\n\r\n";
        assert_eq!(
            authenticated_sender(dkim_complex, PIN).expect("dkim complex"),
            "alice@example.test"
        );
        let dkim_fallback = b"From: alice@example.test\r\n\
            Authentication-Results: mx.receiver.test; dkim=pass header.from=example.test\r\n\r\n";
        assert_eq!(
            authenticated_sender(dkim_fallback, PIN).expect("dkim header.from fallback"),
            "alice@example.test"
        );

        // Rejected cases:
        let rejected: &[(&str, &str)] = &[
            (
                "received-spf without AR",
                "From: alice@example.test\r\nReceived-SPF: pass\r\n\r\n",
            ),
            (
                "mismatched authserv-id",
                "From: alice@example.test\r\n\
                 Authentication-Results: other.test; dmarc=pass header.from=example.test\r\n\r\n",
            ),
            (
                "quoted authserv-id",
                "From: alice@example.test\r\n\
                 Authentication-Results: \"mx.receiver.test\"; dmarc=pass\r\n\r\n",
            ),
            (
                "extra non-digit token after authserv-id",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test extra; dmarc=pass\r\n\r\n",
            ),
            (
                "second AR matches when first does not",
                "From: alice@example.test\r\n\
                 Authentication-Results: untrusted.test; dmarc=pass header.from=example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass header.from=example.test\r\n\r\n",
            ),
            (
                "second AR passes when first fails",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=fail header.from=example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass header.from=example.test\r\n\r\n",
            ),
            (
                "duplicate dmarc clauses",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; spf=pass smtp.mailfrom=example.test; dmarc=pass; dmarc=fail\r\n\r\n",
            ),
            (
                "duplicate versioned dmarc clause",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass; dmarc/1=pass\r\n\r\n",
            ),
            (
                "misaligned dmarc subdomain",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass header.from=mail.example.test\r\n\r\n",
            ),
            (
                "misaligned dmarc parent domain",
                "From: alice@mail.example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass header.from=example.test\r\n\r\n",
            ),
            (
                "duplicate header.from in dmarc",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass header.from=evil.test header.from=example.test\r\n\r\n",
            ),
            (
                "misaligned spf subdomain",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; spf=pass smtp.mailfrom=bounce.example.test\r\n\r\n",
            ),
            (
                "spf without envelope property",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; spf=pass\r\n\r\n",
            ),
            (
                "spf conflicting envelope properties",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; spf=pass smtp.mailfrom=evil.test smtp.from=example.test\r\n\r\n",
            ),
            (
                "misaligned dkim subdomain",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dkim=pass header.d=sub.example.test\r\n\r\n",
            ),
            (
                "dkim conflicting header.d",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dkim=pass header.d=evil.test header.d=example.test\r\n\r\n",
            ),
            (
                "dkim trailing dot domain mismatch",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dkim=pass header.d=example.test.\r\n\r\n",
            ),
            (
                "quoted fake dmarc=pass",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; arc=none reason=\"dmarc=pass; header.from=example.test\"\r\n\r\n",
            ),
            (
                "comment-hidden header.d",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dkim=pass (header.d=example.test)\r\n\r\n",
            ),
            (
                "quoted fake property key",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dkim=pass \"header.d\"=example.test\r\n\r\n",
            ),
            (
                "quoted standalone property",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dkim=pass \"header.d=example.test\"\r\n\r\n",
            ),
            (
                "unclosed comment",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; (oops dmarc=pass\r\n\r\n",
            ),
            (
                "unclosed quote",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dkim=pass reason=\"oops\r\n\r\n",
            ),
            (
                "stray closing paren",
                "From: alice@example.test\r\n\
                 Authentication-Results: mx.receiver.test; ) dmarc=pass\r\n\r\n",
            ),
            (
                "multi-address From",
                "From: alice@example.test, bob@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass\r\n\r\n",
            ),
            (
                "group From",
                "From: team: alice@example.test;\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass\r\n\r\n",
            ),
            (
                "duplicate From headers",
                "From: alice@example.test\r\n\
                 From: bob@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass\r\n\r\n",
            ),
            (
                "missing From",
                "Authentication-Results: mx.receiver.test; dmarc=pass\r\n\r\n",
            ),
            (
                "double-at From",
                "From: a@b@example.test\r\n\
                 Authentication-Results: mx.receiver.test; dmarc=pass\r\n\r\n",
            ),
        ];

        for (label, raw) in rejected {
            assert!(
                matches!(
                    authenticated_sender(raw.as_bytes(), PIN),
                    Err(AdapterError::Malformed { .. })
                ),
                "case {label:?} must be rejected"
            );
        }
    }

    #[test]
    fn mime_prefers_plain_body() {
        let mixed = concat!(
            "From: =?UTF-8?B?QWxpY2UgQ2Fmw6k=?= <Alice@Example.Test>\r\n",
            "Subject: =?UTF-8?Q?Caf=C3=A9_Report?=\r\n",
            "Message-ID: <m1@example.test>\r\n",
            "In-Reply-To: <m0@example.test>\r\n",
            "Date: Mon, 01 Jan 2026 00:00:00 +0000\r\n",
            "Content-Type: multipart/mixed; boundary=\"mix\"\r\n",
            "\r\n",
            "--mix\r\n",
            "Content-Type: multipart/alternative; boundary=\"alt\"\r\n",
            "\r\n",
            "--alt\r\n",
            "Content-Type: text/html; charset=utf-8\r\n",
            "\r\n",
            "<p>HTML fallback should not win</p>\r\n",
            "--alt\r\n",
            "Content-Type: text/plain; charset=utf-8\r\n",
            "Content-Transfer-Encoding: quoted-printable\r\n",
            "\r\n",
            "Plain body with Euro =E2=82=AC\r\n",
            "--alt--\r\n",
            "--mix\r\n",
            "Content-Type: text/plain; charset=utf-8\r\n",
            "Content-Disposition: attachment; filename=\"secret.txt\"\r\n",
            "\r\n",
            "ATTACHMENT_TEXT_MUST_BE_OMITTED\r\n",
            "--mix\r\n",
            "Content-Type: application/pdf\r\n",
            "Content-Disposition: attachment; filename=\"report.pdf\"\r\n",
            "Content-Transfer-Encoding: base64\r\n",
            "\r\n",
            "JVBERi0xLjQK\r\n",
            "--mix--\r\n",
        );

        let parsed = parse_message(mixed.as_bytes(), "alice@example.test").expect("parse ok");
        assert_eq!(parsed.sender_addr, "alice@example.test");
        assert_eq!(parsed.sender_name, "Alice Café");
        assert_eq!(parsed.subject, "Café Report");
        assert_eq!(parsed.message_id, "<m1@example.test>");
        assert_eq!(parsed.in_reply_to, "<m0@example.test>");
        assert_eq!(parsed.date, "Mon, 01 Jan 2026 00:00:00 +0000");
        assert_eq!(parsed.body.trim_end(), "Plain body with Euro \u{20AC}");
        assert!(!parsed.body.contains("HTML fallback"));
        assert!(!parsed.body.contains("ATTACHMENT_TEXT_MUST_BE_OMITTED"));
        assert!(!parsed.body.contains("PDF"));

        // Falls back to decoded literal text/html when plain is absent, skipping attachments.
        let html_only = concat!(
            "From: alice@example.test\r\n",
            "Content-Type: multipart/mixed; boundary=\"mix\"\r\n",
            "\r\n",
            "--mix\r\n",
            "Content-Type: text/plain; charset=utf-8\r\n",
            "Content-Disposition: attachment; filename=\"note.txt\"\r\n",
            "\r\n",
            "DO_NOT_PICK_ATTACHMENT\r\n",
            "--mix\r\n",
            "Content-Type: text/html; charset=utf-8\r\n",
            "\r\n",
            "<p>Hello <a href=\"https://example.test\">world</a></p>\r\n",
            "--mix--\r\n",
        );
        let fallback = parse_message(html_only.as_bytes(), "alice@example.test").expect("html ok");
        assert!(fallback.body.contains("<p>Hello"));
        assert!(!fallback.body.contains("DO_NOT_PICK_ATTACHMENT"));

        // Rejects mismatched expected_from.
        assert!(matches!(
            parse_message(mixed.as_bytes(), "bob@example.test"),
            Err(AdapterError::Malformed { .. })
        ));

        // Caps decoded body text on a UTF-8 character boundary.
        let mut big = "From: alice@example.test\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n"
            .to_owned();
        big.extend(std::iter::repeat_n('a', MAX_BODY_TEXT_BYTES - 1));
        big.push('\u{20AC}');
        big.push_str("tail");
        let capped = parse_message(big.as_bytes(), "alice@example.test").expect("capped ok");
        assert_eq!(capped.body.len(), MAX_BODY_TEXT_BYTES - 1);
        assert!(capped.body.bytes().all(|b| b == b'a'));

        // Enforces MAX_MIME_DEPTH (16 allowed, 17 rejected).
        assert!(parse_message(&nested_multipart(MAX_MIME_DEPTH), "alice@example.test").is_ok());
        assert!(matches!(
            parse_message(&nested_multipart(MAX_MIME_DEPTH + 1), "alice@example.test"),
            Err(AdapterError::Malformed { .. })
        ));

        // Enforces MAX_MIME_PARTS (128 total visited parts allowed, 129 rejected).
        assert!(parse_message(&flat_multipart(MAX_MIME_PARTS - 1), "alice@example.test").is_ok());
        assert!(matches!(
            parse_message(&flat_multipart(MAX_MIME_PARTS), "alice@example.test"),
            Err(AdapterError::Malformed { .. })
        ));
    }
}
