//! Message search over the current-layout word index (`messages_fts`),
//! ported from Python `_store/search.py`'s healthy-index route:
//! [`sanitize_fts5_query`] is a step-for-step port of
//! `_sanitize_fts5_query`, [`search_on_conn`] runs the shared
//! `_search_filter_clauses` predicates and the `snippet(...)` SELECT
//! shape of `_fts_match_sql` against `messages_fts`.
//!
//! Current layout only: the trigram (CJK/substring) route, the LIKE
//! fallbacks (tool-role scan, stale-index scan, any-term relaxation),
//! hit context windows, field projection, and the rebuild machinery
//! are deferred. A query the sanitized syntax still rejects (for
//! example `a OR NOT b`) matches nothing, exactly as Python answers
//! `[]` on an FTS5 syntax error.

use rusqlite::Connection;

use crate::StoreResult;

/// Longest query text honored before sanitizing (Python
/// `MAX_FTS5_QUERY_CHARS` / `MAX_SEARCH_QUERY_CHARS`).
pub const MAX_SEARCH_QUERY_CHARS: usize = 2048;

/// FTS5-special characters replaced by whitespace when unquoted
/// (Python `_FTS5_SPECIAL_CHARS`).
const FTS5_SPECIAL_CHARS: &str = "+{}():\"^@/#&|~[]<>,;!?$=\\'";

/// Hit order: backend relevance (bm25 rank, Python default), or
/// message timestamp newest/oldest first with rank breaking ties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchSort {
    #[default]
    Relevance,
    Newest,
    Oldest,
}

/// Filters shared by every search route (Python `_search_filter_clauses`
/// minus `compacted_in_session`, deferred with its superseded-original
/// predicate). Bounds apply to the owning session's `started_at`.
#[derive(Debug, Clone, Default)]
pub struct MessageSearchFilter {
    /// Keep rewound rows too (default hides rows that are neither
    /// active nor compaction-archived).
    pub include_inactive: bool,
    /// Keep only sessions of these sources; `Some(vec![])` keeps none.
    pub source_filter: Option<Vec<String>>,
    /// Drop sessions of these sources.
    pub exclude_sources: Option<Vec<String>>,
    /// Keep only these roles; `Some(vec![])` filters nothing (Python
    /// truthiness rule).
    pub role_filter: Option<Vec<String>>,
    /// Inclusive lower bound on `sessions.started_at` (epoch seconds).
    pub after_ts: Option<i64>,
    /// Exclusive upper bound on `sessions.started_at`.
    pub before_ts: Option<i64>,
    /// Keep only rows of these sessions; `Some(vec![])` keeps none.
    pub session_ids: Option<Vec<String>>,
}

/// One search hit (Python `SearchHit` core fields).
#[derive(Debug, Clone, PartialEq)]
pub struct MessageSearchHit {
    pub message_id: i64,
    pub session_id: String,
    pub role: String,
    /// Excerpt of the matched field with matches between `>>>`/`<<<`.
    pub snippet: String,
    pub timestamp: f64,
    pub tool_name: Option<String>,
    pub source: String,
    pub model: Option<String>,
    pub session_started: f64,
}

/// CJK ranges of Python `_is_cjk` (Han, kana, hangul, CJK punctuation).
fn is_cjk(cp: u32) -> bool {
    matches!(cp,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x3000..=0x303F
        | 0x3040..=0x309F
        | 0x30A0..=0x30FF
        | 0xAC00..=0xD7AF)
}

fn contains_cjk(text: &str) -> bool {
    text.chars().any(|ch| is_cjk(ch as u32))
}

/// Sanitize user input for an FTS5 `MATCH` (raw specials raise):
/// preserve paired quoted phrases, strip unmatched special characters,
/// and quote hyphenated/dotted terms so FTS5 matches them as phrases
/// (`chat-send`, `P2.2`, `my-app.config.ts`). Step-for-step port of
/// Python `_sanitize_fts5_query` (regexes hand-rolled; no `regex` dep).
pub fn sanitize_fts5_query(query: &str) -> String {
    // Cap before any processing so adversarial input stays bounded.
    let capped: String = query.chars().take(MAX_SEARCH_QUERY_CHARS).collect();

    // 1. Protect balanced quoted phrases via numbered placeholders;
    // a leftover unmatched quote becomes whitespace.
    let mut held: Vec<String> = Vec::new();
    let mut sanitized = String::with_capacity(capped.len());
    let mut chars = capped.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            let mut phrase = String::from("\"");
            let mut closed = false;
            for next in chars.by_ref() {
                phrase.push(next);
                if next == '"' {
                    closed = true;
                    break;
                }
            }
            if closed {
                sanitized.push('\u{0}');
                sanitized.push_str(&format!("Q{}", held.len()));
                sanitized.push('\u{0}');
                held.push(phrase);
            } else {
                // Unmatched quote: Python leaves it for the global
                // quote-to-space replacement; the consumed remainder
                // stays as plain text.
                sanitized.push(' ');
                sanitized.push_str(&phrase[1..]);
            }
        } else {
            sanitized.push(ch);
        }
    }

    // 2. Strip FTS5-special characters (an unquoted `TODO: fix` parses
    // as `column:term`). `%` is only spared for the CJK LIKE fallback,
    // which this route does not take — Python strips it here whenever
    // the text holds no CJK, and the word index never honours it.
    let has_cjk = contains_cjk(&sanitized);
    sanitized = sanitized
        .chars()
        .map(|ch| {
            if FTS5_SPECIAL_CHARS.contains(ch) || (ch == '%' && !has_cjk) {
                ' '
            } else {
                ch
            }
        })
        .collect();

    // 3. Collapse repeated `*` and drop a leading `*` (a prefix needs a
    // character before it; the regex also drops one after whitespace).
    let mut collapsed = String::with_capacity(sanitized.len());
    let mut prev_star = false;
    for ch in sanitized.chars() {
        if ch == '*' {
            if prev_star {
                continue;
            }
            prev_star = true;
        } else {
            prev_star = false;
        }
        collapsed.push(ch);
    }
    let mut no_leading_star = String::with_capacity(collapsed.len());
    for (idx, ch) in collapsed.chars().enumerate() {
        if ch == '*'
            && (idx == 0
                || no_leading_star
                    .chars()
                    .last()
                    .is_some_and(|p| p.is_whitespace()))
        {
            continue;
        }
        no_leading_star.push(ch);
    }
    sanitized = no_leading_star;

    // 4. Drop dangling boolean operators at start/end (syntax errors):
    // one leading and one trailing operator word of any case.
    sanitized = drop_edge_operator(sanitized.trim().to_owned());

    // 5. Quote dotted/hyphenated/underscored terms in one pass.
    sanitized = quote_joined_terms(&sanitized);

    // 6. Restore preserved quoted phrases.
    for (i, phrase) in held.iter().enumerate() {
        let placeholder = format!("\u{0}Q{i}\u{0}");
        sanitized = sanitized.replace(&placeholder, phrase);
    }
    sanitized.trim().to_owned()
}

/// Drop one leading and one trailing `AND`/`OR`/`NOT` word of any case
/// (Python step 4 regexes on the stripped string).
fn drop_edge_operator(text: String) -> String {
    fn is_operator(word: &str) -> bool {
        word.eq_ignore_ascii_case("AND")
            || word.eq_ignore_ascii_case("OR")
            || word.eq_ignore_ascii_case("NOT")
    }
    let mut out = text;
    // Leading: first whitespace-delimited word, then following spaces.
    if let Some(word_end) = out.find(|ch: char| ch.is_whitespace()) {
        if is_operator(&out[..word_end]) {
            out = out[word_end..].trim_start().to_owned();
        }
    } else if is_operator(out.trim()) {
        return String::new();
    }
    // Trailing: last word preceded by whitespace (the regex requires
    // `\s+` before it, so a lone operator word is handled above).
    if let Some(word_start) = out.rfind(|ch: char| ch.is_whitespace()) {
        let tail = &out[word_start + 1..];
        if is_operator(tail.trim()) {
            out.truncate(word_start);
        }
    }
    out
}

/// Word characters for the joined-term scan (Python `\w`).
fn is_word_char(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

/// Quote every `word([._-]word)+` run (Python step 5
/// `\b(\w+(?:[._-]\w+)+)\b` → `"\1"`). A run is a maximal sequence of
/// word-char groups joined by single `.`/`_`/`-` separators; a
/// separator not flanked by word chars on both sides ends the run.
fn quote_joined_terms(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if !is_word_char(chars[i]) {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        // Scan one maximal joined run starting at i.
        let start = i;
        let mut j = i;
        let mut groups = 0usize;
        loop {
            while j < chars.len() && is_word_char(chars[j]) {
                j += 1;
            }
            groups += 1;
            if j + 1 < chars.len()
                && matches!(chars[j], '.' | '_' | '-')
                && is_word_char(chars[j + 1])
            {
                j += 1; // consume separator, scan next group
            } else {
                break;
            }
        }
        if groups > 1 {
            out.push('"');
            out.extend(&chars[start..j]);
            out.push('"');
        } else {
            out.extend(&chars[start..j]);
        }
        i = j;
    }
    out
}

/// Run one sanitized word-index search on an open connection (shared
/// by the writer holder and the read-only door). Blank/sanitizes-to-
/// nothing queries and queries the syntax still rejects match nothing.
pub(crate) fn search_on_conn(
    conn: &Connection,
    query: &str,
    filter: &MessageSearchFilter,
    sort: SearchSort,
    limit: i64,
    offset: i64,
) -> StoreResult<Vec<MessageSearchHit>> {
    if query.trim().is_empty() {
        return Ok(Vec::new());
    }
    let sanitized = sanitize_fts5_query(query);
    if sanitized.is_empty() {
        return Ok(Vec::new());
    }

    let mut where_clauses: Vec<String> = vec!["messages_fts MATCH ?".to_owned()];
    let mut params: Vec<rusqlite::types::Value> =
        vec![rusqlite::types::Value::from(sanitized.clone())];
    if !filter.include_inactive {
        where_clauses.push("(m.active = 1 OR m.compacted = 1)".to_owned());
    }
    where_clauses.push("COALESCE(m.display_kind, '') <> 'hidden'".to_owned());
    // `IN (NULL)` keeps an empty filter list matching nothing, as
    // Python's empty-sequence rule requires (its generated `IN ()`
    // is false in SQLite for the same reason).
    let in_list = |values: &[String]| -> String {
        if values.is_empty() {
            "NULL".to_owned()
        } else {
            vec!["?"; values.len()].join(",")
        }
    };
    if let Some(sources) = &filter.source_filter {
        where_clauses.push(format!("s.source IN ({})", in_list(sources)));
        params.extend(sources.iter().cloned().map(rusqlite::types::Value::from));
    }
    if let Some(sources) = &filter.exclude_sources
        && !sources.is_empty()
    {
        where_clauses.push(format!("s.source NOT IN ({})", in_list(sources)));
        params.extend(sources.iter().cloned().map(rusqlite::types::Value::from));
    }
    if let Some(roles) = &filter.role_filter
        && !roles.is_empty()
    {
        where_clauses.push(format!("m.role IN ({})", in_list(roles)));
        params.extend(roles.iter().cloned().map(rusqlite::types::Value::from));
    }
    if let Some(after) = filter.after_ts {
        where_clauses.push("s.started_at >= ?".to_owned());
        params.push(rusqlite::types::Value::from(after));
    }
    if let Some(before) = filter.before_ts {
        where_clauses.push("s.started_at < ?".to_owned());
        params.push(rusqlite::types::Value::from(before));
    }
    if let Some(ids) = &filter.session_ids {
        where_clauses.push(format!("m.session_id IN ({})", in_list(ids)));
        params.extend(ids.iter().cloned().map(rusqlite::types::Value::from));
    }
    params.push(rusqlite::types::Value::from(limit));
    params.push(rusqlite::types::Value::from(offset.max(0)));

    let order_by = match sort {
        SearchSort::Relevance => "ORDER BY rank",
        SearchSort::Newest => "ORDER BY m.timestamp DESC, rank",
        SearchSort::Oldest => "ORDER BY m.timestamp ASC, rank",
    };
    let sql = format!(
        "SELECT m.id, m.session_id, m.role, \
         snippet(messages_fts, -1, '>>>', '<<<', '...', 40) AS snippet, \
         m.timestamp, m.tool_name, s.source, s.model, s.started_at AS session_started \
         FROM messages_fts \
         JOIN messages m ON m.id = messages_fts.rowid \
         JOIN sessions s ON s.id = m.session_id \
         WHERE {} \
         {} \
         LIMIT ? OFFSET ?",
        where_clauses.join(" AND "),
        order_by
    );
    let mut stmt = match conn.prepare(&sql) {
        Ok(stmt) => stmt,
        Err(err) if is_fts_syntax_error(&err) => return Ok(Vec::new()),
        Err(err) => return Err(err.into()),
    };
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |row| {
        Ok(MessageSearchHit {
            message_id: row.get(0)?,
            session_id: row.get(1)?,
            role: row.get(2)?,
            snippet: row.get(3)?,
            timestamp: row.get(4)?,
            tool_name: row.get(5)?,
            source: row.get(6)?,
            model: row.get(7)?,
            session_started: row.get(8)?,
        })
    });
    let rows = match rows {
        Ok(rows) => rows,
        Err(err) if is_fts_syntax_error(&err) => return Ok(Vec::new()),
        Err(err) => return Err(err.into()),
    };
    let mut out = Vec::new();
    for row in rows {
        match row {
            Ok(hit) => out.push(hit),
            Err(err) if is_fts_syntax_error(&err) => return Ok(Vec::new()),
            Err(err) => return Err(err.into()),
        }
    }
    Ok(out)
}

/// FTS5 query-syntax rejection despite sanitization (Python catches
/// the `OperationalError` and answers no matches).
fn is_fts_syntax_error(err: &rusqlite::Error) -> bool {
    err.to_string().to_lowercase().contains("fts5:")
}

impl crate::StoreHolder {
    /// Search message text over the word index (current layout; see
    /// module docs for the routes deferred). `limit < 0` is no limit,
    /// matching Python's `LIMIT -1`; a negative offset reads as 0.
    pub fn search_messages(
        &self,
        query: &str,
        filter: &MessageSearchFilter,
        sort: SearchSort,
        limit: i64,
        offset: i64,
    ) -> StoreResult<Vec<MessageSearchHit>> {
        self.with_connection(|conn| search_on_conn(conn, query, filter, sort, limit, offset))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_matches_python_steps() {
        assert_eq!(sanitize_fts5_query("quick brown"), "quick brown");
        assert_eq!(sanitize_fts5_query("  "), "");
        assert_eq!(sanitize_fts5_query("TODO: fix"), "TODO  fix");
        assert_eq!(
            sanitize_fts5_query("\"docker networking\" tls"),
            "\"docker networking\" tls"
        );
        assert_eq!(sanitize_fts5_query("chat-send"), "\"chat-send\"");
        assert_eq!(
            sanitize_fts5_query("my-app.config.ts"),
            "\"my-app.config.ts\""
        );
        assert_eq!(sanitize_fts5_query("AND quick"), "quick");
        assert_eq!(sanitize_fts5_query("quick OR"), "quick");
        assert_eq!(sanitize_fts5_query("*quick"), "quick");
        assert_eq!(sanitize_fts5_query("quick**"), "quick*");
        assert_eq!(sanitize_fts5_query("a AND"), "a");
        assert_eq!(sanitize_fts5_query("AND"), "");
        // Unmatched quote becomes whitespace; phrase text survives.
        assert_eq!(sanitize_fts5_query("say \"hi there"), "say  hi there");
    }
}
