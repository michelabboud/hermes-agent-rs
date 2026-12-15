//! ElevenLabs voice discovery (`find_voices`): search the shared-voice
//! library (`GET /v1/shared-voices`) or the account's own voices
//! (`GET /v2/voices`) over the injected HTTP transport.
//!
//! Python semantics carried over (`tools/tts_elevenlabs_voices.py`
//! `search_voices`, `_request_params`, `_voice_row`, `_next_page`):
//! source defaults to `library`; query/page are trimmed, filters and
//! sort are lowercased; descriptions clip at 240 chars; only documented
//! voice fields are projected (labels flattened, credit fields dropped).
//! The API key travels only in the `xi-api-key` header and never in
//! errors, URLs, or logs.

use std::time::Duration;

use crate::error::{MediaError, Result};
use crate::transport::{
    HttpBody, HttpRequest, HttpResponse, HttpTransport, join_url, validate_base_url,
};

/// Stable provider name reported in results and errors.
pub const PROVIDER_NAME: &str = "elevenlabs";
/// Default ElevenLabs API base URL (no trailing `/v1` or `/v2`).
pub const DEFAULT_BASE_URL: &str = "https://api.elevenlabs.io";
/// Default discovery source (the shared-voice library).
pub const DEFAULT_SOURCE: &str = "library";
/// Account discovery source (the caller's own voices).
pub const ACCOUNT_SOURCE: &str = "account";
/// Default library sort.
pub const DEFAULT_LIBRARY_SORT: &str = "usage_character_count_1y";
/// Supported library sorts (Python `search_voices` values).
pub const LIBRARY_SORTS: [&str; 4] = [
    "usage_character_count_1y",
    "trending",
    "cloned_by_count",
    "created_date",
];
/// Default page size when the caller supplies none (or an unusable one).
pub const DEFAULT_PAGE_SIZE: u64 = 20;
/// Maximum page size sent on either source.
pub const MAX_PAGE_SIZE: u64 = 100;
/// Voice descriptions are clipped to this many characters.
pub const DESCRIPTION_LIMIT: usize = 240;
/// Per-response body cap for discovery (1 MiB).
pub const MAX_RESPONSE_BYTES: usize = 1024 * 1024;
/// Per-request timeout for discovery calls.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);

/// JSON schema for the `find_voices` search arguments. Source and sort
/// enums, the page-size bounds, and the 240-character description limit
/// mirror Python `tools/tts_elevenlabs_voices.py::FIND_VOICES_SCHEMA`.
pub fn find_voices_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "enum": ["library", "account"],
                "default": "library",
                "description": "Search the shared-voice library or the account's own voices."
            },
            "query": {
                "type": "string",
                "description": "Optional search text sent as the `search` parameter."
            },
            "page": {
                "type": "string",
                "description": "Library page number, or the account next-page cursor."
            },
            "page_size": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 20,
                "description": "Voices per page; values above 100 are clamped to 100."
            },
            "sort": {
                "type": "string",
                "enum": ["usage_character_count_1y", "trending", "cloned_by_count", "created_date"],
                "default": "usage_character_count_1y",
                "description": "Library sort order (ignored for account searches)."
            },
            "use_cases": {
                "type": "string",
                "description": "Optional library use-case filter."
            },
            "gender": {
                "type": "string",
                "enum": ["female", "male"],
                "description": "Optional library gender filter."
            },
            "language": {
                "type": "string",
                "description": "Optional library language filter."
            }
        },
        "required": []
    })
}

/// Normalize an operator base URL: validate, then strip one trailing
/// `/v1` or `/v2` component so joining `/v1/...` or `/v2/...` never
/// doubles it. A blank base falls back to [`DEFAULT_BASE_URL`].
fn normalize_base_url(base: &str) -> Result<String> {
    let effective = if base.trim().is_empty() {
        DEFAULT_BASE_URL
    } else {
        base
    };
    let validated = validate_base_url(effective)?;
    for suffix in ["/v1", "/v2"] {
        if let Some(stripped) = validated.strip_suffix(suffix) {
            return Ok(stripped.to_string());
        }
    }
    Ok(validated)
}

/// Percent-encode one query value: RFC 3986 unreserved bytes pass
/// through, everything else becomes uppercase `%XX` of its UTF-8 bytes.
fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(char::from(byte));
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Trimmed string field when present, nonblank, and a JSON string.
fn trimmed_field(obj: &serde_json::Map<String, serde_json::Value>, name: &str) -> Option<String> {
    obj.get(name)
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

/// Lowercased trimmed filter field (`sort`, `use_cases`, `gender`, `language`).
fn filter_field(obj: &serde_json::Map<String, serde_json::Value>, name: &str) -> Option<String> {
    trimmed_field(obj, name).map(|value| value.to_lowercase())
}

/// Flatten caller/vendor text before it is echoed into an error
/// or a result row: control characters become spaces and
/// whitespace runs collapse to one space.
fn flatten_text(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// [`flatten_text`] clipped for error echoes (80 characters), so a
/// hostile or huge caller value cannot flood an error detail.
fn echo_text(text: &str) -> String {
    flatten_text(text).chars().take(80).collect()
}

/// The one invalid-library-page error used for every bad library cursor.
fn invalid_library_page(page: &str) -> MediaError {
    MediaError::InvalidArgument(format!(
        "invalid library page {:?}: must be a non-negative integer",
        echo_text(page)
    ))
}

/// Parse the library page: absent/blank is page 0, numbers and numeric
/// strings parse as `u64`; anything else (including overflow) is the
/// invalid-library-page error.
fn library_page(obj: &serde_json::Map<String, serde_json::Value>) -> Result<u64> {
    match obj.get("page") {
        None | Some(serde_json::Value::Null) => Ok(0),
        Some(serde_json::Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Ok(0)
            } else {
                trimmed
                    .parse::<u64>()
                    .map_err(|_| invalid_library_page(trimmed))
            }
        }
        Some(serde_json::Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| invalid_library_page(&number.to_string())),
        Some(other) => Err(invalid_library_page(&other.to_string())),
    }
}

/// Account cursor carried by the `page` argument (or its wire name
/// `next_page_token`): a trimmed nonblank string, or a number's form.
fn account_cursor(obj: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    if let Some(cursor) = trimmed_field(obj, "page") {
        return Some(cursor);
    }
    if let Some(cursor) = trimmed_field(obj, "next_page_token") {
        return Some(cursor);
    }
    match obj.get("page") {
        Some(serde_json::Value::Number(number)) => Some(number.to_string()),
        _ => None,
    }
}

/// Page size: absent, non-numeric, or non-positive means
/// [`DEFAULT_PAGE_SIZE`]; larger values clamp to [`MAX_PAGE_SIZE`].
fn page_size(obj: &serde_json::Map<String, serde_json::Value>) -> u64 {
    let raw = match obj.get("page_size") {
        Some(serde_json::Value::Number(number)) => number
            .as_u64()
            .or_else(|| {
                number
                    .as_i64()
                    .filter(|value| *value > 0)
                    .map(|value| value as u64)
            })
            .or_else(|| {
                number
                    .as_f64()
                    .filter(|value| *value > 0.0)
                    .map(|value| value as u64)
            }),
        Some(serde_json::Value::String(text)) => text
            .trim()
            .parse::<i64>()
            .ok()
            .filter(|value| *value > 0)
            .map(|value| value as u64),
        _ => None,
    };
    match raw {
        Some(size) if size > 0 => size.min(MAX_PAGE_SIZE),
        _ => DEFAULT_PAGE_SIZE,
    }
}

/// Append one percent-encoded query parameter.
fn push_param(params: &mut Vec<String>, name: &str, value: &str) {
    params.push(format!("{name}={}", percent_encode(value)));
}

/// Project one remote voice onto the documented output fields: direct
/// string fields, flattened string labels (gender, age, accent,
/// language, use_case), and the description clipped to
/// [`DESCRIPTION_LIMIT`] characters. Credit fields, settings, and any
/// other remote keys are dropped.
fn voice_row(voice: &serde_json::Value) -> Option<serde_json::Value> {
    let object = voice.as_object()?;
    let mut out = serde_json::Map::new();
    if let Some(labels) = object.get("labels").and_then(serde_json::Value::as_object) {
        for (key, value) in labels {
            if let Some(text) = value.as_str() {
                out.insert(
                    flatten_text(key),
                    serde_json::Value::String(flatten_text(text)),
                );
            }
        }
    }
    for field in ["voice_id", "name", "category", "preview_url"] {
        if let Some(text) = object.get(field).and_then(serde_json::Value::as_str) {
            out.insert(
                field.to_string(),
                serde_json::Value::String(flatten_text(text)),
            );
        }
    }
    if let Some(text) = object
        .get("description")
        .and_then(serde_json::Value::as_str)
    {
        out.insert(
            "description".to_string(),
            serde_json::Value::String(text.chars().take(DESCRIPTION_LIMIT).collect()),
        );
    }
    Some(serde_json::Value::Object(out))
}

/// Search ElevenLabs voices. `find` must be a JSON object with optional
/// `source` (`library`/`account`), `query`, `page`, `page_size`, `sort`,
/// `use_cases`, `gender`, and `language` fields. On success returns
/// `{"success":true,"source":S,"count":N,"voices":[...],"next_page":P,
/// "configured_voice_id":V}` plus `total` when the provider reports one.
/// Remote error details are never echoed; the key is sent only as the
/// `xi-api-key` header.
pub async fn search_voices(
    transport: &dyn HttpTransport,
    base: &str,
    key: &str,
    configured_voice: Option<&str>,
    find: &serde_json::Value,
) -> Result<serde_json::Value> {
    let Some(obj) = find.as_object() else {
        return Err(MediaError::InvalidArgument(
            "find_voices arguments must be a JSON object".into(),
        ));
    };
    let base_url = normalize_base_url(base)?;
    let source = match obj.get("source") {
        None | Some(serde_json::Value::Null) => DEFAULT_SOURCE.to_string(),
        Some(serde_json::Value::String(raw)) => {
            let lowered = raw.trim().to_lowercase();
            if lowered.is_empty() {
                DEFAULT_SOURCE.to_string()
            } else if lowered == DEFAULT_SOURCE || lowered == ACCOUNT_SOURCE {
                lowered
            } else {
                return Err(MediaError::InvalidArgument(format!(
                    "invalid source {:?}: expected \"library\" or \"account\"",
                    echo_text(raw)
                )));
            }
        }
        Some(_) => {
            return Err(MediaError::InvalidArgument(
                "invalid source: expected \"library\" or \"account\"".into(),
            ));
        }
    };
    let is_account = source == ACCOUNT_SOURCE;
    let query = trimmed_field(obj, "query");
    let size = page_size(obj);

    let mut params: Vec<String> = Vec::new();
    let page_for_next: Option<u64> = if is_account {
        push_param(&mut params, "page_size", &size.to_string());
        push_param(&mut params, "include_total_count", "false");
        if let Some(search) = &query {
            push_param(&mut params, "search", search);
        }
        if let Some(cursor) = account_cursor(obj) {
            push_param(&mut params, "next_page_token", &cursor);
        }
        None
    } else {
        let page = library_page(obj)?;
        let sort = match filter_field(obj, "sort") {
            Some(sort) => {
                if !LIBRARY_SORTS.contains(&sort.as_str()) {
                    return Err(MediaError::InvalidArgument(format!(
                        "invalid library sort {:?}: expected one of {}",
                        echo_text(&sort),
                        LIBRARY_SORTS.join(", ")
                    )));
                }
                sort
            }
            None => DEFAULT_LIBRARY_SORT.to_string(),
        };
        push_param(&mut params, "page", &page.to_string());
        push_param(&mut params, "page_size", &size.to_string());
        push_param(&mut params, "sort", &sort);
        if let Some(search) = &query {
            push_param(&mut params, "search", search);
        }
        for name in ["use_cases", "gender", "language"] {
            if let Some(filter) = filter_field(obj, name) {
                push_param(&mut params, name, &filter);
            }
        }
        Some(page)
    };
    let path = if is_account {
        "/v2/voices"
    } else {
        "/v1/shared-voices"
    };
    let url = format!("{}?{}", join_url(&base_url, path), params.join("&"));

    let mut headers = vec![("accept".to_string(), "application/json".to_string())];
    let trimmed_key = key.trim();
    if !trimmed_key.is_empty() {
        headers.push(("xi-api-key".to_string(), trimmed_key.to_string()));
    }
    let request = HttpRequest {
        method: "GET".to_string(),
        url,
        headers,
        body: HttpBody::Empty,
    };
    let response: HttpResponse = tokio::time::timeout(
        REQUEST_TIMEOUT,
        transport.execute_limited(&request, MAX_RESPONSE_BYTES),
    )
    .await
    .map_err(|_| MediaError::Transport {
        provider: PROVIDER_NAME.to_string(),
        detail: format!("timed out after {}s", REQUEST_TIMEOUT.as_secs()),
    })??;
    if response.status != 200 {
        return Err(MediaError::HttpStatus {
            provider: PROVIDER_NAME.to_string(),
            status: response.status,
        });
    }
    let body: serde_json::Value = serde_json::from_slice(&response.body).map_err(|_| {
        MediaError::invalid_response(
            PROVIDER_NAME,
            "ElevenLabs voice search returned a non-JSON body",
        )
    })?;
    let Some(remote) = body.as_object() else {
        return Err(MediaError::invalid_response(
            PROVIDER_NAME,
            "ElevenLabs voice search returned an unexpected body",
        ));
    };
    let voices: Vec<serde_json::Value> = remote
        .get("voices")
        .and_then(serde_json::Value::as_array)
        .map(|rows| rows.iter().filter_map(voice_row).collect())
        .unwrap_or_default();
    let has_more = remote
        .get("has_more")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let next_page = if is_account {
        match trimmed_field(remote, "next_page_token") {
            Some(token) => serde_json::Value::String(flatten_text(&token)),
            None => serde_json::Value::Null,
        }
    } else if has_more {
        let page = page_for_next.unwrap_or(0);
        match page.checked_add(1) {
            Some(next) => serde_json::Value::String(next.to_string()),
            None => return Err(invalid_library_page(&page.to_string())),
        }
    } else {
        serde_json::Value::Null
    };
    let configured_voice_id = match configured_voice {
        Some(voice) if !voice.trim().is_empty() => {
            serde_json::Value::String(voice.trim().to_string())
        }
        _ => serde_json::Value::Null,
    };
    let count = voices.len();
    let mut out = serde_json::Map::new();
    out.insert("success".to_string(), serde_json::Value::Bool(true));
    out.insert("source".to_string(), serde_json::Value::String(source));
    out.insert("count".to_string(), serde_json::Value::Number(count.into()));
    out.insert("voices".to_string(), serde_json::Value::Array(voices));
    out.insert("next_page".to_string(), next_page);
    out.insert("configured_voice_id".to_string(), configured_voice_id);
    if let Some(total) = remote.get("total_count").filter(|value| value.is_number()) {
        out.insert("total".to_string(), total.clone());
    }
    Ok(serde_json::Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::MediaError;
    use crate::transport::fake::FakeTransport;
    use std::sync::Arc;

    /// Raw (still percent-encoded) value of one query parameter.
    fn query_param(url: &str, name: &str) -> Option<String> {
        let query = url.split_once('?')?.1;
        query.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (key == name).then(|| value.to_string())
        })
    }

    #[tokio::test]
    async fn library_defaults_and_compacts_rows() {
        let long_description = "x".repeat(300);
        let fixture = serde_json::json!({
            "voices": [{
                "voice_id": "voice12345",
                "name": "Alice",
                "category": "cloned",
                "description": long_description,
                "preview_url": "https://example.test/preview.mp3",
                "credit_rate": 1,
                "credits_per_character": 2,
                "settings": {"stability": 0.5},
                "labels": {
                    "gender": "female",
                    "age": "young",
                    "accent": "american",
                    "language": "en",
                    "use_case": "narration"
                }
            }],
            "has_more": true,
            "total_count": 9
        });
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, fixture,
        )]));
        let out = search_voices(
            &*fake,
            "https://api.elevenlabs.io",
            "test-key-secret",
            Some("configuredVoice1"),
            &serde_json::json!({}),
        )
        .await
        .unwrap();
        assert_eq!(out["success"], true);
        assert_eq!(out["source"], "library");
        assert_eq!(out["count"], 1);
        assert_eq!(out["next_page"], "1");
        assert_eq!(out["total"], 9);
        assert_eq!(out["configured_voice_id"], "configuredVoice1");
        let voice = &out["voices"][0];
        assert_eq!(voice["voice_id"], "voice12345");
        assert_eq!(voice["gender"], "female");
        assert_eq!(voice["age"], "young");
        assert!(
            voice.get("labels").is_none(),
            "labels must flatten: {voice}"
        );
        assert!(
            voice.get("credit_rate").is_none(),
            "credit_rate must be dropped: {voice}"
        );
        assert!(voice.get("credits_per_character").is_none());
        assert!(voice.get("settings").is_none());
        assert_eq!(voice["description"].as_str().unwrap().chars().count(), 240);

        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "GET");
        assert_eq!(query_param(&captured[0].url, "page").as_deref(), Some("0"));
        assert_eq!(
            query_param(&captured[0].url, "page_size").as_deref(),
            Some("20")
        );
        assert_eq!(
            query_param(&captured[0].url, "sort").as_deref(),
            Some("usage_character_count_1y")
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(name, value)| name == "xi-api-key" && value == "test-key-secret"),
            "missing xi-api-key header: {:?}",
            captured[0].headers
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(name, value)| name == "accept" && value == "application/json"),
            "missing JSON accept header: {:?}",
            captured[0].headers
        );
        assert!(
            !captured[0].url.contains("test-key-secret"),
            "key must never appear in the URL"
        );
    }

    #[tokio::test]
    async fn account_cursor_is_encoded() {
        let fixture = serde_json::json!({
            "voices": [{
                "voice_id": "voice67890",
                "name": "Bob",
                "labels": {"gender": "male"}
            }],
            "has_more": true,
            "next_page_token": "tok-2"
        });
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, fixture,
        )]));
        let find = serde_json::json!({
            "source": "account",
            "page": "a+b&c",
            "page_size": 1000
        });
        let out = search_voices(
            &*fake,
            "https://api.elevenlabs.io",
            "test-key-secret",
            None,
            &find,
        )
        .await
        .unwrap();
        assert_eq!(out["success"], true);
        assert_eq!(out["source"], "account");
        assert_eq!(out["count"], 1);
        assert_eq!(out["next_page"], "tok-2");
        assert!(out.get("total").is_none(), "account total omitted: {out}");
        assert_eq!(out["configured_voice_id"], serde_json::Value::Null);
        assert_eq!(out["voices"][0]["gender"], "male");

        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "GET");
        assert!(
            captured[0].url.contains("/v2/voices?"),
            "account path: {}",
            captured[0].url
        );
        let raw_cursor = query_param(&captured[0].url, "next_page_token")
            .expect("next_page_token parameter sent");
        assert_eq!(raw_cursor, "a%2Bb%26c");
        assert_eq!(crate::web_search::percent_decode(&raw_cursor), "a+b&c");
        assert_eq!(
            query_param(&captured[0].url, "page_size").as_deref(),
            Some("100")
        );
        assert_eq!(
            query_param(&captured[0].url, "include_total_count").as_deref(),
            Some("false")
        );

        // The same cursor is not a numeric library page: refuse locally.
        let reject_fake = Arc::new(FakeTransport::new(vec![]));
        let library_find = serde_json::json!({"page": "a+b&c"});
        let err = search_voices(
            &*reject_fake,
            "https://api.elevenlabs.io",
            "test-key-secret",
            None,
            &library_find,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, MediaError::InvalidArgument(_)),
            "expected InvalidArgument, got {err:?}"
        );
        assert!(
            err.to_string().contains("invalid library page"),
            "expected invalid-library-page error, got {err}"
        );
        assert!(reject_fake.captured().is_empty());
    }
}
