//! Voice transcript text policy: stop phrases, Whisper hallucination
//! filtering, and draft/direct submission.
//!
//! Ports `speech/voice_mode_transcript.py`: a configured stop phrase
//! wins over the hallucination filter (so a phrase like "bye"
//! configured as a stop survives), the filter drops empty results,
//! known silence hallucinations, and repetitive thank-you/bye/ok
//! loops, and surviving text follows the configured draft/direct
//! mode (callers resolve unknown modes to direct).

/// What the terminal should do with one voice transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum VoiceText {
    /// The utterance is a stop phrase: end voice mode, never submit.
    Stop,
    /// The utterance is silence hallucination or empty: drop it.
    Ignore,
    /// Append the text to the composer draft without submitting.
    Draft(String),
    /// Submit the text as a normal typed turn.
    Submit(String),
}

/// Known Whisper silence hallucinations, in normalized form
/// (lowercase, punctuation stripped, single-spaced).
const WHISPER_HALLUCINATIONS: [&str; 11] = [
    "bye",
    "bye bye",
    "ok",
    "okay",
    "thanks",
    "thank you",
    "thank you very much",
    "thank you for watching",
    "thanks for watching",
    "the end",
    "you",
];

/// Repetition tokens of the upstream loop pattern
/// `^(?:thank you|thanks|bye|you|ok|okay|the end|[.,!\s])+$`,
/// longest first so "okay" wins over "ok".
const REPEAT_TOKENS: [&str; 7] = ["thank you", "the end", "thanks", "okay", "bye", "you", "ok"];

/// Lowercase, drop punctuation/symbols, and collapse whitespace so
/// whole-utterance comparisons ignore case and trailing punctuation.
fn normalize_for_match(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            out.extend(ch.to_lowercase());
        } else if ch.is_whitespace() {
            out.push(' ');
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True when the whole utterance equals a configured stop phrase
/// after case-folding and punctuation stripping. An empty phrase
/// list disables stop phrases entirely.
fn is_stop_phrase(text: &str, stop_phrases: &[String]) -> bool {
    let normalized = normalize_for_match(text);
    if normalized.is_empty() {
        return false;
    }
    stop_phrases.iter().any(|phrase| {
        let candidate = normalize_for_match(phrase);
        !candidate.is_empty() && candidate == normalized
    })
}

/// True when normalized text consists solely of repetitions of the
/// hallucination tokens (the upstream repetitive-loop pattern).
fn is_repetitive(normalized: &str) -> bool {
    let mut rest = normalized;
    let mut consumed_word = false;
    while !rest.is_empty() {
        let mut advanced = false;
        for token in REPEAT_TOKENS {
            let after = match rest.strip_prefix(token) {
                Some(after) if after.is_empty() || after.starts_with(' ') => after,
                _ => continue,
            };
            rest = after.trim_start();
            consumed_word = true;
            advanced = true;
            break;
        }
        if !advanced {
            return false;
        }
    }
    consumed_word
}

/// True for empty transcripts, known hallucinations, and repetitive
/// loops (upstream `is_whisper_hallucination`).
fn is_whisper_hallucination(text: &str) -> bool {
    let normalized = normalize_for_match(text);
    if normalized.is_empty() {
        return true;
    }
    if WHISPER_HALLUCINATIONS.contains(&normalized.as_str()) {
        return true;
    }
    is_repetitive(&normalized)
}

/// Classify one transcript under the configured stop phrases and
/// mode. Stop-phrase detection runs before the hallucination
/// filter; surviving text is trimmed and routed to the draft or
/// submitted directly.
pub(super) fn classify_voice_text(text: &str, stop_phrases: &[String], draft: bool) -> VoiceText {
    if is_stop_phrase(text, stop_phrases) {
        return VoiceText::Stop;
    }
    if is_whisper_hallucination(text) {
        return VoiceText::Ignore;
    }
    let trimmed = text.trim();
    if draft {
        VoiceText::Draft(trimmed.to_string())
    } else {
        VoiceText::Submit(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_text_stops_only_on_complete_phrase() {
        let stop = vec!["stop".to_string()];
        assert_eq!(classify_voice_text("Stop!", &stop, false), VoiceText::Stop);
        assert_eq!(
            classify_voice_text("stop doing that", &stop, false),
            VoiceText::Submit("stop doing that".to_string())
        );
        assert_eq!(
            classify_voice_text("Thank you. Thank you.", &stop, false),
            VoiceText::Ignore
        );
        // An empty stop list disables the stop phrase and preserves
        // the configured draft/direct behavior.
        assert_eq!(
            classify_voice_text("Stop!", &[], false),
            VoiceText::Submit("Stop!".to_string())
        );
        assert_eq!(
            classify_voice_text("Stop!", &[], true),
            VoiceText::Draft("Stop!".to_string())
        );
        assert_eq!(
            classify_voice_text("hello there", &stop, true),
            VoiceText::Draft("hello there".to_string())
        );
    }
}
