//! Fan-out result presentation: one plain sentence per adapter.
//!
//! Ports Python `bots/dm_outcome.py` (`outcome_line` / `combined_summary`)
//! onto [`FanoutOutcome`]. Python's runner records carry a `status` plus
//! free-text `reply`/`error`/`detail`; the Rust outcome is already typed,
//! so the mapping is:
//!
//! | Python status | Rust outcome | Sentence shape |
//! |---|---|---|---|
//! | settled with reply | `Delivered` | "answered" |
//! | failed (definite no-send text) | `Failed` | "never answered: why. Nothing reached them; you may resend." |
//! | failed (other) | `Failed` | "never answered: why. Do not resend blindly." |
//! | pending / queued / claimed | `TimedOut` | "never answered within the wait … do not resend" |
//! | ambiguous | `Panicked` | "never answered: why. Do not resend blindly." |
//!
//! The resend-safety rule is Python's verbatim: safe only when the reason
//! text contains `NOT sent` or `safe to resend`. A timeout is never safe
//! to resend blindly because the adapter may have delivered before its
//! bound elapsed — Python's pending verdict says the same ("still on
//! their side … do not resend").

use crate::fanout::{AdapterFailure, FanoutOutcome, FanoutReport};

/// Whether blindly resending to this outcome's adapter is safe, by the
/// Python rule: the failure text must say the message definitely did not
/// reach the recipient (`NOT sent` / `safe to resend`).
pub fn is_safe_to_resend(outcome: &FanoutOutcome) -> bool {
    match outcome {
        FanoutOutcome::Failed { error, .. } => {
            let why = failure_text(error);
            why.contains("NOT sent") || why.contains("safe to resend")
        }
        _ => false,
    }
}

fn failure_text(error: &AdapterFailure) -> String {
    match error {
        AdapterFailure::Platform { message } => message.clone(),
        AdapterFailure::Unavailable(message) => message.clone(),
        AdapterFailure::Malformed { detail } => detail.clone(),
        AdapterFailure::Unsupported {
            platform,
            operation,
        } => format!("NOT sent: unsupported operation {operation} on platform {platform}"),
    }
}

/// The one-sentence outcome for one adapter.
pub fn outcome_line(outcome: &FanoutOutcome) -> String {
    let to = outcome.platform();
    match outcome {
        FanoutOutcome::Delivered { platform, .. } => format!("{platform} answered."),
        FanoutOutcome::Failed { error, .. } => {
            let why = failure_text(error).trim().trim_end_matches('.').to_owned();
            let why = if why.is_empty() {
                "the delivery failed".to_owned()
            } else {
                why
            };
            if is_safe_to_resend(outcome) {
                format!("{to} never answered: {why}. Nothing reached them; you may resend.")
            } else {
                format!("{to} never answered: {why}. Do not resend blindly.")
            }
        }
        FanoutOutcome::TimedOut { .. } => format!(
            "{to} never answered within the wait: it has not finished. The request is still on \
             their side and its answer will NOT wake you; tell your user, do not resend."
        ),
        FanoutOutcome::Panicked { message, .. } => {
            let why = message.trim().trim_end_matches('.');
            let why = if why.is_empty() {
                "the delivery failed".to_owned()
            } else {
                why.to_owned()
            };
            format!("{to} never answered: {why}. Do not resend blindly.")
        }
    }
}

/// The fan-out join's lead line: every adapter's sentence, delivered ones
/// first (stable within each group). Mirrors Python's
/// `sorted(lines, key=lambda line: " never answered" in line)`.
///
/// An empty report yields an empty string, as in Python.
pub fn combined_summary(report: &FanoutReport) -> String {
    let mut delivered: Vec<String> = Vec::new();
    let mut unanswered: Vec<String> = Vec::new();
    for outcome in report.outcomes() {
        let line = outcome_line(outcome);
        if outcome.is_delivered() {
            delivered.push(line);
        } else {
            unanswered.push(line);
        }
    }
    delivered.extend(unanswered);
    delivered.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fanout::AdapterFailure;
    use std::time::Duration;

    fn delivered(platform: &str) -> FanoutOutcome {
        FanoutOutcome::Delivered {
            platform: platform.to_owned(),
            receipt: "r-1".to_owned(),
        }
    }

    #[test]
    fn delivered_line_says_answered() {
        assert_eq!(outcome_line(&delivered("telegram")), "telegram answered.");
    }

    #[test]
    fn failed_line_is_resend_safe_only_for_not_sent_text() {
        let safe = FanoutOutcome::Failed {
            platform: "discord".to_owned(),
            error: AdapterFailure::Platform {
                message: "NOT sent: runner did not start.".to_owned(),
            },
        };
        assert!(is_safe_to_resend(&safe));
        assert_eq!(
            outcome_line(&safe),
            "discord never answered: NOT sent: runner did not start. \
             Nothing reached them; you may resend."
        );

        let unsafe_outcome = FanoutOutcome::Failed {
            platform: "discord".to_owned(),
            error: AdapterFailure::Unavailable("gateway down".to_owned()),
        };
        assert!(!is_safe_to_resend(&unsafe_outcome));
        assert_eq!(
            outcome_line(&unsafe_outcome),
            "discord never answered: gateway down. Do not resend blindly."
        );
    }

    #[test]
    fn failed_line_defaults_empty_reason() {
        let outcome = FanoutOutcome::Failed {
            platform: "slack".to_owned(),
            error: AdapterFailure::Platform {
                message: String::new(),
            },
        };
        assert_eq!(
            outcome_line(&outcome),
            "slack never answered: the delivery failed. Do not resend blindly."
        );
    }

    #[test]
    fn timed_out_line_says_do_not_resend() {
        let outcome = FanoutOutcome::TimedOut {
            platform: "matrix".to_owned(),
            timeout: Duration::from_secs(5),
        };
        assert!(!is_safe_to_resend(&outcome));
        let line = outcome_line(&outcome);
        assert!(
            line.starts_with("matrix never answered within the wait:"),
            "{line}"
        );
        assert!(line.contains("do not resend"), "{line}");
    }

    #[test]
    fn panicked_line_names_the_failure() {
        let outcome = FanoutOutcome::Panicked {
            platform: "irc".to_owned(),
            message: "boom".to_owned(),
        };
        assert_eq!(
            outcome_line(&outcome),
            "irc never answered: boom. Do not resend blindly."
        );
    }

    #[test]
    fn combined_summary_puts_delivered_first_stably() {
        let report = FanoutReport::from_outcomes_for_test(vec![
            FanoutOutcome::Failed {
                platform: "discord".to_owned(),
                error: AdapterFailure::Unavailable("down".to_owned()),
            },
            delivered("telegram"),
            delivered("slack"),
        ]);
        assert_eq!(
            combined_summary(&report),
            "telegram answered. slack answered. \
             discord never answered: down. Do not resend blindly."
        );
    }

    #[test]
    fn combined_summary_of_empty_report_is_empty() {
        assert_eq!(combined_summary(&FanoutReport::default()), "");
    }
}
