//! Exponential reconnect backoff shared by every Hermes front-end socket.
//!
//! Pure port of TypeScript `apps/shared/src/reconnect-backoff.ts`. The
//! default is full jitter: a bare exponential backoff still lets every
//! client in a fleet retry in lockstep after a gateway restart, which is
//! a reconnect storm by another name — each attempt sleeps a random
//! duration between 0 and the exponential ceiling instead. The random
//! fraction is injected (`rand01`) so the arithmetic stays pure and
//! testable; production callers pass a real RNG draw in `[0, 1)`.
//!
//! A socket that opens and dies inside [`RECONNECT_STABLE_OPEN_MS`]
//! counts as a failed attempt: resetting the ladder on every such
//! "open" redials at attempt 0 forever. Use [`is_stable_open`] to decide
//! whether an open lived long enough to reset the ladder.

/// Default delay for the first retry (attempt 0), in milliseconds.
pub const DEFAULT_BASE_DELAY_MS: u64 = 300;
/// Default ceiling on the exponential delay, in milliseconds.
pub const DEFAULT_CAP_MS: u64 = 15_000;
/// Exponent clamp keeping the arithmetic in finite territory.
pub const MAX_EXPONENT: u32 = 32;
/// A socket open shorter than this counts as a failed attempt.
pub const RECONNECT_STABLE_OPEN_MS: u64 = 5_000;

/// Options for [`reconnect_backoff_delay_ms`].
#[derive(Debug, Clone, Copy)]
pub struct ReconnectBackoffOptions {
    /// Delay for attempt 0 before jitter, in ms.
    pub base_delay_ms: u64,
    /// Ceiling on the exponential delay before jitter, in ms.
    pub cap_ms: u64,
    /// Full jitter (default) or the bare ceiling when `false`.
    pub jitter: bool,
}

impl Default for ReconnectBackoffOptions {
    fn default() -> Self {
        Self {
            base_delay_ms: DEFAULT_BASE_DELAY_MS,
            cap_ms: DEFAULT_CAP_MS,
            jitter: true,
        }
    }
}

/// True when a socket opened at `opened_at_ms` stayed up at least
/// [`RECONNECT_STABLE_OPEN_MS`] by `now_ms` (and thus may reset the
/// backoff ladder). `None` (never opened) is never stable; a clock that
/// moved backwards is not stable either.
pub fn is_stable_open(opened_at_ms: Option<u64>, now_ms: u64) -> bool {
    match opened_at_ms {
        Some(opened) => now_ms.saturating_sub(opened) >= RECONNECT_STABLE_OPEN_MS,
        None => false,
    }
}

/// The jitter ceiling for `attempt`: `min(cap, base * 2 ** min(attempt, 32))`
/// with the attempt clamped at 0 (attempt 0 is the first retry after the
/// initial failure).
pub fn backoff_ceiling_ms(attempt: i64, options: ReconnectBackoffOptions) -> u64 {
    let exponent = attempt.clamp(0, MAX_EXPONENT as i64) as u32;
    let scaled = options
        .base_delay_ms
        .saturating_mul(1u64.checked_shl(exponent).unwrap_or(u64::MAX));
    scaled.min(options.cap_ms)
}

/// Delay before reconnect `attempt`. With jitter it is
/// `rand01 * ceiling` where `rand01` is the caller's uniform draw in
/// `[0, 1)` (out-of-range or NaN draws are clamped into range); without
/// jitter it is exactly the ceiling — the deterministic ladder a
/// "reconnecting in Ns" banner renders.
pub fn reconnect_backoff_delay_ms(
    attempt: i64,
    options: ReconnectBackoffOptions,
    rand01: f64,
) -> f64 {
    let ceiling = backoff_ceiling_ms(attempt, options);
    if !options.jitter {
        return ceiling as f64;
    }
    let fraction = if rand01.is_nan() {
        0.0
    } else {
        rand01.clamp(0.0, 1.0)
    };
    fraction * ceiling as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_jitter() -> ReconnectBackoffOptions {
        ReconnectBackoffOptions {
            jitter: false,
            ..Default::default()
        }
    }

    #[test]
    fn ceiling_doubles_from_base_and_caps() {
        let options = no_jitter();
        assert_eq!(backoff_ceiling_ms(0, options), 300);
        assert_eq!(backoff_ceiling_ms(1, options), 600);
        assert_eq!(backoff_ceiling_ms(2, options), 1200);
        assert_eq!(backoff_ceiling_ms(5, options), 9600);
        // 300 * 2^6 = 19200 exceeds the 15000 cap.
        assert_eq!(backoff_ceiling_ms(6, options), 15_000);
        assert_eq!(backoff_ceiling_ms(40, options), 15_000);
    }

    #[test]
    fn negative_attempt_clamps_to_zero() {
        assert_eq!(backoff_ceiling_ms(-3, no_jitter()), 300);
    }

    #[test]
    fn jitter_scales_the_ceiling() {
        assert_eq!(
            reconnect_backoff_delay_ms(2, Default::default(), 0.5),
            600.0
        );
        assert_eq!(reconnect_backoff_delay_ms(2, Default::default(), 0.0), 0.0);
        // Out-of-range draws clamp instead of overshooting the ceiling.
        assert_eq!(
            reconnect_backoff_delay_ms(2, Default::default(), 7.5),
            1200.0
        );
        assert_eq!(reconnect_backoff_delay_ms(2, Default::default(), -1.0), 0.0);
        assert_eq!(
            reconnect_backoff_delay_ms(2, Default::default(), f64::NAN),
            0.0
        );
    }

    #[test]
    fn no_jitter_returns_ceiling_regardless_of_draw() {
        assert_eq!(reconnect_backoff_delay_ms(3, no_jitter(), 0.25), 2400.0);
    }

    #[test]
    fn custom_base_and_cap_are_honoured() {
        let options = ReconnectBackoffOptions {
            base_delay_ms: 1000,
            cap_ms: 2500,
            jitter: false,
        };
        assert_eq!(backoff_ceiling_ms(0, options), 1000);
        assert_eq!(backoff_ceiling_ms(1, options), 2000);
        assert_eq!(backoff_ceiling_ms(2, options), 2500);
    }

    #[test]
    fn stable_open_requires_full_window() {
        assert!(!is_stable_open(None, 100_000));
        assert!(!is_stable_open(Some(10_000), 14_999));
        assert!(is_stable_open(Some(10_000), 15_000));
        assert!(is_stable_open(Some(10_000), 99_000));
        // Clock moved backwards: not stable, no panic.
        assert!(!is_stable_open(Some(10_000), 5_000));
    }
}
