//! Byte-level RFB client→server gate for the bot-desktop bridge.
//!
//! Pure port of Python `bots/desktop/rfb_filter.py`. noVNC's `viewOnly`
//! is a UI hint; anyone holding the socket could inject input, so the
//! bridge parses the client stream and forwards only non-input messages
//! from viewers that do not hold the lease. RFB messages do not align
//! with WebSocket frames, so this is a stateful stream parser fed
//! arbitrary chunks (RFC 6143 §7.5 layouts; TigerVNC EnableContinuousUpdates
//! 150, Fence 248 and SetDesktopSize 251 are framed too).
//!
//! Xvnc runs `-SecurityTypes None`, so the handshake is fixed-size:
//! 12-byte version, 1-byte security choice, then `ClientInit` (1 byte).
//! The filter forces the ClientInit shared flag so a human viewer never
//! disconnects the agent's watcher (Xvnc also runs `-AlwaysShared`; belt
//! and braces at zero cost).
//!
//! Python raises `ValueError` on an oversized cut-text or an unknown
//! message type; the bridge then drops the stream. Here the same faults
//! return [`RfbError`] and poison the filter: every later [`feed`] also
//! fails, because without framing the rest of the stream cannot be
//! trusted to hide no input message behind an unframeable one.

/// Input message types (RFC 6143 / TigerVNC / QEMU): KeyEvent (4),
/// PointerEvent (5), ClientCutText (6), SetDesktopSize (251),
/// QEMU Extended KeyEvent (255).
pub const INPUT_TYPES: [u8; 5] = [4, 5, 6, 251, 255];

/// TigerVNC's default MaxCutText; the launcher passes the same value as
/// `-MaxCutText` so Xvnc and the bridge agree (keep the two in sync).
pub const MAX_CUT_TEXT: usize = 256 * 1024;

const TYPE_SET_PIXEL_FORMAT: u8 = 0;
const TYPE_FRAMEBUFFER_UPDATE_REQUEST: u8 = 3;
const TYPE_KEY_EVENT: u8 = 4;
const TYPE_POINTER_EVENT: u8 = 5;
const TYPE_SET_ENCODINGS: u8 = 2;
const TYPE_CLIENT_CUT_TEXT: u8 = 6;
const TYPE_ENABLE_CONTINUOUS_UPDATES: u8 = 150;
const TYPE_FENCE: u8 = 248;
const TYPE_SET_DESKTOP_SIZE: u8 = 251;
const TYPE_QEMU_EXTENDED_KEY_EVENT: u8 = 255;

/// Fixed-length client messages: total length including the type byte.
fn fixed_length(ty: u8) -> Option<usize> {
    match ty {
        TYPE_SET_PIXEL_FORMAT => Some(20),
        TYPE_FRAMEBUFFER_UPDATE_REQUEST => Some(10),
        TYPE_KEY_EVENT => Some(8),
        TYPE_POINTER_EVENT => Some(6),
        TYPE_ENABLE_CONTINUOUS_UPDATES => Some(10),
        TYPE_QEMU_EXTENDED_KEY_EVENT => Some(12),
        _ => None,
    }
}

/// Why the RFB stream could not be filtered safely.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RfbError {
    /// ClientCutText declared length magnitude exceeds [`MAX_CUT_TEXT`].
    #[error("clipboard message too large")]
    ClipboardTooLarge,
    /// Unknown client message type that cannot be framed.
    #[error("unknown RFB client message type {0}")]
    UnknownMessageType(u8),
    /// The filter already failed; the stream must be dropped.
    #[error("RFB filter has failed; stream must be dropped")]
    Failed,
}

/// Stateful RFB client→server filter. `allow_input` is consulted per
/// message, so a lease flip mid-stream applies to the very next key or
/// pointer event — pass a closure reading the current lease.
pub struct RfbClientFilter<F: FnMut() -> bool> {
    allow_input: F,
    buf: Vec<u8>,
    handshake_left: usize,
    failed: bool,
}

impl<F: FnMut() -> bool> RfbClientFilter<F> {
    /// New filter at the start of the fixed-size handshake
    /// (12-byte version + 1-byte security choice + 1-byte ClientInit).
    pub fn new(allow_input: F) -> Self {
        Self {
            allow_input,
            buf: Vec::new(),
            handshake_left: 12 + 1 + 1,
            failed: false,
        }
    }

    /// Whether a previous fault poisoned this filter.
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Feed one arbitrary chunk of the client stream; returns the bytes
    /// allowed to reach Xvnc. Malformed framing returns [`RfbError`]
    /// (never panics) and poisons the filter.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<u8>, RfbError> {
        if self.failed {
            return Err(RfbError::Failed);
        }
        self.buf.extend_from_slice(chunk);
        let mut out: Vec<u8> = Vec::new();

        if self.handshake_left > 0 {
            let take = self.handshake_left.min(self.buf.len());
            if take > 0 {
                let mut head: Vec<u8> = self.buf.drain(..take).collect();
                // ClientInit shared-flag: force shared (see module docs).
                if self.handshake_left - take == 0
                    && let Some(last) = head.last_mut()
                {
                    *last = 0x01;
                }
                out.extend_from_slice(&head);
                self.handshake_left -= take;
            }
            if self.handshake_left > 0 {
                return Ok(out);
            }
        }

        while let Some(length) = self.message_length() {
            let length = match length {
                Ok(length) => length,
                Err(error) => {
                    self.failed = true;
                    return Err(error);
                }
            };
            if self.buf.len() < length {
                break;
            }
            let msg: Vec<u8> = self.buf.drain(..length).collect();
            if INPUT_TYPES.contains(&msg[0]) && !(self.allow_input)() {
                continue;
            }
            out.extend_from_slice(&msg);
        }
        Ok(out)
    }

    /// Framed length of the message at the head of the buffer, or `None`
    /// when more bytes are needed to know it.
    fn message_length(&self) -> Option<Result<usize, RfbError>> {
        let ty = *self.buf.first()?;
        if let Some(length) = fixed_length(ty) {
            return Some(Ok(length));
        }
        match ty {
            TYPE_SET_ENCODINGS => {
                if self.buf.len() < 4 {
                    return None;
                }
                let n = u16::from_be_bytes([self.buf[2], self.buf[3]]) as usize;
                Some(Ok(4 + 4 * n))
            }
            TYPE_CLIENT_CUT_TEXT => {
                if self.buf.len() < 8 {
                    return None;
                }
                let n = i32::from_be_bytes([self.buf[4], self.buf[5], self.buf[6], self.buf[7]]);
                // Extended clipboard (RFB 3.8 + TigerVNC): negative
                // length, |n| bytes follow. Magnitude is capped exactly
                // like Python's abs() check (i32::MIN magnitude 2^31
                // exceeds the cap, so the cast is safe after the check
                // via i64 widening).
                let magnitude = (n as i64).abs();
                if magnitude > MAX_CUT_TEXT as i64 {
                    return Some(Err(RfbError::ClipboardTooLarge));
                }
                Some(Ok(8 + magnitude as usize))
            }
            TYPE_FENCE => {
                if self.buf.len() < 9 {
                    return None;
                }
                Some(Ok(9 + self.buf[8] as usize))
            }
            TYPE_SET_DESKTOP_SIZE => {
                if self.buf.len() < 8 {
                    return None;
                }
                Some(Ok(8 + 16 * self.buf[6] as usize))
            }
            // Unknown client message: cannot be framed, and forwarding
            // blind would let an input message hide behind it. Drop the
            // rest of the stream; the viewer reconnects.
            other => Some(Err(RfbError::UnknownMessageType(other))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handshake() -> Vec<u8> {
        let mut v = b"RFB 003.008\x00".to_vec();
        v.push(1); // security choice: None
        v.push(0); // ClientInit shared flag (filter must force to 1)
        v
    }

    fn filter(allowing: bool) -> RfbClientFilter<impl FnMut() -> bool> {
        RfbClientFilter::new(move || allowing)
    }

    #[test]
    fn handshake_forces_shared_flag_and_passes_through() {
        let mut f = filter(false);
        let out = f.feed(&handshake()).expect("feed");
        assert_eq!(out.len(), 14);
        assert_eq!(&out[..13], b"RFB 003.008\x00\x01");
        assert_eq!(out[13], 0x01);
    }

    #[test]
    fn handshake_split_across_chunks_still_forces_shared() {
        let mut f = filter(false);
        let hs = handshake();
        let mut out = Vec::new();
        for chunk in hs.chunks(3) {
            out.extend(f.feed(chunk).expect("feed"));
        }
        assert_eq!(out.len(), 14);
        assert_eq!(out[13], 0x01);
        assert_eq!(&out[..13], &hs[..13]);
    }

    #[test]
    fn input_messages_dropped_for_non_holders_kept_for_holders() {
        // KeyEvent: type 4, fixed 8 bytes. PointerEvent: type 5, 6 bytes.
        let key = [4u8, 1, 0, 0, 0x61, 0, 0, 0];
        let pointer = [5u8, 0, 0, 1, 0, 2];

        let mut both = key.to_vec();
        both.extend_from_slice(&pointer);

        let mut f = filter(false);
        f.feed(&handshake()).expect("hs");
        let out = f.feed(&both).expect("feed");
        assert!(out.is_empty(), "non-holder input must be dropped");

        let mut f = filter(true);
        f.feed(&handshake()).expect("hs");
        let out = f.feed(&both).expect("feed");
        assert_eq!(out.len(), 14);
    }

    #[test]
    fn non_input_messages_pass_for_non_holders() {
        // FramebufferUpdateRequest: type 3, fixed 10 bytes.
        let req = [3u8, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut f = filter(false);
        f.feed(&handshake()).expect("hs");
        assert_eq!(f.feed(&req).expect("feed"), req);
    }

    #[test]
    fn lease_flip_applies_to_next_message() {
        let key = [4u8, 1, 0, 0, 0x61, 0, 0, 0];
        // The allow_input closure is consulted per message: first key
        // denied, second allowed, on the same stream.
        let mut calls = 0usize;
        let mut f2 = RfbClientFilter::new(move || {
            calls += 1;
            calls > 1
        });
        f2.feed(&handshake()).expect("hs");
        assert!(
            f2.feed(&key).expect("feed").is_empty(),
            "first consult denies"
        );
        assert_eq!(
            f2.feed(&key).expect("feed").len(),
            8,
            "second consult allows"
        );
    }

    #[test]
    fn set_encodings_and_fence_are_framed() {
        let mut f = filter(false);
        f.feed(&handshake()).expect("hs");
        // SetEncodings: type 2, pad, u16 count=2, then 8 bytes.
        let mut msg = vec![2u8, 0, 0, 2];
        msg.extend([0u8; 8]);
        assert_eq!(f.feed(&msg[..5]).expect("partial"), Vec::<u8>::new());
        assert_eq!(f.feed(&msg[5..]).expect("rest"), msg);
        // Fence: type 248, 7 bytes, trailing payload-length byte = 3.
        let mut fence = vec![248u8, 0, 0, 0, 0, 0, 0, 0, 3];
        fence.extend([9u8; 3]);
        assert_eq!(f.feed(&fence).expect("fence"), fence);
    }

    #[test]
    fn cut_text_is_input_and_capped() {
        let payload = b"hello clipboard";
        let mut msg = vec![6u8, 0, 0, 0];
        msg.extend((payload.len() as i32).to_be_bytes());
        msg.extend(payload);

        let mut f = filter(false);
        f.feed(&handshake()).expect("hs");
        assert!(f.feed(&msg).expect("feed").is_empty(), "cut text is input");

        let mut f = filter(true);
        f.feed(&handshake()).expect("hs");
        assert_eq!(f.feed(&msg).expect("feed"), msg);

        // Oversized declared length: error, and the filter is poisoned.
        let mut big = vec![6u8, 0, 0, 0];
        big.extend(((MAX_CUT_TEXT + 1) as i32).to_be_bytes());
        let err = f.feed(&big).expect_err("oversized");
        assert_eq!(err, RfbError::ClipboardTooLarge);
        assert!(f.is_failed());
        assert_eq!(f.feed(&msg), Err(RfbError::Failed));
    }

    #[test]
    fn negative_cut_text_length_uses_magnitude() {
        // Extended clipboard: length -3 means 3 payload bytes follow.
        let mut msg = vec![6u8, 0, 0, 0];
        msg.extend((-3i32).to_be_bytes());
        msg.extend(b"abc");
        let mut f = filter(true);
        f.feed(&handshake()).expect("hs");
        assert_eq!(f.feed(&msg).expect("feed"), msg);
    }

    #[test]
    fn unknown_type_fails_closed_without_panic() {
        let mut f = filter(true);
        f.feed(&handshake()).expect("hs");
        let err = f.feed(&[200u8, 1, 2, 3]).expect_err("unknown type");
        assert_eq!(err, RfbError::UnknownMessageType(200));
        assert_eq!(f.feed(&[3u8; 10]), Err(RfbError::Failed));
    }

    #[test]
    fn set_desktop_size_is_gated_input() {
        // type 251, pad, width u16, height u16, nScreens=1, pad, 16 bytes.
        let mut msg = vec![251u8, 0, 0, 80, 0, 25, 1, 0];
        msg.extend([0u8; 16]);
        let mut f = filter(false);
        f.feed(&handshake()).expect("hs");
        assert!(f.feed(&msg).expect("feed").is_empty());
        let mut f = filter(true);
        f.feed(&handshake()).expect("hs");
        assert_eq!(f.feed(&msg).expect("feed"), msg);
    }
}
