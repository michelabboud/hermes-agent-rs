//! `Content-Length` framed transport (LSP-style), as used by ACP stdio.
//!
//! Wire format per frame:
//!
//! ```text
//! Content-Length: <decimal byte count>\r\n
//! (optional other headers, ignored)\r\n
//! \r\n
//! <exactly that many bytes of UTF-8 JSON>
//! ```
//!
//! Recovery contract: a malformed header block yields one parse-error
//! frame and the reader resynchronises at the next header block; a body
//! that is not valid JSON yields a parse error from the caller and the
//! reader continues with the next frame. EOF anywhere ends the stream
//! cleanly (the caller treats it as shutdown, never as a panic).

use std::io;

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};

/// Largest single frame body accepted, in bytes (16 MiB). Frames
/// advertising more are drained (up to [`MAX_DISCARD_BYTES`]) and
/// reported as parse errors.
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Largest advertised length we will drain-and-error on; beyond this the
/// stream position is untrustworthy and the reader ends.
const MAX_DISCARD_BYTES: usize = 64 * 1024 * 1024;

/// Cap on header lines per frame (guards against unbounded garbage).
const MAX_HEADER_LINES: usize = 64;

/// Cap on one header line, in bytes.
const MAX_HEADER_LINE_BYTES: u64 = 8 * 1024;

/// Outcome of reading one frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Frame {
    /// A complete frame body (still to be JSON-parsed by the caller).
    Body(Vec<u8>),
    /// Framing was malformed; the caller should emit one parse error and
    /// continue with the next frame (resynchronised by the reader).
    Malformed(String),
    /// Input ended (at a frame boundary or mid-frame): clean shutdown.
    Eof,
}

/// Buffered frame reader over any async byte stream.
pub struct FrameReader<R> {
    inner: BufReader<R>,
}

impl<R: AsyncRead + Unpin> FrameReader<R> {
    /// Wrap a reader.
    pub fn new(reader: R) -> Self {
        Self {
            inner: BufReader::with_capacity(16 * 1024, reader),
        }
    }

    /// Read one frame. Never panics on malformed input.
    pub async fn read_frame(&mut self) -> io::Result<Frame> {
        // --- header block -------------------------------------------------
        let mut content_length: Option<usize> = None;
        let mut malformed: Option<String> = None;
        let mut header_lines = 0usize;

        loop {
            let mut line = String::new();
            let mut limited = (&mut self.inner).take(MAX_HEADER_LINE_BYTES + 1);
            let n = limited.read_line(&mut line).await?;
            if n == 0 {
                // EOF: at a boundary (nothing read) or mid-headers. Either
                // way the transport is done; partial frames are dropped.
                return Ok(Frame::Eof);
            }
            header_lines += 1;
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if n as u64 > MAX_HEADER_LINE_BYTES {
                if malformed.is_none() {
                    malformed = Some("header line too long".to_string());
                }
                continue;
            }
            match trimmed.split_once(':') {
                Some((name, value)) if name.trim().eq_ignore_ascii_case("Content-Length") => {
                    match value.trim().parse::<usize>() {
                        Ok(v) => content_length = Some(v),
                        Err(_) => {
                            if malformed.is_none() {
                                malformed = Some(format!(
                                    "invalid Content-Length value: {:?}",
                                    value.trim()
                                ));
                            }
                        }
                    }
                }
                Some(_) => {
                    // Other headers (Content-Type, …) are ignored.
                }
                None => {
                    if malformed.is_none() {
                        malformed =
                            Some(format!("malformed header line (missing ':'): {trimmed:?}"));
                    }
                }
            }
        }

        if header_lines == 0 {
            return Ok(Frame::Eof);
        }
        if header_lines > MAX_HEADER_LINES && malformed.is_none() {
            return Ok(Frame::Malformed("too many header lines".to_string()));
        }

        let len = match (content_length, &malformed) {
            (Some(len), None) => len,
            (_, Some(reason)) => {
                // The header block ended at a blank line, so the next
                // bytes start a fresh frame: resynchronised.
                return Ok(Frame::Malformed(reason.clone()));
            }
            (None, None) => {
                return Ok(Frame::Malformed(
                    "missing Content-Length header".to_string(),
                ));
            }
        };

        if len > MAX_FRAME_BYTES {
            // Drain the oversized body so the stream stays framed, then
            // report one parse error.
            if len > MAX_DISCARD_BYTES {
                return Ok(Frame::Malformed(format!(
                    "oversized frame ({len} bytes); stream unrecoverable"
                )));
            }
            let mut remaining = len as u64;
            let mut sink = [0u8; 8192];
            while remaining > 0 {
                let want = remaining.min(sink.len() as u64) as usize;
                match self.inner.read(&mut sink[..want]).await? {
                    0 => return Ok(Frame::Eof),
                    got => remaining -= got as u64,
                }
            }
            return Ok(Frame::Malformed(format!(
                "oversized frame ({len} bytes, max {MAX_FRAME_BYTES})"
            )));
        }

        // --- body ----------------------------------------------------------
        let mut body = vec![0u8; len];
        match self.inner.read_exact(&mut body).await {
            Ok(_) => Ok(Frame::Body(body)),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(Frame::Eof),
            Err(e) => Err(e),
        }
    }
}

/// Read one frame from a bare reader (convenience wrapper).
pub async fn read_frame<R: AsyncRead + Unpin>(reader: &mut FrameReader<R>) -> io::Result<Frame> {
    reader.read_frame().await
}

/// Write one framed body, flushing afterwards.
pub async fn write_frame<W: AsyncWrite + Unpin>(writer: &mut W, body: &[u8]) -> io::Result<()> {
    let header = format!("Content-Length: {}\r\n\r\n", body.len());
    writer.write_all(header.as_bytes()).await?;
    writer.write_all(body).await?;
    writer.flush().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    async fn framed(bytes: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        write_frame(&mut buf, bytes).await.unwrap();
        buf
    }

    #[tokio::test]
    async fn round_trip_two_frames_then_eof() {
        let mut wire = framed(br#"{"a":1}"#).await;
        wire.extend(framed(br#"{"b":2}"#).await);
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert_eq!(
            reader.read_frame().await.unwrap(),
            Frame::Body(br#"{"a":1}"#.to_vec())
        );
        assert_eq!(
            reader.read_frame().await.unwrap(),
            Frame::Body(br#"{"b":2}"#.to_vec())
        );
        assert_eq!(reader.read_frame().await.unwrap(), Frame::Eof);
    }

    #[tokio::test]
    async fn garbage_header_resyncs_to_next_frame() {
        let mut wire = b"Garbage-Header\r\n\r\n".to_vec();
        wire.extend(framed(br#"{"ok":true}"#).await);
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        match reader.read_frame().await.unwrap() {
            Frame::Malformed(_) => {}
            other => panic!("expected Malformed, got {other:?}"),
        }
        assert_eq!(
            reader.read_frame().await.unwrap(),
            Frame::Body(br#"{"ok":true}"#.to_vec())
        );
    }

    #[tokio::test]
    async fn non_numeric_content_length_is_malformed() {
        let wire = b"Content-Length: abc\r\n\r\n".to_vec();
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert!(matches!(
            reader.read_frame().await.unwrap(),
            Frame::Malformed(_)
        ));
    }

    #[tokio::test]
    async fn empty_input_is_eof() {
        let mut reader = FrameReader::new(std::io::Cursor::new(Vec::<u8>::new()));
        assert_eq!(reader.read_frame().await.unwrap(), Frame::Eof);
    }

    #[tokio::test]
    async fn truncated_body_is_eof_not_panic() {
        let mut wire = b"Content-Length: 10\r\n\r\n{\"a\"".to_vec();
        wire.shrink_to_fit();
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert_eq!(reader.read_frame().await.unwrap(), Frame::Eof);
    }

    #[tokio::test]
    async fn extra_headers_are_ignored() {
        let mut wire =
            b"Content-Type: application/json\r\nContent-Length: 7\r\n\r\n{\"a\":1}".to_vec();
        wire.shrink_to_fit();
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert_eq!(
            reader.read_frame().await.unwrap(),
            Frame::Body(br#"{"a":1}"#.to_vec())
        );
    }

    // Ensure the writer half of a duplex in tests flushes; keeps the
    // AsyncWriteExt import used across cfg(test) builds on all paths.
    #[tokio::test]
    async fn duplex_round_trip_flushes() {
        let (mut a, b) = tokio::io::duplex(64);
        write_frame(&mut a, b"hi").await.unwrap();
        a.flush().await.unwrap();
        let mut reader = FrameReader::new(b);
        assert_eq!(
            reader.read_frame().await.unwrap(),
            Frame::Body(b"hi".to_vec())
        );
    }
}
