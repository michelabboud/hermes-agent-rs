//! Transports: NDJSON (the ACP v1 stdio standard, default) and the
//! retained explicit `Content-Length` framing (non-default).
//!
//! NDJSON wire format: one JSON-RPC object per line, terminated by
//! `\n` (a trailing `\r` is stripped). Each line is independently
//! framed, so a garbage line costs at most one parse error and the
//! next line is a fresh message. A line over [`MAX_LINE_BYTES`] is
//! unrecoverable: the reader reports it and the server closes the
//! stream instead of retrying the remaining bytes as a new message.
//! At EOF, a partial final line is returned as a line unless it is
//! empty or whitespace only, in which case it is dropped.
//!
//! `Content-Length` wire format per frame (explicit opt-in only):
//!
//! ```text
//! Content-Length: <decimal byte count>\r\n
//! (optional other headers, ignored)\r\n
//! \r\n
//! <exactly that many bytes of UTF-8 JSON>
//! ```
//!
//! Recovery contract for the framed reader: a bounded oversized
//! frame with a valid length is drained and reported as one
//! recoverable parse error. Any other header malformation (invalid
//! or duplicate `Content-Length`, a header line without `:`, too
//! many/too-long header lines, a missing length, or a length over
//! the discard cap) leaves the body boundary unknown, so the reader
//! reports it as unrecoverable and the server closes the stream;
//! resynchronising by re-reading body bytes as headers would
//! corrupt every following frame. EOF anywhere ends the stream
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

/// Largest single NDJSON line accepted, in bytes (64 MiB). A line
/// longer than this closes the stream: the peer is not speaking
/// bounded NDJSON and the remaining bytes are never retried as a
/// fresh message.
pub const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

/// Outcome of reading one frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Frame {
    /// A complete frame body (still to be JSON-parsed by the caller).
    Body(Vec<u8>),
    /// Framing was malformed but recoverable (a bounded oversized
    /// body was drained); the caller should emit one parse error and
    /// continue with the next frame.
    Malformed(String),
    /// Framing is malformed and the body boundary is unknown; the
    /// caller should emit one parse error and close the stream.
    Unrecoverable(String),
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

    /// Read one frame. Never panics on malformed input. Any header
    /// malformation other than a drainable oversized body is
    /// [`Frame::Unrecoverable`]: the body boundary is unknown and
    /// the caller must close the stream rather than retry the
    /// following bytes as a fresh header block.
    pub async fn read_frame(&mut self) -> io::Result<Frame> {
        // --- header block -------------------------------------------------
        let mut content_length: Option<usize> = None;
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
            if n as u64 > MAX_HEADER_LINE_BYTES {
                return Ok(Frame::Unrecoverable("header line too long".to_string()));
            }
            header_lines += 1;
            if header_lines > MAX_HEADER_LINES {
                return Ok(Frame::Unrecoverable("too many header lines".to_string()));
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            match trimmed.split_once(':') {
                Some((name, value)) if name.trim().eq_ignore_ascii_case("Content-Length") => {
                    if content_length.is_some() {
                        return Ok(Frame::Unrecoverable(
                            "duplicate Content-Length header".to_string(),
                        ));
                    }
                    match value.trim().parse::<usize>() {
                        Ok(v) => content_length = Some(v),
                        Err(_) => {
                            return Ok(Frame::Unrecoverable(format!(
                                "invalid Content-Length value: {:?}",
                                value.trim()
                            )));
                        }
                    }
                }
                Some(_) => {
                    // Other headers (Content-Type, …) are ignored.
                }
                None => {
                    return Ok(Frame::Unrecoverable(format!(
                        "malformed header line (missing ':'): {trimmed:?}"
                    )));
                }
            }
        }

        let len = match content_length {
            Some(len) => len,
            None => {
                return Ok(Frame::Unrecoverable(
                    "missing Content-Length header".to_string(),
                ));
            }
        };

        if len > MAX_FRAME_BYTES {
            // Drain the oversized body so the stream stays framed, then
            // report one parse error. Beyond the discard cap the
            // boundary is not worth trusting: close instead.
            if len > MAX_DISCARD_BYTES {
                return Ok(Frame::Unrecoverable(format!(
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

/// Outcome of reading one NDJSON line.
#[derive(Debug, Clone, PartialEq)]
pub enum NdjsonRead {
    /// One complete line, without its `\n` terminator (and without a
    /// trailing `\r` when the peer used CRLF). A partial final line
    /// at EOF is also returned this way unless it is blank.
    Line(Vec<u8>),
    /// The line exceeded the byte cap; the caller must close the
    /// stream and never retry the remaining bytes as a new line.
    Oversized,
    /// Input ended (at a line boundary, or after a blank partial
    /// final line which is dropped): clean shutdown.
    Eof,
}

/// Buffered NDJSON line reader over any async byte stream (the ACP
/// v1 stdio standard transport).
pub struct NdjsonReader<R> {
    inner: BufReader<R>,
    max_line_bytes: usize,
}

impl<R: AsyncRead + Unpin> NdjsonReader<R> {
    /// Wrap a reader with the standard [`MAX_LINE_BYTES`] cap.
    pub fn new(reader: R) -> Self {
        Self::with_max_line_bytes(reader, MAX_LINE_BYTES)
    }

    /// Wrap a reader with an explicit line cap (tests use a small
    /// cap to exercise the oversized path without 64 MiB fixtures).
    pub fn with_max_line_bytes(reader: R, max_line_bytes: usize) -> Self {
        Self {
            inner: BufReader::with_capacity(16 * 1024, reader),
            max_line_bytes,
        }
    }

    /// Read one line. Never buffers more than the cap plus one read
    /// chunk; never panics on malformed input.
    pub async fn read_line(&mut self) -> io::Result<NdjsonRead> {
        let mut buf: Vec<u8> = Vec::new();
        loop {
            let (consumed, found_newline) = {
                let avail = self.inner.fill_buf().await?;
                if avail.is_empty() {
                    // EOF: at a boundary, after a blank partial final
                    // line (dropped), or after a non-blank partial
                    // final line (returned once, then EOF next call).
                    if buf.is_empty() || buf.iter().all(|b| b.is_ascii_whitespace()) {
                        return Ok(NdjsonRead::Eof);
                    }
                    return Ok(NdjsonRead::Line(buf));
                }
                match avail.iter().position(|&b| b == b'\n') {
                    Some(pos) => {
                        buf.extend_from_slice(&avail[..pos]);
                        (pos + 1, true)
                    }
                    None => {
                        buf.extend_from_slice(avail);
                        (avail.len(), false)
                    }
                }
            };
            self.inner.consume(consumed);
            if buf.len() > self.max_line_bytes {
                return Ok(NdjsonRead::Oversized);
            }
            if found_newline {
                if buf.last() == Some(&b'\r') {
                    buf.pop();
                }
                return Ok(NdjsonRead::Line(buf));
            }
        }
    }
}

/// Write one NDJSON line (body plus `\n`), flushing afterwards.
/// The body must not contain a raw `\n` (serialised JSON never
/// does: newlines inside strings are escaped).
pub async fn write_ndjson_line<W: AsyncWrite + Unpin>(
    writer: &mut W,
    body: &[u8],
) -> io::Result<()> {
    writer.write_all(body).await?;
    writer.write_all(b"\n").await?;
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
    async fn garbage_header_is_unrecoverable_not_resynced() {
        // The body boundary after a malformed header block is
        // unknown; the reader must not retry the following bytes
        // as a fresh header block (that desyncs every later frame).
        let mut wire = b"Garbage-Header\r\n\r\n".to_vec();
        wire.extend(framed(br#"{"ok":true}"#).await);
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert!(matches!(
            reader.read_frame().await.unwrap(),
            Frame::Unrecoverable(_)
        ));
    }

    #[tokio::test]
    async fn non_numeric_content_length_is_unrecoverable() {
        let wire = b"Content-Length: abc\r\n\r\n".to_vec();
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert!(matches!(
            reader.read_frame().await.unwrap(),
            Frame::Unrecoverable(_)
        ));
    }

    #[tokio::test]
    async fn duplicate_content_length_is_unrecoverable() {
        let wire = b"Content-Length: 2\r\nContent-Length: 7\r\n\r\n{\"a\":1}".to_vec();
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        match reader.read_frame().await.unwrap() {
            Frame::Unrecoverable(reason) => {
                assert!(reason.contains("duplicate"), "{reason}")
            }
            other => panic!("expected Unrecoverable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn too_many_header_lines_is_unrecoverable() {
        let mut wire = Vec::new();
        for _ in 0..(MAX_HEADER_LINES + 1) {
            wire.extend_from_slice(b"X-Extra: 1\r\n");
        }
        wire.extend_from_slice(b"Content-Length: 2\r\n\r\n{}");
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert!(matches!(
            reader.read_frame().await.unwrap(),
            Frame::Unrecoverable(_)
        ));
    }

    #[tokio::test]
    async fn oversized_valid_length_is_drained_then_recovers() {
        let len = MAX_FRAME_BYTES + 1;
        let mut wire = format!("Content-Length: {len}\r\n\r\n").into_bytes();
        wire.resize(wire.len() + len, b'x');
        wire.extend(framed(br#"{"ok":true}"#).await);
        let mut reader = FrameReader::new(std::io::Cursor::new(wire));
        assert!(matches!(
            reader.read_frame().await.unwrap(),
            Frame::Malformed(_)
        ));
        assert_eq!(
            reader.read_frame().await.unwrap(),
            Frame::Body(br#"{"ok":true}"#.to_vec())
        );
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

    #[tokio::test]
    async fn ndjson_lines_round_trip_then_eof() {
        let mut reader =
            NdjsonReader::new(std::io::Cursor::new(b"{\"a\":1}\n{\"b\":2}\n".to_vec()));
        assert_eq!(
            reader.read_line().await.unwrap(),
            NdjsonRead::Line(br#"{"a":1}"#.to_vec())
        );
        assert_eq!(
            reader.read_line().await.unwrap(),
            NdjsonRead::Line(br#"{"b":2}"#.to_vec())
        );
        assert_eq!(reader.read_line().await.unwrap(), NdjsonRead::Eof);
    }

    #[tokio::test]
    async fn ndjson_crlf_terminator_is_stripped() {
        let mut reader = NdjsonReader::new(std::io::Cursor::new(b"{\"a\":1}\r\n".to_vec()));
        assert_eq!(
            reader.read_line().await.unwrap(),
            NdjsonRead::Line(br#"{"a":1}"#.to_vec())
        );
    }

    #[tokio::test]
    async fn ndjson_partial_final_line_is_returned_once() {
        let mut reader = NdjsonReader::new(std::io::Cursor::new(b"{\"a\":1}".to_vec()));
        assert_eq!(
            reader.read_line().await.unwrap(),
            NdjsonRead::Line(br#"{"a":1}"#.to_vec())
        );
        assert_eq!(reader.read_line().await.unwrap(), NdjsonRead::Eof);
    }

    #[tokio::test]
    async fn ndjson_whitespace_partial_final_line_is_dropped() {
        let mut reader = NdjsonReader::new(std::io::Cursor::new(b"{\"a\":1}\n   ".to_vec()));
        assert_eq!(
            reader.read_line().await.unwrap(),
            NdjsonRead::Line(br#"{"a":1}"#.to_vec())
        );
        assert_eq!(reader.read_line().await.unwrap(), NdjsonRead::Eof);
    }

    #[tokio::test]
    async fn ndjson_oversized_line_is_oversized() {
        let mut reader =
            NdjsonReader::with_max_line_bytes(std::io::Cursor::new(b"12345\n".to_vec()), 4);
        assert_eq!(reader.read_line().await.unwrap(), NdjsonRead::Oversized);
    }

    #[tokio::test]
    async fn ndjson_writer_appends_newline() {
        let mut buf = Vec::new();
        write_ndjson_line(&mut buf, br#"{"a":1}"#).await.unwrap();
        assert_eq!(buf, b"{\"a\":1}\n");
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
