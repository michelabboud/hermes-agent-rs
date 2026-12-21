//! Screenshot image helpers on the `image` crate (PNG/JPEG codecs
//! only): decode-validate captured bytes and downscale them to a
//! bounded thumbnail for model embedding, mirroring the Python
//! Pillow prep (decode check + longest-side resize). Malformed bytes
//! are typed errors, never panics.

use std::io::Cursor;

use image::ImageReader;

/// Errors from screenshot decoding/resizing. Carries the decoder's
/// reason string only (no image content).
#[derive(Debug, thiserror::Error)]
pub enum ImageMetaError {
    #[error("invalid image bounds: {0}")]
    InvalidBounds(String),
    #[error("could not decode image: {0}")]
    Decode(String),
    #[error("could not encode image: {0}")]
    Encode(String),
}

/// `(width, height, rgba8)` of an encoded PNG/JPEG: the pixel
/// conversion seam for terminal renderers (pet show first, G13
/// graphics next). Anything the decoders reject is a `Decode`
/// error, never a panic.
pub fn decode_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), ImageMetaError> {
    if bytes.is_empty() {
        return Err(ImageMetaError::Decode("empty input".into()));
    }
    let rgba = decode(bytes)?.to_rgba8();
    Ok((rgba.width(), rgba.height(), rgba.into_raw()))
}

/// `(width, height)` of an encoded PNG/JPEG, decode-validated.
pub fn image_dimensions(bytes: &[u8]) -> Result<(u32, u32), ImageMetaError> {
    if bytes.is_empty() {
        return Err(ImageMetaError::Decode("empty input".into()));
    }
    let decoded = decode(bytes)?;
    Ok((decoded.width(), decoded.height()))
}

/// Decode `bytes`, shrink to fit `max_dim` on the longest side
/// (never upscale), and re-encode as PNG.
pub fn thumbnail_png(bytes: &[u8], max_dim: u32) -> Result<Vec<u8>, ImageMetaError> {
    if max_dim == 0 {
        return Err(ImageMetaError::InvalidBounds(
            "max_dim must be positive".into(),
        ));
    }
    if bytes.is_empty() {
        return Err(ImageMetaError::Decode("empty input".into()));
    }
    let decoded = decode(bytes)?;
    // image's thumbnail() upscales to fill; the prep contract is
    // shrink-only, so gate it on exceeding the bound.
    let thumb = if decoded.width() > max_dim || decoded.height() > max_dim {
        decoded.thumbnail(max_dim, max_dim)
    } else {
        decoded
    };
    let mut out: Vec<u8> = Vec::new();
    thumb
        .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .map_err(|e| ImageMetaError::Encode(e.to_string()))?;
    Ok(out)
}

fn decode(bytes: &[u8]) -> Result<image::DynamicImage, ImageMetaError> {
    ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ImageMetaError::Decode(e.to_string()))?
        .decode()
        .map_err(|e| ImageMetaError::Decode(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    fn solid_png(w: u32, h: u32) -> Vec<u8> {
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgb([10, 20, 30]));
        let mut bytes: Vec<u8> = Vec::new();
        img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
            .unwrap();
        bytes
    }

    #[test]
    fn decode_rgba_returns_pixels() {
        let png = solid_png(8, 4);
        let (width, height, rgba) = decode_rgba(&png).unwrap();
        assert_eq!((width, height), (8, 4));
        assert_eq!(rgba.len(), 8 * 4 * 4);
        assert_eq!(&rgba[0..4], &[10, 20, 30, 255]);
        assert!(decode_rgba(&[]).is_err());
        assert!(decode_rgba(b"not an image at all").is_err());
    }

    #[test]
    fn dimensions_and_thumbnail_roundtrip() {
        let png = solid_png(8, 4);
        assert_eq!(image_dimensions(&png).unwrap(), (8, 4));
        let thumb = thumbnail_png(&png, 4).unwrap();
        assert_eq!(image_dimensions(&thumb).unwrap(), (4, 2));
        // Never upscale.
        let same = thumbnail_png(&png, 64).unwrap();
        assert_eq!(image_dimensions(&same).unwrap(), (8, 4));
    }

    #[test]
    fn jpeg_input_thumbnails_to_png() {
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(6, 3, Rgb([200, 100, 50]));
        let mut jpg: Vec<u8> = Vec::new();
        img.write_to(&mut Cursor::new(&mut jpg), image::ImageFormat::Jpeg)
            .unwrap();
        let thumb = thumbnail_png(&jpg, 3).unwrap();
        assert_eq!(image_dimensions(&thumb).unwrap(), (3, 2));
    }

    #[test]
    fn malformed_inputs_are_errors_not_panics() {
        assert!(matches!(
            thumbnail_png(&[], 10),
            Err(ImageMetaError::Decode(_))
        ));
        assert!(thumbnail_png(b"not an image at all", 10).is_err());
        assert!(image_dimensions(b"\x89PNG garbage").is_err());
        assert!(matches!(
            thumbnail_png(&solid_png(2, 2), 0),
            Err(ImageMetaError::InvalidBounds(_))
        ));
    }
}
