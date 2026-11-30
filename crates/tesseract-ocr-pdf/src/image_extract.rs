//! D5.2 (pragmatic variant) — scanned-page image extraction.
//!
//! ## Rationale
//!
//! A "scanned PDF" is, in the overwhelming majority of real-world documents,
//! **one full-page embedded image XObject per page**: a scanner or
//! phone-camera app photographs/scans a physical page and drops the
//! resulting bitmap straight into a PDF page with no vector content at all.
//! The three filters that carry that bitmap are `DCTDecode` (JPEG),
//! `FlateDecode` (raw/deflated bitmap samples), and `CCITTFaxDecode` (G3/G4
//! fax-style bilevel compression, common for black-and-white document
//! scanners).
//!
//! Extracting and decoding *that one image* is a pure-Rust, dependency-light
//! path that covers the large majority of scanned PDFs without needing a
//! full page rasterizer (no PDF content-stream interpreter for vector
//! drawing operators, no `pdfium`/`mupdf` C++ dependency). This module
//! implements exactly that: find the largest image XObject on a page,
//! decode it to 8-bit greyscale, and hand it to
//! [`crate::OcrPipeline::ocr_grey_page`].
//!
//! Pages that are genuinely vector-only (a scanned-*looking* page that was
//! actually produced by "print to PDF" from a scanned-image-only source
//! *without* re-embedding the bitmap, or a page assembled from many small
//! image tiles/vector paths rather than one full-page scan) are out of
//! scope for this module and surface as `Ok(None)` from
//! [`extract_page_image`] — the real fix for those is a full page
//! rasterizer (content-stream interpretation + compositing), which remains
//! explicitly future work (see `.claude/plans/pdf-to-text-ocr-v1.md` Phase 5,
//! D5.2-full).
//!
//! ## Size guards
//!
//! A PDF's image dictionary is untrusted input. Its declared `Width`/`Height`
//! are checked against [`MAX_PAGE_DIM`] and [`MAX_PAGE_PIXELS`] before any
//! stream is touched, and a `FlateDecode` stream is inflated through a reader
//! capped at the exact byte length the declared size implies, so neither a
//! large declared size nor a small stream that expands enormously can drive a
//! large allocation.
//!
//! ## Filter / colour-space coverage (v1)
//!
//! | Filter            | Colour space           | BitsPerComponent | Support |
//! |--------------------|------------------------|-------------------|---------|
//! | `DCTDecode` (JPEG) | grey or RGB (from JPEG)| n/a (JPEG-native) | yes     |
//! | `FlateDecode` / none | `DeviceGray`          | 8                 | yes     |
//! | `FlateDecode` / none | `DeviceGray`          | 1                 | yes (default `Decode` only) |
//! | `FlateDecode` / none | `DeviceRGB`           | 8                 | yes     |
//! | `CCITTFaxDecode`    | any                    | any               | no (typed error, named future leaf) |
//! | any                 | `Indexed`              | any               | no (typed error) |
//! | any (has `/SMask`)  | any                    | any               | no (typed error) |
//! | any                 | non-default `/Decode` array | any         | no (typed error, "exotic Decode array") |
//!
//! Spec citations (ISO 32000-1:2008, "PDF 32000-1:2008"):
//! - §7.4 "Filters" (Table 6) — the standard filter names, including
//!   `DCTDecode`, `CCITTFaxDecode`, `FlateDecode`.
//! - §8.9.5.1 "Color Key Masking" / Table 89 "Additional Entries Specific to
//!   an Image Dictionary" — `ColorSpace`, `BitsPerComponent`, `ImageMask`,
//!   `SMask` keys.
//! - §8.9.5.2 "Decode Arrays" (Table 90) — default `Decode` array per colour
//!   space/bit depth (`DeviceGray` 1bpc default `[0 1]`, `DeviceGray`/
//!   `DeviceRGB` 8bpc default `[0 1]`/`[0 1 0 1 0 1]`) and the general sample
//!   interpretation formula
//!   `value = Dmin + sample · (Dmax − Dmin) / (2^BitsPerComponent − 1)`.
//! - §7.4.3 "Image Data" — row byte-alignment (`each row of image data shall
//!   begin on a byte boundary`) and MSB-first bit packing within a byte,
//!   which [`expand_1bit_gray`] implements.

use std::io::Read as _;

use flate2::read::ZlibDecoder;
use lopdf::{Dictionary, Document, Object};
use tesseract_ocr::image_input::rgb_to_luminance;

use crate::PdfError;

/// Largest accepted total pixel count (`w * h`) for one extracted page image.
///
/// Equal to the bomb guard `tesseract-paperless-web` applies to uploaded
/// image files, so a page image embedded in a PDF is held to the same
/// limit as a stand-alone image.
pub const MAX_PAGE_PIXELS: usize = 40_000_000;

/// Largest accepted width or height, in pixels, for one extracted page
/// image. Equal to the per-side bomb guard `tesseract-paperless-web` applies
/// to uploaded image files.
pub const MAX_PAGE_DIM: usize = 20_000;

/// An 8-bit greyscale image extracted from a PDF page's largest image
/// XObject, row-major, `w`×`h` pixels — the same shape
/// [`crate::OcrPipeline::ocr_grey_page`] expects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreyImage {
    /// Row-major 8-bit grey samples, `w * h` bytes.
    pub data: Vec<u8>,
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
}

/// Extract the largest image XObject on `page` (1-based, matching the page
/// numbers [`crate::extract_text_layer`] and [`lopdf::Document::get_pages`]
/// use) as an 8-bit grey buffer.
///
/// Returns `Ok(None)` when the page has no image XObjects at all (or only
/// `ImageMask` stencils, which are not photographic scans). Returns
/// `Err(_)` when an image XObject *is* present but uses an unsupported
/// filter, colour space, bit depth, or `Decode` array — callers should treat
/// that as "this page needs the (unimplemented) full rasterizer", not as
/// "no image on this page".
///
/// # Errors
///
/// [`PdfError::Load`] if `pdf_bytes` is not a parseable PDF;
/// [`PdfError::ImageObject`] if the page's XObject dictionary or the chosen
/// image stream cannot be read; [`PdfError::UnsupportedFilter`],
/// [`PdfError::UnsupportedColorSpace`], [`PdfError::UnsupportedFeature`], or
/// [`PdfError::UnsupportedDecodeArray`] for a recognized-but-out-of-scope
/// image encoding; [`PdfError::TruncatedImageData`] if the decoded/raw
/// sample buffer is shorter than `Width * Height * <components>` demands;
/// [`PdfError::Jpeg`] if a `DCTDecode` stream fails to decode as JPEG.
pub fn extract_page_image(pdf_bytes: &[u8], page: u32) -> Result<Option<GreyImage>, PdfError> {
    let doc = Document::load_mem(pdf_bytes).map_err(PdfError::Load)?;
    let pages = doc.get_pages();
    let Some(&page_id) = pages.get(&page) else {
        return Ok(None);
    };
    // `lopdf::Document::get_page_images` propagates a `DictKey` error (via
    // its internal `?`) when the page has no `/Resources` or no
    // `/Resources/XObject` entry at all — which is simply "this page has no
    // image XObjects" (the normal shape of a vector-only page), not a
    // malformed-document error worth surfacing. Treat any error here the
    // same way: no supported image on this page.
    let Ok(images) = doc.get_page_images(page_id) else {
        return Ok(None);
    };

    let best = images
        .iter()
        .filter(|img| !is_image_mask(img.origin_dict))
        .max_by_key(|img| area(img.width, img.height));
    let Some(image) = best else {
        return Ok(None);
    };

    // The declared size is untrusted. Everything below sizes its buffers from
    // it, so it is checked before any stream is inflated or decoded.
    let w = usize::try_from(image.width).map_err(|_| PdfError::InvalidDimensions)?;
    let h = usize::try_from(image.height).map_err(|_| PdfError::InvalidDimensions)?;
    check_image_dimensions(w, h)?;

    if image.color_space.as_deref() == Some("Indexed") {
        return Err(PdfError::UnsupportedColorSpace("Indexed".to_string()));
    }
    if image.origin_dict.has(b"SMask") {
        return Err(PdfError::UnsupportedFeature(
            "image has an /SMask soft mask".to_string(),
        ));
    }

    let filters = image.filters.clone().unwrap_or_default();
    match filters.first().map(String::as_str) {
        Some("DCTDecode") => decode_dct(image.content, w, h).map(Some),
        Some("CCITTFaxDecode") => Err(PdfError::UnsupportedFilter(
            "CCITTFaxDecode (future leaf: G3/G4 fax bilevel decode)".to_string(),
        )),
        Some("FlateDecode") | None => decode_flate_or_raw(&doc, image, w, h).map(Some),
        Some(other) => Err(PdfError::UnsupportedFilter(other.to_string())),
    }
}

/// Rejects an image whose declared size exceeds [`MAX_PAGE_DIM`] per side or
/// [`MAX_PAGE_PIXELS`] in total. A pixel count that overflows `usize` is
/// rejected too.
fn check_image_dimensions(w: usize, h: usize) -> Result<(), PdfError> {
    let too_large = PdfError::ImageTooLarge { w, h };
    if w > MAX_PAGE_DIM || h > MAX_PAGE_DIM {
        return Err(too_large);
    }
    match w.checked_mul(h) {
        Some(pixels) if pixels <= MAX_PAGE_PIXELS => Ok(()),
        _ => Err(too_large),
    }
}

/// Number of pages in a PDF.
///
/// # Errors
///
/// [`PdfError::Load`] if `pdf_bytes` is not a parseable PDF.
pub fn pdf_page_count(pdf_bytes: &[u8]) -> Result<usize, PdfError> {
    let doc = Document::load_mem(pdf_bytes).map_err(PdfError::Load)?;
    Ok(doc.get_pages().len())
}

/// Width and height, in PDF points (1/72 inch), of a page's `/MediaBox`
/// (`page_1_based` counts from 1, as in [`extract_page_image`]).
///
/// A `/MediaBox` inherited from an ancestor `/Pages` node is found by
/// walking up the `/Parent` chain. Page rotation is not applied. Returns
/// `None` when the PDF cannot be parsed, the page does not exist, or no
/// usable `/MediaBox` is found.
pub fn page_media_box_points(pdf_bytes: &[u8], page_1_based: u32) -> Option<(f64, f64)> {
    let doc = Document::load_mem(pdf_bytes).ok()?;
    let page_id = *doc.get_pages().get(&page_1_based)?;

    // A page tree deeper than this is malformed; the bound also stops a
    // `/Parent` cycle.
    const MAX_PARENT_DEPTH: usize = 32;
    let mut node_id = page_id;
    for _ in 0..MAX_PARENT_DEPTH {
        let node = doc.get_dictionary(node_id).ok()?;
        if let Ok(array) = node.get_deref(b"MediaBox", &doc).and_then(Object::as_array) {
            return media_box_size(&doc, array);
        }
        node_id = node.get(b"Parent").and_then(Object::as_reference).ok()?;
    }
    None
}

/// `(width, height)` of a four-number `/MediaBox` array whose entries may be
/// indirect references. `None` unless all four are finite numbers and the
/// box has positive area.
fn media_box_size(doc: &Document, array: &[Object]) -> Option<(f64, f64)> {
    if array.len() != 4 {
        return None;
    }
    let mut v = [0.0_f64; 4];
    for (slot, obj) in v.iter_mut().zip(array) {
        let (_, resolved) = doc.dereference(obj).ok()?;
        *slot = f64::from(resolved.as_float().ok()?);
    }
    let (w, h) = ((v[2] - v[0]).abs(), (v[3] - v[1]).abs());
    (w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0).then_some((w, h))
}

/// `Width * Height` as `i64` for max-by-area comparison, saturating instead
/// of panicking on the (spec-illegal) case of a negative dimension.
fn area(width: i64, height: i64) -> i64 {
    width.max(0).saturating_mul(height.max(0))
}

/// `/ImageMask true` images are 1-bit stencils painted with the current
/// fill colour (PDF 32000-1:2008 §8.9.6.2) — never the photographic scan
/// this module looks for, so they're excluded from the "largest image"
/// search entirely (an image-mask page falls through to `Ok(None)`, the
/// same as a page with no images at all).
fn is_image_mask(dict: &Dictionary) -> bool {
    dict.get(b"ImageMask")
        .and_then(Object::as_bool)
        .unwrap_or(false)
}

/// Checks that an image's `/Decode` array (if present) matches the PDF
/// default for its colour space/bit depth (§8.9.5.2, Table 90). Absent is
/// equivalent to default. A present-but-different array is scoped out as
/// "exotic" per the D5.2 pragmatic-variant plan.
fn check_default_decode(dict: &Dictionary, default: &[f32]) -> Result<(), PdfError> {
    let Ok(array) = dict.get(b"Decode").and_then(Object::as_array) else {
        return Ok(());
    };
    let values: Result<Vec<f32>, _> = array.iter().map(Object::as_float).collect();
    let Ok(values) = values else {
        return Err(PdfError::UnsupportedDecodeArray(
            "non-numeric /Decode entry".to_string(),
        ));
    };
    let matches_default = values.len() == default.len()
        && values
            .iter()
            .zip(default)
            .all(|(a, b)| (a - b).abs() <= f32::EPSILON);
    if matches_default {
        Ok(())
    } else {
        Err(PdfError::UnsupportedDecodeArray(format!("{values:?}")))
    }
}

/// `FlateDecode` (or a truly filter-less/raw image stream) → grey bytes.
/// Reads the decompressed (or raw) sample bytes, then interprets them per
/// `ColorSpace`/`BitsPerComponent`.
///
/// The expected sample length (`need`) is derived from the already
/// size-checked `w`/`h` before the stream is touched, and the stream is
/// inflated through [`inflate_bounded`], so no input can make this function
/// allocate more than a small multiple of `need`.
fn decode_flate_or_raw(
    doc: &Document,
    image: &lopdf::xobject::PdfImage<'_>,
    w: usize,
    h: usize,
) -> Result<GreyImage, PdfError> {
    let stream = doc
        .get_object(image.id)
        .and_then(Object::as_stream)
        .map_err(PdfError::ImageObject)?;
    let is_filterless = image.filters.as_ref().is_none_or(|f| f.is_empty());

    let bpc = image
        .bits_per_component
        .ok_or(PdfError::MissingBitsPerComponent)?;
    let color_space = image
        .color_space
        .as_deref()
        .ok_or_else(|| PdfError::UnsupportedColorSpace("<no ColorSpace entry>".to_string()))?;

    // `w * h <= MAX_PAGE_PIXELS` is guaranteed by the caller, so none of
    // these products can overflow.
    let (need, default_decode): (usize, &[f32]) = match (color_space, bpc) {
        ("DeviceGray", 8) => (w * h, &[0.0, 1.0][..]),
        ("DeviceRGB", 8) => (3 * w * h, &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0][..]),
        ("DeviceGray", 1) => (w.div_ceil(8) * h, &[0.0, 1.0][..]),
        (cs, other_bpc) => {
            return Err(PdfError::UnsupportedColorSpace(format!(
                "{cs} at {other_bpc} bits/component"
            )))
        }
    };
    check_default_decode(image.origin_dict, default_decode)?;

    let raw: Vec<u8> = if is_filterless {
        stream.content.iter().take(need).copied().collect()
    } else {
        inflate_bounded(stream, need, h)?
    };
    require_len(&raw, need)?;

    Ok(match (color_space, bpc) {
        ("DeviceRGB", _) => GreyImage {
            data: rgb_to_luminance(&raw[..need], w, h),
            w,
            h,
        },
        ("DeviceGray", 1) => GreyImage {
            data: expand_1bit_gray(&raw, w, h, w.div_ceil(8)),
            w,
            h,
        },
        _ => GreyImage {
            data: raw[..need].to_vec(),
            w,
            h,
        },
    })
}

/// Inflates a single-filter `FlateDecode` image stream, producing at most
/// `need` sample bytes (the image's exact expected length).
///
/// Output beyond `need` is discarded unread: at most `need + 1` bytes are
/// ever produced by the decompressor, so a "zip bomb" stream cannot allocate
/// more than that. A decompression error keeps whatever was inflated before
/// it (the same leniency `lopdf` applies); a short result is then reported
/// by the caller as [`PdfError::TruncatedImageData`].
///
/// A PNG predictor (`/DecodeParms` `/Predictor` 10 to 15) is applied after
/// inflating, exactly as `lopdf::Stream::decompressed_content` does. Its
/// inflated form carries one extra filter byte per row, so the cap is
/// `need + rows` in that case. Other predictors are ignored, as in `lopdf`.
///
/// Chained filters are not supported: each stage could expand without
/// bound, so a chain is rejected with [`PdfError::UnsupportedFilter`].
fn inflate_bounded(stream: &lopdf::Stream, need: usize, rows: usize) -> Result<Vec<u8>, PdfError> {
    let filters = stream.filters().map_err(PdfError::ImageObject)?;
    if filters.len() != 1 || filters[0] != b"FlateDecode".as_slice() {
        return Err(PdfError::UnsupportedFilter(
            "chained image filters".to_string(),
        ));
    }
    let params = stream
        .dict
        .get(b"DecodeParms")
        .and_then(Object::as_dict)
        .ok();
    let param_i64 = |key: &[u8]| {
        params
            .and_then(|p| p.get(key).ok())
            .and_then(|o| o.as_i64().ok())
    };
    let png_predictor = param_i64(b"Predictor").is_some_and(|p| (10..=15).contains(&p));
    let cap = if png_predictor {
        need.saturating_add(rows)
    } else {
        need
    };

    let mut inflated = Vec::new();
    if !stream.content.is_empty() {
        let limit = u64::try_from(cap).unwrap_or(u64::MAX).saturating_add(1);
        // Errors are deliberately ignored: partial output is kept, see above.
        let _ = ZlibDecoder::new(stream.content.as_slice())
            .take(limit)
            .read_to_end(&mut inflated);
    }
    inflated.truncate(cap);

    if !png_predictor {
        return Ok(inflated);
    }

    // Same parameter handling as lopdf's predictor step, with the row width
    // checked against `cap` so hostile `/Columns` values cannot size a buffer.
    let columns = param_i64(b"Columns").unwrap_or(1).max(1);
    let colors = param_i64(b"Colors").unwrap_or(1).max(1);
    let bits = param_i64(b"BitsPerComponent").unwrap_or(8).max(8);
    let bytes_per_pixel = usize::try_from(colors)
        .ok()
        .zip(usize::try_from(bits).ok())
        .and_then(|(c, b)| c.checked_mul(b))
        .map(|n| n / 8);
    let pixels_per_row = usize::try_from(columns).ok();
    let row_bytes = bytes_per_pixel
        .zip(pixels_per_row)
        .and_then(|(bpp, cols)| bpp.checked_mul(cols));
    let (Some(bytes_per_pixel), Some(pixels_per_row), Some(row_bytes)) =
        (bytes_per_pixel, pixels_per_row, row_bytes)
    else {
        return Err(PdfError::UnsupportedFeature(
            "PNG predictor with out-of-range /DecodeParms".to_string(),
        ));
    };
    if row_bytes > cap {
        return Err(PdfError::UnsupportedFeature(
            "PNG predictor row wider than the image".to_string(),
        ));
    }
    lopdf::filters::png::decode_frame(&inflated, bytes_per_pixel, pixels_per_row)
        .map_err(|e| PdfError::ImageObject(lopdf::Error::from(e)))
}

fn require_len(data: &[u8], need: usize) -> Result<(), PdfError> {
    if data.len() < need {
        Err(PdfError::TruncatedImageData {
            expected: need,
            got: data.len(),
        })
    } else {
        Ok(())
    }
}

/// 1-bit `DeviceGray`, default `Decode` array (`[0 1]`) → 0/255 bytes.
///
/// PDF 32000-1:2008 §7.4.3: "each row of image data shall begin on a byte
/// boundary" and samples are packed MSB-first within each byte. With the
/// default `Decode` array, sample value formula (§8.9.5.2) collapses to
/// `value = sample` for 1 bit/component (`Dmin=0`, `Dmax=1`,
/// `2^1 − 1 = 1`), so a `0` bit is black (byte `0`) and a `1` bit is white
/// (byte `255`).
fn expand_1bit_gray(data: &[u8], w: usize, h: usize, stride: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let row = &data[y * stride..(y + 1) * stride];
        for (x, px) in out[y * w..(y + 1) * w].iter_mut().enumerate() {
            let byte = row[x / 8];
            let bit = (byte >> (7 - (x % 8))) & 1;
            *px = if bit == 1 { 255 } else { 0 };
        }
    }
    out
}

/// `DCTDecode` (JPEG) → grey bytes. `jpeg_bytes` is the raw embedded JPEG
/// bitstream (a `DCTDecode` stream's content bytes ARE the JPEG file, so no
/// filter decompression step is needed — `lopdf`'s `decompressed_content`
/// deliberately does not implement `DCTDecode`; see its filter-dispatch
/// table, which only lists `FlateDecode`/`LZWDecode`/`ASCII85Decode`).
fn decode_dct(jpeg_bytes: &[u8], w: usize, h: usize) -> Result<GreyImage, PdfError> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::JpegDecoder;

    let mut decoder = JpegDecoder::new(ZCursor::new(jpeg_bytes));
    // Read the JPEG's own header first: its dimensions, not the PDF
    // dictionary's, size the decoder's output buffer. They must agree with
    // the (already size-checked) dictionary before any pixels are decoded.
    decoder.decode_headers().map_err(PdfError::Jpeg)?;
    let info = decoder.info().ok_or(PdfError::InvalidDimensions)?;
    let (jw, jh) = (info.width as usize, info.height as usize);
    if jw != w || jh != h {
        return Err(PdfError::JpegDimensionMismatch {
            pdf: (w, h),
            jpeg: (jw, jh),
        });
    }
    let pixels = decoder.decode().map_err(PdfError::Jpeg)?;
    let out_cs = decoder
        .output_colorspace()
        .ok_or(PdfError::InvalidDimensions)?;

    match out_cs {
        ColorSpace::Luma => {
            require_len(&pixels, w * h)?;
            Ok(GreyImage {
                data: pixels[..w * h].to_vec(),
                w,
                h,
            })
        }
        ColorSpace::RGB => {
            require_len(&pixels, 3 * w * h)?;
            Ok(GreyImage {
                data: rgb_to_luminance(&pixels[..3 * w * h], w, h),
                w,
                h,
            })
        }
        other => Err(PdfError::UnsupportedJpegColorspace(format!("{other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use lopdf::{dictionary, Stream};

    use super::*;

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).expect("zlib write");
        encoder.finish().expect("zlib finish")
    }

    /// One-page PDF whose only content is an image XObject with the given
    /// dictionary and (already encoded) stream bytes.
    fn image_pdf(image_dict: Dictionary, content: Vec<u8>) -> Vec<u8> {
        let mut doc = Document::new();
        let pages_id = doc.new_object_id();
        let image_id = doc.add_object(Stream::new(image_dict, content));
        let resources_id = doc.add_object(dictionary! {
            "XObject" => dictionary! { "Im0" => image_id },
        });
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 4.into(), 4.into()],
        });
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![page_id.into()],
                "Count" => 1,
            }),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save in-memory PDF");
        bytes
    }

    /// PDF with `pages` empty pages. `media_box` is placed on the `/Pages`
    /// node (inherited) when `inherit` is true, otherwise on every page.
    fn blank_pages_pdf(pages: usize, media_box: [i64; 4], inherit: bool) -> Vec<u8> {
        let mut doc = Document::new();
        let pages_id = doc.new_object_id();
        let mbox: Vec<Object> = media_box.iter().map(|&n| n.into()).collect();
        let mut kids: Vec<Object> = Vec::new();
        for _ in 0..pages {
            let mut page = dictionary! { "Type" => "Page", "Parent" => pages_id };
            if !inherit {
                page.set("MediaBox", mbox.clone());
            }
            kids.push(doc.add_object(page).into());
        }
        let mut pages_dict = dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => pages as i64,
        };
        if inherit {
            pages_dict.set("MediaBox", mbox);
        }
        doc.objects.insert(pages_id, Object::Dictionary(pages_dict));
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save in-memory PDF");
        bytes
    }

    fn gray_dict(w: i64, h: i64) -> Dictionary {
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Image",
            "Width" => w,
            "Height" => h,
            "ColorSpace" => "DeviceGray",
            "BitsPerComponent" => 8,
            "Filter" => "FlateDecode",
        }
    }

    #[test]
    fn oversized_dictionary_is_rejected_before_any_decompression() {
        // The stream is not even valid zlib: if the guard ran after
        // inflation the error would be a truncation, not ImageTooLarge.
        let bytes = image_pdf(gray_dict(30_000, 30_000), vec![1, 2, 3]);
        match extract_page_image(&bytes, 1) {
            Err(PdfError::ImageTooLarge { w, h }) => assert_eq!((w, h), (30_000, 30_000)),
            other => panic!("expected ImageTooLarge, got {other:?}"),
        }
    }

    #[test]
    fn total_pixel_cap_applies_even_when_each_side_is_allowed() {
        // 10_000 x 10_000 = 100M pixels, above MAX_PAGE_PIXELS, with both
        // sides below MAX_PAGE_DIM.
        const _: () = assert!(10_000 <= MAX_PAGE_DIM);
        let bytes = image_pdf(gray_dict(10_000, 10_000), vec![1, 2, 3]);
        assert!(matches!(
            extract_page_image(&bytes, 1),
            Err(PdfError::ImageTooLarge { .. })
        ));
    }

    #[test]
    fn flate_stream_inflating_far_past_the_image_size_is_cut_to_the_image_size() {
        // A 4x4 gray image whose zlib stream inflates to 1 MiB of 7s.
        let bytes = image_pdf(gray_dict(4, 4), zlib(&vec![7u8; 1 << 20]));
        let image = extract_page_image(&bytes, 1)
            .expect("extract_page_image")
            .expect("page has an image");
        assert_eq!((image.w, image.h), (4, 4));
        assert_eq!(image.data, vec![7u8; 16]);
    }

    #[test]
    fn inflate_bounded_stops_reading_at_the_cap() {
        // The end-to-end test above cannot see the bound: later steps cut the
        // samples to `need` anyway, so it passes even when the whole 1 MiB is
        // inflated. This test reads `inflate_bounded` directly.
        let stream = lopdf::Stream::new(gray_dict(4, 4), zlib(&vec![7u8; 1 << 20]));
        let inflated = inflate_bounded(&stream, 16, 4).expect("inflate_bounded");
        // Exactly the image size comes back.
        assert_eq!(inflated, vec![7u8; 16]);
        // `truncate` keeps the allocation, so the capacity shows how much the
        // decompressor actually produced: without the cap it is the full
        // 1 MiB.
        assert!(
            inflated.capacity() < 64 * 1024,
            "inflated {} bytes for a 16-byte image",
            inflated.capacity()
        );
    }

    #[test]
    fn short_flate_stream_is_still_a_truncation_error() {
        let bytes = image_pdf(gray_dict(4, 4), zlib(&[1u8; 5]));
        assert!(matches!(
            extract_page_image(&bytes, 1),
            Err(PdfError::TruncatedImageData {
                expected: 16,
                got: 5
            })
        ));
    }

    #[test]
    fn png_predictor_stream_is_still_decoded() {
        // 4x4 gray, Predictor 15: each row is a filter byte (0 = None)
        // followed by 4 samples.
        let mut inflated = Vec::new();
        for row in 0..4u8 {
            inflated.push(0);
            inflated.extend_from_slice(&[row * 10, row * 10 + 1, row * 10 + 2, row * 10 + 3]);
        }
        let mut dict = gray_dict(4, 4);
        dict.set(
            "DecodeParms",
            dictionary! { "Predictor" => 15, "Columns" => 4 },
        );
        let bytes = image_pdf(dict, zlib(&inflated));
        let image = extract_page_image(&bytes, 1)
            .expect("extract_page_image")
            .expect("page has an image");
        let expected: Vec<u8> = (0..4u8)
            .flat_map(|r| [r * 10, r * 10 + 1, r * 10 + 2, r * 10 + 3])
            .collect();
        assert_eq!(image.data, expected);
    }

    #[test]
    fn predictor_with_a_row_wider_than_the_image_is_refused() {
        let mut dict = gray_dict(4, 4);
        dict.set(
            "DecodeParms",
            dictionary! { "Predictor" => 15, "Columns" => 1_000_000_000_i64 },
        );
        let bytes = image_pdf(dict, zlib(&[0u8; 32]));
        assert!(matches!(
            extract_page_image(&bytes, 1),
            Err(PdfError::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn pdf_page_count_counts_pages() {
        let three = blank_pages_pdf(3, [0, 0, 612, 792], false);
        assert_eq!(pdf_page_count(&three).expect("count"), 3);
        assert!(pdf_page_count(b"not a pdf").is_err());
    }

    #[test]
    fn media_box_is_read_from_the_page_and_inherited_from_the_page_tree() {
        let own = blank_pages_pdf(2, [0, 0, 612, 792], false);
        assert_eq!(page_media_box_points(&own, 2), Some((612.0, 792.0)));

        let inherited = blank_pages_pdf(2, [10, 20, 310, 420], true);
        assert_eq!(page_media_box_points(&inherited, 1), Some((300.0, 400.0)));

        assert_eq!(page_media_box_points(&own, 3), None);
        assert_eq!(page_media_box_points(b"not a pdf", 1), None);
    }
}
