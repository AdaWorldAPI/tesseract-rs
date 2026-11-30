//! PDF document information dictionary (`/Info`): title, author, subject,
//! creator and producer written onto an already-rendered PDF.
//!
//! The renderers in this crate emit no `/Info` entry. A deployment that wants
//! its company identity to travel inside the file (so the PDF shows the owner
//! in a viewer's "Document properties") applies [`with_document_info`] to the
//! rendered bytes.

use lopdf::{dictionary, Dictionary, Document, Object, StringFormat};

/// The document information entries to write. A `None` entry is left out of
/// the dictionary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PdfInfo {
    /// `/Title`.
    pub title: Option<String>,
    /// `/Author`.
    pub author: Option<String>,
    /// `/Subject`.
    pub subject: Option<String>,
    /// `/Creator` (the application that made the original document).
    pub creator: Option<String>,
    /// `/Producer` (the application that produced the PDF).
    pub producer: Option<String>,
}

/// Failures from [`with_document_info`].
#[derive(Debug)]
pub enum PdfInfoError {
    /// The input is not a parseable PDF.
    Load(lopdf::Error),
    /// Serializing the modified document failed.
    Save(std::io::Error),
}

impl std::fmt::Display for PdfInfoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(e) => write!(f, "PDF load: {e}"),
            Self::Save(e) => write!(f, "PDF save: {e}"),
        }
    }
}

impl std::error::Error for PdfInfoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Load(e) => Some(e),
            Self::Save(e) => Some(e),
        }
    }
}

/// Encode `s` as a PDF text string (PDF 32000-1:2008 §7.9.2.2): plain bytes
/// when every character is ASCII, otherwise UTF-16BE with a byte order mark.
/// `lopdf` escapes parentheses and backslashes when it serializes a literal
/// string, so the bytes are handed over unescaped.
fn text_string(s: &str) -> Object {
    let bytes = if s.is_ascii() {
        s.as_bytes().to_vec()
    } else {
        let mut out = vec![0xFE, 0xFF];
        for unit in s.encode_utf16() {
            out.extend_from_slice(&unit.to_be_bytes());
        }
        out
    };
    Object::String(bytes, StringFormat::Literal)
}

/// Write `info` as the document information dictionary of `pdf` and return
/// the re-serialized PDF. An existing `/Info` is replaced, not merged.
///
/// # Errors
///
/// [`PdfInfoError::Load`] if `pdf` cannot be parsed; [`PdfInfoError::Save`]
/// if the modified document cannot be serialized.
pub fn with_document_info(pdf: &[u8], info: &PdfInfo) -> Result<Vec<u8>, PdfInfoError> {
    let mut doc = Document::load_mem(pdf).map_err(PdfInfoError::Load)?;

    let mut dict: Dictionary = dictionary! {};
    for (key, value) in [
        ("Title", &info.title),
        ("Author", &info.author),
        ("Subject", &info.subject),
        ("Creator", &info.creator),
        ("Producer", &info.producer),
    ] {
        if let Some(v) = value {
            dict.set(key, text_string(v));
        }
    }

    let id = doc.add_object(dict);
    doc.trailer.set("Info", Object::Reference(id));

    let mut out = Vec::new();
    doc.save_to(&mut out).map_err(PdfInfoError::Save)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{render_searchable_pdf, GreyImage, PageOcr, PlacedWord};

    fn tiny_pdf() -> Vec<u8> {
        let page = PageOcr {
            grey: GreyImage {
                data: (0..100 * 40).map(|i| (i % 256) as u8).collect(),
                w: 100,
                h: 40,
            },
            words: vec![PlacedWord {
                text: "x".to_string(),
                box_: (5, 5, 20, 30),
            }],
        };
        render_searchable_pdf(&[page], 300).expect("render").0
    }

    fn info_dict(pdf: &[u8]) -> Dictionary {
        let doc = Document::load_mem(pdf).expect("reload");
        let id = match doc.trailer.get(b"Info").expect("trailer /Info") {
            Object::Reference(id) => *id,
            other => panic!("/Info is not a reference: {other:?}"),
        };
        doc.get_dictionary(id).expect("info dictionary").clone()
    }

    fn string_of(dict: &Dictionary, key: &[u8]) -> Vec<u8> {
        match dict.get(key).expect("key present") {
            Object::String(bytes, _) => bytes.clone(),
            other => panic!("not a string: {other:?}"),
        }
    }

    #[test]
    fn set_keys_read_back_and_unset_keys_are_absent() {
        let info = PdfInfo {
            title: Some("Rechnung 2026".to_string()),
            author: Some("Example GmbH".to_string()),
            creator: Some("Example GmbH".to_string()),
            producer: Some("tesseract-rs".to_string()),
            subject: None,
        };
        let out = with_document_info(&tiny_pdf(), &info).expect("apply info");
        let dict = info_dict(&out);
        assert_eq!(string_of(&dict, b"Title"), b"Rechnung 2026");
        assert_eq!(string_of(&dict, b"Author"), b"Example GmbH");
        assert_eq!(string_of(&dict, b"Creator"), b"Example GmbH");
        assert_eq!(string_of(&dict, b"Producer"), b"tesseract-rs");
        assert!(dict.get(b"Subject").is_err(), "an unset key must be absent");
        // The page content survived the rewrite.
        let text = crate::extract_text_layer(&out).expect("extract");
        assert_eq!(text.len(), 1);
    }

    #[test]
    fn parentheses_backslash_and_non_ascii_round_trip() {
        let tricky = "Müller (GmbH) \\ x";
        let info = PdfInfo {
            author: Some(tricky.to_string()),
            title: Some("plain (ascii) \\ title".to_string()),
            ..PdfInfo::default()
        };
        let out = with_document_info(&tiny_pdf(), &info).expect("apply info");
        let dict = info_dict(&out);

        // Non-ASCII: UTF-16BE with a BOM, decoding back to the exact text.
        let raw = string_of(&dict, b"Author");
        assert_eq!(&raw[..2], &[0xFE, 0xFF], "non-ASCII needs a UTF-16BE BOM");
        let units: Vec<u16> = raw[2..]
            .chunks(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(String::from_utf16(&units).expect("utf16"), tricky);

        // ASCII with specials: stored as-is, escaped once by the writer.
        assert_eq!(string_of(&dict, b"Title"), b"plain (ascii) \\ title");
    }

    #[test]
    fn a_non_pdf_is_a_load_error() {
        let err = with_document_info(b"not a pdf", &PdfInfo::default()).unwrap_err();
        assert!(matches!(err, PdfInfoError::Load(_)));
    }
}
