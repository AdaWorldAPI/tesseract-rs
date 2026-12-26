//! The handover of doubtful lines to the second reader, on generated pages with
//! known text.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tesseract_ocr::second_reader::SecondReader;
use tesseract_ocr::{parse_pgm, DocumentOptions, LstmRecognizer};

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

fn recognizer() -> LstmRecognizer {
    let part = |n: &str| corpus().join(format!("model/eng.{n}"));
    let mut r = LstmRecognizer::from_components(
        &std::fs::read(part("lstm")).expect("model"),
        &std::fs::read_to_string(part("lstm-unicharset")).expect("characters"),
        &std::fs::read(part("lstm-recoder")).expect("codes"),
    )
    .expect("the committed model");
    let second = SecondReader::from_dir(&corpus().join("model")).expect("the committed model");
    r.second = Some(Arc::new(second));
    r
}

fn page(name: &str) -> (Vec<u8>, usize, usize) {
    parse_pgm(&std::fs::read(corpus().join(name)).expect("fixture")).expect("PGM")
}

fn read(r: &LstmRecognizer, (grey, w, h): &(Vec<u8>, usize, usize), second_reader: bool) -> String {
    let opts = DocumentOptions {
        second_reader,
        ..DocumentOptions::default()
    };
    let doc = r
        .recognize_document_with_options(grey, *w, *h, None, None, opts)
        .expect("read");
    let line = |l: &tesseract_ocr::structured::DocLine| {
        let words: Vec<&str> = l.words.iter().map(|w| w.text.as_str()).collect();
        words.join(" ")
    };
    doc.page
        .lines
        .iter()
        .map(line)
        .collect::<Vec<_>>()
        .join("\n")
}

/// A blurred cell of the resolution grid, read without a mistake, spaces
/// included. Disable: return our own words in `read_row`.
#[test]
fn a_blurred_text_is_read_better_with_the_second_reader() {
    let gt = std::fs::read_to_string(corpus().join("quality/resgrid.gt.json")).expect("text");
    let gt: serde_json::Value = serde_json::from_str(&gt).expect("JSON");
    let n = |v: &serde_json::Value, k: &str| v[k].as_u64().expect("number") as usize;
    let cell = &gt["cells"][13];
    let (x, y, cw, ch) = (
        n(cell, "x"),
        n(cell, "y"),
        n(&gt, "cell_w"),
        n(&gt, "cell_h"),
    );
    let (grid, w, _) = page("quality/resgrid.pgm");
    let crop = (y..y + ch).flat_map(|r| &grid[r * w + x..r * w + x + cw]);
    let cell = (crop.copied().collect(), cw, ch);
    let want: Vec<&str> = gt["lines"]
        .as_array()
        .expect("lines")
        .iter()
        .map(|l| l.as_str().or(l["text"].as_str()).expect("text"))
        .collect();
    let want = want.join("\n");
    let r = recognizer();
    assert_ne!(read(&r, &cell, false), want);
    assert_eq!(read(&r, &cell, true), want);
}

/// Lines our own reader is sure of stay its own.
#[test]
fn a_clean_page_stays_as_it_is() {
    let (r, page) = (recognizer(), page("pages/page_02.pgm"));
    let text = read(&r, &page, false);
    assert!(text.lines().count() > 5);
    assert_eq!(read(&r, &page, true), text);
}

/// The dots of a capital umlaut touch the crop's edge like a neighbouring
/// line does, and are not cut off. Disable: always take the reading without
/// the edge's ink in `SecondReader::read`.
#[test]
fn umlauts_at_the_edge_keep_their_dots() {
    let (grey, w, h) = page("quality/umlaut_line.pgm");
    let r = recognizer();
    let second = r.second.as_ref().expect("the second reader");
    let words = second.read(&grey, w, h, (0, 0, w as i32, h as i32), &r.charset, &[]);
    let text: Vec<&str> = words.iter().filter_map(|w| w.text.as_deref()).collect();
    assert_eq!(text.join(" "), "Ärzte führen Übungen in Österreich");
}

/// A large initial that touches the next letter: without the second reader both
/// are lost. The lines below stay as they are. Disable: drop the `open_line`
/// call in `read_row`.
#[test]
fn a_large_initial_is_read_with_the_line_it_opens() {
    let page = page("quality/initial.pgm");
    let r = recognizer();
    let (alone, both) = (read(&r, &page, false), read(&r, &page, true));
    assert!(alone.starts_with("lice was beginning"), "{alone}");
    assert_eq!(both, format!("A{alone}"));
}
