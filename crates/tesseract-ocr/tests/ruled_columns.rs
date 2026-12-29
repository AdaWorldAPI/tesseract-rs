//! Lines printed around text set in columns do not make a table of it, and do
//! not keep its columns together.

use std::path::{Path, PathBuf};
use tesseract_ocr::{
    image_input::parse_pgm, lstm_recognizer::DocumentOptions, rectify::auto_rectify_traced,
    LstmRecognizer,
};

fn corpus(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(p)
}

fn page(name: &str) -> (Vec<u8>, usize, usize) {
    parse_pgm(&std::fs::read(corpus(&format!("pages/{name}.pgm"))).expect("page")).expect("PGM")
}

/// Pages 1 and 2 side by side, the second one `down` pixels lower.
fn columns(down: usize) -> (Vec<u8>, usize, usize) {
    let ((a, w, h), (b, ..)) = (page("page_01"), page("page_02"));
    let mut g = vec![255; 2 * w * (h + down)];
    for y in 0..h {
        g[2 * y * w..][..w].copy_from_slice(&a[y * w..][..w]);
        g[2 * (y + down) * w + w..][..w].copy_from_slice(&b[y * w..][..w]);
    }
    (g, 2 * w, h + down)
}

fn words((grey, w, h): &(Vec<u8>, usize, usize)) -> Vec<String> {
    let model = |n: &str| std::fs::read(corpus(&format!("model/eng.{n}"))).expect("model");
    let charset = String::from_utf8(model("lstm-unicharset")).expect("UTF-8");
    let r = LstmRecognizer::from_components(&model("lstm"), &charset, &model("lstm-recoder"))
        .expect("model loads");
    let opts = DocumentOptions {
        strip_borders: true,
        ruled_tables_only: true,
        ..DocumentOptions::default()
    };
    let doc = r
        .recognize_document_with_options(grey, *w, *h, None, None, opts)
        .expect("recognized");
    assert!(!doc.json.contains("\"type\":\"table\""));
    let lines = doc.page.lines.iter().flat_map(|l| &l.words);
    lines.map(|w| w.text.clone()).collect()
}

/// [`columns`] under a one-line heading that reaches over both.
fn headed_columns() -> (Vec<u8>, usize, usize) {
    let (g, w, _) = page("page_07");
    let blank = |y: usize| g[y * w..(y + 1) * w].iter().all(|&p| p > 200);
    let top = (0..).find(|&y| !blank(y)).expect("ink");
    let end = (top..).find(|&y| blank(y)).expect("a gap");
    let (columns, pw, h) = columns(9);
    let head = end - top + 24;
    let mut page = [vec![255; pw * head], columns].concat();
    for y in top..end {
        page[(y - top + 12) * pw + 3 * w / 5..][..w].copy_from_slice(&g[y * w..][..w]);
    }
    (page, pw, head + h)
}

/// Draws lines `at` these places down and `across` the page, up to its edges
/// less 6 px.
fn ruled(
    (mut g, w, h): (Vec<u8>, usize, usize),
    across: &[usize],
    down: &[usize],
) -> (Vec<u8>, usize, usize) {
    for y in across {
        g[y * w + 6..][..2 * w - 12].fill(0);
        g[(y + 1) * w - 6..][..12].fill(255);
    }
    for y in 6..h - 6 {
        for x in down {
            g[y * w + x..][..2].fill(0);
        }
    }
    (g, w, h)
}

/// Two columns in a frame have the lines of a table, three down and two across.
/// Disable: `region_is_ruled_table` without `running_text`.
#[test]
fn text_in_a_frame_is_no_table() {
    let plain = columns(9);
    let (w, h) = (plain.1, plain.2);
    let framed = ruled(plain.clone(), &[6, h - 8], &[6, w / 2, w - 8]);
    assert_eq!(words(&framed), words(&plain));
}

/// The line leaves no row blank, so the heading could not be cut off, and it
/// covers the gap between the columns. Disable: `without_rules` returns `None`.
#[test]
fn a_line_down_the_page_does_not_join_its_columns() {
    let plain = headed_columns();
    let w = plain.1;
    let lined = ruled(plain.clone(), &[], &[6]);
    let read = words(&plain);
    assert!(read.ends_with(&words(&columns(9))), "{read:?}");
    assert_eq!(words(&lined), read, "a line at the edge");
    assert_eq!(words(&ruled(plain, &[], &[w - 8])), read);
}

/// The lines of the second column stand half a line lower at some of these.
/// Disable: `MIN_SHARPER` is 0, or `SHARPNESS_STRIPS` is 1.
#[test]
fn columns_at_different_heights_are_not_tilted() {
    for down in 0..24 {
        let (g, w, h) = columns(down);
        assert!(auto_rectify_traced(&g, w, h).is_none(), "{down} px lower");
    }
}
