//! The layout follows the page's text size: a page reads the same whether its
//! letters are 5 or 30 pixels high.

use std::path::{Path, PathBuf};
use tesseract_ocr::{image_input::parse_pgm, LstmRecognizer};

fn corpus(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(p)
}

fn page(name: &str) -> (Vec<u8>, usize, usize) {
    parse_pgm(&std::fs::read(corpus(&format!("pages/{name}.pgm"))).expect("page")).expect("PGM")
}

/// The words `recognize_document` reads, in order.
fn words((grey, w, h): (Vec<u8>, usize, usize)) -> Vec<String> {
    let model = |n: &str| std::fs::read(corpus(&format!("model/eng.{n}"))).expect("model");
    let charset = String::from_utf8(model("lstm-unicharset")).expect("UTF-8");
    let r = LstmRecognizer::from_components(&model("lstm"), &charset, &model("lstm-recoder"))
        .expect("model loads");
    let doc = r
        .recognize_document(&grey, w, h, None, None)
        .expect("recognized");
    let lines = doc.page.lines.iter().flat_map(|l| &l.words);
    lines.map(|w| w.text.clone()).collect()
}

fn truth(name: &str) -> Vec<String> {
    let text = std::fs::read_to_string(corpus(&format!("pages/{name}.gt.txt"))).expect("truth");
    text.split_whitespace().map(str::to_owned).collect()
}

/// At three times the size every line is over 24 px high. Lines used to be cut
/// into words and letters, and their full stops were dropped as small blobs.
/// Disable: `for_text` returns `*self`; or drop `filtered.small` in `seed_block`.
#[test]
fn a_page_three_times_as_large_reads_the_same() {
    let (g, w, h) = page("page_07");
    let big = (0..9 * w * h)
        .map(|i| g[i / (3 * w) / 3 * w + i % (3 * w) / 3])
        .collect();
    assert_eq!(words((big, 3 * w, 3 * h)), truth("page_07"));
}

/// At half size the letters are 5 px high, under the line finder's 7 px for
/// noise, and a line came out three lines high.
/// Disable: `measure_unit` returns 1.
#[test]
fn a_page_half_as_large_still_reads() {
    let (g, w, h) = page("page_07");
    let (hw, hh) = (w / 2, h / 2);
    let mean = |i: usize| {
        let at = 2 * (i / hw) * w + 2 * (i % hw);
        let sum: u32 = [at, at + 1, at + w, at + w + 1]
            .iter()
            .map(|&p| u32::from(g[p]))
            .sum();
        (sum / 4) as u8
    };
    let got = words(((0..hw * hh).map(mean).collect(), hw, hh));
    let truth = truth("page_07");
    let right = got.iter().zip(&truth).filter(|(a, b)| a == b).count();
    assert_eq!(got.len(), truth.len(), "{got:?}");
    assert!(
        right + 2 >= truth.len(),
        "{right} of {}: {got:?}",
        truth.len()
    );
}
