//! The layout follows the page's text size: a page reads the same whether its
//! letters are 5 or 30 pixels high.

use std::path::{Path, PathBuf};
use tesseract_ocr::{image_input::parse_pgm, lstm_recognizer::Document, LstmRecognizer};

fn corpus(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(p)
}

fn page(name: &str) -> (Vec<u8>, usize, usize) {
    parse_pgm(&std::fs::read(corpus(&format!("pages/{name}.pgm"))).expect("page")).expect("PGM")
}

/// The words `recognize_document` reads, in order.
fn words(page: (Vec<u8>, usize, usize)) -> Vec<String> {
    let doc = read(page);
    let lines = doc.page.lines.iter().flat_map(|l| &l.words);
    lines.map(|w| w.text.clone()).collect()
}

fn read((grey, w, h): (Vec<u8>, usize, usize)) -> Document {
    let model = |n: &str| std::fs::read(corpus(&format!("model/eng.{n}"))).expect("model");
    let charset = String::from_utf8(model("lstm-unicharset")).expect("UTF-8");
    let r = LstmRecognizer::from_components(&model("lstm"), &charset, &model("lstm-recoder"))
        .expect("model loads");
    r.recognize_document(&grey, w, h, None, None)
        .expect("recognized")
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

/// A heading over two columns, all at three times the corpus size. The heading
/// is one line, too little for a region of its own, but it covers the gutter.
/// Disable: `heading_cut` returns `None`.
#[test]
fn a_heading_over_two_columns_does_not_join_them() {
    let (g, w, h) = page("page_07");
    // The first line is the heading, the page itself each of the columns.
    let blank = |y: usize| g[y * w..(y + 1) * w].iter().all(|&p| p > 200);
    let top = (0..h).find(|&y| !blank(y)).expect("ink");
    let end = (top..h).find(|&y| blank(y)).expect("a gap");
    let (hw, head) = (2 * w, end + 20);
    let mut two = vec![255u8; hw * (head + h)];
    for y in top..end {
        two[y * hw + 3 * w / 5..][..w].copy_from_slice(&g[y * w..][..w]);
    }
    for y in 0..h {
        for x in [0, w] {
            two[(head + y) * hw + x..][..w].copy_from_slice(&g[y * w..][..w]);
        }
    }
    let big = (0..9 * two.len())
        .map(|i| two[i / (3 * hw) / 3 * hw + i % (3 * hw) / 3])
        .collect();
    let got = words((big, 3 * hw, 3 * (head + h)));
    let truth = truth("page_07");
    assert!(got.ends_with(&[truth.clone(), truth].concat()), "{got:?}");
}

/// Gives every line of `page_07` a comma for its full stop, `k` times as large.
fn page_with_commas(k: usize) -> (Vec<u8>, usize, usize) {
    let (g, w, h) = page("page_07");
    let (bw, bh) = (k * w, k * h);
    let mut big: Vec<u8> = (0..bw * bh)
        .map(|i| g[i / bw / k * w + i % bw / k])
        .collect();
    let ink = |x: usize, y: usize| g[y * w + x] < 128;
    let inked: Vec<bool> = (0..h).map(|y| (0..w).any(|x| ink(x, y))).collect();
    let mut y = 0;
    while y < h {
        let Some(top) = (y..h).find(|&y| inked[y]) else {
            break;
        };
        let end = (top..h).find(|&y| !inked[y]).unwrap_or(h);
        y = end;
        // The full stop is the last ink of the line.
        let right = (0..w)
            .rfind(|&x| (top..end).any(|y| ink(x, y)))
            .expect("ink");
        let bottom = (top..end).rfind(|&y| ink(right, y)).expect("ink") + 1;
        let left = (0..right).rfind(|&x| !ink(x, bottom - 1)).expect("paper") + 1;
        // Its tail, a pixel longer than the stop, to the left: as in print, half
        // of a comma hangs below the line.
        let dot = k * (right + 1 - left);
        for i in 0..=dot {
            let from = k * left + dot / 3 - i / 2;
            big[(k * bottom + i) * bw + from..][..dot / 2].fill(0);
        }
    }
    (big, bw, bh)
}

/// Letters that fall apart into specks, as on a photographed page, stay with their
/// line: "security" was read as "ecurity".
/// Disable: go through `block.noise` once in `makerow_row_crops`.
#[test]
fn a_line_keeps_its_faint_first_letters() {
    let (mut g, w, h) = page("page_07");
    let dark = |g: &[u8], x: usize, y: usize| g[y * w + x] < 128;
    let mut starts = Vec::new();
    for l in read((g.clone(), w, h)).page.lines {
        if l.words[0].text.len() < 3 {
            starts.push(i32::MAX); // a word space, wider than any letter's
            continue;
        }
        let rows = l.bbox.1 as usize..l.bbox.3 as usize;
        let ink = |x: &usize| rows.clone().any(|y| dark(&g, *x, y));
        let left = (0..w).find(ink).expect("ink");
        starts.push(left as i32);
        // About two letters' width in specks of 2 x 3 px.
        for (y, x) in rows.flat_map(|y| (left..left + 20).map(move |x| (y, x))) {
            if (x - left) % 3 == 2 || y % 4 == 3 {
                g[y * w + x] = 255;
            }
        }
    }
    let lines = read((g, w, h)).page.lines;
    assert_eq!(lines.len(), starts.len());
    for (line, start) in lines.iter().zip(starts) {
        assert!(line.bbox.0 <= start, "{:?} starts after {start}", line.bbox);
    }
}

/// The mark at the end of a line is the first thing a narrow crop loses. Five of
/// the seven lines have no letter that reaches as low as a comma does.
/// Disable: leave `descent` out of the noise check in `makerow_row_crops`.
#[test]
fn every_line_keeps_its_comma_or_full_stop() {
    let marks = |page| {
        let last = |w: String| w.chars().last().filter(|c| !c.is_alphanumeric());
        words(page).into_iter().filter_map(last).collect::<String>()
    };
    for k in 1..=5 {
        let (g, w, h) = page("page_07");
        let bw = k * w;
        let big = (0..bw * k * h).map(|i| g[i / bw / k * w + i % bw / k]);
        assert_eq!(marks((big.collect(), bw, k * h)), ".......", "{k} times");
        assert_eq!(marks(page_with_commas(k)), ",,,,,,,", "{k} times");
    }
}

/// After a `1` or a quote the full stop stands further off than after other
/// letters. Here it stands four fifths of a letter off at the end of every line.
/// Disable: always use `reach` for what stands on the line in `makerow_row_crops`.
#[test]
fn a_full_stop_further_off_is_kept() {
    let (mut g, w, h) = page("page_07");
    let mut moved = 0;
    for l in read((g.clone(), w, h)).page.lines {
        let rows = l.bbox.1 as usize..l.bbox.3 as usize;
        let paper = |x: &usize| rows.clone().all(|y| g[y * w + x] > 200);
        let right = (0..w).rfind(|x| !paper(x)).expect("ink") + 1;
        let left = (0..right).rfind(paper).expect("paper") + 1;
        let letter = (0..left).rfind(|x| !paper(x)).expect("ink") + 1;
        let start = (0..w).find(|x| !paper(x)).expect("ink");
        let letters: usize = l.words.iter().map(|w| w.text.chars().count() + 1).sum();
        let to = letter + (right - start) * 4 / (letters * 5);
        assert!(to > left, "already there");
        for y in rows {
            let dot = g[y * w + left..y * w + right].to_vec();
            g[y * w + left..y * w + right].fill(255);
            g[y * w + to..][..dot.len()].copy_from_slice(&dot);
        }
        moved += 1;
    }
    let kept = read((g, w, h)).page.lines;
    let stops = kept
        .iter()
        .filter(|l| l.words.last().is_some_and(|w| w.text.ends_with('.')));
    assert_eq!((stops.count(), moved), (7, 7));
}
