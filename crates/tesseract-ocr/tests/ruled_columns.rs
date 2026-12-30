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

/// A space between paragraphs larger than the gap between the columns does not
/// have the upper halves of both read first.
/// Disable: `long_gutter` counts only without another cut.
#[test]
fn a_wide_space_across_does_not_come_before_the_columns() {
    let (g, w, h) = columns(0);
    let blank = |y: &usize| g[y * w..(y + 1) * w].iter().all(|&p| p > 200);
    let at = (h / 3..).find(blank).expect("a gap") * w;
    let apart = [&g[..at], &vec![255; 500 * w], &g[at..]].concat();
    assert_eq!(words(&(apart, w, h + 500)), words(&(g, w, h)));
}

/// Lines a third taller than they are apart, with ascenders over twice the height
/// of the small letters, are high enough for regions of their own.
/// Disable: `usual_leading` returns 0.
#[test]
fn lines_set_wide_apart_stay_together() {
    let (w, h) = (700, 7 * 64 + 40);
    let mut g = vec![255u8; w * h];
    for (line, mark) in (0..7).flat_map(|l| (0..30).map(move |m| (l, m))) {
        let base = 20 + line * 64 + 46;
        let tall = if mark % 4 == 0 { 46 } else { 20 };
        for y in base - tall..base {
            g[y * w + 20 + mark * 22..][..12].fill(0);
        }
    }
    let blocks = tesseract_ocr::xy_cut::xy_cut(&g, w, h, &Default::default());
    assert_eq!(blocks.len(), 1, "{blocks:?}");
}

/// The spaces of a justified line are as wide as a gap between columns.
/// Disable: `LINE_GAP_GLYPHS` is 1.
#[test]
fn a_single_line_is_not_cut_at_its_wide_spaces() {
    let (g, w, _) = page("page_01");
    let blank = |y: usize| g[y * w..(y + 1) * w].iter().all(|&p| p > 200);
    let top = (0..).find(|&y| !blank(y)).expect("ink");
    let end = (top..).find(|&y| blank(y)).expect("a gap") + 12;
    // Three of its spaces 20 px wider.
    let line = &g[(top - 12) * w..end * w];
    let h = line.len() / w;
    let mut wide = vec![255; (w + 60) * h];
    let paper = |x: usize| (0..h).all(|y| line[y * w + x] > 200);
    let first = (0..w).find(|&x| !paper(x)).expect("ink");
    let mut gaps = Vec::new();
    let mut run = 0;
    for x in first..w {
        run = if paper(x) { run + 1 } else { 0 };
        if run == 6 && gaps.len() < 3 {
            gaps.push(x);
        }
    }
    for y in 0..h {
        for x in 0..w {
            let to = x + 20 * gaps.iter().filter(|&&g| x >= g).count();
            wide[y * (w + 60) + to] = line[y * w + x];
        }
    }
    let blocks = tesseract_ocr::xy_cut::xy_cut(&wide, w + 60, h, &Default::default());
    assert_eq!(blocks.len(), 1, "{gaps:?} {blocks:?}");
}

/// Cells full of text are running text, but rules above and below the heading and
/// at the end say it is a table; two rules do not.
/// Disable: `region_is_ruled_table` without `framed`.
#[test]
fn a_table_of_long_cells_is_a_table() {
    let (g, w, h) = columns(0);
    let ink = |y: &usize| g[y * w..(y + 1) * w].iter().any(|&p| p < 200);
    let last = (0..h).rfind(ink).expect("ink") + 8;
    let first = (0..h).find(ink).expect("ink");
    let below_heading = (first..h).find(|y| !ink(y)).expect("a gap") + 4;
    let table = |rules: &[usize]| {
        let (g, w, h) = ruled((g.clone(), w, h), rules, &[]);
        let grey = tesseract_ocr::xy_cut::binarize_page_with(&g, w, h, Default::default());
        let part = (0, first as i32 - 12, w as i32, last as i32 + 4);
        tesseract_ocr::pageseg::region_is_ruled_table(&grey, w, h, part)
    };
    assert!(table(&[first - 8, below_heading, last]));
    assert!(!table(&[first - 8, last]));
}

/// A table in one of two columns reaches from its first rule to its last. Rules
/// between paragraphs have no columns between them, and frame nothing.
/// Disable: `has_columns` returns `true`; or `framed_tables` returns nothing.
#[test]
fn a_table_reaches_as_far_as_its_rules() {
    let (w, h) = (900, 700);
    let mut g = vec![255u8; w * h];
    let mut mark = |x: usize, y: usize, wide: usize, high: usize| {
        for y in y..y + high {
            g[y * w + x..][..wide].fill(0);
        }
    };
    // Text on the left, with rules between its paragraphs.
    for line in 0..20 {
        for i in 0..24 {
            mark(30 + i * 16, 40 + line * 32, 12, 16);
        }
    }
    for y in [30, 190, 350, 510] {
        mark(30, y, 380, 2);
    }
    // On the right three columns of cells between rules, text above and below.
    for (line, i) in (0..20).flat_map(|l| (0..24).map(move |i| (l, i))) {
        if !(6..14).contains(&line) || i % 8 < 5 {
            mark(480 + i * 16, 40 + line * 32, 12, 16);
        }
    }
    for y in [222, 254, 478] {
        mark(480, y, 380, 2);
    }
    let found = tesseract_ocr::pageseg::framed_tables(&g, w, h);
    assert_eq!(found, [(480, 222, 860, 480)]);
    let xy = tesseract_ocr::xy_cut::xy_cut_table_aware_with;
    let blocks = xy(&g, w, h, &Default::default(), &g, true);
    let at = blocks.iter().position(|b| (b.left, b.top) == (480, 222));
    let above = blocks.iter().position(|b| b.left == 480 && b.top == 40);
    assert!(above.is_some() && above < at, "{blocks:?}");
}

/// A table at the top of the second column, with text below it or without, comes
/// after the first column. Disable: the place without a block above is 0.
#[test]
fn a_table_that_opens_a_column_does_not_open_the_page() {
    let (w, h) = (900, 700);
    for text_below in [true, false] {
        let mut g = vec![255u8; w * h];
        let mut mark = |x: usize, y: usize, wide: usize, high: usize| {
            for y in y..y + high {
                g[y * w + x..][..wide].fill(0);
            }
        };
        for (line, i) in (0..20).flat_map(|l| (0..24).map(move |i| (l, i))) {
            mark(30 + i * 16, 40 + line * 32, 12, 16);
            let cell = line < 6 && i % 8 < 5;
            if cell || line > 7 && text_below {
                mark(480 + i * 16, 40 + line * 32, 12, 16);
            }
        }
        for y in [30, 62, 222] {
            mark(480, y, 380, 2);
        }
        let xy = tesseract_ocr::xy_cut::xy_cut_table_aware_with;
        let blocks = xy(&g, w, h, &Default::default(), &g, true);
        let lefts: Vec<_> = blocks.iter().map(|b| (b.left, b.top)).collect();
        let below = text_below.then_some((480, 296));
        let expected = [(30, 40), (480, 30)].into_iter().chain(below);
        assert_eq!(lefts, expected.collect::<Vec<_>>());
    }
}

/// The heading and the note of a table are one line each, too little for a region,
/// and stand close to it. Disable: `around` returns `vec![r]`.
#[test]
fn no_other_region_holds_a_table() {
    let (w, h) = (460, 330);
    let mut g = vec![255u8; w * h];
    let mut mark = |x: usize, y: usize, wide: usize, high: usize| {
        for y in y..y + high {
            g[y * w + x..][..wide].fill(0);
        }
    };
    for (line, i) in (0..9).flat_map(|l| (0..24).map(move |i| (l, i))) {
        if line == 0 || line == 8 || i % 8 < 5 {
            mark(30 + i * 16, 20 + line * 32, 12, 16);
        }
    }
    for y in [42, 74, 266] {
        mark(30, y, 380, 2);
    }
    let xy = tesseract_ocr::xy_cut::xy_cut_table_aware_with;
    let params = tesseract_ocr::xy_cut::XyCutParams {
        max_depth: 0,
        ..Default::default()
    };
    let blocks = xy(&g, w, h, &params, &g, true);
    let rows: Vec<_> = blocks.iter().map(|b| (b.top, b.bottom)).collect();
    assert_eq!(rows, [(20, 36), (42, 268), (276, 292)]);
}

/// Rules between the sections of a text column part them and frame nothing.
/// Disable: `region_is_ruled_table` takes `framed` alone.
#[test]
fn rules_between_sections_make_no_table() {
    let (one, w, h) = page("page_01");
    let inked = |y: &usize| one[y * w..(y + 1) * w].iter().any(|&p| p <= 200);
    let last = (0..h).rfind(inked).expect("ink");
    let mut g = one[..(last + 20) * w].repeat(6);
    let h = g.len() / w;
    let blank = |y: &usize| g[y * w..(y + 1) * w].iter().all(|&p| p > 200);
    let ends = (1..h).filter(|y| blank(y) && !blank(&(y - 1)));
    let gaps: Vec<usize> = ends.step_by(6).collect();
    // Wide spaces in every other section only: no column runs through all.
    for section in gaps.windows(2).step_by(2) {
        for (y, x) in (section[0]..section[1]).flat_map(|y| [130, 230, 330].map(|x| (y, x))) {
            g[y * w + x..][..30].fill(255);
        }
    }
    let (g, ..) = ruled((g, w, h), &gaps, &[]);
    let b = tesseract_ocr::xy_cut::binarize_page_with(&g, w, h, Default::default());
    let region = (0, 0, w as i32, h as i32);
    let d = tesseract_ocr::pageseg::region_table_decision(&b, w, h, region).expect("large enough");
    assert!(
        d.framed && d.score >= 2,
        "the rules alone look like a table: {d:?}"
    );
    assert!(!tesseract_ocr::pageseg::region_is_ruled_table(
        &b, w, h, region
    ));
}
