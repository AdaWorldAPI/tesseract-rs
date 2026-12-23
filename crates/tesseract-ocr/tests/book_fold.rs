//! Book fold (Buchfalz) against rotation and trapezoid, on the committed pages.
//!
//! `curl` bends a page the way a binding does: flat, then a growing vertical
//! displacement toward one edge, different at the top and at the bottom.

use std::path::{Path, PathBuf};

use tesseract_ocr::deskew::rotate_am_gray;
use tesseract_ocr::fold::{detect_fold, BoundSide};
use tesseract_ocr::rectify::{rectify_grey, ShearRamp};
use tesseract_ocr::straighten::{straighten, Straightened};
use tesseract_ocr::{image_input::parse_pgm, LstmRecognizer};

struct Page {
    grey: Vec<u8>,
    w: usize,
    h: usize,
}

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

fn page(name: &str) -> Page {
    let bytes = std::fs::read(corpus().join(name)).expect("committed fixture");
    let (grey, w, h) = parse_pgm(&bytes).expect("PGM");
    Page { grey, w, h }
}

/// The page cut off just right of its text: a left-hand page, whose lines run
/// into the binding.
fn cut_to_text(p: &Page) -> Page {
    let inked = |x: &usize| (0..p.h).any(|y| p.grey[y * p.w + x] < 128);
    let w = ((0..p.w).rev().find(inked).expect("ink") + 10).min(p.w);
    let rows = (0..p.h).flat_map(|y| p.grey[y * p.w..y * p.w + w].to_vec());
    Page {
        grey: rows.collect(),
        w,
        h: p.h,
    }
}

/// Bend `p` toward `side` from `start` (fraction of the width from the free
/// edge) by `shift` pixels at mid height, plus `spread` from top to bottom.
fn curl(p: &Page, side: BoundSide, start: f64, shift: f64, spread: f64) -> Page {
    let (w, h) = (p.w, p.h);
    let margin = (shift.abs() + spread.abs()).ceil() as usize + 2;
    let out_h = h + 2 * margin;
    let mut grey = vec![255u8; w * out_h];
    for x in 0..w {
        let u = x as f64 / w as f64;
        let from_free = if side == BoundSide::Right { u } else { 1.0 - u };
        let bend = ((from_free - start) / (1.0 - start)).max(0.0).powi(2);
        for y in 0..out_h {
            let y0 = y as f64 - margin as f64;
            let s = (y0 - shift * bend + 0.5 * spread * bend) / (1.0 + spread * bend / h as f64);
            if s < 0.0 || s > (h - 1) as f64 {
                continue;
            }
            let (lo, f) = (s as usize, s.fract());
            let hi = (lo + 1).min(h - 1);
            let v = f64::from(p.grey[lo * w + x]) * (1.0 - f) + f64::from(p.grey[hi * w + x]) * f;
            grey[y * w + x] = v as u8;
        }
    }
    Page { grey, w, h: out_h }
}

#[test]
fn a_curled_page_shows_its_fold_and_the_side_it_is_bound_on() {
    for name in [
        "pages/page_01.pgm",
        "pages/page_04.pgm",
        "pages/page_08.pgm",
    ] {
        let flat = cut_to_text(&page(name));
        for side in [BoundSide::Left, BoundSide::Right] {
            for shift in [24.0, 40.0] {
                let p = curl(&flat, side, 0.6, shift, 0.0);
                let fold = detect_fold(&p.grey, p.w, p.h)
                    .unwrap_or_else(|| panic!("{name} {side:?} {shift}: no fold found"));
                assert_eq!(fold.side, side, "{name} {shift}");
                // Loose on purpose: a later start trades off against depth.
                assert!(
                    (fold.shift - shift).abs() < 0.4 * shift,
                    "{name} {side:?}: measured {:.1} of {shift}",
                    fold.shift
                );
            }
        }
    }
}

/// The separation itself: what bends rows straight across the page, or not at
/// all, is not a fold.
#[test]
fn rotation_trapezoid_tables_columns_and_light_are_not_a_fold() {
    for name in [
        "pages/page_02.pgm",
        "pages/page_06.pgm",
        "pages/page_furniture.pgm",
        "quality/skew_m025.pgm",
        "quality/skew_p015.pgm",
        "quality/skew_p050.pgm",
        "quality/resgrid.pgm",
        "quality/uneven_linear_060.pgm",
        "lab/lab_table_ruled.pgm",
    ] {
        let p = page(name);
        assert_eq!(detect_fold(&p.grey, p.w, p.h), None, "{name} as it is");
        // About five degrees of slope change from top to bottom.
        let ramp = ShearRamp {
            m0: 0.0,
            m1: 0.086 * (512.0 / p.w as f32) / p.h as f32,
        };
        let (key, kh) = rectify_grey(&p.grey, p.w, p.h, &ramp);
        assert_eq!(detect_fold(&key, p.w, kh), None, "{name} keystoned");
    }
    let p = page("pages/page_04.pgm");
    let tilted = rotate_am_gray(&p.grey, p.w, p.h, 3.0_f32.to_radians(), 255);
    assert_eq!(detect_fold(&tilted, p.w, p.h), None, "rotated");
}

fn read(r: &LstmRecognizer, grey: &[u8], w: usize, h: usize) -> String {
    let doc = r
        .recognize_document(grey, w, h, None, None)
        .expect("recognized");
    let json = doc.json;
    let key = "\"plain_text\":\"";
    let from = json.find(key).expect("plain_text") + key.len();
    let to = from + json[from..].find("\",").expect("end");
    json[from..to].replace("\\n", " ")
}

/// Characters of the ground truth not read, as a share.
fn error_rate(got: &str, want: &str) -> f64 {
    let chars = |s: &str| -> Vec<char> {
        let words: Vec<&str> = s.split_whitespace().collect();
        words.join(" ").chars().collect()
    };
    let (a, b) = (chars(got), chars(want));
    let mut d: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut diagonal = d[0];
        d[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let next = (d[j + 1] + 1)
                .min(d[j] + 1)
                .min(diagonal + usize::from(ca != cb));
            diagonal = d[j + 1];
            d[j + 1] = next;
        }
    }
    d[b.len()] as f64 / b.len() as f64
}

/// Share of dark straightened pixels with no source ink within two pixels.
fn misplaced(s: &Straightened, p: &Page) -> f64 {
    let (mut dark, mut wrong) = (0u32, 0u32);
    for (i, _) in s.grey.iter().enumerate().filter(|(_, &v)| v < 60) {
        let (x, y) = s.to_source((i % s.w) as f64, (i / s.w) as f64);
        let (x, y) = (x.round() as i64, y.round() as i64);
        let hit = (-2..=2).any(|dy| {
            (-2..=2).any(|dx| {
                let (x, y) = (x + dx, y + dy);
                (0..p.w as i64).contains(&x)
                    && (0..p.h as i64).contains(&y)
                    && p.grey[y as usize * p.w + x as usize] < 128
            })
        });
        dark += 1;
        wrong += u32::from(!hit);
    }
    assert!(dark > 1000, "the page must hold ink");
    f64::from(wrong) / f64::from(dark)
}

/// Lines that run into the binding are unreadable curled and read again once
/// flattened, no ink is lost, and every pixel maps back to the scan.
#[test]
fn text_running_into_the_binding_is_read_again() {
    let model = |n: &str| std::fs::read(corpus().join(format!("model/eng.{n}"))).expect("model");
    let charset = String::from_utf8(model("lstm-unicharset")).expect("utf-8");
    let r = LstmRecognizer::from_components(&model("lstm"), &charset, &model("lstm-recoder"))
        .expect("the committed model loads");
    let want = std::fs::read_to_string(corpus().join("pages/page_04.gt.txt")).expect("text");
    let p = curl(
        &cut_to_text(&page("pages/page_04.pgm")),
        BoundSide::Right,
        0.6,
        40.0,
        0.0,
    );
    let curled = error_rate(&read(&r, &p.grey, p.w, p.h), &want);
    assert!(curled > 0.1, "the fixture must hurt ({curled:.3})");

    let s = straighten(&p.grey, p.w, p.h, true, true).expect("straightened");
    assert_eq!(s.fold().map(|f| f.side), Some(BoundSide::Right));
    let flat = error_rate(&read(&r, &s.grey, s.w, s.h), &want);
    assert!(flat < 0.01, "flattened page still misses {flat:.3}");

    let ink = |g: &[u8]| g.iter().map(|&v| f64::from(255 - v)).sum::<f64>();
    assert!(ink(&s.grey) > 0.99 * ink(&p.grey), "ink was cropped");
    assert!(misplaced(&s, &p) < 0.01);
}
