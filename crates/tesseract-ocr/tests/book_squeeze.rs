//! Letters narrowed toward a binding, on the committed pages. They are rolled
//! up as an arc of a circle, which is not the curve that is fitted.

use std::path::{Path, PathBuf};

use tesseract_ocr::fold::BoundSide;
use tesseract_ocr::squeeze::{detect_squeeze, widen};
use tesseract_ocr::straighten::straighten;
use tesseract_ocr::{image_input::parse_pgm, LstmRecognizer};

struct Page {
    grey: Vec<u8>,
    w: usize,
    h: usize,
}

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

/// Committed pages below one another, cut to the widest line: enough letters to
/// measure by, and lines that run into the binding.
fn stack(names: &[&str]) -> Page {
    let mut grey = Vec::new();
    let mut w = 0;
    for n in names {
        let bytes = std::fs::read(corpus().join(format!("pages/{n}.pgm"))).expect("fixture");
        let (g, pw, _) = parse_pgm(&bytes).expect("PGM");
        w = pw;
        let inked = |r: &[u8]| r.iter().any(|&v| v < 128);
        let rows: Vec<&[u8]> = g.chunks_exact(w).collect();
        let from = rows.iter().position(|r| inked(r)).expect("ink");
        let to = rows.iter().rposition(|r| inked(r)).expect("ink");
        rows[from.saturating_sub(12)..(to + 12).min(rows.len())]
            .iter()
            .for_each(|r| grey.extend_from_slice(r));
    }
    let dark = |x: &usize| grey.iter().skip(*x).step_by(w).any(|&v| v < 128);
    let cut = ((0..w).rev().find(dark).expect("ink") + 10).min(w);
    let grey: Vec<u8> = grey
        .chunks_exact(w)
        .flat_map(|r| r[..cut].to_vec())
        .collect();
    Page {
        h: grey.len() / cut,
        w: cut,
        grey,
    }
}

const STACK: [&str; 5] = ["page_01", "page_02", "page_03", "page_04", "page_05"];

/// `p` as seen from straight above when its half toward `side` rolls up to
/// `degrees`.
fn roll(p: &Page, side: BoundSide, degrees: f64) -> Page {
    let mut seen = vec![0.0];
    for x in 0..p.w {
        let u = (x as f64 + 0.5) / p.w as f64;
        let turned = (2.0 * u - 1.0).max(0.0) * degrees.to_radians();
        seen.push(seen[x] + turned.cos());
    }
    let w = seen[p.w] as usize;
    let mut grey = Vec::with_capacity(w * p.h);
    for row in p.grey.chunks_exact(p.w) {
        // Every seen column averages the paper it covers.
        let mut out = vec![0.0; w + 1];
        for (x, e) in seen.windows(2).enumerate() {
            let from = if side == BoundSide::Right {
                x
            } else {
                p.w - 1 - x
            };
            let v = f64::from(row[from]);
            let split = (e[0].floor() + 1.0).min(e[1]);
            out[e[0] as usize] += v * (split - e[0]);
            if e[1] > split {
                out[split as usize] += v * (e[1] - split);
            }
        }
        out.truncate(w);
        if side == BoundSide::Left {
            out.reverse();
        }
        grey.extend(out.iter().map(|v| v.round() as u8));
    }
    Page { grey, w, h: p.h }
}

#[test]
fn the_letters_tell_how_much_is_squeezed_and_where() {
    let flat = stack(&STACK);
    for side in [BoundSide::Left, BoundSide::Right] {
        for degrees in [50.0, 65.0] {
            let p = roll(&flat, side, degrees);
            let s = detect_squeeze(&p.grey, p.w, p.h, None).expect("squeezed");
            assert_eq!(s.side, side, "{degrees}");
            let (_, w, step) = widen(&p.grey, p.w, p.h, s);
            // The free edge keeps its letters, the bound one gets the room.
            let near = |x: usize| step.to_source_x(x as f64);
            let (left, right) = (near(20), p.w as f64 - near(w - 20));
            let (free, bound) = match side {
                BoundSide::Left => (right, left),
                BoundSide::Right => (left, right),
            };
            assert!((free - 20.0).abs() < 1.0 && bound < 16.0, "{free} {bound}");
            let (lost, left) = (flat.w - p.w, flat.w.abs_diff(w));
            assert!(
                3 * left < lost,
                "{side:?} {degrees}: {} wide, seen {}, widened to {w}",
                flat.w,
                p.w
            );
        }
    }
}

/// The silent half, on the very pages the test above squeezes.
#[test]
fn a_flat_page_is_left_alone() {
    let later = ["page_06", "page_07", "page_08", "page_09", "page_10"];
    for names in [STACK, later] {
        let p = stack(&names);
        assert_eq!(detect_squeeze(&p.grey, p.w, p.h, None), None, "{names:?}");
    }
    // Squeezed, but with too few letters to tell.
    let p = roll(&stack(&["page_07"]), BoundSide::Right, 65.0);
    assert_eq!(detect_squeeze(&p.grey, p.w, p.h, None), None);
}

/// A flatbed scan: no line bends, so only the squeeze shows the fold. What the
/// squeeze took is read again, commas and stops included, and every widened
/// pixel leads back to its ink.
#[test]
fn squeezed_text_is_read_again() {
    let flat = stack(&STACK);
    let p = roll(&flat, BoundSide::Right, 86.0);
    let s = straighten(&p.grey, p.w, p.h, false, true).expect("widened");
    assert!(s.fold().is_none() && s.squeeze().is_some());
    assert!(s.in_fold(s.w as f64 - 5.0, 50.0) && !s.in_fold(5.0, 50.0));

    let (mut dark, mut wrong) = (0u32, 0u32);
    for i in (0..s.grey.len()).filter(|&i| s.grey[i] < 60) {
        let (x, y) = s.to_source((i % s.w) as f64 + 0.5, (i / s.w) as f64);
        let (x, y) = (x as usize, y.round() as usize);
        let near = &p.grey[y * p.w + x.saturating_sub(1)..=y * p.w + (x + 1).min(p.w - 1)];
        dark += 1;
        wrong += u32::from(near.iter().all(|&v| v >= 128));
    }
    assert!(dark > 1000 && 100 * wrong < dark, "{wrong} of {dark}");

    let model = |n: &str| std::fs::read(corpus().join(format!("model/eng.{n}"))).expect("model");
    let charset = String::from_utf8(model("lstm-unicharset")).expect("utf-8");
    let r = LstmRecognizer::from_components(&model("lstm"), &charset, &model("lstm-recoder"))
        .expect("the committed model loads");
    let words = |grey: &[u8], w: usize, h: usize| -> Vec<String> {
        let doc = r.recognize_document(grey, w, h, None, None).expect("read");
        let text = doc.json.split("\"plain_text\":\"").nth(1).expect("text");
        let text = text.split("\",").next().expect("end").replace("\\n", " ");
        text.split_whitespace().map(str::to_owned).collect()
    };
    let want = words(&flat.grey, flat.w, flat.h);
    let missed = |got: Vec<String>| {
        let mut got = got;
        want.iter()
            .filter(|w| match got.iter().position(|g| g == *w) {
                Some(i) => {
                    got.remove(i);
                    false
                }
                None => true,
            })
            .count()
    };
    let before = missed(words(&p.grey, p.w, p.h));
    let after = missed(words(&s.grey, s.w, s.h));
    assert!(before >= 8, "the fixture must hurt ({before} words)");
    assert!(4 * after <= before, "{before} words missed, now {after}");
}
