//! Which way up a page is: a page lying on its side or upside down is read in
//! all four directions and the one that gives words is kept.
//!
//! **NOT a Tesseract transcode.** The network reads letters in any direction and
//! answers with confident nonsense, so the reading itself is the evidence.
//! Quarter turns only move pixels, nothing is resampled.

use crate::structured::DocPage;

/// How far a page is turned clockwise before it is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Turn {
    /// Not at all.
    #[default]
    None,
    /// A quarter turn clockwise.
    Right,
    /// Upside down.
    Half,
    /// A quarter turn counter-clockwise.
    Left,
}

impl Turn {
    /// Every direction a page is tried in when it cannot be read as it is.
    pub const OTHERS: [Self; 3] = [Self::Right, Self::Half, Self::Left];

    /// Whether width and height change places.
    #[must_use]
    pub fn is_quarter(self) -> bool {
        matches!(self, Self::Right | Self::Left)
    }

    /// Turn a grey page; returns it with its width and height.
    #[must_use]
    pub fn apply(self, grey: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
        match self {
            Self::None => (grey.to_vec(), w, h),
            Self::Right => crate::deskew::rotate90_grey(grey, w, h, 1),
            Self::Half => (grey[..w * h].iter().rev().copied().collect(), w, h),
            Self::Left => crate::deskew::rotate90_grey(grey, w, h, -1),
        }
    }

    /// Where the turned position `(x, y)` lies on the `w` x `h` page it came
    /// from. Positions are edges between pixels, as in a box.
    #[must_use]
    pub fn to_source(self, x: f64, y: f64, w: usize, h: usize) -> (f64, f64) {
        let (w, h) = (w as f64, h as f64);
        match self {
            Self::None => (x, y),
            Self::Right => (y, h - x),
            Self::Half => (w - x, h - y),
            Self::Left => (w - y, x),
        }
    }
}

/// From here on a word counts as surely read. Nonsense seldom gets there.
pub(crate) const SURE: f32 = 97.0;

/// Below this share of [`readable`] characters a page may lie the wrong way
/// round. Measured with the model's dictionaries on 29 pages (German and English,
/// prose, tables, a letter, real scans): the right way up 32 % and more, in the
/// other directions about 6 % and less. Without dictionaries nonsense upside down
/// gets to a third, so callers should have them loaded.
/// The mean confidence does not tell: nonsense from a page on its side reaches 93.6.
const MIN_READABLE_SHARE: f32 = 0.2;

/// Letters and digits in words of three and more that were surely read.
/// Nonsense from a turned page has few: single letters, or uncertain ones.
fn readable(page: &DocPage) -> usize {
    page.lines
        .iter()
        .flat_map(|l| &l.words)
        .filter(|w| w.conf >= SURE)
        .map(|w| w.text.chars().filter(|c| c.is_alphanumeric()).count())
        .filter(|&n| n >= 3)
        .sum()
}

/// Whether a page should be tried in the other directions, from its reading as
/// it is.
#[must_use]
pub fn may_be_turned(page: &DocPage) -> bool {
    let words = page.lines.iter().flat_map(|l| &l.words);
    let all: usize = words
        .map(|w| w.text.chars().filter(|c| !c.is_whitespace()).count())
        .sum();
    readable(page) as f32 <= all as f32 * MIN_READABLE_SHARE
}

/// The direction to read a page in, from its reading `as_is` and its readings
/// in the other directions. Another direction must give more than twice the
/// readable characters: a bad scan that is the right way up stays as it is.
#[must_use]
pub fn best_turn(as_is: &DocPage, turned: &[(Turn, DocPage)]) -> Turn {
    turned
        .iter()
        .map(|(t, p)| (readable(p), *t))
        .max_by_key(|&(n, _)| n)
        .filter(|&(n, _)| n > 2 * readable(as_is))
        .map_or(Turn::None, |(_, t)| t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::{DocLine, DocWord};

    fn page(words: &[(&str, f32)]) -> DocPage {
        let word = |&(text, conf): &(&str, f32)| DocWord {
            text: text.into(),
            bbox: (0, 0, 1, 1),
            conf,
            leading_space: true,
            numeric_norm: None,
        };
        DocPage {
            width: 10,
            height: 10,
            lines: vec![DocLine {
                bbox: (0, 0, 1, 1),
                words: words.iter().map(word).collect(),
                metrics: None,
            }],
        }
    }

    /// Every pixel's box maps back onto the pixel it came from.
    /// Disable: swap the two quarter turns in `to_source`.
    #[test]
    fn turned_boxes_map_back_onto_their_pixels() {
        let (w, h) = (3, 2);
        let grey: Vec<u8> = (0..6).collect();
        for turn in [Turn::None, Turn::Right, Turn::Half, Turn::Left] {
            let (out, ow, oh) = turn.apply(&grey, w, h);
            assert_eq!((ow, oh), if turn.is_quarter() { (h, w) } else { (w, h) });
            for y in 0..oh {
                for x in 0..ow {
                    let (sx, sy) = turn.to_source(x as f64 + 0.5, y as f64 + 0.5, w, h);
                    let at = sy.floor() as usize * w + sx.floor() as usize;
                    assert_eq!(out[y * ow + x], grey[at], "{turn:?} {x},{y}");
                }
            }
        }
    }

    /// Disable: drop the `n > 2 * ..` filter in `best_turn`.
    #[test]
    fn only_a_clearly_better_direction_is_taken() {
        let nonsense = page(&[("JawwnN", 88.0), ("us", 99.0)]);
        let right = page(&[("Rechnung", 99.0), ("zahlbar", 98.0)]);
        let turned = [
            (Turn::Right, page(&[("oo0o", 85.0)])),
            (Turn::Half, right.clone()),
            (Turn::Left, page(&[])),
        ];
        assert_eq!(best_turn(&nonsense, &turned), Turn::Half);
        // A poor scan the right way up keeps its direction, and so does a page
        // without any text.
        let poor = page(&[("Rechnung", 98.0), ("zxhlbqr", 60.0)]);
        assert_eq!(best_turn(&poor, &turned), Turn::None);
        assert_eq!(
            best_turn(&page(&[]), &[(Turn::Half, page(&[]))]),
            Turn::None
        );
    }

    /// Disable: compare the mean confidence instead of the readable share.
    #[test]
    fn confident_scraps_may_be_a_turned_page() {
        let scraps = [("oo", 99.0), ("I", 99.0), ("S5", 98.0), ("JawwnN", 80.0)];
        assert!(may_be_turned(&page(&scraps)));
        assert!(!may_be_turned(&page(&[
            ("Rechnung", 99.0),
            ("zxhlbqr", 60.0)
        ])));
        assert!(may_be_turned(&page(&[])));
    }
}
