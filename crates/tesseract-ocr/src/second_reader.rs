//! The second reader for lines our own reader is unsure of: PaddleOCR's
//! `latin_PP-OCRv5_mobile_rec` (Apache-2.0), run by
//! [`tesseract_recognizer::onnx`]. **NOT a Tesseract transcode.**
//!
//! It gets a line's crop when one of the line's words has a confidence below
//! [`UNSURE`] or the line came back empty. On the hard scans of 2026-12-25 that
//! took the wrong characters from 12.2 to 7.5 %, against 7.4 % when it read
//! everything; of 70 clean lines it got one. The weakest word decides, not the
//! line's average, behind which a bad word hides (8.0 %).
//!
//! Two things it needs, both measured:
//! - **Only its own line.** Slices of the lines above and below make it
//!   stumble: [`own_rows`].
//! - **Room for the letters.** It answers once per eight pixels, too seldom for
//!   long lines of small letters. An unsure line is read again
//!   [`WIDER`] and the surer reading stays.
//!
//! It swallows spaces in small print ("Opticalcharacter readersturn"), which
//! search cannot forgive. Our own reader misreads letters there, not gaps, so a
//! space it saw comes back where the paper has a gap too ([`with_our_spaces`]).

use std::path::Path;

use tesseract_core::dawg::PermuterType;
use tesseract_core::{UniCharSet, WordResult};
use tesseract_recognizer::onnx::{OnnxError, OnnxModel, Tensor};

use crate::squeeze::lanczos3;

/// A line with a word below this confidence goes to the second reader.
pub const UNSURE: f32 = 98.0;

/// The height the model reads at.
const HEIGHT: usize = 48;
/// How much wider an unsure line is read the second time.
const WIDER: f64 = 1.5;
/// The model answers once per this many pixels.
const STEP: usize = 8;
/// The widest input; a longer line is squeezed into it.
const MAX_WIDTH: usize = 4800;
/// The mean certainty from which the first reading is not doubted.
const SURE: f32 = 0.98;

/// The narrowest gap between two words, by the line's height. Narrower ones are
/// letters our own reader drew apart: 0.08 still broke words, 0.2 lost real
/// spaces.
const WORD_GAP: f64 = 0.16;

/// Why the second reader could not be loaded.
#[derive(Debug)]
pub enum SecondReaderError {
    /// A file could not be read.
    Io(std::io::Error),
    /// The model could not be loaded or run.
    Model(OnnxError),
    /// The list of characters does not belong to the model.
    Characters,
}

impl std::fmt::Display for SecondReaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Model(e) => write!(f, "{e}"),
            Self::Characters => write!(f, "the list of characters does not belong to the model"),
        }
    }
}

impl std::error::Error for SecondReaderError {}

/// The loaded second reader. Threads can share it.
#[derive(Debug)]
pub struct SecondReader {
    model: OnnxModel,
    characters: Vec<String>,
}

/// One character, where the model saw it and how sure it was.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    text: String,
    /// Its place along the crop, in crop pixels.
    x: f64,
    certainty: f32,
}

impl SecondReader {
    /// The model's file name beside the other models.
    pub const MODEL: &'static str = "latin_ppocrv5_rec.onnx";
    /// Its list of characters.
    pub const CHARACTERS: &'static str = "latin_ppocrv5_rec.dict.txt";

    /// Loads the reader from the directory that holds the other models.
    ///
    /// # Errors
    /// [`SecondReaderError`] when a file is missing or does not fit.
    pub fn from_dir(dir: &Path) -> Result<Self, SecondReaderError> {
        let read = |name| std::fs::read(dir.join(name)).map_err(SecondReaderError::Io);
        let characters = String::from_utf8(read(Self::CHARACTERS)?)
            .map_err(|_| SecondReaderError::Characters)?;
        Self::from_components(&read(Self::MODEL)?, &characters)
    }

    /// Loads the reader from the model and its characters, one per line.
    ///
    /// # Errors
    /// [`SecondReaderError`] when they do not fit.
    pub fn from_components(model: &[u8], characters: &str) -> Result<Self, SecondReaderError> {
        let model = OnnxModel::from_bytes(model).map_err(SecondReaderError::Model)?;
        // Class 0 is "nothing here", the last one the space.
        let mut classes = vec![String::new()];
        classes.extend(characters.lines().map(str::to_owned));
        classes.push(" ".to_owned());
        let blank = Tensor {
            shape: vec![1, 3, HEIGHT, STEP * 4],
            data: vec![0.0; 3 * HEIGHT * STEP * 4],
        };
        let out = model.run(blank).map_err(SecondReaderError::Model)?;
        if out.shape.len() != 3 || out.shape[2] != classes.len() {
            return Err(SecondReaderError::Characters);
        }
        Ok(Self {
            model,
            characters: classes,
        })
    }

    /// Reads a line's grey crop, `line_box` being its place on the page
    /// (left, bottom, right, top; upward) and `own` the words our own reader
    /// found in it. Empty when it finds no text.
    ///
    /// A character `charset` does not have is kept in [`WordResult::text`].
    #[must_use]
    pub fn read(
        &self,
        crop: &[u8],
        w: usize,
        h: usize,
        line_box: (i32, i32, i32, i32),
        charset: &UniCharSet,
        own: &[WordResult],
    ) -> Vec<WordResult> {
        if w < 3 || h < 6 || crop.len() != w * h {
            return Vec::new();
        }
        let mut crop = std::borrow::Cow::Borrowed(crop);
        let mut seen = self.best_look(&crop, w);
        // Ink at the edge is a neighbouring line's, or an accent of this one's.
        // Only the reading tells: the neighbour's makes it less sure.
        if let Some(own) = own_rows(&crop, w) {
            let without = self.best_look(&own, w);
            if certainty(&without) > certainty(&seen) {
                (crop, seen) = (own.into(), without);
            }
        }
        let ink = ink_columns(&crop, w);
        let scale = w as f64 / f64::from((line_box.2 - line_box.0).max(1));
        let edge = |x: i32| f64::from(x - line_box.0) * scale;
        let gaps: Vec<(f64, f64)> = own
            .windows(2)
            .filter_map(|p| Some((p[0].char_boxes.last()?.2, p[1].char_boxes.first()?.0)))
            .map(|(end, start)| (edge(end), edge(start)))
            .collect();
        let least = WORD_GAP * (crop.len() / w) as f64;
        words(
            &with_our_spaces(seen, &gaps, &ink, least),
            &ink,
            line_box,
            charset,
        )
    }

    /// The surer one of the line as it is and drawn wider, which is only tried
    /// when needed.
    fn best_look(&self, crop: &[u8], w: usize) -> Vec<Seen> {
        let first = self.look(crop, w, 1.0);
        if certainty(&first) >= SURE {
            return first;
        }
        let wider = self.look(crop, w, WIDER);
        if certainty(&wider) > certainty(&first) {
            wider
        } else {
            first
        }
    }

    /// One reading of the line, at `stretch` times its width.
    fn look(&self, crop: &[u8], w: usize, stretch: f64) -> Vec<Seen> {
        let h = crop.len() / w;
        let line_w = (HEIGHT as f64 * w as f64 * stretch / h as f64).ceil() as usize;
        let line_w = line_w.clamp(STEP, MAX_WIDTH);
        let width = line_w.next_multiple_of(STEP);
        let line = resize(crop, w, line_w, HEIGHT);
        // The room behind the line is mid grey, as the model was trained.
        let mut plane = vec![0.0f32; HEIGHT * width];
        for (to, from) in plane.chunks_exact_mut(width).zip(line.chunks_exact(line_w)) {
            for (t, f) in to.iter_mut().zip(from) {
                *t = f / 127.5 - 1.0;
            }
        }
        let x = Tensor {
            shape: vec![1, 3, HEIGHT, width],
            data: plane.repeat(3),
        };
        // A line of this shape always fits the model `from_components` tried.
        let Ok(out) = self.model.run(x) else {
            return Vec::new();
        };
        let scale = w as f64 / line_w as f64;
        let mut seen = Vec::new();
        let mut last = 0;
        for (t, row) in out.data.chunks_exact(self.characters.len()).enumerate() {
            let (class, &p) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap_or((0, &0.0));
            if class != 0 && class != last {
                seen.push(Seen {
                    text: self.characters[class].clone(),
                    x: ((t as f64 + 0.5) * STEP as f64 * scale).min(w as f64),
                    certainty: p,
                });
            }
            last = class;
        }
        seen
    }
}

/// A line that a large initial opens, which our own line finder leaves out.
#[derive(Clone, Debug)]
pub(crate) struct Opening {
    /// The initial and the whole line beside it, with nothing else in it.
    pub(crate) crop: Vec<u8>,
    pub(crate) w: usize,
    /// The crop's left edge, and the initial's edges, on the page.
    pub(crate) left: i32,
    pub(crate) initial: (i32, i32),
    /// The space between the initial and the line is as wide as one between words.
    pub(crate) apart: bool,
}

impl SecondReader {
    /// Puts a large initial, and what touches it, before the `words` of the line
    /// it opens. It is read together with the first two of them, and only counts
    /// if the first and the start of the second come out as they were read
    /// before: "Alicewas" for "ice was".
    pub(crate) fn open_line(
        &self,
        opening: &Opening,
        words: &mut Vec<WordResult>,
        charset: &UniCharSet,
    ) {
        let text = |w: &WordResult| crate::renderer::word_text(charset, w);
        let Some(first) = words.first() else { return };
        let whole = text(first);
        let own = whole.trim_start_matches(|c: char| !c.is_alphanumeric());
        let second = words.get(1).map(text).unwrap_or_default();
        let known: String = own.chars().chain(second.chars().take(2)).collect();
        let Some(&(_, bottom, _, top)) = first.char_boxes.first() else {
            return;
        };
        // Up to the third word: our boxes often end before a word does.
        let w = opening.w;
        let third = words.get(2).and_then(|w| w.char_boxes.first());
        let cut = third.map_or(w, |b| usize::try_from(b.0 - opening.left).unwrap_or(0));
        let cut = cut.min(w);
        if own.is_empty() || known.chars().count() < 3 || cut < 3 {
            return;
        }
        let crop: Vec<u8> = opening
            .crop
            .chunks_exact(w)
            .flat_map(|row| &row[..cut])
            .copied()
            .collect();
        let line_box = (opening.left, bottom, opening.left + cut as i32, top);
        let read = self.read(&crop, cut, crop.len() / cut, line_box, charset, &[]);
        let seen: String = read.iter().map(text).collect();
        let Some(new) = seen.find(&known).map(|at| &seen[..at]) else {
            return;
        };
        let letters = new.chars().count();
        if !(1..=3).contains(&letters)
            || !new.chars().all(char::is_alphabetic)
            || !new.chars().next().is_some_and(char::is_uppercase)
        {
            return;
        }
        let sure = read[0].certs[0];
        let (from, to) = opening.initial;
        let boxes = (0..letters as i32).map(|i| {
            let x = |i: i32| from + (to - from) * i / letters as i32;
            (x(i), bottom, x(i + 1), top)
        });
        let id = |c: char| {
            charset
                .unichar_to_id(&c.to_string())
                .map_or(0, |i| i as i32)
        };
        let mut opened = WordResult {
            unichar_ids: new.chars().map(id).collect(),
            text: Some(new.to_owned()),
            certs: vec![sure; letters],
            ratings: vec![0.0; letters],
            char_boxes: boxes.collect(),
            permuter: PermuterType::TopChoicePerm,
            space_certainty: 0.0,
            leading_space: false,
        };
        // "A cat" and "I think", but not "Z wischen".
        if opening.apart && matches!(new, "A" | "I" | "O") {
            words[0].leading_space = true;
            words.insert(0, opened);
            return;
        }
        opened.text = Some(new.to_owned() + own);
        let junk = whole.chars().count() - own.chars().count();
        let first = &mut words[0];
        opened
            .unichar_ids
            .extend(first.unichar_ids.iter().skip(junk));
        opened.certs.extend(first.certs.iter().skip(junk));
        opened.ratings.extend(first.ratings.iter().skip(junk));
        opened.char_boxes.extend(first.char_boxes.iter().skip(junk));
        opened.permuter = first.permuter;
        *first = opened;
    }
}

/// How sure a reading is: the mean over its characters, 0 for none.
fn certainty(seen: &[Seen]) -> f32 {
    seen.iter().map(|s| s.certainty).sum::<f32>() / seen.len().max(1) as f32
}

/// The grey level between ink and paper (Otsu).
fn ink_level(grey: &[u8]) -> u8 {
    let mut count = [0u64; 256];
    grey.iter().for_each(|&g| count[usize::from(g)] += 1);
    let total = grey.len() as f64;
    let sum: f64 = count
        .iter()
        .enumerate()
        .map(|(g, &n)| g as f64 * n as f64)
        .sum();
    let (mut n, mut below, mut best) = (0.0, 0.0, (0.0, 0));
    for (g, &c) in count.iter().enumerate() {
        n += c as f64;
        below += g as f64 * c as f64;
        if n > 0.0 && n < total {
            let apart = (sum * n / total - below).powi(2) / (n * (total - n));
            if apart > best.0 {
                best = (apart, g as u8);
            }
        }
    }
    best.1
}

/// The line's own rows. A crop is generous, so it often holds slices of the
/// neighbouring lines. Where ink touches the crop's upper or lower edge, the
/// crop ends at the emptiest row of the outer third, with some paper put on.
/// `None` when there is nothing to cut off.
fn own_rows(crop: &[u8], w: usize) -> Option<Vec<u8>> {
    let h = crop.len() / w;
    if h < 12 {
        return None;
    }
    let level = ink_level(crop);
    let ink: Vec<usize> = crop
        .chunks_exact(w)
        .map(|row| row.iter().filter(|&&g| g <= level).count())
        .collect();
    let third = h * 35 / 100;
    let emptiest = |rows: &mut dyn Iterator<Item = &usize>| {
        let rows: Vec<usize> = rows.copied().collect();
        if rows[0] == 0 && rows[1] == 0 {
            return 0;
        }
        (0..third).min_by_key(|&i| rows[i]).unwrap_or(0)
    };
    let top = emptiest(&mut ink.iter());
    let bottom = h - emptiest(&mut ink.iter().rev());
    if top == 0 && bottom == h {
        return None;
    }
    let own = &crop[top * w..bottom * w];
    let paper = {
        let mut g = own.to_vec();
        let at = g.len() * 4 / 5;
        *g.select_nth_unstable(at).1
    };
    let room = vec![paper; ((bottom - top) / 10).max(1) * w];
    let mut out = Vec::with_capacity(own.len() + 2 * room.len());
    if top > 0 {
        out.extend_from_slice(&room);
    }
    out.extend_from_slice(own);
    if bottom < h {
        out.extend_from_slice(&room);
    }
    Some(out)
}

/// Lanczos, one direction after the other; a smaller result averages over
/// everything it covers.
fn resize(grey: &[u8], w: usize, to_w: usize, to_h: usize) -> Vec<f32> {
    let h = grey.len() / w;
    let weights = |from: usize, to: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = from as f64 / to as f64;
        let wide = scale.max(1.0);
        (0..to)
            .map(|i| {
                let c = (i as f64 + 0.5) * scale;
                let lo = (c - 3.0 * wide).floor().max(0.0) as usize;
                let hi = ((c + 3.0 * wide).ceil() as usize).min(from);
                let k: Vec<f64> = (lo..hi)
                    .map(|p| lanczos3((p as f64 + 0.5 - c) / wide))
                    .collect();
                let sum: f64 = k.iter().sum();
                (lo, k.iter().map(|v| (v / sum) as f32).collect())
            })
            .collect()
    };
    let columns = weights(w, to_w);
    let mut rows = Vec::with_capacity(to_w * h);
    for row in grey.chunks_exact(w) {
        rows.extend(columns.iter().map(|(lo, k)| {
            let part = k.iter().zip(&row[*lo..]);
            part.map(|(k, &g)| k * f32::from(g)).sum::<f32>()
        }));
    }
    let mut out = vec![0.0f32; to_w * to_h];
    for (to, (lo, k)) in out.chunks_exact_mut(to_w).zip(weights(h, to_h)) {
        for (i, k) in k.iter().enumerate() {
            let from = &rows[(lo + i) * to_w..(lo + i + 1) * to_w];
            to.iter_mut().zip(from).for_each(|(t, f)| *t += k * f);
        }
        to.iter_mut().for_each(|t| *t = t.clamp(0.0, 255.0));
    }
    out
}

/// Which columns of the crop hold ink.
fn ink_columns(crop: &[u8], w: usize) -> Vec<bool> {
    let level = ink_level(crop);
    let mut ink = vec![false; w];
    for row in crop.chunks_exact(w) {
        ink.iter_mut().zip(row).for_each(|(i, &g)| *i |= g <= level);
    }
    ink
}

/// Puts back the spaces our own reader saw, as `gaps` between its words, and the
/// other one did not: between two characters with at least `least` columns free of
/// ink that touch such a gap.
fn with_our_spaces(seen: Vec<Seen>, gaps: &[(f64, f64)], ink: &[bool], least: f64) -> Vec<Seen> {
    let mut out: Vec<Seen> = Vec::with_capacity(seen.len());
    for next in seen {
        let before = out.last().filter(|p| !is_space(p) && !is_space(&next));
        let space = before.and_then(|p| {
            let free = widest_free(ink, p.x as usize, next.x as usize)?;
            if (free.len() as f64) < least {
                return None;
            }
            let (from, to) = (free.start as f64, free.end as f64);
            let ours = gaps
                .iter()
                .any(|&(end, start)| end.max(from) < start.min(to));
            ours.then_some((from + to) / 2.0)
        });
        if let Some(x) = space {
            out.push(Seen {
                text: " ".into(),
                x,
                certainty: next.certainty,
            });
        }
        out.push(next);
    }
    out
}

fn is_space(s: &Seen) -> bool {
    s.text.trim().is_empty()
}

/// The widest run of columns without ink in `from..to`.
fn widest_free(ink: &[bool], from: usize, to: usize) -> Option<std::ops::Range<usize>> {
    let (mut best, mut start) = (0..0, from);
    for x in from..=to.min(ink.len()) {
        if x == to.min(ink.len()) || ink[x] {
            if x - start > best.len() {
                best = start..x;
            }
            start = x + 1;
        }
    }
    (!best.is_empty()).then_some(best)
}

/// The characters as words with boxes. A word reaches from the space before it
/// to the space after it, less the empty columns; its characters meet halfway.
fn words(
    seen: &[Seen],
    ink: &[bool],
    line_box: (i32, i32, i32, i32),
    charset: &UniCharSet,
) -> Vec<WordResult> {
    let (left, bottom, right, top) = line_box;
    let w = ink.len() as f64;
    let mut out: Vec<WordResult> = Vec::new();
    let mut from = 0.0;
    let mut rest = seen;
    while !rest.is_empty() {
        let n = rest.iter().position(is_space);
        let (word, after) = rest.split_at(n.unwrap_or(rest.len()));
        let to = after.first().map_or(w, |space| space.x);
        rest = after.get(1..).unwrap_or(&[]);
        if !word.is_empty() {
            let columns = from as usize..(to.ceil() as usize).min(ink.len());
            let start = columns.clone().find(|&x| ink[x]).unwrap_or(columns.start);
            let end = columns
                .clone()
                .rev()
                .find(|&x| ink[x])
                .map_or(columns.end, |x| x + 1);
            let mut edges = vec![start as f64];
            edges.extend(word.windows(2).map(|p| (p[0].x + p[1].x) / 2.0));
            edges.push(end as f64);
            let place = |x: f64| {
                let x = x.clamp(start as f64, end as f64) / w;
                left + (x * f64::from(right - left)).round() as i32
            };
            out.push(WordResult {
                unichar_ids: word
                    .iter()
                    .map(|s| charset.unichar_to_id(&s.text).map_or(0, |id| id as i32))
                    .collect(),
                text: Some(word.iter().map(|s| s.text.as_str()).collect()),
                // On our own reader's scale, where a word's confidence is
                // `100 + 5 · certainty`: it comes out as the mean certainty in
                // percent, which tells the unreadable blocks (40 and 89) from
                // the readable ones (98 and more).
                certs: vec![(certainty(word) - 1.0) * 20.0; word.len()],
                ratings: vec![0.0; word.len()],
                char_boxes: edges
                    .windows(2)
                    .map(|e| (place(e[0]), bottom, place(e[1]), top))
                    .collect(),
                permuter: PermuterType::TopChoicePerm,
                space_certainty: 0.0,
                leading_space: !out.is_empty(),
            });
        }
        from = to;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A crop with the given rows of ink.
    fn crop(w: usize, h: usize, ink: &[std::ops::Range<usize>]) -> Vec<u8> {
        let on = |i: usize| i % w % 4 < 2 && ink.iter().any(|r| r.contains(&(i / w)));
        (0..w * h).map(|i| if on(i) { 20 } else { 230 }).collect()
    }

    /// Disable: return `None`.
    #[test]
    fn slices_of_the_neighbouring_lines_are_cut_off() {
        let ink_rows = |c: &[u8]| {
            c.as_chunks::<40>()
                .0
                .iter()
                .filter(|r| r.contains(&20))
                .count()
        };
        let own = own_rows(&crop(40, 40, &[0..4, 12..28, 37..40]), 40).expect("cut");
        assert_eq!(ink_rows(&own), 16);
        assert_eq!(own[..40], [230; 40]);
    }

    /// A line alone in its crop stays as it is, however close to the edge.
    #[test]
    fn a_line_alone_keeps_every_row() {
        let alone = crop(40, 40, &[6..20, 20..34]);
        assert_eq!(own_rows(&alone, 40), None);
    }

    #[test]
    fn resizing_keeps_a_plain_page_and_its_picture() {
        let plain = resize(&[77; 30 * 20], 30, 47, 48);
        assert!(plain.iter().all(|v| (v - 77.0).abs() < 0.01));
        let half: Vec<u8> = (0..32 * 8)
            .map(|i| if i % 32 < 16 { 0 } else { 255 })
            .collect();
        for to_w in [16, 64] {
            let out = resize(&half, 32, to_w, 8);
            assert!(out[1] < 30.0 && out[to_w - 2] > 225.0, "{to_w}");
        }
    }

    /// A space comes back where our own reader saw one and the paper is free wide
    /// enough. Disable: return `seen` as it is.
    #[test]
    fn a_swallowed_space_comes_back_only_at_a_real_gap() {
        let see = |text: &str, x: f64| Seen {
            text: text.into(),
            x,
            certainty: 1.0,
        };
        let seen = vec![
            see("a", 5.0),
            see("b", 25.0),
            see("c", 38.0),
            see("d", 58.0),
        ];
        // Free: 10..20, 30..33 and 43..53.
        let ink: Vec<bool> = (0..64)
            .map(|x| !((10..20).contains(&x) || (30..33).contains(&x) || (43..53).contains(&x)))
            .collect();
        let text = |gaps: &[(f64, f64)]| {
            let out = with_our_spaces(seen.clone(), gaps, &ink, 6.0);
            out.iter().map(|s| s.text.as_str()).collect::<String>()
        };
        assert_eq!(text(&[(9.0, 21.0)]), "a bcd");
        // The second gap is too narrow, the third one only the paper shows.
        assert_eq!(text(&[(9.0, 21.0), (30.0, 33.0)]), "a bcd");
        assert_eq!(text(&[]), "abcd");
    }

    /// Words split at spaces, their boxes at the ink. Disable: drop
    /// `from = to`, and the second word reaches back to the line's start.
    #[test]
    fn words_get_their_text_and_their_own_place() {
        let charset = UniCharSet::load_from_str("3\nNULL 0 NULL 0\na 3 a 0\nb 3 b 0\n");
        let charset = charset.expect("charset");
        let see = |text: &str, x: f64, certainty: f32| Seen {
            text: text.into(),
            x,
            certainty,
        };
        let seen = [
            see("a", 15.0, 0.98),
            see("²", 25.0, 0.90),
            see(" ", 40.0, 0.99),
            see("b", 60.0, 1.0),
        ];
        let ink: Vec<bool> = (0..100)
            .map(|x| (10..30).contains(&x) || (50..70).contains(&x))
            .collect();
        let words = words(&seen, &ink, (1000, 500, 1200, 540), &charset);
        let texts: Vec<_> = words.iter().map(|w| w.text.as_deref()).collect();
        assert_eq!(texts, [Some("a²"), Some("b")]);
        assert_eq!(
            words[0].char_boxes,
            [(1020, 500, 1040, 540), (1040, 500, 1060, 540)]
        );
        assert_eq!(words[1].char_boxes, [(1100, 500, 1140, 540)]);
        assert_eq!(
            [words[0].leading_space, words[1].leading_space],
            [false, true]
        );
        let conf = crate::renderer::word_confidence(&words[0]);
        assert!((conf - 94.0).abs() < 0.01, "{conf}");
    }
}
