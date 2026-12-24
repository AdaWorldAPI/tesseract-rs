//! Recalling words a book's fold left half legible, from the text itself.
//!
//! The readable part of a text is the best dictionary for its unreadable part:
//! the same names and turns come back. [`TextMemory`] learns the words, and
//! which word follows which, from what was read with confidence. [`recall`]
//! then explains each doubtful word in the fold as the likeliest known word
//! that a blurred scan could have turned into what was read. General English
//! (deepnsm's COCA list, as a [`Lexicon`]) backs the memory up where the text
//! is silent; a [`ContextFit`] such as DeepNSM-v2 may weigh in on meaning.
//!
//! **Nothing is changed and nothing is silent.** A recalled word is a guess
//! about ink, so [`recall`] only returns [`Recalled`] entries that carry what
//! was read; whether to show, store or ignore them is the caller's decision.
//! Words with digits are never recalled, and a blank is never filled: with no
//! ink to explain there is no evidence, only invention.
//!
//! Measured on 2604 words in a synthetic fold, half of them pages and a typeface
//! the rules were not tuned on: 22 repaired, no correct word touched, and 20
//! that went from one wrong word to another. That last number is why this
//! returns suggestions. [`Recalled::lead`] sorts them: from 1.2 upward about
//! three in four are right. In a first version the word list alone broke 6
//! correct words of 434 and the text alone 21; together they hold each other
//! back.
//!
//! DeepNSM-v2 as the [`ContextFit`] changed no result in that measurement. Its
//! published codebook is trained on the King James Bible.

use std::collections::HashMap;

use tesseract_ocr::structured::{DocPage, DocWord};

use crate::case_frame::{objection, Objection};
use crate::correction::{levenshtein_within, match_case, split_core, Lexicon};
use crate::word_class::{TextClasses, WordClasses, BOUNDARY};

/// Confidence from which a word is learned.
const LEARN_CONF: f32 = 97.0;
/// A word read at least this surely is not questioned, known or not: a word
/// list never knows every word, and the reader saw this one.
const SURE_CONF: f32 = 97.5;
/// How much the word's likelihood counts against how well it explains the ink.
const PRIOR: f64 = 0.32;
/// Cost of one unlike letter, on the same scale.
const LETTER: f64 = 2.2;
/// How far the best word must lead the second and what was read.
const LEAD: f64 = 0.4;

/// What the readable part of a text taught: its words and their order.
#[derive(Debug, Clone, Default)]
pub struct TextMemory {
    words: HashMap<String, u32>,
    pairs: HashMap<(String, String), u32>,
    /// The readable stretches in order, with [`BOUNDARY`] between phrases.
    runs: Vec<Vec<String>>,
    total: u32,
}

impl TextMemory {
    /// An empty memory.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Learn from a page, skipping the words `doubtful` marks (the fold zone)
    /// and every word not read with confidence.
    pub fn learn(&mut self, page: &DocPage, doubtful: impl Fn(&DocWord) -> bool) {
        let words = page.lines.iter().flat_map(|l| &l.words);
        self.learn_tokens(words.map(|w| {
            if w.conf >= LEARN_CONF && !doubtful(w) {
                &w.text
            } else {
                ""
            }
        }));
    }

    /// Learn from text that was not recognized but is given, such as a PDF
    /// page's own text.
    pub fn learn_text(&mut self, text: &str) {
        self.learn_tokens(text.split_whitespace());
    }

    /// The parts of speech as this text uses them.
    #[must_use]
    pub fn classes<'a>(&self, english: &'a WordClasses) -> TextClasses<'a> {
        english.adapt(&self.runs)
    }

    /// Learn tokens in their order; an empty one breaks the order.
    fn learn_tokens<'t>(&mut self, tokens: impl Iterator<Item = &'t str>) {
        let mut last: Option<String> = None;
        let mut run = vec![BOUNDARY.to_string()];
        for token in tokens {
            let core = key(token);
            if core.is_empty() {
                last = None;
                self.runs.push(std::mem::take(&mut run));
                continue;
            }
            if starts_phrase(token) && run.last().is_some_and(|w| w != BOUNDARY) {
                run.push(BOUNDARY.to_string());
            }
            run.push(core.clone());
            if ends_phrase(token) {
                run.push(BOUNDARY.to_string());
            }
            *self.words.entry(core.clone()).or_default() += 1;
            self.total += 1;
            if let Some(before) = last {
                *self.pairs.entry((before, core.clone())).or_default() += 1;
            }
            last = Some(core);
        }
        self.runs.push(run);
        // A single token says nothing about order.
        self.runs.retain(|r| r.len() > 1);
    }

    /// How often the text used `word`.
    #[must_use]
    pub fn count(&self, word: &str) -> u32 {
        self.words.get(word).copied().unwrap_or(0)
    }

    fn pair(&self, a: &str, b: &str) -> u32 {
        let key = (a.to_string(), b.to_string());
        self.pairs.get(&key).copied().unwrap_or(0)
    }
}

/// A judge of meaning: how well a candidate fits a neighbouring word, `0..=1`,
/// or `None` when it does not know one of them.
pub type ContextFit<'a> = &'a dyn Fn(&str, &str) -> Option<f32>;

/// One recalled word.
#[derive(Debug, Clone, PartialEq)]
pub struct Recalled {
    /// Index into [`DocPage::lines`].
    pub line: usize,
    /// Index into that line's words.
    pub word: usize,
    /// What was read.
    pub from: String,
    /// The word it most likely is.
    pub to: String,
    /// How often the readable text uses it; 0 when only the word list knows it.
    pub seen_in_text: u32,
    /// How far it leads the next best explanation. Larger is surer.
    pub lead: f64,
    /// How often the readable text puts this word next to these neighbours
    /// (before and after counted separately).
    pub sightings: u32,
    /// How often it puts any word there that this ink could be. The share
    /// `sightings / lookalikes` is how one-sided the text's own evidence is.
    pub lookalikes: u32,
    /// The words it stands between: lowercase, empty when illegible, and
    /// [`BOUNDARY`] where a mark or the text's end stands instead.
    pub before: String,
    /// See [`Self::before`].
    pub after: String,
    /// Why English grammar rules this word out here, if it does.
    pub objection: Option<Objection>,
}

impl Recalled {
    /// How well the word's part of speech fits its place (see
    /// [`TextClasses::fit`]).
    #[must_use]
    pub fn class_fit(&self, classes: &TextClasses<'_>) -> f64 {
        classes.fit(&self.before, &key(&self.to), &self.after)
    }

    /// Whether to believe this about a word a large dictionary (such as
    /// [`crate::OcrExecutor::knows_word`]) holds. Such a word may well be
    /// right, but large dictionaries hold misspellings too, so it is only
    /// questioned when it is one letter away from a word of this very text.
    #[must_use]
    pub fn outweighs_a_dictionary(&self) -> bool {
        let letters = |s: &str| key(s).chars().collect::<Vec<char>>();
        self.seen_in_text > 0
            && levenshtein_within(&letters(&self.from), &letters(&self.to), 1).is_some()
    }
}

/// The comparable form of a token: its letters, lowercased.
fn key(token: &str) -> String {
    if token.chars().any(char::is_numeric) {
        return String::new();
    }
    split_core(token).1.to_lowercase()
}

/// Explain the doubtful words of a page. `doubtful` marks the fold zone.
#[must_use]
pub fn recall(
    page: &DocPage,
    doubtful: impl Fn(&DocWord) -> bool,
    memory: &TextMemory,
    words: &Lexicon,
    fit: Option<ContextFit<'_>>,
) -> Vec<Recalled> {
    let flat: Vec<(usize, usize, &DocWord)> = page
        .lines
        .iter()
        .enumerate()
        .flat_map(|(l, line)| line.words.iter().enumerate().map(move |(w, d)| (l, w, d)))
        .collect();
    let keys: Vec<String> = flat.iter().map(|(_, _, d)| key(&d.text)).collect();
    let mut out = Vec::new();
    for (i, &(line, word, read)) in flat.iter().enumerate() {
        let seen = &keys[i];
        // One letter, or letters mixed with stray marks, is not a word's ink;
        // a hyphenated compound leaves too much room for a guess.
        let inside = split_core(&read.text).1;
        let clean = inside.chars().all(|c| c.is_alphabetic() || c == '\'');
        if seen.chars().count() < 2 || !clean || !doubtful(read) {
            continue;
        }
        if read.conf >= SURE_CONF {
            continue;
        }
        let known = memory.count(seen) > 1 || commonness(seen, words) > 0.0;
        let before = i.checked_sub(1).map_or("", |j| keys[j].as_str());
        let after = keys.get(i + 1).map_or("", String::as_str);
        // What the lines around it are about, for the judge of meaning.
        let about: Vec<&str> = flat
            .iter()
            .zip(&keys)
            .filter(|((l, _, d), k)| {
                l.abs_diff(line) <= 1 && k.chars().count() > 3 && d.conf >= LEARN_CONF && *k != seen
            })
            .map(|(_, k)| k.as_str())
            .collect();
        let near = Neighbours {
            before,
            after,
            about: if fit.is_some() { about } else { Vec::new() },
            fit,
        };
        let left = joined(i.checked_sub(1).map(|j| flat[j].2), Some(read), before);
        let right = joined(Some(read), flat.get(i + 1).map(|(_, _, d)| *d), after);
        let Some(Best {
            word: to,
            lead,
            sightings,
            lookalikes,
        }) = best(seen, read.conf, known, &near, memory, words)
        else {
            continue;
        };
        // Marks no text carries there are misread ink too.
        let stray =
            |c: &char| c.is_alphanumeric() || ".,;:!?'\"()-\u{201c}\u{201d}\u{2019}".contains(*c);
        let (pre, core, post) = split_core(&read.text);
        let clean = |s: &str| s.chars().filter(stray).collect::<String>();
        out.push(Recalled {
            line,
            word,
            from: read.text.clone(),
            to: format!("{}{}{}", clean(pre), match_case(core, &to), clean(post)),
            seen_in_text: memory.count(&to),
            lead,
            sightings,
            lookalikes,
            objection: objection(&left, &to, &right),
            before: left,
            after: right,
        });
    }
    out
}

/// The word `neighbour` between `left` and `right`, or [`BOUNDARY`] when a mark
/// between the two (or the text's end) separates them: grammar does not reach
/// across a comma or a full stop.
fn joined(left: Option<&DocWord>, right: Option<&DocWord>, neighbour: &str) -> String {
    let (Some(left), Some(right)) = (left, right) else {
        return BOUNDARY.to_string();
    };
    if ends_phrase(&left.text) || starts_phrase(&right.text) {
        BOUNDARY.to_string()
    } else {
        neighbour.to_string()
    }
}

fn ends_phrase(token: &str) -> bool {
    token.ends_with(|c: char| ".,;:!?\")\u{201d}".contains(c))
}

fn starts_phrase(token: &str) -> bool {
    token.starts_with(|c: char| "\"(\u{201c}\u{2018}".contains(c))
}

struct Neighbours<'a> {
    before: &'a str,
    after: &'a str,
    about: Vec<&'a str>,
    fit: Option<ContextFit<'a>>,
}

impl Neighbours<'_> {
    /// Log-likelihood of `word` here: how common it is in this text and in
    /// English, raised when the text has put it next to these neighbours.
    fn prior(&self, word: &str, common: f64, memory: &TextMemory) -> f64 {
        let here = f64::from(memory.count(word));
        let mut p = 0.5 * here / f64::from(memory.total.max(1)) + 0.5 * common + 1e-9;
        let before = memory.count(self.before);
        if before > 0 {
            let follows = f64::from(memory.pair(self.before, word)) / f64::from(before);
            p = 0.6 * follows + 0.4 * p;
        }
        if here > 0.0 {
            p *= 1.0 + 8.0 * f64::from(memory.pair(word, self.after)) / here;
        }
        let meaning = self.fit.map_or(0.0, |fit| {
            let mut fits: Vec<f32> = self.about.iter().filter_map(|w| fit(word, w)).collect();
            fits.sort_by(|a, b| b.total_cmp(a));
            fits.truncate(3);
            fits.iter().sum::<f32>() / fits.len().max(1) as f32
        });
        p.ln() + f64::from(meaning)
    }
}

/// What [`best`] found: see the fields of the same name on [`Recalled`].
struct Best {
    word: String,
    lead: f64,
    sightings: u32,
    lookalikes: u32,
}

/// The likeliest word behind `seen` and its lead, or `None` when what was read
/// stands or two words explain it about equally.
fn best(
    seen: &str,
    conf: f32,
    known: bool,
    near: &Neighbours<'_>,
    memory: &TextMemory,
    words: &Lexicon,
) -> Option<Best> {
    let read: Vec<char> = seen.chars().collect();
    let n = read.len();
    let own_words = memory.words.keys().filter(|w| !words.contains(w));
    let candidates = words.of_length(n.saturating_sub(2).max(1)..=n + 2).chain(
        own_words
            .map(String::as_str)
            .filter(|w| w.chars().count().abs_diff(n) <= 2),
    );
    let mut first = (f64::NEG_INFINITY, "");
    let mut second = f64::NEG_INFINITY;
    let here = |w: &str| memory.pair(near.before, w) + memory.pair(w, near.after);
    let mut lookalikes = 0;
    for word in candidates {
        let chars: Vec<char> = word.chars().collect();
        let d = blur_distance(&read, &chars);
        // Two or three letters carry too little ink for more than a lookalike.
        let longest = n.max(chars.len());
        let limit = if longest <= 3 {
            0.5
        } else {
            0.34 * longest as f64
        };
        // ... and the text itself must use so short a word.
        if d > limit || (longest <= 3 && memory.count(word) == 0) {
            continue;
        }
        lookalikes += here(word);
        let score = PRIOR * near.prior(word, words.share(word), memory) - LETTER * d;
        if score > first.0 {
            second = first.0;
            first = (score, word);
        } else if score > second {
            second = score;
        }
    }
    // What was read competes too: a real word read fairly surely needs a much
    // better explanation; letters that form no word need any.
    let stands = PRIOR * near.prior(seen, commonness(seen, words), memory)
        + if known {
            LETTER * 0.35 * f64::from((conf - 85.0).max(0.0)) / 10.0
        } else {
            -3.0
        };
    let lead = first.0 - second.max(stands);
    (!first.1.is_empty() && first.1 != seen && lead > LEAD).then(|| Best {
        word: first.1.to_string(),
        lead,
        sightings: here(first.1),
        lookalikes,
    })
}

/// How common `word` is in the list: its own share, or that of the word it is a
/// regular form of (`licking`, `violently`, `shedding`, `lazily`, `animal's`) or
/// of the rarer of the two it joins (`seaside`). 0 when it is
/// neither. A list of common words holds few such forms, and each missing one
/// looks like a misreading of its nearest neighbour.
fn commonness(word: &str, words: &Lexicon) -> f64 {
    let own = words.share(word);
    if own > 0.0 {
        return own;
    }
    let stem = |stem: &str| {
        let mut chars: Vec<char> = stem.chars().collect();
        if chars.len() < 3 {
            return 0.0;
        }
        let doubled = chars[chars.len() - 1] == chars[chars.len() - 2];
        let last = chars.pop();
        let short: String = chars.iter().collect();
        let mut best = words.share(stem).max(words.share(&format!("{stem}e")));
        if doubled {
            best = best.max(words.share(&short));
        }
        if last == Some('i') {
            best = best.max(words.share(&format!("{short}y")));
        }
        best
    };
    let formed = ["'s", "s", "es", "ed", "ing", "ly", "er", "est", "ness"]
        .iter()
        .filter_map(|end| word.strip_suffix(end))
        .map(stem);
    let long = |w: &str| {
        if w.chars().count() < 3 {
            0.0
        } else {
            words.share(w)
        }
    };
    let joined = word.char_indices().skip(3).map(|(i, _)| {
        let (a, b) = word.split_at(i);
        long(a).min(long(b))
    });
    formed.chain(joined).fold(0.0, f64::max)
}

/// Letters a blurred scan confuses.
const LOOKALIKES: [&str; 8] = [
    "nmuhrw", "eocasg", "iltjf!|", "hbk", "vyw", "bdh", "pnmy", "xk",
];

fn unlike(a: char, b: char) -> f64 {
    if a == b {
        0.0
    } else if LOOKALIKES.iter().any(|g| g.contains(a) && g.contains(b)) {
        0.45
    } else {
        1.0
    }
}

/// Edit distance from what was read to `word`, with blur's own mistakes cheap:
/// lookalike letters, and one wide letter read as two narrow ones or the other
/// way round.
fn blur_distance(read: &[char], word: &[char]) -> f64 {
    let (n, m) = (read.len(), word.len());
    let mut d = vec![vec![0.0f64; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = 0.7 * i as f64;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = 0.8 * j as f64;
    }
    for i in 1..=n {
        for j in 1..=m {
            let mut v = (d[i - 1][j] + 0.7)
                .min(d[i][j - 1] + 0.8)
                .min(d[i - 1][j - 1] + unlike(read[i - 1], word[j - 1]));
            if i >= 2 {
                let two = [read[i - 2], read[i - 1]];
                let split = [['r', 'n'], ['i', 'i'], ['l', 'i'], ['i', 'l'], ['i', 'n']];
                if split.contains(&two) && "mnhu".contains(word[j - 1]) {
                    v = v.min(d[i - 2][j - 1] + 0.45);
                }
            }
            if j >= 2 && matches!(read[i - 1], 'm' | 'w') {
                let two = [word[j - 2], word[j - 1]];
                let joined = [['r', 'n'], ['n', 'i'], ['i', 'n'], ['a', 'n'], ['n', 'k']];
                if joined.contains(&two) {
                    v = v.min(d[i - 1][j - 2] + 0.6);
                }
            }
            d[i][j] = v;
        }
    }
    d[n][m]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tesseract_ocr::structured::DocLine;

    /// A page of lines of `(word, confidence)`; the last word of a line lies in
    /// the fold, from x = 800.
    fn page(lines: &[&[(&str, f32)]]) -> DocPage {
        let line = |words: &&[(&str, f32)]| DocLine {
            bbox: (0, 0, 1000, 20),
            words: words
                .iter()
                .enumerate()
                .map(|(i, &(text, conf))| {
                    let x = if i + 1 == words.len() {
                        900
                    } else {
                        10 * i as i32
                    };
                    DocWord {
                        text: text.to_string(),
                        bbox: (x, 0, x + 8, 20),
                        conf,
                        leading_space: i > 0,
                        numeric_norm: None,
                    }
                })
                .collect(),
            metrics: None,
        };
        DocPage {
            width: 1000,
            height: 1000,
            lines: lines.iter().map(line).collect(),
        }
    }

    fn in_fold(w: &DocWord) -> bool {
        w.bbox.0 >= 800
    }

    fn english() -> Lexicon {
        let common = [
            "the", "and", "of", "in", "was", "rabbit", "habit", "making", "family",
        ];
        let rest = [
            "lick",
            "lazy",
            "violent",
            "violet",
            "wedding",
            "shed",
            "sea",
            "side",
            "aside",
            "bright",
            "eye",
            "frightened",
            "animal",
            "animals",
            "going",
            "got",
            "bank",
            "book",
        ];
        let words = common.iter().map(|w| (w.to_string(), 1000));
        Lexicon::from_words(words.chain(rest.iter().map(|w| (w.to_string(), 100))))
    }

    fn told(read: &DocPage) -> Vec<(String, String)> {
        let mut memory = TextMemory::new();
        memory.learn(
            &page(&[&[
                ("the", 99.0),
                ("White", 99.0),
                ("Rabbit", 99.0),
                ("ran", 99.0),
                ("White", 99.0),
                ("Rabbit", 99.0),
                ("end", 99.0),
            ]]),
            in_fold,
        );
        recall(read, in_fold, &memory, &english(), None)
            .into_iter()
            .map(|r| (r.from, r.to))
            .collect()
    }

    #[test]
    fn a_blurred_word_is_recalled_from_the_text() {
        let got = told(&page(&[&[("White", 99.0), ("Rabiilt,", 89.0)]]));
        assert_eq!(got, [("Rabiilt,".to_string(), "Rabbit,".to_string())]);
    }

    #[test]
    fn the_word_list_helps_where_the_text_is_silent() {
        let got = told(&page(&[&[("the", 99.0), ("bamk\u{2122}", 91.0)]]));
        assert_eq!(got, [("bamk\u{2122}".to_string(), "bank".to_string())]);
        // Too short for the list alone.
        assert_eq!(told(&page(&[&[("cats", 99.0), ("amd", 91.0)]])), []);
    }

    /// Every one of these was once "repaired" into a commoner word.
    #[test]
    fn regular_forms_and_sure_words_are_left_alone() {
        for word in [
            "licking",
            "lazily",
            "violently",
            "shedding",
            "seaside",
            "bright-eyed",
            "animal's",
        ] {
            assert_eq!(told(&page(&[&[("the", 99.0), (word, 90.0)]])), [], "{word}");
        }
        // Not in any list, but read surely.
        assert_eq!(told(&page(&[&[("the", 99.0), ("rabbyt", 98.0)]])), []);
    }

    #[test]
    fn numbers_fragments_and_the_readable_part_are_never_recalled() {
        for word in ["14.2", "O09", "#", "f@", "@", ""] {
            assert_eq!(told(&page(&[&[("the", 99.0), (word, 50.0)]])), [], "{word}");
        }
        let outside = page(&[&[("Rabiilt", 89.0), ("the", 99.0)]]);
        assert_eq!(told(&outside), []);
    }

    /// The neighbouring word decides between two equally likely readings.
    #[test]
    fn the_memory_knows_which_word_follows() {
        let words = Lexicon::from_words([("hat", 10), ("hot", 10)].map(|(w, n)| (w.into(), n)));
        let mut memory = TextMemory::new();
        let taught = page(&[&[
            ("a", 99.0),
            ("hot", 99.0),
            ("my", 99.0),
            ("hat", 99.0),
            ("end", 99.0),
        ]]);
        memory.learn(&taught, in_fold);
        for (before, want) in [("a", "hot"), ("my", "hat")] {
            let read = page(&[&[(before, 99.0), ("hct", 80.0)]]);
            let got = recall(&read, in_fold, &memory, &words, None);
            assert_eq!(
                got.first().map(|r| r.to.as_str()),
                Some(want),
                "after {before}"
            );
        }
    }

    #[test]
    fn a_dictionary_word_is_questioned_only_one_letter_from_the_text() {
        let said = |from: &str, to: &str, seen_in_text| Recalled {
            line: 0,
            word: 0,
            from: from.to_string(),
            to: to.to_string(),
            seen_in_text,
            lead: 2.0,
            sightings: 0,
            lookalikes: 0,
            before: String::new(),
            after: String::new(),
            objection: None,
        };
        assert!(said("litte,", "little,", 5).outweighs_a_dictionary());
        assert!(!said("licking", "making", 5).outweighs_a_dictionary());
        assert!(!said("litte", "little", 0).outweighs_a_dictionary());
    }

    /// Words COCA lacks but the model's dictionary holds; misreadings are not in
    /// it.
    #[test]
    fn the_models_own_dictionary_knows_uncommon_words() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/model");
        let p = |n: &str| root.join(format!("eng.lstm{n}"));
        let ex = crate::OcrExecutor::from_data_paths(
            &p(""),
            &p("-unicharset"),
            &p("-recoder"),
            Some(&p("-word-dawg")),
            Some(&p("-punc-dawg")),
            Some(&p("-number-dawg")),
        )
        .expect("the committed model loads");
        for word in ["licking", "Licking", "rabbit", "the"] {
            assert!(ex.knows_word(word), "{word}");
        }
        for word in ["rabiilt", "begam", "abewt", "thimk", "lickin#", ""] {
            assert!(!ex.knows_word(word), "{word}");
        }
    }
}
