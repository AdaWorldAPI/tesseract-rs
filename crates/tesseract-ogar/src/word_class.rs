//! Noun or verb? How well a word's part of speech fits between its neighbours
//! in *this* text.
//!
//! COCA counts every word form once per part of speech (`record`: so often a
//! noun, so often a verb). Those shares describe English at large. A given text
//! uses its words in its own way and strings the parts of speech together in
//! its own order, so [`WordClasses::adapt`] re-estimates both from the readable
//! part of the text (Baum-Welch over a tag chain, COCA as the prior).
//! [`TextClasses::fit`] then says whether a word can be the noun, verb, ... its
//! place asks for. Its ending decides for a word COCA does not list.

use std::collections::HashMap;
use std::io;
use std::path::Path;

/// COCA's parts of speech (article, conjunction, determiner, existential,
/// preposition, adjective, numeral, noun, pronoun, adverb, infinitive `to`,
/// interjection, verb, negation), then the sentence boundary.
const TAGS: &[u8; K] = b"acdeijmnprtuvx#";
const K: usize = 15;
const EDGE: usize = K - 1;
/// How many readings of a word COCA's own shares are worth.
const PRIOR: f64 = 5.0;
const ROUNDS: usize = 6;

type Shares = [f64; K];

/// The token standing for a sentence boundary in a run of words.
pub const BOUNDARY: &str = "#";

/// COCA's part-of-speech shares per word form.
#[derive(Debug, Clone, Default)]
pub struct WordClasses {
    shares: HashMap<String, Shares>,
}

impl WordClasses {
    /// Read deepnsm's `word_frequency/` directory (`word_forms.csv`,
    /// `lemmas_5k.csv`).
    ///
    /// # Errors
    /// When a file cannot be read.
    pub fn from_deepnsm_vocab_dir(dir: &Path) -> io::Result<Self> {
        let forms = std::fs::read_to_string(dir.join("word_forms.csv"))?;
        let lemmas = std::fs::read_to_string(dir.join("lemmas_5k.csv"))?;
        // lemRank,lemma,PoS,lemFreq,wordFreq,word
        let forms = forms.lines().skip(1).filter_map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            Some((*f.get(5)?, *f.get(2)?, f.get(4)?.parse().ok()?))
        });
        let mut out = Self::from_counts(forms);
        // rank,lemma,PoS,freq,...; a lemma missing among the forms.
        let missing: Vec<(&str, &str, f64)> = lemmas
            .lines()
            .skip(1)
            .filter_map(|l| {
                let f: Vec<&str> = l.split(',').collect();
                Some((*f.get(1)?, *f.get(2)?, f.get(3)?.parse().ok()?))
            })
            .filter(|(w, _, _)| !out.shares.contains_key(&w.to_lowercase()))
            .collect();
        out.shares.extend(Self::from_counts(missing).shares);
        Ok(out)
    }

    /// From `(word, COCA part-of-speech letter, count)`.
    pub fn from_counts<'a>(counts: impl IntoIterator<Item = (&'a str, &'a str, f64)>) -> Self {
        let mut shares: HashMap<String, Shares> = HashMap::new();
        for (word, pos, n) in counts {
            let tag = pos.bytes().next().and_then(tag_index);
            if let Some(t) = tag.filter(|_| n > 0.0) {
                shares.entry(word.to_lowercase()).or_insert([0.0; K])[t] += n;
            }
        }
        for s in shares.values_mut() {
            normalize(s);
            // Any word may turn up in another role once.
            s[..EDGE].iter_mut().for_each(|x| *x += 1e-4);
            normalize(s);
        }
        Self { shares }
    }

    /// `word`'s shares; an unlisted word's are guessed from its ending.
    fn of(&self, word: &str) -> Shares {
        if word == BOUNDARY {
            let mut s = [0.0; K];
            s[EDGE] = 1.0;
            return s;
        }
        if let Some(s) = self.shares.get(word) {
            return *s;
        }
        // New words are nouns, adjectives, verbs or adverbs.
        let mut s = [0.02; K];
        for t in *b"njvr" {
            s[tag_index(t).expect("a tag")] = 1.0;
        }
        s[EDGE] = 0.0;
        normalize(&mut s);
        let endings = [("ly", b'r'), ("ing", b'v'), ("ed", b'v'), ("s", b'n')];
        if let Some((_, t)) = endings.iter().find(|(e, _)| word.ends_with(e)) {
            s.iter_mut().for_each(|x| *x *= 0.4);
            s[tag_index(*t).expect("a tag")] += 0.6;
        }
        s
    }

    /// Re-estimate the shares and the order of the parts of speech from `runs`
    /// of consecutive readable words (lowercase, [`BOUNDARY`] between
    /// sentences).
    #[must_use]
    pub(crate) fn adapt<'a>(&'a self, runs: &[Vec<String>]) -> TextClasses<'a> {
        let mut here: HashMap<&str, Shares> = runs
            .iter()
            .flatten()
            .map(|w| (w.as_str(), self.of(w)))
            .collect();
        let mut next = [[1.0 / K as f64; K]; K];
        let mut overall = [1.0 / K as f64; K];
        for _ in 0..ROUNDS {
            let mut follows = [[0.5 / K as f64; K]; K];
            let mut used: HashMap<&str, Shares> = HashMap::new();
            for run in runs {
                count_run(run, &here, &next, &overall, &mut follows, &mut used);
            }
            next = follows;
            next.iter_mut().for_each(normalize);
            // As much as `follows` starts with, so an unused part of speech stays
            // neutral.
            overall = [0.5; K];
            for s in used.values() {
                (0..K).for_each(|t| overall[t] += s[t]);
            }
            normalize(&mut overall);
            for (word, s) in &mut here {
                let prior = self.of(word);
                let seen = used.get(word).copied().unwrap_or([0.0; K]);
                *s = std::array::from_fn(|t| seen[t] + PRIOR * prior[t]);
                normalize(s);
            }
        }
        TextClasses {
            english: self,
            here: here.into_iter().map(|(w, s)| (w.to_string(), s)).collect(),
            next,
            overall,
        }
    }
}

/// One forward-backward pass over `run`, adding the expected transitions and
/// each word's expected parts of speech.
fn count_run<'r>(
    run: &'r [String],
    shares: &HashMap<&str, Shares>,
    next: &[Shares; K],
    overall: &Shares,
    follows: &mut [Shares; K],
    used: &mut HashMap<&'r str, Shares>,
) {
    let emit: Vec<Shares> = run
        .iter()
        .map(|w| {
            let s = &shares[w.as_str()];
            std::array::from_fn(|t| s[t] / overall[t])
        })
        .collect();
    let mut forward: Vec<Shares> = Vec::with_capacity(run.len());
    for e in &emit {
        let mut f: Shares = match forward.last() {
            None => std::array::from_fn(|t| e[t] * overall[t]),
            Some(last) => {
                std::array::from_fn(|t| e[t] * (0..K).map(|s| last[s] * next[s][t]).sum::<f64>())
            }
        };
        normalize(&mut f);
        forward.push(f);
    }
    let mut back = [1.0; K];
    for i in (0..run.len()).rev() {
        let mut here: Shares = std::array::from_fn(|t| forward[i][t] * back[t]);
        normalize(&mut here);
        let sum = used.entry(run[i].as_str()).or_insert([0.0; K]);
        (0..K).for_each(|t| sum[t] += here[t]);
        let Some(before) = i.checked_sub(1).map(|j| &forward[j]) else {
            break;
        };
        let ahead: Shares = std::array::from_fn(|t| emit[i][t] * back[t]);
        let step: [Shares; K] =
            std::array::from_fn(|s| std::array::from_fn(|t| before[s] * next[s][t] * ahead[t]));
        let total: f64 = step.iter().flatten().sum();
        if total > 0.0 {
            for (row, add) in follows.iter_mut().zip(&step) {
                row.iter_mut().zip(add).for_each(|(r, a)| *r += a / total);
            }
        }
        back = std::array::from_fn(|s| (0..K).map(|t| next[s][t] * ahead[t]).sum());
        normalize(&mut back);
    }
}

/// Part-of-speech shares and order as one text uses them.
#[derive(Debug, Clone)]
pub struct TextClasses<'a> {
    english: &'a WordClasses,
    here: HashMap<String, Shares>,
    next: [Shares; K],
    overall: Shares,
}

impl TextClasses<'_> {
    fn of(&self, word: &str) -> Shares {
        self.here
            .get(word)
            .copied()
            .unwrap_or_else(|| self.english.of(word))
    }

    /// How much better (above 0) or worse (below 0) than any word's `word`'s
    /// parts of speech fit between `before` and `after`, as a logarithm. An
    /// empty neighbour is unknown and says nothing.
    #[must_use]
    pub fn fit(&self, before: &str, word: &str, after: &str) -> f64 {
        let left: Shares = if before.is_empty() {
            [1.0; K]
        } else {
            let b = self.of(before);
            std::array::from_fn(|t| {
                (0..K).map(|s| b[s] * self.next[s][t]).sum::<f64>() / self.overall[t]
            })
        };
        let right: Shares = if after.is_empty() {
            [1.0; K]
        } else {
            let a = self.of(after);
            std::array::from_fn(|s| {
                (0..K)
                    .map(|t| self.next[s][t] * a[t] / self.overall[t])
                    .sum()
            })
        };
        let w = self.of(word);
        (0..K)
            .map(|t| w[t] * left[t] * right[t])
            .sum::<f64>()
            .max(1e-9)
            .ln()
    }
}

fn tag_index(letter: u8) -> Option<usize> {
    TAGS.iter().position(|&t| t == letter)
}

fn normalize(s: &mut Shares) {
    let sum: f64 = s.iter().sum();
    if sum > 0.0 {
        s.iter_mut().for_each(|x| *x /= sum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn english() -> WordClasses {
        WordClasses::from_counts([
            ("the", "a", 100.0),
            ("a", "a", 90.0),
            ("they", "p", 50.0),
            ("we", "p", 50.0),
            ("dog", "n", 9.0),
            ("house", "n", 9.0),
            ("saw", "v", 9.0),
            ("took", "v", 9.0),
            // As often a noun as a verb in English.
            ("record", "n", 5.0),
            ("record", "v", 5.0),
        ])
    }

    fn runs(text: &str, times: usize) -> Vec<Vec<String>> {
        let run: Vec<String> = text.split(' ').map(str::to_string).collect();
        vec![run; times]
    }

    #[test]
    fn the_place_asks_for_a_noun_or_a_verb() {
        let coca = english();
        let text = coca.adapt(&runs("# they saw the dog # we took a house #", 20));
        assert!(text.fit("the", "house", "#") > text.fit("the", "took", "#") + 1.0);
        assert!(text.fit("they", "took", "the") > text.fit("they", "house", "the") + 1.0);
        // By its ending alone.
        assert!(text.fit("they", "wandered", "the") > text.fit("they", "rapidly", "the"));
        // No neighbours, nothing to go by.
        assert!((text.fit("", "house", "") - text.fit("", "took", "")).abs() < 1e-6);
    }

    #[test]
    fn the_readable_text_shifts_cocas_shares() {
        let coca = english();
        let text = "# they saw the record # we took a record # they saw the dog #";
        let noun = |c: &TextClasses| c.of("record")[tag_index(b'n').unwrap()];
        assert!((noun(&coca.adapt(&[])) - 0.5).abs() < 0.01);
        assert!(noun(&coca.adapt(&runs(text, 20))) > 0.9);
    }
}
