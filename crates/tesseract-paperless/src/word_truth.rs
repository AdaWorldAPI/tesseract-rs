//! What a recalled word is worth, and what to do with it.
//!
//! [`tesseract_ogar::recall`] proposes words for what a book's fold left half
//! legible. [`weigh`] gives each a [`CausalEdge64`] belief and a probability of
//! being right, and from that a [`Verdict`].
//!
//! The belief is an association rule over the document's own readable text:
//! *where this neighbour stood, and the ink could be this, it was this word*.
//! `lance-graph-arm-discovery` turns its counts into integer truth
//! ([`arm_to_truth_u8`]): F is how one-sided the text is, C how often it has
//! said so. The edge carries only that. Its S/P/O operands stay unset (they are
//! bytes, words are not) and it is not certified: a neighbour says what usually
//! stands there, never why.
//!
//! The probability weighs that evidence against the ink and the part of speech.
//! English case and direction marking ([`tesseract_ogar::case_frame`]) can only
//! veto.
//!
//! Measured on 168 synthetic fold pages of four text sets with known words
//! (1568 proposals; weights fitted on the first two, the other two rendered
//! afterwards). Ranking quality, each set judged by weights from the other
//! three, mean of four (0.5 is chance), and right / shown words:
//!
//! | evidence | ranking | shown |
//! |---|---|---|
//! | ink, lead, neighbours | 0.886 | 582 / 699 |
//! | and part of speech | 0.894 | 602 / 702 |
//! | and "the sentence closes a triple" (DeepNSM-v2) | 0.893 | 606 / 705 |
//! | and meaning of its triple partners (CAM-PQ 96) | 0.892 | 604 / 709 |
//! | and meaning of the lines around (CAM-PQ 96) | 0.894 | 602 / 699 |
//! | and the words from -8 to +7 | 0.892 | 601 / 706 |
//!
//! So syntax is asked and meaning is not. CAM-PQ 96's published codebook is
//! trained on the King James Bible; another may do better.
//!
//! On the two later sets 83 words were accepted and 76 exactly right; the
//! other seven are the right word without an ending the fold swallowed
//! (`documents` read as `document`) or, once, a related one (`license` for
//! `licensor`). No correctly read word was changed. Two rules come from what went wrong there: a short word
//! and a mere change of ending are never accepted.

use causal_edge::{pearl::CausalMask, CausalEdge64};
use lance_graph_arm_discovery::{arm_to_truth_u8, CandidateRule, Item, NARS_PERSONALITY_K};
use tesseract_ogar::recall::Recalled;
use tesseract_ogar::word_class::TextClasses;

/// Probability from which a word is put into the text.
const ACCEPT: f64 = 0.97;
/// Fewest letters of a word that is put into the text. What a short word is
/// mistaken for is another word (`must` read as `may`); a long one can only
/// lack an ending.
const ACCEPT_LETTERS: f64 = 5.0;
/// Probability from which it is worth showing.
const SUGGEST: f64 = 0.6;

/// What to do with a recalled word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Put it in the text, keeping what was read on record.
    Accept,
    /// Show it to a person.
    Suggest,
    /// Too weak to mention.
    Drop,
}

/// A recalled word weighed.
#[derive(Debug, Clone, Copy)]
pub struct Weighed {
    /// The document's own evidence, as frequency and confidence.
    pub belief: CausalEdge64,
    /// How likely the word is right, `0..=1`.
    pub sure: f64,
    /// What that allows.
    pub verdict: Verdict,
}

/// Weigh `r` with the parts of speech as its text uses them.
#[must_use]
pub fn weigh(r: &Recalled, classes: &TextClasses<'_>) -> Weighed {
    let sure = sure(r, r.class_fit(classes));
    let verdict = match sure {
        _ if r.objection.is_some() => Verdict::Drop,
        s if s >= ACCEPT && letters(&r.to) >= ACCEPT_LETTERS && !only_an_ending(r) => {
            Verdict::Accept
        }
        s if s >= SUGGEST => Verdict::Suggest,
        _ => Verdict::Drop,
    };
    Weighed {
        belief: belief(r),
        sure,
        verdict,
    }
}

/// The belief that `r` stands there, from how often the readable text put it
/// there.
fn belief(r: &Recalled) -> CausalEdge64 {
    let rule = CandidateRule {
        antecedent: vec![Item::new(0, 0)],
        consequent: vec![Item::new(1, 0)],
        cooccur: r.sightings,
        antecedent_count: r.lookalikes,
        window: r.lookalikes,
    };
    let truth = arm_to_truth_u8(&rule, NARS_PERSONALITY_K);
    let mut edge = CausalEdge64::from_le_bytes([0; 8]);
    edge.set_frequency_u8(truth.frequency);
    edge.set_confidence_u8(truth.confidence);
    edge.set_causal_mask(CausalMask::SO);
    edge
}

/// Whether the word is what was read plus or minus an ending. Then the ink was
/// legible, and only a person can say whether `Klickweg` lacks an `e`.
fn only_an_ending(r: &Recalled) -> bool {
    let word = |s: &str| s.trim_matches(|c: char| !c.is_alphabetic()).to_lowercase();
    let (read, to) = (word(&r.from), word(&r.to));
    read.starts_with(&to) || to.starts_with(&read)
}

fn letters(token: &str) -> f64 {
    let word = token.trim_matches(|c: char| !c.is_alphabetic());
    u16::try_from(word.chars().count()).map_or(f64::MAX, f64::from)
}

/// Logistic weights, fitted as the module documentation describes.
fn sure(r: &Recalled, class_fit: f64) -> f64 {
    let (read, word) = (letters(&r.from), letters(&r.to));
    let two = f64::from(u8::from(word < 3.0));
    let score = -3.91
        + 0.68 * r.lead.min(4.0)
        + 0.62 * word.min(8.0)
        // Two blurred letters fit too many words,
        - 2.91 * two
        // and ink does not appear from nowhere: a shorter word leaves some of
        // it unexplained.
        - 4.23 * (read - word).max(0.0)
        + 0.28 * f64::from(r.seen_in_text).ln_1p()
        + 1.29 * f64::from(r.sightings).ln_1p()
        + 0.37 * class_fit;
    1.0 / (1.0 + (-score).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tesseract_ogar::case_frame::Objection;
    use tesseract_ogar::recall::TextMemory;
    use tesseract_ogar::word_class::WordClasses;

    fn said(from: &str, to: &str, sightings: u32, lookalikes: u32) -> Recalled {
        Recalled {
            line: 0,
            word: 0,
            from: from.to_string(),
            to: to.to_string(),
            seen_in_text: sightings,
            lead: 2.0,
            sightings,
            lookalikes,
            before: "the".to_string(),
            after: String::new(),
            objection: None,
        }
    }

    fn verdict(r: &Recalled) -> Verdict {
        let classes = WordClasses::from_counts([("the", "a", 9.0), ("rabbit", "n", 9.0)]);
        weigh(r, &TextMemory::new().classes(&classes)).verdict
    }

    #[test]
    fn the_belief_is_the_rules_integer_truth() {
        let b = belief(&said("rabbif", "rabbit", 3, 4));
        assert_eq!((b.frequency_u8(), b.confidence_u8()), (191, 191));
        // Never seen there: undecided, and no evidence.
        let b = belief(&said("rabbif", "rabbit", 0, 0));
        assert_eq!((b.frequency_u8(), b.confidence_u8()), (128, 0));
    }

    #[test]
    fn repeated_evidence_accepts_and_little_only_suggests() {
        assert_eq!(verdict(&said("rabbif", "rabbit", 9, 9)), Verdict::Accept);
        assert_eq!(verdict(&said("rabbif", "rabbit", 0, 0)), Verdict::Suggest);
        assert_eq!(verdict(&said("hct", "hat", 0, 0)), Verdict::Drop);
        // Short words are only ever suggested.
        assert_eq!(verdict(&said("whem", "when", 99, 99)), Verdict::Suggest);
        // What was read may be right as it is.
        assert_eq!(verdict(&said("rabbi", "rabbit", 99, 99)), Verdict::Suggest);
        // Two letters, or ink left over.
        assert_eq!(verdict(&said("te", "to", 9, 9)), Verdict::Drop);
        assert_eq!(verdict(&said("gnuam", "gnu", 4, 4)), Verdict::Drop);
    }

    #[test]
    fn a_grammatical_objection_outweighs_any_count() {
        let mut wrong = said("rabbif", "rabbit", 9, 9);
        wrong.objection = Some(Objection::NoObject);
        assert_eq!(verdict(&wrong), Verdict::Drop);
    }

    #[test]
    fn a_fitting_part_of_speech_makes_a_word_surer() {
        let r = said("rabbif", "rabbit", 1, 1);
        assert!(sure(&r, 2.0) > sure(&r, -2.0) + 0.05);
    }
}
