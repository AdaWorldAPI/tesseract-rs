//! Whether a word can stand where a guess puts it, judged by English case and
//! direction marking alone.
//!
//! English marks the dative and accusative almost only through prepositions
//! (`to`, `for`, `into`, ...) and through its pronouns (`she` / `her`). That is
//! little, but it is hard: after such a marker an object must follow, so a
//! subject pronoun, an auxiliary or a second bare `to` cannot. [`objection`]
//! says so and stays silent about everything else. Silence is not approval:
//! which of its functions a `to` has here (goal, recipient, purpose, ...) is
//! not decided by the word next to it, and nothing here claims it is.

use lance_graph_contract::grammar::clause_cues::{is_modal_aux, pronoun_case, PronounCase};

/// Why a word cannot stand between its neighbours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objection {
    /// A preposition needs an object, and this is not one (`with se`, read as
    /// `with so` or `with she`).
    NoObject,
    /// An article or possessive needs a noun, and this is not one (`the of`).
    NoNoun,
    /// A subject pronoun needs its verb, and this is not one (`she the`).
    NoVerb,
}

/// Prepositions that mark a case or direction and always take an object after
/// them. `in`, `on`, `by`, `up`, ... also end a phrase (`came in and`), so
/// they are not here.
const MARKERS: &[&str] = &[
    "to", "of", "at", "for", "with", "from", "into", "onto", "upon", "towards", "toward", "among",
    "against",
];
const ARTICLES: &[&str] = &[
    "the", "a", "an", "my", "your", "our", "their", "its", "every",
];
const FINITE: &[&str] = &[
    "is", "was", "are", "were", "has", "had", "does", "did", "am",
];

/// Why `word` cannot stand between `before` and `after` (lowercase words, empty
/// where a sentence or the text ends), or `None`: no objection, or nothing to
/// go by.
#[must_use]
pub fn objection(before: &str, word: &str, after: &str) -> Option<Objection> {
    let is = |list: &[&str], w: &str| list.contains(&w);
    let subject = |w: &str| pronoun_case(w) == Some(PronounCase::Nominative);
    let object = |w: &str| pronoun_case(w) == Some(PronounCase::Accusative);
    let finite = |w: &str| is(FINITE, w) || is_modal_aux(w);
    // `for she was late`: there `for` means because and marks no object.
    let subject_after_marker = |m: &str, w: &str| m != "for" && subject(w);
    if (is(MARKERS, before)
        && (subject_after_marker(before, word) || finite(word) || is(MARKERS, word)))
        || (is(MARKERS, word) && (subject_after_marker(word, after) || finite(after)))
    {
        return Some(Objection::NoObject);
    }
    let no_noun =
        |w: &str| subject(w) || object(w) || finite(w) || is(MARKERS, w) || is(ARTICLES, w);
    if (is(ARTICLES, before) && no_noun(word)) || (is(ARTICLES, word) && no_noun(after)) {
        return Some(Objection::NoNoun);
    }
    let no_verb = |w: &str| subject(w) || is(ARTICLES, w);
    if (subject(before) && no_verb(word)) || (subject(word) && no_verb(after)) {
        return Some(Objection::NoVerb);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_marker_without_its_object_is_objected_to() {
        assert_eq!(objection("with", "she", ""), Some(Objection::NoObject));
        assert_eq!(objection("in", "to", "was"), Some(Objection::NoObject));
        assert_eq!(objection("on", "the", "of"), Some(Objection::NoNoun));
        assert_eq!(objection("she", "the", "door"), Some(Objection::NoVerb));
    }

    #[test]
    fn what_english_leaves_open_is_not_objected_to() {
        for (a, w, b) in [
            ("gave", "her", "the"),
            ("to", "her", "sister"),
            ("with", "them", "to"),
            ("came", "in", "and"),
            ("the", "rabbit", "was"),
            ("she", "was", "to"),
            ("", "the", ""),
            ("late", "for", "she"),
            ("am", "i", "to"),
        ] {
            assert_eq!(objection(a, w, b), None, "{a} {w} {b}");
        }
    }
}
