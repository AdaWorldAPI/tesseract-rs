//! The reasoning layer over assembled sentences: `deepnsm`'s SPO extraction
//! plus a [`CausalEdge64`] belief per sentence and per triple.
//!
//! **Not a 15th OGAR capability.** `OcrRequest`/`OcrResponse`'s
//! exhaustiveness fuse (see the crate root docs) ties `COVERED_CAPABILITIES`
//! 1:1 to `ogar_vocab::ocr_actions::OCR_ACTION_NAMES` — reasoning over
//! already-recognized text is explicitly OUTSIDE that declared OCR action
//! table (`tesseract-rs/CLAUDE.md`'s own framing: "the OPTIONAL seed a
//! consumer feeds via OGAR", never one of the 14 canonical OCR actions).
//! This module is a plain post-processing library a caller reaches for
//! AFTER getting a [`DocPage`](tesseract_ocr::DocPage) — no request/response
//! variant, no capability mint, no exhaustiveness-fuse change.
//!
//! ## What this wires, and what it deliberately does not
//!
//! Per `tesseract-rs/CLAUDE.md`'s "AS-IS BOUNDARY" analysis, the cost of
//! reaching lance-graph's reasoning surface splits into three pieces, only
//! two of which are cheap:
//!
//! - **[`CausalEdge64`]** — the zero-dep `causal-edge` crate. Its F (bits
//!   24..31) and C (bits 32..39) bytes ARE the NARS truth, so the belief is
//!   computed in integers and stored there, never as an `f32` pair. Wired
//!   here; see [`sentence_truth_u8`].
//! - **Per-sentence SPO** (`deepnsm`'s 6-state PoS FSM → triples) — path
//!   deps `ndarray` + `lance-graph-contract`, both already satisfied
//!   transitively in this workspace. Wired here, via the LOW-level
//!   `Vocabulary` + `parser` API (NOT `DeepNsmEngine::load`, which also
//!   needs a `codebook_pq.bin`/`cam_codes.bin` pair this repo does not
//!   ship — those only feed the VSA/distance-matrix half of the pipeline,
//!   which SPO extraction does not need).
//! - **NARS *reasoning*** (belief arena, revision, the 5 tactics) — lives in
//!   `lance-graph-planner`, which pulls `serde`/`tokio`/`tracing` — outside
//!   this crate's lean dependency set. NOT wired here; a caller that needs
//!   revision-over-time across multiple recognized documents reaches for
//!   `lance-graph-planner` directly, downstream of this module's output.
//!
//! ## Narrowed limitation: `deepnsm`'s vocabulary is context-blind on
//! ## noun/verb homographs — a targeted rule now covers the common case
//!
//! `Vocabulary::tokenize` assigns exactly one PoS per surface form, chosen
//! by that form's own COCA corpus frequency, with no sentence context.
//! Common English noun/verb homographs (`bite(s)`, `run(s)`, `sleep(s)`,
//! `walk(s)`, …) resolve to whichever sense is more frequent OVERALL — often
//! the noun sense, even mid-verb-phrase. Measured directly against the real
//! `word_frequency/` data while wiring this module: "the dog bites the man"
//! tagged `bites` as `Noun` (its `word_forms.csv` wordFreq 5275 beats the
//! verb sense's 1559), so [`SentenceReasoner::analyze`] returned ZERO
//! triples for that sentence — not because the FSM parser was wrong (a
//! hand-built token sequence with `bites` forced to `Verb` correctly yields
//! `SPO(dog, bites, man)`), but because the upstream PoS tag was already
//! wrong before the parser ever saw it. Context-free frequency-based
//! tagging picks one reading, and it is not always the right one.
//!
//! [`SentenceReasoner::disambiguate`] closes the common case of this,
//! running between tokenize and parse: for a surface form with BOTH a noun
//! and a verb reading (built from the same `word_forms.csv`/
//! `word_rank_lookup.csv` data at load time, see the `homographs` table), it
//! looks at the *previous* token (skipping over adverbs) and picks Noun
//! after a determiner/adjective/preposition (the filler slot of a noun
//! phrase: "the bites", "big runs", "of bites") or Verb after a nominal
//! (noun/pronoun) or modal subject ("dog bites", "he runs", "will run").
//! Anything else — including sentence-initial position, where there is no
//! previous token to judge by — is left unchanged.
//!
//! This is still a narrow, structural limitation, not a general PoS
//! tagger: it covers exactly the noun/verb-after-a-determiner-or-subject
//! pattern. Sentence-initial homographs ("Plan the trip carefully."), gerunds, other
//! PoS pairs (noun/adjective, etc.), and deeper syntax (relative clauses,
//! coordination) are all still unhandled — disambiguating those in general
//! would need the surrounding tokens at a scale closer to a real PoS
//! tagger. [`SentenceBelief::resolved`] is unaffected either way (the word
//! still counts as "resolved," under whichever PoS was chosen), so it stays
//! a useful signal even when `triples` comes back empty for an unhandled
//! case.

use std::collections::HashMap;
use std::path::Path;

use deepnsm::parser::Parser;
use deepnsm::pos::PoS;
use deepnsm::spo::SpoTriple;
use deepnsm::vocabulary::{Token, Vocabulary};

pub use causal_edge::{CausalEdge64, CausalMask};

use crate::sentences::AssembledSentence;

/// A failure loading the [`SentenceReasoner`]'s vocabulary.
#[derive(Debug)]
pub struct ReasoningError(String);

impl std::fmt::Display for ReasoningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "deepnsm vocabulary: {}", self.0)
    }
}

impl std::error::Error for ReasoningError {}

/// One SPO triple resolved back to its lemma text (from `deepnsm`'s 12-bit
/// vocabulary ranks — see [`SpoTriple`]). `object` is `None` for an
/// intransitive triple ([`SpoTriple::has_object`] false), never the literal
/// sentinel word at rank [`deepnsm::spo::NO_ROLE`].
///
/// `edge` is the triple's [`CausalEdge64`]: the sentence's F/C, the Pearl
/// mask (`SPO` transitive, `SP` intransitive) and the triple's position in
/// its sentence as the W slot. The S/P/O bytes stay zero: they hold 8-bit
/// palette indices, and `deepnsm`'s 12-bit ranks do not fit them, so the
/// lemma text above is the triple's identity. Epi5 stays 0 (direct, open):
/// OCR plus a parse certifies nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTriple {
    /// The subject's lemma.
    pub subject: String,
    /// The predicate's lemma.
    pub predicate: String,
    /// The object's lemma, or `None` for an intransitive triple.
    pub object: Option<String>,
    /// The triple's edge — see the type docs.
    pub edge: CausalEdge64,
}

/// Triples past this many in one sentence keep W slot 0: W is six bits.
pub const MAX_W_SLOTS: usize = 64;

/// One assembled sentence plus what the reasoning layer could extract from
/// it: `deepnsm`'s SPO triples (resolved to lemma text), the FSM's token
/// counts, and a [`CausalEdge64`] belief blending OCR confidence with token
/// coverage — see [`sentence_truth_u8`].
#[derive(Clone, Debug, PartialEq)]
pub struct SentenceBelief {
    /// The source sentence (text, bbox, contributing lines, OCR mean_conf).
    pub sentence: AssembledSentence,
    /// SPO triples the FSM parser resolved from this sentence's tokens.
    pub triples: Vec<ResolvedTriple>,
    /// Tokens the FSM classified (`ParseResult::resolved_tokens`).
    pub resolved: usize,
    /// All tokens of the sentence. Coverage is `resolved / tokens`, kept as
    /// two counts so no float is stored.
    pub tokens: usize,
    /// The sentence's belief: F/C from [`sentence_truth_u8`], no Pearl mask,
    /// W slot 0, Epi5 0. Each triple's own edge carries the same F/C.
    pub edge: CausalEdge64,
}

/// Maps OCR confidence + parse coverage to the `(frequency, confidence)`
/// bytes of a [`CausalEdge64`] — the belief about a recognized-and-parsed
/// sentence's reliability. Integer arithmetic only.
///
/// **This module's own construction, not a transcode of any Tesseract or
/// NARS-canonical formula** — same footing as `structured.rs`'s `doc.v1` /
/// `rectify.rs`'s heuristics: consumer-side synthesis over a proven
/// substrate, documented as such rather than asserted as ground truth.
///
/// - `frequency` — the plain mean of two independent "is this trustworthy"
///   signals on the 0..=255 scale: OCR mean word confidence
///   (`pct * 255 / 100`) and FSM coverage (`resolved * 255 / tokens`). A
///   simple average keeps neither signal dominating.
/// - `confidence` — the NARS evidence discount `w * 255 / (w + 1)` with `w`
///   the token count (the same `k = 1` form as
///   `lance_graph_arm_discovery::arm_to_truth_u8`): more tokens is more
///   evidence, approaching but never reaching 255.
///
/// `mean_word_conf` arrives as the OCR surface's percent value and is
/// truncated to a whole percent once, here; nothing after that is a float.
/// `resolved` is clamped to `tokens`.
#[must_use]
pub fn sentence_truth_u8(mean_word_conf: f32, resolved: usize, tokens: usize) -> (u8, u8) {
    // A float-to-int `as` saturates and maps NaN to 0, so the clamp to 100
    // is the only bound needed.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pct = (mean_word_conf as u32).min(100);
    let ocr = pct * 255 / 100;
    // No tokens: no coverage. resolved <= tokens keeps the quotient <= 255.
    let cov = (resolved.min(tokens) * 255)
        .checked_div(tokens)
        .map_or(0, |q| u32::try_from(q).unwrap_or(255));
    let f = u8::try_from((ocr + cov) / 2).unwrap_or(u8::MAX);
    let c = u8::try_from(tokens.saturating_mul(255) / (tokens + 1)).unwrap_or(u8::MAX);
    (f, c)
}

/// An edge carrying only F/C — the sentence-level belief.
fn truth_edge(f: u8, c: u8) -> CausalEdge64 {
    let mut e = CausalEdge64(0);
    e.set_frequency_u8(f);
    e.set_confidence_u8(c);
    e
}

/// A surface form that has BOTH a noun reading and a verb reading in the
/// loaded `deepnsm` vocabulary — e.g. "bites" (noun index 3923, "the
/// bites"; verb index 2942, "he bites"). Both indexes are 0-based
/// `deepnsm` vocabulary ranks, the same space [`deepnsm::vocabulary::Token::rank`]
/// lives in. Built once at load time by [`SentenceReasoner::from_vocab_dir`]
/// — see [`load_homographs`].
#[derive(Clone, Copy, Debug)]
struct NounVerb {
    /// 0-based vocabulary rank for this surface form's NOUN reading.
    noun: u16,
    /// 0-based vocabulary rank for this surface form's VERB reading.
    verb: u16,
}

/// Scan `word_forms.csv` and `word_rank_lookup.csv` in `dir` for surface
/// forms that resolve to a DIFFERENT vocabulary rank depending on whether
/// they are read as a noun or a verb, and record the first rank seen for
/// each PoS per surface form (lowercased). A form is kept only if BOTH a
/// noun and a verb rank were found for it.
///
/// If either CSV is missing or unreadable, this simply produces a smaller
/// (possibly empty) table — never an error beyond what
/// [`Vocabulary::load`]'s own read of the same files already reports.
fn load_homographs(dir: &Path) -> HashMap<String, NounVerb> {
    let mut nouns: HashMap<String, u16> = HashMap::new();
    let mut verbs: HashMap<String, u16> = HashMap::new();

    fn record(
        surface: &str,
        pos_letter: &str,
        rank_1based: &str,
        nouns: &mut HashMap<String, u16>,
        verbs: &mut HashMap<String, u16>,
    ) {
        let Ok(rank) = rank_1based.parse::<usize>() else {
            return;
        };
        let idx = rank.saturating_sub(1);
        if idx >= deepnsm::vocabulary::VOCAB_SIZE {
            return;
        }
        // Safe: idx < VOCAB_SIZE (4096), well within u16's range.
        #[allow(clippy::cast_possible_truncation)]
        let idx = idx as u16;
        let surface = surface.to_lowercase();
        match pos_letter {
            "n" => {
                nouns.entry(surface).or_insert(idx);
            }
            "v" => {
                verbs.entry(surface).or_insert(idx);
            }
            _ => {}
        }
    }

    // word_forms.csv: lemRank,lemma,PoS,lemFreq,wordFreq,word — surface
    // form is column 5, matching Vocabulary::load's own reading of it.
    if let Ok(content) = std::fs::read_to_string(dir.join("word_forms.csv")) {
        for line in content.lines().skip(1) {
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() < 6 {
                continue;
            }
            record(fields[5], fields[2], fields[0], &mut nouns, &mut verbs);
        }
    }

    // word_rank_lookup.csv: rank,word,pos,freq
    if let Ok(content) = std::fs::read_to_string(dir.join("word_rank_lookup.csv")) {
        for line in content.lines().skip(1) {
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() < 4 {
                continue;
            }
            record(fields[1], fields[2], fields[0], &mut nouns, &mut verbs);
        }
    }

    nouns
        .into_iter()
        .filter_map(|(surface, noun)| {
            verbs
                .get(&surface)
                .map(|&verb| (surface, NounVerb { noun, verb }))
        })
        .collect()
}

/// A loaded `deepnsm` vocabulary + FSM parser, ready to extract SPO triples
/// from [`AssembledSentence`]s.
pub struct SentenceReasoner {
    vocab: Vocabulary,
    parser: Parser,
    /// Surface forms with both a noun and a verb reading — see
    /// [`load_homographs`] and [`Self::disambiguate`].
    homographs: HashMap<String, NounVerb>,
}

impl SentenceReasoner {
    /// Load the `deepnsm` 4,096-word COCA vocabulary from `dir` (the
    /// `word_frequency/` directory shipped in the `deepnsm` crate — see
    /// [`deepnsm::vocabulary::Vocabulary::load`]'s module docs for the two
    /// CSVs it reads). Uses [`deepnsm::parser::DEFAULT_COVERAGE_THRESHOLD`]
    /// (0.85).
    ///
    /// # Errors
    ///
    /// [`ReasoningError`] if the vocabulary CSVs can't be read/parsed.
    pub fn from_vocab_dir(dir: &Path) -> Result<Self, ReasoningError> {
        let vocab = Vocabulary::load(dir).map_err(ReasoningError)?;
        let homographs = load_homographs(dir);
        Ok(Self {
            vocab,
            parser: Parser::new(),
            homographs,
        })
    }

    /// The loaded vocabulary — the SAME instance [`Self::analyze`] tokenizes
    /// against. Exposed so a caller building a SECOND reasoning pipeline over
    /// the same COCA tags (e.g. feeding a different PoS-aware FSM) reuses
    /// this loaded vocabulary instead of re-parsing `word_rank_lookup.csv` +
    /// `word_forms.csv` a second time. Read-only: nothing outside this module
    /// mutates a `SentenceReasoner`'s vocabulary once loaded.
    #[must_use]
    pub fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    /// Resolve the noun/verb PoS ambiguity for tokens whose surface form
    /// has both readings (see [`Self::homographs`], built once at load
    /// time by [`load_homographs`]). Runs between tokenize and parse — see
    /// the module docs' "Narrowed limitation" section.
    ///
    /// Processes left to right: for each ambiguous token, the *previous*
    /// token's PoS (skipping over any [`PoS::Adverb`]s in between, so
    /// "he quickly runs" still reads a nominal subject two tokens back)
    /// decides the reading. A determiner/adjective/preposition before it
    /// means Noun (the filler of a noun phrase — "the bites", "big runs",
    /// "of bites"); a nominal ([`PoS::is_nominal`]) or [`PoS::Modal`]
    /// subject means Verb ("dog bites", "he runs", "will run") — except that
    /// after a nominal, a verb or modal as the NEXT token means Noun instead
    /// (a noun compound: "the dog runs are open"). Anything
    /// else — including no previous token at all, at sentence start — is
    /// left unchanged. Each decision is made against the PREVIOUS token's
    /// pos as already decided by this same left-to-right pass, which is
    /// intended (an ambiguous token never needs to look more than one slot
    /// back).
    fn disambiguate(&self, tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            let Some(&NounVerb { noun, verb }) = self.homographs.get(&tokens[i].surface) else {
                continue;
            };

            let mut prev_pos = None;
            let mut j = i;
            while j > 0 {
                j -= 1;
                if tokens[j].pos != PoS::Adverb {
                    prev_pos = Some(tokens[j].pos);
                    break;
                }
            }

            let Some(prev_pos) = prev_pos else {
                // Sentence-initial (or only adverbs precede it) — no
                // previous-token signal to judge by, leave unchanged.
                continue;
            };

            // After a nominal, the word may be the verb ("dog bites") or the
            // head of a noun compound ("dog runs are open"). A verb or modal
            // right after it means the clause's verb is still to come, so
            // the homograph belongs to the noun phrase.
            let next_is_verbal = tokens[i + 1..]
                .iter()
                .find(|t| t.pos != PoS::Adverb)
                .is_some_and(|t| matches!(t.pos, PoS::Verb | PoS::Modal));

            if matches!(prev_pos, PoS::Article | PoS::Adjective | PoS::Preposition)
                || (prev_pos.is_nominal() && next_is_verbal)
            {
                tokens[i].pos = PoS::Noun;
                tokens[i].rank = Some(noun);
            } else if prev_pos.is_nominal() || prev_pos == PoS::Modal {
                tokens[i].pos = PoS::Verb;
                tokens[i].rank = Some(verb);
            }
        }
    }

    /// Resolve one [`SpoTriple`]'s vocabulary ranks to lemma text, and stamp
    /// its edge: the sentence's F/C (`truth`), the Pearl mask, W = `slot`.
    fn resolve_triple(&self, t: &SpoTriple, truth: CausalEdge64, slot: usize) -> ResolvedTriple {
        let object = t
            .has_object()
            .then(|| self.vocab.word(t.object()).to_string());
        let mut edge = truth;
        edge.set_causal_mask(if object.is_some() {
            CausalMask::SPO
        } else {
            CausalMask::SP
        });
        let w = u8::try_from(slot)
            .ok()
            .filter(|&w| usize::from(w) < MAX_W_SLOTS);
        ResolvedTriple {
            subject: self.vocab.word(t.subject()).to_string(),
            predicate: self.vocab.word(t.predicate()).to_string(),
            object,
            edge: edge.with_w_slot(w.unwrap_or(0)),
        }
    }

    /// Run SPO extraction + [`sentence_truth_u8`] over every assembled
    /// sentence, in order. A sentence with zero resolvable tokens (e.g. an
    /// empty or all-OOV line) still produces a [`SentenceBelief`] — with an
    /// empty `triples` list and `resolved: 0` — never silently dropped.
    #[must_use]
    pub fn analyze(&self, sentences: Vec<AssembledSentence>) -> Vec<SentenceBelief> {
        sentences
            .into_iter()
            .map(|sentence| {
                let mut tokens = self.vocab.tokenize(&sentence.text);
                self.disambiguate(&mut tokens);
                let result = self.parser.parse_with_coverage(&tokens);
                let resolved = result.resolved_tokens.len();
                let (f, c) = sentence_truth_u8(sentence.mean_conf, resolved, tokens.len());
                let edge = truth_edge(f, c);
                let triples = result
                    .structure
                    .triples
                    .iter()
                    .enumerate()
                    .map(|(i, t)| self.resolve_triple(t, edge, i))
                    .collect();
                SentenceBelief {
                    sentence,
                    triples,
                    resolved,
                    tokens: tokens.len(),
                    edge,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn sentence_truth_u8_blends_ocr_conf_and_coverage() {
        // Full OCR confidence and full coverage: both signals 255.
        assert_eq!(sentence_truth_u8(100.0, 3, 3), (255, 191));
        // 3 tokens -> c = 3 * 255 / 4 = 191 exactly.
        assert_eq!(sentence_truth_u8(100.0, 3, 3).1, 191);
        // 80 % OCR (204) and 1/2 coverage (127): mean 165.
        assert_eq!(sentence_truth_u8(80.0, 1, 2).0, 165);
    }

    #[test]
    fn sentence_truth_u8_confidence_increases_with_more_tokens() {
        let few = sentence_truth_u8(80.0, 1, 1).1;
        let many = sentence_truth_u8(80.0, 10, 10).1;
        assert!(
            many > few,
            "more tokens must mean more evidence: {few} vs {many}"
        );
        assert!(
            sentence_truth_u8(80.0, 1000, 1000).1 < 255,
            "never reaches 255"
        );
    }

    #[test]
    fn sentence_truth_u8_frequency_increases_with_word_conf() {
        let low = sentence_truth_u8(40.0, 2, 4).0;
        let high = sentence_truth_u8(95.0, 2, 4).0;
        assert!(
            high > low,
            "higher OCR confidence must raise frequency: {low} vs {high}"
        );
    }

    #[test]
    fn sentence_truth_u8_is_defined_at_the_edges() {
        assert_eq!(
            sentence_truth_u8(0.0, 0, 0),
            (0, 0),
            "no tokens: no evidence"
        );
        assert_eq!(
            sentence_truth_u8(f32::NAN, 0, 0),
            (0, 0),
            "NaN conf reads as 0"
        );
        assert_eq!(
            sentence_truth_u8(250.0, 9, 3).0,
            255,
            "conf and resolved clamp"
        );
        assert_eq!(
            sentence_truth_u8(-5.0, 0, 4).0,
            0,
            "negative conf reads as 0"
        );
    }

    #[test]
    fn the_sentence_edge_carries_the_truth_bytes() {
        let (f, c) = sentence_truth_u8(90.0, 3, 4);
        let e = truth_edge(f, c);
        assert_eq!((e.frequency_u8(), e.confidence_u8()), (f, c));
        assert_eq!(e.w_slot(), 0);
        assert_eq!(e.epistemic_raw5(), 0, "OCR plus a parse certifies nothing");
    }

    /// Sibling-repo path to `deepnsm`'s bundled `word_frequency/` data —
    /// mirrors this crate's own `../../../lance-graph/...` path-dep
    /// convention (see `Cargo.toml`). Graceful-skip when absent, matching
    /// the established pattern for real-data tests in this workspace
    /// (`lib.rs`'s `smoke_recognize_line_matches_proven_regression`).
    fn vocab_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../lance-graph/crates/deepnsm/word_frequency")
    }

    #[test]
    fn analyze_extracts_a_real_spo_triple_from_a_simple_sentence() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "analyze_extracts_a_real_spo_triple_from_a_simple_sentence: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        // NOT "The dog bites the man." — measured during this wiring (see
        // this fn's doc comment): deepnsm's vocabulary resolves "bites" to
        // its NOUN sense (word_forms.csv's noun-lemma row for "bites" has
        // wordFreq 5275 vs the verb-lemma row's 1559 — a real corpus-
        // frequency fact, not a lookup bug), so the FSM never sees a verb
        // token to anchor a triple on. "sees" has no such competing noun
        // sense and resolves correctly — verified against the REAL
        // tokenize() path, not hand-built tokens, so this is an honest
        // end-to-end proof of the wiring in this module.
        let sentence = AssembledSentence {
            text: "The dog sees the cat.".to_string(),
            bbox: (0, 0, 100, 10),
            line_indices: vec![0],
            mean_conf: 95.0,
        };
        let beliefs = reasoner.analyze(vec![sentence]);
        assert_eq!(beliefs.len(), 1);
        let belief = &beliefs[0];
        assert!(
            belief.resolved > 0,
            "a real English sentence over the real COCA vocabulary must resolve \
             SOME tokens, not report zero coverage"
        );
        assert_eq!(
            (belief.edge.frequency_u8(), belief.edge.confidence_u8()),
            sentence_truth_u8(95.0, belief.resolved, belief.tokens),
            "the sentence edge carries the computed truth bytes"
        );
        assert!(
            !belief.triples.is_empty(),
            "'The dog sees the cat.' is a canonical SVO sentence with an \
             unambiguous verb — the FSM must extract at least one SPO triple from it"
        );
        let triple = &belief.triples[0];
        assert!(
            !triple.subject.is_empty() && !triple.predicate.is_empty(),
            "resolved triple must carry real lemma text, not empty strings: {triple:?}"
        );
        for (i, t) in belief.triples.iter().enumerate() {
            assert_eq!(
                usize::from(t.edge.w_slot()),
                i,
                "W slot is the triple's position"
            );
            assert_eq!(t.edge.frequency_u8(), belief.edge.frequency_u8());
            assert_eq!(t.edge.confidence_u8(), belief.edge.confidence_u8());
        }
        assert_eq!(
            triple.edge.causal_mask(),
            CausalMask::SPO,
            "a transitive triple carries the SPO mask"
        );
    }

    /// Two triples in one sentence, one intransitive: W slots 0 and 1, and the
    /// mask follows the object. `v1_coca_d_baseline.rs` pins this sentence's
    /// triples as `(man,take,-) (man,any,bread)`.
    #[test]
    fn each_triple_edge_names_its_slot_and_mask() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!("each_triple_edge_names_its_slot_and_mask: skipping — no vocabulary");
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");
        let beliefs = reasoner.analyze(vec![AssembledSentence {
            text: "Each man took any bread.".to_string(),
            bbox: (0, 0, 100, 10),
            line_indices: vec![0],
            mean_conf: 90.0,
        }]);
        let t = &beliefs[0].triples;
        assert_eq!(t.len(), 2, "fixture must yield two triples: {t:?}");
        assert_eq!(t[0].object, None);
        assert_eq!(
            (t[0].edge.w_slot(), t[0].edge.causal_mask()),
            (0, CausalMask::SP)
        );
        assert_eq!(
            (t[1].edge.w_slot(), t[1].edge.causal_mask()),
            (1, CausalMask::SPO)
        );
    }

    #[test]
    fn analyze_never_drops_a_sentence_even_with_zero_coverage() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "analyze_never_drops_a_sentence_even_with_zero_coverage: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        // Gibberish, unlikely to resolve against the COCA vocabulary.
        let sentence = AssembledSentence {
            text: "Zxqvblorptfizzniknok wobbledoop.".to_string(),
            bbox: (0, 0, 100, 10),
            line_indices: vec![0],
            mean_conf: 40.0,
        };
        let beliefs = reasoner.analyze(vec![sentence]);
        assert_eq!(
            beliefs.len(),
            1,
            "a low/zero-coverage sentence must still produce a SentenceBelief, \
             never be silently dropped"
        );
    }

    #[test]
    fn homograph_after_a_subject_is_read_as_a_verb() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "homograph_after_a_subject_is_read_as_a_verb: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        // Anti-vacuity: prove the bug this fixture exercises is real on this
        // input BEFORE disambiguation — without it, "bites" resolves to its
        // Noun sense (see the module docs' "Narrowed limitation" section).
        let raw_tokens = reasoner.vocab().tokenize("The dog bites the man.");
        let raw_bites = raw_tokens
            .iter()
            .find(|t| t.surface == "bites")
            .expect("'bites' must tokenize to a real token");
        assert_eq!(
            raw_bites.pos,
            PoS::Noun,
            "the context-free tagger must still pick the Noun sense for \
             'bites' on this input — otherwise this fixture proves nothing \
             about the disambiguation pass"
        );

        let sentence = AssembledSentence {
            text: "The dog bites the man.".to_string(),
            bbox: (0, 0, 100, 10),
            line_indices: vec![0],
            mean_conf: 95.0,
        };
        let beliefs = reasoner.analyze(vec![sentence]);
        assert_eq!(beliefs.len(), 1);
        let belief = &beliefs[0];
        assert!(
            !belief.triples.is_empty(),
            "disambiguation should recover a verb reading for 'bites', \
             yielding at least one SPO triple"
        );
        let has_expected = belief
            .triples
            .iter()
            .any(|t| t.subject == "dog" && t.predicate == "bite");
        assert!(
            has_expected,
            "expected an SPO(dog, bite, ...) triple, got {:?}",
            belief.triples
        );
    }

    #[test]
    fn homograph_after_a_determiner_stays_a_noun() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "homograph_after_a_determiner_stays_a_noun: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        let mut tokens = reasoner.vocab().tokenize("The bites were painful.");
        reasoner.disambiguate(&mut tokens);
        let bites = tokens
            .iter()
            .find(|t| t.surface == "bites")
            .expect("'bites' must tokenize to a real token");
        assert_eq!(
            bites.pos,
            PoS::Noun,
            "'bites' after the determiner 'the' must stay a Noun reading"
        );
    }

    /// The noun branch's can-fire test. `homograph_after_a_determiner_stays_a_noun`
    /// cannot fail on its own: the context-free tagger already reads `bites`
    /// as a noun there, so removing the noun branch changes nothing. `plan`
    /// is one of the homographs the tagger reads as a VERB (measured: also
    /// `study`, `answer`, `attack`), so only the noun branch can turn it
    /// into a noun after `the`.
    #[test]
    fn homograph_after_a_determiner_is_read_as_a_noun() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "homograph_after_a_determiner_is_read_as_a_noun: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        let raw = reasoner.vocab().tokenize("The plan was simple.");
        let raw_plan = raw
            .iter()
            .find(|t| t.surface == "plan")
            .expect("'plan' must tokenize to a real token");
        assert_eq!(
            raw_plan.pos,
            PoS::Verb,
            "the context-free tagger must read 'plan' as a verb here, or this \
             fixture cannot tell the noun branch from no branch at all"
        );
        assert!(
            reasoner.homographs.contains_key("plan"),
            "'plan' must be in the noun/verb side table"
        );

        let mut tokens = raw.clone();
        reasoner.disambiguate(&mut tokens);
        let plan = tokens
            .iter()
            .find(|t| t.surface == "plan")
            .expect("'plan' survives disambiguation");
        assert_eq!(
            plan.pos,
            PoS::Noun,
            "'plan' after the determiner 'the' must be read as a noun"
        );
        assert_eq!(
            plan.rank,
            Some(reasoner.homographs["plan"].noun),
            "the rank must move to the noun lemma together with the PoS"
        );
    }

    /// A nominal before the homograph does not make it a verb when a verb
    /// follows: in "The dog runs are open." `runs` heads a noun compound
    /// (enclosures) and `are` is the clause's verb.
    #[test]
    fn homograph_in_a_noun_compound_stays_a_noun() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "homograph_in_a_noun_compound_stays_a_noun: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        let mut tokens = reasoner.vocab().tokenize("The dog runs are open.");
        let pos_of = |ts: &[Token], w: &str| ts.iter().find(|t| t.surface == w).map(|t| t.pos);
        assert!(
            pos_of(&tokens, "dog").is_some_and(PoS::is_nominal),
            "fixture needs 'dog' to be nominal, got {:?}",
            pos_of(&tokens, "dog")
        );
        assert_eq!(
            pos_of(&tokens, "are"),
            Some(PoS::Verb),
            "fixture needs 'are' to be tagged a verb, or it does not exercise the next-token check"
        );

        reasoner.disambiguate(&mut tokens);
        let runs = tokens
            .iter()
            .find(|t| t.surface == "runs")
            .expect("'runs' must tokenize to a real token");
        assert_eq!(
            runs.pos,
            PoS::Noun,
            "'runs' between a noun and a verb heads a noun compound"
        );
        assert_eq!(runs.rank, Some(reasoner.homographs["runs"].noun));
    }

    #[test]
    fn homograph_at_sentence_start_is_left_unchanged() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "homograph_at_sentence_start_is_left_unchanged: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        let tokens = reasoner.vocab().tokenize("Plan the trip carefully.");
        let original_pos = tokens[0].pos;
        let mut disambiguated = tokens.clone();
        reasoner.disambiguate(&mut disambiguated);
        assert_eq!(
            disambiguated[0].pos, original_pos,
            "a sentence-initial homograph has no previous token to judge by \
             and must be left exactly as the tokenizer produced it"
        );
    }

    #[test]
    fn the_side_table_holds_real_noun_verb_pairs() {
        let dir = vocab_dir();
        if !dir.join("word_rank_lookup.csv").exists() {
            eprintln!(
                "the_side_table_holds_real_noun_verb_pairs: skipping — \
                 {} not present in this environment",
                dir.display()
            );
            return;
        }
        let reasoner =
            SentenceReasoner::from_vocab_dir(&dir).expect("load the real deepnsm vocabulary");

        let bites = reasoner
            .homographs
            .get("bites")
            .expect("'bites' must be a recorded homograph");
        assert_eq!(bites.noun, 3923, "bites' noun rank (0-based)");
        assert_eq!(bites.verb, 2942, "bites' verb rank (0-based)");

        let runs = reasoner
            .homographs
            .get("runs")
            .expect("'runs' must be a recorded homograph");
        assert_eq!(runs.noun, 1224, "runs' noun rank (0-based)");
        assert_eq!(runs.verb, 201, "runs' verb rank (0-based)");
    }
}
