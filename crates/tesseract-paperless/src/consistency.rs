//! `consistency` — a document reaches lance-graph the way the KJV does, and
//! then gets read back through it: real per-sentence SPO extraction over
//! deepnsm-v2's FSM and trained CAM-PQ 96 semantic space, with OCR word
//! confidence as the "muscle memory" anchor and every correction reported
//! with provenance, never silent.
//!
//! ## The three layers, and what each one actually is
//!
//! - **LSTM = mechanical muscle memory.** The recognizer's per-word
//!   confidence (`DocWord::conf`) is never re-derived here — it is read as
//!   given, and HIGH-confidence words are the anchors this whole module
//!   depends on and never itself corrects. Fast, first-pass, load-bearing.
//! - **Graph/grammar consistency recovery.** deepnsm-v2's REAL
//!   multi-reading FSM (not v1's parser) runs on every assembled
//!   sentence, producing role-typed (subject/predicate/object) triples
//!   addressed to `(page, line_indices, bbox)` — a document's own natural
//!   tree in place of the KJV's book:chapter:verse. **Honest scope:** v1
//!   (`SentenceReasoner::vocab`) only splits the sentence into surfaces; the
//!   readings come from v2's own lexical layer — the COCA lemma table first
//!   (F9), then every `word_forms.csv` reading, folded by
//!   [`deepnsm_v2::coca`] — and v2's multi-reading FSM
//!   ([`deepnsm_v2::fsm::parse_readings`]) keeps the readings the structure
//!   cannot separate. Triples found on every surviving reading are
//!   [`GraphSentence::triples`]; the rest are only counted
//!   ([`GraphSentence::alternative_triples`]). What v2 contributes beyond
//!   that is the clause machinery (relative clauses, subject-carry chaining)
//!   and a TRAINED distributional semantic space (`Nsm::word_similarity`). "Consistency recovery" here means:
//!   a low-confidence role-filler's Levenshtein candidate (from
//!   [`tesseract_ogar::correction`]) is endorsed only when it is
//!   MEANING-CLOSER to the sentence's own other high-confidence content
//!   words than the original recognition was — topical/semantic coherence,
//!   not syntactic selectional restriction, and declines outright wherever
//!   either word lacks a trained code (never fabricates a verdict from an
//!   absent signal).
//! - **Token recovery.** `DocWord::text`/bbox are already byte-exact by
//!   construction (`tesseract-rs/CLAUDE.md`, `E-ONE-RECEIPT-MANY-BORROWED-
//!   CONSUMERS-1`) — nothing here invents a new addressing scheme. Every
//!   [`GraphTriple`] and [`ConsistencyCorrection`] carries the ORIGINAL text
//!   and its exact `line_indices`/bbox alongside any endorsed candidate, so
//!   a caller can always recover what was actually printed regardless of
//!   what this module concluded about it.
//!
//! ## Vocabulary coverage — measured, not assumed
//!
//! `bible_vocab.txt` is the KJV's OWN 12,543-word vocabulary (per
//! `deepnsm-v2`'s own crate docs), not a general-English list. A modern
//! document's everyday nouns/verbs WILL be partially out-of-vocabulary —
//! measured on this repo's own `corpus/pages/page_01.gt.txt`: 30/38 (79%)
//! unique words in-vocab, but content words like "clock"/"coffee"/"boots"/
//! "hike"/"rack"/"ticked"/"cooled" are OOV, and an OOV role-filler cannot be
//! semantically judged (no [`deepnsm_v2::Cam96`] code exists for it) —
//! [`GraphSentence::tokens_in_vocab`]/`tokens_total` report this per
//! sentence so a caller sees the real coverage rather than a silent gap.

// Every count/ratio computed here (token counts, occurrence tallies,
// coverage fractions) is a small telemetry number bound by a sentence's or
// page's own token count — never realistically large enough for f32's
// 23-bit mantissa to matter. Scoped to this module rather than argued at
// each of the several call sites.
#![allow(clippy::cast_precision_loss)]

use std::collections::HashMap;
use std::path::Path;

use deepnsm_v2::coca::{fsm_pos_tag, reading_set};
use deepnsm_v2::codebook::{CodebookError, load_cam96_codes, load_cam96_space};
use deepnsm_v2::fsm::{Pos as V2Pos, PosSet, Reading, parse_readings};
#[cfg(test)]
use deepnsm_v2::fsm::{Tagged, parse_to_spo};
use deepnsm_v2::lexical::{LexicalEvidence, load_word_forms_csv};
use deepnsm_v2::vocab::WordId;
use deepnsm_v2::{Nsm, PaletteVocab};

use lance_graph_thought_git::resolve::{Decision, certification_rank, decide, expectation_key};
use lance_graph_thought_git::slots::{Eviction, Slot, SlotPool};
use ogar_doc_ir::area::addresses;
use ogar_doc_ir::branch::{AreaBranches, BranchOffer, BranchOutcome};
use ogar_from_docv1::quantize_px;
#[cfg(test)]
use tesseract_ogar::PoS as V1Pos;
use tesseract_ogar::correction::{CorrectionPolicy, Lexicon, suggest};
pub use tesseract_ogar::reasoning::{CausalEdge64, CausalMask};
use tesseract_ogar::reasoning::{ReasoningError, SentenceReasoner};
use tesseract_ogar::sentences::{AssembledSentence, assemble_sentences};
use tesseract_ogar::{DocPage, Token as V1Token};

/// Which SPO role a word occupies — the address a [`ConsistencyCorrection`]
/// reports itself against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The clause's subject.
    Subject,
    /// The clause's verb.
    Predicate,
    /// The clause's object (transitive triples only).
    Object,
}

/// One SPO triple extracted from a recognized sentence, addressed to the
/// document's own `(page, line_indices, bbox)` tree — the sentence-level
/// generalization of KJV's book:chapter:verse address, over a document that
/// has no such pre-existing structure.
#[derive(Clone, Debug)]
pub struct GraphTriple {
    /// The sentence's own address (line indices + top-down bbox).
    pub line_indices: Vec<usize>,
    /// Top-down image bbox (the sentence's own).
    pub bbox: (i32, i32, i32, i32),
    /// The resolved subject lemma.
    pub subject: String,
    /// The resolved predicate lemma.
    pub predicate: String,
    /// The resolved object lemma, `None` for an intransitive triple.
    pub object: Option<String>,
    /// Mean OCR confidence (0-100) over every occurrence of the subject word
    /// id in this sentence.
    pub subject_conf: f32,
    /// Mean OCR confidence over every occurrence of the predicate word id.
    pub predicate_conf: f32,
    /// `None` only when the triple is intransitive (`object` is also
    /// `None`) — never a missing-but-expected value.
    pub object_conf: Option<f32>,
    /// This triple's belief: F/C from [`triple_truth_u8`] and the Pearl mask
    /// of an observation (`SO` transitive, `S` intransitive). W is main (0):
    /// an extracted fact is not a live thought. S/P/O bytes and Epi5 stay 0 —
    /// see [`tesseract_ogar::reasoning::ResolvedTriple`] for why.
    pub edge: CausalEdge64,
}

impl GraphTriple {
    /// The (role, text, confidence) triples this triple's roles resolve to,
    /// object included only when the triple is transitive.
    fn roles(&self) -> Vec<(Role, &str, f32)> {
        let mut r = vec![
            (Role::Subject, self.subject.as_str(), self.subject_conf),
            (
                Role::Predicate,
                self.predicate.as_str(),
                self.predicate_conf,
            ),
        ];
        if let (Some(obj), Some(conf)) = (&self.object, self.object_conf) {
            r.push((Role::Object, obj.as_str(), conf));
        }
        r
    }
}

/// One assembled sentence plus everything the graph layer extracted from
/// it — never dropped, even at zero coverage (mirrors
/// `SentenceReasoner::analyze`'s own guarantee).
#[derive(Clone, Debug)]
pub struct GraphSentence {
    /// The source sentence (text, bbox, contributing lines, OCR `mean_conf`).
    pub sentence: AssembledSentence,
    /// SPO triples the v2 FSM resolved from this sentence's tokens: those
    /// found on every reading the structure could not rule out.
    pub triples: Vec<GraphTriple>,
    /// Triples found on only some readings (a homograph the structure could
    /// not separate). Counted, not built: no confidence or truth is attached
    /// to a reading that may not hold.
    pub alternative_triples: usize,
    /// Tokens the v1 tagger produced for this sentence.
    pub tokens_total: usize,
    /// Of those, how many resolved to a `WordId` in v2's trained vocabulary
    /// (and so were visible to the FSM at all — an OOV token is structurally
    /// invisible, not merely uncertain).
    pub tokens_in_vocab: usize,
    /// Whether per-word confidence alignment succeeded for this sentence
    /// (token surfaces matched the flattened `DocWord` sequence 1:1). When
    /// `false`, every role's confidence in this sentence's triples falls
    /// back UNIFORMLY to `sentence.mean_conf` — declared, never guessed.
    pub well_aligned: bool,
}

/// One endorsed or declined correction candidate, reported whether or not
/// it was applied — "every change reported" extended to "every candidate
/// considered", matching `tesseract_ogar::correction`'s own doctrine.
#[derive(Clone, Debug)]
pub struct ConsistencyCorrection {
    /// The source sentence's line indices.
    pub line_indices: Vec<usize>,
    /// The source sentence's top-down image bbox `(left, top, right,
    /// bottom)` in pixels: where on the page the fact in doubt was read.
    pub bbox: (i32, i32, i32, i32),
    /// Which SPO role this correction concerns.
    pub role: Role,
    /// The word as originally recognized.
    pub original: String,
    /// The original word's OCR confidence (0-100).
    pub original_conf: f32,
    /// `None` when `tesseract_ogar::correction::suggest` itself declined
    /// (a digit, a known word, below the length floor, or nothing in
    /// budget) — the graph layer never proposes where the lexical layer
    /// found nothing.
    pub lexical_candidate: Option<String>,
    /// Mean [`Nsm::word_similarity`] between the ORIGINAL word and the
    /// triple's OTHER high-confidence content roles. `None` when no other
    /// role has a trained code to compare against (never fabricated).
    pub context_similarity_original: Option<f32>,
    /// Same, for `lexical_candidate`. `None` for the same reason, or if
    /// there is no candidate.
    pub context_similarity_candidate: Option<f32>,
    /// The two lanes' beliefs, each a `CausalEdge64` whose W is its
    /// thought-git lane: `.0` keeps the OCR text, `.1` takes the candidate.
    /// F is the context similarity (clamped to 0..1, as a byte), C the
    /// evidence count of that similarity. `None` where the word has no
    /// trained code (no evidence) or there is no candidate.
    pub beliefs: (Option<CausalEdge64>, Option<CausalEdge64>),
    /// The two lanes' thought-git lane numbers (`1..=63`): `.0` keeps the
    /// OCR text, `.1` takes the candidate (`None` when there is no
    /// candidate). Lanes are scoped to this correction and released after
    /// resolution; they are never durable observation identities.
    pub lanes: (u8, Option<u8>),
    /// The lane the divergence resolver landed, or `None` when the conflict
    /// stays open (or there was no candidate to decide against).
    pub landed: Option<u8>,
    /// `true` only when the divergence resolver lands the candidate's lane:
    /// it is strictly ahead of keeping the OCR text and its own belief
    /// leans for it (context similarity above ½). The graph layer's OWN
    /// verdict, independent of whether the lexical layer proposed anything.
    pub endorsed: bool,
    /// Frozen observations admitted after the current document's own lanes
    /// stayed open. Empty for O0, for a current decision, and when no exact
    /// reusable ambiguity matches. Every entry retains its unique observation
    /// receipt, generation and polarity. A native generation-qualified `slot`
    /// identifies the single synthesized counterfactual, if one landed; it is
    /// shared by the observations and is not an observation identifier.
    pub history: Vec<CorrectionReadBack>,
    /// The synthesized thought's complete resident register, read once from
    /// the native slot before release. Its W names that ephemeral thought;
    /// every other field is preserved without reconstruction. `None` when no
    /// historical counterfactual landed.
    pub history_edge: Option<CausalEdge64>,
}

/// One frozen correction observation. `observation_id` identifies the event;
/// `(role, original, candidate)` is the reusable relationship key. The full
/// `CausalEdge64` word is retained, except W, which is episode-local by contract.
#[derive(Clone, Debug, PartialEq)]
pub struct CorrectionObservation {
    /// Unique document/token receipt for the original observation event.
    pub observation_id: String,
    /// Frozen generation at which this observation was recorded.
    pub generation: u64,
    /// SPO role: one component of the reusable relationship key.
    pub role: Role,
    /// Normalized originally recognized surface.
    pub original: String,
    /// Normalized lexical candidate surface.
    pub candidate: String,
    /// Whether the historical decision chose the candidate rather than keep.
    pub endorsed: bool,
    /// Selected lane's complete register word, with W cleared for storage.
    pub belief: CausalEdge64,
}

/// Provenance for one historical observation that participated in a later
/// decision. `DRⁿ` observation offers are folded by polarity before any `DR²`
/// thought is branched, so observations never consume W slots or contribute
/// distinct-thought corroboration individually.
#[derive(Clone, Debug, PartialEq)]
pub struct CorrectionReadBack {
    /// Unique receipt of the admitted historical observation.
    pub observation_id: String,
    /// Generation of the admitted historical observation.
    pub generation: u64,
    /// The polarity offered by this observation, retained even when the
    /// synthesized counterfactual takes the opposite polarity.
    pub endorsed: bool,
    /// This observation's stored belief with W cleared. W is not a witness.
    pub belief: CausalEdge64,
    /// The native, generation-qualified synthesized thought that landed, or
    /// `None` when historical divergence stayed open and no thought was
    /// branched. The handle is provenance, not a live read capability after
    /// the correction releases its slots.
    pub slot: Option<Slot>,
}

/// A frozen, generation-gated exact-recall history. Recording and recovery are
/// deliberately separate: an observation is invisible until `advance` opens
/// the next generation, so a document cannot learn from its own new decision.
#[derive(Clone, Debug, Default)]
pub struct CorrectionHistory {
    generation: u64,
    observations: Vec<CorrectionObservation>,
}

impl CorrectionHistory {
    /// Open a history at `generation`; only earlier observations can be read.
    #[must_use]
    pub fn new(generation: u64) -> Self {
        Self {
            generation,
            observations: Vec::new(),
        }
    }

    /// Close the current generation and make its observations visible later.
    pub fn advance(&mut self) {
        self.generation = self.generation.saturating_add(1);
    }

    /// Record only a landed decision backed by the current document's own
    /// evidence. Returns false for an open/unbacked correction, a duplicate
    /// receipt, or any correction that consumed history. The last rule stops
    /// recalled evidence from being recorded again and reinforcing itself
    /// without a new admissible observation.
    pub fn record(
        &mut self,
        observation_id: impl Into<String>,
        correction: &ConsistencyCorrection,
    ) -> bool {
        let observation_id = observation_id.into();
        if !correction.history.is_empty()
            || correction.history_edge.is_some()
            || self
                .observations
                .iter()
                .any(|o| o.observation_id == observation_id)
        {
            return false;
        }
        let (Some(candidate), Some(landed)) = (&correction.lexical_candidate, correction.landed)
        else {
            return false;
        };
        let (endorsed, belief) = if correction.lanes.1 == Some(landed) {
            (true, correction.beliefs.1)
        } else if correction.lanes.0 == landed {
            (false, correction.beliefs.0)
        } else {
            return false;
        };
        let Some(mut belief) = belief else {
            return false;
        };
        belief.set_w_slot(0);
        self.observations.push(CorrectionObservation {
            observation_id,
            generation: self.generation,
            role: correction.role,
            original: GraphEngine::normalize(&correction.original),
            candidate: GraphEngine::normalize(candidate),
            endorsed,
            belief,
        });
        true
    }

    #[cfg(test)]
    fn admit(&mut self, observation: CorrectionObservation) {
        self.observations.push(observation);
    }

    fn matching(&self, role: Role, original: &str, candidate: &str) -> Vec<CorrectionObservation> {
        let original = GraphEngine::normalize(original);
        let candidate = GraphEngine::normalize(candidate);
        self.observations
            .iter()
            .filter(|o| {
                o.generation < self.generation
                    && o.role == role
                    && o.original == original
                    && o.candidate == candidate
            })
            .cloned()
            .collect()
    }

    /// Number of recorded observations, including not-yet-admitted ones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.observations.len()
    }

    /// Whether no observations have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.observations.is_empty()
    }
}

/// Failure loading a [`GraphEngine`]'s data assets.
#[derive(Debug)]
pub enum GraphEngineError {
    /// Loading the v1 COCA vocabulary failed.
    Reasoning(ReasoningError),
    /// Building the correction lexicon from the same vocab dir failed.
    Lexicon(String),
    /// Loading v2's lexical evidence (`word_forms.csv`) failed.
    Evidence(deepnsm_v2::lexical::EvidenceError),
    /// Loading the trained CAM-PQ 96 codebook failed.
    Codebook(CodebookError),
    /// Reading one of the asset files failed.
    Io(std::io::Error),
}

impl std::fmt::Display for GraphEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reasoning(e) => write!(f, "v1 vocabulary: {e}"),
            Self::Lexicon(e) => write!(f, "correction lexicon: {e}"),
            Self::Evidence(e) => write!(f, "lexical evidence: {e}"),
            Self::Codebook(e) => write!(f, "cam96 codebook: {e:?}"),
            Self::Io(e) => write!(f, "io: {e}"),
        }
    }
}

impl std::error::Error for GraphEngineError {}

/// v2's lexical layer for `vocab`, from the COCA tables in `vocab_dir`: every
/// `word_forms.csv` reading of each in-vocabulary surface, and the lemma
/// table's first-row tag per lemma, both folded by [`deepnsm_v2::coca`].
fn load_lexical(
    vocab_dir: &Path,
    vocab: &PaletteVocab,
) -> Result<(LexicalEvidence, HashMap<String, V2Pos>), GraphEngineError> {
    let read = |name: &str| std::fs::read_to_string(vocab_dir.join(name));
    let lemmas_csv = read("lemmas_5k.csv").map_err(GraphEngineError::Io)?;
    let forms_csv = read("word_forms.csv").map_err(GraphEngineError::Io)?;
    let mut lemma_tags = HashMap::new();
    for line in lemmas_csv.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if let (Some(lemma), Some(pos)) = (f.get(1), f.get(2)) {
            lemma_tags
                .entry(lemma.to_lowercase())
                .or_insert_with(|| fsm_pos_tag(pos));
        }
    }
    let (evidence, _report) = load_word_forms_csv(&lowercase_word_column(&forms_csv), vocab)
        .map_err(GraphEngineError::Evidence)?;
    Ok((evidence, lemma_tags))
}

/// Lowercase the `word` column of `word_forms.csv`, leaving the header and the
/// other fields as they are: `load_word_forms_csv` matches surfaces exactly,
/// and the tokenizer lowercases. Same rule as deepnsm-v2's `bible_wave`.
fn lowercase_word_column(forms_csv: &str) -> String {
    let mut out = String::with_capacity(forms_csv.len());
    for (i, line) in forms_csv.lines().enumerate() {
        match line.rsplit_once(',') {
            Some((head, word)) if i > 0 => {
                out.push_str(head);
                out.push(',');
                out.push_str(&word.to_lowercase());
            }
            _ => out.push_str(line),
        }
        out.push('\n');
    }
    out
}

/// Confidence threshold (0-100) below which a role-filler is a candidate for
/// consistency recovery, AND below which it is excluded from the "trusted
/// context" set used to judge OTHER roles in the same triple (`recover`
/// applies the identical comparison both ways — a role at or above this bar
/// is deemed simultaneously "doesn't need correction" and "good enough to
/// anchor a correction elsewhere").
///
/// **Measured, not a bare policy pin** (`examples/conf_cliff_probe.rs`, the
/// per-cell mean/min/max `DocWord::conf` on `corpus/quality/resgrid.pgm`'s
/// 16-cell resolution ladder, the same fixture `quality_resolution_grid.rs`
/// pins by CER). The confidence axis cliffs well before the CER axis does:
///
/// | cell | `mean_conf` | `min_conf` | CER |
/// |---|---|---|---|
/// | 0-12 (clean) | 99.45-99.54 | 99.32-99.47 | 0.000 |
/// | 13 (wobbling, still correct) | 98.11 | 93.09 | 0.000 |
/// | 14 (last legible rung) | 96.53 | 89.03 | 0.023 |
/// | 15 (confident garbage) | 90.04 | 80.01 | 0.814 |
///
/// The previous value (`70.0`) sat BELOW cell 15's mean (90.04) — the
/// pipeline's own "confident garbage" cell would have supplied trusted
/// context for correcting other roles. `95.0` sits strictly between cell
/// 12's floor (99.32, so genuinely clean text is never flagged) and cell
/// 15's mean (90.04, so confident-garbage-grade text reliably is).
///
/// **Scope, stated honestly:** this is ONE degradation axis (image
/// resolution/blur) on ONE fixture. It has not been checked against
/// illumination, faded-contrast, or skew degradation (this crate's siblings
/// have fixtures for those — `corpus/quality/{uneven,faded}_*.pgm` — but
/// `conf_cliff_probe.rs` has not been run against them). Re-measure before
/// defending this number outside the resolution axis.
pub const LOW_CONFIDENCE_THRESHOLD: f32 = 95.0;

/// A document's real path into lance-graph: v1's tagger (reused, not
/// reimplemented) feeding v2's real FSM and trained CAM-PQ 96 space.
pub struct GraphEngine {
    reasoner: SentenceReasoner,
    lexicon: Lexicon,
    policy: CorrectionPolicy,
    nsm: Nsm,
    /// v2's lexical layer over the same routing vocabulary: every COCA
    /// reading of every in-vocabulary surface (`word_forms.csv`).
    evidence: LexicalEvidence,
    /// The COCA lemma table (`lemmas_5k.csv`), first row per lemma, folded by
    /// [`deepnsm_v2::coca`] — consulted before the forms readings (F9).
    lemma_tags: HashMap<String, V2Pos>,
}

/// [`GraphEngine::tag_sentence`]'s result — its own struct purely for
/// readability (clippy's `type_complexity` on the equivalent 5-tuple);
/// every field is read at the one call site via destructuring.
struct TaggedSentence {
    readings: Vec<Reading>,
    conf_by_id: HashMap<WordId, (f32, u32)>,
    tokens_total: usize,
    tokens_in_vocab: usize,
    well_aligned: bool,
}

impl GraphEngine {
    /// The bar a lane's context similarity must clear before its value can
    /// land. It is not a separate knob: the divergence resolver lands a value
    /// only when its belief's expectation exceeds ½, and a belief's F is the
    /// similarity as a byte, so the bar is ½ by construction. Kept as a
    /// constant because the measurement that grounded it still holds. **A
    /// PROVISIONAL bar, not a tuned threshold**: measured on exactly 4 real
    /// word pairs from `corpus/pages/page_01.gt.txt` against the real
    /// KJV-trained codebook (`examples/graph_recovery_demo.rs`) — genuinely
    /// topically related noun pairs scored 0.61-0.69 ("dawn"/"morning",
    /// "garden"/"grass"); unrelated controls and noun-verb pairs scored
    /// 0.24-0.36. `0.5` sits between those two measured clusters, roughly
    /// centered. n=4 is not evidence of a general threshold — re-measure
    /// against a real corpus of confirmed OCR corrections before trusting
    /// this value in production, and note the SAME n=4 check found
    /// noun-verb similarity (the Predicate role) noticeably weaker than
    /// noun-noun (Subject/Object) — this bar may need to differ by role.
    pub const ABSOLUTE_ENDORSE_THRESHOLD: f32 = 0.5;

    /// Load the v1 COCA tagger (`vocab_dir`, the `deepnsm` `word_frequency/`
    /// directory) and v2's trained CAM-PQ 96 space (`bible_vocab_txt`,
    /// `cam96_codebook_bin`, `cam96_codes_bin` — the `v0.1.0-cam96-data`
    /// release assets; see `deepnsm-v2/data/README.md`).
    ///
    /// # Errors
    ///
    /// [`GraphEngineError`] if any asset can't be read or parsed.
    pub fn from_paths(
        vocab_dir: &Path,
        bible_vocab_txt: &Path,
        cam96_codebook_bin: &Path,
        cam96_codes_bin: &Path,
    ) -> Result<Self, GraphEngineError> {
        let reasoner =
            SentenceReasoner::from_vocab_dir(vocab_dir).map_err(GraphEngineError::Reasoning)?;
        let lexicon =
            Lexicon::from_deepnsm_vocab_dir(vocab_dir).map_err(GraphEngineError::Lexicon)?;

        let vocab_text = std::fs::read_to_string(bible_vocab_txt).map_err(GraphEngineError::Io)?;
        let mut vocab = PaletteVocab::new();
        vocab.from_frequency_ranked(vocab_text.lines());

        let codebook_bytes = std::fs::read(cam96_codebook_bin).map_err(GraphEngineError::Io)?;
        let space = load_cam96_space(&codebook_bytes).map_err(GraphEngineError::Codebook)?;
        let codes_bytes = std::fs::read(cam96_codes_bin).map_err(GraphEngineError::Io)?;
        let codes = load_cam96_codes(&codes_bytes).map_err(GraphEngineError::Codebook)?;

        let nsm = Nsm::with_codes(vocab, space, codes);

        let (evidence, lemma_tags) = load_lexical(vocab_dir, &nsm.vocab)?;

        Ok(Self {
            reasoner,
            lexicon,
            policy: CorrectionPolicy::default(),
            nsm,
            evidence,
            lemma_tags,
        })
    }

    /// The trained [`Nsm::word_similarity`] this engine's correction pass
    /// depends on — exposed so a caller (or a falsifier) can check what the
    /// semantic space actually says about two words directly, independent
    /// of any sentence context.
    #[must_use]
    pub fn word_similarity(&self, a: &str, b: &str) -> Option<f32> {
        self.nsm.word_similarity(a, b)
    }

    /// A lane's belief from a context similarity: F is the similarity as a
    /// byte (`sim · 255`, rounded; below 0 reads 0, above 1 reads 255), C the
    /// evidence count `n` as `n·255/(n+1)`. The one place the similarity's
    /// float becomes integers.
    #[must_use]
    fn similarity_belief(sim: f32, n: u32) -> CausalEdge64 {
        let mut e = CausalEdge64(0);
        // A float-to-int `as` saturates at 0 and 255 and maps NaN to 0.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        e.set_frequency_u8((sim * 255.0).round() as u8);
        e.set_confidence_u8(u8::try_from(n.saturating_mul(255) / (n + 1)).unwrap_or(u8::MAX));
        e
    }

    /// Whether the candidate's lane wins: the divergence resolver over two
    /// offers, "keep the OCR text" (`original`) and "take the candidate"
    /// (`candidate`), each with its lane's belief (`None`: no evidence).
    /// Called only when the lexical layer proposed a candidate.
    ///
    /// The candidate lands when it is strictly ahead and its own belief leans
    /// for it. That covers both cases the earlier two-route rule handled
    /// separately: a garbled original (no code, no belief) loses to any
    /// candidate whose similarity is above ½, and between two real words the
    /// stronger similarity wins, provided it is above ½ itself.
    #[cfg(test)]
    fn decide_endorse(original: Option<CausalEdge64>, candidate: Option<CausalEdge64>) -> bool {
        Self::decide_lane((1, original), (2, candidate)) == Some(2)
    }

    /// The divergence resolver over the two lanes of one correction, each
    /// `(lane, belief)`: the lane that lands, or `None` when the conflict
    /// stays open.
    #[must_use]
    fn decide_lane(
        keep: (u8, Option<CausalEdge64>),
        fix: (u8, Option<CausalEdge64>),
    ) -> Option<u8> {
        match decide([(false, keep.0, keep.1), (true, fix.0, fix.1)]) {
            Decision::Lands { by, .. } => by.first().copied(),
            Decision::Open => None,
        }
    }

    /// Fold `DRⁿ` observation offers by polarity before any `DR²` thought is
    /// branched. The polarity key is not a receipt or W address: repeated
    /// observations corroborate one offered value at most once in the native
    /// resolver. Their receipts remain knowledge-level provenance; they never
    /// become thought identities or thought-cardinality evidence.
    /// At most one W slot is allocated, regardless of observation count.
    fn synthesize_history(
        pool: &mut SlotPool,
        next_thought: &mut u32,
        observations: &[CorrectionObservation],
    ) -> (Option<Slot>, Option<bool>, Vec<CorrectionReadBack>) {
        let decision = decide(observations.iter().map(|observation| {
            (
                observation.endorsed,
                observation.endorsed, // Polarity fold key, not a receipt or W lane.
                Some(observation.belief),
            )
        }));
        let mut landed_polarity = None;
        let slot = match decision {
            Decision::Lands { value, .. } => {
                landed_polarity = Some(value);
                let best = observations
                    .iter()
                    .filter(|observation| observation.endorsed == value)
                    .map(|observation| observation.belief)
                    .max_by_key(|belief| (certification_rank(*belief), expectation_key(*belief)))
                    .expect("a landed historical value has at least one belief");
                let (slot, pressure) = pool
                    .branch(*next_thought, None)
                    .expect("branching synthesized history from main cannot be stale");
                *next_thought += 1;
                assert!(pressure.is_none(), "a correction releases its slots");
                pool.set_edge(slot, best)
                    .expect("a newly branched synthesized thought is live");
                Some(slot)
            }
            Decision::Open => None,
        };
        let history = observations
            .iter()
            .map(|observation| CorrectionReadBack {
                observation_id: observation.observation_id.clone(),
                generation: observation.generation,
                endorsed: observation.endorsed,
                belief: observation.belief,
                slot,
            })
            .collect();
        (slot, landed_polarity, history)
    }

    /// The plain Levenshtein/frequency correction [`Self::recover`] uses as
    /// its lexical candidate, exposed for the same reason as
    /// [`Self::word_similarity`] — a caller checking what one component of
    /// the pipeline says, independent of the rest.
    #[must_use]
    pub fn suggest_correction(&self, word: &str) -> Option<(String, usize)> {
        suggest(word, &self.lexicon, &self.policy)
    }

    /// Map v1's context-free COCA tag onto v2's FSM tag. Not a lossless
    /// mapping — v1's `is_negated` flag has no v2 counterpart and is
    /// dropped here, a genuine (small) capability loss, documented rather
    /// than hidden. `that`/`which`/`who`/`whom`/`whose` are promoted to
    /// [`V2Pos::Rel`] regardless of their v1 tag (Pronoun or Conjunction —
    /// v1's tag set does not distinguish a relativizer from either), since
    /// v2's relative-clause machinery is exactly what those words feed.
    #[cfg(test)]
    fn map_pos(pos: V1Pos, surface: &str) -> V2Pos {
        if matches!(surface, "that" | "which" | "who" | "whom" | "whose") {
            return V2Pos::Rel;
        }
        match pos {
            V1Pos::Article => V2Pos::Det,
            V1Pos::Adjective => V2Pos::Adj,
            V1Pos::Verb => V2Pos::Verb,
            V1Pos::Noun | V1Pos::Pronoun => V2Pos::Noun,
            V1Pos::Adverb
            | V1Pos::Preposition
            | V1Pos::Conjunction
            | V1Pos::Modal
            | V1Pos::Interjection
            | V1Pos::Particle
            | V1Pos::Negation
            | V1Pos::Existential => V2Pos::Other,
        }
    }

    /// The v1 → v2 seam: each v1 token whose surface is in v2's routing
    /// vocabulary becomes one v2 [`Tagged`], tagged by [`Self::map_pos`].
    /// Tokens outside the vocabulary are dropped here (the FSM never sees
    /// them); the returned index is the token's position in `tokens`, so a
    /// caller can line it up with per-token data such as OCR confidence.
    ///
    /// Pure and asset-free, so the seam can be tested without the cam96
    /// release data.
    #[cfg(test)]
    fn seam_tags(vocab: &PaletteVocab, tokens: &[V1Token]) -> Vec<(usize, Tagged)> {
        tokens
            .iter()
            .enumerate()
            .filter_map(|(i, tok)| {
                let id = vocab.id(&tok.surface)?;
                Some((i, Tagged::new(id, Self::map_pos(tok.pos, &tok.surface))))
            })
            .collect()
    }

    /// The v2 lexical seam: each v1 token whose surface is in v2's routing
    /// vocabulary becomes one v2 [`Reading`] carrying EVERY reading v2's
    /// lexical layer admits. v1 contributes only the surface split; its tags
    /// are not read.
    ///
    /// Readings, in order: a relativizer surface (`that`, `which`, `who`,
    /// `whom`, `whose`) is [`V2Pos::Rel`]; else the lemma table's tag (F9);
    /// else every [`LexicalEvidence`] reading, folded by [`deepnsm_v2::coca`];
    /// else [`PosSet::EMPTY`] (unknown — never a guessed reading).
    fn seam_readings(
        vocab: &PaletteVocab,
        evidence: &LexicalEvidence,
        lemma_tags: &HashMap<String, V2Pos>,
        tokens: &[V1Token],
    ) -> Vec<(usize, Reading)> {
        tokens
            .iter()
            .enumerate()
            .filter_map(|(i, tok)| {
                let id = vocab.id(&tok.surface)?;
                let s = tok.surface.as_str();
                let pos = if matches!(s, "that" | "which" | "who" | "whom" | "whose") {
                    PosSet::single(V2Pos::Rel)
                } else if let Some(&p) = lemma_tags.get(s) {
                    PosSet::single(p)
                } else {
                    reading_set(evidence, id).unwrap_or(PosSet::EMPTY)
                };
                Some((i, Reading::new(id, pos)))
            })
            .collect()
    }

    /// Strip leading/trailing non-alphanumeric characters and lowercase —
    /// the normalization used to align a v1 token's `surface` against a
    /// flattened `DocWord.text`.
    fn normalize(s: &str) -> String {
        s.trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase()
    }

    /// Flatten the `DocWord`s of `sentence`'s contributing lines, in order.
    fn flatten_words<'a>(page: &'a DocPage, sentence: &AssembledSentence) -> Vec<&'a str> {
        let mut out = Vec::new();
        for &li in &sentence.line_indices {
            let Some(line) = page.lines.get(li) else {
                continue;
            };
            for w in &line.words {
                out.push(w.text.as_str());
            }
        }
        out
    }

    fn flatten_confs(page: &DocPage, sentence: &AssembledSentence) -> Vec<f32> {
        let mut out = Vec::new();
        for &li in &sentence.line_indices {
            let Some(line) = page.lines.get(li) else {
                continue;
            };
            for w in &line.words {
                out.push(w.conf);
            }
        }
        out
    }

    /// Tag one sentence and build the `Tagged` stream v2's FSM consumes,
    /// plus a `WordId -> mean confidence` table for the roles it can
    /// resolve. Returns a [`TaggedSentence`].
    fn tag_sentence(&self, page: &DocPage, sentence: &AssembledSentence) -> TaggedSentence {
        let tokens = self.reasoner.vocab().tokenize(&sentence.text);
        let flat_words = Self::flatten_words(page, sentence);
        let flat_confs = Self::flatten_confs(page, sentence);

        let well_aligned = tokens.len() == flat_words.len()
            && tokens
                .iter()
                .zip(flat_words.iter())
                .all(|(t, w)| Self::normalize(&t.surface) == Self::normalize(w));

        let seam = Self::seam_readings(&self.nsm.vocab, &self.evidence, &self.lemma_tags, &tokens);
        let mut readings = Vec::with_capacity(seam.len() + 1);
        let mut conf_by_id: HashMap<WordId, (f32, u32)> = HashMap::new();
        let tokens_in_vocab = seam.len();

        for (i, t) in seam {
            let conf = if well_aligned {
                flat_confs[i]
            } else {
                sentence.mean_conf
            };
            let entry = conf_by_id.entry(t.id).or_insert((0.0, 0));
            entry.0 += conf;
            entry.1 += 1;
            readings.push(t);
        }
        readings.push(Reading::stop());

        TaggedSentence {
            readings,
            conf_by_id,
            tokens_total: tokens.len(),
            tokens_in_vocab,
            well_aligned,
        }
    }

    /// Real per-sentence SPO extraction over deepnsm-v2's FSM. Never drops a
    /// sentence, mirroring `SentenceReasoner::analyze`.
    #[must_use]
    pub fn analyze(&self, page: &DocPage) -> Vec<GraphSentence> {
        assemble_sentences(page)
            .into_iter()
            .map(|sentence| {
                let TaggedSentence {
                    readings,
                    conf_by_id,
                    tokens_total,
                    tokens_in_vocab,
                    well_aligned,
                } = self.tag_sentence(page, &sentence);
                let parse = parse_readings(&readings);
                let alternative_triples = parse.alternative.len();
                let spos = parse.certain;

                let conf_of = |id: WordId| -> f32 {
                    conf_by_id
                        .get(&id)
                        .map_or(sentence.mean_conf, |(sum, n)| sum / (*n as f32))
                };

                let triples: Vec<GraphTriple> = spos
                    .into_iter()
                    .map(|spo| {
                        let subject = self.nsm.vocab.word(spo.subject).unwrap_or("").to_string();
                        let predicate =
                            self.nsm.vocab.word(spo.predicate).unwrap_or("").to_string();
                        let has_object = spo.object != 0 || subject.is_empty();
                        // Spo's intransitive sentinel is checked the same way
                        // v1's SpoTriple::has_object reads: an object id of 0
                        // (the vocab's own rank-0 slot, the highest-frequency
                        // word) would be a false negative for a genuinely
                        // transitive triple whose object IS that word — a
                        // known, narrow edge this module inherits rather than
                        // resolves (v2's `Spo` has no dedicated intransitive
                        // sentinel distinct from a real WordId 0).
                        let object = has_object
                            .then(|| self.nsm.vocab.word(spo.object).unwrap_or("").to_string());
                        let subject_conf = conf_of(spo.subject);
                        let predicate_conf = conf_of(spo.predicate);
                        let object_conf = object.as_ref().map(|_| conf_of(spo.object));

                        let mut role_confs = vec![subject_conf, predicate_conf];
                        if let Some(c) = object_conf {
                            role_confs.push(c);
                        }
                        let edge = triple_edge(
                            triple_truth_u8(&role_confs, tokens_in_vocab, tokens_total),
                            object.is_some(),
                        );

                        GraphTriple {
                            line_indices: sentence.line_indices.clone(),
                            bbox: sentence.bbox,
                            subject,
                            predicate,
                            object,
                            subject_conf,
                            predicate_conf,
                            object_conf,
                            edge,
                        }
                    })
                    .collect();

                GraphSentence {
                    sentence,
                    triples,
                    alternative_triples,
                    tokens_total,
                    tokens_in_vocab,
                    well_aligned,
                }
            })
            .collect()
    }

    /// [`Self::analyze`] plus grammar-consistency correction for every
    /// role-filler below `low_conf_threshold`. Returns the sentence-level
    /// results unchanged (corrections are reported ALONGSIDE, never applied
    /// in place) plus the flat correction list, endorsed and declined alike.
    #[must_use]
    pub fn recover(
        &self,
        page: &DocPage,
        low_conf_threshold: f32,
    ) -> (Vec<GraphSentence>, Vec<ConsistencyCorrection>) {
        self.recover_with_history(page, low_conf_threshold, &CorrectionHistory::default())
    }

    /// O1: exact frozen-history recall is a fallback, not a numerically louder
    /// competitor to the current document's differently calibrated evidence.
    /// It runs only when the existing keep/fix resolver leaves the conflict open.
    /// # Panics
    ///
    /// Panics only if the native slot pool violates its branch/free contract:
    /// each correction releases every slot before the next one begins.
    #[must_use]
    pub fn recover_with_history(
        &self,
        page: &DocPage,
        low_conf_threshold: f32,
        history: &CorrectionHistory,
    ) -> (Vec<GraphSentence>, Vec<ConsistencyCorrection>) {
        self.recover_with_history_impl(page, low_conf_threshold, history, false)
    }

    /// Exercise O1's fallback with the current conflict explicitly held open.
    /// Production always computes that conflict normally through `recover_with_history`.
    #[cfg(test)]
    fn recover_with_history_forced_open(
        &self,
        page: &DocPage,
        low_conf_threshold: f32,
        history: &CorrectionHistory,
    ) -> (Vec<GraphSentence>, Vec<ConsistencyCorrection>) {
        self.recover_with_history_impl(page, low_conf_threshold, history, true)
    }

    #[allow(clippy::too_many_lines)]
    fn recover_with_history_impl(
        &self,
        page: &DocPage,
        low_conf_threshold: f32,
        history: &CorrectionHistory,
        force_current_open: bool,
    ) -> (Vec<GraphSentence>, Vec<ConsistencyCorrection>) {
        let sentences = self.analyze(page);
        let mut corrections = Vec::new();
        // At most three thoughts are live for one correction: current keep,
        // current fix, and one synthesized historical counterfactual. Every
        // slot is released immediately after the correction is reported.
        let mut pool = SlotPool::new(Eviction::Fifo);
        let mut next_thought = 0u32;

        for gs in &sentences {
            for triple in &gs.triples {
                let roles = triple.roles();
                for &(role, text, conf) in &roles {
                    if conf >= low_conf_threshold {
                        continue;
                    }
                    let context: Vec<&str> = roles
                        .iter()
                        .filter(|(r, _, c)| *r != role && *c >= low_conf_threshold)
                        .map(|(_, t, _)| *t)
                        .collect();

                    let lexical_candidate =
                        suggest(text, &self.lexicon, &self.policy).map(|(c, _dist)| c);

                    let sim_against = |word: &str| -> Option<(f32, u32)> {
                        if context.is_empty() {
                            return None;
                        }
                        let mut total = 0.0f32;
                        let mut n = 0u32;
                        for ctx in &context {
                            if let Some(s) = self.nsm.word_similarity(word, ctx) {
                                total += s;
                                n += 1;
                            }
                        }
                        (n > 0).then_some((total / n as f32, n))
                    };

                    let original_sim = sim_against(text);
                    let candidate_sim = lexical_candidate.as_deref().and_then(sim_against);

                    // Two native counterfactuals: keep the OCR text, or take
                    // the candidate. Their W values name thoughts, never the
                    // observations that may later support a third thought.
                    let mut lane =
                        |sim: Option<(f32, u32)>| -> Option<(Slot, Option<CausalEdge64>)> {
                            let (slot, pressure) = pool.branch(next_thought, None).ok()?;
                            assert!(pressure.is_none(), "a correction releases its slots");
                            next_thought += 1;
                            let belief = sim.and_then(|(s, n)| {
                                pool.set_edge(slot, Self::similarity_belief(s, n)).ok()?;
                                pool.edge(slot).ok()
                            });
                            Some((slot, belief))
                        };
                    let Some((keep_slot, keep)) = lane(original_sim) else {
                        continue;
                    };
                    let fix_lane = lexical_candidate.as_ref().and_then(|_| lane(candidate_sim));
                    let fix = fix_lane.and_then(|(_, belief)| belief);
                    let fix_slot = fix_lane.map(|(slot, _)| slot);

                    let mut landed = if force_current_open {
                        None
                    } else {
                        fix_slot.and_then(|slot| {
                            Self::decide_lane((keep_slot.index, keep), (slot.index, fix))
                        })
                    };
                    let mut historical_slot = None;
                    let mut historical_polarity = None;
                    let mut read_back = Vec::new();
                    if landed.is_none() {
                        if let Some(candidate) = lexical_candidate.as_deref() {
                            let observations = history.matching(role, text, candidate);
                            (historical_slot, historical_polarity, read_back) =
                                Self::synthesize_history(
                                    &mut pool,
                                    &mut next_thought,
                                    &observations,
                                );
                            landed = historical_slot.map(|slot| slot.index);
                        }
                    }
                    let mut endorsed = fix_slot.is_some_and(|slot| landed == Some(slot.index));
                    if let Some(polarity) = historical_polarity {
                        endorsed = polarity;
                        debug_assert!(
                            read_back
                                .iter()
                                .all(|observation| observation.slot == historical_slot)
                        );
                    }
                    let history_edge = historical_slot.map(|slot| {
                        pool.edge(slot)
                            .expect("synthesized history remains live until reported")
                    });

                    corrections.push(ConsistencyCorrection {
                        line_indices: triple.line_indices.clone(),
                        bbox: triple.bbox,
                        role,
                        original: text.to_string(),
                        original_conf: conf,
                        lexical_candidate,
                        context_similarity_original: original_sim.map(|(s, _)| s),
                        context_similarity_candidate: candidate_sim.map(|(s, _)| s),
                        beliefs: (keep, fix),
                        lanes: (keep_slot.index, fix_slot.map(|slot| slot.index)),
                        landed,
                        endorsed,
                        history: read_back,
                        history_edge,
                    });
                    for slot in std::iter::once(keep_slot)
                        .chain(fix_slot)
                        .chain(historical_slot)
                    {
                        pool.free(slot)
                            .expect("correction slots remain live until reported");
                    }
                    assert_eq!(
                        pool.live(),
                        0,
                        "one correction cannot consume the thought horizon"
                    );
                }
            }
        }

        (sentences, corrections)
    }
}

/// The branch overlay's records for one page, and how many corrections no
/// area contained.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchOverlay {
    /// One record per correction that had a candidate, in the order
    /// [`GraphEngine::recover`] reported them (the page's reading order).
    pub records: Vec<AreaBranches>,
    /// Corrections with a candidate whose sentence centre falls in no
    /// top-level region of the page. They are counted, not dropped silently:
    /// a reading the overlay cannot place is still a reading in doubt.
    pub unplaced: usize,
}

/// Produce the a2ui branch overlay's records from one page's corrections.
///
/// `page` is the same page as `ogar_doc_ir`'s `DocIr` carries it, quantized
/// from the same pixel geometry the corrections' boxes are in. Each
/// correction that had a lexical candidate is one conflict with two offers,
/// "keep the OCR text" and "take the candidate", in the lanes
/// [`GraphEngine::recover`] branched them in. The outcome is the lane the
/// divergence resolver landed, or open; the overlay shows it and never
/// re-ranks. A correction without a candidate was never a conflict and is
/// skipped.
///
/// The area is the top-level region containing the sentence box's centre,
/// placed on the rails with `ogar_from_docv1::quantize_px` exactly as the
/// regions were; where regions nest, the smallest wins, as in the page skin's
/// hit test.
#[must_use]
pub fn branch_overlay(
    corrections: &[ConsistencyCorrection],
    page: &ogar_doc_ir::DocPage,
) -> BranchOverlay {
    let areas = addresses(page);
    let mut overlay = BranchOverlay {
        records: Vec::new(),
        unplaced: 0,
    };
    for c in corrections {
        let (Some(candidate), Some(fix_lane)) = (c.lexical_candidate.as_ref(), c.lanes.1) else {
            continue;
        };
        let (left, top, right, bottom) = c.bbox;
        let x = quantize_px(left + (right - left) / 2, page.width);
        let y = quantize_px(top + (bottom - top) / 2, page.height);
        let area = areas
            .iter()
            .filter(|(_, reg)| {
                let bb = &reg.bbox;
                (bb.tl.x..=bb.br.x).contains(&x) && (bb.tl.y..=bb.br.y).contains(&y)
            })
            .min_by_key(|(_, reg)| {
                let bb = &reg.bbox;
                (u32::from(bb.br.x - bb.tl.x) + 1) * (u32::from(bb.br.y - bb.tl.y) + 1)
            });
        let Some((addr, _)) = area else {
            overlay.unplaced += 1;
            continue;
        };
        let offer = |lane: u8, label: &str, belief: Option<CausalEdge64>| BranchOffer {
            lane,
            label: label.to_string(),
            frequency: belief.map_or(0, CausalEdge64::frequency_u8),
            confidence: belief.map_or(0, CausalEdge64::confidence_u8),
        };
        let mut offers = vec![
            offer(c.lanes.0, &c.original, c.beliefs.0),
            offer(fix_lane, candidate, c.beliefs.1),
        ];
        if let (Some(slot), Some(belief)) = (
            c.history.iter().find_map(|observation| observation.slot),
            c.history_edge,
        ) {
            debug_assert_eq!(belief.w_slot(), slot.index);
            offers.push(offer(
                slot.index,
                if c.endorsed { candidate } else { &c.original },
                Some(belief),
            ));
        }
        overlay.records.push(AreaBranches {
            addr: *addr,
            offers,
            outcome: c
                .landed
                .map_or(BranchOutcome::Open, |lane| BranchOutcome::Landed { lane }),
        });
    }
    overlay
}

/// Maps role-filler OCR confidences to the `(frequency, confidence)` bytes
/// of a [`CausalEdge64`] — the belief about one SPO triple's reliability.
/// The same construction as `tesseract_ogar::reasoning::sentence_truth_u8`,
/// at TRIPLE (not sentence) granularity, in integers only:
///
/// - `frequency` — the mean of the mean role confidence (`pct * 255 / 100`)
///   and the sentence's OWN vocabulary coverage
///   (`tokens_in_vocab * 255 / tokens_total`).
/// - `confidence` — `w * 255 / (w + 1)` with `w = tokens_in_vocab`, not the
///   raw token count: an OOV token is structurally invisible to the FSM and
///   contributes no evidence toward any triple it might have anchored.
///
/// Each role confidence arrives as the OCR surface's percent and is
/// truncated to a whole percent once, here (NaN and negatives read as 0).
#[must_use]
pub fn triple_truth_u8(
    role_confs: &[f32],
    tokens_in_vocab: usize,
    tokens_total: usize,
) -> (u8, u8) {
    // A float-to-int `as` saturates and maps NaN to 0.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pcts = role_confs.iter().map(|&c| (c as u32).min(100));
    let n = u32::try_from(role_confs.len()).unwrap_or(u32::MAX);
    let mean_pct = pcts.sum::<u32>().checked_div(n).unwrap_or(0);
    let ocr = mean_pct * 255 / 100;
    // No tokens: no coverage. in_vocab <= total keeps the quotient <= 255.
    let cov = (tokens_in_vocab.min(tokens_total) * 255)
        .checked_div(tokens_total)
        .map_or(0, |q| u32::try_from(q).unwrap_or(255));
    let f = u8::try_from(u32::midpoint(ocr, cov)).unwrap_or(u8::MAX);
    let c = u8::try_from(tokens_in_vocab.saturating_mul(255) / (tokens_in_vocab + 1))
        .unwrap_or(u8::MAX);
    (f, c)
}

/// A triple's edge: F/C and the Pearl mask of an observation, `SO`
/// (association) when transitive, `S` when intransitive. W stays main (0).
fn triple_edge((f, c): (u8, u8), transitive: bool) -> CausalEdge64 {
    let mut e = CausalEdge64(0);
    e.set_frequency_u8(f);
    e.set_confidence_u8(c);
    e.set_causal_mask(if transitive {
        CausalMask::SO
    } else {
        CausalMask::S
    });
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triple_truth_u8_is_defined_at_the_edges() {
        assert_eq!(triple_truth_u8(&[], 0, 0), (0, 0), "no roles, no tokens");
        assert_eq!(
            triple_truth_u8(&[f32::NAN, -3.0], 0, 2).0,
            0,
            "NaN/negative read as 0"
        );
        assert_eq!(
            triple_truth_u8(&[400.0], 9, 3).0,
            255,
            "conf and coverage clamp"
        );
    }

    #[test]
    fn triple_truth_u8_blends_conf_and_coverage() {
        // Full role confidence and full coverage; 4 in-vocab tokens -> 4*255/5.
        assert_eq!(triple_truth_u8(&[100.0, 100.0], 4, 4), (255, 204));
        // Roles 90 and 70 -> mean 80 % (204); coverage 1/2 (127) -> 165.
        assert_eq!(triple_truth_u8(&[90.0, 70.0], 1, 2).0, 165);
        // Confidence counts in-vocab tokens, not all tokens.
        assert_eq!(triple_truth_u8(&[100.0], 1, 9).1, 127);
    }

    #[test]
    fn a_triple_is_an_observation_in_main() {
        let e = triple_edge((200, 100), true);
        assert_eq!((e.frequency_u8(), e.confidence_u8()), (200, 100));
        assert_eq!((e.w_slot(), e.causal_mask()), (0, CausalMask::SO));
        assert_eq!(triple_edge((0, 0), false).causal_mask(), CausalMask::S);
        assert_eq!(e.epistemic_raw5(), 0, "OCR plus a parse certifies nothing");
    }

    // ── LOW_CONFIDENCE_THRESHOLD: measured against the real resgrid.pgm
    // resolution ladder (`examples/conf_cliff_probe.rs`), not asserted.
    // Disable-verified: reverting to the old pin (70.0) makes
    // `confident_garbage_grade_confidence_is_flagged_not_trusted_as_context`
    // fail (90.04 >= 70.0, so cell 15's mean would NOT have been flagged —
    // exactly the defect this constant was raised to close).

    #[test]
    fn clean_grade_confidence_is_never_flagged() {
        // Cell 12's floor (every word across the clean 0-12 range sits at
        // or above this) must never be treated as needing correction.
        let cell_12_floor_min_conf: f32 = 99.32;
        assert!(
            cell_12_floor_min_conf >= LOW_CONFIDENCE_THRESHOLD,
            "a perfectly-recognized cell's worst word must not be flagged"
        );
    }

    #[test]
    fn confident_garbage_grade_confidence_is_flagged_not_trusted_as_context() {
        // Cell 15's mean (CER 0.814 — "decodes to confident garbage" per
        // quality_resolution_grid.rs's own doc). Must fall below the bar so
        // `recover()` neither skips correcting it NOR uses it as trusted
        // context for another role in the same triple.
        let cell_15_mean_conf: f32 = 90.04;
        assert!(
            cell_15_mean_conf < LOW_CONFIDENCE_THRESHOLD,
            "confident-garbage-grade confidence must be flagged; the old \
             70.0 pin let 90.04 through as trusted context"
        );
        // The regression this constant closes, stated directly: the OLD
        // value would have compared as "clean enough".
        let old_threshold: f32 = 70.0;
        assert!(
            cell_15_mean_conf >= old_threshold,
            "if this fails, the OLD value already caught the case — the \
             fixture numbers changed and this test needs re-deriving, not \
             the threshold"
        );
    }

    #[test]
    fn map_pos_promotes_relativizers_regardless_of_v1_tag() {
        assert_eq!(GraphEngine::map_pos(V1Pos::Pronoun, "that"), V2Pos::Rel);
        assert_eq!(
            GraphEngine::map_pos(V1Pos::Conjunction, "which"),
            V2Pos::Rel
        );
        assert_eq!(GraphEngine::map_pos(V1Pos::Pronoun, "he"), V2Pos::Noun);
    }

    // ── decide_endorse: the divergence resolver over two lanes ──
    //
    // "Keep the OCR text" and "take the candidate" are two thought-git lanes;
    // `lance_graph_thought_git::resolve::decide` lands the one strictly ahead
    // whose belief leans for it (similarity above ½).

    #[allow(clippy::unnecessary_wraps)] // reads as the `Option` belief `decide_endorse` takes
    fn b(sim: f32) -> Option<CausalEdge64> {
        Some(GraphEngine::similarity_belief(sim, 2))
    }

    #[test]
    fn similarity_becomes_integer_bytes_once() {
        let e = GraphEngine::similarity_belief(0.688, 3);
        assert_eq!((e.frequency_u8(), e.confidence_u8()), (175, 191));
        assert_eq!(GraphEngine::similarity_belief(-0.4, 1).frequency_u8(), 0);
        assert_eq!(
            GraphEngine::similarity_belief(f32::NAN, 1).frequency_u8(),
            0
        );
        assert_eq!(GraphEngine::similarity_belief(2.0, 1).frequency_u8(), 255);
    }

    #[test]
    fn the_stronger_real_word_wins_when_both_lean_for_it() {
        assert!(GraphEngine::decide_endorse(b(0.55), b(0.70)));
        assert!(!GraphEngine::decide_endorse(b(0.70), b(0.55)));
    }

    #[test]
    fn a_candidate_that_does_not_fit_its_context_stays_unendorsed() {
        // Ahead of the original, but its own fit is below ½: the resolver
        // leaves the conflict open rather than correcting into a poor fit.
        // (The earlier rule endorsed this on a 0.02 margin alone.)
        assert!(!GraphEngine::decide_endorse(b(0.30), b(0.33)));
    }

    #[test]
    fn endorses_a_garbled_original_on_the_candidates_own_fit() {
        // "grasz" (no code, no belief) -> "grass" (sim 0.688 to "garden",
        // measured on the real codebook): the candidate's lane lands.
        assert!(GraphEngine::decide_endorse(None, b(0.688)));
    }

    #[test]
    fn declines_a_garbled_original_below_the_half_bar() {
        assert!(!GraphEngine::decide_endorse(
            None,
            b(GraphEngine::ABSOLUTE_ENDORSE_THRESHOLD - 0.05)
        ));
        assert!(GraphEngine::decide_endorse(
            None,
            b(GraphEngine::ABSOLUTE_ENDORSE_THRESHOLD + 0.05)
        ));
    }

    #[test]
    fn declines_when_neither_side_has_a_code() {
        assert!(!GraphEngine::decide_endorse(None, None));
        // The original has a code, the candidate none: keeping the text wins.
        assert!(!GraphEngine::decide_endorse(b(0.9), None));
    }

    /// The committed v1 COCA vocabulary in the sibling lance-graph checkout.
    /// The seam test needs no other asset, so a missing directory is a
    /// broken checkout and fails loudly rather than skipping.
    fn v1_vocab_dir() -> std::path::PathBuf {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../lance-graph/crates/deepnsm/word_frequency");
        assert!(
            dir.join("word_rank_lookup.csv").exists(),
            "v1 vocabulary missing at {} — the lance-graph sibling checkout is required",
            dir.display()
        );
        dir
    }

    /// One fixed sentence through the current v1 → v2 seam: v1 tokenizer and
    /// tags, [`GraphEngine::map_pos`], a v2 routing vocabulary built from the
    /// fixture's own surfaces, then v2's [`parse_to_spo`]. Rendered as
    /// `surface:Pos …` plus the triples as words, so a pin reads as text.
    fn seam_snapshot(reasoner: &SentenceReasoner, text: &str) -> String {
        let tokens = reasoner.vocab().tokenize(text);
        let mut vocab = PaletteVocab::new();
        vocab.from_frequency_ranked(tokens.iter().map(|t| t.surface.as_str()));
        let seam = GraphEngine::seam_tags(&vocab, &tokens);
        let mut tagged: Vec<Tagged> = seam.iter().map(|(_, t)| *t).collect();
        tagged.push(Tagged::new(0, V2Pos::Stop));
        let word = |id: WordId| vocab.word(id).unwrap_or("?");
        let tags: Vec<String> = seam
            .iter()
            .map(|(_, t)| format!("{}:{:?}", word(t.id), t.pos))
            .collect();
        let triples: Vec<String> = parse_to_spo(&tagged)
            .into_iter()
            .map(|s| {
                format!(
                    "({},{},{})",
                    word(s.subject),
                    word(s.predicate),
                    word(s.object)
                )
            })
            .collect();
        format!("{} | {}", tags.join(" "), triples.join(" "))
    }

    /// W0 seam pin: the CURRENT v1-tag → `map_pos` → v2 FSM behaviour on fixed
    /// input, recorded before the multi-reading decoder lands. It must go red
    /// if the v1 tagger, `map_pos` or the v2 FSM changes what this path emits.
    ///
    /// Recorded facts, not endorsements:
    /// - COCA `d` (determiner) never leaves `map_pos` as `Det`: `some` arrives
    ///   from v1 as `Modal`, `this` and `all` as `Adverb` (an earlier COCA row
    ///   wins), and all three leave as `Other`.
    /// - Relativizers become `Rel` by surface; pronouns become `Noun`.
    /// - v1's context-free tagger reads `slept` as a noun, so the relative
    ///   clause yields the wrong triple `(slept,woke,man)`.
    /// - `record` arrives as one tag (`Verb`) wherever it stands, so "that
    ///   record" closes no triple.
    #[test]
    fn v1_to_v2_seam_is_pinned_on_fixed_input() {
        let reasoner = SentenceReasoner::from_vocab_dir(&v1_vocab_dir()).expect("load v1 vocab");
        let cases: [(&str, &str); 4] = [
            (
                "This dog saw all the men.",
                "this:Other dog:Noun saw:Verb all:Other the:Det men:Noun | (dog,saw,men)",
            ),
            (
                "The man who slept woke the child.",
                "the:Det man:Noun who:Rel slept:Noun woke:Verb the:Det child:Noun | (slept,woke,man)",
            ),
            (
                "They record the deeds.",
                "they:Noun record:Verb the:Det deeds:Noun | (they,record,deeds)",
            ),
            (
                "Some people found that record.",
                "some:Other people:Noun found:Verb that:Rel record:Verb | ",
            ),
        ];
        let got: Vec<String> = cases
            .iter()
            .map(|(text, _)| seam_snapshot(&reasoner, text))
            .collect();
        let want: Vec<&str> = cases.iter().map(|(_, w)| *w).collect();
        assert_eq!(got, want, "the v1 → v2 seam drifted");
    }

    /// A token outside the v2 vocabulary is dropped, and the tokens after it
    /// keep their ORIGINAL v1 positions: `tag_sentence` indexes per-word OCR
    /// confidence by these positions.
    #[test]
    fn seam_tags_skips_oov_and_keeps_original_positions() {
        let reasoner = SentenceReasoner::from_vocab_dir(&v1_vocab_dir()).expect("load v1 vocab");
        let tokens = reasoner.vocab().tokenize("The dog saw the men.");
        assert_eq!(tokens.len(), 5, "fixture tokenization changed");
        let mut vocab = PaletteVocab::new();
        // `saw` (position 2) is left out of the v2 vocabulary.
        vocab.from_frequency_ranked(["the", "dog", "men"]);
        let seam = GraphEngine::seam_tags(&vocab, &tokens);
        let got: Vec<(usize, &str)> = seam
            .iter()
            .map(|(i, t)| (*i, vocab.word(t.id).unwrap_or("?")))
            .collect();
        assert_eq!(got, [(0, "the"), (1, "dog"), (3, "the"), (4, "men")]);
    }

    /// The same guarantee on the production path: [`GraphEngine::seam_readings`]
    /// drops a token outside the v2 vocabulary and keeps the original v1
    /// positions of the tokens after it.
    #[test]
    fn seam_readings_skips_oov_and_keeps_original_positions() {
        let reasoner = SentenceReasoner::from_vocab_dir(&v1_vocab_dir()).expect("load v1 vocab");
        let tokens = reasoner.vocab().tokenize("The dog saw the men.");
        assert_eq!(tokens.len(), 5, "fixture tokenization changed");
        let mut vocab = PaletteVocab::new();
        vocab.from_frequency_ranked(["the", "dog", "men"]);
        let (evidence, lemma_tags) = load_lexical(&v1_vocab_dir(), &vocab).expect("lexical layer");
        let seam = GraphEngine::seam_readings(&vocab, &evidence, &lemma_tags, &tokens);
        let got: Vec<(usize, &str)> = seam
            .iter()
            .map(|(i, r)| (*i, vocab.word(r.id).unwrap_or("?")))
            .collect();
        assert_eq!(got, [(0, "the"), (1, "dog"), (3, "the"), (4, "men")]);
    }

    /// `PosSet` as `Noun|Verb`, in the FSM's tag order.
    fn set_name(set: PosSet) -> String {
        if set.is_empty() {
            return "unknown".into();
        }
        set.iter()
            .map(|p| format!("{p:?}"))
            .collect::<Vec<_>>()
            .join("|")
    }

    /// The same fixed sentence through the v2 lexical seam
    /// ([`GraphEngine::seam_readings`] → [`parse_readings`]): readings per
    /// token as `surface:entered>survived` where the structure narrowed them,
    /// then the certain triples and, after `~`, the alternatives.
    fn v2_seam_snapshot(reasoner: &SentenceReasoner, text: &str) -> String {
        let tokens = reasoner.vocab().tokenize(text);
        let mut vocab = PaletteVocab::new();
        vocab.from_frequency_ranked(tokens.iter().map(|t| t.surface.as_str()));
        let (evidence, lemma_tags) = load_lexical(&v1_vocab_dir(), &vocab).expect("lexical layer");
        let seam = GraphEngine::seam_readings(&vocab, &evidence, &lemma_tags, &tokens);
        let mut readings: Vec<Reading> = seam.iter().map(|(_, r)| *r).collect();
        readings.push(Reading::stop());
        let parse = parse_readings(&readings);
        let word = |id: WordId| vocab.word(id).unwrap_or("?");
        let tags: Vec<String> = seam
            .iter()
            .enumerate()
            .map(|(k, (_, r))| {
                let narrowed = parse
                    .ambiguous
                    .iter()
                    .find(|sv| sv.index == k && sv.survived != sv.entered);
                match narrowed {
                    Some(sv) => format!(
                        "{}:{}>{}",
                        word(r.id),
                        set_name(sv.entered),
                        set_name(sv.survived)
                    ),
                    None => format!("{}:{}", word(r.id), set_name(r.pos)),
                }
            })
            .collect();
        let fmt = |v: &[deepnsm_v2::Spo]| -> String {
            v.iter()
                .map(|s| {
                    format!(
                        "({},{},{})",
                        word(s.subject),
                        word(s.predicate),
                        word(s.object)
                    )
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        format!(
            "{} | {} ~ {}",
            tags.join(" "),
            fmt(&parse.certain),
            fmt(&parse.alternative)
        )
    }

    /// T8 — the seam after D-LXC-2: v2's own lexical layer and multi-reading
    /// FSM on the four sentences pinned by
    /// [`v1_to_v2_seam_is_pinned_on_fixed_input`], plus two that exercise a
    /// homograph the lemma table does not decide. Measured change against
    /// that pin:
    /// - `this`/`all`/`some` arrive as `Det` (COCA `d`), not `Other`.
    /// - `slept` is a verb, so the relative clause is intransitive and the
    ///   matrix triple is `(man,woke,child)` instead of `(slept,woke,man)`.
    /// - "found that record" now closes `(people,found,record)`.
    /// - Regression, recorded: "They record the deeds" loses its triple. The
    ///   lemma table's first row tags `record` a noun (F9, kept by D-LXC-3)
    ///   and `deeds` is not in the COCA tables, so nothing is left to close
    ///   the clause; v1's own tagger had read `record` as a verb.
    /// - `locks` (not in the lemma table; noun and verb in `word_forms.csv`)
    ///   loses its verb reading after `the`, and keeps both after a subject
    ///   noun, where its triple is an alternative.
    #[test]
    fn v2_lexical_seam_is_pinned_on_fixed_input() {
        let reasoner = SentenceReasoner::from_vocab_dir(&v1_vocab_dir()).expect("load v1 vocab");
        let cases: [(&str, &str); 6] = [
            (
                "This dog saw all the men.",
                "this:Det dog:Noun saw:Verb all:Det the:Det men:Noun | (dog,saw,men) ~ ",
            ),
            (
                "The man who slept woke the child.",
                "the:Det man:Noun who:Rel slept:Verb woke:Verb the:Det child:Noun | (man,woke,child) ~ ",
            ),
            (
                "They record the deeds.",
                "they:Noun record:Noun the:Det deeds:unknown |  ~ ",
            ),
            (
                "Some people found that record.",
                "some:Det people:Noun found:Verb that:Rel record:Noun | (people,found,record) ~ ",
            ),
            (
                "The locks held the door.",
                "the:Det locks:Noun|Verb>Noun held:Verb the:Det door:Noun | (locks,held,door) ~ ",
            ),
            (
                "The guard locks the door.",
                "the:Det guard:Noun locks:Noun|Verb the:Det door:Noun |  ~ (guard,locks,door)",
            ),
        ];
        let got: Vec<String> = cases
            .iter()
            .map(|(text, _)| v2_seam_snapshot(&reasoner, text))
            .collect();
        let want: Vec<&str> = cases.iter().map(|(_, w)| *w).collect();
        assert_eq!(got, want, "the v2 lexical seam drifted");
    }

    #[test]
    fn map_pos_drops_negation_to_other_not_a_core_slot() {
        assert_eq!(GraphEngine::map_pos(V1Pos::Negation, "not"), V2Pos::Other);
    }

    #[test]
    fn normalize_strips_punctuation_and_case() {
        assert_eq!(GraphEngine::normalize("Cat."), "cat");
        assert_eq!(GraphEngine::normalize("\"door\""), "door");
    }

    /// Real vocab/codebook asset paths, or `None` if any is missing —
    /// graceful-skip, matching `reasoning.rs`'s own established pattern for
    /// real-data tests in this workspace.
    fn data_paths() -> Option<(
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    )> {
        let vocab_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../lance-graph/crates/deepnsm/word_frequency");
        let cam_dir = std::env::var("DEEPNSM_V2_CAM96_DIR").ok()?;
        let cam_dir = std::path::PathBuf::from(cam_dir);
        let bible_vocab = cam_dir.join("bible_vocab.txt");
        let codebook = cam_dir.join("cam96_codebook.bin");
        let codes = cam_dir.join("cam96_codes.bin");
        if !vocab_dir.join("word_rank_lookup.csv").exists()
            || !bible_vocab.exists()
            || !codebook.exists()
            || !codes.exists()
        {
            return None;
        }
        Some((vocab_dir, bible_vocab, codebook, codes))
    }

    /// A real `DocPage` for `corpus/pages/page_01.pgm` via the sanctioned
    /// executor path (`OcrExecutor::execute(RecognizePageWords)` →
    /// `DocPage::from_line_words`) — `DocPage` cannot be hand-built from raw
    /// strings (`from_line_words` needs a real `CharSet` and
    /// `WordResult`-shaped `LineWords`), so this is the one way an external
    /// caller reaches one, mirroring `ocr_demo.rs`'s own composition.
    fn real_page_at(img: &Path) -> Option<DocPage> {
        let model = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/model");
        if !model.join("eng.lstm").exists() {
            eprintln!("real_page: skipping — {} not present", model.display());
            return None;
        }
        let dawg = |name: &str| {
            let p = model.join(name);
            p.exists().then_some(p)
        };
        let executor = tesseract_ogar::OcrExecutor::from_data_paths(
            &model.join("eng.lstm"),
            &model.join("eng.lstm-unicharset"),
            &model.join("eng.lstm-recoder"),
            dawg("eng.lstm-word-dawg").as_deref(),
            dawg("eng.lstm-punc-dawg").as_deref(),
            dawg("eng.lstm-number-dawg").as_deref(),
        )
        .expect("load the eng recognizer");

        let bytes = std::fs::read(img).expect("read real page pgm");
        let (grey, w, h) = tesseract_ogar::parse_pgm(&bytes).expect("parse P5 pgm");

        let words = match executor
            .execute(tesseract_ogar::OcrRequest::RecognizePageWords {
                grey: &grey,
                width: w,
                height: h,
                with_dict: true,
            })
            .expect("execute recognize_page_words")
        {
            tesseract_ogar::OcrResponse::LineWordsOut(lines) => lines,
            other => panic!("unexpected response: {other:?}"),
        };
        Some(DocPage::from_line_words(
            &words,
            executor.charset(),
            u32::try_from(w).expect("page width fits u32"),
            u32::try_from(h).expect("page height fits u32"),
        ))
    }

    fn real_page() -> Option<DocPage> {
        real_page_at(
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../corpus/pages/page_01.pgm"),
        )
    }

    // ── branch_overlay: corrections -> the a2ui overlay's records ──

    fn overlay_region(order: u16, x0: u8, y0: u8, x1: u8, y1: u8) -> ogar_doc_ir::Region {
        ogar_doc_ir::Region {
            kind: ogar_doc_ir::RegionKind::Text,
            bbox: ogar_doc_ir::BBoxRail {
                tl: ogar_doc_ir::Rail { x: x0, y: y0 },
                br: ogar_doc_ir::Rail { x: x1, y: y1 },
            },
            reading_order: order,
            text: Some(String::new()),
            cells: Vec::new(),
            children: Vec::new(),
        }
    }

    /// A 2550 x 2550 px page (one rail cell is 10 px): a header strip, an
    /// address field, a body, and a note nested inside the body.
    fn overlay_page() -> ogar_doc_ir::DocPage {
        ogar_doc_ir::DocPage {
            number: 0,
            width: 2550,
            height: 2550,
            regions: vec![
                overlay_region(0, 0, 0, 255, 20),
                overlay_region(1, 10, 30, 100, 60),
                overlay_region(2, 10, 70, 245, 240),
                overlay_region(3, 150, 150, 200, 170),
            ],
        }
    }

    fn correction(
        bbox: (i32, i32, i32, i32),
        candidate: Option<&str>,
        lanes: (u8, Option<u8>),
        landed: Option<u8>,
    ) -> ConsistencyCorrection {
        let belief = |sim: f32, lane: u8| {
            let mut e = GraphEngine::similarity_belief(sim, 3);
            e.set_w_slot(lane);
            e
        };
        ConsistencyCorrection {
            line_indices: vec![0],
            bbox,
            role: Role::Object,
            original: "grasz".into(),
            original_conf: 60.0,
            lexical_candidate: candidate.map(str::to_string),
            context_similarity_original: None,
            context_similarity_candidate: Some(0.688),
            beliefs: (None, lanes.1.map(|l| belief(0.688, l))),
            lanes,
            landed,
            endorsed: landed.is_some() && landed == lanes.1,
            history: Vec::new(),
            history_edge: None,
        }
    }

    #[test]
    fn a_correction_is_recorded_in_the_area_that_holds_its_sentence() {
        // Sentence box 300..900 x 800..900 px: centre (600, 850) -> rail
        // (60, 85), inside the body only.
        let c = correction((300, 800, 900, 900), Some("grass"), (5, Some(6)), Some(6));
        let o = branch_overlay(&[c], &overlay_page());
        assert_eq!(o.unplaced, 0);
        assert_eq!(o.records.len(), 1);
        let r = &o.records[0];
        assert_eq!(r.addr, addresses(&overlay_page())[2].0, "the body");
        assert_eq!(r.outcome, BranchOutcome::Landed { lane: 6 });
        assert_eq!(
            r.offers,
            vec![
                BranchOffer {
                    lane: 5,
                    label: "grasz".into(),
                    frequency: 0,
                    confidence: 0
                },
                BranchOffer {
                    lane: 6,
                    label: "grass".into(),
                    frequency: 175,
                    confidence: 191
                },
            ],
            "keep carries no evidence (no code); the candidate's F/C are its belief's bytes"
        );
    }

    #[test]
    fn a_landed_historical_lane_is_visible_in_the_overlay() {
        let mut c = correction((300, 800, 900, 900), Some("grass"), (5, Some(6)), Some(9));
        c.endorsed = true;
        c.history.push(CorrectionReadBack {
            observation_id: "document-1/token-3".into(),
            generation: 0,
            endorsed: true,
            belief: GraphEngine::similarity_belief(0.8, 3),
            slot: Some(Slot {
                index: 9,
                generation: 0,
            }),
        });
        let mut resident = GraphEngine::similarity_belief(0.8, 3)
            .with_epistemic_raw5(3 << 2)
            .with_novelty_wisdom(7)
            .with_w_slot(9);
        resident.set_causal_mask(CausalMask::SPO);
        c.history_edge = Some(resident);
        assert_eq!(resident.causal_mask(), CausalMask::SPO);
        assert_eq!(resident.epistemic_raw5(), 3 << 2);
        assert_eq!(resident.plasticity().bits(), 7);
        let overlay = branch_overlay(&[c], &overlay_page());
        assert_eq!(overlay.records[0].offers.len(), 3);
        assert_eq!(overlay.records[0].offers[2].lane, 9);
        assert_eq!(
            overlay.records[0].offers[2].frequency,
            resident.frequency_u8()
        );
        assert_eq!(
            overlay.records[0].offers[2].confidence,
            resident.confidence_u8()
        );
        assert_eq!(
            overlay.records[0].outcome,
            BranchOutcome::Landed { lane: 9 }
        );
    }

    #[test]
    fn nested_areas_place_the_record_in_the_smallest() {
        // Centre (1750, 1600) -> rail (175, 160): inside the body AND the note.
        let c = correction((1700, 1580, 1800, 1620), Some("grass"), (1, Some(2)), None);
        let o = branch_overlay(&[c], &overlay_page());
        assert_eq!(
            o.records[0].addr,
            addresses(&overlay_page())[3].0,
            "the note"
        );
        assert_eq!(
            o.records[0].outcome,
            BranchOutcome::Open,
            "an open conflict stays open"
        );
    }

    #[test]
    fn only_corrections_with_a_candidate_become_conflicts_and_strays_are_counted() {
        let page = overlay_page();
        let corrections = [
            // No candidate: the lexical layer proposed nothing, so no conflict.
            correction((300, 800, 900, 900), None, (1, None), None),
            // Centre (1300, 2500) -> rail (130, 250): below the body, no area.
            correction(
                (1200, 2480, 1400, 2520),
                Some("grass"),
                (2, Some(3)),
                Some(3),
            ),
            correction((300, 400, 600, 500), Some("grass"), (4, Some(5)), Some(5)),
        ];
        let o = branch_overlay(&corrections, &page);
        assert_eq!(o.unplaced, 1);
        assert_eq!(o.records.len(), 1);
        assert_eq!(
            o.records[0].addr,
            addresses(&page)[1].0,
            "the address field"
        );
        assert_eq!(o.records[0].offers[0].lane, 4);
    }

    #[test]
    fn decide_lane_names_the_landed_lane() {
        let b = |sim: f32| Some(GraphEngine::similarity_belief(sim, 3));
        assert_eq!(GraphEngine::decide_lane((7, None), (9, b(0.7))), Some(9));
        assert_eq!(GraphEngine::decide_lane((7, b(0.7)), (9, b(0.55))), Some(7));
        assert_eq!(GraphEngine::decide_lane((7, b(0.3)), (9, b(0.33))), None);
    }

    #[test]
    fn resident_epistemic_state_drives_native_decisions() {
        let mut pool = SlotPool::new(Eviction::Fifo);
        let (open, pressure) = pool.branch(0, None).unwrap();
        assert!(pressure.is_none());
        let (certified, pressure) = pool.branch(1, None).unwrap();
        assert!(pressure.is_none());
        let mut open_belief = GraphEngine::similarity_belief(0.9, 3).with_novelty_wisdom(7);
        open_belief.set_causal_mask(CausalMask::SO);
        let mut certified_belief = GraphEngine::similarity_belief(0.8, 3)
            .with_epistemic_raw5(3 << 2)
            .with_novelty_wisdom(0);
        certified_belief.set_causal_mask(CausalMask::SPO);
        pool.set_edge(open, open_belief).unwrap();
        pool.set_edge(certified, certified_belief).unwrap();

        // Native resolution consumes the resident registers directly. The
        // certified state outranks the numerically stronger Open state; no
        // external epistemic record or observer thought is constructed.
        let open_resident = pool.edge(open).unwrap();
        let certified_resident = pool.edge(certified).unwrap();
        assert_eq!(certification_rank(open_resident), 0);
        assert_eq!(certification_rank(certified_resident), 3);
        assert_eq!(pool.live(), 2);
        let decision = decide([
            (false, open.index, Some(open_resident)),
            (true, certified.index, Some(certified_resident)),
        ]);
        assert!(matches!(
            decision,
            Decision::Lands { value: true, ref by } if *by == vec![certified.index]
        ));
        assert_eq!(pool.live(), 2, "resolution allocates no thoughts");

        // SlotPool changes only W: every other resident field survives writes.
        assert_eq!(open_resident.w_slot(), open.index);
        assert_eq!(certified_resident.w_slot(), certified.index);
        assert_eq!(open_resident.with_w_slot(0), open_belief.with_w_slot(0));
        assert_eq!(
            certified_resident.with_w_slot(0),
            certified_belief.with_w_slot(0)
        );
        pool.free(open).unwrap();
        pool.free(certified).unwrap();
    }

    #[test]
    fn active_thought_register_projections_allocate_no_observer() {
        let mut pool = SlotPool::new(Eviction::Fifo);
        let (associative, pressure) = pool.branch(0, None).unwrap();
        assert!(pressure.is_none());
        let (counterfactual, pressure) = pool.branch(1, Some(associative)).unwrap();
        assert!(pressure.is_none());
        let mut association = GraphEngine::similarity_belief(0.7, 2).with_novelty_wisdom(7);
        association.set_causal_mask(CausalMask::SO);
        let mut intervention = GraphEngine::similarity_belief(0.8, 3)
            .with_epistemic_raw5(2 << 2)
            .with_novelty_wisdom(0);
        intervention.set_causal_mask(CausalMask::PO);
        pool.set_edge(associative, association).unwrap();
        pool.set_edge(counterfactual, intervention).unwrap();

        let association = pool.edge(associative).unwrap();
        let intervention = pool.edge(counterfactual).unwrap();
        assert!(association.matches_causal_mask(CausalMask::SO));
        assert!(!association.matches_causal_mask(CausalMask::PO));
        assert!(association.s_active() && !association.p_active() && association.o_active());
        assert!(intervention.matches_causal_mask(CausalMask::PO));
        assert!(!intervention.s_active() && intervention.p_active() && intervention.o_active());
        assert_eq!(association.plasticity().bits(), 7);
        assert_eq!(intervention.plasticity().bits(), 0);
        assert_eq!(intervention.epistemic_raw5(), 2 << 2);
        assert_eq!(association.w_slot(), associative.index);
        assert_eq!(intervention.w_slot(), counterfactual.index);
        assert_eq!(pool.lineage(counterfactual).unwrap().len(), 3);
        assert_eq!(pool.live(), 2, "inspection needs no observer thought");
        pool.free(counterfactual).unwrap();
        pool.free(associative).unwrap();
    }

    #[test]
    fn history_records_canonical_beliefs_without_w_or_duplicate_receipts() {
        let c = correction((0, 0, 1, 1), Some("Grass"), (5, Some(6)), Some(6));
        let mut history = CorrectionHistory::default();
        assert!(history.record("document-2/token-7", &c));
        assert!(!history.record("document-2/token-7", &c));
        assert_eq!(history.len(), 1);
        let saved = &history.observations[0];
        assert_eq!(saved.original, "grasz");
        assert_eq!(saved.candidate, "grass");
        assert_eq!(saved.belief.w_slot(), 0);
        assert_eq!(
            CausalEdge64::from_le_bytes(saved.belief.to_le_bytes()),
            saved.belief
        );
        assert_eq!(history.matching(Role::Object, "Grasz.", "grass").len(), 0);
        history.advance();
        assert_eq!(history.matching(Role::Object, "Grasz.", "GRASS").len(), 1);
        assert_eq!(history.matching(Role::Subject, "grasz", "grass").len(), 0);
        assert_eq!(history.matching(Role::Object, "other", "grass").len(), 0);
    }

    #[test]
    fn recalled_evidence_cannot_record_and_reinforce_itself() {
        let mut c = correction((0, 0, 1, 1), Some("Grass"), (5, Some(6)), Some(9));
        c.history.push(CorrectionReadBack {
            observation_id: "document-1/token-3".into(),
            generation: 0,
            endorsed: true,
            belief: GraphEngine::similarity_belief(0.8, 3),
            slot: Some(Slot {
                index: 9,
                generation: 0,
            }),
        });
        let mut history = CorrectionHistory::default();
        assert!(
            !history.record("document-2/token-7", &c),
            "a recall is not a new admissible observation"
        );
        assert!(history.is_empty());

        let mut register_only = correction((0, 0, 1, 1), Some("Grass"), (5, Some(6)), Some(9));
        register_only.history_edge = Some(
            GraphEngine::similarity_belief(0.8, 3).with_w_slot(9),
        );
        assert!(
            !history.record("document-2/token-8", &register_only),
            "resident historical state is sufficient to reject recursive reinforcement"
        );
        assert!(history.is_empty());
    }

    #[test]
    fn observation_multiplicity_uses_one_reusable_counterfactual_slot() {
        let mut pool = SlotPool::new(Eviction::Fifo);
        let mut next_thought = 0;
        let mut previous_slot: Option<Slot> = None;
        for count in [10_usize, 100, 1_000, 10_000] {
            for round in 0..140u32 {
                let majority = round % 2 == 0;
                let majority_receipts = count / 2 + 1;
                let observations: Vec<CorrectionObservation> = (0..count)
                    .map(|i| CorrectionObservation {
                        observation_id: format!("document-{count}-{round}/token-{i}"),
                        generation: u64::from(round),
                        role: Role::Object,
                        original: "grasz".into(),
                        candidate: "grass".into(),
                        endorsed: if i < majority_receipts {
                            majority
                        } else {
                            !majority
                        },
                        belief: GraphEngine::similarity_belief(if i == 0 { 0.9 } else { 0.8 }, 3),
                    })
                    .collect();
                let (slot, polarity, read_back) =
                    GraphEngine::synthesize_history(&mut pool, &mut next_thought, &observations);
                let slot = slot.expect("the strongest polarity register lands");
                assert_eq!(polarity, Some(majority));
                assert_eq!(
                    pool.live(),
                    1,
                    "{count} observations still branch only once"
                );
                assert_eq!(read_back.len(), count, "all receipts remain provenance");
                assert!(read_back.iter().all(|r| r.slot == Some(slot)));
                assert!(read_back.iter().any(|r| r.endorsed == majority));
                assert!(read_back.iter().any(|r| r.endorsed != majority));
                assert!(read_back.iter().all(|r| r.belief.w_slot() == 0));
                assert_eq!(pool.edge(slot).unwrap().w_slot(), slot.index);
                if let Some(previous) = previous_slot {
                    assert_eq!(slot.index, previous.index, "the released lane is reused");
                    assert!(slot.generation > previous.generation);
                }
                previous_slot = Some(slot);
                pool.free(slot).unwrap();
                assert_eq!(pool.live(), 0);
            }
        }
    }

    #[test]
    fn replaying_history_conserves_receipts_and_recorded_support() {
        let c = correction((0, 0, 1, 1), Some("Grass"), (5, Some(6)), Some(6));
        let mut history = CorrectionHistory::default();
        assert!(history.record("document-1/token-3", &c));
        history.advance();
        let admitted = history.observations.clone();
        let mut pool = SlotPool::new(Eviction::Fifo);
        let mut next_thought = 0;

        for _ in 0..140 {
            let observations = history.matching(Role::Object, "grasz", "grass");
            assert_eq!(observations.len(), 1);
            let (slot, polarity, read_back) =
                GraphEngine::synthesize_history(&mut pool, &mut next_thought, &observations);
            let slot = slot.expect("the single admitted observation still lands");
            assert_eq!(polarity, Some(admitted[0].endorsed));
            assert_eq!(read_back.len(), 1, "replay creates no additional receipts");
            assert_eq!(read_back[0].observation_id, "document-1/token-3");
            assert_eq!(read_back[0].belief, admitted[0].belief);
            assert_eq!(read_back[0].endorsed, admitted[0].endorsed);
            assert_eq!(read_back[0].slot, Some(slot));
            assert_eq!(pool.live(), 1, "replay still has one counterfactual");
            assert_eq!(
                history.observations, admitted,
                "read-back cannot mutate the admitted evidence"
            );
            assert!(
                !history.record("document-1/token-3", &c),
                "replaying an attributable receipt cannot duplicate its support"
            );
            pool.free(slot).unwrap();
            assert_eq!(pool.live(), 0);
        }
        assert_eq!(history.len(), 1);
        assert_eq!(history.observations, admitted);
    }

    #[test]
    fn unresolved_history_branches_nothing_and_keeps_both_polarities() {
        let observations: Vec<CorrectionObservation> = (0..2)
            .map(|i| CorrectionObservation {
                observation_id: format!("document-1/token-{i}"),
                generation: 0,
                role: Role::Object,
                original: "grasz".into(),
                candidate: "grass".into(),
                endorsed: i == 0,
                belief: GraphEngine::similarity_belief(0.8, 3),
            })
            .collect();
        let mut pool = SlotPool::new(Eviction::Fifo);
        let (slot, polarity, read_back) =
            GraphEngine::synthesize_history(&mut pool, &mut 0, &observations);
        assert_eq!(slot, None, "an exact tie stays open");
        assert_eq!(polarity, None);
        assert_eq!(pool.live(), 0);
        assert_eq!(read_back.len(), 2);
        assert!(read_back.iter().all(|r| r.slot.is_none()));
        assert_ne!(read_back[0].endorsed, read_back[1].endorsed);
    }

    #[test]
    fn kv_observation_cardinality_is_not_dr2_thought_corroboration() {
        for majority_count in [2_usize, 10_000] {
            let observations: Vec<CorrectionObservation> = (0..=majority_count)
                .map(|i| CorrectionObservation {
                    observation_id: format!("document-1/token-{i}"),
                    generation: 0,
                    role: Role::Object,
                    original: "grasz".into(),
                    candidate: "grass".into(),
                    endorsed: i < majority_count,
                    belief: GraphEngine::similarity_belief(0.8, 3),
                })
                .collect();
            let mut pool = SlotPool::new(Eviction::Fifo);
            let (slot, polarity, read_back) =
                GraphEngine::synthesize_history(&mut pool, &mut 0, &observations);
            assert_eq!(slot, None, "DRⁿ receipt count is not DR² corroboration");
            assert_eq!(polarity, None, "equal folded registers stay open");
            assert_eq!(pool.live(), 0, "an open fold branches no thought");
            assert_eq!(read_back.len(), majority_count + 1);
            assert!(read_back.iter().all(|r| r.slot.is_none()));
            assert_eq!(
                read_back.iter().filter(|r| r.endorsed).count(),
                majority_count,
                "knowledge-level multiplicity remains intact as provenance"
            );
        }
    }

    #[test]
    #[ignore = "requires the sibling lance-graph vocabulary and DEEPNSM_V2_CAM96_DIR assets"]
    fn exact_history_has_positive_negative_disable_and_temporal_readback_effects() {
        let (vocab_dir, bible_vocab, codebook, codes) = data_paths().expect(
            "explicit O1 integration test requires the sibling lance-graph vocabulary and DEEPNSM_V2_CAM96_DIR",
        );
        let mut engine = GraphEngine::from_paths(&vocab_dir, &bible_vocab, &codebook, &codes)
            .expect("load real assets");
        // Keep the native FSM vocabulary and evidence intact. Restrict only the
        // correction guard's lexicon so the known subject can offer these edits.
        engine.lexicon = Lexicon::from_words([
            ("horse".to_string(), 100),
            ("mouse".to_string(), 90),
        ]);
        let threshold = 100.0;
        let mut page = real_page()
            .expect("explicit O1 integration test requires corpus/model and page_01.pgm");
        // Real OCR geometry and model assets, with a controlled sentence whose
        // in-vocabulary subject has a real one-edit lexical alternative. This
        // avoids depending on whatever typos a recognizer revision emits.
        let line_index = page
            .lines
            .iter()
            .position(|line| line.words.len() >= 5)
            .expect("real page needs a five-word line for the controlled sentence");
        let mut line = page.lines[line_index].clone();
        line.words.truncate(5);
        for (word, text) in line
            .words
            .iter_mut()
            .zip(["The", "house", "saw", "the", "men"])
        {
            word.text = text.into();
            word.conf = 100.0;
        }
        line.words[1].conf = 60.0;
        page.lines = vec![line];
        let (_, baseline) = engine.recover(&page, threshold);
        let target = baseline
            .iter()
            .find(|c| c.lexical_candidate.is_some())
            .expect("real page needs a correction with a lexical candidate");
        let observation = |endorsed: bool| CorrectionObservation {
            observation_id: "document-1/token-3".into(),
            generation: 0,
            role: target.role,
            original: target.original.clone(),
            candidate: target.lexical_candidate.clone().unwrap(),
            endorsed,
            belief: GraphEngine::similarity_belief(0.8, 3),
        };
        let same = |c: &ConsistencyCorrection| {
            c.role == target.role
                && c.original == target.original
                && c.line_indices == target.line_indices
        };

        let mut positive = CorrectionHistory::default();
        positive.admit(observation(true));
        positive.advance();
        let (_, actual) = engine.recover_with_history_forced_open(&page, threshold, &positive);
        let recalled = actual.iter().find(|c| same(c)).unwrap();
        assert!(recalled.endorsed);
        assert_eq!(recalled.history.len(), 1);
        assert_eq!(
            recalled.landed,
            recalled.history[0].slot.map(|slot| slot.index)
        );
        assert_eq!(recalled.history[0].observation_id, "document-1/token-3");
        assert_eq!(recalled.history[0].generation, 0);
        assert_eq!(recalled.history[0].belief.w_slot(), 0);
        let resident = recalled.history_edge.expect("landed history has a register");
        assert_eq!(resident.w_slot(), recalled.landed.unwrap());
        assert_eq!(resident.with_w_slot(0), recalled.history[0].belief);

        let mut negative = CorrectionHistory::default();
        negative.admit(observation(false));
        negative.advance();
        let (_, actual) = engine.recover_with_history_forced_open(&page, threshold, &negative);
        let recalled = actual.iter().find(|c| same(c)).unwrap();
        assert!(!recalled.endorsed);
        assert_eq!(recalled.history.len(), 1);
        assert_eq!(
            recalled.landed,
            recalled.history[0].slot.map(|slot| slot.index)
        );
        assert_eq!(
            recalled.history_edge.map(CausalEdge64::w_slot),
            recalled.landed
        );

        // Disable: the unchanged O0 entry point has no historical offers.
        let (_, disabled) = engine.recover(&page, threshold);
        let disabled = disabled.iter().find(|c| same(c)).unwrap();
        assert_eq!(disabled.history.len(), 0);
        assert!(disabled.history_edge.is_none());
        assert_eq!(disabled.landed, target.landed);
        assert_eq!(disabled.endorsed, target.endorsed);

        // Temporal admission: a same-generation observation is not visible.
        let unadvanced = CorrectionHistory::default();
        let mut unadvanced = unadvanced;
        unadvanced.admit(observation(true));
        let (_, actual) = engine.recover_with_history_forced_open(&page, threshold, &unadvanced);
        assert_eq!(actual.iter().find(|c| same(c)).unwrap().history.len(), 0);

        // Negative key control: identical evidence at another ambiguity is inert.
        let mut wrong_key = CorrectionHistory::default();
        let mut wrong = observation(true);
        wrong.original = "a-different-recognition".into();
        wrong_key.admit(wrong);
        wrong_key.advance();
        let (_, actual) = engine.recover_with_history_forced_open(&page, threshold, &wrong_key);
        assert_eq!(actual.iter().find(|c| same(c)).unwrap().history.len(), 0);
    }

    #[test]
    fn recover_reuses_correction_scoped_lanes_without_exhausting_the_pool() {
        let Some((vocab_dir, bible_vocab, codebook, codes)) = data_paths() else {
            eprintln!(
                "recover_gives_each_correction_of_a_page_its_own_lanes: skipping — real cam96 data assets not present (set DEEPNSM_V2_CAM96_DIR)"
            );
            return;
        };
        let Some(page) = real_page() else {
            return;
        };
        let engine = GraphEngine::from_paths(&vocab_dir, &bible_vocab, &codebook, &codes)
            .expect("load real assets");
        // Threshold 100: every role is considered, so the page has several
        // corrections.
        let (_, corrections) = engine.recover(&page, 100.0);
        assert!(
            corrections.len() > 1,
            "need two corrections to compare lanes"
        );
        for c in &corrections {
            assert_eq!(c.lanes.0, 1, "the previous correction released its slots");
            assert_eq!(c.lanes.1, c.lexical_candidate.as_ref().map(|_| 2));
            assert_eq!(
                c.beliefs.0.map(CausalEdge64::w_slot),
                c.beliefs.0.map(|_| c.lanes.0)
            );
            assert_eq!(
                c.beliefs.1.map(CausalEdge64::w_slot),
                c.beliefs.1.and(c.lanes.1)
            );
            assert_eq!(c.endorsed, c.landed.is_some() && c.landed == c.lanes.1);
        }
    }

    #[test]
    fn analyze_extracts_real_triples_from_a_recognized_page() {
        let Some((vocab_dir, bible_vocab, codebook, codes)) = data_paths() else {
            eprintln!(
                "analyze_extracts_real_triples_from_a_recognized_page: skipping — real cam96 data assets not present (set DEEPNSM_V2_CAM96_DIR)"
            );
            return;
        };
        let Some(page) = real_page() else {
            return;
        };
        let engine = GraphEngine::from_paths(&vocab_dir, &bible_vocab, &codebook, &codes)
            .expect("load real assets");

        let results = engine.analyze(&page);
        assert!(
            !results.is_empty(),
            "page_01 has 7 sentences; must not be dropped"
        );

        let total_triples: usize = results.iter().map(|g| g.triples.len()).sum();
        assert!(
            total_triples > 0,
            "page_01's simple SVO sentences (measured 79% vocabulary coverage \
             against the real KJV-trained codebook) must yield at least one \
             real triple through v2's actual FSM — zero would mean the \
             tagging/lookup wiring is broken, not that the text is unparseable"
        );

        // Every triple's edge carries its own sentence's truth bytes and sits
        // in main.
        for g in &results {
            for t in &g.triples {
                let mut confs = vec![t.subject_conf, t.predicate_conf];
                confs.extend(t.object_conf);
                let (f, c) = triple_truth_u8(&confs, g.tokens_in_vocab, g.tokens_total);
                assert_eq!((t.edge.frequency_u8(), t.edge.confidence_u8()), (f, c));
                assert_eq!(t.edge.w_slot(), 0);
            }
        }

        // Anti-vacuity: at least one sentence must show LESS than full
        // vocabulary coverage — proving the OOV accounting is real, not a
        // silent always-100% pass (measured: "clock"/"ticked"/"cooled"/
        // "coffee"/"boots"/"hike"/"rack" are OOV against bible_vocab.txt).
        assert!(
            results.iter().any(|g| g.tokens_in_vocab < g.tokens_total),
            "page_01 measurably contains OOV words against the KJV vocabulary; \
             a coverage report showing 100% everywhere would be wrong"
        );
    }
}
