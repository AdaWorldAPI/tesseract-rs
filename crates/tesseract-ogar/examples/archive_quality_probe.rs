//! Probe: what the paperless archive's recognition call reads on a page, per model.
//!
//! Runs the archive's exact request (`RecognizeDocument`, dictionary on, default
//! binarization) and, for comparison, the plain page path (`RecognizePage`), once
//! with each language model, and prints the text and its character error rate
//! against a ground-truth file. Measurement only; nothing here is wired.
//!
//! ```text
//! cargo run --release -p tesseract-ogar --example archive_quality_probe -- \
//!     corpus/pages/page_01.pgm corpus/pages/page_01.gt.txt
//! ```

use std::path::{Path, PathBuf};

use tesseract_ogar::{parse_pgm, BinarizeMode, OcrExecutor, OcrRequest, OcrResponse};

fn executor(model: &Path, lang: &str) -> OcrExecutor {
    let p = |n: &str| model.join(format!("{lang}.{n}"));
    let o = |n: &str| p(n).exists().then(|| p(n));
    OcrExecutor::from_data_paths(
        &p("lstm"),
        &p("lstm-unicharset"),
        &p("lstm-recoder"),
        o("lstm-word-dawg").as_deref(),
        o("lstm-punc-dawg").as_deref(),
        o("lstm-number-dawg").as_deref(),
    )
    .expect("model loads")
}

/// Levenshtein distance over chars.
fn lev(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Whitespace-normalised CER (layout is not what this probe measures).
fn cer(got: &str, truth: &str) -> f64 {
    let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let g: Vec<char> = norm(got).chars().collect();
    let t: Vec<char> = norm(truth).chars().collect();
    lev(&g, &t) as f64 / t.len().max(1) as f64
}

fn plain_text(doc_json: &str) -> String {
    let marker = "\"plain_text\":\"";
    let start = doc_json.find(marker).expect("doc.v1 carries plain_text") + marker.len();
    let mut out = String::new();
    let mut chars = doc_json[start..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).unwrap()).unwrap());
                }
                Some(other) => out.push(other),
                None => break,
            },
            c => out.push(c),
        }
    }
    out
}

fn main() {
    let mut args = std::env::args().skip(1);
    let image = PathBuf::from(args.next().expect("image path"));
    let truth = std::fs::read_to_string(args.next().expect("ground-truth path")).unwrap();
    let model = PathBuf::from(
        std::env::var("MODEL_DIR")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/model").into()),
    );
    let (grey, w, h) = parse_pgm(&std::fs::read(&image).unwrap()).expect("P5 PGM");
    for lang in ["eng", "deu"] {
        let ex = executor(&model, lang);
        let doc = match ex.execute(OcrRequest::RecognizeDocument {
            grey: &grey,
            width: w,
            height: h,
            with_dict: true,
            harvest_profile: None,
            binarize: BinarizeMode::default(),
            ruled_tables: false,
            second_reader: false,
        }) {
            Ok(OcrResponse::DocumentOut { doc_json, .. }) => plain_text(&doc_json),
            other => panic!("{other:?}"),
        };
        for with_dict in [true, false] {
            let page = match ex.execute(OcrRequest::RecognizePage {
                grey: &grey,
                width: w,
                height: h,
                with_dict,
            }) {
                Ok(OcrResponse::PageText { text, .. }) => text,
                other => panic!("{other:?}"),
            };
            println!(
                "{lang} page dict={with_dict}: CER {:.4}",
                cer(&page, &truth)
            );
            if with_dict && std::env::var_os("SHOW_PAGE").is_some() {
                println!("--- {lang} page text ---\n{page}\n");
            }
        }
        println!(
            "{lang} document (archive call): CER {:.4}",
            cer(&doc, &truth)
        );
        println!("--- {lang} document text ---\n{doc}\n");
    }
}
