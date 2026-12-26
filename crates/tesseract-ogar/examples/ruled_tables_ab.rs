//! Probe: what `RecognizeDocument { ruled_tables }` changes, page by page.
//!
//! Runs the call with `ruled_tables` off and on (default binarization, the
//! dictionary on, the model in `MODEL_DIR` or the committed `corpus/model`)
//! and prints, for each page, whether the `doc.v1` JSON is byte-identical, the
//! table count of each run, and the lines that differ. Measurement only.
//!
//! ```text
//! LANG_CODE=deu cargo run --release -p tesseract-ogar --example ruled_tables_ab -- a.pgm b.pgm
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

fn document(ex: &OcrExecutor, grey: &[u8], w: usize, h: usize, ruled_tables: bool) -> String {
    match ex.execute(OcrRequest::RecognizeDocument {
        grey,
        width: w,
        height: h,
        with_dict: true,
        harvest_profile: None,
        binarize: BinarizeMode::default(),
        ruled_tables,
        second_reader: false,
    }) {
        Ok(OcrResponse::DocumentOut { doc_json, .. }) => doc_json,
        other => panic!("{other:?}"),
    }
}

/// The `plain_text` value of a `doc.v1` JSON, unescaped enough to compare.
fn plain_text(doc: &str) -> String {
    let marker = "\"plain_text\":\"";
    let Some(start) = doc.find(marker).map(|i| i + marker.len()) else {
        return String::new();
    };
    let mut out = String::new();
    let mut chars = doc[start..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    out.extend(u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32));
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
    let model = PathBuf::from(
        std::env::var("MODEL_DIR")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/model").into()),
    );
    let lang = std::env::var("LANG_CODE").unwrap_or_else(|_| "eng".into());
    let ex = executor(&model, &lang);
    for path in std::env::args().skip(1) {
        let (grey, w, h) = parse_pgm(&std::fs::read(&path).unwrap()).expect("P5 PGM");
        let off = document(&ex, &grey, w, h, false);
        let on = document(&ex, &grey, w, h, true);
        let tables = |d: &str| d.matches("\"type\":\"table\"").count();
        println!(
            "{path}: identical={} tables off={} on={}",
            off == on,
            tables(&off),
            tables(&on)
        );
        if off != on {
            let (a, b) = (plain_text(&off), plain_text(&on));
            for (x, y) in a.lines().zip(b.lines()).filter(|(x, y)| x != y) {
                println!("  - {x}\n  + {y}");
            }
            let (na, nb) = (a.lines().count(), b.lines().count());
            for x in a.lines().skip(nb) {
                println!("  - {x}");
            }
            for y in b.lines().skip(na) {
                println!("  + {y}");
            }
            if na != nb {
                println!("  lines off={na} on={nb}");
            }
        }
    }
}
