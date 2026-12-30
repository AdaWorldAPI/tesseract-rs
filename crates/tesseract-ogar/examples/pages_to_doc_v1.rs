//! Read many pages the way the archive does and write each one's `doc.v1`.
//!
//! `<in dir>` holds `*.pgm`; `<out dir>` gets `<name>.json`. Pages already
//! written are skipped, so a stopped run can go on. English model.
//! For scoring text: boxes and page size are those of the turned and
//! straightened page, which the archive maps back and this does not.
//!
//! ```text
//! cargo run --release -p tesseract-ogar --example pages_to_doc_v1 -- <in dir> <out dir> [threads]
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use tesseract_ogar::{
    best_turn, binarize_mode_for, may_be_turned, parse_pgm, straighten_turned, DocPage,
    OcrExecutor, OcrRequest, OcrResponse, SecondReader, Straightened, Turn, UNSURE,
};

type Read = (Option<Straightened>, String, DocPage, usize);

fn raster(
    ex: &OcrExecutor,
    g: &[u8],
    w: usize,
    h: usize,
    second: bool,
) -> (String, DocPage, usize) {
    match ex.execute(OcrRequest::RecognizeDocument {
        grey: g,
        width: w,
        height: h,
        with_dict: true,
        harvest_profile: None,
        binarize: binarize_mode_for(g, w, h),
        ruled_tables: true,
        second_reader: second,
    }) {
        Ok(OcrResponse::DocumentOut {
            doc_json,
            page,
            unread_rows,
            ..
        }) => (doc_json, page, unread_rows),
        other => panic!("{other:?}"),
    }
}

fn read(ex: &OcrExecutor, g: &[u8], w: usize, h: usize) -> String {
    let go = |turn: Turn| -> Read {
        let s = straighten_turned(g, w, h, turn);
        let (p, pw, ph) = s.as_ref().map_or((g, w, h), |s| (&s.grey[..], s.w, s.h));
        let (json, words, unread) = raster(ex, p, pw, ph, false);
        (s, json, words, unread)
    };
    let mut r = go(Turn::None);
    if may_be_turned(&r.2) {
        let tried = Turn::OTHERS
            .map(|t| {
                let (p, pw, ph) = t.apply(g, w, h);
                (t, raster(ex, &p, pw, ph, false).1)
            })
            .to_vec();
        let turn = best_turn(&r.2, &tried);
        if turn != Turn::None {
            r = go(turn);
        }
    }
    let mut words = r.2.lines.iter().flat_map(|l| &l.words).peekable();
    if r.3 > 0 || words.peek().is_none() || words.any(|w| w.conf < UNSURE) {
        let (p, pw, ph) = r.0.as_ref().map_or((g, w, h), |s| (&s.grey[..], s.w, s.h));
        return raster(ex, p, pw, ph, true).0;
    }
    r.1
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (from, to) = (Path::new(&args[0]), Path::new(&args[1]));
    let threads = args.get(2).map_or(4, |n| n.parse().expect("threads"));
    let model = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/model"));
    let p = |n: &str| model.join(format!("eng.{n}"));
    let ex = OcrExecutor::from_data_paths(
        &p("lstm"),
        &p("lstm-unicharset"),
        &p("lstm-recoder"),
        Some(&p("lstm-word-dawg")),
        Some(&p("lstm-punc-dawg")),
        Some(&p("lstm-number-dawg")),
    )
    .expect("model loads");
    let second = SecondReader::from_dir(&model).expect("second reader loads");
    let ex = ex.with_second_reader(second.into());
    let mut pages: Vec<PathBuf> = std::fs::read_dir(from)
        .expect("in dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "pgm"))
        .collect();
    pages.sort();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(page) = pages.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let name = page.file_stem().expect("name").to_string_lossy();
                    let out = to.join(format!("{name}.json"));
                    if out.exists() {
                        continue;
                    }
                    let bytes = std::fs::read(page).expect("page");
                    let (g, w, h) = parse_pgm(&bytes).expect("P5 PGM");
                    let start = Instant::now();
                    let json = read(&ex, &g, w, h);
                    println!("{name}\t{w}x{h}\t{:.2}s", start.elapsed().as_secs_f64());
                    // A stopped run must not leave half a page under this name.
                    let part = out.with_extension("part");
                    std::fs::write(&part, json).expect("write");
                    std::fs::rename(part, out).expect("rename");
                }
            });
        }
    });
}
