//! **Defect-2 regression: a four-column table collapses to one column.**
//!
//! Companion to `lab_table_grid.rs`, which covers defect 1 (a *borderless*
//! table is not classified a table at all). This one covers the more dangerous
//! defect, because **it looks like success**: a ruled table IS classified,
//! cells ARE produced, confidence reads high — and every row is one
//! undifferentiated blob a consumer would parse happily into garbage.
//!
//! # Why this needs its own fixture
//!
//! `lab_table_grid.rs` draws glyph-shaped ink marks. That is exactly right for
//! `decide_if_table`, a morphology leaf that only ever sees ink. But those
//! marks do not RECOGNIZE — they yield no words, and
//! `structured::extract_table_grid` splits columns by the whitespace gaps
//! *between recognized words*. Measuring the splitter therefore needs a
//! fixture the LSTM can actually read, which is what
//! `corpus/gen/gen_lab_table.py` renders (real DejaVu text, four columns,
//! ruled so it is classified in the first place).
//!
//! The gutters in that fixture are ~90 px against a ~26 px glyph height —
//! several times the "one median word-height" the splitter looks for. That is
//! deliberate: it removes the "the columns were just too close together"
//! explanation, so a collapse is unambiguously the splitter's behaviour and
//! not the fixture's geometry.
//!
//! # What the measurement actually found — NOT what was first reported
//!
//! The defect was first described as "a ruled table collapses to ONE column".
//! On this fixture it does not: it recovers **3 of 4**, and the mechanism is
//! different and more specific than a broken splitter.
//!
//! **The vertical borders are recognized as glyphs.** Measured cell text:
//!
//! ```text
//! row 0: printed [Parameter | Ergebnis  | Einheit | Referenz]
//!        got     [Parameter | = ~—~—~*'| Ergebnis ==—|:«&Ejiinheit | …]
//! row 1: printed [Haemoglobin | 14.2    | g/dl    | 13.5 - 17.5]
//!        got     [Haemoglobin |   | 142  —   | g/dl | | 13.5 -17.5]
//! ```
//!
//! Those `|`, `=`, `—`, `‘` are the printed borders being read as characters.
//! They do two things: corrupt the cell text, and — the load-bearing part —
//! **fill the inter-column gutters with "words"**. `extract_table_grid` splits
//! on whitespace gaps between recognized words, so once a rule occupies the
//! gutter there is no gap left to split on. The splitter is not broken; its
//! input is polluted.
//!
//! Column 0 recovers cleanly (7/7 parameter names) and is asserted below as
//! the control: recognition itself is fine, so the fault is specific to
//! rule-adjacent columns.
//!
//! **The actionable consequence:** `decide_if_table` ALREADY computes the
//! horizontal- and vertical-line masks (that is how it scores `nhb`/`nvb`), so
//! the printed borders are already located. They are simply never subtracted before
//! recognition. Border stripping is the fix, and the masks for it already exist.
//!
//! # This test pins a DEFECT, and is two-sided on purpose
//!
//! The assertions below record what the pipeline *currently does*, not what it
//! should do. If the column splitter is fixed, this test **fails** — and that
//! failure is the intended signal: come here, re-pin to the correct value, and
//! tell the table-extraction consumers (medcare-rs lab import, odoo-rs /
//! woa-rs invoice lines) that `region["cells"]` became usable. A one-sided
//! `assert!(cols >= 1)` would silently keep passing through the fix and tell
//! nobody.

use std::path::Path;

use tesseract_core::DictLite;
use tesseract_ocr::LstmRecognizer;

fn corpus() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

/// Load the eng recognizer + dict, or `None` when the corpus model is absent
/// (the skip pattern every corpus-dependent test in this repo uses).
fn load() -> Option<(LstmRecognizer, Option<DictLite>)> {
    let c = corpus();
    if !c.join("model/eng.lstm").exists() {
        eprintln!("skipping: corpus model absent");
        return None;
    }
    let lstm = std::fs::read(c.join("model/eng.lstm")).ok()?;
    let uni = std::fs::read_to_string(c.join("model/eng.lstm-unicharset")).ok()?;
    let rec = std::fs::read(c.join("model/eng.lstm-recoder")).ok()?;
    let r = LstmRecognizer::from_components(&lstm, &uni, &rec).expect("the model loads");
    let dict = match (
        std::fs::read(c.join("model/eng.lstm-word-dawg")),
        std::fs::read(c.join("model/eng.lstm-punc-dawg")),
        std::fs::read(c.join("model/eng.lstm-number-dawg")),
    ) {
        (Ok(w), Ok(p), Ok(n)) => DictLite::from_components(&w, &p, &n).ok(),
        _ => None,
    };
    Some((r, dict))
}

/// Recognize the fixture and return its `doc.v1` as parsed JSON. When
/// `strip` is set the grey page goes through
/// [`tesseract_ocr::strip_borders_page`] first — the opt-in pre-processing
/// step that paints printed borders out to background before the recognizer
/// ever sees them.
fn recognize_fixture_opt(strip: bool) -> Option<serde_json::Value> {
    let (r, dict) = load()?;
    let p = corpus().join("lab/lab_table_ruled.pgm");
    if !p.exists() {
        eprintln!("skipping: lab fixture absent (run corpus/gen/gen_lab_table.py)");
        return None;
    }
    let bytes = std::fs::read(&p).expect("the fixture is readable");
    let (grey, w, h) = tesseract_ocr::image_input::parse_pgm(&bytes).expect("the fixture is a PGM");
    let doc = r
        .recognize_document_with_options(
            &grey,
            w,
            h,
            dict.as_ref(),
            None,
            tesseract_ocr::DocumentOptions {
                strip_borders: strip,
                ..tesseract_ocr::DocumentOptions::default()
            },
        )
        .expect("the fixture is recognized");
    Some(serde_json::from_str(&doc.json).expect("doc.v1 is JSON"))
}

/// The NAIVE strip — applied to the grey page BEFORE calling in, which is
/// how `rectify` is wired and therefore the obvious first thing to try.
/// Kept because it is the falsifier for the coupling finding, not because it
/// is a path anyone should use.
fn recognize_fixture_naive_strip() -> Option<serde_json::Value> {
    let (r, dict) = load()?;
    let p = corpus().join("lab/lab_table_ruled.pgm");
    if !p.exists() {
        return None;
    }
    let bytes = std::fs::read(&p).expect("the fixture is readable");
    let (grey, w, h) = tesseract_ocr::image_input::parse_pgm(&bytes).expect("the fixture is a PGM");
    let grey = tesseract_ocr::strip_borders_page(&grey, w, h, tesseract_ocr::BinarizeMode::Otsu)
        .expect("strip_borders_page on the ruled fixture");
    let doc = r
        .recognize_document(&grey, w, h, dict.as_ref(), None)
        .expect("the fixture is recognized");
    Some(serde_json::from_str(&doc.json).expect("doc.v1 is JSON"))
}

/// The default (un-stripped) path — what every other test here measures.
fn recognize_fixture() -> Option<serde_json::Value> {
    recognize_fixture_opt(false)
}

/// Collect `(rows, cols, cells)` for every `table` region in a doc.v1 value.
fn table_shapes(v: &serde_json::Value) -> Vec<(u64, u64, usize)> {
    let mut out = Vec::new();
    for page in v["pages"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        for region in page["regions"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            if region["type"].as_str() == Some("table") {
                out.push((
                    region["rows"].as_u64().unwrap_or(0),
                    region["cols"].as_u64().unwrap_or(0),
                    region["cells"].as_array().map_or(0, Vec::len),
                ));
            }
        }
    }
    out
}

/// Dump a doc.v1's table grid to stderr, cell text included — so a failure
/// message carries WHICH boundary moved, not just a count.
fn dump_grid(label: &str, v: &serde_json::Value) {
    for page in v["pages"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        for region in page["regions"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            if region["type"].as_str() != Some("table") {
                continue;
            }
            let mut grid: Vec<Vec<String>> = Vec::new();
            for cell in region["cells"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
                let r = cell["row"].as_u64().unwrap_or(0) as usize;
                let c = cell["col"].as_u64().unwrap_or(0) as usize;
                while grid.len() <= r {
                    grid.push(Vec::new());
                }
                while grid[r].len() <= c {
                    grid[r].push(String::new());
                }
                grid[r][c] = cell["text"].as_str().unwrap_or_default().to_string();
            }
            for (r, row) in grid.iter().enumerate() {
                eprintln!("  [{label}] row {r}: {}", row.join(" | "));
            }
        }
    }
}

/// The measurement. Reports the full grid shape before asserting, so a
/// failure message carries the numbers rather than only the verdict.
#[test]
fn ruled_table_column_split_is_measured_and_pinned() {
    let Some(v) = recognize_fixture() else { return };

    let gt: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(corpus().join("lab/lab_table_ruled.gt.json")).unwrap(),
    )
    .unwrap();
    let gt_rows = gt["rows"].as_u64().unwrap();
    let gt_cols = gt["cols"].as_u64().unwrap();

    let mut tables = Vec::new();
    for page in v["pages"].as_array().unwrap() {
        for region in page["regions"].as_array().unwrap() {
            if region["type"].as_str() == Some("table") {
                let rows = region["rows"].as_u64().unwrap_or(0);
                let cols = region["cols"].as_u64().unwrap_or(0);
                let cells = region["cells"].as_array().map_or(0, Vec::len);
                tables.push((rows, cols, cells));
            }
        }
    }

    eprintln!(
        "ground truth: {gt_rows} rows x {gt_cols} cols; \
         detected table regions: {}",
        tables.len()
    );
    for (i, (rows, cols, cells)) in tables.iter().enumerate() {
        eprintln!("  table {i}: rows={rows} cols={cols} cells={cells}");
    }

    // Dump the recovered grid against the printed one. A bare column COUNT
    // says a boundary was lost; this says WHICH — the difference between
    // "the splitter is broken" and "these two specific columns merge", which
    // is the difference between a vague finding and an actionable one.
    for page in v["pages"].as_array().unwrap() {
        for region in page["regions"].as_array().unwrap() {
            if region["type"].as_str() != Some("table") {
                continue;
            }
            let mut grid: Vec<Vec<String>> = Vec::new();
            for cell in region["cells"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
                let r = cell["row"].as_u64().unwrap_or(0) as usize;
                let c = cell["col"].as_u64().unwrap_or(0) as usize;
                while grid.len() <= r {
                    grid.push(Vec::new());
                }
                while grid[r].len() <= c {
                    grid[r].push(String::new());
                }
                grid[r][c] = cell["text"].as_str().unwrap_or_default().to_string();
            }
            for (r, row) in grid.iter().enumerate() {
                let printed = gt["cells"][r]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|s| s.as_str().unwrap_or_default())
                            .collect::<Vec<_>>()
                            .join(" | ")
                    })
                    .unwrap_or_default();
                eprintln!("  row {r}: printed [{printed}]");
                eprintln!("           got     [{}]", row.join(" | "));
            }
        }
    }

    assert!(
        !tables.is_empty(),
        "the RULED fixture must be classified a table at all — if this fails \
         the defect is upstream in decide_if_table, not in the column \
         splitter, and lab_table_grid.rs is the test that covers it"
    );

    let (rows, cols, cells) = tables[0];
    assert!(
        cells > 0,
        "a classified table must produce cells; got a grid of {rows}x{cols} \
         with none"
    );

    // ── the pinned defect ────────────────────────────────────────────────
    // Measured: 3 recovered columns against 4 printed. Pinned two-sided — see
    // the module docs. When border stripping lands, this fails; re-pin to
    // `assert_eq!(cols, gt_cols)` and notify the extraction consumers.
    assert!(
        cols < gt_cols,
        "column recovery appears FIXED: measured {cols} columns against \
         {gt_cols} printed. This test pinned a known defect; if that is now \
         corrected, re-pin to assert_eq!(cols, {gt_cols}) and tell the \
         table-extraction consumers (medcare-rs lab import, odoo-rs / woa-rs \
         invoice lines) that region[\"cells\"] became usable."
    );

    // ── the CONTROL that localizes the defect ────────────────────────────
    // Column 0 is bounded on its right by a vertical rule but has a wide,
    // word-dominated span; it recovers CLEANLY (7/7 parameter names). That is
    // what proves recognition itself is fine and the fault is specific to
    // rule-adjacent columns — without it, "3 of 4 columns" is equally
    // consistent with the recognizer simply being bad on this fixture.
    let col0: Vec<String> = v["pages"][0]["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["type"].as_str() == Some("table"))
        .flat_map(|r| r["cells"].as_array().map(Vec::as_slice).unwrap_or(&[]))
        .filter(|c| c["col"].as_u64() == Some(0))
        .map(|c| c["text"].as_str().unwrap_or_default().trim().to_string())
        .collect();
    let printed_col0: Vec<String> = gt["cells"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row[0].as_str().unwrap_or_default().to_string())
        .collect();
    assert_eq!(
        col0, printed_col0,
        "column 0 must recover cleanly — it is the control proving the \
         recognizer works on this fixture, so the lost boundary is a \
         rule-adjacency problem and not general recognition failure"
    );
}

/// The table's cells against the printed ones, row by row. The model reads the
/// `l` of `mmol/l` as `|` here, and spaces around a dash vary; neither is what
/// these tests are about.
fn assert_cells_as_printed(label: &str, doc: &serde_json::Value) {
    dump_grid(label, doc);
    let gt: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(corpus().join("lab/lab_table_ruled.gt.json")).unwrap(),
    )
    .unwrap();
    let plain = |s: &str| s.replace(' ', "").replace('|', "l");
    let printed: Vec<Vec<String>> = gt["cells"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let cells = r.as_array().unwrap().iter();
            cells.map(|c| plain(c.as_str().unwrap())).collect()
        })
        .collect();
    let tables: Vec<_> = doc["pages"][0]["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["type"] == "table")
        .collect();
    assert_eq!(tables.len(), 1, "{label}: one table");
    let mut got = vec![vec![String::new(); 4]; tables[0]["rows"].as_u64().unwrap() as usize];
    for c in tables[0]["cells"].as_array().unwrap() {
        let at = |k: &str| c[k].as_u64().unwrap() as usize;
        got[at("row")][at("col")] = plain(c["text"].as_str().unwrap());
    }
    assert_eq!(got, printed, "{label}");
}

/// **A table without printed lines is found and read, cell by cell.** The lab
/// page with its lines painted out is that table; nothing tells the recognizer
/// that there ever were any.
///
/// Until 2026-12-25 this test pinned the opposite: only printed lines proved a
/// table, because leptonica's count of blank corridors also fires on text set in
/// columns. [`tesseract_ocr::table_grid`] uses the space between the cells and
/// leaves such text alone (`quality_resolution_grid.rs` and `corpus/pages` are
/// unchanged by it).
#[test]
fn a_table_without_printed_lines_is_read_cell_by_cell() {
    if let Some(doc) = recognize_fixture_naive_strip() {
        assert_cells_as_printed("no lines", &doc);
    }
}

/// The same page with its lines, the way the archive reads it. Rows used to be
/// read as one line across the empty space: `14.2` came out as `$142`, `0.9` as
/// `O09`, `141` as `AAC`.
#[test]
fn a_ruled_table_is_read_cell_by_cell() {
    if let Some(doc) = document_json("lab/lab_table_ruled.pgm", ruled_only()) {
        assert_cells_as_printed("ruled", &serde_json::from_str(&doc).unwrap());
    }
}

/// A second printed table on the page keeps its label once the first one has been
/// read: one too short for the finder is known by its lines, and one the finder
/// took is not given to the text block around it.
#[test]
fn a_second_ruled_table_keeps_its_label() {
    let Some((r, dict)) = load() else { return };
    let p = corpus().join("lab/lab_table_ruled.pgm");
    let bytes = std::fs::read(&p).expect("the fixture is readable");
    let (grey, w, h) = tesseract_ocr::image_input::parse_pgm(&bytes).expect("a PGM");
    let ink = |y: usize| {
        grey[y * w..(y + 1) * w]
            .iter()
            .filter(|&&p| p < 128)
            .count()
    };
    // The printed lines across the page: top, under the head, bottom.
    let lines: Vec<usize> = (1..h)
        .filter(|&y| ink(y) > w / 2 && ink(y - 1) <= w / 2)
        .collect();
    assert_eq!(lines.len(), 3);
    let row = (lines[2] - lines[0]) / 7;
    for rows in [2, 7] {
        let mut page = grey.clone();
        page.resize(w * (h + 150), 255);
        page.extend_from_slice(&grey[(lines[0] - 2) * w..(lines[0] + rows * row) * w]);
        page.extend_from_slice(&grey[(lines[2] - 2) * w..(lines[2] + 6) * w]);
        page.resize(page.len() + 60 * w, 255);
        let height = page.len() / w;
        let doc = r
            .recognize_document_with_options(&page, w, height, dict.as_ref(), None, ruled_only())
            .expect("the page is recognized");
        let doc: serde_json::Value = serde_json::from_str(&doc.json).unwrap();
        let regions = doc["pages"][0]["regions"].as_array().unwrap();
        let found: Vec<_> = regions
            .iter()
            .filter(|r| r["type"] == "table")
            .map(|r| r["rows"].as_u64().unwrap() as usize)
            .collect();
        assert_eq!(found, [7, rows]);
    }
}

/// **`strip_borders` fixes the TEXT, preserves detection, AND — since
/// `xy_cut_table_aware` — keeps the table as ONE recognized region instead
/// of column-major-fragmenting it.** Measured, pinned, re-pinned honestly
/// after the ingredient-3 fix landed rather than silently edited.
///
/// **Ingredient 1 (border-glyph pollution) — fixed, measured as a relative
/// reduction, not an exact string.** An exact substring match on the OLD
/// measurement (`"13.5-17.5"`, no space) turned out to be sensitive to
/// incidental tokenization — recognizing the table as one full-width block
/// (this fix) vs the OLD per-column narrow crops changes exactly where
/// word boundaries land, so the SAME underlying improvement can read as
/// `"13.5 -17.5"` (with a space) instead. That is not a regression in the
/// property that actually matters: the literal rule-glyph characters
/// (`|`/`=`/`—`) that used to stand in for every printed border are what
/// this test measures, by COUNT, comparing stripped against plain on the
/// SAME fixture — robust to exactly where a boundary lands.
///
/// **Ingredient 2 (detection surviving) — fixed**, matches
/// an earlier finding: `xy_cut_table_aware` fixed classification's own robustness as a
/// side effect, so this held even before the recognition-side fix landed.
///
/// **Ingredient 3 (full-width row recognition) — STRUCTURALLY fixed, with
/// one separate, narrower gap remaining.** The table no longer
/// column-fragments into `28×1`; it recognizes as one region spanning every
/// column, `xy_cut_table_aware`'s whole point. But the recovered grid is
/// `7×3`, not the printed `7×4` — `structured::extract_table_grid`'s OWN
/// whitespace-gap column splitter (a median-word-height heuristic, applied
/// to the WORDS the recognizer actually produced) still merges two of the
/// four real columns on this fixture. That is a DIFFERENT, narrower problem
/// than the one this test was built to catch — the fragmentation-before-
/// recognition defect this test pins is gone; a gap-threshold tuning
/// question in a different function is what is left, and belongs in its own
/// investigation rather than blocking this re-pin.
#[test]
fn stripping_borders_keeps_the_table_as_one_region_and_reduces_border_glyphs() {
    let Some(plain) = recognize_fixture_opt(false) else {
        return;
    };
    let Some(stripped) = recognize_fixture_opt(true) else {
        return;
    };

    let plain_shapes = table_shapes(&plain);
    let stripped_shapes = table_shapes(&stripped);
    eprintln!("plain    tables: {plain_shapes:?}");
    eprintln!("stripped tables: {stripped_shapes:?}");
    dump_grid("plain", &plain);
    dump_grid("stripped", &stripped);

    // Ingredient 2 held: detection survives stripping when it happens inside.
    assert!(
        !stripped_shapes.is_empty(),
        "stripping INSIDE the recognizer must keep the table detected — that \
         is the whole reason it is a DocumentOptions flag and not a caller \
         pre-processing step"
    );

    let table_text = |doc: &serde_json::Value| -> String {
        doc["pages"][0]["regions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["type"].as_str() == Some("table"))
            .flat_map(|r| r["cells"].as_array().map(Vec::as_slice).unwrap_or(&[]))
            .filter_map(|c| c["text"].as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let plain_text = table_text(&plain);
    let stripped_text = table_text(&stripped);
    let pipe_count = |s: &str| s.matches('|').count();
    eprintln!(
        "border-glyph '|' count: plain={} stripped={}",
        pipe_count(&plain_text),
        pipe_count(&stripped_text)
    );

    // Ingredient 1, measured as a relative reduction — robust to exactly
    // where the crop-shape-sensitive word boundaries land (see the doc
    // comment above for why an exact substring match was the wrong test).
    assert!(
        pipe_count(&stripped_text) < pipe_count(&plain_text),
        "stripping must measurably REDUCE the literal rule-glyph ('|') \
         count vs the un-stripped read; plain={:?} stripped={:?}",
        plain_text,
        stripped_text
    );
    assert!(
        stripped_text.contains("Referenz"),
        "the header must read cleanly once the printed borders are gone; got \
         {stripped_text:?}"
    );

    // Ingredient 3, STRUCTURAL half: the table stays ONE region (any column
    // count > 1), not 28×1 column-major fragmentation. This is the part
    // `xy_cut_table_aware` fixes and the part this test exists to guard.
    let stripped_cols = stripped_shapes.first().map_or(0, |s| s.1);
    assert!(
        stripped_cols > 1,
        "stripping must no longer leave a column-major 1-column reading \
         (xy_cut_table_aware regression); measured {stripped_cols} column(s): \
         {stripped_shapes:?}"
    );

    // Ingredient 3, REMAINING half — CLOSED 2026-07-30, re-pinned 3 -> 4 as
    // the previous pin's own instruction required ("if this is now 4, the
    // remaining gap has closed — re-pin deliberately"). It measured
    // `left: 4, right: 3` the moment the fix landed, which is the pin doing
    // exactly its job.
    //
    // What closed it: `extract_table_grid` now BRIDGES a whitespace river
    // fragmented by a stray token. Measured here (probe:
    // `cargo run -p tesseract-ocr --release --example table_column_probe --
    //  corpus/lab/lab_table_ruled.pgm strip`), the Einheit|Referenz gutter is
    // 104 px against a 66 px bar but arrived as 57 + a 17 px sliver + 30, so
    // BOTH fragments were rejected on width and the columns merged. The bar
    // was never the binding constraint — the fragmentation was.
    //
    // Pinned against the fixture's own ground truth rather than a bare
    // literal, so this cannot drift away from what the page actually prints.
    let gt: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(corpus().join("lab/lab_table_ruled.gt.json")).unwrap(),
    )
    .unwrap();
    // `table_shapes` reports `(rows, cols, cells)` with u64 counts, so keep the
    // ground-truth read in the same type rather than casting either side.
    let gt_cols = gt["cols"].as_u64().unwrap();
    assert_eq!(
        stripped_cols, gt_cols,
        "stripped recovery must match the PRINTED column count ({gt_cols}); \
         measured {stripped_cols}. A drop back to 3 means the river-bridging \
         regressed; a jump above {gt_cols} means it now over-splits — both are \
         real defects, neither is a reason to widen this assertion"
    );
}

/// The honesty check that makes the defect *dangerous* rather than merely
/// wrong: the collapsed grid still reports high per-cell confidence. A
/// consumer gating on confidence alone would import the garbage.
///
/// This is the same shape as the `mean_conf 99.47` / `CER 0.6154` pair
/// measured elsewhere in this repo — confident, structured, and wrong. It is
/// asserted here so the pairing is recorded as a property of the system, not
/// an anecdote in a commit message.
#[test]
fn collapsed_cells_still_report_high_confidence() {
    let Some(v) = recognize_fixture() else { return };

    let mut confs = Vec::new();
    for page in v["pages"].as_array().unwrap() {
        for region in page["regions"].as_array().unwrap() {
            if region["type"].as_str() != Some("table") {
                continue;
            }
            for cell in region["cells"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
                if let Some(c) = cell["conf"].as_f64() {
                    confs.push(c);
                }
            }
        }
    }

    if confs.is_empty() {
        eprintln!("no table cells with confidence — nothing to assert");
        return;
    }
    let min = confs.iter().copied().fold(f64::INFINITY, f64::min);
    let mean = confs.iter().sum::<f64>() / confs.len() as f64;
    eprintln!(
        "cell confidence: n={} min={min:.2} mean={mean:.2}",
        confs.len()
    );

    assert!(
        mean > 50.0,
        "the point of this test is that a WRONG grid still looks trustworthy \
         (measured mean {mean:.2}); if confidence has dropped to reflect the \
         collapse, that is a real improvement — re-pin this deliberately"
    );
}

/// `doc.v1` JSON for one corpus page under the given options.
fn document_json(rel: &str, opts: tesseract_ocr::DocumentOptions) -> Option<String> {
    let (r, dict) = load()?;
    let p = corpus().join(rel);
    if !p.exists() {
        eprintln!("skipping: {rel} absent");
        return None;
    }
    // Only a missing model or fixture skips; any failure past that point is a
    // real failure, never a silent pass.
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    let (grey, w, h) = tesseract_ocr::image_input::parse_pgm(&bytes)
        .unwrap_or_else(|e| panic!("parse {rel}: {e:?}"));
    let doc = r
        .recognize_document_with_options(&grey, w, h, dict.as_ref(), None, opts)
        .unwrap_or_else(|e| panic!("recognize {rel}: {e:?}"));
    Some(doc.json)
}

fn ruled_only() -> tesseract_ocr::DocumentOptions {
    tesseract_ocr::DocumentOptions {
        strip_borders: true,
        ruled_tables_only: true,
        ..tesseract_ocr::DocumentOptions::default()
    }
}

/// `strip_borders` + `ruled_tables_only` is what the paperless archive sends
/// for every upload. Two sides: on a page without a ruled table the output is
/// byte-identical to the default path (the multi-column grid and a page whose
/// uneven light made Otsu change recognition when stripped); on the ruled lab
/// table it strips.
#[test]
fn ruled_tables_only_is_a_no_op_without_a_ruled_table_and_strips_with_one() {
    for rel in [
        "quality/resgrid.pgm",
        "quality/uneven_vignette_060.pgm",
        "pages/page_01.pgm",
    ] {
        let Some(plain) = document_json(rel, tesseract_ocr::DocumentOptions::default()) else {
            return;
        };
        let Some(on) = document_json(rel, ruled_only()) else {
            return;
        };
        assert_eq!(
            plain, on,
            "{rel}: no ruled table, so output must not change"
        );
    }

    let rel = "lab/lab_table_ruled.pgm";
    let (Some(plain), Some(on)) = (
        document_json(rel, tesseract_ocr::DocumentOptions::default()),
        document_json(rel, ruled_only()),
    ) else {
        return;
    };
    // What is read is checked in `a_ruled_table_is_read_cell_by_cell`.
    assert_ne!(plain, on, "ruled table present: its lines must be stripped");
}
