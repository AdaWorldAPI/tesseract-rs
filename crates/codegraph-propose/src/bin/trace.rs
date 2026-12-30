//! `trace <store-dir> <crate> <source-dir> <coverage-dir>`: writes `trace.tsv` on
//! stdout, which functions of the store ran on which page.
//!
//! `<coverage-dir>` holds one `llvm-cov export` JSON a page. A counter belongs to
//! the smallest definition its first region lies in, so no name is matched; the
//! copies of a template count together.

use codegraph_propose::store::Store;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Export {
    data: Vec<Data>,
}

#[derive(Deserialize)]
struct Data {
    functions: Vec<Function>,
}

#[derive(Deserialize)]
struct Function {
    count: u64,
    filenames: Vec<String>,
    /// Line, column, and more; counted from 1.
    regions: Vec<Vec<u64>>,
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, name, source, coverage] = &args[..] else {
        return Err("usage: trace <store-dir> <crate> <source-dir> <coverage-dir>".into());
    };
    let store = Store::open(Path::new(dir), name)?;
    let source = Path::new(source)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let mut by_file: BTreeMap<&str, Vec<(usize, usize, &str)>> = BTreeMap::new();
    for (f, d) in &store.defines {
        by_file
            .entry(&d.file)
            .or_default()
            .push((d.start, d.end, f));
    }
    // Per file, where each of its lines starts.
    let mut lines: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for file in by_file.keys() {
        let text = std::fs::read(source.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let ends = text.iter().enumerate().filter(|(_, &b)| b == b'\n');
        lines.insert(
            file,
            [0].into_iter().chain(ends.map(|(i, _)| i + 1)).collect(),
        );
    }
    let mut pages: Vec<PathBuf> = std::fs::read_dir(coverage)
        .map_err(|e| format!("{coverage}: {e}"))?
        .map(|e| e.map(|e| e.path()).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    pages.retain(|p| p.extension().is_some_and(|e| e == "json"));
    pages.sort();
    let mut ran: BTreeMap<&str, Vec<bool>> = BTreeMap::new();
    for (i, page) in pages.iter().enumerate() {
        let text = std::fs::read(page).map_err(|e| format!("{}: {e}", page.display()))?;
        let export: Export =
            serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", page.display()))?;
        for f in export.data.iter().flat_map(|d| &d.functions) {
            let file = f.filenames.first().map(Path::new);
            let Some(file) = file.and_then(|p| p.strip_prefix(&source).ok()?.to_str()) else {
                continue;
            };
            let (Some(defines), Some([line, column, ..])) =
                (by_file.get(file), f.regions.first().map(Vec::as_slice))
            else {
                continue;
            };
            let at = lines[file][*line as usize - 1] + *column as usize - 1;
            let around = defines.iter().filter(|d| (d.0..d.1).contains(&at));
            if let Some(d) = around.min_by_key(|d| d.1 - d.0) {
                ran.entry(d.2).or_insert_with(|| vec![false; pages.len()])[i] |= f.count > 0;
            }
        }
    }
    println!("# function\t0 or 1 for each case of cases.tsv, in its order");
    for (f, flags) in ran {
        let flags: String = flags.iter().map(|&r| if r { '1' } else { '0' }).collect();
        println!("{f}\t{flags}");
    }
    Ok(())
}
