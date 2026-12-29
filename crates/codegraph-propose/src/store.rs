//! The Codegraph store as ruff writes it: `<crate>.rows.tsv` (version 2) and
//! `<crate>.residuals.tsv` (version 1).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Where a function is defined, in bytes of its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Define {
    pub file: String,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Store {
    pub defines: BTreeMap<String, Define>,
    /// Resolved calls, defined here or not.
    pub callees: BTreeMap<String, BTreeSet<String>>,
    /// Functions with a call ruff could not name.
    pub open_calls: BTreeSet<String>,
}

const ROWS: &str = "#version 2\n#schema predicate\tsubject\tobject\tgrade\tfile\tstart\tend\n";
const RESIDUALS: &str = "#version 1\n#schema reason\tsubject\n";

impl Store {
    pub fn open(dir: &Path, name: &str) -> Result<Self, String> {
        let read = |kind: &str| {
            let path = dir.join(format!("{name}.{kind}.tsv"));
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
        };
        Self::parse(&read("rows")?, &read("residuals")?)
    }

    pub fn parse(rows: &str, residuals: &str) -> Result<Self, String> {
        let rows = rows.strip_prefix(ROWS).ok_or("rows: not version 2")?;
        let residuals = residuals
            .strip_prefix(RESIDUALS)
            .ok_or("residuals: not version 1")?;
        let mut out = Self::default();
        for line in rows.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let [predicate, subject, object, _, file, start, end] = f[..] else {
                return Err(format!("rows: {line}"));
            };
            match predicate {
                "DEFINES" => {
                    let at = |v: &str| v.parse().map_err(|_| format!("rows: {line}"));
                    let define = Define {
                        file: file.into(),
                        start: at(start)?,
                        end: at(end)?,
                    };
                    out.defines.insert(subject.into(), define);
                }
                "CALLS_RESOLVED" => {
                    let calls = out.callees.entry(subject.into()).or_default();
                    calls.insert(object.into());
                }
                _ => {}
            }
        }
        for line in residuals.lines() {
            let (_, subject) = line.split_once('\t').ok_or(format!("residuals: {line}"))?;
            out.open_calls.insert(subject.into());
        }
        Ok(out)
    }

    #[must_use]
    pub fn callers(&self) -> BTreeMap<String, BTreeSet<String>> {
        let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (caller, callees) in &self.callees {
            for callee in callees {
                out.entry(callee.clone())
                    .or_default()
                    .insert(caller.clone());
            }
        }
        out
    }
}
