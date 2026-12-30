//! Which concerns does upstream's layout code consist of, which of them run on
//! which pages, and which do we have?
//!
//! Three inputs, all committed under `codegraph/`:
//!
//! - **the store**: what ruff harvested from the C++ source (`DEFINES` and
//!   `CALLS_RESOLVED` rows, and the calls it could not name);
//! - **the trace**: for every benchmark page, which of those functions upstream
//!   ran on it, from a build with coverage counters;
//! - **the scores**: for every benchmark page, how many tests only upstream passes, and how many
//!   only we do.
//!
//! [`propose`] groups the functions of one class that share a witness (the same
//! caller, or the same callee). A group is a claim about structure. Its truth
//! comes from the trace alone: on how many pages did all members run, or none?
//! [`ledger`] then says for every function whether we have it (ore) or what is
//! missing to say so (slag).
//!
//! **Nothing is applied.** A proposal names a concern worth a look; the benchmark
//! numbers beside it are a correlation, and no reason to port anything.
//!
//! The method is that of `zammad-rs` (the class proposer), `odoo-rs` (several
//! witness values to a row) and `stockfish-rs` (a C++ store, joins from value
//! oracles only). Those are under other licences: the idea is theirs, this code
//! is written anew. One thing differs. A group whose members ran on every page
//! has no truth here: that agreement could not have failed.

pub mod store;

use lance_graph_arm_discovery::translator::arm_to_truth_u8;
use lance_graph_arm_discovery::CandidateRule;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use store::Store;

/// `codegraph/tesseract.toml`. Unknown keys are an error.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// What is harvested; read by `codegraph/regenerate.sh`.
    pub cpp: Cpp,
    pub scope: Scope,
    pub proposer: Proposer,
    /// Value oracles: programs that run the C++ function, with a test that
    /// compares ours with it.
    #[serde(default)]
    pub oracle: Vec<Oracle>,
    /// Functions we do without on purpose.
    #[serde(default)]
    pub provided: Vec<Provided>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cpp {
    #[serde(rename = "crate")]
    pub name: String,
    pub source_env: String,
    pub commit: String,
    pub units: Vec<String>,
    pub args: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scope {
    /// The functions whose resolved calls span the scope.
    pub roots: Vec<String>,
    /// Only functions defined in files with one of these prefixes ...
    pub files: Vec<String>,
    /// ... and this ending: a header holds accessors, no concerns.
    pub ending: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposer {
    /// Members a group needs; at least 2.
    pub min_support: usize,
    /// Names of functions that say nothing as a witness: debugging, logging.
    #[serde(default)]
    pub no_witness: Vec<String>,
    /// The evidence constant of the truth translation; at least 1.
    pub k: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Oracle {
    /// The C++ function, as the store spells it.
    pub cpp: String,
    /// The program that calls it, relative to the repository.
    pub file: String,
    /// `<source file>::<function>` of ours.
    pub rust: String,
    /// `<source file>::<test>` that compares the two.
    pub gate: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provided {
    /// What the C++ symbols start with.
    pub prefix: String,
    /// What does their work here.
    pub by: String,
}

impl Config {
    /// Reads and checks the config.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config: Self = toml::from_str(&text).map_err(|e| e.to_string())?;
        if config.proposer.k == 0 || config.proposer.min_support < 2 {
            return Err("proposer: k must be at least 1 and min_support at least 2".into());
        }
        Ok(config)
    }
}

/// The tests of one benchmark page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub tests: u32,
    /// Tests only upstream passes.
    pub lost: u32,
    /// Tests only we pass.
    pub won: u32,
}

impl Case {
    /// The kind of page, which the benchmark puts before an `@`.
    fn kind(&self) -> &str {
        self.name.split('@').next().unwrap_or_default()
    }
}

/// `cases.tsv` and `trace.tsv`: the pages, and which functions ran on them.
#[derive(Debug, Clone, Default)]
pub struct Trace {
    pub cases: Vec<Case>,
    /// Per function, one flag a case. Functions no counter was found for are
    /// missing.
    pub ran: BTreeMap<String, Vec<bool>>,
}

impl Trace {
    pub fn parse(cases: &str, trace: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for line in cases.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = line.split('\t').collect();
            let [name, tests, lost, won] = f[..] else {
                return Err(format!("cases: {line}"));
            };
            let n = |v: &str| v.parse().map_err(|_| format!("cases: {line}"));
            out.cases.push(Case {
                name: name.into(),
                tests: n(tests)?,
                lost: n(lost)?,
                won: n(won)?,
            });
        }
        for line in trace.lines().filter(|l| !l.starts_with('#')) {
            let (symbol, flags) = line.split_once('\t').ok_or(format!("trace: {line}"))?;
            if flags.len() != out.cases.len() {
                let (n, m) = (flags.len(), out.cases.len());
                return Err(format!("trace: {symbol} has {n} flags for {m} cases"));
            }
            let flags = flags.bytes().map(|b| b == b'1').collect();
            out.ran.insert(symbol.into(), flags);
        }
        Ok(out)
    }

    /// Tests a page that only upstream passes, on the pages where `on` holds and on
    /// the others.
    fn lost(&self, on: &[bool]) -> Lost {
        let mut kinds: BTreeMap<&str, [(f64, f64); 2]> = BTreeMap::new();
        for (case, &on) in self.cases.iter().zip(on) {
            let side = &mut kinds.entry(case.kind()).or_default()[usize::from(!on)];
            side.0 += 1.0;
            side.1 += f64::from(case.lost);
        }
        let round = |v: f64| (100.0 * v).round() / 100.0;
        let mean = |side: usize| {
            let n: f64 = kinds.values().map(|k| k[side].0).sum();
            let sum: f64 = kinds.values().map(|k| k[side].1).sum();
            (n > 0.0).then(|| round(sum / n))
        };
        // A kind with pages on one side only compares nothing. The others count
        // by the pages they can compare.
        let (mut weight, mut sum) = (0.0, 0.0);
        for [there, elsewhere] in kinds.values().filter(|k| k[0].0 > 0.0 && k[1].0 > 0.0) {
            let w = there.0 * elsewhere.0 / (there.0 + elsewhere.0);
            weight += w;
            sum += w * (there.1 / there.0 - elsewhere.1 / elsewhere.0);
        }
        Lost {
            there: mean(0),
            elsewhere: mean(1),
            within_kind: (weight > 0.0).then(|| round(sum / weight)),
        }
    }
}

/// Tests a page that only upstream passes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Lost {
    /// Where all members of a group ran.
    pub there: Option<f64>,
    pub elsewhere: Option<f64>,
    /// How many more there, each page compared with others of its kind. Pages in
    /// columns have more pictures and more tests we fail; taken together, that
    /// alone makes a difference.
    pub within_kind: Option<f64>,
}

/// The class a C++ function belongs to; of a free or file-local one, its file.
#[must_use]
pub fn owner(symbol: &str, file: &str) -> String {
    let name = symbol.split('(').next().unwrap_or(symbol);
    let name = name.split('<').next().unwrap_or(name);
    match name.rsplit_once('.') {
        Some((class, _)) if !symbol.contains('!') && class.contains("::") => {
            class.rsplit("::").next().unwrap_or(class).to_string()
        }
        _ => file.to_string(),
    }
}

/// The bare name of a C++ function.
#[must_use]
pub fn token(symbol: &str) -> &str {
    let name = symbol.split('!').next_back().unwrap_or(symbol);
    let name = name.split('(').next().unwrap_or(name);
    let name = name.split('<').next().unwrap_or(name);
    name.rsplit(['.', ':']).next().unwrap_or(name)
}

/// The functions in scope: what the roots reach, in the files the config names.
pub fn in_scope(store: &Store, scope: &Scope) -> Result<BTreeSet<String>, String> {
    let unknown = |r: &&String| !store.defines.contains_key(*r);
    if let Some(root) = scope.roots.iter().find(unknown) {
        return Err(format!("the store does not define the root {root}"));
    }
    let mut open = scope.roots.clone();
    let mut seen: BTreeSet<String> = open.iter().cloned().collect();
    while let Some(f) = open.pop() {
        for callee in store.callees.get(&f).into_iter().flatten() {
            if store.defines.contains_key(callee) && seen.insert(callee.clone()) {
                open.push(callee.clone());
            }
        }
    }
    seen.retain(|f| {
        let file = &store.defines[f].file;
        file.ends_with(&scope.ending) && scope.files.iter().any(|p| file.starts_with(p))
    });
    Ok(seen)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Truth {
    /// Share of the pages on which all members ran or none did, `0..=255`.
    pub frequency: u8,
    pub confidence: u8,
}

/// What the trace says about a group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    /// On every page all members ran, or none.
    CoVaries,
    /// On `case`, the first such page, only `ran` did.
    Diverges {
        case: String,
        ran: Vec<String>,
    },
    NotCovered {
        why: String,
    },
}

/// Functions of one class that share a witness.
#[derive(Debug, Clone, Serialize)]
pub struct Proposal {
    pub id: String,
    pub class: String,
    /// `caller` or `callee`.
    pub witness: &'static str,
    pub value: String,
    pub members: Vec<String>,
    pub truth: Option<Truth>,
    pub oracle: Verdict,
    /// Pages on which all members ran.
    pub pages: usize,
    pub lost: Lost,
    /// Members we have no counterpart for.
    pub slag: usize,
    /// Always false.
    pub applied: bool,
}

/// Groups the functions in scope by class and shared witness.
pub fn propose(
    store: &Store,
    scope: &BTreeSet<String>,
    config: &Proposer,
    trace: &Trace,
    ledger: &[Row],
) -> Vec<Proposal> {
    let mut groups: BTreeMap<(String, &'static str, String), BTreeSet<&String>> = BTreeMap::new();
    let callers = store.callers();
    for f in scope {
        let class = owner(f, &store.defines[f].file);
        let known = |set: Option<&BTreeSet<String>>| -> Vec<String> {
            let names = set.into_iter().flatten();
            let telling = |c: &&String| {
                let named = config.no_witness.iter().any(|n| n == token(c));
                scope.contains(*c) && *c != f && !named
            };
            names.filter(telling).cloned().collect()
        };
        let witnesses = [
            ("caller", known(callers.get(f))),
            ("callee", known(store.callees.get(f))),
        ];
        for (kind, values) in witnesses {
            for value in values {
                let key = (class.clone(), kind, value);
                groups.entry(key).or_default().insert(f);
            }
        }
    }
    groups.retain(|_, members| members.len() >= config.min_support);
    let ours: BTreeSet<&String> = ledger.iter().filter(|r| r.have).map(|r| &r.cpp).collect();
    let mut out = Vec::new();
    for ((class, witness, value), members) in groups {
        let (oracle, truth) = check(&members, trace, config.k);
        let all: Vec<bool> = (0..trace.cases.len())
            .map(|i| {
                let ran = |m: &&String| trace.ran.get(*m).is_some_and(|r| r[i]);
                members.iter().all(ran)
            })
            .collect();
        out.push(Proposal {
            id: format!("P{}", out.len() + 1),
            class,
            witness,
            value,
            slag: members.iter().filter(|m| !ours.contains(*m)).count(),
            members: members.into_iter().cloned().collect(),
            truth,
            oracle,
            pages: all.iter().filter(|&&r| r).count(),
            lost: trace.lost(&all),
            applied: false,
        });
    }
    out
}

fn check(members: &BTreeSet<&String>, trace: &Trace, k: u32) -> (Verdict, Option<Truth>) {
    let uncovered = |why: String| (Verdict::NotCovered { why }, None);
    let mut rows = Vec::new();
    for m in members {
        match trace.ran.get(*m) {
            Some(r) => rows.push((*m, r)),
            None => return uncovered(format!("no counter for {m}")),
        }
    }
    if rows.iter().all(|(_, r)| r.windows(2).all(|p| p[0] == p[1])) {
        return uncovered("every member runs on all pages or on none".into());
    }
    let cases = trace.cases.len();
    let alike = |i: &usize| rows.iter().all(|(_, r)| r[*i] == rows[0].1[*i]);
    let agree = (0..cases).filter(alike).count();
    let truth = arm_to_truth_u8(
        &CandidateRule {
            antecedent: Vec::new(),
            consequent: Vec::new(),
            cooccur: agree as u32,
            antecedent_count: cases as u32,
            window: cases as u32,
        },
        k,
    );
    let truth = Some(Truth {
        frequency: truth.frequency,
        confidence: truth.confidence,
    });
    let verdict = match (0..cases).find(|i| !alike(i)) {
        None => Verdict::CoVaries,
        Some(i) => Verdict::Diverges {
            case: trace.cases[i].name.clone(),
            ran: rows
                .iter()
                .filter(|(_, r)| r[i])
                .map(|(m, _)| (*m).clone())
                .collect(),
        },
    };
    (verdict, truth)
}

/// Whether we have a function, or what is missing to say so.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Row {
    pub cpp: String,
    pub class: String,
    /// `ORE(ORACLE)`, or `SLAG(..)` with the reason.
    pub status: &'static str,
    /// Ported or done without on purpose: not work.
    #[serde(skip)]
    pub have: bool,
    /// The gate, our file that names it, or what does its work.
    pub evidence: String,
    pub pages: usize,
    /// ruff could not name every function it calls.
    pub open_calls: bool,
}

/// One row for every function in scope, in the store's order.
///
/// - `ORE(ORACLE)`: a program runs it and a test holds ours to the result.
/// - `SLAG(UNWITNESSED)`: our source names it beside its file, so there is a
///   counterpart, but nothing compares the two.
/// - `SLAG(PROVIDED)`: something else does its work here, on purpose.
/// - `SLAG(NEVER_RAN)`: no benchmark page makes upstream run it.
/// - `SLAG(NO_COUNTER)`: the trace knows nothing about it.
/// - `SLAG(UNPORTED)`: it runs, and we have nothing for it.
#[must_use]
pub fn ledger(
    store: &Store,
    scope: &BTreeSet<String>,
    config: &Config,
    trace: &Trace,
    named: &BTreeMap<String, String>,
) -> Vec<Row> {
    let row = |f: &String| {
        let ran = trace.ran.get(f);
        let pages = ran.map_or(0, |r| r.iter().filter(|&&x| x).count());
        let oracle = config.oracle.iter().find(|o| o.cpp == *f);
        let provided = config.provided.iter().find(|p| f.starts_with(&p.prefix));
        let (status, have, evidence) = match (oracle, named.get(f), provided) {
            (Some(o), ..) => ("ORE(ORACLE)", true, o.gate.clone()),
            (_, Some(at), _) => ("SLAG(UNWITNESSED)", true, at.clone()),
            (.., Some(p)) => ("SLAG(PROVIDED)", true, p.by.clone()),
            _ if ran.is_none() => ("SLAG(NO_COUNTER)", false, String::new()),
            _ if pages == 0 => ("SLAG(NEVER_RAN)", false, String::new()),
            _ => ("SLAG(UNPORTED)", false, String::new()),
        };
        Row {
            cpp: f.clone(),
            class: owner(f, &store.defines[f].file),
            status,
            have,
            evidence,
            pages,
            open_calls: store.open_calls.contains(f),
        }
    };
    scope.iter().map(row).collect()
}

/// The C++ functions our sources name, each with the first place: a comment that
/// cites the C++ file (`makerow.cpp:296-307`) and names the function in backticks
/// within [`NEAR`] lines of it. A bare name says nothing, and line numbers move
/// from one release to the next.
#[must_use]
pub fn named_in(
    sources: &[(String, String)],
    store: &Store,
    scope: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for f in scope {
        let file = &store.defines[f].file;
        let file = format!("{}:", file.rsplit('/').next().unwrap_or(file));
        let name = token(f);
        let quoted = |line: &str| {
            line.split('`').skip(1).step_by(2).any(|q| {
                let q = q.split('(').next().unwrap_or(q);
                q.rsplit(['.', ':']).next() == Some(name)
            })
        };
        'sources: for (path, text) in sources {
            let lines: Vec<&str> = text.lines().collect();
            let comment = |l: &str| l.trim_start().starts_with("//");
            for (i, line) in lines.iter().enumerate() {
                if !comment(line) || !line.contains(&file) {
                    continue;
                }
                let near = i.saturating_sub(NEAR)..(i + NEAR + 1).min(lines.len());
                if lines[near].iter().any(|l| comment(l) && quoted(l)) {
                    out.insert(f.clone(), format!("{path}:{}", i + 1));
                    break 'sources;
                }
            }
        }
    }
    out
}

/// See [`named_in`].
pub const NEAR: usize = 2;

/// Everything read from a repository.
pub struct Inputs {
    pub config: Config,
    pub store: Store,
    pub trace: Trace,
    pub scope: BTreeSet<String>,
    /// Our sources: path and text.
    pub sources: Vec<(String, String)>,
}

impl Inputs {
    pub fn read(repo: &Path) -> Result<Self, String> {
        let dir = repo.join("codegraph");
        let read =
            |p: &Path| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
        let config = Config::load(&dir.join("tesseract.toml"))?;
        let store = Store::open(&dir, &config.cpp.name)?;
        let trace = Trace::parse(
            &read(&dir.join("cases.tsv"))?,
            &read(&dir.join("trace.tsv"))?,
        )?;
        let scope = in_scope(&store, &config.scope)?;
        let src = "crates/tesseract-ocr/src";
        let mut sources = Vec::new();
        for entry in std::fs::read_dir(repo.join(src)).map_err(|e| format!("{src}: {e}"))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.extension().is_some_and(|e| e == "rs") {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                sources.push((format!("{src}/{name}"), read(&path)?));
            }
        }
        sources.sort();
        Ok(Self {
            config,
            store,
            trace,
            scope,
            sources,
        })
    }
}

/// Whether an oracle row holds: the program calls the C++ function, ours exists, and
/// the gate is a test that calls ours and asserts something. That it asserts equality
/// with the program's output is for whoever writes the row to see to.
pub fn witnessed(repo: &Path, o: &Oracle) -> Result<(), String> {
    let read = |p: &str| std::fs::read_to_string(repo.join(p)).unwrap_or_default();
    if !read(&o.file).contains(&format!("{}(", token(&o.cpp))) {
        return Err(format!("{} does not call {}", o.file, o.cpp));
    }
    let find = |at: &str| -> Result<(String, String, String), String> {
        let (file, name) = at.rsplit_once("::").ok_or(format!("{at}: no function"))?;
        let found = function(&read(file), name).ok_or(format!("{at} does not exist"))?;
        Ok((name.to_string(), found.0, found.1))
    };
    let (ours, ..) = find(&o.rust)?;
    let (_, attributes, body) = find(&o.gate)?;
    if !attributes.lines().any(|l| l.trim() == "#[test]") {
        return Err(format!("{} is no test", o.gate));
    }
    if !body.contains(&format!("{ours}(")) || !body.contains("assert") {
        return Err(format!("{} does not compare {ours}", o.gate));
    }
    Ok(())
}

/// The attributes and the body of a function in formatted Rust source.
fn function(source: &str, name: &str) -> Option<(String, String)> {
    let lines: Vec<&str> = source.lines().collect();
    let head = format!("fn {name}(");
    let at = lines.iter().position(|l| {
        let l = l.trim_start();
        l.contains(&head) && !l.starts_with("//")
    })?;
    let above = lines[..at].iter().rev();
    let attributes = above.take_while(|l| {
        let l = l.trim_start();
        l.starts_with("#[") || l.starts_with("//")
    });
    let indent = lines[at].len() - lines[at].trim_start().len();
    let end = format!("{}}}", " ".repeat(indent));
    // An empty function ends on its first line.
    let rest = if lines[at].ends_with('}') {
        lines.len()
    } else {
        at + 1
    };
    let body = lines[rest..].iter().take_while(|l| **l != end);
    let join = |l: Vec<&str>| l.join("\n");
    Some((
        join(attributes.copied().collect()),
        join(body.copied().collect()),
    ))
}

/// The generated files, as path and text.
pub fn outputs(repo: &Path) -> Result<Vec<(&'static str, String)>, String> {
    let i = Inputs::read(repo)?;
    for o in &i.config.oracle {
        witnessed(repo, o)?;
    }
    // Which line names it moves with every edit; which file does not.
    let mut named = named_in(&i.sources, &i.store, &i.scope);
    for at in named.values_mut() {
        at.truncate(at.rfind(':').unwrap_or(at.len()));
    }
    let rows = ledger(&i.store, &i.scope, &i.config, &i.trace, &named);
    let proposals = propose(&i.store, &i.scope, &i.config.proposer, &i.trace, &rows);
    let mut ndjson = String::new();
    for p in &proposals {
        ndjson += &serde_json::to_string(p).map_err(|e| e.to_string())?;
        ndjson.push('\n');
    }
    let mut tsv = String::from("# status\tpages\topen calls\tclass\tfunction\tevidence\n");
    for r in &rows {
        let open = if r.open_calls { "yes" } else { "-" };
        tsv += &format!(
            "{}\t{}\t{open}\t{}\t{}\t{}\n",
            r.status, r.pages, r.class, r.cpp, r.evidence
        );
    }
    Ok(vec![
        ("codegraph/harvest/class-proposals.ndjson", ndjson),
        ("codegraph/harvest/ledger.tsv", tsv),
    ])
}
