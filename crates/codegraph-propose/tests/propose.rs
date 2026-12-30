//! The proposer and the ledger on a small store, and the committed files.

use codegraph_propose::store::Store;
use codegraph_propose::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A layout with a root, three functions of `Grid` it calls, and one nobody calls.
fn store() -> Store {
    let mut rows =
        String::from("#version 2\n#schema predicate\tsubject\tobject\tgrade\tfile\tstart\tend\n");
    for f in ["a", "b", "c", "lonely"] {
        let f = format!("t::Grid.{f}()");
        rows += &format!("DEFINES\t{f}\t{f}\tCOMPILER\tx/grid.cpp\t0\t9\n");
        if !f.contains("lonely") {
            rows += &format!("CALLS_RESOLVED\tt.root()\t{f}\tCOMPILER\tx/root.cpp\t0\t9\n");
        }
    }
    rows += "DEFINES\tt.root()\tt.root()\tCOMPILER\tx/root.cpp\t0\t9\n";
    let residuals = "#version 1\n#schema reason\tsubject\nCALLEE_NOT_NAMED\tt::Grid.b()\n";
    Store::parse(&rows, residuals).expect("store")
}

fn config(more: &str) -> Config {
    let text = format!(
        "[cpp]\ncrate='t'\nsource_env='T'\ncommit='0'\nunits=[]\nargs=[]\n\
         [scope]\nroots=['t.root()']\nfiles=['x/']\nending='.cpp'\n\
         [proposer]\nmin_support=2\nk=1\n{more}"
    );
    toml::from_str(&text).expect("config")
}

/// Four pages; `flags` are those of a, b and c, and the root runs on all.
fn trace(flags: [&str; 3]) -> Trace {
    let cases = "one@1\t5\t2\t0\none@2\t5\t0\t0\ntwo@1\t5\t4\t0\ntwo@2\t5\t3\t0\n";
    let [a, b, c] = flags;
    let ran = format!("t.root()\t1111\nt::Grid.a()\t{a}\nt::Grid.b()\t{b}\nt::Grid.c()\t{c}\n");
    Trace::parse(cases, &ran).expect("trace")
}

fn proposals(config: &Config, trace: &Trace) -> Vec<Proposal> {
    let store = store();
    let scope = in_scope(&store, &config.scope).expect("scope");
    let ledger = ledger(&store, &scope, config, trace, &BTreeMap::new());
    propose(&store, &scope, &config.proposer, trace, &ledger)
}

#[test]
fn functions_of_one_class_with_one_caller_are_a_group() {
    let found = proposals(&config(""), &trace(["1010", "1010", "1010"]));
    assert_eq!(found.len(), 1, "{found:?}");
    let p = &found[0];
    assert_eq!((p.class.as_str(), p.witness), ("Grid", "caller"));
    assert_eq!(p.members, ["t::Grid.a()", "t::Grid.b()", "t::Grid.c()"]);
    assert_eq!((p.pages, p.slag, p.applied), (2, 3, false));
    assert_eq!(p.oracle, Verdict::CoVaries);
    assert_eq!(p.truth.as_ref().expect("truth").frequency, 255);
}

#[test]
fn members_that_run_on_different_pages_diverge() {
    let found = proposals(&config(""), &trace(["1010", "1010", "1000"]));
    let Verdict::Diverges { case, ran } = &found[0].oracle else {
        panic!("{:?}", found[0].oracle);
    };
    assert_eq!(case, "two@1");
    assert_eq!(ran.len(), 2);
    // Three of four pages agree.
    assert_eq!(found[0].truth.as_ref().expect("truth").frequency, 191);
}

/// Agreement that could not have failed is no evidence.
#[test]
fn a_group_that_always_runs_has_no_truth() {
    let found = proposals(&config(""), &trace(["1111", "1111", "1111"]));
    assert!(matches!(found[0].oracle, Verdict::NotCovered { .. }));
    assert_eq!(found[0].truth, None);
}

/// Of the two kinds of page, `two` has more tests we fail. The group runs on all
/// of `two` and half of `one`: only `one` compares anything.
#[test]
fn pages_are_compared_with_pages_of_their_kind() {
    let found = proposals(&config(""), &trace(["1011", "1011", "1011"]));
    let lost = found[0].lost;
    assert_eq!((lost.there, lost.elsewhere), (Some(3.0), Some(0.0)));
    assert_eq!(lost.within_kind, Some(2.0));
}

#[test]
fn a_function_named_as_no_witness_binds_nothing() {
    let mut config = config("");
    config.proposer.no_witness = vec!["root".into()];
    assert!(proposals(&config, &trace(["1010", "1010", "1010"])).is_empty());
}

#[test]
fn every_function_in_scope_has_one_row_with_its_reason() {
    let store = store();
    let config = config(
        "[[oracle]]\ncpp='t::Grid.a()'\nfile='o.cpp'\nrust='g.rs::a'\ngate='g.rs::a_matches'\n\
         [[provided]]\nprefix='t.root'\nby='main'\n",
    );
    let scope = in_scope(&store, &config.scope).expect("scope");
    assert!(!scope.contains("t::Grid.lonely()"), "no root reaches it");
    let named = BTreeMap::from([("t::Grid.b()".to_string(), "g.rs".to_string())]);
    let rows = ledger(
        &store,
        &scope,
        &config,
        &trace(["1111", "1111", "0000"]),
        &named,
    );
    let status = |f: &str| rows.iter().find(|r| r.cpp == f).map(|r| r.status);
    assert_eq!(status("t.root()"), Some("SLAG(PROVIDED)"));
    assert_eq!(status("t::Grid.a()"), Some("ORE(ORACLE)"));
    assert_eq!(status("t::Grid.b()"), Some("SLAG(UNWITNESSED)"));
    assert_eq!(status("t::Grid.c()"), Some("SLAG(NEVER_RAN)"));
    assert_eq!(rows.len(), scope.len());
    assert!(rows
        .iter()
        .find(|r| r.cpp == "t::Grid.b()")
        .is_some_and(|r| r.open_calls));
    let rows = ledger(
        &store,
        &scope,
        &config,
        &trace(["1111", "1111", "0100"]),
        &named,
    );
    let c = rows.iter().find(|r| r.cpp == "t::Grid.c()").expect("row");
    assert_eq!((c.status, c.pages), ("SLAG(UNPORTED)", 1));
}

/// A name alone, or a file alone, is no counterpart.
#[test]
fn a_counterpart_names_the_function_and_its_file() {
    let store = store();
    let scope = BTreeSet::from(["t::Grid.a()".to_string()]);
    let named = |text: &str| !named_in(&[("g.rs".into(), text.into())], &store, &scope).is_empty();
    assert!(named("/// `Grid::a` (`grid.cpp:12-40`)."));
    assert!(named("/// `a()` counts.\n/// See `grid.cpp:12`."));
    assert!(!named("/// `a` counts."), "no file");
    assert!(!named("/// See `grid.cpp:12`."), "no name");
    assert!(
        !named("/// `a` counts.\n\n\n/// See `grid.cpp:12`."),
        "too far"
    );
    assert!(!named("/// `ab` (`grid.cpp:12`)."), "another name");
    assert!(!named("let s = \"`a` grid.cpp:12\";"), "no comment");
}

/// `cargo run --release -p codegraph-propose --bin propose -- .` writes them.
#[test]
fn the_committed_files_are_up_to_date() {
    for (path, text) in outputs(&repo()).expect("outputs") {
        let committed = std::fs::read_to_string(repo().join(path)).expect("committed");
        assert!(committed == text, "{path} is out of date: run `propose`");
    }
}

/// Every counter was found, and every page has its tests.
#[test]
fn the_trace_covers_the_scope() {
    let i = Inputs::read(&repo()).expect("inputs");
    assert_eq!(i.trace.cases.len(), 200);
    let missing: Vec<_> = i
        .scope
        .iter()
        .filter(|f| !i.trace.ran.contains_key(*f))
        .collect();
    assert!(missing.is_empty(), "{missing:?}");
    assert!(i
        .trace
        .cases
        .iter()
        .all(|c| c.lost + c.won <= c.tests && c.tests > 0));
}

/// An oracle row is a claim about files; each part has to hold.
#[test]
fn an_oracle_row_that_does_not_hold_is_refused() {
    let row = |cpp: &str, file: &str, rust: &str, gate: &str| {
        let [cpp, file, rust, gate] = [cpp, file, rust, gate].map(str::to_string);
        let o = Oracle {
            cpp,
            file,
            rust,
            gate,
        };
        witnessed(&repo(), &o)
    };
    let file = ".claude/harvest/oracles/binreduce_oracle.cpp";
    let ours = "crates/tesseract-ocr/src/binreduce.rs";
    let (rust, gate) = (
        format!("{ours}::reduce_rank_binary2"),
        format!("{ours}::reduce_all_four_levels_match_liblept"),
    );
    let cpp = "l.pixReduceRankBinary2(PIX *,int,unsigned char *)";
    assert_eq!(row(cpp, file, &rust, &gate), Ok(()));
    assert!(row("l.pixNoSuchThing()", file, &rust, &gate).is_err());
    assert!(row(cpp, "none.cpp", &rust, &gate).is_err());
    assert!(row(cpp, file, &format!("{ours}::nothing"), &gate).is_err());
    assert!(row(cpp, file, &rust, &format!("{ours}::nothing")).is_err());
    let gate = |name: &str| row(cpp, file, &rust, &format!("{ours}::{name}")).unwrap_err();
    assert!(gate("reduce_fixture").ends_with("is no test"));
    assert!(gate("fixtures_match_the_oracle_dumps").contains("does not compare"));
}

/// The function after an empty test says nothing about it.
/// Disable: `rest` is `at + 1`.
#[test]
fn an_empty_test_is_no_gate() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gates");
    std::fs::create_dir_all(&dir).expect("directory");
    let ours = "fn ours() {}\n\n#[test]\nfn empty() {}\n\n#[test]\nfn full() {\n    assert!(ours() == ());\n}\n";
    std::fs::write(dir.join("o.rs"), ours).expect("source");
    std::fs::write(dir.join("o.cpp"), "int main() { theirs(); }").expect("program");
    let row = |gate: &str| {
        let o = Oracle {
            cpp: "l.theirs()".into(),
            file: "o.cpp".into(),
            rust: "o.rs::ours".into(),
            gate: format!("o.rs::{gate}"),
        };
        witnessed(&dir, &o)
    };
    assert_eq!(row("full"), Ok(()));
    assert!(row("empty").is_err());
}
