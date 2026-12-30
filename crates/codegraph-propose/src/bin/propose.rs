//! `propose <repository>`: writes `codegraph/harvest/class-proposals.ndjson` and
//! `codegraph/harvest/ledger.tsv`. `propose <repository> --check` only says
//! whether they are up to date.

use std::path::Path;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let repo = args.next().ok_or("usage: propose <repository> [--check]")?;
    let check = args.next().is_some_and(|a| a == "--check");
    let repo = Path::new(&repo);
    for (path, text) in codegraph_propose::outputs(repo)? {
        let path = repo.join(path);
        if !check {
            std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        } else if std::fs::read_to_string(&path).ok().as_deref() != Some(&text) {
            return Err(format!("{} is out of date", path.display()));
        }
    }
    Ok(())
}
