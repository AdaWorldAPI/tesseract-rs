# The layout code of the original Tesseract, as a graph

Our reader deliberately does without most of the original's layout rules. Where it
loses against the original, this directory says which of those rules were at work.
It never says that one has to be ported.

| file | what it is | made by |
|---|---|---|
| `tesseract.toml` | what is harvested, and what counts | hand |
| `tesseract.{rows,residuals,files}.tsv` | every function and resolved call; the calls that could not be named | ruff (`ruff_cpp_spo`) |
| `trace.tsv` | which function ran on which of 200 benchmark pages | the original, built with coverage counters |
| `cases.tsv` | per page: tests, those only the original passes, those only we pass | the scores of olmOCR-bench |
| `harvest/class-proposals.ndjson` | groups of functions of one class that share a caller or a callee | `propose` |
| `harvest/ledger.tsv` | every function in scope: ore, or slag with its reason | `propose` |

`regenerate.sh` makes all but `tesseract.toml` and `cases.tsv`.

## Reading a proposal

`truth` comes from the trace alone: `frequency` 255 means that on every page all
members ran or none did. A group whose members run on every page has none, for that
could not have been otherwise. `lost.within_kind` says how many more tests a page we
lose where the group ran, each page compared with others of its kind. It is a
correlation: a page with pictures runs the picture code *and* is hard to read.
`applied` is always false.

## Reading the ledger

| status | meaning |
|---|---|
| `ORE(ORACLE)` | a program runs the original and a test holds ours to the result |
| `SLAG(UNWITNESSED)` | our source names the function beside its file, but nothing compares the two |
| `SLAG(UNPORTED)` | it runs on benchmark pages and we have nothing for it |
| `SLAG(NEVER_RAN)` | no benchmark page needs it |
| `SLAG(PROVIDED)` | something else does its work here, on purpose |
| `SLAG(NO_COUNTER)` | the trace does not know it |

A function becomes ore through an `[[oracle]]` row in `tesseract.toml`: the program, our
function, and the test that compares them. It is checked that the program calls the original, and that the test calls ours and asserts.
