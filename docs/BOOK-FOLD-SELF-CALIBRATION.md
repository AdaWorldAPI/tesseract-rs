# The page as its own ruler: undoing a book fold's squeeze from the letters

Status: probe results of 2026-12-24. Nothing here is built yet. All pages with a
fold are **synthetic**; no photo of a real book has been measured.

**Question:** can a printed page serve as its own calibration target, so that a
fold's squeeze is recovered as a small logarithmic carrier and used by OCR
without a rebuilt image?

**Answer so far:** yes to the first half. The squeeze can be measured from letter
shapes before anything is read, and undoing it halves the reading errors that are
left after today's straightening. "Without a rebuilt image" is plausible and not
measured.

## 1. What exists

| need | where | state |
|---|---|---|
| glyph boxes | `conncomp::conn_comp_areas`, `blob_filter` | reuse |
| bend of the lines, bound side | `fold::detect_fold` / `flatten_fold` | works; says itself that the squeeze is not corrected |
| rotation, trapezoid, shadow | `deskew`, `rectify`, `shadow`, composed in `straighten` | works; up to three resamplings |
| back to the original's frame | `Straightened::to_source`, `box_to_source`, `in_fold` | must learn an x mapping |
| scaling of a line for the network | `image_input::prescale_grey_to_height` | the place for sampling once per line |
| rows read in parallel | `LstmRecognizer::read_rows` | reuse |
| "measured zero" apart from "never measured" | ndarray `hpc::codec9`: `EpiLane9::NEVER_TOUCHED`, `Codec9Runtime::{encode_touched_batch, decode_batch}` | fits the carrier exactly |
| count / sum / sumsq per bucket | lance-graph-planner `nested_bands::BucketMoment` | same idea, but sits in the planner and works on `i32` columns; the votes below need only an added table |
| lanes with presence, read in place | lance-graph `.claude/knowledge/register-contract-reconciliation.md` | governs stored rows; a page's fold is not one yet |
| font or serif classification | none | gap, and not needed (section 3) |

EasyOCR is not in this repository.

## 2. How much there is to win

36 pages: two texts, 12 / 16 / 24 px type, circular and exponential fold, 55 / 70 /
78 degrees at the binding, perspective, blur and noise. Character errors in %:

| type / angle | today | bend removed perfectly | bend and squeeze removed perfectly | **squeeze from the letters, after today's straightening** |
|---|---|---|---|---|
| 12 px / 55 | 2.7 | 2.4 | 0.9 | **1.2** |
| 12 px / 70 | 8.1 | 7.6 | 2.1 | **5.9** |
| 12 px / 78 | 12.9 | 12.1 | 5.2 | **8.8** |
| 16 px / 55 | 0.4 | 0.6 | 0.3 | **0.2** |
| 16 px / 70 | 3.6 | 4.3 | 0.6 | **0.9** |
| 16 px / 78 | 8.1 | 8.8 | 2.4 | **3.7** |
| 24 px / 55 | 0.2 | 0.2 | 0.1 | **0.1** |
| 24 px / 70 | 1.9 | 1.1 | 0.1 | **0.3** |
| 24 px / 78 | 5.9 | 4.5 | 0.7 | **1.7** |
| mean | 4.9 | 4.6 | 1.4 | **2.5** |

The bend is as good as solved. What is left is the squeeze.

## 3. How it is measured

1. Take the glyphs of the flat 45 % of the page as the alphabet. No recognition.
2. Squeeze each of them by trial factors `e^-lambda` (box average), lambda from
   -0.1 to 1.4.
3. Every other glyph votes for each lambda by how well some squeezed letter
   matches it in shape, width and height. A glyph without a match has no vote.
4. Votes add up. Fit one curve with two parameters, start and angle, to them.
5. Widen by `X(x) = sum e^lambda`, Lanczos.

The vote table (strip by lambda, plus a count) is the mergeable carrier: adding
two tables is the merge.

## 4. Falsifiers

| | result |
|---|---|
| F01 undistorted pages | five typefaces, ragged and justified, italic, monospaced: widening **0.0 %** on 10 of 10. Real text pages: 0 to 1.8 % |
| F02 known folds recovered | largest x error 14.9 % of the width uncorrected, about 5.5 % corrected |
| F03 which curve | see section 5 |
| F04 before recognition | holds; nothing in the method reads a letter |
| F05 alphabet from another page of the same book | works at 24 px and in mild folds, poor at 16 px / 78 (2.9 % found of 23.5 %) |
| F06 integers | lambda in Codec9's 8 bits moves a pixel by at most 0.08 px |
| F07 per line instead of per page | not measured |
| F08 real failures | the bound side scored highest on 13 of 13 folded pages tried from both sides. Fewer than about 30 glyphs give nonsense: demand 200. Real folds, ligatures, pictures in the fold, two alphabets on one page: not measured |

Ablation: width over height alone is useless (spread 0.3 per glyph, as large as
the signal). Compared with its own letter shape a glyph is good to 0.05 to 0.12.
Serif geometry, stroke widths and letter spacing were not tested separately.

The same method also sees a flatbed scan's fold, which squeezes without bending
and which `detect_fold` cannot see. Shown only on pages whose bend was removed
beforehand.

## 5. Which curve

Mean error with the bend removed perfectly:

| curve | largest x error, % of width | mean character error % |
|---|---|---|
| log-linear | 6.9 | 2.0 |
| free power | 6.2 | 1.9 |
| circle | 6.0 | 1.9 |
| exponential | 5.5 | 1.9 |
| **golden spiral** | **5.5** | **1.7** |
| clothoid | 5.5 | 1.7 |

The last three are within the noise of this set. A log-square curve was fitted too
(6.2 % x error) but not read. The curve is not the lever; any
two-parameter bend will do. The pages were made with a circle and an exponential,
so neither may be called the law of real books. Elastica and splines were not run.

## 6. Limits

- Small type close to the binding: letters touch, votes thin out, and the squeeze
  is underestimated (12 px / 78 degrees: 4 to 11 % found of 24 %). It errs toward
  doing too little.
- At 24 px and a circular fold it overestimates by up to 6 % of the width. Cause
  not found. Judging contrast glyph by glyph helped only a little.
- What the camera did not resolve stays lost: even perfect geometry leaves 5.2 %.
- Room: up to 24 % of the page width was needed here. The operator's rule of two
  thirds more room at the fold itself covers that.
- Speed, memory and a Raspberry Pi 3 were not measured; the probe is a script.

## 7. Path

1. **Undo the squeeze** in `straighten`, after the bend: votes, golden-spiral fit,
   Lanczos, x mapping in `to_source`. Only with 200 glyphs and a clear gain.
   Must hold: flat pages byte-identical, the table above, commas at line ends.
2. **Sample once.** Compose shadow, bend, squeeze, rotation and trapezoid into one
   mapping and cut each text line straight from the original. Replaces up to three
   resamplings. This is where F07 gets measured, with speed and memory.
3. **Integers**, only if step 2 shows the float lane to be the cost.
4. A real book photo before any of this is called solved.

Rejected: a new carrier type, a font classifier, choosing the correction by the
recognizer's own confidence (it is highest where it is wrong).
