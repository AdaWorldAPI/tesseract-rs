//! Book fold (Buchfalz): the page curl toward a binding, kept apart from the
//! trapezoid. **NOT a Tesseract transcode**; there is no oracle for it.
//!
//! Both bend text lines, but differently, and that difference is the whole
//! separation. With `x` running across the page and `v` the height relative to
//! the page centre, a row is displaced by
//!
//! ```text
//! rotation + trapezoid:  linear in x                (a + b·x) + (d + e·x)·v
//! fold:                  flat, then bends to ONE edge   (c + k·v)·t²
//! t = 0 up to the fold's start, 1 at the bound edge
//! ```
//!
//! [`detect_fold`] measures the displacement of narrow vertical strips against
//! each other and fits both parts together, so a trapezoid is never taken for a
//! fold and a fold's bend never leaks into the slope that
//! [`crate::rectify`] fits. The bend also says which side the binding is on:
//! [`Fold::side`] is evidence, not only something to flatten.
//!
//! The text's horizontal narrowing near the binding is [`crate::squeeze`]'s part.

use crate::xy_cut::binarize_page_escalating;

/// The page edge the binding is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundSide {
    /// Bound at the left edge: a right-hand page.
    Left,
    /// Bound at the right edge: a left-hand page.
    Right,
}

/// A measured fold, in source pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fold {
    /// Where the page is bound.
    pub side: BoundSide,
    /// Where the bend starts, as a fraction of the width from the free edge.
    pub start: f64,
    /// Downward displacement at the bound edge at mid height.
    pub shift: f64,
    /// Change of that displacement from the page's top to its bottom.
    pub spread: f64,
    w: usize,
    h: usize,
}

impl Fold {
    /// A right-bound fold bending from the middle of the page.
    #[cfg(test)]
    pub(crate) fn for_test(w: usize, h: usize, shift: f64) -> Self {
        Fold {
            side: BoundSide::Right,
            start: 0.5,
            shift,
            spread: 0.0,
            w,
            h,
        }
    }

    /// `t²` at column `x`.
    fn bend(&self, x: f64) -> f64 {
        bend(self.side, self.start, x / self.w as f64)
    }

    /// The source `y` of flattened point `(x, y)`; `x` is unchanged.
    fn to_source_y(self, x: f64, y: f64) -> f64 {
        let v = y / self.h as f64 - 0.5;
        y + (self.shift + self.spread * v) * self.bend(x)
    }

    /// Whether the paper bends noticeably at source column `x`: at least a tenth
    /// of the way to the depth at the edge.
    pub(crate) fn bends_at(&self, x: f64) -> bool {
        (0.0..=self.w as f64).contains(&x) && self.bend(x) >= 0.1
    }

    /// The largest displacement anywhere on the page.
    #[must_use]
    pub fn depth(&self) -> f64 {
        self.shift.abs() + self.spread.abs() / 2.0
    }
}

fn bend(side: BoundSide, start: f64, u: f64) -> f64 {
    let from_free = match side {
        BoundSide::Right => u,
        BoundSide::Left => 1.0 - u,
    };
    ((from_free - start) / (1.0 - start)).max(0.0).powi(2)
}

/// Strips across the page. Enough to resolve a bend that starts in the last
/// third, wide enough that each still crosses a glyph on most lines.
const STRIPS: usize = 40;
/// Detection works on a page reduced to at most this height.
const DETECT_HEIGHT: usize = 1100;
/// A strip needs this share of the median strip's ink to be measured.
const MIN_INK_SHARE: f64 = 0.25;
/// Fewest measured strips a fit may rest on.
const MIN_STRIPS: usize = 16;
/// The fold must displace the edge by at least this share of the page width:
/// about a sixth of a text line's height.
const MIN_DEPTH: f64 = 0.007;
/// Bend starts tried, as a fraction of the width from the free edge.
const STARTS: [f64; 11] = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8];

/// Fewest measured strips that must lie in the bend: a single weak strip at a
/// text margin is not a fold.
const MIN_BENT_STRIPS: usize = 5;
/// The rows must line up at least this much better with the fold taken out than
/// with rotation and trapezoid alone. Measured: flat, rotated, keystoned,
/// unevenly lit and multi-column pages reach 1.02; curled pages start at 1.05.
const MIN_SHARPER: f64 = 1.04;

/// One strip's measured displacement: `shift + spread·v`.
#[derive(Debug, Clone, Copy)]
struct Track {
    u: f64,
    shift: f64,
    spread: f64,
    weight: f64,
}

/// Measure a page's fold, or `None` when its rows bend no more than rotation
/// and trapezoid explain.
#[must_use]
pub fn detect_fold(grey: &[u8], w: usize, h: usize) -> Option<Fold> {
    if w < STRIPS * 4 || h < 64 {
        return None;
    }
    let scale = h.div_ceil(DETECT_HEIGHT);
    let profiles = strip_profiles(grey, w, h, scale);
    let tracks = track_strips(&profiles);
    if tracks.len() < MIN_STRIPS {
        return None;
    }
    let straight = refine(&profiles, fit(&tracks, None)?, None);
    // The best bend toward each edge, from the tracks, then refined on the
    // rows themselves.
    let (side, start, bent) = [BoundSide::Left, BoundSide::Right]
        .into_iter()
        .filter_map(|side| {
            let (start, rough) = STARTS
                .into_iter()
                .filter(|&s| {
                    tracks.iter().filter(|t| bend(side, s, t.u) > 0.0).count() >= MIN_BENT_STRIPS
                })
                .filter_map(|s| Some((s, fit(&tracks, Some((side, s)))?)))
                .min_by(|a, b| a.1.error.total_cmp(&b.1.error))?;
            Some((side, start, refine(&profiles, rough, Some((side, start)))))
        })
        .max_by(|a, b| a.2.sharpness.total_cmp(&b.2.sharpness))?;
    let fold = Fold {
        side,
        start,
        shift: bent.shifts[2] * scale as f64,
        spread: bent.spreads[2] * scale as f64,
        w,
        h,
    };
    let sharper = bent.sharpness / straight.sharpness.max(1e-9);
    (fold.depth() >= MIN_DEPTH * w as f64 && sharper >= MIN_SHARPER).then_some(fold)
}

/// Move a fit uphill on [`sharpness`], one coefficient at a time with halving
/// steps. The tracks give the starting point; the rows decide.
fn refine(profiles: &[Vec<f64>], mut fit: Fit, fold: Option<(BoundSide, f64)>) -> Fit {
    fit.sharpness = sharpness(profiles, &fit, fold);
    let used = if fold.is_some() { 1..3 } else { 1..2 };
    for step in [4.0, 2.0, 1.0, 0.5] {
        for _ in 0..4 {
            let before = fit.sharpness;
            for i in used.clone() {
                for spread in [false, true] {
                    for d in [step, -step] {
                        let mut to = fit;
                        if spread {
                            to.spreads[i] += 2.0 * d;
                        } else {
                            to.shifts[i] += d;
                        }
                        to.sharpness = sharpness(profiles, &to, fold);
                        if to.sharpness > fit.sharpness {
                            fit = to;
                        }
                    }
                }
            }
            if fit.sharpness <= before {
                break;
            }
        }
    }
    fit
}

/// Energy of the page's row profile with a fitted displacement taken out of
/// every strip.
fn sharpness(profiles: &[Vec<f64>], fit: &Fit, fold: Option<(BoundSide, f64)>) -> f64 {
    let mut rows = vec![0.0; profiles.first().map_or(0, Vec::len)];
    for (i, p) in profiles.iter().enumerate() {
        let u = (i as f64 + 0.5) / profiles.len() as f64;
        let r = [1.0, u, fold.map_or(0.0, |(side, s)| bend(side, s, u))];
        let at = |c: &[f64; 3]| r.iter().zip(c).map(|(a, b)| a * b).sum::<f64>();
        let line = unbent(p, at(&fit.shifts), at(&fit.spreads));
        rows.iter_mut().zip(line).for_each(|(a, b)| *a += b);
    }
    let mean = rows.iter().sum::<f64>() / rows.len().max(1) as f64;
    rows.iter().map(|v| (v - mean).powi(2)).sum()
}

/// Ink per row of each strip, on rows reduced by `scale`.
fn strip_profiles(grey: &[u8], w: usize, h: usize, scale: usize) -> Vec<Vec<f64>> {
    // Escalating: under uneven light a global threshold floods part of the page,
    // and a flood's outline bends.
    let binary = binarize_page_escalating(grey, w, h, 16).binary;
    let mut profiles = vec![vec![0.0; h.div_ceil(scale)]; STRIPS];
    for y in 0..h {
        for x in 0..w {
            if binary[y * w + x] == 0 {
                profiles[x * STRIPS / w][y / scale] += 1.0;
            }
        }
    }
    profiles
}

/// `p` at fractional row `y`, zero outside.
fn sample(p: &[f64], y: f64) -> f64 {
    let at = |i: f64| {
        if i < 0.0 {
            0.0
        } else {
            p.get(i as usize).copied().unwrap_or(0.0)
        }
    };
    let (lo, f) = (y.floor(), y - y.floor());
    at(lo) * (1.0 - f) + at(lo + 1.0) * f
}

/// `p` with displacement `(shift, spread)` taken out.
fn unbent(p: &[f64], shift: f64, spread: f64) -> Vec<f64> {
    let n = p.len() as f64;
    (0..p.len())
        .map(|y| {
            let y = y as f64;
            sample(p, y + shift + spread * (y / n - 0.5))
        })
        .collect()
}

/// Pearson correlation.
fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma).powi(2);
        bb += (y - mb).powi(2);
    }
    ab / (aa * bb).sqrt().max(1e-9)
}

/// Follow the text rows outward from the middle strip. Each strip is matched
/// against the rows seen so far with their displacement taken out, so errors
/// do not add up, and starts from where the last steps point.
fn track_strips(profiles: &[Vec<f64>]) -> Vec<Track> {
    let ink: Vec<f64> = profiles.iter().map(|p| p.iter().sum()).collect();
    let mut sorted = ink.clone();
    sorted.sort_by(f64::total_cmp);
    let floor = sorted[sorted.len() / 2].max(1.0) * MIN_INK_SHARE;
    let usable: Vec<usize> = (0..profiles.len()).filter(|&i| ink[i] >= floor).collect();
    let Some(&seed) = usable
        .iter()
        .min_by_key(|&&i| i.abs_diff(profiles.len() / 2))
    else {
        return Vec::new();
    };
    let centre = |i: usize| (i as f64 + 0.5) / profiles.len() as f64;
    let mut tracks = vec![Track {
        u: centre(seed),
        shift: 0.0,
        spread: 0.0,
        weight: 1.0,
    }];
    let right: Vec<usize> = usable.iter().copied().filter(|&i| i > seed).collect();
    let left: Vec<usize> = usable.iter().rev().copied().filter(|&i| i < seed).collect();
    let mut rows = profiles[seed].clone();
    for side in [right, left] {
        let (mut at, mut last) = (seed, (0.0, 0.0));
        let mut speed = (0.0, 0.0);
        for i in side {
            let steps = at.abs_diff(i) as f64;
            let guess = (last.0 + speed.0 * steps, last.1 + speed.1 * steps);
            let (found, score) = best_match(&rows, &profiles[i], guess);
            if score < 0.2 {
                continue;
            }
            let step = ((found.0 - last.0) / steps, (found.1 - last.1) / steps);
            speed = (0.5 * (speed.0 + step.0), 0.5 * (speed.1 + step.1));
            (at, last) = (i, found);
            for (r, p) in rows.iter_mut().zip(unbent(&profiles[i], found.0, found.1)) {
                *r = 0.85 * *r + p;
            }
            tracks.push(Track {
                u: centre(i),
                shift: found.0,
                spread: found.1,
                weight: score,
            });
        }
    }
    tracks
}

/// The displacement near `guess` that best aligns `strip` with `rows`, and its
/// correlation. Coarse, then twice refined.
fn best_match(rows: &[f64], strip: &[f64], guess: (f64, f64)) -> ((f64, f64), f64) {
    let mut best = (guess, f64::NEG_INFINITY);
    for (reach, step) in [(4.0, 1.0), (0.75, 0.25)] {
        let from = best.0;
        let n = (reach / step) as i32;
        for i in -n..=n {
            for j in -n..=n {
                let c = from.0 + f64::from(i) * step;
                let k = from.1 + 2.0 * f64::from(j) * step;
                // A small cost for leaving the guess keeps a weak strip from
                // locking onto the neighbouring line.
                let away = (c - guess.0).abs() + 0.5 * (k - guess.1).abs();
                let score = correlation(rows, &unbent(strip, c, k)) - 0.01 * away;
                if score > best.1 {
                    best = ((c, k), score);
                }
            }
        }
    }
    best
}

/// A least-squares fit of the tracks: the weights of `1`, `u` and `t²`.
#[derive(Debug, Clone, Copy)]
struct Fit {
    shifts: [f64; 3],
    spreads: [f64; 3],
    error: f64,
    sharpness: f64,
}

/// Fit `a + b·u` (and, with a fold, `+ c·t²`) to the shifts and the spreads.
fn fit(tracks: &[Track], fold: Option<(BoundSide, f64)>) -> Option<Fit> {
    let row = |t: &Track| [1.0, t.u, fold.map_or(0.0, |(side, s)| bend(side, s, t.u))];
    let n = if fold.is_some() { 3 } else { 2 };
    let solve = |value: fn(&Track) -> f64| {
        let mut m = [[0.0; 4]; 3];
        for t in tracks {
            let r = row(t);
            for i in 0..n {
                for j in 0..n {
                    m[i][j] += t.weight * r[i] * r[j];
                }
                m[i][3] += t.weight * r[i] * value(t);
            }
        }
        for i in 0..n {
            let pivot = (i..n).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
            m.swap(i, pivot);
            if m[i][i].abs() < 1e-9 {
                return None;
            }
            for k in 0..n {
                if k != i {
                    let f = m[k][i] / m[i][i];
                    let from = m[i];
                    m[k].iter_mut().zip(from).for_each(|(a, b)| *a -= f * b);
                }
            }
        }
        let c: [f64; 3] = std::array::from_fn(|i| if i < n { m[i][3] / m[i][i] } else { 0.0 });
        let error: f64 = tracks
            .iter()
            .map(|t| {
                let r = row(t);
                let model: f64 = r.iter().zip(c).map(|(a, b)| a * b).sum();
                t.weight * (value(t) - model).powi(2)
            })
            .sum();
        Some((c, error))
    };
    let (shifts, e1) = solve(|t| t.shift)?;
    let (spreads, e2) = solve(|t| t.spread)?;
    // The spread acts at up to half its value, at the page's top and bottom.
    Some(Fit {
        shifts,
        spreads,
        error: e1 + e2 / 12.0,
        sharpness: 0.0,
    })
}

/// One applied fold correction: maps a flattened row position to its source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoldStep {
    /// The fold that was taken out.
    pub fold: Fold,
    /// Rows added above the page.
    added_top: usize,
}

impl FoldStep {
    /// The source `y` of flattened point `(x, y)`.
    #[must_use]
    pub fn to_source_y(&self, x: f64, y: f64) -> f64 {
        self.fold.to_source_y(x, y - self.added_top as f64)
    }
}

/// Take a fold out of a page. The canvas grows so no pixel is lost; added rows
/// that stay blank are trimmed, the page's own margin never.
#[must_use]
pub fn flatten_fold(grey: &[u8], fold: Fold) -> (Vec<u8>, usize, FoldStep) {
    let (w, h) = (fold.w, fold.h);
    // Capped like the trapezoid's margin: a wilder fit is not a page.
    let margin = (2.0 * fold.depth()).ceil().min(h as f64) as usize + 2;
    let h2 = h + 2 * margin;
    let mut out = vec![255u8; w * h2];
    for x in 0..w {
        for y in 0..h2 {
            let s = fold.to_source_y(x as f64, y as f64 - margin as f64);
            if s < -0.5 || s > h as f64 - 0.5 {
                continue;
            }
            let s = s.clamp(0.0, (h - 1) as f64);
            let (lo, f) = (s as usize, s.fract());
            let hi = (lo + 1).min(h - 1);
            let v = f64::from(grey[lo * w + x]) * (1.0 - f) + f64::from(grey[hi * w + x]) * f;
            out[y * w + x] = v.round() as u8;
        }
    }
    let blank = |y: usize| out[y * w..(y + 1) * w].iter().all(|&v| v == 255);
    let top = (0..margin).take_while(|&y| blank(y)).count();
    let bottom = h2 - (0..margin).take_while(|&i| blank(h2 - 1 - i)).count();
    let step = FoldStep {
        fold,
        added_top: margin - top,
    };
    (out[top * w..bottom * w].to_vec(), bottom - top, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A photo filled to its corners: flattening moves ink past the old edge,
    /// up or down, and the canvas must have room for all of it.
    /// Disable: `margin` = 2 in [`flatten_fold`].
    #[test]
    fn a_full_page_has_room_to_unfold() {
        let (w, h) = (200, 300);
        for shift in [40.0, -40.0] {
            for spread in [30.0, -30.0] {
                let mut fold = Fold::for_test(w, h, shift);
                fold.spread = spread;
                let (out, _, _) = flatten_fold(&vec![0; w * h], fold);
                // The bent edge column, whose rows are stretched by the spread.
                let edge = out.iter().skip(w - 1).step_by(w);
                let ink = edge.filter(|&&v| v < 128).count() as f64;
                let whole = h as f64 / (1.0 + spread / h as f64);
                assert!((ink - whole).abs() < 3.0, "{shift} {spread}: {ink}");
            }
        }
    }
}
