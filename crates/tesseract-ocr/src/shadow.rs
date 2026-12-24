//! The shadow in a book's fold: paper that darkens and ink that pales toward
//! one side edge. **NOT a Tesseract transcode**; no oracle.
//!
//! Text in the shadow is mostly still legible, but the line finder thresholds
//! the page and drops what is too pale, so words go missing or are cut off
//! before the recognizer sees them. [`lift_shadow`] restores both levels from
//! the page's own readable part: paper to the page's paper, ink to its ink.
//! It guesses nothing; it only rescales grey.

/// Tiles across the page.
const TILES: usize = 50;
/// A tile is in shadow when its paper is darker than this share of the page's.
const DARK_PAPER: f64 = 0.92;
/// A shadow wider than this share of the page is uneven light, not a fold; the
/// escalating binarizer is for that.
const MAX_WIDTH: f64 = 0.35;
/// Least contrast treated as ink. Below it a tile holds paper noise.
const MIN_CONTRAST: f64 = 20.0;

/// How much of the lost contrast is restored. Measured on 434 words in a
/// synthetic fold at three damage levels: all of it (1.0) closes word gaps where
/// little was lost, half of it leaves pale words unfound.
const STRENGTH: f64 = 0.7;

/// Paper and ink level per tile, `rows × cols`, row-major.
struct Levels {
    paper: Vec<f64>,
    ink: Vec<f64>,
    rows: usize,
    cols: usize,
    tile: usize,
}

/// A page with its fold shadow lifted.
#[derive(Debug, Clone, PartialEq)]
pub struct Lifted {
    /// The page, same size.
    pub grey: Vec<u8>,
    /// The columns that lay in shadow.
    pub columns: std::ops::Range<usize>,
}

/// Lift the shadow along the bound edge. `None` when there is none, when it is
/// too wide, or when both edges are dark (a vignette): the page is then left
/// exactly as it is.
#[must_use]
pub fn lift_shadow(grey: &[u8], w: usize, h: usize) -> Option<Lifted> {
    if w < TILES * 4 || h < TILES {
        return None;
    }
    let levels = measure(grey, w, h);
    let paper = column_medians(&levels.paper, &levels);
    let page_paper = median(paper.clone());
    let dark = |c: &usize| paper[*c] < DARK_PAPER * page_paper;
    // Shadow starts at an edge; a dark picture inside the page is not one.
    let left = (0..levels.cols).take_while(dark).count();
    let right = (0..levels.cols).rev().take_while(dark).count();
    let widest = (MAX_WIDTH * levels.cols as f64) as usize;
    if (left == 0) == (right == 0) || left.max(right) > widest {
        return None;
    }
    // The ink of a column of tiles is that of its darker, text-bearing tiles;
    // taking each tile's own would stretch the noise of blank paper into ink.
    let ink: Vec<f64> = (0..levels.cols)
        .map(|c| {
            percentile(
                (0..levels.rows).map(|r| levels.ink[r * levels.cols + c]),
                0.2,
            )
        })
        .collect();
    let lit: Vec<usize> = (left..levels.cols - right).collect();
    let page_ink = median(lit.iter().map(|&c| ink[c]).collect());

    let ramp = |x: usize| {
        // Full effect inside the shadow, fading out over one tile beyond it.
        let t = levels.tile as f64;
        let from_left = (left as f64 * t + t - x as f64) / t;
        let from_right = (x as f64 - (w as f64 - right as f64 * t - t)) / t;
        let l = if left > 0 { from_left } else { 0.0 };
        let r = if right > 0 { from_right } else { 0.0 };
        l.max(r).clamp(0.0, 1.0)
    };
    let mut out = grey.to_vec();
    for x in 0..w {
        let share = ramp(x);
        if share <= 0.0 {
            continue;
        }
        let (c, fx) = position(x, levels.tile, levels.cols);
        let here_ink = between(ink[c], ink[c + 1], fx);
        for y in 0..h {
            let (r, fy) = position(y, levels.tile, levels.rows);
            let at = |r: usize| {
                between(
                    levels.paper[r * levels.cols + c],
                    levels.paper[r * levels.cols + c + 1],
                    fx,
                )
            };
            let here_paper = between(at(r), at(r + 1), fy);
            let contrast = (here_paper - here_ink).max(MIN_CONTRAST);
            let gain = ((page_paper - page_ink) / contrast).powf(STRENGTH);
            let v = f64::from(grey[y * w + x]);
            let lifted = page_paper + (v - here_paper) * gain;
            out[y * w + x] = (v + (lifted - v) * share).round().clamp(0.0, 255.0) as u8;
        }
    }
    let columns = if left > 0 {
        0..(left * levels.tile).min(w)
    } else {
        (levels.cols - right) * levels.tile..w
    };
    Some(Lifted { grey: out, columns })
}

/// The two tiles around pixel `p` and the way between their centres. Past the
/// first and last centre the way runs outside `0..=1`: a shadow keeps falling
/// toward the edge, and holding its last level would leave a dark border.
fn position(p: usize, tile: usize, tiles: usize) -> (usize, f64) {
    let at = (p as f64 + 0.5) / tile as f64 - 0.5;
    let lo = (at.max(0.0) as usize).min(tiles - 2);
    (lo, (at - lo as f64).clamp(-0.5, 1.5))
}

fn between(a: f64, b: f64, f: f64) -> f64 {
    a + (b - a) * f
}

fn percentile(values: impl Iterator<Item = f64>, q: f64) -> f64 {
    let mut v: Vec<f64> = values.collect();
    v.sort_by(f64::total_cmp);
    v.get(((v.len().max(1) - 1) as f64 * q).round() as usize)
        .copied()
        .unwrap_or(0.0)
}

fn median(v: Vec<f64>) -> f64 {
    percentile(v.into_iter(), 0.5)
}

fn column_medians(v: &[f64], l: &Levels) -> Vec<f64> {
    (0..l.cols)
        .map(|c| median((0..l.rows).map(|r| v[r * l.cols + c]).collect()))
        .collect()
}

/// Each tile's paper (90th percentile) and ink (3rd), taken over the tile and
/// its neighbours above and below so that a line of text does not hide the
/// paper. The paper is then smoothed down each column.
fn measure(grey: &[u8], w: usize, h: usize) -> Levels {
    let tile = w.div_ceil(TILES);
    let (cols, rows) = (w.div_ceil(tile), h.div_ceil(tile).max(2));
    let mut paper = vec![0.0; rows * cols];
    let mut ink = vec![0.0; rows * cols];
    for r in 0..rows {
        let (top, bottom) = (r.saturating_sub(1) * tile, ((r + 2) * tile).min(h));
        for c in 0..cols {
            let (x0, x1) = (c * tile, ((c + 1) * tile).min(w));
            let mut hist = [0usize; 256];
            for y in top.min(h - 1)..bottom {
                for &v in &grey[y * w + x0..y * w + x1] {
                    hist[usize::from(v)] += 1;
                }
            }
            let total: usize = hist.iter().sum();
            let level = |q: f64| {
                let want = (total as f64 * q) as usize;
                let mut seen = 0;
                let at = hist.iter().position(|&n| {
                    seen += n;
                    seen > want
                });
                at.unwrap_or(255) as f64
            };
            paper[r * cols + c] = level(0.9);
            ink[r * cols + c] = level(0.03);
        }
    }
    let raw = paper.clone();
    for r in 0..rows {
        for c in 0..cols {
            let near = r.saturating_sub(2)..(r + 3).min(rows);
            paper[r * cols + c] = median(near.map(|r| raw[r * cols + c]).collect());
        }
    }
    Levels {
        paper,
        ink,
        rows,
        cols,
        tile,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 500;
    const H: usize = 400;

    /// Rows of dark strokes on white paper, darkened by `paper(u)` with ink
    /// paled toward the paper by the same share.
    fn page(paper: fn(f64) -> f64) -> Vec<u8> {
        let mut out = vec![0u8; W * H];
        for y in 0..H {
            for x in 0..W {
                let level = 250.0 * paper(x as f64 / W as f64);
                let ink = (y / 14) % 2 == 0 && (x / 4) % 3 == 0 && (12..W - 12).contains(&x);
                let v = if ink {
                    level * (1.0 - paper(x as f64 / W as f64).powi(2))
                } else {
                    level
                };
                out[y * W + x] = v as u8;
            }
        }
        out
    }

    fn contrast(p: &[u8], xs: std::ops::Range<usize>) -> f64 {
        let v = xs
            .flat_map(|x| (0..H).map(move |y| y * W + x))
            .map(|i| f64::from(p[i]));
        let v: Vec<f64> = v.collect();
        percentile(v.iter().copied(), 0.9) - percentile(v.into_iter(), 0.05)
    }

    #[test]
    fn a_fold_shadow_is_lifted_and_the_lit_part_is_untouched() {
        let shaded = page(|u| 1.0 - 0.5 * ((u - 0.8) / 0.2).max(0.0));
        let Lifted {
            grey: lifted,
            columns,
        } = lift_shadow(&shaded, W, H).expect("a shadow");
        assert!(
            columns.end == W && (380..460).contains(&columns.start),
            "{columns:?}"
        );
        let (before, after) = (contrast(&shaded, 465..485), contrast(&lifted, 465..485));
        assert!(after > 1.4 * before, "contrast {before} -> {after}");
        let lit = |p: &[u8]| {
            (0..H)
                .flat_map(|y| p[y * W..y * W + 350].to_vec())
                .collect::<Vec<u8>>()
        };
        assert_eq!(lit(&lifted), lit(&shaded));
    }

    #[test]
    fn even_paper_broad_light_and_vignettes_are_left_alone() {
        assert_eq!(lift_shadow(&page(|_| 1.0), W, H), None, "even");
        assert_eq!(lift_shadow(&page(|u| 1.0 - 0.6 * u), W, H), None, "broad");
        let vignette = page(|u| 1.0 - 0.5 * ((u - 0.5).abs() * 2.0 - 0.7).max(0.0) / 0.3);
        assert_eq!(lift_shadow(&vignette, W, H), None, "vignette");
    }
}
