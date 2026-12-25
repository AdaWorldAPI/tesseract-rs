//! The horizontal squeeze of text toward a book's binding, measured from the
//! page's own letters. **NOT a Tesseract transcode**; there is no oracle for it.
//!
//! Where paper turns away from the camera its letters get narrower but not
//! lower. The flat part of the page holds the same letters unsqueezed, so it is
//! the ruler: each of its glyphs is squeezed by trial factors `e^-λ`, and every
//! glyph of the bent part votes for the factors at which one of them fits it in
//! shape, width and height. Nothing is read; a glyph that fits none has no vote.
//!
//! The votes add up, and one curve is fitted to them: a page flat up to `start`
//! and then rolling up as a golden spiral to `angle` at the binding, with
//! `λ = −ln cos θ`. Any other two-parameter bend fits about as well.
//!
//! Method, limits and measurements: `docs/BOOK-FOLD-SELF-CALIBRATION.md`.
//! [`crate::fold`] takes out the bend of the lines, which this does not see, and
//! this finds the squeeze of a flatbed scan, whose lines do not bend.

use crate::conncomp::{conn_comp_bb, ConnCompBox};
use crate::fold::BoundSide;
use crate::xy_cut::binarize_page_escalating;

/// Share of the width, from the free edge, taken as flat.
const FLAT: f64 = 0.45;
/// Flat glyphs used as the alphabet: enough for every common letter.
const ALPHABET: usize = 260;
/// Glyphs of the bent part that vote, at most.
const VOTERS: usize = 1500;
/// Fewer glyphs than this on either part decide nothing.
const MIN_ALPHABET: usize = 60;
const MIN_VOTERS: usize = 200;
/// The curve must fit the average glyph better than no squeeze by this much
/// (natural log). Measured: flat pages 0.000, real flat scans up to 0.006.
const MIN_GAIN: f64 = 0.01;
/// Below this a page is wide enough as it is.
const MIN_WIDENING: f64 = 0.01;
/// Room for the squeeze: the camera is taken to show at least 60 % of a page.
const MAX_WIDENING: f64 = 2.0 / 3.0;

/// Trial squeezes: `λ = LAMBDA_FROM + i · LAMBDA_STEP`.
const LAMBDA_FROM: f64 = -0.1;
const LAMBDA_STEP: f64 = 0.05;
const LAMBDAS: usize = 31;
/// Side of the square every glyph is normalised to before shapes are compared.
const CELL: usize = 16;
/// How far shape (one minus cosine), width and height (log) may be off.
const SHAPE_SPREAD: f64 = 0.03;
const SIZE_SPREAD: f64 = 0.07;
/// The likelihood of a glyph that fits nothing.
const FLOOR: f64 = 0.02;
/// `cos θ` is not taken below this: such letters are lines.
const MIN_COS: f64 = 0.2;

/// A measured squeeze.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Squeeze {
    /// Where the page is bound.
    pub side: BoundSide,
    /// Where the paper starts to turn, as a fraction of the width from the free
    /// edge.
    pub start: f64,
    /// How far it has turned at the bound edge, in radians.
    pub angle: f64,
}

impl Squeeze {
    /// `λ` at `u`, the fraction of the width from the left.
    fn lambda(&self, u: f64) -> f64 {
        let from_free = match self.side {
            BoundSide::Right => u,
            BoundSide::Left => 1.0 - u,
        };
        lambda(self.start, self.angle, from_free)
    }
}

/// `λ` where a golden spiral that starts at `start` has turned.
fn lambda(start: f64, angle: f64, from_free: f64) -> f64 {
    // A logarithmic spiral grows by the golden ratio every quarter turn.
    let growth = std::f64::consts::FRAC_2_PI * ((1.0 + 5.0_f64.sqrt()) / 2.0).ln();
    let t = ((from_free - start) / (1.0 - start)).clamp(0.0, 1.0);
    if t == 0.0 {
        return 0.0;
    }
    let turned = angle - ((growth * angle).exp_m1() * (1.0 - t)).ln_1p() / growth;
    -turned.cos().max(MIN_COS).ln()
}

/// One applied correction: where every column of the squeezed page went.
#[derive(Debug, Clone, PartialEq)]
pub struct SqueezeStep {
    /// The squeeze that was taken out.
    pub squeeze: Squeeze,
    /// Widened position of each source column edge, `source width + 1` values.
    edges: Vec<f64>,
}

impl SqueezeStep {
    fn new(squeeze: Squeeze, w: usize) -> Self {
        let mut at = 0.0;
        let mut edges = Vec::with_capacity(w + 1);
        edges.push(at);
        for x in 0..w {
            at += squeeze.lambda((x as f64 + 0.5) / w as f64).exp();
            edges.push(at);
        }
        Self { squeeze, edges }
    }

    /// The widened page's width.
    fn width(&self) -> f64 {
        self.edges[self.edges.len() - 1]
    }

    /// The squeezed `x` of widened position `x`. Outside the page it goes on
    /// unsqueezed.
    #[must_use]
    pub fn to_source_x(&self, x: f64) -> f64 {
        let last = self.edges.len() - 1;
        if x <= 0.0 {
            return x;
        }
        if x >= self.width() {
            return last as f64 + x - self.width();
        }
        let hi = self.edges.partition_point(|&e| e <= x).min(last);
        let (a, b) = (self.edges[hi - 1], self.edges[hi]);
        (hi - 1) as f64 + (x - a) / (b - a)
    }

    /// Whether letters are at least a tenth narrower at squeezed column `x`.
    pub(crate) fn narrows_at(&self, x: f64) -> bool {
        let w = (self.edges.len() - 1) as f64;
        (0.0..=w).contains(&x) && self.squeeze.lambda(x / w) >= 0.1
    }
}

/// A glyph of the page as dark on light, contrast stretched to 0..=1.
struct Glyph {
    x: f64,
    ink: Vec<f64>,
    w: usize,
}

/// What two glyphs are compared by.
struct Shape {
    cell: [f64; CELL * CELL],
    ln_w: f64,
    ln_h: f64,
}

/// Measure the squeeze toward `side`, or toward whichever side fits better.
/// `None` on a page that is not squeezed, or has too few letters to tell.
#[must_use]
pub fn detect_squeeze(grey: &[u8], w: usize, h: usize, side: Option<BoundSide>) -> Option<Squeeze> {
    let glyphs = glyphs(grey, w, h);
    let sides = match side {
        Some(s) => vec![s],
        None => vec![BoundSide::Left, BoundSide::Right],
    };
    let (squeeze, gain) = sides
        .into_iter()
        .filter_map(|s| measure(&glyphs, w, s))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let widening = SqueezeStep::new(squeeze, w).width() / w as f64 - 1.0;
    (gain >= MIN_GAIN && widening >= MIN_WIDENING).then_some(squeeze)
}

/// Widen a page so its letters are as wide at the binding as elsewhere. Lanczos
/// along the rows; the height stays.
#[must_use]
pub fn widen(grey: &[u8], w: usize, h: usize, squeeze: Squeeze) -> (Vec<u8>, usize, SqueezeStep) {
    let step = SqueezeStep::new(squeeze, w);
    let out_w = step.width().round() as usize;
    // Per output column: its first source column and six weights.
    let taps: Vec<(i64, [f64; 6])> = (0..out_w)
        .map(|x| {
            let s = step.to_source_x(x as f64 + 0.5) - 0.5;
            let from = s.floor() as i64 - 2;
            let mut k: [f64; 6] = std::array::from_fn(|i| lanczos3(s - (from + i as i64) as f64));
            let sum: f64 = k.iter().sum();
            k.iter_mut().for_each(|v| *v /= sum);
            (from, k)
        })
        .collect();
    let mut out = Vec::with_capacity(out_w * h);
    for row in grey.chunks_exact(w).take(h) {
        out.extend(taps.iter().map(|(from, k)| {
            let at = |i: usize| f64::from(row[(from + i as i64).clamp(0, w as i64 - 1) as usize]);
            let v: f64 = k.iter().enumerate().map(|(i, k)| k * at(i)).sum();
            v.round() as u8
        }));
    }
    (out, out_w, step)
}

pub(crate) fn lanczos3(x: f64) -> f64 {
    let sinc = |x: f64| {
        let p = std::f64::consts::PI * x;
        if p.abs() < 1e-9 {
            1.0
        } else {
            p.sin() / p
        }
    };
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// The page's letters: components of ordinary size, clear of the page's edge.
fn glyphs(grey: &[u8], w: usize, h: usize) -> Vec<Glyph> {
    let binary = binarize_page_escalating(grey, w, h, 16).binary;
    let mut boxes = conn_comp_bb(&binary, w, h, 8);
    boxes.retain(|b| {
        b.h >= 5
            && b.w >= 2
            && b.w <= 4 * b.h
            && b.h <= 20 * b.w
            && b.x > 0
            && b.y > 0
            && ((b.x + b.w) as usize) < w
            && ((b.y + b.h) as usize) < h
    });
    if boxes.is_empty() {
        return Vec::new();
    }
    let mid = boxes.len() / 2;
    let text = f64::from(boxes.select_nth_unstable_by_key(mid, |b| b.h).1.h);
    boxes
        .into_iter()
        .filter(|b| (0.6..2.2).contains(&(f64::from(b.h) / text)) && f64::from(b.w) < 2.5 * text)
        .filter_map(|b| glyph(grey, w, b))
        .collect()
}

/// One glyph with a pixel of paper around it. `None` without contrast.
fn glyph(grey: &[u8], page_w: usize, b: ConnCompBox) -> Option<Glyph> {
    let (x0, y0) = (b.x as usize - 1, b.y as usize - 1);
    let (w, h) = (b.w as usize + 2, b.h as usize + 2);
    let px = || (0..h).flat_map(|y| &grey[(y0 + y) * page_w + x0..][..w]);
    let paper = f64::from(*px().max()?);
    let dark = f64::from(*px().min()?);
    if paper - dark < 30.0 {
        return None;
    }
    Some(Glyph {
        x: f64::from(b.x) + f64::from(b.w) / 2.0,
        ink: px()
            .map(|&v| (paper - f64::from(v)) / (paper - dark))
            .collect(),
        w,
    })
}

/// `len` box averages over `values`, each `span` wide.
fn averages(values: &[f64], span: f64, len: usize) -> Vec<f64> {
    let mut sum = vec![0.0];
    values.iter().for_each(|v| sum.push(sum[sum.len() - 1] + v));
    let last = values.len();
    let upto = |x: f64| {
        let x = x.min(last as f64);
        let i = (x as usize).min(last - 1);
        sum[i] + (sum[i + 1] - sum[i]) * (x - i as f64)
    };
    (0..len)
        .map(|i| (upto((i + 1) as f64 * span) - upto(i as f64 * span)) / span)
        .collect()
}

impl Glyph {
    /// This glyph as the camera would show it, narrower by `e^-λ`.
    fn squeezed(&self, l: f64) -> Glyph {
        let len = ((self.w as f64 * (-l).exp()).ceil() as usize).max(2);
        let rows = self.ink.chunks_exact(self.w);
        Glyph {
            x: self.x,
            ink: rows.flat_map(|r| averages(r, l.exp(), len)).collect(),
            w: len,
        }
    }

    fn shape(&self) -> Shape {
        let (w, h) = (self.w, self.ink.len() / self.w);
        // The outline counts where the ink is half as dark as the darkest.
        let top = self.ink.iter().copied().fold(0.2, f64::max);
        let edge = |v: f64| ((v / top - 0.25) / 0.5).clamp(0.0, 1.0);
        let column = |x: usize| (0..h).map(|y| self.ink[y * w + x]).fold(0.0, f64::max);
        let row = |y: usize| self.ink[y * w..][..w].iter().copied().fold(0.0, f64::max);
        let width: f64 = (0..w).map(|x| edge(column(x))).sum();
        let height: f64 = (0..h).map(|y| edge(row(y))).sum();

        let span = w as f64 / CELL as f64;
        let wide: Vec<Vec<f64>> = self
            .ink
            .chunks_exact(w)
            .map(|r| averages(r, span, CELL))
            .collect();
        let mut raw = [[0.0; CELL]; CELL];
        for x in 0..CELL {
            let col: Vec<f64> = wide.iter().map(|r| r[x]).collect();
            for (y, v) in averages(&col, h as f64 / CELL as f64, CELL)
                .into_iter()
                .enumerate()
            {
                raw[y][x] = v;
            }
        }
        // A light blur: a stroke half a cell off is still the same stroke.
        let at = |y: i32, x: i32| {
            let inside = |v: i32| (0..CELL as i32).contains(&v);
            if inside(y) && inside(x) {
                raw[y as usize][x as usize]
            } else {
                0.0
            }
        };
        let mut cell = [0.0; CELL * CELL];
        for (i, c) in cell.iter_mut().enumerate() {
            let (y, x) = ((i / CELL) as i32, (i % CELL) as i32);
            for (dy, ky) in [(-1, 1.0), (0, 2.0), (1, 1.0)] {
                for (dx, kx) in [(-1, 1.0), (0, 2.0), (1, 1.0)] {
                    *c += ky * kx * at(y + dy, x + dx);
                }
            }
        }
        let norm = cell.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
        cell.iter_mut().for_each(|v| *v /= norm);
        Shape {
            cell,
            ln_w: width.max(0.5).ln(),
            ln_h: height.max(0.5).ln(),
        }
    }
}

/// Every `n`-th so that at most `most` remain, spread over the whole list.
fn thinned<T>(v: Vec<T>, most: usize) -> Vec<T> {
    let step = v.len().div_ceil(most).max(1);
    v.into_iter().step_by(step).collect()
}

/// The best curve toward `side` and how much better than flat it fits a glyph.
fn measure(glyphs: &[Glyph], w: usize, side: BoundSide) -> Option<(Squeeze, f64)> {
    let from_free = |g: &Glyph| match side {
        BoundSide::Right => g.x / w as f64,
        BoundSide::Left => 1.0 - g.x / w as f64,
    };
    let (flat, bent): (Vec<&Glyph>, Vec<&Glyph>) = glyphs.iter().partition(|g| from_free(g) < FLAT);
    if flat.len() < MIN_ALPHABET || bent.len() < MIN_VOTERS {
        return None;
    }
    let alphabet: Vec<Vec<Shape>> = {
        let flat = thinned(flat, ALPHABET);
        (0..LAMBDAS)
            .map(|i| LAMBDA_FROM + LAMBDA_STEP * i as f64)
            .map(|l| flat.iter().map(|g| g.squeezed(l).shape()).collect())
            .collect()
    };
    let votes: Vec<(f64, [f64; LAMBDAS])> = thinned(bent, VOTERS)
        .into_iter()
        .map(|g| (from_free(g), votes(&g.shape(), &alphabet)))
        .collect();

    let fit = |start: f64, angle: f64| -> f64 {
        votes
            .iter()
            .map(|(u, v)| {
                let at = (lambda(start, angle, *u) - LAMBDA_FROM) / LAMBDA_STEP;
                let at = at.clamp(0.0, (LAMBDAS - 1) as f64 - 1e-9);
                let (i, f) = (at as usize, at.fract());
                v[i] * (1.0 - f) + v[i + 1] * f
            })
            .sum()
    };
    let flat_fit = fit(0.5, 0.0);
    let mut best = (0.5, 0.0, flat_fit);
    for s in 0..12 {
        let start = 0.3 + 0.05 * f64::from(s);
        for a in 1..=40 {
            let angle = (2.0 * f64::from(a)).to_radians();
            let v = fit(start, angle);
            if v > best.2 {
                best = (start, angle, v);
            }
        }
    }
    let squeeze = Squeeze {
        side,
        start: best.0,
        angle: best.1,
    };
    let room = SqueezeStep::new(squeeze, w).width() <= w as f64 * (1.0 + MAX_WIDENING);
    room.then_some((squeeze, (best.2 - flat_fit) / votes.len() as f64))
}

/// How well some letter fits `g` at every trial squeeze.
fn votes(g: &Shape, alphabet: &[Vec<Shape>]) -> [f64; LAMBDAS] {
    // Worse than this is the floor anyway.
    let hopeless = 2.0 * (100.0 / FLOOR).ln();
    std::array::from_fn(|i| {
        let mut off = hopeless;
        for r in &alphabet[i] {
            let size = ((g.ln_w - r.ln_w) / SIZE_SPREAD).powi(2)
                + ((g.ln_h - r.ln_h) / SIZE_SPREAD).powi(2);
            if size < off {
                let alike: f64 = g.cell.iter().zip(&r.cell).map(|(a, b)| a * b).sum();
                off = off.min(size + (1.0 - alike) / SHAPE_SPREAD);
            }
        }
        ((-off / 2.0).exp() + FLOOR).ln()
    })
}
