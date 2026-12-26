//! Page straightening without cropping: book fold (bend, then squeeze), rotation,
//! then trapezoid,
//! plus the map back to the pixels the page came from.
//!
//! **NOT a Tesseract transcode.** It composes [`crate::fold`], [`crate::squeeze`],
//! [`crate::deskew`] (whose leaves are byte-parity with leptonica) and
//! [`crate::rectify`]. Leptonica rotates on
//! a canvas of the page's own size, so text near an edge can leave it and is
//! lost, before the trapezoid step ever sees it. [`straighten`] first pads the
//! page by exactly what the rotation needs.
//!
//! The fold comes off first: its bend would otherwise be read as slope, and the
//! trapezoid step would tilt a page that is only curled.
//!
//! Every step is a no-op on a page that does not need it, and the order matters:
//! see `deskew_then_rectify_measures_near_zero_shear_on_a_purely_rotated_page`.

use crate::deskew::{deskew_general, rotate_am_gray};
use crate::fold::{detect_fold, flatten_fold, Fold, FoldStep};
use crate::rectify::{auto_rectify_traced, ShearStep};
use crate::shadow::lift_shadow;
use crate::squeeze::{detect_squeeze, lanczos3, widen, Squeeze, SqueezeStep};
use crate::turn::Turn;

/// Samples per box edge in [`Straightened::box_to_source`].
const EDGE_STEPS: usize = 8;

/// The rotation of one page: `angle` in radians about the centre of a canvas
/// padded by `pad`, of which `(left, top)` was trimmed again.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RotationStep {
    angle: f64,
    pad: (usize, usize),
    trimmed: (usize, usize),
    /// The rotation's pivot on the padded canvas.
    centre: (f64, f64),
}

/// Lanczos weights for a pixel's six neighbours, by where between two pixels
/// it lies.
struct LanczosTable(Vec<[f32; 6]>);

impl LanczosTable {
    const STEPS: usize = 1024;

    fn new() -> Self {
        let weights = |step: usize| {
            let f = step as f64 / Self::STEPS as f64;
            let k: [f64; 6] = std::array::from_fn(|i| lanczos3(f + 2.0 - i as f64));
            let sum: f64 = k.iter().sum();
            k.map(|v| (v / sum) as f32)
        };
        Self((0..=Self::STEPS).map(weights).collect())
    }

    /// The page's grey at `(x, y)`; `None` off the page.
    fn sample(&self, grey: &[u8], w: usize, h: usize, x: f64, y: f64) -> Option<u8> {
        let on = |v: f64, side: usize| (-0.5..=side as f64 - 0.5).contains(&v);
        if !on(x, w) || !on(y, h) {
            return None;
        }
        let at = |v: f64| {
            let low = v.floor();
            let step = ((v - low) * Self::STEPS as f64).round() as usize;
            (low as i64 - 2, &self.0[step])
        };
        let ((x0, kx), (y0, ky)) = (at(x), at(y));
        let cols: [usize; 6] =
            std::array::from_fn(|i| (x0 + i as i64).clamp(0, w as i64 - 1) as usize);
        let mut sum = 0.0f32;
        for (i, ky) in ky.iter().enumerate() {
            let row = (y0 + i as i64).clamp(0, h as i64 - 1) as usize * w;
            let line: f32 = cols
                .iter()
                .zip(kx)
                .map(|(&c, k)| k * f32::from(grey[row + c]))
                .sum();
            sum += ky * line;
        }
        Some(sum.round() as u8)
    }
}

/// A straightened page and how it was made.
#[derive(Debug, Clone, PartialEq)]
pub struct Straightened {
    /// The straightened grey page, row-major.
    pub grey: Vec<u8>,
    /// Its width; may exceed the source's.
    pub w: usize,
    /// Its height; may exceed the source's.
    pub h: usize,
    source: (usize, usize),
    /// How the page was turned before everything else.
    turn: Turn,
    /// The columns whose shadow was lifted.
    lit: Option<std::ops::Range<usize>>,
    fold: Option<FoldStep>,
    squeeze: Option<SqueezeStep>,
    rotation: Option<RotationStep>,
    shears: Vec<ShearStep>,
}

impl Straightened {
    /// Whether the shadow in the fold was lifted.
    #[must_use]
    pub fn lit(&self) -> bool {
        self.lit.is_some()
    }

    /// Whether a straightened point lies where the book's fold damaged the
    /// page: in its shadow, or where the paper bends.
    #[must_use]
    pub fn in_fold(&self, x: f64, y: f64) -> bool {
        let (x, _) = self.to_turned(x, y);
        let shaded = self
            .lit
            .as_ref()
            .is_some_and(|c| (c.start as f64..c.end as f64).contains(&x));
        shaded
            || self.fold().is_some_and(|f| f.bends_at(x))
            || self.squeeze.as_ref().is_some_and(|s| s.narrows_at(x))
    }

    /// The book fold that was taken out, with the side the page is bound on.
    #[must_use]
    pub fn fold(&self) -> Option<Fold> {
        self.fold.map(|s| s.fold)
    }

    /// The squeeze toward the binding that was taken out.
    #[must_use]
    pub fn squeeze(&self) -> Option<Squeeze> {
        self.squeeze.as_ref().map(|s| s.squeeze)
    }

    /// Whether the page was rotated.
    #[must_use]
    pub fn deskewed(&self) -> bool {
        self.rotation.is_some()
    }

    /// Whether the trapezoid correction ran.
    #[must_use]
    pub fn rectified(&self) -> bool {
        !self.shears.is_empty()
    }

    /// The source position of straightened point `(x, y)`. It can lie outside
    /// the source where the canvas was expanded.
    #[must_use]
    pub fn to_source(&self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = self.to_turned(x, y);
        self.turn.to_source(x, y, self.source.0, self.source.1)
    }

    /// How the page was turned before it was straightened.
    #[must_use]
    pub fn turn(&self) -> Turn {
        self.turn
    }

    /// The position on the turned page, before any straightening.
    fn to_turned(&self, x: f64, y: f64) -> (f64, f64) {
        let y = self.shears.iter().rev().fold(y, |y, s| s.to_source_y(x, y));
        let (x, y) = self.unrotate(x, y);
        // The squeeze counts column edges, a pixel's position its centre.
        let x = match &self.squeeze {
            Some(s) => s.to_source_x(x + 0.5) - 0.5,
            None => x,
        };
        (x, self.fold.map_or(y, |s| s.to_source_y(x, y)))
    }

    /// Whether any step ran, so `grey` holds the page.
    fn changed(&self) -> bool {
        self.lit() || self.moved()
    }

    /// Whether any step moved pixels.
    fn moved(&self) -> bool {
        self.fold.is_some() || self.squeeze.is_some() || self.deskewed() || self.rectified()
    }

    /// Draw the straightened page from the page before straightening, `w` by
    /// `h`: Lanczos at each pixel's place there, white where there is none.
    fn redraw(&self, source: &[u8], w: usize, h: usize) -> Vec<u8> {
        let kernel = LanczosTable::new();
        let mut out = vec![255u8; self.w * self.h];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let rows = self.h.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (i, part) in out.chunks_mut(rows * self.w).enumerate() {
                let kernel = &kernel;
                scope.spawn(move || {
                    for (j, row) in part.chunks_mut(self.w).enumerate() {
                        let y = (i * rows + j) as f64;
                        for (x, v) in row.iter_mut().enumerate() {
                            let (sx, sy) = self.to_turned(x as f64, y);
                            if let Some(ink) = kernel.sample(source, w, h, sx, sy) {
                                *v = ink;
                            }
                        }
                    }
                });
            }
        });
        out
    }

    /// Undo the rotation step.
    fn unrotate(&self, x: f64, y: f64) -> (f64, f64) {
        let Some(r) = self.rotation else {
            return (x, y);
        };
        let dx = x + r.trimmed.0 as f64 - r.centre.0;
        let dy = y + r.trimmed.1 as f64 - r.centre.1;
        let (sin, cos) = r.angle.sin_cos();
        (
            r.centre.0 + dx * cos + dy * sin - r.pad.0 as f64,
            r.centre.1 + dy * cos - dx * sin - r.pad.1 as f64,
        )
    }

    /// The smallest source box `[l, t, r, b]` holding a straightened box,
    /// rounded outward and clamped to the source page.
    #[must_use]
    pub fn box_to_source(&self, [l, t, r, b]: [f64; 4]) -> [u32; 4] {
        // Along every edge, not only the corners: a fold or a repeated shear
        // maps a straight edge to a curve that can bulge past them.
        let edge = |i: usize| {
            let f = i as f64 / EDGE_STEPS as f64;
            let (x, y) = (l + (r - l) * f, t + (b - t) * f);
            [(x, t), (x, b), (l, y), (r, y)]
        };
        let c: Vec<(f64, f64)> = (0..=EDGE_STEPS)
            .flat_map(edge)
            .map(|(x, y)| self.to_source(x, y))
            .collect();
        let over = |f: fn(f64, f64) -> f64, axis: fn(&(f64, f64)) -> f64| {
            c.iter().map(axis).reduce(f).unwrap_or(0.0)
        };
        let (w, h) = (self.source.0 as f64, self.source.1 as f64);
        [
            over(f64::min, |p| p.0).floor().clamp(0.0, w) as u32,
            over(f64::min, |p| p.1).floor().clamp(0.0, h) as u32,
            over(f64::max, |p| p.0).ceil().clamp(0.0, w) as u32,
            over(f64::max, |p| p.1).ceil().clamp(0.0, h) as u32,
        ]
    }
}

/// Straighten a page: rotation when `deskew`; the fold's shadow and bend
/// and squeeze (first) and trapezoid (last) when `rectify`. `None` when nothing
/// changed, so the caller keeps its own buffer.
///
/// Every step measures the page the steps before it left behind, but the result
/// is drawn once from the page as it came in, with Lanczos. Drawing step upon
/// step blurred the letters up to four times.
#[must_use]
pub fn straighten(
    grey: &[u8],
    w: usize,
    h: usize,
    deskew: bool,
    rectify: bool,
) -> Option<Straightened> {
    let mut page = Straightened {
        grey: Vec::new(),
        w,
        h,
        source: (w, h),
        turn: Turn::None,
        lit: None,
        fold: None,
        squeeze: None,
        rotation: None,
        shears: Vec::new(),
    };
    // The page the steps start from, when its shadow was lifted.
    let mut lifted = None;
    if rectify {
        if let Some(out) = lift_shadow(grey, w, h) {
            lifted = Some(out.grey.clone());
            page.grey = out.grey;
            page.lit = Some(out.columns);
        }
        let input = if page.lit.is_some() { &page.grey } else { grey };
        if let Some(fold) = detect_fold(input, w, h) {
            let (out, oh, step) = flatten_fold(input, fold);
            page.grey = out;
            page.h = oh;
            page.fold = Some(step);
        }
        let input = if page.changed() { &page.grey } else { grey };
        let side = page.fold().map(|f| f.side);
        if let Some(squeeze) = detect_squeeze(input, page.w, page.h, side) {
            let (out, ow, step) = widen(input, page.w, page.h, squeeze);
            page.grey = out;
            page.w = ow;
            page.squeeze = Some(step);
        }
    }
    if deskew {
        let input = if page.changed() { &page.grey } else { grey };
        if let Some((out, ow, oh, step)) = rotate_uncropped(input, page.w, page.h) {
            page.grey = out;
            (page.w, page.h) = (ow, oh);
            page.rotation = Some(step);
        }
    }
    if rectify {
        let input = if page.changed() { &page.grey } else { grey };
        if let Some((out, oh, shears)) = auto_rectify_traced(input, page.w, page.h) {
            page.grey = out;
            page.h = oh;
            page.shears = shears;
        }
    }
    if page.moved() {
        page.grey = match lifted {
            Some(source) => page.redraw(&source, w, h),
            None => page.redraw(grey, w, h),
        };
    }
    page.changed().then_some(page)
}

/// Turn a page the right way up, then [`straighten`] it fully. `None` when
/// nothing changed.
#[must_use]
pub fn straighten_turned(grey: &[u8], w: usize, h: usize, turn: Turn) -> Option<Straightened> {
    if turn == Turn::None {
        return straighten(grey, w, h, true, true);
    }
    let (turned, tw, th) = turn.apply(grey, w, h);
    let page = straighten(&turned, tw, th, true, true).unwrap_or(Straightened {
        grey: turned,
        w: tw,
        h: th,
        source: (w, h),
        turn,
        lit: None,
        fold: None,
        squeeze: None,
        rotation: None,
        shears: Vec::new(),
    });
    Some(Straightened {
        source: (w, h),
        turn,
        ..page
    })
}

/// The least rotation worth redrawing a page for, in pixels along its longer
/// side. leptonica's angle is off by about that much: ten straight pages of 512
/// by 720 were turned by one or two pixels.
const MIN_ROTATION: f64 = 2.5;

/// Detect the skew as leptonica does and rotate on a canvas large enough to
/// hold every source pixel. Blank padding is trimmed again, never the page's
/// own margin.
fn rotate_uncropped(
    grey: &[u8],
    w: usize,
    h: usize,
) -> Option<(Vec<u8>, usize, usize, RotationStep)> {
    let detected = deskew_general(grey, w, h, 0, 0.0, 0.0, 0, 0)?;
    if detected.grey == grey {
        return None;
    }
    let angle = (std::f64::consts::PI / 180.0) as f32 * detected.angle;
    let (sin, cos) = f64::from(angle).sin_cos();
    let (wf, hf) = (w as f64, h as f64);
    if wf.max(hf) * sin.abs() < MIN_ROTATION {
        return None;
    }
    let pad_for = |grown: f64, side: f64| ((grown - side) / 2.0).max(0.0).ceil() as usize + 2;
    let px = pad_for(wf * cos.abs() + hf * sin.abs(), wf);
    let py = pad_for(hf * cos.abs() + wf * sin.abs(), hf);
    let (cw, ch) = (w + 2 * px, h + 2 * py);

    let mut canvas = vec![255u8; cw * ch];
    for y in 0..h {
        let at = (y + py) * cw + px;
        canvas[at..at + w].copy_from_slice(&grey[y * w..(y + 1) * w]);
    }
    let rotated = rotate_am_gray(&canvas, cw, ch, angle, 255);

    let row_blank = |y: usize| rotated[y * cw..(y + 1) * cw].iter().all(|&v| v == 255);
    let col_blank = |x: usize| (0..ch).all(|y| rotated[y * cw + x] == 255);
    let top = (0..py).take_while(|&y| row_blank(y)).count();
    let bottom = ch - (0..py).take_while(|&i| row_blank(ch - 1 - i)).count();
    let left = (0..px).take_while(|&x| col_blank(x)).count();
    let right = cw - (0..px).take_while(|&i| col_blank(cw - 1 - i)).count();
    let out = (top..bottom)
        .flat_map(|y| &rotated[y * cw + left..y * cw + right])
        .copied()
        .collect();
    let step = RotationStep {
        angle: f64::from(angle),
        pad: (px, py),
        trimmed: (left, top),
        centre: ((cw / 2) as f64, (ch / 2) as f64),
    };
    Some((out, right - left, bottom - top, step))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deskew::auto_deskew;
    use crate::rectify::{rectify_grey, ShearRamp};

    /// Rows of hollow glyph-sized boxes inside `margin`.
    fn text_page(w: usize, h: usize, margin: usize) -> Vec<u8> {
        let mut page = vec![255u8; w * h];
        for top in (margin..h - margin - 12).step_by(26) {
            for left in (margin..w - margin - 8).step_by(13) {
                for y in top..top + 12 {
                    for x in left..left + 8 {
                        if y < top + 2 || y >= top + 10 || x < left + 2 || x >= left + 6 {
                            page[y * w + x] = 0;
                        }
                    }
                }
            }
        }
        page
    }

    /// `page` tilted by `deg` on a canvas that keeps all of it, then cut back
    /// to its ink: a scan whose text reaches the edges.
    fn tilted_tight(page: &[u8], w: usize, h: usize, deg: f32) -> (Vec<u8>, usize, usize) {
        let pad = 60;
        let (cw, ch) = (w + 2 * pad, h + 2 * pad);
        let mut canvas = vec![255u8; cw * ch];
        for y in 0..h {
            let at = (y + pad) * cw + pad;
            canvas[at..at + w].copy_from_slice(&page[y * w..(y + 1) * w]);
        }
        let r = rotate_am_gray(&canvas, cw, ch, deg.to_radians(), 255);
        let ink = |x: usize, y: usize| r[y * cw + x] < 255;
        let xs: Vec<usize> = (0..cw).filter(|&x| (0..ch).any(|y| ink(x, y))).collect();
        let ys: Vec<usize> = (0..ch).filter(|&y| (0..cw).any(|x| ink(x, y))).collect();
        let (l, rt, t, b) = (xs[0], xs[xs.len() - 1] + 1, ys[0], ys[ys.len() - 1] + 1);
        let out = (t..b).flat_map(|y| r[y * cw + l..y * cw + rt].to_vec());
        (out.collect(), rt - l, b - t)
    }

    fn ink_mass(grey: &[u8]) -> f64 {
        grey.iter().map(|&v| f64::from(255 - v)).sum()
    }

    /// Share of dark straightened pixels whose source position has no ink
    /// within one pixel.
    fn misplaced(page: &Straightened, source: &[u8], w: usize, h: usize) -> f64 {
        let (mut dark, mut wrong) = (0u32, 0u32);
        for y in 0..page.h {
            for x in 0..page.w {
                if page.grey[y * page.w + x] > 60 {
                    continue;
                }
                dark += 1;
                let (sx, sy) = page.to_source(x as f64, y as f64);
                let (sx, sy) = (sx.round() as i64, sy.round() as i64);
                let hit = (-1..=1).any(|dy| {
                    (-1..=1).any(|dx| {
                        let (px, py) = (sx + dx, sy + dy);
                        (0..w as i64).contains(&px)
                            && (0..h as i64).contains(&py)
                            && source[py as usize * w + px as usize] < 128
                    })
                });
                wrong += u32::from(!hit);
            }
        }
        assert!(dark > 1000, "the fixture must hold ink");
        f64::from(wrong) / f64::from(dark)
    }

    /// A close photo: the tilted page fills the frame, so text sits in the
    /// frame's corners. (A page whose whole outline is in the frame rotates
    /// back into it and loses nothing.)
    #[test]
    fn deskew_keeps_the_ink_a_same_size_canvas_drops() {
        let (bw, bh, w, h) = (600, 480, 420, 300);
        let big = rotate_am_gray(&text_page(bw, bh, 4), bw, bh, 4.0_f32.to_radians(), 255);
        let scan: Vec<u8> = (90..90 + h)
            .flat_map(|y| big[y * bw + 90..y * bw + 90 + w].to_vec())
            .collect();
        let kept = straighten(&scan, w, h, true, false).expect("tilted");
        let all = ink_mass(&scan);
        let same_size = ink_mass(&auto_deskew(&scan, w, h).0) / all;
        let held = ink_mass(&kept.grey) / all;
        // Anti-vacuity: the same-size canvas does lose text on this page.
        assert!(same_size < 0.98, "the same-size canvas kept {same_size:.4}");
        assert!(held > 0.995, "only {held:.4} of the ink survived");
    }

    #[test]
    fn a_page_with_room_keeps_its_size() {
        let page = text_page(420, 300, 50);
        let scan = rotate_am_gray(&page, 420, 300, 3.0_f32.to_radians(), 255);
        let got = straighten(&scan, 420, 300, true, false).expect("tilted");
        assert_eq!((got.w, got.h), (420, 300));
    }

    /// Root mean square difference of two pages of one size.
    fn difference(a: &[u8], b: &[u8]) -> f64 {
        let sum: f64 = a
            .iter()
            .zip(b)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        (sum / a.len() as f64).sqrt()
    }

    /// Drawn once with Lanczos, a tilted page comes back closer to the page it
    /// was than leptonica's rotation brings it.
    #[test]
    fn a_straightened_page_is_sharper_than_leptonicas() {
        // Drawn at three times the size and tilted there, so the scan itself is
        // not the blurred thing.
        let big = text_page(1260, 900, 150);
        let small = |p: &[u8]| -> Vec<u8> {
            let at = |x: usize, y: usize| {
                let s: u32 = (0..9)
                    .map(|i| u32::from(p[(y * 3 + i / 3) * 1260 + x * 3 + i % 3]))
                    .sum();
                (s / 9) as u8
            };
            (0..300 * 420).map(|i| at(i % 420, i / 420)).collect()
        };
        let scan = small(&rotate_am_gray(&big, 1260, 900, 3.0_f32.to_radians(), 255));
        let got = straighten(&scan, 420, 300, true, false).expect("tilted");
        assert_eq!((got.w, got.h), (420, 300));
        let (want, old) = (small(&big), auto_deskew(&scan, 420, 300).0);
        let (new, old) = (difference(&got.grey, &want), difference(&old, &want));
        assert!(new < 0.9 * old, "new {new:.1}, leptonica's {old:.1}");
    }

    #[test]
    fn boxes_map_back_onto_the_source_ink_through_both_steps() {
        let (scan, w, h) = tilted_tight(&text_page(420, 300, 4), 420, 300, 4.0);
        let rotated = straighten(&scan, w, h, true, false).expect("tilted");
        assert!(rotated.deskewed());
        assert!(misplaced(&rotated, &scan, w, h) < 0.01);

        let ramp = ShearRamp {
            m0: 0.03,
            m1: 0.0003,
        };
        let (key, kh) = rectify_grey(&text_page(420, 300, 20), 420, 300, &ramp);
        let sheared = straighten(&key, 420, kh, false, true).expect("keystoned");
        assert!(sheared.rectified());
        assert!(misplaced(&sheared, &key, 420, kh) < 0.01);

        let both = straighten(&key, 420, kh, true, true).expect("keystoned");
        assert!(misplaced(&both, &key, 420, kh) < 0.01);
    }

    /// A wide line over a fold that is then rotated: the mapped bottom edge
    /// bulges below both mapped corners.
    #[test]
    fn a_box_holds_its_whole_edge_not_only_its_corners() {
        let blank = [255; 400 * 300];
        let page = Straightened {
            grey: blank.to_vec(),
            w: 400,
            h: 300,
            source: (400, 300),
            turn: Turn::None,
            lit: None,
            fold: Some(flatten_fold(&blank, Fold::for_test(400, 300, -60.0)).2),
            squeeze: None,
            rotation: Some(RotationStep {
                angle: -0.1,
                pad: (0, 0),
                trimmed: (0, 0),
                centre: (200.0, 150.0),
            }),
            shears: Vec::new(),
        };
        let bottom = |x: u32| page.to_source(f64::from(x), 160.0).1;
        let deepest = (20..=390).map(bottom).fold(f64::MIN, f64::max);
        assert!(deepest > bottom(20).max(bottom(390)) + 3.0, "must bulge");
        let [_, _, _, b] = page.box_to_source([20.0, 140.0, 390.0, 160.0]);
        assert!(f64::from(b) + 1.0 >= deepest, "{b} cuts off {deepest}");
    }

    #[test]
    fn the_damaged_part_is_where_the_fold_is() {
        let mut page = Straightened {
            grey: vec![255; 400 * 300],
            w: 400,
            h: 300,
            source: (400, 300),
            turn: Turn::None,
            lit: Some(330..400),
            fold: None,
            squeeze: None,
            rotation: None,
            shears: Vec::new(),
        };
        assert!(page.in_fold(350.0, 10.0) && !page.in_fold(320.0, 10.0));
        page.lit = None;
        assert!(!page.in_fold(399.0, 10.0), "no fold, no damage");
        page.fold = Some(flatten_fold(&page.grey, Fold::for_test(400, 300, 40.0)).2);
        assert!(page.in_fold(390.0, 100.0) && !page.in_fold(210.0, 100.0));
    }

    #[test]
    fn nothing_to_straighten_is_none() {
        assert_eq!(straighten(&[255; 420 * 300], 420, 300, true, true), None);
        let (scan, w, h) = tilted_tight(&text_page(420, 300, 4), 420, 300, 4.0);
        assert_eq!(straighten(&scan, w, h, false, false), None);
        // A straight page has no trapezoid to correct.
        assert_eq!(
            straighten(&text_page(420, 300, 30), 420, 300, false, true),
            None
        );
    }

    /// leptonica turned these straight pages by a pixel or two.
    #[test]
    fn a_straight_page_is_not_redrawn() {
        let pages = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/pages");
        for n in ["page_01.pgm", "page_10.pgm"] {
            let bytes = std::fs::read(pages.join(n)).expect("fixture");
            let (grey, w, h) = crate::image_input::parse_pgm(&bytes).expect("PGM");
            assert!(straighten(&grey, w, h, true, true).is_none(), "{n}");
        }
    }
}
