//! Page rectification — a NEW, consumer-side preprocessing addition, **NOT a
//! Tesseract transcode** (same "not a parity claim" footing as
//! `crate::structured`'s `doc.v1` / table reconstruction). No leptonica or
//! libtesseract function does this: `pixFindSkew`/`pixRotate` (the
//! documented, still-unbuilt "deskew wave" — see this crate's own
//! `CLAUDE.md`) only correct a single whole-page ROTATION angle. This module
//! corrects a DIFFERENT, more common failure mode for a phone-photographed
//! page: **keystone/trapezoid distortion**, where the camera wasn't square-on
//! to the page, so text lines fan out or converge instead of merely being
//! uniformly rotated — the "cushion and trapezoid" case a real repro
//! surfaced (every wide line's last word or two silently clipped, because the
//! row crop's ink boundary — real ink, correctly detected — sat outside what
//! a horizontal reading of the line would expect).
//!
//! ## The idea
//!
//! A page with pure ROTATIONAL skew has every row's baseline slope roughly
//! EQUAL (they're all parallel, just uniformly tilted). A page with
//! KEYSTONE/trapezoid distortion instead has the slope vary systematically
//! with a row's height on the page (rows near the "far" edge of the keystone
//! are compressed and tilted one way, rows near the "near" edge the other
//! way, or slope walks monotonically top-to-bottom) — the classic
//! photographed-page signature. [`fit_shear_ramp`] fits `slope(y) = m0 +
//! m1·y` (least squares, `y` in the same page-up space the row baselines
//! already live in) over the harvested per-row slopes; `m0` is the
//! (removable) constant rotation component, `m1` is the keystone component.
//!
//! **This needs [`crate::segment::segment_rows_independent`], NOT
//! [`crate::segment::segment_rows_with_mode`].** The latter — what recognition
//! actually uses — deliberately forces every row in a block onto ONE shared
//! gradient (`fit_parallel_rows`, real Tesseract's own assumption that a
//! rotated-but-flat page's lines stay mutually parallel); its `line_m()` is
//! IDENTICAL for every row by construction, so it can only ever measure
//! `m0`, never `m1` — a real dead end this module hit once (every synthetic
//! trapezoid fixture measured `m1 = 0` exactly, because every row reported
//! the identical forced-parallel slope no matter its height).
//! `segment_rows_independent` stops one step earlier, at
//! `make_initial_textrows`, where each row still carries its own independent
//! LMS line fit — see `crate::segment`'s module docs for the full story.
//!
//! [`rectify_grey`] then applies a vertical SHEAR-RAMP correction — NOT a
//! full 4-point projective homography (no corner/edge detector exists here,
//! and one isn't needed for THIS symptom): for each output pixel, sample the
//! source shifted vertically by `-slope(y)·(x - center)`, where `slope` is
//! evaluated at that output row's own page-up height. This is a first-order
//! (small-angle) approximation — it corrects the vertical drift that causes
//! truncation and non-horizontal text, not horizontal foreshortening — but
//! it is simple, local, invertible without solving an implicit system, and
//! directly fixes the observed symptom using data the pipeline already
//! computes. See [`rectify_grey`]'s doc comment for the exact derivation.
//!
//! ## What this does NOT do
//!
//! - No lens/pincushion ("cushion") distortion correction — that needs
//!   camera calibration data (focal length, radial distortion coefficients)
//!   this crate has no way to obtain from a single uploaded image. Out of
//!   scope; not attempted.
//! - No horizontal perspective foreshortening correction (only vertical
//!   shear) — a full projective correction would need page-corner detection,
//!   which this module does not implement.
//! - No claim of matching any Tesseract/leptonica function's output —
//!   there is no oracle for this feature (real Tesseract doesn't have one
//!   either). Validated instead by synthetic before/after OCR-accuracy
//!   recovery tests (see the `tests` module).

use crate::segment::segment_rows_independent;

/// One recognized row's fitted baseline slope + its approximate vertical
/// center — the raw signal [`fit_shear_ramp`] regresses over. `y_center` is
/// in the same page-up (y=0 at image bottom) space `crate::textline::ToRow`
/// uses throughout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowShear {
    /// The row's approximate vertical center, page-up space.
    pub y_center: f32,
    /// The row's independently-fitted baseline slope — 0 is perfectly
    /// horizontal. From [`crate::segment::segment_rows_independent`], NOT
    /// [`crate::segment::segment_rows_with_mode`]: the latter (what recognition uses)
    /// deliberately forces every row in a block onto ONE shared slope
    /// (`fit_parallel_rows`, real Tesseract's own assumption that a rotated
    /// page's lines stay mutually parallel) — a page-wide constant carries no
    /// row-to-row variation, so it can only ever measure rotation, never a
    /// trapezoid's height-dependent tilt. See `crate::segment`'s module docs.
    pub slope: f32,
    /// How much text the row holds: its glyph count.
    pub weight: f32,
}

/// Minimum blobs a row must carry to contribute a shear sample — mirrors
/// [`crate::lstm_recognizer::LstmRecognizer::makerow_row_crops`]'s own
/// `row.blobs.is_empty()` skip, tightened slightly: a 1-2 blob row's fitted
/// slope is dominated by noise (a meaningful independent LMS line fit needs
/// several points), so it would inject spurious signal into the page-wide
/// regression rather than a real recognizable text line's.
const MIN_ROW_BLOBS: usize = 3;

/// Harvest one [`RowShear`] per recognizable row via
/// [`segment_rows_independent`] — each row's OWN independent baseline fit,
/// taken BEFORE real Tesseract's `fit_parallel_rows` step would force it onto
/// one page-wide value (see [`RowShear::slope`]'s doc for why that step is
/// deliberately skipped here). Rows with fewer than [`MIN_ROW_BLOBS`] blobs
/// are skipped (too little signal for a trustworthy slope).
#[must_use]
pub fn detect_row_shears(grey: &[u8], w: usize, h: usize) -> Vec<RowShear> {
    let block = segment_rows_independent(grey, w, h);
    block
        .rows
        .iter()
        .filter(|row| row.blobs.len() >= MIN_ROW_BLOBS)
        .map(|row| RowShear {
            y_center: (row.min_y() + row.max_y()) / 2.0,
            slope: row.line_m(),
            weight: row.blobs.len() as f32,
        })
        .collect()
}

/// A fitted `slope(y) = m0 + m1·y` model over a page's row baselines.
/// `m0` is the page's overall (height-independent) tilt — a pure rotation
/// component. `m1` is how much that tilt changes per unit of page height —
/// zero for pure rotation (or a perfectly flat page), non-zero for
/// keystone/trapezoid distortion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShearRamp {
    /// Constant term (the slope at `y = 0`).
    pub m0: f32,
    /// Linear term (slope change per unit of page-up `y`).
    pub m1: f32,
}

impl ShearRamp {
    /// The fitted slope at page-up height `y`.
    #[must_use]
    pub fn at(&self, y: f32) -> f32 {
        self.m0 + self.m1 * y
    }

    /// `true` when this ramp is large enough over a page of height `h` to be
    /// worth correcting — `m0` past roughly half a degree (`tan(0.5°) ≈
    /// 0.0087`) OR the slope swings by more than that same amount across the
    /// full page height (`|m1| * h`). Below this, [`rectify_grey`] would only
    /// add resampling noise to an already-acceptable page — the common case,
    /// which must stay a safe no-op.
    #[must_use]
    pub fn is_significant(&self, h: usize) -> bool {
        const MIN_SLOPE: f32 = 0.0087;
        self.m0.abs() > MIN_SLOPE || (self.m1.abs() * h as f32) > MIN_SLOPE
    }

    /// Whether the ramp moves the ends of some line on a page of this size
    /// apart by at least [`MIN_DRIFT`].
    fn is_measurable(&self, w: usize, h: usize) -> bool {
        self.at(0.0).abs().max(self.at(h as f32).abs()) * w as f32 >= MIN_DRIFT
    }
}

/// The least drift, in pixels from one end of a line to the other, that is
/// believed. A baseline is known to a pixel or two, so on a narrow page noise
/// looks like a tilt: a straight block 128 pixels wide was sheared by three, and
/// its wrong characters went from 0.6 to 17 %. Only matters below 575 pixels;
/// on wider pages [`ShearRamp::is_significant`] asks for more.
const MIN_DRIFT: f32 = 5.0;

/// Fewest rows that may show a trapezoid; fewer can only show a common tilt.
const MIN_RAMP_ROWS: usize = 5;

/// Robust fit of `slope(y) = m0 + m1·y` over `shears`, each row counted by its
/// [`RowShear::weight`]. `None` when there are no rows, or when the fit does not
/// straighten the bulk of the text.
///
/// A slanted stamp or signature is a few rows with a large slope of their own.
/// A least-squares fit is dragged along by them and tilts the page's straight
/// text (measured: a 25 degree stamp under seven clean lines left three of them
/// readable). So `m1` is the weighted median over all pairs of rows, `m0` the
/// weighted median of what remains (Theil-Sen), and the ramp must at least halve
/// the typical row's slope to be believed.
///
/// A single-row page returns `Some(ShearRamp{m0: that row's slope, m1: 0.0})`:
/// no height variation is observable from one row, but its tilt is.
#[must_use]
pub fn fit_shear_ramp(shears: &[RowShear]) -> Option<ShearRamp> {
    if shears.is_empty() {
        return None;
    }
    let pairs = shears.iter().enumerate().flat_map(|(i, a)| {
        shears[i + 1..].iter().filter_map(move |b| {
            let dy = b.y_center - a.y_center;
            (dy.abs() > 1.0).then(|| ((b.slope - a.slope) / dy, a.weight * b.weight * dy.abs()))
        })
    });
    // Through three or four rows a sloping line fits whatever they say.
    let m1 = if shears.len() < MIN_RAMP_ROWS {
        0.0
    } else {
        weighted_median(pairs).unwrap_or(0.0)
    };
    let rest = shears.iter().map(|s| (s.slope - m1 * s.y_center, s.weight));
    let m0 = weighted_median(rest)?;
    let ramp = ShearRamp { m0, m1 };
    let typical = |residual: &dyn Fn(&RowShear) -> f32| {
        weighted_median(shears.iter().map(|s| (residual(s).abs(), s.weight))).unwrap_or(0.0)
    };
    let before = typical(&|s| s.slope);
    let after = typical(&|s| s.slope - ramp.at(s.y_center));
    (after <= 0.5 * before).then_some(ramp)
}

/// The value at which half the total weight is reached.
fn weighted_median(values: impl Iterator<Item = (f32, f32)>) -> Option<f32> {
    let mut v: Vec<(f32, f32)> = values.collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = v.iter().map(|x| x.1).sum::<f32>() / 2.0;
    let mut seen = 0.0;
    v.iter()
        .find(|x| {
            seen += x.1;
            seen >= half
        })
        .map(|x| x.0)
}

/// Sample one output pixel under the shear-ramp map, or `None` when the
/// computed source position falls outside `[0, h-1]` — i.e. genuinely no
/// source data exists there (as opposed to clamping, which would fabricate
/// a duplicate of the nearest edge row). `y_out_old` is the SAME-SIZE
/// (unpadded) output row index — negative or `>= h` are valid inputs (the
/// caller may be sampling into a padded/expanded canvas); `cx` is `w/2.0`,
/// passed in so callers computing it once don't repeat the division per row.
///
/// ## Derivation
///
/// A row with local slope `m` at page-up height `y0` satisfies (in the
/// SOURCE/observed image) `observed_y_pageup(x) ≈ y0 + m·(x - cx)` — this is
/// exactly `ToRow::line_m`/`parallel_c`'s fitted line, reparametrized around
/// the page's horizontal center. To recover the TRUE (horizontal) content at
/// output position `(x_out, y_out)`, invert this — using the output row's
/// OWN page-up height as a first-order stand-in for the (unknown until
/// inverted) observed height when evaluating `m`, a safe approximation
/// because row-to-row spacing is normally far larger than the shear-induced
/// within-row height drift for a "typical photographed page" (as opposed to
/// an extreme, near-90° keystone):
///
/// ```text
/// true_y_pageup = h - 1 - y_out
/// m             = ramp.at(true_y_pageup)
/// src_y_raster  = y_out - m · (x_out - w/2)      // ← the sampling position
/// src_x_raster  = x_out                           // no horizontal change
/// ```
///
/// (Sanity check: `h=100`, a row truly horizontal at page-up `y=50` with
/// `m=0.1` observes at `x=cx+50` as page-up `55` → raster `44`; the formula
/// gives `src_y = 49 - 0.1·50 = 44`. ✓)
///
/// `src_y_raster` is rounded to the nearest source row (nearest-neighbour —
/// no bilinear interpolation in this first version; OCR accuracy, not
/// visual smoothness, is the target metric, and nearest-neighbour cannot
/// systematically bias a least-squares-fit correction, only add minor
/// per-pixel jitter). `src_x` is never adjusted (this is a vertical-shear-
/// only correction — see the module docs for what is deliberately NOT
/// attempted).
fn shear_sample(
    grey: &[u8],
    w: usize,
    h: usize,
    ramp: &ShearRamp,
    cx: f32,
    y_out_old: i64,
    x_out: usize,
) -> Option<u8> {
    let true_y_pageup = (h - 1) as f32 - y_out_old as f32;
    let m = ramp.at(true_y_pageup);
    let src_y_f = y_out_old as f32 - m * (x_out as f32 - cx);
    if !(-0.5..=(h - 1) as f32 + 0.5).contains(&src_y_f) {
        return None;
    }
    let src_y = src_y_f.round().clamp(0.0, (h - 1) as f32) as usize;
    Some(grey[src_y * w + x_out])
}

/// Same-size shear application — no canvas growth, background (255) where
/// [`shear_sample`] finds nothing. Used ONLY by the round-trip test fixture
/// ([`tests::synthetic_sheared_page`]) to simulate how a REAL camera "loses"
/// content that shears past the frame edge (never captured in the first
/// place) — a fundamentally different situation from [`rectify_grey`]'s job
/// (recover content that WAS captured but the correction would otherwise
/// push outside a fixed-size canvas), which is why production code must
/// never call this instead of [`rectify_grey`].
#[cfg(test)]
fn shear_same_size(grey: &[u8], w: usize, h: usize, ramp: &ShearRamp) -> Vec<u8> {
    let cx = w as f32 / 2.0;
    let mut out = vec![255u8; w * h];
    for y_out in 0..h {
        for x_out in 0..w {
            if let Some(v) = shear_sample(grey, w, h, ramp, cx, y_out as i64, x_out) {
                out[y_out * w + x_out] = v;
            }
        }
    }
    out
}

/// The vertical padding [`rectify_grey`] needs so that EVERY source pixel
/// `(x, y)` for `x ∈ [0, w)`, `y ∈ [0, h-1]` is reachable by SOME
/// `y_out_old ∈ [-margin, h-1+margin]` — i.e. no genuinely-captured content
/// is lost.
///
/// Naively bounding this by `max(|ramp.at(0)|, |ramp.at(h-1)|) · w/2` (this
/// function's first version) is WRONG whenever `m1 ≠ 0`: [`shear_sample`]
/// evaluates `ramp.at(...)` at the OUTPUT coordinate `y_out_old`, and once
/// `y_out_old` is pushed outside `[0, h-1]` — which is the whole point of the
/// padding — that evaluation point moves too. The required displacement and
/// the slope used to compute it are mutually dependent, not two independent
/// quantities you can multiply (caught by codex review on the first version:
/// for `w=400, h=300, m0=0.04, m1=0.0004`, the old formula gave `margin=32`,
/// but source pixel `(x=0, y=0)` actually needs `y_out_old ≈ -34.7` to be
/// recovered — genuinely outside that margin, silently re-losing the exact
/// content this whole mechanism exists to keep).
///
/// The correct closed form comes from actually solving [`shear_sample`]'s
/// linear map for `y_out_old` given a target `src_y_f` and column offset
/// `dx = x_out - cx`:
///
/// ```text
/// src_y_f = y_out_old·(1 + m1·dx) - dx·(m0 + m1·(h-1))
///         = A(dx)·y_out_old - B(dx)
/// ⇒ y_out_old = (src_y_f + B(dx)) / A(dx)
/// ```
///
/// Evaluated at the four corners of the `(dx, src_y_f)` rectangle —
/// `dx ∈ {-cx, +cx}` (the page's horizontal extremes) × `src_y_f ∈ {0, h-1}`
/// (the source's full vertical extent) — bounds the `y_out_old` range that
/// must be covered; the margin is however far that range reaches past the
/// un-padded `[0, h-1]`.
///
/// ## Why corner evaluation needs `A(dx)` bounded away from zero
///
/// `y_out_old = (src + B(dx))/A(dx)` is a RATIONAL function of `dx`, so its
/// extremes sit at the interval endpoints only while `A(dx)` keeps away from
/// zero. If `A` reaches zero anywhere in `dx ∈ [-cx, cx]` the map is
/// genuinely unbounded over the page and NO finite margin recovers every
/// pixel — corner evaluation would report a small (even zero) margin that is
/// simply wrong. A second codex review caught the first version silently
/// doing exactly that: it `continue`d past a degenerate corner and claimed to
/// "rely on the hard cap", but [`rectify_grey`]'s cap is `.min(h)` — it
/// LOWERS an over-large margin and cannot RAISE a spuriously-small one. For
/// `w=400, h=300, m0≈1.49249, m1=-0.005`: `A(+200) = 0` is skipped, the
/// surviving corner yields margin `0`, yet a captured pixel at `x=399` needs
/// `y_out_old ≈ -99.9` — dropped.
///
/// `A(dx) = 1 + m1·dx` is LINEAR, so it approaches or crosses zero somewhere
/// in `[-cx, cx]` iff its two endpoint values straddle zero or either
/// endpoint is itself near zero — checking both endpoints is therefore
/// necessary AND sufficient. In that regime this function returns `h`, the
/// same value [`rectify_grey`]'s cap would clamp to: pad maximally rather
/// than compute a bogus small margin. Such a ramp is far past this module's
/// small-angle premise (see the module docs) — a degenerate/noisy fit, not a
/// real photographed page — so maximal padding plus the existing
/// trim-to-content pass is the honest response, not a silent crop.
#[must_use]
fn required_margin(ramp: &ShearRamp, w: usize, h: usize) -> usize {
    if h == 0 {
        return 0;
    }
    let cx = w as f32 / 2.0;
    let h1 = (h - 1) as f32;

    // Degeneracy check across the WHOLE dx interval (see the doc comment):
    // A is linear, so its endpoint values fully characterise whether it
    // nears/crosses zero anywhere between them.
    const A_MIN: f32 = 1e-4;
    let a_neg = 1.0 + ramp.m1 * -cx;
    let a_pos = 1.0 + ramp.m1 * cx;
    if a_neg.abs() < A_MIN || a_pos.abs() < A_MIN || (a_neg < 0.0) != (a_pos < 0.0) {
        return h;
    }

    let mut lo = 0.0f32; // the un-padded canvas already covers [0, h-1]
    let mut hi = h1;
    for (dx, a) in [(-cx, a_neg), (cx, a_pos)] {
        let b = dx * (ramp.m0 + ramp.m1 * h1);
        for &src in &[0.0f32, h1] {
            let y_out_old = (src + b) / a;
            lo = lo.min(y_out_old);
            hi = hi.max(y_out_old);
        }
    }
    let margin_low = (-lo).max(0.0).ceil();
    let margin_high = (hi - h1).max(0.0).ceil();
    margin_low.max(margin_high) as usize
}

/// Apply a vertical shear-ramp correction to `grey` (`w × h`, row-major),
/// returning `(new_grey, new_h)` — width is never changed (this is a
/// vertical-only correction), but height MAY GROW: a shear that pushes
/// genuinely-captured content past the original `[0, h-1]` rows would
/// otherwise be lost (or, with naive clamping, smeared — duplicating the
/// nearest edge row) instead of recovered. See [`shear_sample`]'s doc for the
/// per-pixel derivation.
///
/// ## Canvas sizing — "expand by the exact restoration size, then crop"
///
/// The output canvas grows by `2·margin` (padding above AND below, since a
/// keystone can push content past EITHER edge depending on which way it
/// fans) — see [`required_margin`] for the closed-form derivation. That
/// margin is a WORST CASE, evaluated at the page's horizontal extremes —
/// most rows need far less, so the padded canvas is mostly blank near the
/// top/bottom corners; any fully-background row is then trimmed off the top
/// and bottom (not the middle — interior blank rows, e.g. paragraph gaps,
/// are real content and stay untouched), so the returned image is exactly as
/// tall as its content requires, never fatter than necessary and never
/// missing a row that had real ink.
#[must_use]
pub fn rectify_grey(grey: &[u8], w: usize, h: usize, ramp: &ShearRamp) -> (Vec<u8>, usize) {
    let (out, out_h, _) = rectify_grey_traced(grey, w, h, ramp);
    (out, out_h)
}

/// One applied [`rectify_grey`] pass: enough to map a corrected row position
/// back to the row it was sampled from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShearStep {
    ramp: ShearRamp,
    cx: f64,
    h: usize,
    /// Rows added above the input page (negative never occurs: only added
    /// margin is trimmed).
    added_top: usize,
}

impl ShearStep {
    /// The input-page `y` that corrected point `(x, y)` was sampled from. The
    /// shear is vertical, so `x` is unchanged.
    #[must_use]
    pub fn to_source_y(&self, x: f64, y: f64) -> f64 {
        let y_old = y - self.added_top as f64;
        let m = f64::from(self.ramp.m0) + f64::from(self.ramp.m1) * ((self.h - 1) as f64 - y_old);
        y_old - m * (x - self.cx)
    }
}

/// [`rectify_grey`], also returning the applied [`ShearStep`].
fn rectify_grey_traced(
    grey: &[u8],
    w: usize,
    h: usize,
    ramp: &ShearRamp,
) -> (Vec<u8>, usize, ShearStep) {
    let step = |added_top| ShearStep {
        ramp: *ramp,
        cx: w as f64 / 2.0,
        h,
        added_top,
    };
    if w == 0 || h == 0 {
        return (grey.to_vec(), h, step(0));
    }
    let cx = w as f32 / 2.0;
    // Capped at `h`: a margin this module's own small-angle premise would
    // ever produce for a plausibly-real photographed page stays a small
    // fraction of `h` (see `required_margin`'s doc comment) — a fit that
    // would demand MORE than doubling the canvas is already well outside the
    // regime this approximation is trusted in, so there is nothing to gain
    // from honoring it literally. The cap is a hard backstop against a
    // degenerate/noisy fit (e.g. segmentation garbage on non-text input)
    // driving an unbounded allocation, not a case this module expects to hit
    // on real input.
    let margin = required_margin(ramp, w, h).min(h);
    let h2 = h + 2 * margin;

    let mut out = vec![255u8; w * h2];
    for y_out_new in 0..h2 {
        let y_out_old = y_out_new as i64 - margin as i64;
        for x_out in 0..w {
            if let Some(v) = shear_sample(grey, w, h, ramp, cx, y_out_old, x_out) {
                out[y_out_new * w + x_out] = v;
            }
        }
    }

    // Trim the ADDED margin where it stayed blank, never the page's own: the
    // next pass and the line finder need the headroom the page came with.
    let is_blank_row = |y: usize| out[y * w..(y + 1) * w].iter().all(|&v| v == 255);
    let top = (0..margin).take_while(|&y| is_blank_row(y)).count();
    let bottom = h2
        - (0..margin)
            .take_while(|&i| is_blank_row(h2 - 1 - i))
            .count();
    let trimmed = out[top * w..bottom * w].to_vec();
    (trimmed, bottom - top, step(margin - top))
}

/// Bound on [`auto_rectify`]'s correction passes. Each pass is a first-order
/// approximation (see [`rectify_grey`]'s derivation), so a single pass on a
/// LARGE initial distortion leaves a real, measurable residual (observed:
/// ~4-8x reduction per pass on an aggressive combined-rotation+keystone
/// fixture, not a full zero) — re-measuring and correcting again converges
/// closer. 3 is enough headroom for any distortion this module's own
/// small-angle premise applies to; a page still significant after 3 passes
/// is past what a shear-ramp model should be trusted to fix at all (residual
/// diminishing returns, not a reason to keep looping).
const MAX_RECTIFY_PASSES: u32 = 3;

/// How much better the text rows must line up after the correction. Measured:
/// `1.03` to `1.34` on tilted and keystoned pages. On straight pages set small in
/// columns the row finder joins lines of two columns and reports a tilt that is
/// not there: correcting it gave `0.79` to `0.97` on 14 of 40 pages of
/// olmOCR-bench, whose columns then no straight gap parted.
const MIN_SHARPER: f64 = 1.01;

/// The page is looked at in this many strips side by side. Across all of its
/// width, lines of two columns at different heights line up when it is tilted.
const SHARPNESS_STRIPS: usize = 4;

/// How well the text rows of a page line up: ink gathered in few rows of pixels
/// scores higher than the same ink spread out.
fn row_sharpness(grey: &[u8], w: usize, h: usize) -> f64 {
    let binary = crate::xy_cut::binarize_page_escalating(grey, w, h, 16).binary;
    let ink = |part: &[u8]| part.iter().filter(|&&p| p == 0).count() as f64;
    let strips = |row| <[u8]>::chunks(row, w.div_ceil(SHARPNESS_STRIPS));
    let parts = binary.chunks(w).flat_map(strips);
    parts.map(|part| ink(part).powi(2)).sum()
}

/// Detect + fit + apply, iterating up to [`MAX_RECTIFY_PASSES`] times until
/// the measured ramp is no longer [`ShearRamp::is_significant`]. Returns
/// `(new_grey, new_h)` — [`rectify_grey`]'s canvas may grow (or, after its
/// own top/bottom trim, shrink) each pass, so callers MUST use the returned
/// height for anything downstream, not the original `h`. A SAFE NO-OP
/// (returns `(grey unchanged, h unchanged)`, cloned) when there aren't enough
/// recognizable rows to fit a ramp, or the very first fit already isn't
/// significant or does not make the rows line up better ([`MIN_SHARPER`]) —
/// the common case (an already-straight page) must never be perturbed by
/// needless resampling.
#[must_use]
pub fn auto_rectify(grey: &[u8], w: usize, h: usize) -> (Vec<u8>, usize) {
    match auto_rectify_traced(grey, w, h) {
        Some((out, out_h, _)) => (out, out_h),
        None => (grey.to_vec(), h),
    }
}

/// [`auto_rectify`], also returning every applied pass in order; `None` when
/// the page needs no correction.
#[must_use]
pub fn auto_rectify_traced(
    grey: &[u8],
    w: usize,
    h: usize,
) -> Option<(Vec<u8>, usize, Vec<ShearStep>)> {
    let mut current: Option<(Vec<u8>, usize, Vec<ShearStep>)> = None;
    let mut sharp = None;
    for _ in 0..MAX_RECTIFY_PASSES {
        let (page, page_h) = current.as_ref().map_or((grey, h), |c| (&c.0[..], c.1));
        let Some(ramp) = fit_shear_ramp(&detect_row_shears(page, w, page_h)) else {
            break;
        };
        if !ramp.is_significant(page_h) || !ramp.is_measurable(w, page_h) {
            break;
        }
        let (out, out_h, step) = rectify_grey_traced(page, w, page_h, &ramp);
        // The first pass has to prove the tilt, the others only refine it.
        let (before, least) = match sharp {
            None => (row_sharpness(grey, w, h), MIN_SHARPER),
            Some(before) => (before, 1.0 / MIN_SHARPER),
        };
        let after = row_sharpness(&out, w, out_h);
        if after < least * before {
            break;
        }
        sharp = Some(after);
        let mut steps = current.map(|c| c.2).unwrap_or_default();
        steps.push(step);
        current = Some((out, out_h, steps));
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draw a hollow (2px-border, white interior) rectangle — `filter_blobs`'
    /// density heuristic (`blob_filter.rs`: `pixel_count >=
    /// height*width*0.7` → "too dense to be text, treat as small/non-text")
    /// rejects a SOLID filled rectangle outright (100% density starves the
    /// pool's line-size histogram to 0, cascading into every blob being
    /// classified "large" — a real bug this fixture hit once, 64/64 blobs
    /// rejected). A hollow border keeps density around 30-40%, comfortably
    /// under the threshold, while staying one 8-connected component spanning
    /// the full requested height (so the row's baseline fit still sees the
    /// intended `y` extent).
    fn draw_hollow_rect(
        buf: &mut [u8],
        w: usize,
        h: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    ) {
        let border = 2usize;
        for y in y0..y1.min(h) {
            for x in x0..x1.min(w) {
                let on_border =
                    y < y0 + border || y + border >= y1 || x < x0 + border || x + border >= x1;
                if on_border {
                    buf[y * w + x] = 0; // ink
                }
            }
        }
    }

    /// Build a synthetic grey page: `n_lines` horizontal text-like bars
    /// (hollow-rectangle "glyphs" — see [`draw_hollow_rect`] — not real
    /// glyphs; `segment_rows_with_mode`' connected-component + row-finder only needs
    /// blob geometry, not recognizable characters, to fit a baseline), then
    /// apply a KNOWN forward shear-ramp distortion (the exact inverse of what
    /// `rectify_grey` corrects), so the recovered ramp can be checked against
    /// ground truth. SAME-SIZE distortion ([`shear_same_size`], not
    /// [`rectify_grey`]) — simulating what a real camera captures (content
    /// sheared past the frame edge is simply never captured), distinct from
    /// what correction should do (recover content the correction itself would
    /// otherwise push outside a fixed canvas).
    fn synthetic_sheared_page(
        w: usize,
        h: usize,
        n_lines: usize,
        m0: f32,
        m1: f32,
    ) -> (Vec<u8>, ShearRamp) {
        // 1) Draw a straight page: n_lines evenly spaced horizontal bars,
        // each broken into several short segments (so conn-comp sees
        // multiple blobs per row — MIN_ROW_BLOBS needs >= 3). bar_h MUST
        // clear `textord_max_noise_size` (7, blob_filter.rs) or every blob
        // gets classified as noise and dropped before make_rows ever sees
        // it — a real bug this fixture hit once (bar_h=6 -> 0 rows detected
        // for every fixture in this file, since 6 < 7).
        let mut straight = vec![255u8; w * h];
        let margin = h / (n_lines + 2);
        let bar_h = 16usize.min(margin.saturating_sub(4).max(9));
        let seg_w = w / 12;
        for i in 0..n_lines {
            let y0 = margin + i * margin;
            for seg in 0..8 {
                let x0 = seg * (w / 8) + seg_w / 4;
                let x1 = (x0 + seg_w).min(w);
                draw_hollow_rect(&mut straight, w, h, x0, y0, x1, (y0 + bar_h).min(h));
            }
        }

        // 2) Apply the FORWARD distortion by calling shear_same_size with the
        // NEGATED ramp, rather than hand-deriving a separate forward formula
        // (a first attempt at that independently-derived formula had a
        // sign/role bug — easy to get wrong twice, impossible to get wrong
        // once: same trusted per-pixel math, negated input). This is exact
        // for pure rotation (m1=0): shearing by -ramp then correcting by
        // +ramp cancels algebraically, since a constant shear and its
        // negation are exact inverses of each other. For m1≠0 it's a
        // first-order approximation (same order as the correction's own
        // approximation), which is all the recovery tests below require.
        let ramp = ShearRamp { m0, m1 };
        let neg_ramp = ShearRamp { m0: -m0, m1: -m1 };
        let distorted = shear_same_size(&straight, w, h, &neg_ramp);
        (distorted, ramp)
    }

    #[test]
    fn fit_shear_ramp_recovers_a_known_pure_rotation() {
        let (distorted, truth) = synthetic_sheared_page(400, 300, 8, 0.05, 0.0);
        let shears = detect_row_shears(&distorted, 400, 300);
        assert!(
            shears.len() >= 6,
            "expected most of the 8 lines to be detected, got {}",
            shears.len()
        );
        let fit = fit_shear_ramp(&shears).expect("fit");
        assert!(
            (fit.m0 - truth.m0).abs() < 0.02,
            "m0: fit={} truth={}",
            fit.m0,
            truth.m0
        );
        assert!(fit.m1.abs() < 0.001, "m1 should be ~0, got {}", fit.m1);
    }

    #[test]
    fn fit_shear_ramp_recovers_a_known_trapezoid() {
        // A moderate, realistic keystone: slope swings by m1*h = 0.075 across
        // the page (~4.3 degrees top-to-bottom) — well within the first-order
        // small-angle regime `rectify_grey`'s own docs scope this module to.
        // (A more extreme swing, e.g. ~10 degrees, pushes the round-trip test
        // fixture's negate-and-reapply approximation past where a first-order
        // model tracks it — that is an approximation-order limit, not
        // something to paper over with a looser tolerance here.)
        let (distorted, truth) = synthetic_sheared_page(400, 300, 8, 0.0, 0.00025);
        let shears = detect_row_shears(&distorted, 400, 300);
        let fit = fit_shear_ramp(&shears).expect("fit");
        assert!(
            (fit.m1 - truth.m1).abs() < 0.00015,
            "m1: fit={} truth={}",
            fit.m1,
            truth.m1
        );
    }

    #[test]
    fn rectify_grey_reduces_row_shear_close_to_zero() {
        let (distorted, truth) = synthetic_sheared_page(400, 300, 8, 0.04, 0.0004);
        let before = fit_shear_ramp(&detect_row_shears(&distorted, 400, 300)).expect("fit before");
        assert!(before.is_significant(300), "fixture should be distorted");

        let (rectified, new_h) = rectify_grey(&distorted, 400, 300, &truth);
        assert_eq!(
            rectified.len(),
            400 * new_h,
            "buffer length must match the reported height"
        );
        let after_shears = detect_row_shears(&rectified, 400, new_h);
        let after = fit_shear_ramp(&after_shears).expect("fit after");
        assert!(
            after.m0.abs() < before.m0.abs(),
            "m0 should shrink: before={} after={}",
            before.m0,
            after.m0
        );
        assert!(
            after.m1.abs() < before.m1.abs(),
            "m1 should shrink: before={} after={}",
            before.m1,
            after.m1
        );
        assert!(
            !after.is_significant(new_h),
            "rectified page should read as ~straight: m0={} m1={}",
            after.m0,
            after.m1
        );
    }

    /// The canvas-expansion + crop-back-to-content round trip
    /// [`rectify_grey`] does internally must not systematically grow the
    /// page — a worst-case-margin expansion followed by trimming every
    /// fully-background row off the top/bottom should land close to (not
    /// wildly larger than) the original height for a realistic distortion.
    #[test]
    fn rectify_grey_does_not_pointlessly_inflate_page_height() {
        let (distorted, truth) = synthetic_sheared_page(400, 300, 8, 0.04, 0.0004);
        let (_rectified, new_h) = rectify_grey(&distorted, 400, 300, &truth);
        assert!(
            new_h <= 300 + 40,
            "expected the trimmed height to stay close to 300, got {new_h}"
        );
    }

    #[test]
    fn auto_rectify_is_a_no_op_on_an_already_straight_page() {
        let (straight, _) = synthetic_sheared_page(400, 300, 8, 0.0, 0.0);
        let (out, out_h) = auto_rectify(&straight, 400, 300);
        assert_eq!(out, straight, "a straight page must not be perturbed");
        assert_eq!(out_h, 300, "height must not change on a no-op");
    }

    #[test]
    fn auto_rectify_corrects_a_significantly_distorted_page() {
        let (distorted, _) = synthetic_sheared_page(400, 300, 8, 0.05, 0.0005);
        let (out, out_h) = auto_rectify(&distorted, 400, 300);
        assert_ne!(
            (out.clone(), out_h),
            (distorted.clone(), 300),
            "a distorted page should be corrected"
        );
        assert_eq!(
            out.len(),
            400 * out_h,
            "buffer length must match the reported height"
        );
        // Its rows line up nearly as well as before the distortion.
        let (straight, _) = synthetic_sheared_page(400, 300, 8, 0.0, 0.0);
        let sharp = |g: &[u8], h| row_sharpness(g, 400, h) / row_sharpness(&straight, 400, 300);
        let (before, after) = (sharp(&distorted, 300), sharp(&out, out_h));
        assert!(before < 0.5 && after > 0.7, "{before} {after}");
    }

    /// The direct falsifier for the reported "eager cropping" gap: a same-
    /// size, clamped correction genuinely cannot show this marker at ANY
    /// output row (verified below, not assumed) — the shear pushes its true
    /// position outside `[0, h-1]` entirely, not just near the boundary.
    /// [`rectify_grey`]'s canvas-expanding correction must still recover it.
    #[test]
    fn rectify_grey_preserves_content_a_fixed_size_clamp_would_have_lost() {
        let (w, h) = (200usize, 100usize);
        let mut straight = vec![255u8; w * h];
        // Far from the horizontal center (maximum shear lever arm) and deep
        // enough into the page that a same-size correction cannot reach it
        // by rounding alone (verified, not assumed, below).
        let (mx, my) = (w - 1, h - 20);
        straight[my * w + mx] = 0;

        let ramp = ShearRamp { m0: 0.5, m1: 0.0 };
        let (rectified, new_h) = rectify_grey(&straight, w, h, &ramp);

        // Confirm the premise: no y_out in the OLD same-size range 0..h
        // would have retrieved this marker.
        let cx = w as f32 / 2.0;
        let reachable_same_size = (0..h).any(|y_out| {
            let true_y_pageup = (h - 1 - y_out) as f32;
            let m = ramp.at(true_y_pageup);
            let src_y = (y_out as f32 - m * (mx as f32 - cx)).round();
            src_y as i64 == my as i64
        });
        assert!(
            !reachable_same_size,
            "test premise violated: marker would already survive a same-size correction"
        );

        let survives = rectified.chunks(w).take(new_h).any(|row| row[mx] == 0);
        assert!(
            survives,
            "marker at ({mx},{my}) must survive the canvas-expanding correction"
        );
    }

    /// codex review on the first canvas-expansion version: with `m1 ≠ 0`,
    /// `shear_sample` evaluates the ramp's slope at the OUTPUT coordinate, so
    /// once that coordinate is pushed into the padding zone the slope used
    /// to compute the padding keeps growing too — the naive
    /// `max(|ramp.at(0)|, |ramp.at(h-1)|) · w/2` margin under-counts this
    /// feedback and silently re-loses page-corner content. Reproduces the
    /// exact reported shape (`w=400, h=300, m0=0.04, m1=0.0004`): source
    /// `(x=0, y=0)` needs `y_out_old ≈ -34.7` to be recovered, genuinely
    /// outside the old formula's `margin=32`. [`required_margin`]'s
    /// corrected closed form must cover it.
    #[test]
    fn rectify_grey_recovers_the_corner_a_naive_margin_formula_missed() {
        let (w, h) = (400usize, 300usize);
        let mut straight = vec![255u8; w * h];
        straight[0] = 0; // (x=0, y=0) — raster top-left corner

        let ramp = ShearRamp {
            m0: 0.04,
            m1: 0.0004,
        };

        // The old (wrong) formula's margin, for direct comparison.
        let m_extreme = ramp.at(0.0).abs().max(ramp.at((h - 1) as f32).abs());
        let cx = w as f32 / 2.0;
        let naive_margin = (m_extreme * cx).ceil() as usize;
        assert_eq!(
            naive_margin, 32,
            "sanity-check the reported repro's numbers"
        );

        let corrected_margin = required_margin(&ramp, w, h);
        assert!(
            corrected_margin > naive_margin,
            "corrected margin ({corrected_margin}) must exceed the naive one ({naive_margin}) \
             for this m1 != 0 case"
        );

        let (rectified, new_h) = rectify_grey(&straight, w, h, &ramp);
        let survives = rectified.chunks(w).take(new_h).any(|row| row[0] == 0);
        assert!(
            survives,
            "the page's top-left corner pixel must survive rectification"
        );
    }

    /// A degenerate/pathological ramp (well outside any plausible
    /// photographed-page distortion) must not blow up the output canvas —
    /// the margin cap backstops a noisy/garbage fit (e.g. segmentation on
    /// non-text input) from driving an unbounded allocation.
    #[test]
    fn rectify_grey_caps_the_margin_on_a_pathological_ramp() {
        let (w, h) = (300usize, 200usize);
        let straight = vec![255u8; w * h];
        let ramp = ShearRamp { m0: 500.0, m1: 0.0 };
        let (out, new_h) = rectify_grey(&straight, w, h, &ramp);
        assert!(
            new_h <= 3 * h,
            "margin must be capped at h, so h2 <= 3h; got new_h={new_h} for h={h}"
        );
        assert_eq!(out.len(), w * new_h);
    }

    /// Second codex review on the inverse-map margin: when `A(dx) = 1 + m1·dx`
    /// reaches zero inside `[-cx, cx]`, corner evaluation is invalid — the map
    /// is unbounded there. The first version `continue`d past the degenerate
    /// corner and claimed to "rely on the hard cap", but that cap is `.min(h)`
    /// and can only LOWER a margin, never raise a spuriously-small one.
    /// Reproduces the reported shape (`w=400, h=300, m0≈1.49249, m1=-0.005`):
    /// `A(+200) = 0`, the surviving corner alone yields margin 0, yet a
    /// captured pixel at `x=399` needs `y_out_old ≈ -99.9`.
    #[test]
    fn required_margin_forces_the_cap_when_an_inverse_corner_degenerates() {
        let (w, h) = (400usize, 300usize);
        let ramp = ShearRamp {
            m0: 1.49249,
            m1: -0.005,
        };
        let cx = w as f32 / 2.0;

        // Pin the reported degeneracy: A(+cx) is (numerically) zero.
        assert!(
            (1.0 + ramp.m1 * cx).abs() < 1e-4,
            "sanity-check the reported repro: A(+cx) should be ~0"
        );

        // The surviving corner alone would have produced NO padding at all.
        let h1 = (h - 1) as f32;
        let a_neg = 1.0 + ramp.m1 * -cx;
        let b_neg = -cx * (ramp.m0 + ramp.m1 * h1);
        let (mut lo, mut hi) = (0.0f32, h1);
        for &src in &[0.0f32, h1] {
            let y = (src + b_neg) / a_neg;
            lo = lo.min(y);
            hi = hi.max(y);
        }
        let one_corner_margin = (-lo).max(0.0).ceil().max((hi - h1).max(0.0).ceil()) as usize;
        assert_eq!(
            one_corner_margin, 0,
            "repro premise: the non-degenerate corner alone yields a zero margin"
        );

        // The fix must instead force the cap.
        assert_eq!(
            required_margin(&ramp, w, h),
            h,
            "a degenerate inverse corner must force the capped margin"
        );

        // End to end: a captured top-edge pixel near the degenerate side is
        // still recovered, which the zero-margin path would have dropped.
        let mut straight = vec![255u8; w * h];
        let mx = w - 1;
        straight[mx] = 0; // (x = w-1, y = 0)
        let (rectified, new_h) = rectify_grey(&straight, w, h, &ramp);
        assert!(
            rectified.chunks(w).take(new_h).any(|row| row[mx] == 0),
            "top-edge pixel at x={mx} must survive the degenerate-ramp path"
        );
    }

    fn row(y_center: f32, slope: f32, weight: f32) -> RowShear {
        RowShear {
            y_center,
            slope,
            weight,
        }
    }

    /// Straight text with a slanted stamp or signature stays straight, and a
    /// real trapezoid is still found under one.
    #[test]
    fn a_slanted_stamp_does_not_tilt_the_page() {
        let stamp = [
            row(80.0, 0.47, 8.0),
            row(110.0, 0.44, 7.0),
            row(140.0, 0.45, 6.0),
        ];
        let lines = |slope: fn(f32) -> f32| {
            (4..12).map(move |i| {
                let y = 50.0 * i as f32;
                row(y, slope(y), 25.0)
            })
        };

        let straight: Vec<RowShear> = lines(|_| 0.001).chain(stamp).collect();
        let tilts = fit_shear_ramp(&straight).is_some_and(|r| r.is_significant(700));
        assert!(!tilts, "{:?}", fit_shear_ramp(&straight));

        let keystone: Vec<RowShear> = lines(|y| 0.0002 * y - 0.05).chain(stamp).collect();
        let r = fit_shear_ramp(&keystone).expect("the trapezoid is there");
        assert!(
            (r.m1 - 0.0002).abs() < 0.00003 && (r.m0 + 0.05).abs() < 0.01,
            "{r:?}"
        );
    }

    /// A page of one short line and a longer stamp has no bulk to follow: the
    /// rows disagree, so nothing is tilted.
    #[test]
    fn rows_that_disagree_do_not_tilt_the_page() {
        let rows = [
            row(600.0, 0.0, 20.0),
            row(300.0, 0.3, 18.0),
            row(250.0, -0.2, 18.0),
        ];
        assert!(fit_shear_ramp(&rows).is_none_or(|r| !r.is_significant(700)));
    }

    #[test]
    fn shear_ramp_at_evaluates_the_linear_model() {
        let ramp = ShearRamp { m0: 0.1, m1: 0.001 };
        assert!((ramp.at(0.0) - 0.1).abs() < 1e-6);
        assert!((ramp.at(100.0) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn is_significant_thresholds_correctly() {
        assert!(!ShearRamp { m0: 0.0, m1: 0.0 }.is_significant(600));
        assert!(ShearRamp { m0: 0.02, m1: 0.0 }.is_significant(600));
        assert!(ShearRamp {
            m0: 0.0,
            m1: 0.02 / 600.0 * 2.0
        }
        .is_significant(600));
        assert!(!ShearRamp {
            m0: 0.0,
            m1: 0.001 / 600.0
        }
        .is_significant(600));
    }

    /// A tilt of three pixels on a page 128 wide is what noise looks like; the
    /// same slope on a wide page is real.
    #[test]
    fn a_tilt_of_a_few_pixels_is_not_believed() {
        let ramp = ShearRamp {
            m0: 0.0233,
            m1: 0.0,
        };
        assert!(ramp.is_significant(139));
        assert!(!ramp.is_measurable(128, 139));
        assert!(ramp.is_measurable(512, 720));
        // The slope may come from the far end alone.
        assert!(ShearRamp { m0: 0.0, m1: 1e-4 }.is_measurable(512, 720));
    }
}
