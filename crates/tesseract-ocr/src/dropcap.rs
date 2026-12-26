//! Large initials: the big letter that opens a paragraph.
//!
//! It is too large for a line, so the line finder leaves it out, and with it
//! every letter that touches it: "Alice" read as "ice". Making the line's crop
//! high enough for it is no cure, because every other letter then gets too
//! small ("ye hewn to eet" for "beginning to get").
//!
//! [`detect_drop_caps`] finds initials by their size among the page's letters,
//! [`opened_row`] the line each one opens.
//!
//! ## Why the constants are population-relative, not absolute pixel counts
//!
//! Every threshold in [`detect_drop_caps`] is expressed against
//! [`OrdinaryScale`] — the pool's own mean and population standard
//! deviation of glyph height — so the same code classifies a drop cap at
//! any DPI, point size, or typeface without a single hardcoded pixel
//! literal. The measured reference-page cap: `height_sd = 8.01`
//! (`pool mean 25.40, sd 5.82, n 2389`); `MIN_HEIGHT_SD = 4.0` leaves a 2x
//! margin below that measurement (an ordinary capital letter measures
//! roughly 0.5 SD above its own line's mean, nowhere near either bound).
//!
//! ## The initial's own text
//!
//! Alone, the initial reads as A, Ai or Bi, depending on how it is cropped, and
//! a letter that touches it is lost with it. So [`opened_row`] names the line it
//! opens, and the second reader reads it together with that line's first words
//! ([`crate::second_reader`]); those it must read as before.
//!
//! ## What this module owns
//!
//! Pure functions over already-classified blob geometry
//! (`(left, bottom, right, top)` tuples, y-UP page space, `top > bottom` —
//! [`crate::blob_filter::FilteredBlobs`]'s convention) plus one page-level
//! entry point that chains [`crate::conncomp::conn_comp_areas`] →
//! [`crate::blob_filter::filter_blobs`]. It calls no other module in this
//! crate, and in particular never touches row/line segmentation
//! (`segment.rs`) or the recognizer (`lstm_recognizer.rs`) — those are
//! wired to this module's output by the caller, not by this module.

/// The pool's own scale: mean and **population** standard deviation of
/// ordinary blob height, plus the sample count that produced them. Every
/// threshold in [`detect_drop_caps`] is expressed relative to this, never
/// as an absolute pixel constant — see the module docs' "Why the constants
/// are population-relative" section.
#[derive(Clone, Copy, Debug)]
pub struct OrdinaryScale {
    /// Mean height (`top - bottom`) over the pool.
    pub mean_h: f32,
    /// Population standard deviation of height over the pool (divides by
    /// `n`, not `n - 1` — this is a description of the pool as observed,
    /// not an estimate of a larger population).
    pub sd_h: f32,
    /// Number of blobs the scale was computed from.
    pub n: usize,
}

/// A blob admitted as a drop cap by [`detect_drop_caps`], carrying the
/// three population-relative measurements that qualified it.
///
/// `bbox` is `(left, bottom, right, top)`, y-UP page space, `top >
/// bottom` — the same convention as
/// [`crate::blob_filter::FilteredBlobs::large`].
#[derive(Clone, Copy, Debug)]
pub struct DropCap {
    /// The cap's bounding box, unchanged from the input `large` tuple.
    pub bbox: (i32, i32, i32, i32),
    /// `(height - mean_h) / sd_h`, or `f32::INFINITY` when `sd_h` is
    /// degenerate (see [`detect_drop_caps`]'s "Degenerate-sd rule").
    pub height_sd: f32,
    /// `height / mean_h`.
    pub height_ratio: f32,
    /// `width / height`.
    pub aspect: f32,
}

/// Minimum pool size before [`ordinary_scale`] will report a scale at all
/// — mirrors [`crate::lstm_recognizer::noise_readmit_reach`]'s own "fewer
/// than two blobs means there is no basis to judge anything by" decline,
/// scaled up for a page-wide population estimate rather than a single
/// row's local spacing.
pub const MIN_POOL: usize = 8;
/// Lower bound on `(height - mean_h) / sd_h`. `4.0` sits at half the
/// measured reference-page cap (`8.01`), a 2x safety margin below the one
/// real measurement this module has.
pub const MIN_HEIGHT_SD: f32 = 4.0;
/// Lower bound on `height / mean_h`.
pub const MIN_HEIGHT_RATIO: f32 = 1.8;
/// Upper bound on `height / mean_h` — excludes figures/halftones, which
/// measure well above this on the reference page.
pub const MAX_HEIGHT_RATIO: f32 = 6.0;
/// Lower bound on `width / height` — excludes rules/hairlines (very wide,
/// very short).
pub const MIN_ASPECT: f32 = 0.25;
/// Upper bound on `width / height` — excludes tall narrow marks.
pub const MAX_ASPECT: f32 = 1.6;
/// Fraction of a row's height that an initial must stand beside to open it.
pub const MIN_BAND_OVERLAP_FRAC: f32 = 0.5;

/// Mean + **population** standard deviation of `top - bottom` over `pool`.
///
/// Returns `None` when `pool.len() < `[`MIN_POOL`] — mirrors
/// [`crate::lstm_recognizer::noise_readmit_reach`]'s "too few samples to
/// judge anything by" decline. A small pool's mean/sd would otherwise be
/// dominated by whichever handful of glyphs happened to be present, giving
/// [`detect_drop_caps`] no stable population to measure against.
///
/// ```text
/// pool heights: 18,20,22,24 (x2 each), n = 8
/// mean_h = (18+20+22+24) / 4          = 21.0
/// var    = mean((h - 21)^2)           = (9+1+1+9)*2 / 8 = 5.0
/// sd_h   = sqrt(var)                  ~= 2.236
/// ```
#[must_use]
pub fn ordinary_scale(pool: &[(i32, i32, i32, i32)]) -> Option<OrdinaryScale> {
    let n = pool.len();
    if n < MIN_POOL {
        return None;
    }
    let heights: Vec<f32> = pool.iter().map(|&(_, b, _, t)| (t - b) as f32).collect();
    let mean_h = heights.iter().sum::<f32>() / n as f32;
    let variance = heights
        .iter()
        .map(|h| (h - mean_h) * (h - mean_h))
        .sum::<f32>()
        / n as f32;
    let sd_h = variance.sqrt();
    Some(OrdinaryScale { mean_h, sd_h, n })
}

/// Shape-qualified drop-cap detector over `large` (typically
/// [`crate::blob_filter::FilteredBlobs::large`]), scaled by `pool`
/// (typically [`crate::blob_filter::FilteredBlobs::blobs`]).
///
/// A candidate is admitted iff **all** of:
/// - `height_sd >= `[`MIN_HEIGHT_SD`] (see the "Degenerate-sd rule" below
///   for what happens when the pool's own `sd_h` is ~0).
/// - `height_ratio` (`height / mean_h`) lies in
///   `[`[`MIN_HEIGHT_RATIO`]`, `[`MAX_HEIGHT_RATIO`]`]` — the floor guards
///   uniform-type pages where `sd_h` is tiny (this crate's generated
///   corpus is one font per page); the ceiling excludes figures, which
///   measure well past 2x a cap's own ratio headroom on the reference
///   page.
/// - `aspect` (`width / height`) lies in
///   `[`[`MIN_ASPECT`]`, `[`MAX_ASPECT`]`]` — excludes rules/hairlines
///   (very wide, short) and tall narrow marks.
///
/// There is deliberately **no position test** in this function — a cap
/// opening a column mid-page must classify identically to one opening the
/// page. Position (row adjacency) is tested once, downstream, at
/// [`seam_left_extension`]'s vertical-overlap check.
///
/// ## Degenerate-sd rule
///
/// When `pool`'s `sd_h <= f32::EPSILON` (an exactly- or near-uniform
/// pool), `height_sd` is set to `f32::INFINITY` and the SD test is
/// unconditionally skipped — the ratio window alone decides. This is
/// deliberate, not an oversight: computing `(height - mean_h) / sd_h`
/// directly against a near-zero `sd_h` would produce `NaN` whenever
/// `height == mean_h` too, and every comparison against a `NaN` in Rust is
/// `false` — so an un-special-cased degenerate pool would **silently
/// decline every candidate**, exactly backwards from the intended
/// behaviour (a uniform pool should make the ratio window the sole judge,
/// not veto everything). Forcing `f32::INFINITY` instead guarantees the SD
/// comparison always evaluates to `true` and never reaches a `NaN`.
#[must_use]
pub fn detect_drop_caps(
    large: &[(i32, i32, i32, i32)],
    pool: &[(i32, i32, i32, i32)],
) -> Vec<DropCap> {
    let Some(scale) = ordinary_scale(pool) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for &(l, b, r, t) in large {
        let height = (t - b) as f32;
        let width = (r - l) as f32;
        if height <= 0.0 || width <= 0.0 {
            continue;
        }

        let height_sd = if scale.sd_h <= f32::EPSILON {
            f32::INFINITY
        } else {
            (height - scale.mean_h) / scale.sd_h
        };
        let height_ratio = height / scale.mean_h;
        let aspect = width / height;

        let sd_ok = height_sd >= MIN_HEIGHT_SD;
        let ratio_ok = (MIN_HEIGHT_RATIO..=MAX_HEIGHT_RATIO).contains(&height_ratio);
        let aspect_ok = (MIN_ASPECT..=MAX_ASPECT).contains(&aspect);

        if sd_ok && ratio_ok && aspect_ok {
            out.push(DropCap {
                bbox: (l, b, r, t),
                height_sd,
                height_ratio,
                aspect,
            });
        }
    }
    out
}

/// Which row a large initial opens: the uppermost one that it stands beside,
/// because the rows under it only make room for it. `rows` are the rows' ink
/// boxes and `glyph` the usual height of a letter, the widest gap allowed.
/// `None` for one in a run of large letters, which is a line of its own.
#[must_use]
pub fn opened_row(
    cap: &DropCap,
    caps: &[DropCap],
    rows: &[(i32, f32, i32, f32)],
    glyph: f32,
) -> Option<usize> {
    let (left, bottom, right, top) = cap.bbox;
    let beside = |b: f32, t: f32| {
        (top as f32).min(t) - (bottom as f32).max(b) >= MIN_BAND_OVERLAP_FRAC * (t - b)
    };
    let in_a_run = caps.iter().any(|c| {
        let (l, b, r, t) = c.bbox;
        let apart = (left - r).max(l - right);
        c.bbox != cap.bbox && apart < right - left && beside(b as f32, t as f32)
    });
    if in_a_run {
        return None;
    }
    let near = |l: i32| l > (left + right) / 2 && (l - right) as f32 <= glyph;
    rows.iter()
        .enumerate()
        .filter(|(_, &(l, b, _, t))| near(l) && beside(b, t))
        .max_by(|(_, x), (_, y)| x.3.total_cmp(&y.3))
        .map(|(i, _)| i)
}

/// Page-level drop-cap count: `binary` (foreground = `byte == 0`, same
/// convention as [`crate::conncomp::conn_comp_areas`]) → connected
/// components → **y-UP page-space flip** → [`crate::blob_filter::filter_blobs`]
/// → [`detect_drop_caps`] over the resulting `large`/`blobs` buckets.
///
/// The flip mirrors [`crate::blob_filter`]'s own documented "not the real
/// pipeline's page-coordinate flip, just the minimal relabeling that
/// satisfies the `top > bottom` invariant" — `conn_comp_areas` reports
/// boxes in raster space (`y` increasing downward), and
/// `c.bb.y = h - (c.bb.y + c.bb.h)` maps that onto y-UP page space
/// before `filter_blobs`'
/// `box_tuple` relabels `(x, y, x+w, y+h)` as `(left, bottom, right,
/// top)`.
#[must_use]
pub fn count_page_drop_caps(binary: &[u8], w: usize, h: usize) -> usize {
    let mut comps = crate::conncomp::conn_comp_areas(binary, w, h, 8);
    let page_h = h as i32;
    for c in &mut comps {
        c.bb.y = page_h - (c.bb.y + c.bb.h);
    }
    let filtered = crate::blob_filter::filter_blobs(&comps);
    detect_drop_caps(&filtered.large, &filtered.blobs).len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_admits_a_cap_and_rejects_a_rule_and_a_figure() {
        // pool: 8 blobs, heights 18/20/22/24 (x2 each) -> mean 21.0.
        let pool: Vec<(i32, i32, i32, i32)> = [18, 20, 22, 24, 18, 20, 22, 24]
            .iter()
            .map(|&hgt| (0, 0, hgt, hgt))
            .collect();
        assert_eq!(pool.len(), MIN_POOL);
        let scale = ordinary_scale(&pool).expect("pool meets MIN_POOL");
        assert_eq!(scale.mean_h, 21.0);

        // A genuine drop cap: near-square, ~3.4x mean height.
        let cap = (0, 0, 72, 72);
        // A horizontal rule: moderate height (ratio/sd both pass) but far
        // too wide to be a glyph -- excluded only by the aspect window.
        let rule = (0, 0, 600, 60);
        // A figure: aspect passes (near-square-ish) but height ratio is
        // far past MAX_HEIGHT_RATIO -- excluded only by the ratio ceiling.
        let figure = (0, 0, 260, 200);
        let large = [cap, rule, figure];

        let detected = detect_drop_caps(&large, &pool);
        assert_eq!(detected.len(), 1, "exactly the cap must be admitted");
        assert_eq!(detected[0].bbox, cap);
    }

    #[test]
    fn sd_and_ratio_guards_are_each_independently_load_bearing() {
        // (i) High-sd pool: a candidate whose ratio is comfortably
        // in-window (2.0) must still be declined once its height_sd falls
        // below MIN_HEIGHT_SD.
        let pool_high_sd: Vec<(i32, i32, i32, i32)> = [10, 10, 10, 10, 30, 30, 30, 30]
            .iter()
            .map(|&hgt| (0, 0, hgt, hgt))
            .collect();
        let scale = ordinary_scale(&pool_high_sd).expect("pool meets MIN_POOL");
        assert_eq!(scale.mean_h, 20.0);
        assert_eq!(scale.sd_h, 10.0);
        let candidate = (0, 0, 40, 40); // height 40, ratio 2.0, height_sd 2.0
        let out = detect_drop_caps(&[candidate], &pool_high_sd);
        assert!(
            out.is_empty(),
            "ratio-in-window candidate must still be declined when SD is below MIN_HEIGHT_SD"
        );

        // (ii) Tight (low-sd) pool: a candidate whose height_sd is
        // comfortably above MIN_HEIGHT_SD must still be declined once its
        // ratio falls below MIN_HEIGHT_RATIO.
        let pool_tight: Vec<(i32, i32, i32, i32)> = [18, 18, 18, 18, 22, 22, 22, 22]
            .iter()
            .map(|&hgt| (0, 0, hgt, hgt))
            .collect();
        let scale2 = ordinary_scale(&pool_tight).expect("pool meets MIN_POOL");
        assert_eq!(scale2.mean_h, 20.0);
        assert_eq!(scale2.sd_h, 2.0);
        let candidate2 = (0, 0, 30, 30); // height 30, ratio 1.5, height_sd 5.0
        let out2 = detect_drop_caps(&[candidate2], &pool_tight);
        assert!(
            out2.is_empty(),
            "high-sd candidate must still be declined when ratio is below MIN_HEIGHT_RATIO"
        );
    }

    /// The initial opens the uppermost line beside it, although all three stand
    /// beside it; a letter of a large heading opens none. Disable: `min_by`
    /// instead of `max_by`, or drop the `in_a_run` check.
    #[test]
    fn an_initial_opens_the_uppermost_line_beside_it() {
        let cap = |left: i32| DropCap {
            bbox: (left, 0, left + 60, 90),
            height_sd: 9.0,
            height_ratio: 4.0,
            aspect: 0.7,
        };
        let line = |left: i32, bottom: f32| (left, bottom, 500, bottom + 24.0);
        let rows = [
            line(68, 2.0),
            line(68, 62.0),
            line(68, 32.0),
            line(0, -30.0),
        ];
        assert_eq!(opened_row(&cap(0), &[cap(0)], &rows, 22.0), Some(1));
        assert_eq!(opened_row(&cap(0), &[cap(0)], &rows, 5.0), None, "too far");
        let heading = [cap(-70), cap(0)];
        assert_eq!(opened_row(&cap(0), &heading, &rows, 22.0), None);
    }

    #[test]
    fn uniform_pool_sd_zero_still_classifies_by_ratio() {
        let pool: Vec<(i32, i32, i32, i32)> = (0..8).map(|_| (0, 0, 20, 20)).collect();
        let scale = ordinary_scale(&pool).expect("pool meets MIN_POOL");
        assert_eq!(scale.mean_h, 20.0);
        assert_eq!(
            scale.sd_h, 0.0,
            "an identical-height pool must have exactly zero population sd"
        );

        // Admits: 3x mean height (ratio 3.0, in-window). The sd test is
        // bypassed via the degenerate-sd rule (height_sd forced to
        // +INFINITY, never NaN).
        let cap = (0, 0, 60, 60);
        let admitted = detect_drop_caps(&[cap], &pool);
        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].bbox, cap);
        assert!(
            admitted[0].height_sd.is_infinite() && admitted[0].height_sd > 0.0,
            "degenerate sd must reach +infinity, never NaN"
        );

        // Silence: 1.2x mean height -- ratio 1.2 is below MIN_HEIGHT_RATIO,
        // so it must be declined even though the (bypassed) sd test would
        // have passed trivially.
        let too_small_ratio = (0, 0, 24, 24);
        let declined = detect_drop_caps(&[too_small_ratio], &pool);
        assert!(declined.is_empty());
    }

    /// Mirrors `rectify.rs`'s own `draw_hollow_rect` test helper
    /// (`crates/tesseract-ocr/src/rectify.rs:485-504`): a hollow (2px
    /// border, white interior) rectangle. `filter_blobs`' density
    /// heuristic (`pixel_count >= height*width*0.7` -> "too dense to be
    /// text") rejects a SOLID rectangle outright (a real bug `rectify.rs`
    /// hit once — see its own doc comment); a hollow border keeps density
    /// around 30%, comfortably under the threshold, while remaining one
    /// 8-connected component spanning the requested extent.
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

    #[test]
    fn synthetic_page_end_to_end() {
        let w = 900usize;
        let h = 400usize;
        let mut page = vec![255u8; w * h];

        // A 72x72 hollow "cap", raster x=[178,250) y=[30,102) -- clear of
        // every row rect below (row rects start at x0=260, a 10px gap past
        // the cap's raster right edge, so the two never touch under
        // 8-connectivity).
        draw_hollow_rect(&mut page, w, h, 178, 30, 250, 102);

        // 4 rows x 8 rects, heights 18/20/22/24, raster y0 spaced 70px
        // apart (well clear of the 72px-tall cap for rows 1-3).
        let row_heights = [18usize, 20, 22, 24];
        let mut row_y0s = [0usize; 4];
        for (i, &rh) in row_heights.iter().enumerate() {
            let y0 = 40 + i * 70;
            row_y0s[i] = y0;
            for k in 0..8usize {
                let x0 = 260 + k * 70;
                let x1 = x0 + 40;
                draw_hollow_rect(&mut page, w, h, x0, y0, x1, y0 + rh);
            }
        }

        // ---- Preconditions, asserted first. ----
        let mut comps = crate::conncomp::conn_comp_areas(&page, w, h, 8);
        let page_h = h as i32;
        for c in &mut comps {
            c.bb.y = page_h - (c.bb.y + c.bb.h);
        }
        let filtered = crate::blob_filter::filter_blobs(&comps);
        assert_eq!(
            filtered.large.len(),
            1,
            "exactly the 72x72 cap must exceed the pool's max_y and land in .large \
             (structurally proves cap height 72 > max_y, per CLAUDE.md's ~58 measurement \
             on the real page -- FilteredBlobs exposes no max_y field directly)"
        );
        assert!(
            filtered.blobs.len() >= MIN_POOL,
            "all 32 ordinary row rects must survive filter_blobs into the pool"
        );

        // ---- detect + count. ----
        let detected = detect_drop_caps(&filtered.large, &filtered.blobs);
        assert_eq!(detected.len(), 1);
        let cap = detected[0];
        // Cross-check against the hand-computed flipped bbox: raster
        // x=[178,250) y=[30,102) -> page-space (178, h-102, 250, h-30).
        assert_eq!(cap.bbox, (178, h as i32 - 102, 250, h as i32 - 30));

        let counted = count_page_drop_caps(&page, w, h);
        assert_eq!(counted, 1);

        // It opens the first row, not one of the three below it.
        let rows: Vec<_> = row_heights
            .iter()
            .zip(row_y0s)
            .map(|(&rh, y0)| (260, (h - y0 - rh) as f32, 790, (h - y0) as f32))
            .collect();
        assert_eq!(opened_row(&cap, &detected, &rows, 21.0), Some(0));
    }
}
