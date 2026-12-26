//! Recognizer **A6b** — the pure-Rust image front-end: an image FILE on disk →
//! the grey pixel buffer + pre-scale to the network input height. This closes
//! `image file → text` when composed with A6a ([`from_grey_pix`]) + B3-core
//! ([`recognize_grid`]).
//!
//! Per the founding directive (**no leptonica at runtime**), image decode is
//! pure-Rust. This module reads **P5 PGM** (portable grey map) — a standard
//! 8-bit-grey image file that both this parser and leptonica's `pixRead` decode
//! to identical pixels (a lossless raw format, so decode is byte-exact by
//! construction).
//!
//! ## The scale — byte-exact for `f ≥ 0.02` (ruff-driven pixScale transcode)
//! `ImageData::PreScale` calls leptonica's `pixScale(src, f, f)` with
//! `f = target_height / input_height`. [`prescale_grey_to_height`] is now a
//! **byte-exact** transcode of it for every practical line-image height
//! (`f ≥ 0.02`) via [`pix_scale_grey`] — the full `pixScale` dispatch (LI
//! `f ≥ 0.7`, general area-map, exact 2⁻ⁿ, + the default `pixUnsharpMasking`),
//! each leaf ruff-harvest-driven (`ruff_cpp_spo::walk_free_functions` on
//! leptonica `scale1.c`/`enhance.c`) and byte-parity-proven vs the real
//! `pixScale`. So the whole `image → text` path is byte-parity at any height, not
//! just `f == 1.0`. Only `f < 0.02` (a source > 50× the target — never a real
//! text line, `pixScaleSmooth` unported) falls back to a marked bilinear
//! approximation.
//!
//! [`from_grey_pix`]: tesseract_recognizer::from_grey_pix
//! [`recognize_grid`]: crate::LstmRecognizer::recognize_grid

/// `L_RED_WEIGHT` (leptonica `pix.h`) — default perceptual weight for red.
const L_RED_WEIGHT: f32 = 0.3;
/// `L_GREEN_WEIGHT` (leptonica `pix.h`) — default perceptual weight for green.
const L_GREEN_WEIGHT: f32 = 0.5;
/// `L_BLUE_WEIGHT` (leptonica `pix.h`) — default perceptual weight for blue.
const L_BLUE_WEIGHT: f32 = 0.2;

/// An error parsing a PGM image file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PgmError {
    /// Not a `P5` (binary grey) PGM.
    BadMagic,
    /// A header field (width/height/maxval) was missing or malformed.
    BadHeader,
    /// `maxval` exceeds 255 (16-bit samples are out of scope).
    Not8Bit,
    /// The pixel data is shorter than `width × height`.
    Truncated,
}

impl std::fmt::Display for PgmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not a P5 PGM"),
            Self::BadHeader => write!(f, "malformed PGM header"),
            Self::Not8Bit => write!(f, "PGM maxval > 255 (16-bit not supported)"),
            Self::Truncated => write!(f, "PGM pixel data truncated"),
        }
    }
}

impl std::error::Error for PgmError {}

/// Parse a **P5** (binary 8-bit grey) PGM: `P5` magic, whitespace-separated
/// `width height maxval` (with `#` comments allowed), a single whitespace byte,
/// then `width × height` raw grey bytes (row-major). Returns
/// `(grey, width, height)`.
///
/// # Errors
///
/// [`PgmError`] on a bad magic/header, a `maxval > 255`, or truncated data.
pub fn parse_pgm(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), PgmError> {
    if bytes.len() < 2 || &bytes[0..2] != b"P5" {
        return Err(PgmError::BadMagic);
    }
    let mut pos = 2;
    // Read three ASCII integers, skipping whitespace and `#`-to-EOL comments.
    let mut fields = [0usize; 3];
    for field in &mut fields {
        // Skip whitespace + comments.
        loop {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        // Read digits.
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == start {
            return Err(PgmError::BadHeader);
        }
        let n: usize = std::str::from_utf8(&bytes[start..pos])
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or(PgmError::BadHeader)?;
        *field = n;
    }
    let [width, height, maxval] = fields;
    if maxval > 255 {
        return Err(PgmError::Not8Bit);
    }
    // Exactly one whitespace byte separates the header from the raster.
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err(PgmError::BadHeader);
    }
    pos += 1;
    let count = width.checked_mul(height).ok_or(PgmError::BadHeader)?;
    let data = bytes.get(pos..pos + count).ok_or(PgmError::Truncated)?;
    Ok((data.to_vec(), width, height))
}

/// Pre-scale a grey image to `target_height` (the network input height, e.g. 36)
/// — the pure-Rust transcode of `ImageData::PreScale` → `pixScale(src, f, f)`,
/// `f = target_height / height`. Returns `(scaled_grey, scaled_width)`.
///
/// **Byte-exact vs leptonica for `f ≥ 0.02`** (every practical line-image height)
/// via [`pix_scale_grey`] — the full `pixScale` dispatch (LI / area-map / exact
/// 2⁻ⁿ + the default unsharp), ruff-harvest-driven and byte-parity-proven. Only
/// `f < 0.02` (a source > 50× the target height — never a real text line) falls
/// back to the marked bilinear approximation (`pixScaleSmooth` is unported).
#[must_use]
pub fn prescale_grey_to_height(
    grey: &[u8],
    width: usize,
    height: usize,
    target_height: usize,
) -> (Vec<u8>, usize) {
    if height == target_height || height == 0 || width == 0 {
        return (grey.to_vec(), width); // pixScale at f == 1.0 is a copy
    }
    let im_factor = target_height as f32 / height as f32;
    if im_factor >= 0.02 {
        // Byte-exact: the full pixScale grey dispatch.
        let (scaled, wd, _hd) = pix_scale_grey(grey, width, height, im_factor);
        return (scaled, wd);
    }

    // f < 0.02 only (pixScaleSmooth, unported): marked bilinear approximation.
    let target_width = (((im_factor * width as f32) + 0.5) as usize).max(1);
    let mut out = vec![0u8; target_width * target_height];
    for oy in 0..target_height {
        let sy = ((oy as f32 + 0.5) / im_factor - 0.5).clamp(0.0, (height - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(height - 1);
        let fy = sy - y0 as f32;
        for ox in 0..target_width {
            let sx = ((ox as f32 + 0.5) / im_factor - 0.5).clamp(0.0, (width - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(width - 1);
            let fx = sx - x0 as f32;
            let p00 = f32::from(grey[y0 * width + x0]);
            let p01 = f32::from(grey[y0 * width + x1]);
            let p10 = f32::from(grey[y1 * width + x0]);
            let p11 = f32::from(grey[y1 * width + x1]);
            let top = p00 + (p01 - p00) * fx;
            let bot = p10 + (p11 - p10) * fx;
            out[oy * target_width + ox] = (top + (bot - top) * fy + 0.5) as u8;
        }
    }
    (out, target_width)
}

/// `pixScaleGrayLI` → `scaleGrayLILow` (leptonica 1.82.0 `scale1.c:2324`): 8-bit
/// grey scaling by **linear interpolation**, via 16×16 sub-pixel bilinear
/// weighting. `src` is `hs × ws` row-major grey; the output is `hd × wd` where
/// the caller sets `wd = round(f·ws)`, `hd = round(f·hs)` (`pixScaleGrayLI`'s own
/// dimension formula). Valid for `f ≥ 0.7` (leptonica's `pixScaleGeneral` routes
/// smaller factors to area-map). This is the **un-sharpened** scale — the full
/// `pixScale` applies `pixUnsharpMasking` on top (a separate sub-leaf).
///
/// Byte-exact vs leptonica: the sub-pixel location is `(int)(scx·j)` truncated,
/// split into `xp = ·>>4` (src pixel) + `xf = ·&0xF` (1/16 fraction); the four
/// neighbours are weighted by `(16−xf)(16−yf) … xf·yf` and combined as
/// `(Σ + 128)/256`. Leptonica's `wpl`-packing is internal, so every logical read
/// is `src[y·ws + x]`.
#[must_use]
pub fn scale_gray_li(src: &[u8], ws: usize, hs: usize, wd: usize, hd: usize) -> Vec<u8> {
    let scx = 16.0 * ws as f32 / wd as f32;
    let scy = 16.0 * hs as f32 / hd as f32;
    let wm2 = ws as i32 - 2;
    let hm2 = hs as i32 - 2;
    let get = |y: i32, x: i32| i32::from(src[(y as usize) * ws + x as usize]);
    let mut dst = vec![0u8; wd * hd];
    for i in 0..hd {
        let ypm = (scy * i as f32) as i32;
        let yp = ypm >> 4;
        let yf = ypm & 0x0f;
        for j in 0..wd {
            let xpm = (scx * j as f32) as i32;
            let xp = xpm >> 4;
            let xf = xpm & 0x0f;
            let v00_val = get(yp, xp);
            let v10_val;
            let v01_val;
            let v11_val;
            if xp > wm2 || yp > hm2 {
                if yp > hm2 && xp <= wm2 {
                    // near bottom
                    v01_val = v00_val;
                    v10_val = get(yp, xp + 1);
                    v11_val = v10_val;
                } else if xp > wm2 && yp <= hm2 {
                    // near right side
                    v01_val = get(yp + 1, xp);
                    v10_val = v00_val;
                    v11_val = v01_val;
                } else {
                    // LR corner
                    v10_val = v00_val;
                    v01_val = v00_val;
                    v11_val = v00_val;
                }
            } else {
                v10_val = get(yp, xp + 1);
                v01_val = get(yp + 1, xp);
                v11_val = get(yp + 1, xp + 1);
            }
            let v00 = (16 - xf) * (16 - yf) * v00_val;
            let v10 = xf * (16 - yf) * v10_val;
            let v01 = (16 - xf) * yf * v01_val;
            let v11 = xf * yf * v11_val;
            dst[i * wd + j] = ((v00 + v01 + v10 + v11 + 128) / 256) as u8;
        }
    }
    dst
}

/// `scaleGrayAreaMapLow` (leptonica 1.82.0 `scale1.c:3521`) — the 8-bit grey
/// **area-map** downscale kernel `pixScaleAreaMap` uses for the general (non
/// power-of-2) `f ∈ [0.02, 0.7)` case. Each dest pixel is the coverage-weighted
/// average of the src pixels its footprint overlaps, in 1/16-sub-pixel units:
/// the four fractional corners + full interior pixels (`×256`) + the four
/// fractional edge strips, all over the exact sub-pixel `area`. `src` is
/// `hs × ws` row-major; output `hd × wd` with `wd = round(f·ws)`,
/// `hd = round(f·hs)`. Pure integer arithmetic (`val = Σ / area`), so byte-exact.
/// The exact 0.5/0.25/… reductions route to `pixScaleAreaMap2` (a separate leaf),
/// not here.
#[must_use]
pub fn scale_gray_area_map(src: &[u8], ws: usize, hs: usize, wd: usize, hd: usize) -> Vec<u8> {
    let scx = 16.0 * ws as f32 / wd as f32;
    let scy = 16.0 * hs as f32 / hd as f32;
    let wm2 = ws as i32 - 2;
    let hm2 = hs as i32 - 2;
    let get = |y: i32, x: i32| i32::from(src[(y as usize) * ws + x as usize]);
    let mut dst = vec![0u8; wd * hd];
    for i in 0..hd {
        // UL corner: `scy * i` is f32 (int→float). LR corner: `scy * (i + 1.0)`
        // is f64 — the `1.0` is a double literal in C, promoting the product to
        // double. Matching the two precisions exactly is what makes this
        // byte-parity (an f32-only LR corner is off by ±1–2 near boundaries).
        let yu = (scy * i as f32) as i32;
        let yl = (f64::from(scy) * (i as f64 + 1.0)) as i32;
        let (yup, yuf) = (yu >> 4, yu & 0x0f);
        let (ylp, ylf) = (yl >> 4, yl & 0x0f);
        let dely = ylp - yup;
        for j in 0..wd {
            let xu = (scx * j as f32) as i32;
            let xl = (f64::from(scx) * (j as f64 + 1.0)) as i32;
            let (xup, xuf) = (xu >> 4, xu & 0x0f);
            let (xlp, xlf) = (xl >> 4, xl & 0x0f);
            let delx = xlp - xup;
            // Near the edge: just use a src pixel value.
            if xlp > wm2 || ylp > hm2 {
                dst[i * wd + j] = get(yup, xup) as u8;
                continue;
            }
            let area = ((16 - xuf) + 16 * (delx - 1) + xlf) * ((16 - yuf) + 16 * (dely - 1) + ylf);
            let v00 = (16 - xuf) * (16 - yuf) * get(yup, xup);
            let v10 = xlf * (16 - yuf) * get(yup, xlp);
            let v01 = (16 - xuf) * ylf * get(yup + dely, xup);
            let v11 = xlf * ylf * get(yup + dely, xlp);
            let mut vin = 0_i32; // full interior src pixels
            for k in 1..dely {
                for m in 1..delx {
                    vin += 256 * get(yup + k, xup + m);
                }
            }
            let mut vmid = 0_i32; // fractional edge strips
            for k in 1..dely {
                vmid += (16 - xuf) * 16 * get(yup + k, xup); // left
                vmid += xlf * 16 * get(yup + k, xlp); // right
            }
            for m in 1..delx {
                vmid += 16 * (16 - yuf) * get(yup, xup + m); // top
                vmid += 16 * ylf * get(yup + dely, xup + m); // bottom
            }
            let val = (v00 + v01 + v10 + v11 + vin + vmid + 128) / area;
            dst[i * wd + j] = val as u8; // SET_DATA_BYTE masks to low 8 bits
        }
    }
    dst
}

/// `scaleAreaMapLow2` (leptonica 1.82.0 `scale1.c:3628`, d==8) — the exact 2×
/// area-map reduction `pixScaleAreaMap2` uses for the `f ∈ {0.5, 0.25, …}`
/// cases: each dest pixel is the 2×2 block average `(4 src bytes) >> 2`. Output
/// dims are `ws/2 × hs/2` (**floor**, NOT `round(0.5·ws)` — the distinguishing
/// detail of this path). Returns `(dst, wd, hd)`.
#[must_use]
pub fn scale_gray_area_map2(src: &[u8], ws: usize, hs: usize) -> (Vec<u8>, usize, usize) {
    let wd = ws / 2;
    let hd = hs / 2;
    let get = |y: usize, x: usize| i32::from(src[y * ws + x]);
    let mut dst = vec![0u8; wd * hd];
    for i in 0..hd {
        for j in 0..wd {
            let val = get(2 * i, 2 * j)
                + get(2 * i, 2 * j + 1)
                + get(2 * i + 1, 2 * j)
                + get(2 * i + 1, 2 * j + 1);
            dst[i * wd + j] = (val >> 2) as u8;
        }
    }
    (dst, wd, hd)
}

/// `pixUnsharpMaskingGray2D` (leptonica 1.82.0 `enhance.c`) — the 2-D unsharp
/// mask `pixScale` applies on top of the resample. The ruff harvest of
/// `enhance.c` showed the dispatch `pixUnsharpMasking → pixUnsharpMaskingGray →
/// pixUnsharpMaskingGrayFast → pixUnsharpMaskingGray2D`; `pixScale` always uses
/// `halfwidth ∈ {1, 2}` + `L_BOTH_DIRECTIONS`, which lands exactly here (the
/// general `pixBlockconvGray`/`pixacc` path is never reached).
///
/// Separable box low-pass: horizontal INT-sum of `2·halfwidth+1` bytes into an
/// f32 buffer, then vertical sum × `norm` (`1/9` or `1/25`) = the low-pass `L`;
/// the sharpened pixel is `N = I + fract·(I − L)`, `(int)(N + 0.5)` clamped to
/// `[0,255]`. The `halfwidth`-wide border keeps the source pixels
/// (`pixCopyBorder`), so `out` starts as a copy and only the interior is set.
/// `halfwidth` MUST be 1 or 2 (`pixScale`'s only values).
///
/// # Panics
///
/// Panics if `halfwidth` is not 1 or 2, or `grey.len() < w·h`.
#[must_use]
pub fn unsharp_mask_gray_2d(
    grey: &[u8],
    w: usize,
    h: usize,
    halfwidth: usize,
    fract: f32,
) -> Vec<u8> {
    assert!(halfwidth == 1 || halfwidth == 2, "halfwidth must be 1 or 2");
    assert!(grey.len() >= w * h, "grey buffer too small");
    let mut out = grey.to_vec(); // pixCopyBorder: border = source; interior overwritten below
    if fract <= 0.0 {
        return out;
    }
    let hw = halfwidth;
    if w <= 2 * hw || h <= 2 * hw {
        return out; // no interior to sharpen; the border-copy is the whole image
    }

    // Horizontal low-pass: fpix[i][j] = int-sum of (2·hw+1) source bytes, as f32.
    let mut fpix = vec![0.0_f32; w * h];
    for i in 0..h {
        for j in hw..w - hw {
            let mut s = 0_i32;
            for k in 0..=2 * hw {
                s += i32::from(grey[i * w + j - hw + k]);
            }
            fpix[i * w + j] = s as f32;
        }
    }

    // Vertical low-pass (× norm) → L, then sharpen N = I + fract·(I − L).
    let taps = 2 * hw + 1;
    let norm = (1.0_f64 / (taps * taps) as f64) as f32; // (f32)(1.0/9.0) or (1.0/25.0)
    for i in hw..h - hw {
        for j in hw..w - hw {
            let mut fsum = 0.0_f32;
            for k in 0..=2 * hw {
                fsum += fpix[(i - hw + k) * w + j];
            }
            let l = norm * fsum; // L: low-pass value (f32)
            let sval = f32::from(grey[i * w + j]); // I: source pixel
                                                   // N = I + fract·(I − L) in f32; then +0.5 promotes to f64 (0.5 is a
                                                   // double literal in C), and (int) truncates toward zero.
            let sharpened = sval + fract * (sval - l);
            let ival = (f64::from(sharpened) + 0.5) as i32;
            out[i * w + j] = ival.clamp(0, 255) as u8;
        }
    }
    out
}

/// `pixScale(pixs, f, f)` for 8-bit grey — the **full** dispatch the ruff
/// harvest mapped (`scale1.c` `pixScale` → `pixScaleGeneral`), composed from the
/// three proven leaves. `f = target/source` (isotropic):
///
/// - `f == 1.0` → copy (identity; the model-height case).
/// - `f ≥ 0.7` → [`scale_gray_li`] (`pixScaleGrayLI`); then, if `f < 1.4`,
///   `pixUnsharpMasking(·, 2, 0.4)` ([`unsharp_mask_gray_2d`]); `f ≥ 1.4` skips
///   the sharpen.
/// - `0.2 < f < 0.7` → [`scale_gray_area_map`] (`pixScaleAreaMap`) then
///   `pixUnsharpMasking(·, 1, 0.2)`.
/// - `0.02 ≤ f ≤ 0.2` → [`scale_gray_area_map`], no sharpen (`maxscale ≤ 0.2`).
///
/// Returns `(scaled_grey, wd, hd)`.
///
/// # Panics
///
/// Panics on the exact `2⁻ⁿ` reductions (`f ∈ {0.5, 0.25, 0.125, 0.0625}`, which
/// route to `pixScaleAreaMap2` — a separate leaf), on `f < 0.02` (`pixScaleSmooth`
/// — rare), or a small buffer.
#[must_use]
pub fn pix_scale_grey(grey: &[u8], w: usize, h: usize, f: f32) -> (Vec<u8>, usize, usize) {
    assert!(grey.len() >= w * h, "grey buffer too small");
    if f == 1.0 {
        return (grey.to_vec(), w, h); // pixScaleGeneral: scalex==scaley==1 → copy
    }
    let wd = ((f * w as f32) + 0.5) as usize;
    let hd = ((f * h as f32) + 0.5) as usize;

    if f >= 0.7 {
        // Linear-interpolation path; default sharpen (2, 0.4) when f < 1.4.
        let scaled = scale_gray_li(grey, w, h, wd, hd);
        return if f < 1.4 {
            (
                unsharp_mask_gray_2d(&scaled, wd, hd, 2, 0.4_f64 as f32),
                wd,
                hd,
            )
        } else {
            (scaled, wd, hd)
        };
    }

    // f < 0.7: area-map path.
    assert!(
        f >= 0.02,
        "f < 0.02 routes to pixScaleSmooth (a separate leaf)"
    );
    // Exact 2⁻ⁿ reductions use pixScaleAreaMap2 (2×2 block average, chained,
    // FLOOR dims); all other f<0.7 use the general area-map (round dims).
    let (scaled, sw, sh) = if let Some(n) = exact_halvings(f) {
        let (mut cur, mut cw, mut ch) = (grey.to_vec(), w, h);
        for _ in 0..n {
            let (d, dw, dh) = scale_gray_area_map2(&cur, cw, ch);
            (cur, cw, ch) = (d, dw, dh);
        }
        (cur, cw, ch)
    } else {
        (scale_gray_area_map(grey, w, h, wd, hd), wd, hd)
    };
    if f > 0.2 {
        // pixScaleGeneral: maxscale > 0.2 → default sharpen (1, 0.2).
        (
            unsharp_mask_gray_2d(&scaled, sw, sh, 1, 0.2_f64 as f32),
            sw,
            sh,
        )
    } else {
        (scaled, sw, sh) // maxscale ≤ 0.2: no sharpen
    }
}

/// The number of `pixScaleAreaMap2` halvings for an exact `2⁻ⁿ` reduction
/// (`f ∈ {0.5, 0.25, 0.125, 0.0625}` — all exactly representable in `f32`), else
/// `None`. Mirrors `pixScaleAreaMap`'s special-case dispatch (`scale1.c`).
fn exact_halvings(f: f32) -> Option<usize> {
    if f == 0.5 {
        Some(1)
    } else if f == 0.25 {
        Some(2)
    } else if f == 0.125 {
        Some(3)
    } else if f == 0.0625 {
        Some(4)
    } else {
        None
    }
}

/// `pixConvertRGBToGray` (leptonica 1.82.0 `pixconv.c:826-885`) — weighted
/// RGB→grey conversion, the LEAF kernel under
/// `pixConvertTo8 → pixConvertRGBToLuminance → pixConvertRGBToGray`
/// (`.claude/harvest/leptonica-scale-callgraph.txt` pixconv section).
///
/// `rgb` is a plain row-major RGB triple buffer (`3·w·h` bytes, R,G,B per
/// pixel) — NOT leptonica's packed 32-bit word. Leptonica reads
/// `(word >> L_RED_SHIFT) & 0xff` etc. (`L_RED_SHIFT`=24, `L_GREEN_SHIFT`=16,
/// `L_BLUE_SHIFT`=8, `pix.h:210-215`) purely to pull R/G/B back out of one
/// packed `l_uint32`; a caller already holding separate R/G/B bytes skips
/// that unpacking entirely and reads them directly — the logical per-pixel
/// value is identical either way.
///
/// `(rwt, gwt, bwt)` are the perceptual weights, each non-negative and
/// (nominally) summing to `1.0`. `(0.0, 0.0, 0.0)` selects leptonica's
/// default weights `L_RED_WEIGHT = 0.3`, `L_GREEN_WEIGHT = 0.5`,
/// `L_BLUE_WEIGHT = 0.2` (`pix.h:246-248`) — the [`rgb_to_luminance`] path
/// (`pixconv.c:741-745`). If the supplied weights don't sum to `1.0` within
/// `1e-4`, they are rescaled to preserve their ratios (`pixconv.c:854-860`).
///
/// Byte-exact per-pixel arithmetic (`pixconv.c:877-879`): the three weighted
/// terms are summed in **f32** (matching `l_float32` C arithmetic: `rwt`,
/// `gwt`, `bwt`, and the promoted-to-f32 pixel bytes are all `l_float32`),
/// then `+ 0.5` promotes the sum to **f64** (`0.5` is an unsuffixed double
/// literal in C, so the whole expression becomes `double` for that final
/// add), truncated to `i32` via the C cast, then masked to the low byte
/// (`SET_DATA_BYTE`) — the same f32/f64 precision-splice pattern as
/// [`scale_gray_area_map`]'s LR-corner.
///
/// # Panics
///
/// Panics if any weight is negative (`pixconv.c:844-845`'s `ERROR_PTR` path)
/// or `rgb.len() < 3·w·h`.
#[must_use]
pub fn rgb_to_gray(rgb: &[u8], w: usize, h: usize, rwt: f32, gwt: f32, bwt: f32) -> Vec<u8> {
    assert!(rgb.len() >= 3 * w * h, "rgb buffer too small");
    assert!(
        rwt >= 0.0 && gwt >= 0.0 && bwt >= 0.0,
        "weights not all >= 0.0"
    );

    // "Make sure the sum of weights is 1.0; otherwise, you can get overflow
    // in the gray value." (pixconv.c:847-848)
    let (mut rwt, mut gwt, mut bwt) = (rwt, gwt, bwt);
    if rwt == 0.0 && gwt == 0.0 && bwt == 0.0 {
        rwt = L_RED_WEIGHT;
        gwt = L_GREEN_WEIGHT;
        bwt = L_BLUE_WEIGHT;
    }
    let sum: f32 = rwt + gwt + bwt; // l_float32 sum, matching C's operand types
    if (f64::from(sum) - 1.0).abs() > 0.0001 {
        // maintain ratios with sum == 1.0 (pixconv.c:857-859); division stays
        // f32 since both operands are l_float32 in C.
        rwt /= sum;
        gwt /= sum;
        bwt /= sum;
    }

    let mut out = vec![0u8; w * h];
    for (i, px) in out.iter_mut().enumerate() {
        let r = f32::from(rgb[3 * i]);
        let g = f32::from(rgb[3 * i + 1]);
        let b = f32::from(rgb[3 * i + 2]);
        let weighted_f32 = rwt * r + gwt * g + bwt * b; // l_float32 sum-of-products
        let val = (f64::from(weighted_f32) + 0.5) as i32; // "+ 0.5" is a double literal
        *px = val as u8; // SET_DATA_BYTE masks to low 8 bits
    }
    out
}

/// `pixConvertRGBToLuminance` (`pixconv.c:741-745`) —
/// `pixConvertRGBToGray(pixs, 0.0, 0.0, 0.0)`, i.e. the default perceptual
/// weights. See [`rgb_to_gray`].
#[must_use]
pub fn rgb_to_luminance(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
    rgb_to_gray(rgb, w, h, 0.0, 0.0, 0.0)
}

/// An error decoding an encoded image container in [`decode_image`].
#[cfg(feature = "image-decode")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageDecodeError {
    /// The bytes could not be read / the format could not be sniffed.
    Read(String),
    /// The image failed to decode (or exceeded the decoder's alloc cap).
    Decode(String),
    /// The decoded image is below the recognizer's 3px floor.
    TooSmall {
        /// Decoded width.
        width: usize,
        /// Decoded height.
        height: usize,
    },
    /// The decoded pixel count exceeds the safety budget.
    TooLarge {
        /// Decoded width.
        width: usize,
        /// Decoded height.
        height: usize,
    },
}

#[cfg(feature = "image-decode")]
impl std::fmt::Display for ImageDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read(e) => write!(f, "could not read image: {e}"),
            Self::Decode(e) => write!(f, "could not decode image: {e}"),
            Self::TooSmall { width, height } => {
                write!(f, "image too small to contain text ({width}x{height})")
            }
            Self::TooLarge { width, height } => write!(
                f,
                "image too large: {width}x{height} exceeds the {} MP budget",
                DECODE_MAX_PIXELS / 1_000_000
            ),
        }
    }
}

#[cfg(feature = "image-decode")]
impl std::error::Error for ImageDecodeError {}

/// Largest single decoded dimension (guards a degenerate `1 × 400_000_000`).
#[cfg(feature = "image-decode")]
const DECODE_MAX_DIM: u32 = 20_000;
/// Decoded pixel budget (width × height) — 40 MP covers a 300 dpi A3 scan.
#[cfg(feature = "image-decode")]
const DECODE_MAX_PIXELS: u64 = 40_000_000;
/// Cap the decoder's own intermediate allocation (a compressed bomb inflates
/// far past its byte size).
#[cfg(feature = "image-decode")]
const DECODE_MAX_ALLOC: u64 = 256 * 1024 * 1024;

/// Decode an encoded image container (PNG / JPEG / WebP / TIFF / GIF / BMP /
/// PNM) to an 8-bit grey buffer `(grey, width, height)`, row-major,
/// `len == width·height` — ready for the OGAR OCR executor or
/// [`from_grey_pix`]. Decode is **pure-Rust** (the `image` crate); no
/// leptonica, no C. This is the one call a consumer needs to hand the executor
/// container bytes without wiring `image` itself.
///
/// Format is sniffed from the bytes. Decode runs under explicit limits (the
/// `image` defaults set NO dimension cap, so a tiny compressed file can decode
/// to a gigapixel raster): dimensions ≤ [`DECODE_MAX_DIM`], pixel count ≤
/// [`DECODE_MAX_PIXELS`] (checked BEFORE `to_luma8` allocates the second
/// full-resolution buffer), decoder alloc ≤ 256 MiB.
///
/// A phone photo is turned as its orientation mark says, the way a browser
/// shows it.
///
/// Available with the `image-decode` feature.
///
/// # Errors
/// [`ImageDecodeError`] on unreadable/undecodable bytes, or a decoded image
/// below the 3px floor or above the pixel budget.
///
/// [`from_grey_pix`]: tesseract_recognizer::from_grey_pix
#[cfg(feature = "image-decode")]
pub fn decode_image(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), ImageDecodeError> {
    use image::{DynamicImage, ImageDecoder as _, ImageReader, Limits};
    use std::io::Cursor;

    // Vet the declared dimensions from the HEADER before decoding any raster:
    // `into_dimensions` parses only the header, so a 20000×20000 (400 MP) file —
    // within the per-axis cap but far over the pixel budget — is rejected before
    // a single raster byte allocates. The `image` crate's `max_alloc` is
    // best-effort, so this pre-decode gate is the real bomb guard (codex #43 P1).
    // `(w·h) as u64` cannot overflow: `(2³²−1)² < u64::MAX`.
    let (dw, dh) = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ImageDecodeError::Read(e.to_string()))?
        .into_dimensions()
        .map_err(|e| ImageDecodeError::Decode(e.to_string()))?;
    let (w, h) = (dw as usize, dh as usize);
    if w < 3 || h < 3 {
        return Err(ImageDecodeError::TooSmall {
            width: w,
            height: h,
        });
    }
    if (dw as u64) * (dh as u64) > DECODE_MAX_PIXELS {
        return Err(ImageDecodeError::TooLarge {
            width: w,
            height: h,
        });
    }

    // Dimensions vetted → decode under explicit limits (belt-and-suspenders).
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ImageDecodeError::Read(e.to_string()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(DECODE_MAX_DIM);
    limits.max_image_height = Some(DECODE_MAX_DIM);
    limits.max_alloc = Some(DECODE_MAX_ALLOC);
    reader.limits(limits);
    let refused = |e: image::ImageError| ImageDecodeError::Decode(e.to_string());
    let mut decoder = reader.into_decoder().map_err(refused)?;
    if decoder.total_bytes() > DECODE_MAX_ALLOC {
        return Err(ImageDecodeError::TooLarge {
            width: w,
            height: h,
        });
    }
    // An unreadable mark is ignored; the page is still read.
    let mark = decoder.orientation().ok();
    let mut dynimg = DynamicImage::from_decoder(decoder).map_err(refused)?;
    if let Some(mark) = mark {
        dynimg.apply_orientation(mark);
    }
    let grey = dynimg.into_luma8();
    let (w, h) = (grey.width() as usize, grey.height() as usize);
    Ok((grey.into_raw(), w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A phone stores the photo as the sensor saw it and marks how to turn it.
    /// Disable: drop `apply_orientation`.
    #[cfg(feature = "image-decode")]
    #[test]
    fn a_phone_photo_is_turned_as_its_mark_says() {
        use image::ImageEncoder as _;
        // Dark left half; mark 6: to be shown a quarter turn clockwise.
        let photo = image::GrayImage::from_fn(32, 16, |x, _| image::Luma([u8::from(x > 15) * 255]));
        let mark: &[u8] = b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95);
        encoder.set_exif_metadata(mark.to_vec()).expect("mark");
        encoder
            .write_image(photo.as_raw(), 32, 16, image::ExtendedColorType::L8)
            .expect("jpeg");
        let (grey, w, h) = decode_image(&bytes).expect("decodes");
        assert_eq!((w, h), (16, 32));
        assert!(grey[2 * w + 8] < 60, "the dark half is on top");
        assert!(grey[29 * w + 8] > 200);
    }

    #[test]
    fn parses_a_p5_pgm() {
        // "P5\n3 2\n255\n" + 6 bytes.
        let mut b = b"P5\n3 2\n255\n".to_vec();
        b.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let (grey, w, h) = parse_pgm(&b).expect("valid pgm");
        assert_eq!((w, h), (3, 2));
        assert_eq!(grey, vec![10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn pgm_header_with_comment() {
        let mut b = b"P5\n# a comment\n3 2\n255\n".to_vec();
        b.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let (grey, w, h) = parse_pgm(&b).expect("valid pgm");
        assert_eq!((w, h, grey.len()), (3, 2, 6));
    }

    #[test]
    fn pgm_errors() {
        assert_eq!(parse_pgm(b"P6\n1 1\n255\n\0"), Err(PgmError::BadMagic));
        assert_eq!(parse_pgm(b"P5\n2 2\n255\n\0"), Err(PgmError::Truncated));
    }

    #[test]
    fn unsharp_no_op_at_fract_zero() {
        // fract <= 0 → clone (no sharpening). (Real byte-parity vs
        // pixUnsharpMasking is the unsharp_dump example, 2/2 pixScale cases.)
        let grey: Vec<u8> = (0..25).map(|i| (i * 9) as u8).collect();
        assert_eq!(unsharp_mask_gray_2d(&grey, 5, 5, 2, 0.0), grey);
    }

    #[test]
    fn pix_scale_grey_identity_at_factor_one() {
        // f == 1.0 → copy. (Real byte-parity vs pixScale is the pixscale_dump
        // example, 6/6 factors f=0.72..1.5.)
        let grey: Vec<u8> = (0..12).collect();
        let (out, wd, hd) = pix_scale_grey(&grey, 4, 3, 1.0);
        assert_eq!((wd, hd), (4, 3));
        assert_eq!(out, grey);
    }

    #[test]
    fn scale_gray_li_identity_at_factor_one() {
        // f == 1.0 (wd==ws, hd==hs): scx=scy=16, so xf=yf=0 and
        // val = (256·v00 + 128)/256 = v00 — an exact identity. (Real byte-parity
        // vs leptonica pixScaleGrayLI is the scale_li_dump example, 6/6 factors.)
        let src: Vec<u8> = (0..12).map(|i| (i * 17) as u8).collect();
        let out = scale_gray_li(&src, 4, 3, 4, 3);
        assert_eq!(out, src, "factor-1.0 LI scale is identity");
    }

    #[test]
    fn prescale_identity_at_target_height() {
        let grey: Vec<u8> = (0..12).collect();
        let (out, w) = prescale_grey_to_height(&grey, 4, 3, 3);
        assert_eq!(w, 4);
        assert_eq!(out, grey, "identity when height == target");
    }

    #[test]
    fn prescale_changes_height_otherwise() {
        let grey: Vec<u8> = (0..24).collect();
        let (out, w) = prescale_grey_to_height(&grey, 4, 6, 3);
        assert_eq!(out.len(), w * 3, "scaled to height 3");
    }

    #[test]
    fn rgb_to_gray_default_weights_hand_computed() {
        // 2x2, default weights (0.3, 0.5, 0.2). Hand-computed:
        //   px0 (10,20,30):  0.3*10+0.5*20+0.2*30 = 3+10+6     = 19.0 -> 19
        //   px1 (0,0,0):     0.0                                = 0.0  -> 0
        //   px2 (255,255,255): sum weights == 1.0 -> 255.0      = 255
        //   px3 (1,2,3): 0.3*1+0.5*2+0.2*3 = 0.3+1.0+0.6 = 1.9 -> (1.9+0.5)=2.4 -> 2
        let rgb: Vec<u8> = vec![
            10, 20, 30, // px0
            0, 0, 0, // px1
            255, 255, 255, // px2
            1, 2, 3, // px3
        ];
        let out = rgb_to_gray(&rgb, 2, 2, 0.0, 0.0, 0.0);
        assert_eq!(out, vec![19, 0, 255, 2]);
    }

    #[test]
    fn rgb_to_luminance_matches_default_weights() {
        let rgb: Vec<u8> = vec![10, 20, 30, 40, 50, 60];
        assert_eq!(
            rgb_to_luminance(&rgb, 2, 1),
            rgb_to_gray(&rgb, 2, 1, 0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn rgb_to_gray_explicit_weights() {
        // Weights already sum to 1.0: pure-red selection.
        let rgb: Vec<u8> = vec![100, 200, 50];
        let out = rgb_to_gray(&rgb, 1, 1, 1.0, 0.0, 0.0);
        assert_eq!(out, vec![100]);
    }

    #[test]
    fn rgb_to_gray_renormalizes_weights_that_dont_sum_to_one() {
        // Weights (1.0, 1.0, 1.0) don't sum to 1.0 -> rescaled to (1/3,1/3,1/3),
        // i.e. an unweighted average (matches pixConvertRGBToGrayGeneral's
        // L_SELECT_AVERAGE intent, mirrored via renormalization here).
        let rgb: Vec<u8> = vec![90, 90, 90];
        let out = rgb_to_gray(&rgb, 1, 1, 1.0, 1.0, 1.0);
        assert_eq!(out, vec![90]);
    }

    #[test]
    #[should_panic(expected = "weights not all >= 0.0")]
    fn rgb_to_gray_rejects_negative_weight() {
        let rgb: Vec<u8> = vec![1, 2, 3];
        let _ = rgb_to_gray(&rgb, 1, 1, -0.1, 0.5, 0.6);
    }

    #[cfg(feature = "image-decode")]
    #[test]
    fn decode_image_png_roundtrips_and_guards() {
        use image::{DynamicImage, GrayImage, ImageFormat};
        use std::io::Cursor;

        // A 4×3 grey image → PNG → decode_image → same grey bytes.
        let (w, h) = (4usize, 3usize);
        let src: Vec<u8> = (0..(w * h) as u8).map(|i| i.wrapping_mul(20)).collect();
        let mut png = Vec::new();
        DynamicImage::ImageLuma8(GrayImage::from_raw(w as u32, h as u32, src.clone()).unwrap())
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        let (grey, dw, dh) = decode_image(&png).expect("decode the png");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(grey, src, "grey round-trips byte-for-byte through PNG");

        // A 2×2 image is below the 3px floor.
        let mut tiny = Vec::new();
        DynamicImage::ImageLuma8(GrayImage::from_raw(2, 2, vec![0u8; 4]).unwrap())
            .write_to(&mut Cursor::new(&mut tiny), ImageFormat::Png)
            .unwrap();
        assert!(matches!(
            decode_image(&tiny),
            Err(ImageDecodeError::TooSmall { .. })
        ));

        // Garbage bytes are rejected, not panicked on.
        assert!(decode_image(&[0xde, 0xad, 0xbe, 0xef]).is_err());
    }

    #[cfg(feature = "image-decode")]
    #[test]
    fn decode_image_rejects_dimension_bomb_before_decoding() {
        use image::{DynamicImage, GrayImage, ImageFormat};
        use std::io::Cursor;

        // PNG's standard CRC-32 (ISO-HDLC), over the chunk type + data.
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if crc & 1 != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            !crc
        }

        // Encode a real tiny grey PNG, then patch its IHDR to DECLARE 30000×30000
        // (900 MP) while the file stays a few bytes. decode_image must reject it
        // via the pre-decode dimension gate (`TooLarge`) — it must never attempt
        // to allocate the 900 MP raster the header claims (codex #43 P1).
        let mut png = Vec::new();
        DynamicImage::ImageLuma8(GrayImage::from_raw(10, 10, vec![128u8; 100]).unwrap())
            .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
            .unwrap();
        // IHDR data is at offset 16 (8 sig + 4 len + 4 "IHDR"): width[16..20],
        // height[20..24]; the IHDR CRC covers bytes [12..29] and sits at [29..33].
        png[16..20].copy_from_slice(&30_000u32.to_be_bytes());
        png[20..24].copy_from_slice(&30_000u32.to_be_bytes());
        let crc = crc32(&png[12..29]);
        png[29..33].copy_from_slice(&crc.to_be_bytes());

        assert!(
            matches!(
                decode_image(&png),
                Err(ImageDecodeError::TooLarge {
                    width: 30000,
                    height: 30000
                })
            ),
            "a 900 MP header must be rejected pre-decode, got {:?}",
            decode_image(&png)
        );
    }
}
