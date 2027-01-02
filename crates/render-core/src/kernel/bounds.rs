//! Solid-bounds scan — legacy `BorderGetSolidBounds` (raw alpha threshold
//! compare over the full input; the result is order-independent so the
//! parallel decomposition does not affect values).
//!
//! Issue #6 optimization: the per-pixel scan is the dominant cost of the
//! light-load render path (ADR-0005). This version scans each row from both
//! ends with early exit — the first and last solid x are the only values the
//! bounding box needs — and, for the packed integer depths, tests pixels
//! with a branch-free SWAR compare instead of an iterator over pixel
//! chunks. The predicate is exactly the legacy `alpha > threshold`:
//!
//! - 8bpp (2 pixels per u64 word, alpha at byte 0 of each 4-byte pixel):
//!   `alpha + (255 - t)` has bit 8 set iff `alpha > t` (sums fit in [0, 510],
//!   so the per-lane add cannot carry across lanes).
//! - 16bpp (one 8-byte pixel per u64 word, alpha in the low u16):
//!   `a + (32768 - t)` has bit 15 or 16 set whenever `a > t` (sums fit in
//!   [0, 98303]); the only false positive is the exact sum 32768
//!   (`a == t`), which the scalar resolve step re-checks, so false negatives
//!   are impossible. Thresholds above 32768 (outside the render path's
//!   range) fall back to a plain scalar scan.
//!
//! Values are identical to the legacy per-pixel scan; the golden suite
//! proves it byte-exact.

use crate::{Depth, InputImage};

#[derive(Clone, Copy, Debug)]
pub struct RectI {
    pub left: i64,
    pub top: i64,
    pub right: i64,
    pub bottom: i64,
}

/// Word test masks for the 8bpp SWAR scan (2 pixels per u64 word).
const MASK8_ALPHA: u64 = 0x0000_00FF_0000_00FF;
const MASK8_HIT: u64 = 0x0000_0100_0000_0100;
/// Word test masks for the 16bpp SWAR scan (1 pixel per u64 word).
const MASK16_ALPHA: u64 = 0x0000_0000_0000_FFFF;
const MASK16_HIT: u64 = 0x0000_0000_0001_8000;

/// First pixel index in `row` (4-byte pixels, `w * 4` bytes long) with
/// `alpha > t`, 8bpp.
#[inline]
fn find_first_8(row: &[u8], t: u8) -> Option<usize> {
    let k = (255 - t) as u64;
    let kw = k | (k << 32);
    let nwords = row.len() / 8;
    for i in 0..nwords {
        let w = u64::from_le_bytes(row[8 * i..8 * i + 8].try_into().unwrap());
        if (w & MASK8_ALPHA).wrapping_add(kw) & MASK8_HIT != 0 {
            // Resolve the 2 pixels of this word with the exact predicate.
            for j in 0..2 {
                if row[8 * i + 4 * j] > t {
                    return Some(2 * i + j);
                }
            }
        }
    }
    // Odd-width tail (1 pixel).
    if !row.len().is_multiple_of(8) && row[8 * nwords] > t {
        return Some(2 * nwords);
    }
    None
}

/// Last pixel index in `row` (4-byte pixels) with `alpha > t`, 8bpp.
#[inline]
fn find_last_8(row: &[u8], t: u8) -> Option<usize> {
    let k = (255 - t) as u64;
    let kw = k | (k << 32);
    let nwords = row.len() / 8;
    // Odd-width tail holds the highest pixel index — check it first.
    if !row.len().is_multiple_of(8) && row[8 * nwords] > t {
        return Some(2 * nwords);
    }
    for i in (0..nwords).rev() {
        let w = u64::from_le_bytes(row[8 * i..8 * i + 8].try_into().unwrap());
        if (w & MASK8_ALPHA).wrapping_add(kw) & MASK8_HIT != 0 {
            for j in (0..2).rev() {
                if row[8 * i + 4 * j] > t {
                    return Some(2 * i + j);
                }
            }
        }
    }
    None
}

/// First pixel index in `row` (8-byte pixels) with `alpha > t`, 16bpp.
/// SWAR path requires `t <= 32768` (the whole render-path range); other
/// thresholds use a scalar scan.
#[inline]
fn find_first_16(row: &[u8], t: u16) -> Option<usize> {
    if t > 32768 {
        let w = row.len() / 8;
        for x in 0..w {
            let o = 8 * x;
            if u16::from_ne_bytes([row[o], row[o + 1]]) > t {
                return Some(x);
            }
        }
        return None;
    }
    let k = 32768_u64 - t as u64;
    let npx = row.len() / 8;
    for x in 0..npx {
        let o = 8 * x;
        let w = u64::from_le_bytes(row[o..o + 8].try_into().unwrap());
        if (w & MASK16_ALPHA).wrapping_add(k) & MASK16_HIT != 0
            && u16::from_ne_bytes([row[o], row[o + 1]]) > t
        {
            return Some(x);
        }
    }
    None
}

#[inline]
fn find_last_16(row: &[u8], t: u16) -> Option<usize> {
    if t > 32768 {
        let w = row.len() / 8;
        for x in (0..w).rev() {
            let o = 8 * x;
            if u16::from_ne_bytes([row[o], row[o + 1]]) > t {
                return Some(x);
            }
        }
        return None;
    }
    let k = 32768_u64 - t as u64;
    let npx = row.len() / 8;
    for x in (0..npx).rev() {
        let o = 8 * x;
        let w = u64::from_le_bytes(row[o..o + 8].try_into().unwrap());
        if (w & MASK16_ALPHA).wrapping_add(k) & MASK16_HIT != 0
            && u16::from_ne_bytes([row[o], row[o + 1]]) > t
        {
            return Some(x);
        }
    }
    None
}

/// Returns the bounding box of pixels with `alpha > threshold`, or `None`
/// when the input has no solid pixel.
///
/// Legacy compares *raw* channel values (`u8 > threshold8`, `u16 >
/// threshold16`); for the new 32bpp path the normalized alpha is compared
/// against `threshold8 / 255` (no legacy baseline exists, see the contract
/// doc).
pub fn solid_bounds(
    input: &InputImage,
    threshold8: u8,
    threshold16: u16,
    threads: usize,
) -> Option<RectI> {
    // Fast path when the depth's predicate can never fire. Only exact
    // per-depth maxima are safe: raw 16bpp values above the AE scale (>
    // threshold16 = 32768 derived from threshold8 = 255) still count as
    // solid for the legacy predicate, so 16bpp must keep scanning.
    match input.depth {
        Depth::B8 if threshold8 == 255 => return None,
        Depth::B16 if threshold16 == u16::MAX => return None,
        _ => {}
    }
    let w = input.width as i64;
    let h = input.height as i64;
    let px = input.depth.pixel_size();
    let row_bytes = input.row_bytes;
    let row_px = w as usize * px;
    let data = input.data;
    let threads = threads.max(1).min(h.max(1) as usize);

    let chunk = (h + threads as i64 - 1) / threads as i64;
    // Per row: the bounding box only needs each row's FIRST and LAST solid
    // x (min/max merges are order-independent), so scan from the front for
    // the first hit and from the back for the last hit instead of touching
    // every pixel. Values are identical to the legacy per-pixel scan; the
    // golden suite proves it byte-exact.
    let scan = move |y0: i64, y1: i64| -> (i64, i64, i64, i64) {
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = -1i64;
        let mut max_y = -1i64;
        match input.depth {
            Depth::B8 => {
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..y as usize * row_bytes + row_px];
                    if let Some(first) = find_first_8(row, threshold8) {
                        let last = find_last_8(row, threshold8).unwrap();
                        min_x = min_x.min(first as i64);
                        max_x = max_x.max(last as i64);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            Depth::B16 => {
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..y as usize * row_bytes + row_px];
                    if let Some(first) = find_first_16(row, threshold16) {
                        let last = find_last_16(row, threshold16).unwrap();
                        min_x = min_x.min(first as i64);
                        max_x = max_x.max(last as i64);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            Depth::B32 => {
                // AE native ARGB order: alpha is the first f32 of each pixel.
                // (The legacy-style scan read a BGRA-style offset of +12; the
                // kernel contract fixes the physical order to AE native, and
                // the legacy host never had a 32bpp path to stay compatible
                // with, so this now matches `AlphaSource::alpha`.)
                let thr = threshold8 as f32 / 255.0_f32;
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..y as usize * row_bytes + row_px];
                    if let Some(first) = row
                        .chunks_exact(px)
                        .position(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]) > thr)
                    {
                        let last = row
                            .chunks_exact(px)
                            .rposition(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]) > thr)
                            .unwrap();
                        min_x = min_x.min(first as i64);
                        max_x = max_x.max(last as i64);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
        }
        (min_x, min_y, max_x, max_y)
    };

    let parts: Vec<(i64, i64, i64, i64)> = if threads <= 1 {
        vec![scan(0, h)]
    } else {
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for t in 0..threads as i64 {
                let y0 = t * chunk;
                let y1 = (y0 + chunk).min(h);
                if y0 >= y1 {
                    continue;
                }
                handles.push(scope.spawn(move || scan(y0, y1)));
            }
            handles
                .into_iter()
                .map(|jh| jh.join().expect("bounds scan thread panicked"))
                .collect()
        })
    };

    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = -1i64;
    let mut max_y = -1i64;
    for (lmin_x, lmin_y, lmax_x, lmax_y) in parts {
        if lmax_x < 0 {
            continue;
        }
        min_x = min_x.min(lmin_x);
        min_y = min_y.min(lmin_y);
        max_x = max_x.max(lmax_x);
        max_y = max_y.max(lmax_y);
    }
    if max_x < min_x || max_y < min_y {
        return None;
    }
    Some(RectI {
        left: min_x,
        top: min_y,
        right: max_x,
        bottom: max_y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exhaustive check of the SWAR predicates against the scalar predicate:
    /// 8bpp over every (alpha, threshold) pair on both word lanes and the
    /// odd-width tail; 16bpp over a dense sweep of critical values.
    #[test]
    fn swar_predicates_match_scalar() {
        // 8bpp: every (a, t) pair, both lanes, plus 1-px rows (tail path).
        for t in 0u16..256 {
            let t = t as u8;
            for a in 0u16..256 {
                let a = a as u8;
                let expect = a > t;
                let mut row = vec![a, 9, 9, 9, 0, 9, 9, 9];
                assert_eq!(
                    find_first_8(&row, t).is_some(),
                    expect,
                    "8bpp f0 a={a} t={t}"
                );
                let row2 = vec![0, 9, 9, 9, a, 9, 9, 9];
                assert_eq!(
                    find_first_8(&row2, t).is_some(),
                    expect,
                    "8bpp f1 a={a} t={t}"
                );
                row[4] = a;
                assert_eq!(find_last_8(&row, t).is_some(), expect, "8bpp l a={a} t={t}");
                // tail: single trailing pixel (odd width)
                let row3 = &[a, 9, 9, 9][..];
                assert_eq!(
                    find_first_8(row3, t).is_some(),
                    expect,
                    "8bpp tf a={a} t={t}"
                );
                assert_eq!(
                    find_last_8(row3, t).is_some(),
                    expect,
                    "8bpp tl a={a} t={t}"
                );
            }
        }
        // 16bpp: raw u16 sweep including values beyond the AE 32768 scale.
        let mut probes: Vec<u16> = (0..80u16).collect();
        probes.extend((32760..=32780).map(|v| v as u16));
        probes.extend([40000u16, 65535]);
        let thresholds: Vec<u16> = vec![
            0, 1, 2, 3, 127, 128, 129, 32766, 32767, 32768, 32769, 40000, 65534, 65535,
        ];
        for &t in &thresholds {
            for &a in &probes {
                let expect = a > t;
                let mut row = vec![0u8; 8];
                row[0..2].copy_from_slice(&a.to_ne_bytes());
                assert_eq!(
                    find_first_16(&row, t).is_some(),
                    expect,
                    "16bpp first a={a} t={t}"
                );
                assert_eq!(
                    find_last_16(&row, t).is_some(),
                    expect,
                    "16bpp last a={a} t={t}"
                );
            }
        }
        // Row-level agreement on pseudo-random 8bpp/16bpp buffers.
        let mut state = 0x12345678u32;
        let mut rnd = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        for w in [1usize, 2, 3, 5, 8, 33, 64, 65] {
            // A row is exactly `w` 4-byte pixels (odd widths exercise the
            // SWAR tail path).
            let n = w * 4;
            let mut buf = vec![0u8; n];
            for b in buf.iter_mut() {
                *b = (rnd() & 0xFF) as u8;
            }
            for t in [0u8, 1, 64, 128, 200, 254, 255] {
                let expect_first = (0..w).find(|&x| buf[4 * x] > t);
                let expect_last = (0..w).rev().find(|&x| buf[4 * x] > t);
                assert_eq!(find_first_8(&buf, t), expect_first, "8bpp row w={w} t={t}");
                assert_eq!(find_last_8(&buf, t), expect_last, "8bpp row w={w} t={t}");
            }
            let mut buf16 = vec![0u8; w * 8];
            for x in 0..w {
                let a = (rnd() % 40000) as u16;
                buf16[8 * x..8 * x + 2].copy_from_slice(&a.to_ne_bytes());
            }
            for t in [0u16, 128, 32767, 32768, 33000] {
                let read = |x: usize| u16::from_ne_bytes([buf16[8 * x], buf16[8 * x + 1]]);
                let expect_first = (0..w).find(|&x| read(x) > t);
                let expect_last = (0..w).rev().find(|&x| read(x) > t);
                assert_eq!(
                    find_first_16(&buf16, t),
                    expect_first,
                    "16bpp row w={w} t={t}"
                );
                assert_eq!(
                    find_last_16(&buf16, t),
                    expect_last,
                    "16bpp row w={w} t={t}"
                );
            }
        }
    }
}
