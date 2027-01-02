//! Legacy-equivalent helpers (exact transcription of `ref/Border_legacy.cpp`).
//!
//! Every function here mirrors a named legacy expression. Do not refactor
//! float operation order — golden equality (8/16bpp byte-exact) depends on it.

use std::cmp::Ordering;

/// Legacy `CLAMP(value, min, max)`:
/// `if (value < min) return min; if (value > max) return max; return value;`
/// NOTE: unlike Rust's `clamp`, `min > max` is allowed (returns `max` when
/// `value > max`, else `min`/`value`); `sample_sdf` relies on this when the
/// ROI is one pixel wide/tall.
#[inline]
pub fn clamp_f32(value: f32, min: f32, max: f32) -> f32 {
    if value < min {
        return min;
    }
    if value > max {
        return max;
    }
    value
}

/// Legacy `smoothstep(edge0, edge1, x)`:
/// `t = CLAMP((x - edge0) / (edge1 - edge0), 0, 1); t * t * (3 - 2t)`
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp_f32((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Legacy `MIN(a, b)` scalar min (matches `a < b ? a : b` for our inputs).
#[inline]
pub fn min_f32(a: f32, b: f32) -> f32 {
    match a.partial_cmp(&b) {
        Some(Ordering::Less) => a,
        _ => b,
    }
}

/// Legacy `BorderDither8` — fast deterministic dither for 8bpc quantization
/// (32-bit integer hash, low 8 bits, normalized to [0,1)).
#[inline]
pub fn dither8(x: i64, y: i64) -> f32 {
    let mut n = (x as u32)
        .wrapping_mul(0x1f123bb5_u32)
        .wrapping_add((y as u32).wrapping_mul(0x05491333_u32))
        .wrapping_add(0x68bc21eb_u32);
    n ^= n >> 15;
    n = n.wrapping_mul(0x2c1b3c6d_u32);
    n ^= n >> 12;
    n = n.wrapping_mul(0x297a2d39_u32);
    n ^= n >> 15;
    (n & 0xFF) as f32 / 255.0_f32
}

/// Legacy `PF_BYTE_TO_CHAR(b)` — `b * PF_MAX_CHAN16 / PF_MAX_CHAN8`
/// (integer arithmetic: `u16 = b * 32768 / 255`).
#[inline]
pub fn byte_to_char16(b: u8) -> u16 {
    (b as u32 * 32768 / 255) as u16
}

/// C `(A_long)(float)` cast: truncation toward zero (Rust `as` matches for
/// in-range values; C is UB out of range, Rust saturates — divergence only in
/// the legacy-UB domain).
#[inline]
pub fn cast_long(f: f32) -> i64 {
    f as i64
}

/// C `(int)(float)` cast (truncation toward zero).
#[inline]
pub fn cast_int(f: f32) -> i32 {
    f as i32
}
