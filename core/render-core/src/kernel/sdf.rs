//! Signed distance field — exact transcription of the legacy
//! `ComputeSignedDistanceField_EdgeEDT_FromAlpha` (the live SDF path used by
//! `Render` in `ref/Border_legacy.cpp`).
//!
//! Algorithm: threshold the (ROI-local) alpha into a solid mask, extract the
//! 4-neighbor boundary set, refine each boundary pixel into a subpixel edge
//! point via a Sobel alpha gradient, run an exact 2D squared EDT
//! (Felzenszwalb-Huttenlocher 1D passes over rows then columns, with
//! nearest-site index propagation), and finally measure the signed distance
//! of every pixel to its nearest (subpixel-refined) edge point.
//!
//! Buffer layout notes (values are unchanged vs. the legacy layout):
//! - edge points are stored interleaved (`ex, ey` pairs);
//! - the row-EDT outputs are stored interleaved (`d, argx` pairs);
//! - the column pass fuses the legacy `nearX/nearY` + signed-distance
//!   passes (same per-pixel math) and the result is transposed to row-major
//!   for cache-friendly stroke sampling.

use super::parallel::parallel_row_groups;

/// Legacy `BorderConstants::EDT_INFINITY`.
pub const EDT_INFINITY: i32 = 1 << 29;

/// Alpha source over the ROI: `alpha(lx, ly)` returns the *normalized*
/// (0..1) alpha at ROI-local coordinates, 0.0 outside the source image
/// (legacy `getAlphaRoi`).
pub trait AlphaSource: Sync {
    fn alpha(&self, lx: i64, ly: i64) -> f32;
}

/// Signed distance field over the ROI, row-major: `data[y * width + x]`,
/// positive inside the solid region, negative outside, in pixels.
pub struct Sdf {
    pub width: i64,
    pub height: i64,
    pub data: Vec<f32>,
}

/// `ComputeSignedDistanceField_EdgeEDT_FromAlpha` (legacy live path).
///
/// Generic over the alpha source so the hottest per-pixel passes (solid
/// mask, Sobel refinement) monomorphize and inline instead of going through
/// a `dyn` call per pixel (Issue #6; values are unchanged — the trait
/// method body is the same code, only the dispatch differs).
///
/// Returns an SDF covering `roi_w x roi_h`; empty when the legacy overflow
/// guards trip or the ROI is empty.
#[allow(clippy::too_many_lines)] // transcription: keep the legacy shape in one place
pub fn compute_sdf_from_alpha<A: AlphaSource>(
    roi_w: i64,
    roi_h: i64,
    threshold_norm: f32,
    alpha: &A,
    threads: usize,
) -> Sdf {
    // Legacy guards: `if (w > 0 && h > INT32_MAX / w) clear;` and the
    // size_t overflow check (equivalent to the i64 product bound below).
    if roi_w <= 0 || roi_h <= 0 || roi_w.saturating_mul(roi_h) > i32::MAX as i64 {
        return Sdf {
            width: roi_w,
            height: roi_h,
            data: Vec::new(),
        };
    }
    let w = roi_w as usize;
    let h = roi_h as usize;
    let n = w * h;

    // alphaAt with legacy clamping of ROI-local coordinates.
    let alpha_at = |x: i64, y: i64| -> f32 {
        let x = x.clamp(0, roi_w - 1);
        let y = y.clamp(0, roi_h - 1);
        alpha.alpha(x, y)
    };

    // Solid mask (legacy: `solidMask[row+x] = (a > thresholdNorm) ? 1 : 0`).
    let mut solid_mask = vec![0u8; n];
    parallel_row_groups(&mut solid_mask, h, w, threads, |y0, _y1, rows| {
        for (y, row) in rows.into_iter().enumerate() {
            let row = &mut row[..];
            for (x, cell) in row.iter_mut().enumerate() {
                let a = alpha_at(x as i64, (y0 + y) as i64);
                *cell = if a > threshold_norm { 1 } else { 0 };
            }
        }
    });

    // Boundary mask: 4-neighborhood disagreement.
    // Issue #6: transcribed branchless — `a != s` is `a ^ s != 0` for the
    // 0/1 mask, and missing neighbors (image border) substitute `s` so the
    // XOR contributes 0 exactly like the legacy `if (x > 0)` guards. Values
    // are identical; the golden suite proves it byte-exact.
    let mut edge_mask = vec![0u8; n];
    {
        let solid = &solid_mask[..];
        parallel_row_groups(&mut edge_mask, h, w, threads, |y0, _y1, rows| {
            for (yy, row) in rows.into_iter().enumerate() {
                let y = y0 + yy;
                let row = &mut row[..];
                let cur = &solid[y * w..(y + 1) * w];
                let prev: &[u8] = if y > 0 {
                    &solid[(y - 1) * w..y * w]
                } else {
                    &[]
                };
                let next: &[u8] = if y + 1 < h {
                    &solid[(y + 1) * w..(y + 2) * w]
                } else {
                    &[]
                };
                for x in 0..w {
                    let s = cur[x];
                    let left = if x > 0 { cur[x - 1] } else { s };
                    let right = if x + 1 < w { cur[x + 1] } else { s };
                    let up = if y > 0 { prev[x] } else { s };
                    let down = if y + 1 < h { next[x] } else { s };
                    row[x] = (left ^ s) | (right ^ s) | (up ^ s) | (down ^ s);
                }
            }
        });
    }

    if !edge_mask.iter().any(|&e| e != 0) {
        // Legacy: no boundary -> all-zero field.
        return Sdf {
            width: roi_w,
            height: roi_h,
            data: vec![0.0_f32; n],
        };
    }

    // Subpixel edge points (Sobel on alpha; stored as interleaved ex, ey).
    // The legacy mask-normal fallback below `gmag < 1e-5` is unreachable:
    // gmag is either >= 0.001 or exactly 1.0 after the guard, so it is not
    // transcribed.
    let mut edge_xy = vec![0.0_f32; 2 * n];
    {
        let edge_mask = &edge_mask[..];
        parallel_row_groups(&mut edge_xy, h, 2 * w, threads, |y0, _y1, rows| {
            for (yy, row) in rows.into_iter().enumerate() {
                let y = y0 + yy;
                let row = &mut row[..];
                for x in 0..w {
                    let i = y * w + x;
                    if edge_mask[i] == 0 {
                        continue;
                    }
                    let (xi, yi) = (x as i64, y as i64);

                    let a00 = alpha_at(xi - 1, yi - 1);
                    let a10 = alpha_at(xi, yi - 1);
                    let a20 = alpha_at(xi + 1, yi - 1);
                    let a01 = alpha_at(xi - 1, yi);
                    let a21 = alpha_at(xi + 1, yi);
                    let a02 = alpha_at(xi - 1, yi + 1);
                    let a12 = alpha_at(xi, yi + 1);
                    let a22 = alpha_at(xi + 1, yi + 1);

                    let grad_x = (a20 + 2.0 * a21 + a22) - (a00 + 2.0 * a01 + a02);
                    let grad_y = (a02 + 2.0 * a12 + a22) - (a00 + 2.0 * a10 + a20);

                    let gx = grad_x * (1.0_f32 / 8.0);
                    let gy = grad_y * (1.0_f32 / 8.0);
                    let mut gmag = (gx * gx + gy * gy).sqrt();
                    if !gmag.is_finite() || gmag < 0.001 {
                        gmag = 1.0;
                    }

                    let nx = gx / gmag;
                    let ny = gy / gmag;
                    let alpha0 = alpha_at(xi, yi);

                    let mut t = (threshold_norm - alpha0) / gmag;
                    t = t.clamp(-0.5, 0.5);

                    row[2 * x] = x as f32 + nx * t;
                    row[2 * x + 1] = y as f32 + ny * t;
                }
            }
        });
    }

    // 0/INF grid of boundary sites.
    let mut f_edge = vec![EDT_INFINITY; n];
    {
        let edge_mask = &edge_mask[..];
        parallel_row_groups(&mut f_edge, h, w, threads, |y0, _y1, rows| {
            for (yy, row) in rows.into_iter().enumerate() {
                let y = y0 + yy;
                let row = &mut row[..];
                for x in 0..w {
                    if edge_mask[x + y * w] != 0 {
                        row[x] = 0;
                    }
                }
            }
        });
    }
    let _ = &mut edge_mask; // (borrowed above; kept immutable afterwards)

    // 1D squared EDT with nearest-site index (legacy `edt1d`).
    fn edt1d(f: &[i32], d: &mut [i32], arg: &mut [i32], v: &mut Vec<i32>, z: &mut Vec<f32>) {
        let n_len = f.len();
        let any_finite = f.iter().any(|&x| x < EDT_INFINITY);
        if !any_finite {
            for i in 0..n_len {
                d[i] = EDT_INFINITY;
                arg[i] = 0;
            }
            return;
        }
        if v.len() < n_len {
            v.resize(n_len, 0);
        }
        if z.len() < n_len + 1 {
            z.resize(n_len + 1, 0.0);
        }
        let inf_f = f32::INFINITY;
        // Legacy sep: ((float)(f[u]+u*u) - (float)(f[i]+i*i)) / (2f*(u-i)).
        // The int sums are computed in i64 to avoid debug-mode overflow panics
        // on adversarial widths (identical bits for every i32-representable
        // value, which covers all practical sizes; C is UB beyond that).
        let sep = |f: &[i32], i: usize, u: usize| -> f32 {
            let fu = f[u] as i64 + u as i64 * u as i64;
            let fi = f[i] as i64 + i as i64 * i as i64;
            ((fu as f32) - (fi as f32)) / (2.0_f32 * (u - i) as f32)
        };

        let mut k = 0usize;
        v[0] = 0;
        z[0] = -inf_f;
        z[1] = inf_f;
        for q in 1..n_len {
            let mut s = sep(f, v[k] as usize, q);
            while k > 0 && s <= z[k] {
                k -= 1;
                s = sep(f, v[k] as usize, q);
            }
            k += 1;
            v[k] = q as i32;
            z[k] = s;
            z[k + 1] = inf_f;
        }

        k = 0;
        for q in 0..n_len {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let site = v[k] as usize;
            let dx = q as i64 - site as i64;
            d[q] = (dx * dx + f[site] as i64) as i32;
            arg[q] = site as i32;
        }
    }

    // Row EDT pass: interleaved (d, argx) output.
    let mut tmp = vec![0i32; 2 * n];
    parallel_row_groups(&mut tmp, h, 2 * w, threads, |y0, _y1, rows| {
        let mut line_in = vec![0i32; w];
        let mut line_out = vec![0i32; w];
        let mut line_arg = vec![0i32; w];
        let mut v_buf: Vec<i32> = Vec::new();
        let mut z_buf: Vec<f32> = Vec::new();
        for (yy, row) in rows.into_iter().enumerate() {
            let y = y0 + yy;
            let row = &mut row[..];
            line_in.copy_from_slice(&f_edge[y * w..y * w + w]);
            edt1d(
                &line_in,
                &mut line_out,
                &mut line_arg,
                &mut v_buf,
                &mut z_buf,
            );
            for x in 0..w {
                row[2 * x] = line_out[x];
                row[2 * x + 1] = line_arg[x];
            }
        }
    });

    // Column EDT pass, fused with the legacy signed-distance pass: per column
    // the nearest boundary site is (tmp argx, column arg), and the distance
    // uses the subpixel edge point when the site is a boundary pixel.
    // Written column-major ([x * h + y]) then transposed to row-major.
    let mut signed_col = vec![0.0_f32; n];
    {
        let solid = &solid_mask[..];
        let edge_mask = &edge_mask[..];
        let edge_xy = &edge_xy[..];
        let tmp = &tmp[..];
        parallel_row_groups(&mut signed_col, w, h, threads, |x0, _x1, cols| {
            let mut line_in = vec![0i32; h];
            let mut line_out = vec![0i32; h];
            let mut line_arg = vec![0i32; h];
            let mut v_buf: Vec<i32> = Vec::new();
            let mut z_buf: Vec<f32> = Vec::new();
            for (xx, col) in cols.into_iter().enumerate() {
                let x = x0 + xx;
                let col = &mut col[..];
                for y in 0..h {
                    line_in[y] = tmp[2 * (y * w + x)];
                }
                edt1d(
                    &line_in,
                    &mut line_out,
                    &mut line_arg,
                    &mut v_buf,
                    &mut z_buf,
                );
                for y in 0..h {
                    let sy = line_arg[y] as usize;
                    // Row-EDT arg of the column-site pixel (x, sy).
                    let row_site = sy * w + x;
                    let sx = tmp[2 * row_site + 1] as usize;
                    // Nearest boundary site (sx, sy): legacy `si = sy*w + sx`.
                    let edge_site = sy * w + sx;

                    let (ex, ey) = if edge_mask[edge_site] != 0 {
                        (edge_xy[2 * edge_site], edge_xy[2 * edge_site + 1])
                    } else {
                        (sx as f32, sy as f32)
                    };

                    let dx = x as f32 - ex;
                    let dy = y as f32 - ey;
                    let mut dist = (dx * dx + dy * dy).sqrt();
                    if !dist.is_finite() {
                        dist = 0.0;
                    }
                    let solid = solid[y * w + x] != 0;
                    col[y] = if solid { dist } else { -dist };
                }
            }
        });
    }

    // Transpose column-major -> row-major for cache-friendly sampling.
    let mut signed = vec![0.0_f32; n];
    parallel_row_groups(&mut signed, h, w, threads, |y0, _y1, rows| {
        for (yy, row) in rows.into_iter().enumerate() {
            let y = y0 + yy;
            let row = &mut row[..];
            for x in 0..w {
                row[x] = signed_col[x * h + y];
            }
        }
    });

    Sdf {
        width: roi_w,
        height: roi_h,
        data: signed,
    }
}
