//! Frame render — exact transcription of the legacy `Render` (live path) in
//! `ref/Border_legacy.cpp`, extended with a 32bpp float path that has no
//! legacy baseline (documented in docs/spec/render-core-contract.md).

use super::bounds::{solid_bounds, RectI};
use super::math::*;
use super::parallel::parallel_row_groups;
use super::sdf::{compute_sdf_from_alpha, AlphaSource, Sdf};
use crate::{Depth, Direction, InputImage, OutputImage, RenderParams};

/// Legacy `BorderConstants` values used by the live path.
const COVERAGE_EPSILON: f32 = 0.001;
const AA_RANGE: f32 = 0.5;
const STROKE_HALF: f32 = 0.5;
const COORD_EPSILON: f32 = 0.001;

/// CLAMP for integers with legacy semantics.
#[inline]
fn clamp_i64(v: i64, min: i64, max: i64) -> i64 {
    if v < min {
        return min;
    }
    if v > max {
        return max;
    }
    v
}

/// ROI alpha source: legacy `getAlphaRoi` with `originX = originY = 0`
/// (the legacy render path hardcodes zero offsets).
struct RoiAlpha<'a> {
    data: &'a [u8],
    row_bytes: usize,
    depth: Depth,
    roi_left: i64,
    roi_top: i64,
    in_w: i64,
    in_h: i64,
}

impl AlphaSource for RoiAlpha<'_> {
    #[inline]
    fn alpha(&self, lx: i64, ly: i64) -> f32 {
        let gx = self.roi_left + lx;
        let gy = self.roi_top + ly;
        let ix = gx;
        let iy = gy;
        if ix < 0 || ix >= self.in_w || iy < 0 || iy >= self.in_h {
            return 0.0;
        }
        let px = self.depth.pixel_size();
        let off = iy as usize * self.row_bytes + ix as usize * px;
        /* AE native ARGB order: alpha is the first channel. */
        match self.depth {
            Depth::B8 => self.data[off] as f32 / 255.0_f32,
            Depth::B16 => {
                let a = u16::from_ne_bytes([self.data[off], self.data[off + 1]]);
                a as f32 / 32768.0_f32
            }
            Depth::B32 => f32::from_ne_bytes([
                self.data[off],
                self.data[off + 1],
                self.data[off + 2],
                self.data[off + 3],
            ]),
        }
    }
}

/// Legacy `strokeSampleCoverage`.
#[inline]
fn stroke_coverage(sdf: f32, stroke: f32, direction: Direction) -> f32 {
    let eval_dist = match direction {
        Direction::Inside => {
            if sdf < 0.0 {
                return 0.0;
            }
            sdf
        }
        Direction::Outside => {
            if sdf > 0.0 {
                return 0.0;
            }
            -sdf
        }
        Direction::Both => sdf.abs(),
    };
    if eval_dist <= stroke - AA_RANGE {
        1.0
    } else if eval_dist >= stroke + AA_RANGE {
        0.0
    } else {
        1.0 - smoothstep(stroke - AA_RANGE, stroke + AA_RANGE, eval_dist)
    }
}

/// Entry: renders one frame (assumes validated, same-depth input/output views).
#[allow(clippy::too_many_lines)] // transcription: keep the legacy flow in one place
pub fn render_frame(
    params: &RenderParams,
    input: &InputImage,
    output: &mut OutputImage,
    threads: usize,
) {
    if input.depth != output.depth {
        // The legacy kernel branches on output depth and reads input with the
        // same interpretation; mismatched depths never occur from the AE
        // host (FFI rejects them). Render nothing instead of UB.
        return;
    }
    let depth = output.depth;
    let in_w = input.width as i64;
    let in_h = input.height as i64;
    let out_w = output.width as i64;
    let out_h = output.height as i64;
    let px = depth.pixel_size();
    let in_rb = input.row_bytes;
    let out_rb = output.row_bytes;

    // --- Thickness pipeline (legacy Render prologue) -----------------------
    let num_x = params.dsx.0 as f32;
    let num_y = params.dsy.0 as f32;
    let downsize_x = params.dsx.1 as f32 / num_x;
    let downsize_y = params.dsy.1 as f32 / num_y;
    let resolution_factor = min_f32(downsize_x, downsize_y);

    let thickness_param = params.thickness;
    let pixel_thickness: f32 = if thickness_param <= 0.0 {
        0.0
    } else if thickness_param <= 10.0 {
        thickness_param as f32
    } else {
        let normalized = ((thickness_param - 10.0_f64) / 90.0_f64) as f32;
        10.0_f32 + 40.0_f32 * normalized.sqrt()
    };

    let thickness_int = cast_long(pixel_thickness / resolution_factor + 0.5_f32);
    let thickness_f = thickness_int as f32;
    let stroke_thickness_f = if params.direction == Direction::Both {
        thickness_f * STROKE_HALF
    } else {
        thickness_f
    };

    // --- Step: clear output / copy source (origin fixed at 0) --------------
    // Legacy: originX = originY = 0, so outStartX = inStartX = outStartY = 0.
    let copy_w = in_w.min(out_w);
    let copy_h = in_h.min(out_h);
    let show_line_only = params.show_line_only;
    {
        let in_data = input.data;
        let copy_w_b = copy_w as usize * px;
        parallel_row_groups(
            output.data,
            out_h as usize,
            out_rb,
            threads,
            move |y0, _y1, rows| {
                for (i, row) in rows.into_iter().enumerate() {
                    let oy = y0 + i;
                    let row = &mut row[..];
                    let overlaps_y = !show_line_only && copy_h > 0 && (oy as i64) < copy_h;
                    if !overlaps_y {
                        row[..out_w as usize * px].fill(0);
                        continue;
                    }
                    let src = &in_data[oy * in_rb..oy * in_rb + copy_w_b];
                    row[..copy_w_b].copy_from_slice(src);
                    if copy_w_b < out_w as usize * px {
                        row[copy_w_b..out_w as usize * px].fill(0);
                    }
                }
            },
        );
    }

    if stroke_thickness_f <= 0.0 {
        return; // legacy: stroke width 0 -> nothing to draw
    }

    // --- Threshold (auto 0 -> 128) ------------------------------------------
    let threshold_sdf8 = if params.threshold == 0 {
        128u8
    } else {
        params.threshold
    };
    let threshold_sdf16 =
        ((threshold_sdf8 as f32 * (32768.0_f32 / 255.0_f32) + 0.5_f32) as u32) as u16;

    // --- Solid bounds + tight ROI -------------------------------------------
    let Some(solid): Option<RectI> = solid_bounds(input, threshold_sdf8, threshold_sdf16, threads)
    else {
        return; // fully transparent input -> nothing to stroke
    };

    let max_eval_dist = stroke_thickness_f + AA_RANGE + 1.0_f32;
    let pad = cast_long((max_eval_dist + 3.0_f32).ceil());
    let roi_left = clamp_i64(solid.left - pad, 0, out_w - 1);
    let roi_top = clamp_i64(solid.top - pad, 0, out_h - 1);
    let roi_right = clamp_i64(solid.right + pad, 0, out_w - 1);
    let roi_bottom = clamp_i64(solid.bottom + pad, 0, out_h - 1);
    let roi_w = roi_right - roi_left + 1;
    let roi_h = roi_bottom - roi_top + 1;

    // --- SDF over the ROI ----------------------------------------------------
    let threshold_norm = threshold_sdf8 as f32 / 255.0_f32;
    let roi_alpha = RoiAlpha {
        data: input.data,
        row_bytes: in_rb,
        depth,
        roi_left,
        roi_top,
        in_w,
        in_h,
    };
    let sdf: Sdf = compute_sdf_from_alpha(roi_w, roi_h, threshold_norm, &roi_alpha, threads);
    if sdf.data.len() < roi_w as usize * roi_h as usize {
        // Legacy would be UB here (only reachable for absurd dimensions);
        // stop instead.
        return;
    }
    let sdf_data = &sdf.data[..];

    // --- Stroke pass over the ROI -------------------------------------------
    let direction = params.direction;
    let stroke = stroke_thickness_f;
    let edge_r16 = byte_to_char16(params.color_r);
    let edge_g16 = byte_to_char16(params.color_g);
    let edge_b16 = byte_to_char16(params.color_b);
    let color_r8 = params.color_r;
    let color_g8 = params.color_g;
    let color_b8 = params.color_b;

    parallel_row_groups(
        output.data,
        out_h as usize,
        out_rb,
        threads,
        move |ly0, _ly1, rows| {
            for (i, row) in rows.into_iter().enumerate() {
                // The row group enumerates GLOBAL output rows (0..out_h).
                // Legacy `Render` strokes only the ROI rows, with the write
                // row and the SDF sample row both the global output row:
                //   BorderParallelFor(roiH, ...(A_long ly) {
                //       const A_long oy = roiTop + ly;   // global output row
                //       ... sampleSDF((float)ox, (float)oy) ...
                // Rows outside [roi_top, roi_bottom] are left untouched.
                let oy = (ly0 + i) as i64;
                if !(roi_top..=roi_bottom).contains(&oy) {
                    continue;
                }
                let row = &mut row[..];
                let roi_w_us = roi_w as usize;
                // Hoisted per-frame values of the inlined legacy `sampleSDF`.
                let roi_fx_lo = roi_left as f32;
                let roi_fx_hi = roi_right as f32 - COORD_EPSILON;
                let roi_fy_lo = roi_top as f32;
                let roi_fy_hi = roi_bottom as f32 - COORD_EPSILON;
                let x_max = roi_w as i32 - 1;
                let y_max = roi_h as i32 - 1;
                // Conservative skip bound (Issue #6): the bilinear sample is
                // a convex combination of the 4 corner values (weights in
                // [0,1] summing to 1), so when all corners are >= stroke +
                // AA_RANGE, or all are <= -(stroke + AA_RANGE), the sampled
                // sdf lands on the coverage == 0 side for every direction
                // (Inside/Outside/Both) and the pixel is left untouched —
                // byte-identical to the `coverage < COVERAGE_EPSILON`
                // continue below.
                let skip = stroke + AA_RANGE;
                for ox in roi_left..=roi_right {
                    // --- inlined legacy sampleSDF (prologue + corner loads) ---
                    let fx = clamp_f32(ox as f32, roi_fx_lo, roi_fx_hi);
                    let fy = clamp_f32(oy as f32, roi_fy_lo, roi_fy_hi);
                    let lx = fx - roi_left as f32;
                    let ly = fy - roi_top as f32;
                    let x0 = cast_int(lx);
                    let y0 = cast_int(ly);
                    let x1 = (x0 + 1).min(x_max);
                    let y1 = (y0 + 1).min(y_max);
                    let row0 = y0 as usize * roi_w_us;
                    let row1 = y1 as usize * roi_w_us;
                    let d00 = sdf_data[row0 + x0 as usize];
                    let d10 = sdf_data[row0 + x1 as usize];
                    let d01 = sdf_data[row1 + x0 as usize];
                    let d11 = sdf_data[row1 + x1 as usize];
                    if (d00 >= skip && d10 >= skip && d01 >= skip && d11 >= skip)
                        || (d00 <= -skip && d10 <= -skip && d01 <= -skip && d11 <= -skip)
                    {
                        continue; // coverage would be exactly 0
                    }
                    // --- inlined legacy sampleSDF (interpolation) ---
                    let tx = lx - x0 as f32;
                    let ty = ly - y0 as f32;
                    let sx = smoothstep(0.0, 1.0, tx);
                    let sy = smoothstep(0.0, 1.0, ty);
                    let d0 = d00 + (d10 - d00) * sx;
                    let d1 = d01 + (d11 - d01) * sx;
                    let sdf_c = d0 + (d1 - d0) * sy;
                    let coverage = stroke_coverage(sdf_c, stroke, direction);
                    if coverage < COVERAGE_EPSILON {
                        continue;
                    }
                    let off = (ox as usize) * px;
                    match depth {
                        Depth::B8 => {
                            // Dither coverage before 8bpc quantization (legacy).
                            let stroke_a = clamp_f32(
                                coverage + (dither8(ox, oy) - 0.5_f32) / 255.0_f32,
                                0.0,
                                1.0,
                            );
                            let dst_alpha_norm = row[off] as f32 / 255.0_f32;
                            if show_line_only {
                                row[off + 1] = color_r8;
                                row[off + 2] = color_g8;
                                row[off + 3] = color_b8;
                                // C (A_u_char) cast: truncation toward zero.
                                row[off] = (255.0_f32 * stroke_a + 0.5_f32) as u8;
                            } else {
                                let inv_stroke_a = 1.0 - stroke_a;
                                let stroke_r = color_r8 as f32 / 255.0_f32;
                                let stroke_g = color_g8 as f32 / 255.0_f32;
                                let stroke_b = color_b8 as f32 / 255.0_f32;
                                let out_a = stroke_a + dst_alpha_norm * inv_stroke_a;
                                let (out_r, out_g, out_b) = if out_a > COVERAGE_EPSILON {
                                    let dst_r = row[off + 1] as f32 / 255.0_f32;
                                    let dst_g = row[off + 2] as f32 / 255.0_f32;
                                    let dst_b = row[off + 3] as f32 / 255.0_f32;
                                    (
                                        (stroke_r * stroke_a
                                            + dst_r * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                        (stroke_g * stroke_a
                                            + dst_g * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                        (stroke_b * stroke_a
                                            + dst_b * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                    )
                                } else {
                                    (stroke_r, stroke_g, stroke_b)
                                };
                                row[off] = (clamp_f32(out_a, 0.0, 1.0) * 255.0_f32 + 0.5_f32) as u8;
                                row[off + 1] =
                                    (clamp_f32(out_r, 0.0, 1.0) * 255.0_f32 + 0.5_f32) as u8;
                                row[off + 2] =
                                    (clamp_f32(out_g, 0.0, 1.0) * 255.0_f32 + 0.5_f32) as u8;
                                row[off + 3] =
                                    (clamp_f32(out_b, 0.0, 1.0) * 255.0_f32 + 0.5_f32) as u8;
                            }
                        }
                        Depth::B16 => {
                            let read16 =
                                |row: &[u8], o: usize| u16::from_ne_bytes([row[o], row[o + 1]]);
                            let write16 = |row: &mut [u8], o: usize, v: u16| {
                                row[o..o + 2].copy_from_slice(&v.to_ne_bytes());
                            };
                            let dst_alpha = read16(row, off);
                            let dst_alpha_norm = dst_alpha as f32 / 32768.0_f32;
                            if show_line_only {
                                write16(row, off, (32768.0_f32 * coverage + 0.5_f32) as u16);
                                write16(row, off + 2, edge_r16);
                                write16(row, off + 4, edge_g16);
                                write16(row, off + 6, edge_b16);
                            } else {
                                let stroke_a = coverage;
                                let inv_stroke_a = 1.0 - stroke_a;
                                let stroke_r = edge_r16 as f32 / 32768.0_f32;
                                let stroke_g = edge_g16 as f32 / 32768.0_f32;
                                let stroke_b = edge_b16 as f32 / 32768.0_f32;
                                let out_a = stroke_a + dst_alpha_norm * inv_stroke_a;
                                let (out_r, out_g, out_b) = if out_a > COVERAGE_EPSILON {
                                    let dst_r = read16(row, off + 2) as f32 / 32768.0_f32;
                                    let dst_g = read16(row, off + 4) as f32 / 32768.0_f32;
                                    let dst_b = read16(row, off + 6) as f32 / 32768.0_f32;
                                    (
                                        (stroke_r * stroke_a
                                            + dst_r * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                        (stroke_g * stroke_a
                                            + dst_g * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                        (stroke_b * stroke_a
                                            + dst_b * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                    )
                                } else {
                                    (stroke_r, stroke_g, stroke_b)
                                };
                                write16(
                                    row,
                                    off,
                                    (clamp_f32(out_a, 0.0, 1.0) * 32768.0_f32 + 0.5_f32) as u16,
                                );
                                write16(
                                    row,
                                    off + 2,
                                    (clamp_f32(out_r, 0.0, 1.0) * 32768.0_f32 + 0.5_f32) as u16,
                                );
                                write16(
                                    row,
                                    off + 4,
                                    (clamp_f32(out_g, 0.0, 1.0) * 32768.0_f32 + 0.5_f32) as u16,
                                );
                                write16(
                                    row,
                                    off + 6,
                                    (clamp_f32(out_b, 0.0, 1.0) * 32768.0_f32 + 0.5_f32) as u16,
                                );
                            }
                        }
                        Depth::B32 => {
                            // New float path (no legacy baseline; see contract
                            // doc): same formulas as the 16bpp path with float
                            // channels, no dither, no quantization.
                            let read32 = |row: &[u8], o: usize| {
                                f32::from_ne_bytes(row[o..o + 4].try_into().unwrap())
                            };
                            let write32 = |row: &mut [u8], o: usize, v: f32| {
                                row[o..o + 4].copy_from_slice(&v.to_ne_bytes());
                            };
                            let dst_alpha_norm = read32(row, off);
                            if show_line_only {
                                write32(row, off, coverage);
                                write32(row, off + 4, color_r8 as f32 / 255.0_f32);
                                write32(row, off + 8, color_g8 as f32 / 255.0_f32);
                                write32(row, off + 12, color_b8 as f32 / 255.0_f32);
                            } else {
                                let stroke_a = coverage;
                                let inv_stroke_a = 1.0 - stroke_a;
                                let stroke_r = color_r8 as f32 / 255.0_f32;
                                let stroke_g = color_g8 as f32 / 255.0_f32;
                                let stroke_b = color_b8 as f32 / 255.0_f32;
                                let out_a = stroke_a + dst_alpha_norm * inv_stroke_a;
                                let (out_r, out_g, out_b) = if out_a > COVERAGE_EPSILON {
                                    let dst_r = read32(row, off + 4);
                                    let dst_g = read32(row, off + 8);
                                    let dst_b = read32(row, off + 12);
                                    (
                                        (stroke_r * stroke_a
                                            + dst_r * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                        (stroke_g * stroke_a
                                            + dst_g * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                        (stroke_b * stroke_a
                                            + dst_b * dst_alpha_norm * inv_stroke_a)
                                            / out_a,
                                    )
                                } else {
                                    (stroke_r, stroke_g, stroke_b)
                                };
                                write32(row, off, clamp_f32(out_a, 0.0, 1.0));
                                write32(row, off + 4, clamp_f32(out_r, 0.0, 1.0));
                                write32(row, off + 8, clamp_f32(out_g, 0.0, 1.0));
                                write32(row, off + 12, clamp_f32(out_b, 0.0, 1.0));
                            }
                        }
                    }
                }
            }
        },
    );
}
