//! Buffer-property tests: stride/padding, differing in/out geometry,
//! boundary parameter values, and the new 32bpp float path.

use render_core::{CoreError, Depth, Direction, InputImage, OutputImage, RenderParams};

fn rect_input(w: u32, h: u32, stride: usize, depth: Depth, alpha: u8) -> Vec<u8> {
    let px = depth.pixel_size();
    let mut v = vec![0xABu8; stride * h as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let o = y * stride + x * px;
            v[o..o + px].fill(0);
            match depth {
                Depth::B8 => v[o] = alpha,
                Depth::B16 => v[o..o + 2].copy_from_slice(&alpha_u16(alpha).to_ne_bytes()),
                // AE native ARGB order: alpha is the first f32 of the pixel.
                Depth::B32 => v[o..o + 4].copy_from_slice(&(alpha as f32 / 255.0).to_ne_bytes()),
            }
        }
    }
    v
}

fn alpha_u16(a: u8) -> u16 {
    ((a as f32 * 32768.0 / 255.0 + 0.5) as u16).min(32768)
}

fn render_to(
    params: &RenderParams,
    in_bytes: &[u8],
    in_stride: usize,
    (w, h): (u32, u32),
    out_stride: usize,
    (ow, oh): (u32, u32),
    depth: Depth,
) -> Vec<u8> {
    let mut out = vec![0xCDu8; out_stride * oh as usize];
    let input = InputImage::new(in_bytes, w, h, in_stride, depth);
    {
        let mut output = OutputImage::new(&mut out, ow, oh, out_stride, depth);
        render_core::render(params, &input, &mut output, 2).expect("render");
    }
    out
}

#[test]
fn padding_is_never_written() {
    // 8bpp: 7 bytes of row padding; 16bpp: 12 bytes.
    for (depth, pad) in [(Depth::B8, 7usize), (Depth::B16, 12)] {
        let px = depth.pixel_size();
        let (w, h) = (33u32, 17u32);
        let in_stride = w as usize * px + pad;
        let input = rect_input(w, h, in_stride, depth, 255);
        let out_stride = (w + 8) as usize * px + pad; // expanded output with padding
        let params = RenderParams {
            thickness: 2.0,
            ..RenderParams::default()
        };
        let out = render_to(
            &params,
            &input,
            in_stride,
            (w, h),
            out_stride,
            (w + 8, h + 6),
            depth,
        );
        let out_w = (w + 8) as usize;
        let expected_pad = vec![0xCDu8; pad];
        for y in 0..(h + 6) as usize {
            let pad_start = y * out_stride + out_w * px;
            assert_eq!(
                &out[pad_start..pad_start + pad],
                &expected_pad[..],
                "padding was written at row {y} ({depth:?})"
            );
        }
    }
}

#[test]
fn output_smaller_than_input_copies_truncated_span() {
    let (w, h) = (64u32, 48u32);
    let input = rect_input(w, h, w as usize * 4, Depth::B8, 255);
    let params = RenderParams {
        thickness: 0.0, // copy-only path
        ..RenderParams::default()
    };
    let (ow, oh) = (32u32, 24u32);
    let out = render_to(
        &params,
        &input,
        w as usize * 4,
        (w, h),
        ow as usize * 4,
        (ow, oh),
        Depth::B8,
    );
    for y in 0..oh as usize {
        for x in 0..ow as usize {
            let o = (y * ow as usize + x) * 4;
            assert_eq!(out[o], 255, "copied pixel ({x},{y})");
        }
    }
}

#[test]
fn one_pixel_input_works() {
    for depth in [Depth::B8, Depth::B16, Depth::B32] {
        let px = depth.pixel_size();
        let input = rect_input(1, 1, px, depth, 255);
        let params = RenderParams::default();
        let out = render_to(&params, &input, px, (1, 1), 5 * px, (5, 5), depth);
        // A single solid pixel: stroke must appear somewhere near the center.
        let mut nonzero = 0;
        for o in (0..5 * px * 5).step_by(px) {
            let a = match depth {
                Depth::B8 => out[o],
                Depth::B16 => u16::from_ne_bytes([out[o], out[o + 1]]) as u8,
                Depth::B32 => {
                    let f = f32::from_ne_bytes(out[o..o + 4].try_into().unwrap());
                    if f > 0.0 {
                        1
                    } else {
                        0
                    }
                }
            };
            if a > 0 {
                nonzero += 1;
            }
        }
        assert!(nonzero > 0, "1px input must produce a stroke ({depth:?})");
    }
}

#[test]
fn max_thickness_and_extreme_downsample_stay_finite() {
    let (w, h) = (32u32, 32u32);
    let input = rect_input(w, h, w as usize * 4, Depth::B8, 255);
    for (thickness, dsx, dsy) in [
        (2000.0f64, (1u32, 1u32), (1u32, 1u32)), // max slider value
        (2.0, (2, 1), (2, 1)),                   // half-res comp
        (2.0, (1, 2), (1, 2)),                   // supersampled comp
        (0.5, (1, 1), (1, 1)),
    ] {
        let params = RenderParams {
            thickness,
            dsx,
            dsy,
            ..RenderParams::default()
        };
        let out = render_to(
            &params,
            &input,
            w as usize * 4,
            (w, h),
            (w + 8) as usize * 4,
            (w + 8, h + 8),
            Depth::B8,
        );
        // All values in range by construction (u8); assert render produced
        // some non-zero pixels.
        assert!(
            out.iter().any(|&b| b != 0),
            "thickness={thickness}, dsx={dsx:?} produced empty output"
        );
    }
}

#[test]
fn depth32_path_runs_and_stays_finite() {
    let (w, h) = (24u32, 24u32);
    let px = Depth::B32.pixel_size();
    let input = rect_input(w, h, w as usize * px, Depth::B32, 200);
    let params = RenderParams {
        thickness: 3.0,
        direction: Direction::Outside,
        ..RenderParams::default()
    };
    let out = render_to(
        &params,
        &input,
        w as usize * px,
        (w, h),
        (w + 8) as usize * px,
        (w + 8, h + 8),
        Depth::B32,
    );
    let mut nonfinite = 0;
    let mut stroked = 0;
    for o in (0..out.len()).step_by(px) {
        for c in 0..4 {
            let f = f32::from_ne_bytes(out[o + c * 4..o + c * 4 + 4].try_into().unwrap());
            if !f.is_finite() {
                nonfinite += 1;
            }
        }
        let a = f32::from_ne_bytes(out[o..o + 4].try_into().unwrap());
        if a > 0.0 {
            stroked += 1;
        }
    }
    assert_eq!(nonfinite, 0, "32bpp output must be finite");
    assert!(stroked > 0, "outside stroke expected on solid rect");
}

#[test]
fn bad_stride_and_short_buffer_rejected() {
    let (w, h) = (8u32, 8u32);
    let input = rect_input(w, h, w as usize * 4, Depth::B8, 255);
    let in_view = InputImage::new(&input, w, h, w as usize * 4, Depth::B8);
    let mut out = vec![0u8; w as usize * 4 * h as usize];
    let params = RenderParams::default();

    // Stride smaller than the pixel row.
    let mut bad = OutputImage::new(&mut out, w, h, w as usize * 4 - 1, Depth::B8);
    assert_eq!(
        render_core::render(&params, &in_view, &mut bad, 1),
        Err(CoreError::BadStride)
    );

    // Slice shorter than row_bytes * height.
    let short_in = &input[..input.len() - 1];
    let in_short = InputImage::new(short_in, w, h, w as usize * 4, Depth::B8);
    let mut o2 = vec![0u8; w as usize * 4 * h as usize];
    let mut good = OutputImage::new(&mut o2, w, h, w as usize * 4, Depth::B8);
    assert_eq!(
        render_core::render(&params, &in_short, &mut good, 1),
        Err(CoreError::BufferTooShort)
    );
}
