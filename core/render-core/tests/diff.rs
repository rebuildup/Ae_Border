//! Differential tests: the Rust core vs the verbatim old kernel (refsys),
//! rendered on identical inputs and compared byte-exact.
//!
//! These exist to catch host-mapping regressions the golden fixtures cannot
//! express with content near the frame origin — most notably B-1 (the stroke
//! pass once wrote global output row `ly` while sampling the SDF at
//! `roi_top + ly`, which is invisible while `roi_top == 0`). Every case here
//! places solid content AWAY from the top/left edges so the ROI origin is
//! nonzero, plus pseudo-random rectangle layouts.

use refsys::{AcBorderParams, AcBuffer, AcGeometry};
use render_core::{Depth, Direction, InputImage, OutputImage, RenderParams};

type Rect = (usize, usize, usize, usize); // left, top, right, bottom (inclusive)

fn pixel_size(depth: Depth) -> usize {
    match depth {
        Depth::B8 => 4,
        Depth::B16 => 8,
        Depth::B32 => 16,
    }
}

/// Input with the given opaque rectangles, AE native ARGB premultiplied.
fn rect_input(w: usize, h: usize, rects: &[Rect], depth: Depth) -> Vec<u8> {
    let px = pixel_size(depth);
    let mut buf = vec![0u8; w * h * px];
    for &(l, t, r, b) in rects {
        for y in t..=b {
            for x in l..=r {
                let o = (y * w + x) * px;
                match depth {
                    Depth::B8 => {
                        buf[o] = 255;
                        buf[o + 1] = 200;
                        buf[o + 2] = 120;
                        buf[o + 3] = 30;
                    }
                    Depth::B16 => {
                        let q = |c: u8| ((c as u32 * 32768 + 127) / 255) as u16;
                        buf[o..o + 2].copy_from_slice(&32768u16.to_ne_bytes());
                        buf[o + 2..o + 4].copy_from_slice(&q(200).to_ne_bytes());
                        buf[o + 4..o + 6].copy_from_slice(&q(120).to_ne_bytes());
                        buf[o + 6..o + 8].copy_from_slice(&q(30).to_ne_bytes());
                    }
                    Depth::B32 => {
                        buf[o..o + 4].copy_from_slice(&1.0_f32.to_ne_bytes());
                        buf[o + 4..o + 8].copy_from_slice(&(200.0_f32 / 255.0).to_ne_bytes());
                        buf[o + 8..o + 12].copy_from_slice(&(120.0_f32 / 255.0).to_ne_bytes());
                        buf[o + 12..o + 16].copy_from_slice(&(30.0_f32 / 255.0).to_ne_bytes());
                    }
                }
            }
        }
    }
    buf
}

fn rust_params(thickness: f64, direction: Direction, show_line_only: bool) -> RenderParams {
    RenderParams {
        thickness,
        color_b: 30,
        color_g: 120,
        color_r: 200,
        threshold: 0,
        direction,
        show_line_only,
        dsx: (1, 1),
        dsy: (1, 1),
    }
}

fn ac_params(thickness: f64, direction: Direction, show_line_only: bool) -> AcBorderParams {
    AcBorderParams {
        thickness,
        color_b: 30,
        color_g: 120,
        color_r: 200,
        reserved0: 0,
        threshold: 0,
        show_line_only: u8::from(show_line_only),
        threads: 1,
        reserved1: 0,
        direction: direction as i32,
        dsx_num: 1,
        dsx_den: 1,
        dsy_num: 1,
        dsy_den: 1,
    }
}

fn run_rust(
    params: &RenderParams,
    input: &[u8],
    (w, h): (usize, usize),
    (ow, oh): (usize, usize),
    depth: Depth,
) -> Vec<u8> {
    let px = pixel_size(depth);
    let mut out = vec![0u8; ow * oh * px];
    let in_view = InputImage::new(input, w as u32, h as u32, w * px, depth);
    {
        let mut out_view = OutputImage::new(&mut out, ow as u32, oh as u32, ow * px, depth);
        render_core::render(params, &in_view, &mut out_view, 1).expect("rust render");
    }
    out
}

fn run_ref(
    params: &AcBorderParams,
    input: &[u8],
    (w, h): (usize, usize),
    (ow, oh): (usize, usize),
    depth: Depth,
) -> Vec<u8> {
    let px = pixel_size(depth);
    let mut out = vec![0u8; ow * oh * px];
    let in_geom = AcGeometry {
        width: w as u32,
        height: h as u32,
        row_bytes: w * px,
    };
    let out_geom = AcGeometry {
        width: ow as u32,
        height: oh as u32,
        row_bytes: ow * px,
    };
    refsys::ref_render(
        params,
        &AcBuffer {
            ptr: input.as_ptr() as *mut u8,
            geom: in_geom,
            depth: match depth {
                Depth::B8 => 8,
                Depth::B16 => 16,
                Depth::B32 => 32,
            },
        },
        &mut AcBuffer {
            ptr: out.as_mut_ptr(),
            geom: out_geom,
            depth: match depth {
                Depth::B8 => 8,
                Depth::B16 => 16,
                Depth::B32 => 32,
            },
        },
    );
    out
}

/// Byte-exact comparison of the two implementations on one layout.
#[allow(clippy::too_many_arguments)]
fn assert_match(
    label: &str,
    thickness: f64,
    direction: Direction,
    show_line_only: bool,
    (w, h): (usize, usize),
    rects: &[Rect],
    out_delta: (usize, usize),
    depth: Depth,
) {
    let input = rect_input(w, h, rects, depth);
    let (ow, oh) = (w + out_delta.0, h + out_delta.1);
    let rp = rust_params(thickness, direction, show_line_only);
    let ap = ac_params(thickness, direction, show_line_only);
    let rust_out = run_rust(&rp, &input, (w, h), (ow, oh), depth);
    let ref_out = run_ref(&ap, &input, (w, h), (ow, oh), depth);
    assert_eq!(
        rust_out.len(),
        ref_out.len(),
        "{label}: output lengths differ"
    );
    let mut first_diff = None;
    let mut diffs = 0usize;
    for (i, (a, b)) in rust_out.iter().zip(ref_out.iter()).enumerate() {
        if a != b {
            diffs += 1;
            if first_diff.is_none() {
                first_diff = Some(i);
            }
        }
    }
    assert_eq!(
        diffs, 0,
        "{label} ({depth:?}): {diffs} differing bytes, first at {first_diff:?}"
    );
}

/// B-1 regression: the reviewer's counterexample. 48x48 input, opaque rect
/// (20,20)-(27,27), thickness 2 -> pad 6 -> roi_top = 14 != 0.
#[test]
fn offset_rect_b1_counterexample_matches_ref() {
    for depth in [Depth::B8, Depth::B16] {
        assert_match(
            "rect_off_t2",
            2.0,
            Direction::Both,
            false,
            (48, 48),
            &[(20, 20, 27, 27)],
            (0, 0),
            depth,
        );
        // Same layout into an expanded output (legacy FrameSetup shape).
        assert_match(
            "rect_off_t2_expanded",
            2.0,
            Direction::Both,
            false,
            (48, 48),
            &[(20, 20, 27, 27)],
            (12, 10),
            depth,
        );
    }
}

/// Content pushed against the right/bottom edges (ROI clamps on the far side)
/// and every direction / show_line_only combination.
#[test]
fn edge_and_direction_placements_match_ref() {
    let layouts: [(&str, &[Rect]); 4] = [
        ("rb_edge", &[(34, 34, 41, 41)]),
        ("tl_offset", &[(6, 6, 13, 13)]),
        ("two_islands", &[(10, 12, 15, 17), (30, 28, 37, 33)]),
        (
            "four_corners",
            &[
                (4, 4, 9, 9),
                (38, 4, 43, 9),
                (4, 38, 9, 43),
                (38, 38, 43, 43),
            ],
        ),
    ];
    for depth in [Depth::B8, Depth::B16] {
        for (name, rects) in &layouts {
            for direction in [Direction::Both, Direction::Inside, Direction::Outside] {
                for show_line_only in [false, true] {
                    assert_match(
                        name,
                        2.0,
                        direction,
                        show_line_only,
                        (48, 48),
                        rects,
                        (0, 0),
                        depth,
                    );
                }
            }
        }
    }
}

/// A 1px vertical line that does NOT span the full height (roi_top/bottom
/// both strictly inside the frame) — the line1px golden family with the ROI
/// origin shifted.
#[test]
fn partial_line_matches_ref() {
    for depth in [Depth::B8, Depth::B16] {
        for (t, b) in [(16usize, 31usize), (5, 42)] {
            assert_match(
                "line1px_partial",
                2.0,
                Direction::Both,
                false,
                (48, 48),
                &[(24, t, 24, b)],
                (0, 0),
                depth,
            );
        }
    }
}

/// Deterministic pseudo-random rectangle layouts: 3 rects per seed, varied
/// thickness (sqrt branch included), non-square expanded outputs.
#[test]
fn random_rect_layouts_match_ref() {
    let mut seed = 0x1234_5678u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    for case in 0..12 {
        let w = 40 + (next() % 25) as usize;
        let h = 30 + (next() % 19) as usize;
        let mut rects = Vec::new();
        for _ in 0..1 + (next() % 3) {
            let rw = 2 + (next() % 8) as usize;
            let rh = 2 + (next() % 8) as usize;
            let l = next() as usize % w.saturating_sub(rw).max(1);
            let t = next() as usize % h.saturating_sub(rh).max(1);
            let l = l.min(w - 1);
            let t = t.min(h - 1);
            rects.push((l, t, (l + rw).min(w - 1), (t + rh).min(h - 1)));
        }
        let thickness = if case % 3 == 0 { 10.0 } else { 2.0 };
        let direction = Direction::from_i32(1 + (next() % 3) as i32).unwrap();
        let dx = (next() % 9) as usize;
        let dy = (next() % 7) as usize;
        for depth in [Depth::B8, Depth::B16] {
            assert_match(
                &format!("random_{case}"),
                thickness,
                direction,
                false,
                (w, h),
                &rects,
                (dx, dy),
                depth,
            );
        }
    }
}
