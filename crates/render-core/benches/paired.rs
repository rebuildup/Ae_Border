//! Paired (interleaved) A/B bench: Rust core vs the verbatim old kernel.
//!
//! Motivation (Issue #6 / SUPERVISION §5.4, cross-product notification from
//! the sep_color PR #9 finding): the criterion layout in `benches/kernel.rs`
//! measures all rust cases first and all ref cases minutes apart. On
//! memory-bandwidth-bound loads (the light 1px-line cases are copy/scan
//! dominated with a tiny processed-pixel ratio) runner drift between the
//! two blocks shows up as an implementation difference. This bench
//! interleaves the two implementations sample-by-sample: every rust sample
//! is immediately followed by a ref sample, so multiplicative drift cancels
//! out of the per-pair rust/ref ratio.
//!
//! Cases are the ADR-0005 loads (1080p/4K × light/heavy), with the same
//! inputs/params as `benches/kernel.rs`.
//!
//! Run: cargo bench --manifest-path crates/Cargo.toml -p render-core --bench paired
//! The tail of the output is a `PAIRED_RESULTS` JSON line for
//! verify/bench/results_ci_<run>_paired.json.

use std::hint::black_box;
use std::time::Instant;

use refsys::{AcBorderParams, AcBuffer, AcGeometry};

fn make_input(w: usize, h: usize, kind: &str) -> Vec<u8> {
    let px = 4usize;
    let mut buf = vec![0u8; w * h * px];
    match kind {
        "light" => {
            let x = w / 2;
            for y in 0..h {
                let o = y * w * px + x * px;
                buf[o] = 255;
                buf[o + 1] = 200;
                buf[o + 2] = 120;
                buf[o + 3] = 30;
            }
        }
        "heavy" => {
            for y in 0..h {
                for x in 0..w {
                    let o = (y * w + x) * px;
                    buf[o] = 255;
                    buf[o + 1] = (x % 256) as u8;
                    buf[o + 2] = (y % 256) as u8;
                    buf[o + 3] = ((x + y) % 256) as u8;
                }
            }
        }
        _ => unreachable!(),
    }
    buf
}

/// Legacy host-side expansion (FrameSetup math): outside thickness only
/// (same as `benches/kernel.rs`).
fn expansion_px(thickness: f64, direction: i32) -> usize {
    let pixel_thickness = if thickness <= 0.0 {
        0.0
    } else if thickness <= 10.0 {
        thickness as f32
    } else {
        10.0_f32 + 40.0_f32 * (((thickness - 10.0) / 90.0) as f32).sqrt()
    };
    let outside = if direction == 1 {
        pixel_thickness * 0.5
    } else if direction == 3 {
        pixel_thickness
    } else {
        0.0
    };
    if outside > 0.0 {
        (outside + 1.0 + 1.0).ceil() as usize
    } else {
        0
    }
}

fn ac_params(thickness: f64) -> AcBorderParams {
    AcBorderParams {
        thickness,
        color_b: 0,
        color_g: 0,
        color_r: 255,
        reserved0: 0,
        threshold: 0,
        show_line_only: 0,
        threads: 1,
        reserved1: 0,
        direction: 1, // Both
        dsx_num: 1,
        dsx_den: 1,
        dsy_num: 1,
        dsy_den: 1,
    }
}

fn transmute_params(p: &AcBorderParams) -> &render_ffi::AcBorderParams {
    // The two crates declare layout-identical AcBorderParams (layout test in
    // render-ffi tests/golden_ffi.rs); reinterpret through the raw pointer.
    let ptr = p as *const AcBorderParams as *const render_ffi::AcBorderParams;
    // SAFETY: both types are #[repr(C)] with an identical field layout,
    // pinned by render-ffi's golden_ffi layout test.
    unsafe { &*ptr }
}

fn median(sorted: &[f64]) -> f64 {
    sorted[sorted.len() / 2]
}

/// One paired case: (label, rust_med_ms, rust_min_ms, ref_med_ms, ref_min_ms,
/// paired_ratio_median). `fresh` selects the buffer policy:
/// - false: steady state, buffers reused across samples (the AE-like
///   steady-render cost, immune to first-touch page faults);
/// - true: fresh clone + fresh zeroed output per iteration, matching the
///   criterion `iter_batched(PerIteration)` policy of benches/kernel.rs
///   (setup untimed, first-touch costs land in the timed region).
#[allow(clippy::too_many_arguments)]
fn run_case(
    label: &str,
    w: usize,
    h: usize,
    kind: &str,
    thickness: f64,
    fresh: bool,
) -> (String, f64, f64, f64, f64, f64) {
    let input = make_input(w, h, kind);
    let exp = expansion_px(thickness, 1);
    let out_w = w + 2 * exp;
    let out_h = h + 2 * exp;
    let out_len = out_w * out_h * 4;

    let params = ac_params(thickness);
    let ffi_params = transmute_params(&params);

    let in_geom = AcGeometry {
        width: w as u32,
        height: h as u32,
        row_bytes: w * 4,
    };
    let out_geom = AcGeometry {
        width: out_w as u32,
        height: out_h as u32,
        row_bytes: out_w * 4,
    };
    let ffi_in_geom = render_ffi::AcGeometry {
        width: in_geom.width,
        height: in_geom.height,
        row_bytes: in_geom.row_bytes,
    };
    let ffi_out_geom = render_ffi::AcGeometry {
        width: out_geom.width,
        height: out_geom.height,
        row_bytes: out_geom.row_bytes,
    };

    // Interleaved timing: one rust sample immediately followed by one ref
    // sample ("pair"), repeated. Both sides of a pair see the same machine
    // state; the per-pair ratio t_rust/t_ref cancels multiplicative drift.
    // In the fresh policy the per-iteration setup (input clone + zeroed
    // output) runs UNTIMED before the timed call, matching criterion's
    // iter_batched(PerIteration) so first-touch costs land in the timed
    // region exactly as they do for benches/kernel.rs.
    let pairs = 30usize;
    let mut t_rust: Vec<f64> = Vec::with_capacity(pairs);
    let mut t_ref: Vec<f64> = Vec::with_capacity(pairs);

    let mut in_rust = input.clone();
    let mut out_rust = vec![0u8; out_len];
    let mut in_ref = input.clone();
    let mut out_ref = vec![0u8; out_len];

    let call_rust = |in_rust: &mut Vec<u8>, out_rust: &mut Vec<u8>| {
        let mut err = render_ffi::AcStatus::Ok;
        // SAFETY: bench buffers are valid for the call and do not alias.
        unsafe {
            render_ffi::border_render_frame(
                ffi_params,
                &render_ffi::AcBuffer {
                    ptr: in_rust.as_mut_ptr(),
                    geom: ffi_in_geom,
                    depth: 8,
                },
                &mut render_ffi::AcBuffer {
                    ptr: out_rust.as_mut_ptr(),
                    geom: ffi_out_geom,
                    depth: 8,
                },
                &mut err,
            );
        }
        assert_eq!(err, render_ffi::AcStatus::Ok, "rust render failed");
    };
    let call_ref = |in_ref: &mut Vec<u8>, out_ref: &mut Vec<u8>| {
        // SAFETY: bench buffers are valid for the call and do not alias;
        // refsys::ref_render is the safe Rust wrapper over the C ABI.
        refsys::ref_render(
            &params,
            &AcBuffer {
                ptr: in_ref.as_mut_ptr(),
                geom: in_geom,
                depth: 8,
            },
            &mut AcBuffer {
                ptr: out_ref.as_mut_ptr(),
                geom: out_geom,
                depth: 8,
            },
        );
    };

    // Warmup both paths (page faults, caches, branch predictors).
    for k in 0..6 {
        if k % 2 == 0 {
            call_rust(&mut in_rust, &mut out_rust);
        } else {
            call_ref(&mut in_ref, &mut out_ref);
        }
    }
    for k in 0..2 * pairs {
        if fresh {
            // Untimed per-iteration setup (both implementations get the
            // identical fresh-buffer treatment).
            in_rust = input.clone();
            out_rust = vec![0u8; out_len];
            in_ref = input.clone();
            out_ref = vec![0u8; out_len];
        }
        let t = Instant::now();
        if k % 2 == 0 {
            call_rust(&mut in_rust, &mut out_rust);
            t_rust.push(black_box(t.elapsed()).as_secs_f64() * 1e3);
        } else {
            call_ref(&mut in_ref, &mut out_ref);
            t_ref.push(black_box(t.elapsed()).as_secs_f64() * 1e3);
        }
    }
    // Pair k is (t_rust[k], t_ref[k]) in time order; compute the paired
    // ratios BEFORE sorting, then sort for the marginal medians/minima.
    let mut ratios: Vec<f64> = t_rust
        .iter()
        .zip(t_ref.iter())
        .map(|(&r, &f)| r / f)
        .collect();
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ratio_med = median(&ratios);
    t_rust.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t_ref.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        label.to_string(),
        median(&t_rust),
        t_rust[0],
        median(&t_ref),
        t_ref[0],
        ratio_med,
    )
}

fn main() {
    let cases = [
        ("1080p_light_1px", 1920usize, 1080usize, "light", 2.0_f64),
        ("1080p_heavy_full", 1920, 1080, "heavy", 100.0),
        ("4k_light_1px", 3840, 2160, "light", 2.0),
        ("4k_heavy_full", 3840, 2160, "heavy", 100.0),
    ];
    let mut json = String::from("{\"cases\":[");
    for (i, (label, w, h, kind, thickness)) in cases.iter().enumerate() {
        // Steady policy first (primary, AE-like series), then the fresh
        // criterion-policy series for the same case.
        let (_, rm_s, rmin_s, dm_s, fmin_s, ratio_s) =
            run_case(label, *w, *h, kind, *thickness, false);
        let (_, rm_f, rmin_f, dm_f, fmin_f, ratio_f) =
            run_case(label, *w, *h, kind, *thickness, true);
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"id\":\"{label}\",\
\"steady\":{{\"rust_median_ms\":{rm_s:.6},\"rust_min_ms\":{rmin_s:.6},\"ref_median_ms\":{dm_s:.6},\"ref_min_ms\":{fmin_s:.6},\"paired_ratio_median\":{ratio_s:.6}}},\
\"fresh\":{{\"rust_median_ms\":{rm_f:.6},\"rust_min_ms\":{rmin_f:.6},\"ref_median_ms\":{dm_f:.6},\"ref_min_ms\":{fmin_f:.6},\"paired_ratio_median\":{ratio_f:.6}}}}}"
        ));
    }
    json.push_str("]}");
    println!("PAIRED_RESULTS {json}");
}
