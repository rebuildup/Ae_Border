//! Kernel bench: Rust core vs verbatim old kernel (ref harness, cc -O2), both
//! behind the same C ABI, same inputs (SUPERVISION §5.4 / Issue #4 受入3).
//!
//! Cases: 1080p / 4K × light (1px line, default thickness) / heavy (full
//! opaque frame, thickness 100 -> sqrt branch, whole-frame SDF + stroke).
//! Host-side buffer expansion (legacy FrameSetup math) is reproduced here so
//! both implementations render identical expanded output buffers.
//!
//! Run: cargo bench --manifest-path crates/Cargo.toml -p render-core
//! The old kernel's internal parallelism is controlled by BORDER_THREADS
//! (default 1); the Rust core's by AcBorderParams.threads (default 1 here).

use std::cell::RefCell;

use criterion::{criterion_group, criterion_main, BatchSize, Criterion};
use refsys::{AcBorderParams, AcBuffer, AcGeometry};
use render_core::{Depth, InputImage, OutputImage, RenderParams};

fn make_input(w: usize, h: usize, kind: &str) -> Vec<u8> {
    let px = 4usize;
    let mut buf = vec![0u8; w * h * px];
    match kind {
        "light" => {
            // 1px vertical line, opaque, colored.
            // AE native ARGB order: alpha first.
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
            // Fully opaque frame with color variation (whole-frame ROI).
            // AE native ARGB order: alpha first.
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

/// Legacy host-side expansion (FrameSetup math): outside thickness only.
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

fn bench_case(c: &mut Criterion, label: &str, w: usize, h: usize, kind: &str, thickness: f64) {
    let input = make_input(w, h, kind);
    let exp = expansion_px(thickness, 1);
    let out_w = w + 2 * exp;
    let out_h = h + 2 * exp;
    let out_len = out_w * out_h * 4;

    // --- Rust core (via the render-ffi C ABI) ---
    {
        let group_name = format!("rust_core/{label}");
        let params = ac_params(thickness);
        let in_buf_cell = RefCell::new(input.clone());
        c.bench_function(&group_name, |b| {
            b.iter_batched(
                || (in_buf_cell.borrow().clone(), vec![0u8; out_len], params),
                |(inp, outp, params)| {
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
                    let mut err = render_ffi::AcStatus::Ok;
                    // SAFETY: bench buffers are valid for the call and do not alias.
                    unsafe {
                        render_ffi::border_render_frame(
                            &std::mem::transmute::<
                                refsys::AcBorderParams,
                                render_ffi::AcBorderParams,
                            >(params),
                            &render_ffi::AcBuffer {
                                ptr: inp.as_ptr() as *mut u8,
                                geom: transmute_geom(in_geom),
                                depth: 8,
                            },
                            &mut render_ffi::AcBuffer {
                                ptr: outp.as_ptr() as *mut u8,
                                geom: transmute_geom(out_geom),
                                depth: 8,
                            },
                            &mut err,
                        )
                    };
                    assert_eq!(err, render_ffi::AcStatus::Ok);
                },
                BatchSize::PerIteration,
            )
        });
    }

    // --- Old kernel (ref harness, cc -O2, via ref FFI) ---
    {
        let group_name = format!("ref_old/{label}");
        let params = ac_params(thickness);
        let in_buf_cell = RefCell::new(input.clone());
        c.bench_function(&group_name, |b| {
            b.iter_batched(
                || (in_buf_cell.borrow().clone(), vec![0u8; out_len], params),
                |(inp, outp, params)| {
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
                    refsys::ref_render(
                        &params,
                        &AcBuffer {
                            ptr: inp.as_ptr() as *mut u8,
                            geom: in_geom,
                            depth: 8,
                        },
                        &mut AcBuffer {
                            ptr: outp.as_ptr() as *mut u8,
                            geom: out_geom,
                            depth: 8,
                        },
                    );
                },
                BatchSize::PerIteration,
            )
        });
    }
}

fn transmute_geom(g: AcGeometry) -> render_ffi::AcGeometry {
    render_ffi::AcGeometry {
        width: g.width,
        height: g.height,
        row_bytes: g.row_bytes,
    }
}

fn bench_core(c: &mut Criterion) {
    bench_case(c, "1080p_light_1px", 1920, 1080, "light", 2.0);
    bench_case(c, "1080p_heavy_full", 1920, 1080, "heavy", 100.0);
    bench_case(c, "4k_light_1px", 3840, 2160, "light", 2.0);
    bench_case(c, "4k_heavy_full", 3840, 2160, "heavy", 100.0);
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20);
    targets = bench_core
}
criterion_main!(benches);

// Keep the direct-API path exercised once so the bench also fails loudly if
// the safe API drifts (no-op at bench runtime).
#[allow(dead_code)]
fn api_smoke(w: usize, h: usize, input: &[u8]) {
    let params = RenderParams::default();
    let inp = InputImage::new(input, w as u32, h as u32, w * 4, Depth::B8);
    let mut out = vec![0u8; w * h * 4];
    let mut output = OutputImage::new(&mut out, w as u32, h as u32, w * 4, Depth::B8);
    let _ = render_core::render(&params, &inp, &mut output, 1);
}
