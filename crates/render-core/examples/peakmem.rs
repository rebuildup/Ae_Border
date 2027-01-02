//! Peak-memory probe for the CI bench job (SUPERVISION §5.4): renders the 4K
//! heavy bench case ONCE through each implementation in this process and
//! prints the process peak RSS (VmHWM from /proc/self/status) as JSON.
//!
//! The bench job runs this example once per implementation (`rust` / `ref`)
//! and records both values next to the criterion timings, so the A/B
//! comparison covers peak memory as well as latency. The input and output
//! buffers are identical for both sides (same as benches/kernel.rs), so the
//! VmHWM difference is attributable to the kernel work arrays.
//!
//! Run:
//!   cargo run --release --manifest-path crates/Cargo.toml -p render-core \
//!     --example peakmem -- rust|ref

use refsys::{AcBorderParams, AcBuffer, AcGeometry};

/// Same input construction as benches/kernel.rs (4K heavy, ARGB, opaque).
fn make_input(w: usize, h: usize) -> Vec<u8> {
    let px = 4usize;
    let mut buf = vec![0u8; w * h * px];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * px;
            buf[o] = 255;
            buf[o + 1] = (x % 256) as u8;
            buf[o + 2] = (y % 256) as u8;
            buf[o + 3] = ((x + y) % 256) as u8;
        }
    }
    buf
}

/// Legacy host-side expansion (FrameSetup math), as in benches/kernel.rs.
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

/// Peak resident set size in kB (VmHWM) of this process.
fn peak_rss_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.trim().trim_end_matches("kB").trim().parse().ok();
        }
    }
    None
}

fn main() {
    let which = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "usage: peakmem rust|ref".into());
    let (w, h) = (3840usize, 2160usize);
    let thickness = 100.0_f64;
    let exp = expansion_px(thickness, 1);
    let out_w = w + 2 * exp;
    let out_h = h + 2 * exp;
    let input = make_input(w, h);
    let mut output = vec![0u8; out_w * out_h * 4];
    let params = ac_params(thickness);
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

    match which.as_str() {
        "rust" => {
            let mut err = render_ffi::AcStatus::Ok;
            // SAFETY: the buffers are valid for the call and do not alias.
            unsafe {
                render_ffi::border_render_frame(
                    &std::mem::transmute::<refsys::AcBorderParams, render_ffi::AcBorderParams>(
                        params,
                    ),
                    &render_ffi::AcBuffer {
                        ptr: input.as_ptr() as *mut u8,
                        geom: render_ffi::AcGeometry {
                            width: in_geom.width,
                            height: in_geom.height,
                            row_bytes: in_geom.row_bytes,
                        },
                        depth: 8,
                    },
                    &mut render_ffi::AcBuffer {
                        ptr: output.as_mut_ptr(),
                        geom: render_ffi::AcGeometry {
                            width: out_geom.width,
                            height: out_geom.height,
                            row_bytes: out_geom.row_bytes,
                        },
                        depth: 8,
                    },
                    &mut err,
                )
            };
            assert_eq!(err, render_ffi::AcStatus::Ok, "rust core render failed");
        }
        "ref" => {
            refsys::ref_render(
                &params,
                &AcBuffer {
                    ptr: input.as_ptr() as *mut u8,
                    geom: in_geom,
                    depth: 8,
                },
                &mut AcBuffer {
                    ptr: output.as_mut_ptr(),
                    geom: out_geom,
                    depth: 8,
                },
            );
        }
        other => {
            eprintln!("unknown impl: {other} (expected rust|ref)");
            std::process::exit(2);
        }
    }
    std::mem::drop(output);
    std::mem::drop(input);

    let hwm = peak_rss_kb();
    println!(
        "{}",
        serde_json::json!({
            "impl": which,
            "case": "4k_heavy_full",
            "thickness": thickness,
            "peak_rss_kb": hwm,
            "vm_hwm_available": hwm.is_some(),
        })
    );
}
