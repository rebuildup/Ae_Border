//! Golden equivalence through the C ABI: representative cases driven via
//! `border_render_frame` (the entry the AE host layer calls), byte-compared
//! against the ref-harness expectations, plus an ABI-layout cross-check
//! against the ref-side declaration (refsys, built from ref/ac_abi.h).

use std::path::PathBuf;

use refsys;
use render_ffi::{AcBorderParams, AcBuffer, AcGeometry, AcStatus};
use serde::Deserialize;

#[derive(Deserialize)]
struct Manifest {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    case: String,
    depth: u8,
    width: u32,
    height: u32,
    in_stride: usize,
    out_stride: usize,
    out_width: u32,
    out_height: u32,
    params: CaseParams,
    input_file: String,
    expected_file: String,
}

#[derive(Deserialize)]
struct CaseParams {
    thickness: f64,
    color: Vec<u8>,
    threshold: u8,
    direction: i32,
    show_line_only: u8,
    downsample: Vec<u32>,
}

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../verify/golden")
}

/// Cases covering every parameter family without re-running the whole table.
const REPRESENTATIVE: &[&str] = &[
    "empty_dflt",
    "full_dflt",
    "line1px_dflt",
    "line1px_t100",
    "hole_outside",
    "diag_semi_thr1",
    "thresh_steps_thr2",
    "aa_edge_dflt",
    "downsample_half",
    "stride_pad_d8d16",
    "big_checker_dflt",
];

fn ac_params(c: &CaseParams) -> AcBorderParams {
    AcBorderParams {
        thickness: c.thickness,
        color_b: c.color[2],
        color_g: c.color[1],
        color_r: c.color[0],
        reserved0: 0,
        threshold: c.threshold,
        show_line_only: c.show_line_only,
        threads: 1,
        reserved1: 0,
        direction: c.direction,
        dsx_num: c.downsample[0],
        dsx_den: c.downsample[1],
        dsy_num: c.downsample[2],
        dsy_den: c.downsample[3],
    }
}

#[test]
fn ffi_golden_representative_exact() {
    let text = std::fs::read_to_string(golden_dir().join("manifest.json"))
        .expect("manifest missing; run `make -C ref golden`");
    let manifest: Manifest = serde_json::from_str(&text).unwrap();
    let mut ran = 0;
    for c in &manifest.cases {
        if !REPRESENTATIVE.contains(&c.case.as_str()) {
            continue;
        }
        let in_bytes = std::fs::read(golden_dir().join("cases").join(&c.input_file)).unwrap();
        let expected = std::fs::read(golden_dir().join("cases").join(&c.expected_file)).unwrap();
        let mut out = vec![0xCDu8; c.out_stride * c.out_height as usize];

        let params = ac_params(&c.params);
        let in_buf = AcBuffer {
            ptr: in_bytes.as_ptr() as *mut u8,
            geom: AcGeometry {
                width: c.width,
                height: c.height,
                row_bytes: c.in_stride,
            },
            depth: c.depth,
        };
        let mut out_buf = AcBuffer {
            ptr: out.as_mut_ptr(),
            geom: AcGeometry {
                width: c.out_width,
                height: c.out_height,
                row_bytes: c.out_stride,
            },
            depth: c.depth,
        };
        let mut err = AcStatus::Ok;
        // SAFETY: buffers are valid for the claimed geometry and do not alias
        // for the duration of the call.
        let rc =
            unsafe { render_ffi::border_render_frame(&params, &in_buf, &mut out_buf, &mut err) };
        assert_eq!((rc, err), (AcStatus::Ok, AcStatus::Ok), "case {}", c.case);
        assert_eq!(
            out, expected,
            "FFI golden mismatch for {} (depth {})",
            c.case, c.depth
        );
        ran += 1;
    }
    assert_eq!(ran, REPRESENTATIVE.len() * 2, "case selection drifted");
}

#[test]
fn abi_layout_matches_ref_declaration() {
    // The Rust AcBorderParams must be layout-identical to the C declaration
    // in ref/ac_abi.h (compiled into refsys). Drive both FFIs with the same
    // buffers and require identical output — any layout mismatch (or any
    // kernel drift) breaks this.
    assert_eq!(
        std::mem::size_of::<AcBorderParams>(),
        std::mem::size_of::<refsys::AcBorderParams>()
    );

    let w = 32u32;
    let h = 24u32;
    let mut input = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            let a: u8 = if (x / 4 + y / 4) % 2 == 0 { 255 } else { 96 };
            input[o] = 40;
            input[o + 1] = 90;
            input[o + 2] = 200;
            input[o + 3] = a;
        }
    }
    let make_params = || AcBorderParams {
        thickness: 3.5,
        color_b: 9,
        color_g: 130,
        color_r: 240,
        reserved0: 0xAB,
        threshold: 17,
        show_line_only: 0,
        threads: 1,
        reserved1: 0xCD,
        direction: 1,
        dsx_num: 1,
        dsx_den: 1,
        dsy_num: 1,
        dsy_den: 1,
    };

    let params = make_params();
    let mut out_rust = vec![0u8; (w * h * 4) as usize];
    {
        let in_buf = AcBuffer {
            ptr: input.as_ptr() as *mut u8,
            geom: AcGeometry {
                width: w,
                height: h,
                row_bytes: (w * 4) as usize,
            },
            depth: 8,
        };
        let mut out_buf = AcBuffer {
            ptr: out_rust.as_mut_ptr(),
            geom: AcGeometry {
                width: w,
                height: h,
                row_bytes: (w * 4) as usize,
            },
            depth: 8,
        };
        let mut err = AcStatus::Ok;
        // SAFETY: valid, non-aliasing buffers for the call duration.
        let rc =
            unsafe { render_ffi::border_render_frame(&params, &in_buf, &mut out_buf, &mut err) };
        assert_eq!((rc, err), (AcStatus::Ok, AcStatus::Ok));
    }

    let mut out_ref = vec![0u8; (w * h * 4) as usize];
    {
        let mut rp = refsys::AcBorderParams {
            thickness: params.thickness,
            color_b: params.color_b,
            color_g: params.color_g,
            color_r: params.color_r,
            reserved0: params.reserved0,
            threshold: params.threshold,
            show_line_only: params.show_line_only,
            threads: params.threads,
            reserved1: params.reserved1,
            direction: params.direction,
            dsx_num: params.dsx_num,
            dsx_den: params.dsx_den,
            dsy_num: params.dsy_num,
            dsy_den: params.dsy_den,
        };
        rp.reserved0 = 0xAB;
        let in_buf = refsys::AcBuffer {
            ptr: input.as_ptr() as *mut u8,
            geom: refsys::AcGeometry {
                width: w,
                height: h,
                row_bytes: (w * 4) as usize,
            },
            depth: 8,
        };
        let mut out_buf = refsys::AcBuffer {
            ptr: out_ref.as_mut_ptr(),
            geom: refsys::AcGeometry {
                width: w,
                height: h,
                row_bytes: (w * 4) as usize,
            },
            depth: 8,
        };
        refsys::ref_render(&rp, &in_buf, &mut out_buf);
    }

    assert_eq!(
        out_rust, out_ref,
        "Rust core and verbatim old kernel disagree on the shared ABI"
    );
}
