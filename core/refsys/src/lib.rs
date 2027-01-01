//! Safe wrapper over the verbatim old kernel compiled with cc (-O2).
//!
//! Mirrors the C ABI declared in ref/ac_abi.h (AcGeometry / AcBuffer /
//! AcBorderParams / AcStatus). The old kernel reads `BORDER_THREADS` from the
//! environment for its internal parallelism (default 1), so bench processes
//! control it via env, not via `threads` (which only applies to the Rust core).

#![allow(non_snake_case, non_camel_case_types)]

use std::os::raw::{c_int, c_uchar};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcGeometry {
    pub width: u32,
    pub height: u32,
    pub row_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcBuffer {
    pub ptr: *mut u8,
    pub geom: AcGeometry,
    pub depth: c_uchar,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcBorderParams {
    pub thickness: f64,
    pub color_b: u8,
    pub color_g: u8,
    pub color_r: u8,
    pub reserved0: u8,
    pub threshold: u8,
    pub show_line_only: u8,
    pub threads: u8,
    pub reserved1: u8,
    pub direction: i32,
    pub dsx_num: u32,
    pub dsx_den: u32,
    pub dsy_num: u32,
    pub dsy_den: u32,
}

pub const AC_STATUS_OK: c_int = 0;

extern "C" {
    fn ref_border_render_frame(
        params: *const AcBorderParams,
        input: *const AcBuffer,
        output: *mut AcBuffer,
        err: *mut c_int,
    ) -> c_int;
}

/// Runs the old kernel on the given buffers. Panics on FFI-reported failure
/// (bench inputs are always well-formed).
///
/// # Panics
/// If the ref FFI returns a non-Ok status.
pub fn ref_render(params: &AcBorderParams, input: &AcBuffer, output: &mut AcBuffer) {
    let mut err: c_int = 0;
    // SAFETY: bench call; pointers point to valid buffers for the call.
    let rc = unsafe { ref_border_render_frame(params, input, output, &mut err) };
    assert_eq!(rc, AC_STATUS_OK, "ref kernel failed: rc={rc} err={err}");
}
