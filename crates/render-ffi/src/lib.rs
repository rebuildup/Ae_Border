//! Border render-core FFI — C ABI (frame unit) for the AE plugin host layer.
//!
//! Materialized from the shared render-ffi skeleton template
//! (ae-plug `templates/render-ffi-skeleton.rs`, SUPERVISION
//! §5.2/§5.3): AcStatus/AcBuffer/buffer validation/catch_unwind idioms are
//! kept as-is; `AcBorderParams` and the dispatch are product-specific and
//! mirror `ref/ac_abi.h` bit-for-bit (layout test in tests/golden_ffi.rs).
//!
//! Contract:
//! - metadata-only validation first (null, geometry, stride, alignment,
//!   aliasing, overflow); dereferencing only after validation;
//! - panics are caught (`AcStatus::Panic`); no unwind across the boundary;
//! - no global mutable state; every call is independent and thread-safe
//!   (concurrency is exercised in the test suite).

use std::panic::{catch_unwind, AssertUnwindSafe};

use render_core::{Depth, Direction, InputImage, OutputImage, RenderParams};

/// Depth codes (must match the host layer mapping and ref/ac_abi.h).
pub const AC_DEPTH_8: u8 = 8;
pub const AC_DEPTH_16: u8 = 16;
pub const AC_DEPTH_32: u8 = 32;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcGeometry {
    pub width: u32,
    pub height: u32,
    /// Bytes per row. Must be >= width * pixel_size. Padding is preserved.
    pub row_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcBuffer {
    pub ptr: *mut u8,
    pub geom: AcGeometry,
    /// Logical 4ch premultiplied, AE native ARGB memory order (alpha first):
    /// 8 = u8x4, 16 = u16x4 (AE 0..32768 scale), 32 = f32x4.
    pub depth: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcStatus {
    Ok = 0,
    NullArgument = 1,
    InvalidGeometry = 2,
    BufferTooSmall = 3,
    UnsupportedDepth = 4,
    Misaligned = 5,
    Aliased = 6,
    Overflow = 7,
    Panic = 8,
    Internal = 9,
}

/// Product-specific parameters (mirrors `AcBorderParams` in ref/ac_abi.h).
/// All host-side unit conversion (slider scale, PF_Pixel8 color param,
/// downsample passthrough) stays in the C++ host layer; these are the values
/// the old kernel consumed.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcBorderParams {
    /// Raw Stroke Width slider value (`A_FpLong` in the legacy kernel).
    pub thickness: f64,
    /// PF_Pixel8 color param channels (alpha ignored by the kernel).
    pub color_b: u8,
    pub color_g: u8,
    pub color_r: u8,
    pub reserved0: u8,
    /// Raw Threshold slider value cast to `A_u_char` (0..255, 0 = auto).
    pub threshold: u8,
    /// Show-line-only checkbox (0/1).
    pub show_line_only: u8,
    /// Worker threads for the render (1 = legacy default; 0 is treated as 1).
    pub threads: u8,
    pub reserved1: u8,
    /// 1 = Both, 2 = Inside, 3 = Outside.
    pub direction: i32,
    /// in_data->downsample_x/y passthrough.
    pub dsx_num: u32,
    pub dsx_den: u32,
    pub dsy_num: u32,
    pub dsy_den: u32,
}

pub const AC_ERR_CONTEXT: &str = "border_render_frame";

#[inline]
fn pixel_size(depth: u8) -> Result<usize, AcStatus> {
    match depth {
        AC_DEPTH_8 => Ok(4),
        AC_DEPTH_16 => Ok(8),
        AC_DEPTH_32 => Ok(16),
        _ => Err(AcStatus::UnsupportedDepth),
    }
}

struct BufferSliceInfo {
    ptr: *mut u8,
    width: u32,
    height: u32,
    row_bytes: usize,
    depth: u8,
}

/// Validate one buffer. SAFETY: caller guarantees `buf.ptr` is valid for the
/// claimed length for the duration of the call, or this function must not
/// dereference it. It only validates metadata; dereferencing happens after
/// validation.
fn validate_buffer(buf: &AcBuffer, _who: &str) -> Result<BufferSliceInfo, AcStatus> {
    if buf.ptr.is_null() {
        return Err(AcStatus::NullArgument);
    }
    let px = pixel_size(buf.depth)?;
    if buf.geom.width == 0 || buf.geom.height == 0 {
        return Err(AcStatus::InvalidGeometry);
    }
    // Overflow-checked row size and total size.
    let min_row = (buf.geom.width as usize)
        .checked_mul(px)
        .ok_or(AcStatus::Overflow)?;
    if buf.geom.row_bytes < min_row {
        return Err(AcStatus::BufferTooSmall);
    }
    let total = (buf.geom.row_bytes as u64)
        .checked_mul(buf.geom.height as u64)
        .ok_or(AcStatus::Overflow)?;
    if total > usize::MAX as u64 {
        return Err(AcStatus::Overflow);
    }
    // Alignment: at least 2-byte for depth16, 4-byte for depth32.
    let need_align = match buf.depth {
        AC_DEPTH_8 => 1,
        AC_DEPTH_16 => 2,
        _ => 4,
    };
    if !(buf.ptr as usize).is_multiple_of(need_align) {
        return Err(AcStatus::Misaligned);
    }
    Ok(BufferSliceInfo {
        ptr: buf.ptr,
        width: buf.geom.width,
        height: buf.geom.height,
        row_bytes: buf.geom.row_bytes,
        depth: buf.depth,
    })
}

fn check_no_alias(inb: &BufferSliceInfo, outb: &BufferSliceInfo) -> Result<(), AcStatus> {
    // Checked arithmetic (m-3 review note): row_bytes * height or ptr + len
    // can wrap on hostile metadata, which would corrupt the overlap test.
    let span = |b: &BufferSliceInfo| -> Result<(usize, usize), AcStatus> {
        let len = b
            .row_bytes
            .checked_mul(b.height as usize)
            .ok_or(AcStatus::Overflow)?;
        let start = b.ptr as usize;
        let end = start.checked_add(len).ok_or(AcStatus::Overflow)?;
        Ok((start, end))
    };
    let (in_start, in_end) = span(inb)?;
    let (out_start, out_end) = span(outb)?;
    if in_start < out_end && out_start < in_end {
        return Err(AcStatus::Aliased);
    }
    Ok(())
}

/// Frame-unit entry point. `err`, when non-null, always receives the same
/// status as the return value.
///
/// # Safety
/// - `params` must be null or point to a valid `AcBorderParams` for the whole
///   call.
/// - `input`/`output` must be null or point to valid `AcBuffer` whose `ptr`
///   is valid for `row_bytes * height` bytes (aligned per depth) for the whole
///   call.
/// - Buffers must not be mutated concurrently from other threads.
/// - `output` and `input` must not alias.
#[no_mangle]
pub unsafe extern "C" fn border_render_frame(
    params: *const AcBorderParams,
    input: *const AcBuffer,
    output: *mut AcBuffer,
    err: *mut AcStatus,
) -> AcStatus {
    let set_err = |status| {
        if !err.is_null() {
            unsafe { *err = status };
        }
        status
    };
    if params.is_null() || input.is_null() || output.is_null() {
        return set_err(AcStatus::NullArgument);
    }
    let params = unsafe { &*params };
    let in_buf = unsafe { &*input };
    let out_buf = unsafe { &*output };

    let in_info = match validate_buffer(in_buf, "input") {
        Ok(i) => i,
        Err(e) => return set_err(e),
    };
    let out_info = match validate_buffer(out_buf, "output") {
        Ok(i) => i,
        Err(e) => return set_err(e),
    };
    if in_buf.depth != out_buf.depth {
        return set_err(AcStatus::UnsupportedDepth);
    }
    if let Err(e) = check_no_alias(&in_info, &out_info) {
        return set_err(e);
    }

    // Panic containment: never unwind across the FFI boundary.
    let result = catch_unwind(AssertUnwindSafe(|| dispatch(params, &in_info, &out_info)));

    match result {
        Ok(Ok(())) => set_err(AcStatus::Ok),
        Ok(Err(e)) => set_err(e),
        Err(_) => set_err(AcStatus::Panic),
    }
}

/// Product dispatch: build borrowed views over the validated buffers and run
/// the render core.
///
/// SAFETY: `in_info.ptr` / `out_info.ptr` are valid for
/// `row_bytes * height` bytes (host contract; validated metadata-only above),
/// are not mutated concurrently, and do not alias.
fn dispatch(
    params: &AcBorderParams,
    in_info: &BufferSliceInfo,
    out_info: &BufferSliceInfo,
) -> Result<(), AcStatus> {
    let Some(depth) = Depth::from_u8(in_info.depth) else {
        return Err(AcStatus::UnsupportedDepth);
    };
    let Some(direction) = Direction::from_i32(params.direction) else {
        return Err(AcStatus::Internal);
    };
    let in_len = in_info.row_bytes * in_info.height as usize;
    let out_len = out_info.row_bytes * out_info.height as usize;
    // SAFETY: per the border_render_frame safety contract above.
    let input = unsafe {
        let p = in_info.ptr as *const u8;
        InputImage::new(
            std::slice::from_raw_parts(p, in_len),
            in_info.width,
            in_info.height,
            in_info.row_bytes,
            depth,
        )
    };
    // SAFETY: per the border_render_frame safety contract above; the output
    // slice is exclusively borrowed for the duration of the call.
    let core_result = unsafe {
        let p = out_info.ptr;
        let mut output = OutputImage::new(
            std::slice::from_raw_parts_mut(p, out_len),
            out_info.width,
            out_info.height,
            out_info.row_bytes,
            depth,
        );
        let rp = RenderParams {
            thickness: params.thickness,
            color_b: params.color_b,
            color_g: params.color_g,
            color_r: params.color_r,
            threshold: params.threshold,
            direction,
            show_line_only: params.show_line_only != 0,
            dsx: (params.dsx_num, params.dsx_den),
            dsy: (params.dsy_num, params.dsy_den),
        };
        render_core::render(&rp, &input, &mut output, params.threads.max(1) as usize)
    };
    core_result.map_err(|e| match e {
        render_core::CoreError::BadStride => AcStatus::BufferTooSmall,
        render_core::CoreError::BufferTooShort => AcStatus::BufferTooSmall,
    })
}
