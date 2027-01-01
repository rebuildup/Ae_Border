//! Border render core — AE-independent port of the legacy `Border.cpp` render
//! path (Issue #4).
//!
//! Scope: the *live* legacy render path only — `PF_Cmd_FRAME_SETUP`-sized
//! buffers filled by `PF_Cmd_RENDER` (`Render` in `ref/Border_legacy.cpp`).
//! The legacy `PreRender`/`SmartRender` functions are dead code (the legacy
//! `EffectMain` rejects `PF_Cmd_SMART_*`) and are not ported.
//!
//! Numerical contract: every expression is transcribed from
//! `ref/Border_legacy.cpp` (commit bc13272) with identical operation order and
//! widths so integer depths are bit-exact against the ref harness golden
//! values (`verify/golden/`). Do not "simplify" float expressions here
//! without regenerating goldens and proving equivalence.

pub mod kernel;

mod params;

pub use params::{Direction, RenderParams};

/// Channel depth of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    /// Logical 4ch premultiplied, AE native ARGB order (u8x4), alpha 0..255.
    B8,
    /// Logical 4ch premultiplied, AE native ARGB order (u16x4), 0..32768 channel scale.
    B16,
    /// Logical 4ch premultiplied, AE native ARGB order (f32x4), 0..1 float channels.
    B32,
}

impl Depth {
    #[must_use]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            8 => Some(Self::B8),
            16 => Some(Self::B16),
            32 => Some(Self::B32),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u8(self) -> u8 {
        match self {
            Self::B8 => 8,
            Self::B16 => 16,
            Self::B32 => 32,
        }
    }

    #[must_use]
    pub fn pixel_size(self) -> usize {
        match self {
            Self::B8 => 4,
            Self::B16 => 8,
            Self::B32 => 16,
        }
    }
}

/// Read-only view over a caller-owned pixel buffer. Rows may have padding
/// (`row_bytes` >= `width * depth.pixel_size()`); padding is never read
/// meaningfully nor written.
#[derive(Clone, Copy, Debug)]
pub struct InputImage<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub row_bytes: usize,
    pub depth: Depth,
}

/// Writable view over a caller-owned pixel buffer.
#[derive(Debug)]
pub struct OutputImage<'a> {
    pub data: &'a mut [u8],
    pub width: u32,
    pub height: u32,
    pub row_bytes: usize,
    pub depth: Depth,
}

impl<'a> InputImage<'a> {
    /// SAFETY-free construction from a borrowed slice; the slice must cover
    /// `row_bytes * height` bytes.
    pub fn new(data: &'a [u8], width: u32, height: u32, row_bytes: usize, depth: Depth) -> Self {
        Self {
            data,
            width,
            height,
            row_bytes,
            depth,
        }
    }

    #[must_use]
    pub fn min_row_bytes(&self) -> usize {
        self.width as usize * self.depth.pixel_size()
    }
}

impl<'a> OutputImage<'a> {
    pub fn new(
        data: &'a mut [u8],
        width: u32,
        height: u32,
        row_bytes: usize,
        depth: Depth,
    ) -> Self {
        Self {
            data,
            width,
            height,
            row_bytes,
            depth,
        }
    }

    #[must_use]
    pub fn min_row_bytes(&self) -> usize {
        self.width as usize * self.depth.pixel_size()
    }
}

/// Kernel-level error. Buffer/geometry validation proper happens at the FFI
/// boundary (`render-ffi`); the core itself assumes well-formed views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreError {
    /// Row padding smaller than the pixel row (malformed view).
    BadStride,
    /// Buffer slice shorter than `row_bytes * height`.
    BufferTooShort,
}

/// Renders one frame with the legacy-equivalent algorithm.
///
/// * `params` — raw kernel parameters (see [`RenderParams`]).
/// * `threads` — worker threads to use (`1` = the legacy default behavior;
///   results are identical for any `threads` — the work is per-row and pure).
///
/// # Errors
/// Returns [`CoreError`] only for malformed views.
pub fn render(
    params: &RenderParams,
    input: &InputImage,
    output: &mut OutputImage,
    threads: usize,
) -> Result<(), CoreError> {
    if input.row_bytes < input.min_row_bytes() || output.row_bytes < output.min_row_bytes() {
        return Err(CoreError::BadStride);
    }
    let need = |w: u32, rb: usize| (rb * w as usize) as u64;
    if (input.data.len() as u64) < need(input.height, input.row_bytes)
        || (output.data.len() as u64) < need(output.height, output.row_bytes)
    {
        return Err(CoreError::BufferTooShort);
    }
    let threads = threads.max(1);
    kernel::render_frame(params, input, output, threads);
    Ok(())
}
