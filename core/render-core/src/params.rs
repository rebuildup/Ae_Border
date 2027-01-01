//! Raw kernel parameters — exactly the values the legacy kernel consumed,
//! before any AE unit conversion (which stays in the C++ host layer).

/// Direction popup values (legacy `DIRECTION_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Both = 1,
    Inside = 2,
    Outside = 3,
}

impl Direction {
    #[must_use]
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            1 => Some(Self::Both),
            2 => Some(Self::Inside),
            3 => Some(Self::Outside),
            _ => None,
        }
    }
}

/// Legacy-equivalent kernel parameters.
#[derive(Clone, Copy, Debug)]
pub struct RenderParams {
    /// Raw Stroke Width slider value (`PF_FpLong` in the legacy kernel).
    pub thickness: f64,
    /// Stroke color as the legacy `PF_Pixel8` color param (B, G, R; alpha is
    /// ignored by the kernel — the stroke is always opaque).
    pub color_b: u8,
    pub color_g: u8,
    pub color_r: u8,
    /// Raw Threshold slider value cast to `A_u_char` (0..255). `0` = "auto"
    /// (the kernel substitutes 128 for the SDF threshold).
    pub threshold: u8,
    /// Stroke direction.
    pub direction: Direction,
    /// "Show line only" checkbox.
    pub show_line_only: bool,
    /// `in_data->downsample_x` passthrough (num, den).
    pub dsx: (u32, u32),
    /// `in_data->downsample_y` passthrough (num, den).
    pub dsy: (u32, u32),
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            thickness: 2.0,
            color_b: 0,
            color_g: 0,
            color_r: 255,
            threshold: 0,
            direction: Direction::Both,
            show_line_only: false,
            dsx: (1, 1),
            dsy: (1, 1),
        }
    }
}
