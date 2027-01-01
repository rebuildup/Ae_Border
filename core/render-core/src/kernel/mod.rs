//! Render kernel modules (exact transcriptions; see module docs).

pub mod bounds;
pub mod math;
pub mod parallel;
pub mod render;
pub mod sdf;

pub use render::render_frame;
