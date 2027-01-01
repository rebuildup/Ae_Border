//! Solid-bounds scan — legacy `BorderGetSolidBounds` (raw alpha threshold
//! compare over the full input; the result is order-independent so the
//! parallel decomposition does not affect values).

use crate::{Depth, InputImage};

#[derive(Clone, Copy, Debug)]
pub struct RectI {
    pub left: i64,
    pub top: i64,
    pub right: i64,
    pub bottom: i64,
}

/// Returns the bounding box of pixels with `alpha > threshold`, or `None`
/// when the input has no solid pixel.
///
/// Legacy compares *raw* channel values (`u8 > threshold8`, `u16 >
/// threshold16`); for the new 32bpp path the normalized alpha is compared
/// against `threshold8 / 255` (no legacy baseline exists, see the contract
/// doc).
pub fn solid_bounds(
    input: &InputImage,
    threshold8: u8,
    threshold16: u16,
    threads: usize,
) -> Option<RectI> {
    let w = input.width as i64;
    let h = input.height as i64;
    let px = input.depth.pixel_size();
    let row_bytes = input.row_bytes;
    let data = input.data;
    let threads = threads.max(1).min(h.max(1) as usize);

    let chunk = (h + threads as i64 - 1) / threads as i64;
    // Per row: the bounding box only needs each row's FIRST and LAST solid
    // x (min/max merges are order-independent), so scan with position from
    // the front and rposition from the back instead of touching every pixel.
    // Values are identical to the legacy per-pixel scan; the golden suite
    // proves it byte-exact.
    let scan = move |y0: i64, y1: i64| -> (i64, i64, i64, i64) {
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = -1i64;
        let mut max_y = -1i64;
        let row_px = w as usize * px;
        match input.depth {
            Depth::B8 => {
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..y as usize * row_bytes + row_px];
                    if let Some(first) = row.chunks_exact(px).position(|c| c[0] > threshold8) {
                        let last = row
                            .chunks_exact(px)
                            .rposition(|c| c[0] > threshold8)
                            .unwrap();
                        min_x = min_x.min(first as i64);
                        max_x = max_x.max(last as i64);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            Depth::B16 => {
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..y as usize * row_bytes + row_px];
                    if let Some(first) = row
                        .chunks_exact(px)
                        .position(|c| u16::from_ne_bytes([c[0], c[1]]) > threshold16)
                    {
                        let last = row
                            .chunks_exact(px)
                            .rposition(|c| u16::from_ne_bytes([c[0], c[1]]) > threshold16)
                            .unwrap();
                        min_x = min_x.min(first as i64);
                        max_x = max_x.max(last as i64);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            Depth::B32 => {
                // AE native ARGB order: alpha is the first f32 of each pixel.
                // (The legacy-style scan read a BGRA-style offset of +12; the
                // kernel contract fixes the physical order to AE native, and
                // the legacy host never had a 32bpp path to stay compatible
                // with, so this now matches `AlphaSource::alpha`.)
                let thr = threshold8 as f32 / 255.0_f32;
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..y as usize * row_bytes + row_px];
                    if let Some(first) = row
                        .chunks_exact(px)
                        .position(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]) > thr)
                    {
                        let last = row
                            .chunks_exact(px)
                            .rposition(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]) > thr)
                            .unwrap();
                        min_x = min_x.min(first as i64);
                        max_x = max_x.max(last as i64);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
        }
        (min_x, min_y, max_x, max_y)
    };

    let parts: Vec<(i64, i64, i64, i64)> = if threads <= 1 {
        vec![scan(0, h)]
    } else {
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for t in 0..threads as i64 {
                let y0 = t * chunk;
                let y1 = (y0 + chunk).min(h);
                if y0 >= y1 {
                    continue;
                }
                handles.push(scope.spawn(move || scan(y0, y1)));
            }
            handles
                .into_iter()
                .map(|jh| jh.join().expect("bounds scan thread panicked"))
                .collect()
        })
    };

    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = -1i64;
    let mut max_y = -1i64;
    for (lmin_x, lmin_y, lmax_x, lmax_y) in parts {
        if lmax_x < 0 {
            continue;
        }
        min_x = min_x.min(lmin_x);
        min_y = min_y.min(lmin_y);
        max_x = max_x.max(lmax_x);
        max_y = max_y.max(lmax_y);
    }
    if max_x < min_x || max_y < min_y {
        return None;
    }
    Some(RectI {
        left: min_x,
        top: min_y,
        right: max_x,
        bottom: max_y,
    })
}
