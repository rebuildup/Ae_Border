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
    let scan = move |y0: i64, y1: i64| -> (i64, i64, i64, i64) {
        let mut min_x = w;
        let mut min_y = h;
        let mut max_x = -1i64;
        let mut max_y = -1i64;
        match input.depth {
            Depth::B8 => {
                let thr = threshold8;
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..];
                    for x in 0..w {
                        let a = row[x as usize * px + 3];
                        if a > thr {
                            min_x = min_x.min(x);
                            min_y = min_y.min(y);
                            max_x = max_x.max(x);
                            max_y = max_y.max(y);
                        }
                    }
                }
            }
            Depth::B16 => {
                let thr = threshold16;
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..];
                    for x in 0..w {
                        let o = x as usize * px + 6;
                        let a = u16::from_ne_bytes([row[o], row[o + 1]]);
                        if a > thr {
                            min_x = min_x.min(x);
                            min_y = min_y.min(y);
                            max_x = max_x.max(x);
                            max_y = max_y.max(y);
                        }
                    }
                }
            }
            Depth::B32 => {
                let thr = threshold8 as f32 / 255.0_f32;
                for y in y0..y1 {
                    let row = &data[y as usize * row_bytes..];
                    for x in 0..w {
                        let o = x as usize * px + 12;
                        let a = f32::from_ne_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
                        if a > thr {
                            min_x = min_x.min(x);
                            min_y = min_y.min(y);
                            max_x = max_x.max(x);
                            max_y = max_y.max(y);
                        }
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
