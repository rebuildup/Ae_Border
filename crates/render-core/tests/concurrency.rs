//! Concurrency tests: the same input rendered from multiple threads
//! concurrently must produce identical results (no shared mutable state).

use std::sync::Arc;

use render_core::{Depth, Direction, InputImage, OutputImage, RenderParams};

fn gradient_input(w: u32, h: u32) -> Vec<u8> {
    let px = 4usize;
    let mut v = vec![0u8; w as usize * px * h as usize];
    for y in 0..h {
        for x in 0..w {
            let o = (y as usize * w as usize + x as usize) * px;
            // Anti-aliased diagonal band with varying background.
            let d = (x as i32 - y as i32 * w as i32 / h as i32).abs();
            let a: u8 = if d < 8 {
                (255 * (8 - d) / 8).clamp(0, 255) as u8
            } else {
                0
            };
            let af = a as f32 / 255.0;
            v[o] = (40.0 * af) as u8;
            v[o + 1] = (90.0 * af) as u8;
            v[o + 2] = (200.0 * af) as u8;
            v[o + 3] = a;
        }
    }
    v
}

#[test]
fn concurrent_renders_are_identical() {
    const N: usize = 8;
    let (w, h) = (96u32, 64u32);
    let input = Arc::new(gradient_input(w, h));
    let params = Arc::new(RenderParams {
        thickness: 2.5,
        color_b: 10,
        color_g: 20,
        color_r: 220,
        threshold: 3,
        direction: Direction::Both,
        show_line_only: false,
        dsx: (1, 1),
        dsy: (1, 1),
    });

    let handles: Vec<_> = (0..N)
        .map(|_| {
            let input = Arc::clone(&input);
            let params = Arc::clone(&params);
            std::thread::spawn(move || {
                let mut out = vec![0u8; w as usize * 4 * h as usize];
                let in_view = InputImage::new(&input, w, h, w as usize * 4, Depth::B8);
                {
                    let mut output = OutputImage::new(&mut out, w, h, w as usize * 4, Depth::B8);
                    render_core::render(&params, &in_view, &mut output, 1).expect("render");
                }
                out
            })
        })
        .collect();
    let results: Vec<Vec<u8>> = handles
        .into_iter()
        .map(|t| t.join().expect("panic"))
        .collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0], "concurrent render diverged");
    }
}

#[test]
fn concurrent_multithreaded_renders_are_identical() {
    // Each render itself uses several threads while several renders race.
    const N: usize = 4;
    let (w, h) = (128u32, 96u32);
    let input = Arc::new(gradient_input(w, h));
    let params = Arc::new(RenderParams {
        thickness: 6.0,
        ..RenderParams::default()
    });
    let handles: Vec<_> = (0..N)
        .map(|_| {
            let input = Arc::clone(&input);
            let params = Arc::clone(&params);
            std::thread::spawn(move || {
                let mut out = vec![0u8; w as usize * 4 * h as usize];
                let in_view = InputImage::new(&input, w, h, w as usize * 4, Depth::B8);
                {
                    let mut output = OutputImage::new(&mut out, w, h, w as usize * 4, Depth::B8);
                    render_core::render(&params, &in_view, &mut output, 4).expect("render");
                }
                out
            })
        })
        .collect();
    let results: Vec<Vec<u8>> = handles
        .into_iter()
        .map(|t| t.join().expect("panic"))
        .collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0], "concurrent multithreaded render diverged");
    }
}
