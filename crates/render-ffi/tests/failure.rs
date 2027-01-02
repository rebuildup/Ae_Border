//! Failure-injection tests for the C ABI boundary: null pointers, invalid
//! geometry, short buffers, unsupported depths, misalignment, aliasing and
//! overflow must all return a status (never panic, never unwind).

use render_ffi::{AcBorderParams, AcBuffer, AcGeometry, AcStatus};

fn params() -> AcBorderParams {
    AcBorderParams {
        thickness: 2.0,
        color_b: 0,
        color_g: 0,
        color_r: 255,
        reserved0: 0,
        threshold: 0,
        show_line_only: 0,
        threads: 1,
        reserved1: 0,
        direction: 1,
        dsx_num: 1,
        dsx_den: 1,
        dsy_num: 1,
        dsy_den: 1,
    }
}

fn geom(w: u32, h: u32, rb: usize) -> AcGeometry {
    AcGeometry {
        width: w,
        height: h,
        row_bytes: rb,
    }
}

/// SAFETY: every call in this test uses valid or deliberately invalid
/// metadata only; buffers are properly allocated for the claimed sizes.
fn call(
    params: *const AcBorderParams,
    input: *const AcBuffer,
    output: *mut AcBuffer,
) -> (AcStatus, AcStatus) {
    let mut err = AcStatus::Ok;
    // SAFETY: null/invalid arguments are the subject under test; the ABI
    // contract requires metadata-only validation before any dereference.
    let rc = unsafe { render_ffi::border_render_frame(params, input, output, &mut err) };
    (rc, err)
}

#[test]
fn null_arguments() {
    let p = params();
    let mut buf = vec![0u8; 64];
    let inb = AcBuffer {
        ptr: buf.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    let mut outb = AcBuffer {
        ptr: buf.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    assert_eq!(
        call(std::ptr::null(), &inb, &mut outb),
        (AcStatus::NullArgument, AcStatus::NullArgument)
    );
    assert_eq!(
        call(&p, std::ptr::null(), &mut outb),
        (AcStatus::NullArgument, AcStatus::NullArgument)
    );
    assert_eq!(
        call(&p, &inb, std::ptr::null_mut()),
        (AcStatus::NullArgument, AcStatus::NullArgument)
    );
    // Null buffer pointer inside a valid AcBuffer.
    let null_in = AcBuffer {
        ptr: std::ptr::null_mut(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    assert_eq!(
        call(&p, &null_in, &mut outb),
        (AcStatus::NullArgument, AcStatus::NullArgument)
    );
}

#[test]
fn invalid_geometry() {
    let p = params();
    let mut a = vec![0u8; 256];
    let mut b = vec![0u8; 256];
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    let zero = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(0, 4, 16),
        depth: 8,
    };
    assert_eq!(call(&p, &zero, &mut outb).0, AcStatus::InvalidGeometry);
    let zero_h = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(4, 0, 16),
        depth: 8,
    };
    assert_eq!(call(&p, &zero_h, &mut outb).0, AcStatus::InvalidGeometry);
}

#[test]
fn row_bytes_too_small() {
    let p = params();
    let mut a = vec![0u8; 256];
    let mut b = vec![0u8; 256];
    let inb = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(4, 4, 15), // 4 px * 4 bytes = 16 required
        depth: 8,
    };
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::BufferTooSmall);
    let inb = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: geom(4, 4, 12),
        depth: 8,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::BufferTooSmall);
}

#[test]
fn unsupported_depths() {
    let p = params();
    let mut a = vec![0u8; 256];
    let mut b = vec![0u8; 256];
    for depth in [0u8, 1, 7, 12, 33, 255] {
        let inb = AcBuffer {
            ptr: a.as_mut_ptr(),
            geom: geom(4, 4, 64),
            depth,
        };
        let mut outb = AcBuffer {
            ptr: b.as_mut_ptr(),
            geom: geom(4, 4, 64),
            depth,
        };
        assert_eq!(
            call(&p, &inb, &mut outb).0,
            AcStatus::UnsupportedDepth,
            "depth {depth}"
        );
    }
    // Mixed depths are rejected too.
    let inb = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: geom(4, 4, 32),
        depth: 16,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::UnsupportedDepth);
}

#[test]
fn misalignment_detected() {
    let p = params();
    let mut a = vec![0u8; 512];
    let mut b = vec![0u8; 512];
    // 16bpp requires 2-byte alignment.
    let inb = AcBuffer {
        ptr: unsafe { a.as_mut_ptr().add(1) },
        geom: geom(4, 4, 32),
        depth: 16,
    };
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: geom(4, 4, 32),
        depth: 16,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::Misaligned);
    // 32bpp requires 4-byte alignment.
    let inb = AcBuffer {
        ptr: unsafe { a.as_mut_ptr().add(2) },
        geom: geom(2, 2, 32),
        depth: 32,
    };
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: geom(2, 2, 32),
        depth: 32,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::Misaligned);
}

#[test]
fn aliasing_detected() {
    let p = params();
    let mut a = vec![0u8; 256];
    let inb = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    let mut outb = AcBuffer {
        ptr: a.as_mut_ptr(), // same buffer
        geom: geom(4, 4, 16),
        depth: 8,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::Aliased);
    // Overlapping ranges also count as aliased.
    let mut outb = AcBuffer {
        ptr: unsafe { a.as_mut_ptr().add(8) },
        geom: geom(4, 4, 16),
        depth: 8,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::Aliased);
    // Disjoint buffers are fine.
    let mut c = vec![0u8; 256];
    let mut outb = AcBuffer {
        ptr: c.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::Ok);
}

#[test]
fn overflow_detected() {
    let p = params();
    let mut a = vec![0u8; 16];
    let mut b = vec![0u8; 16];
    // row_bytes * height overflows u64.
    let inb = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: AcGeometry {
            width: 4,
            height: 4,
            row_bytes: usize::MAX,
        },
        depth: 8,
    };
    assert_eq!(call(&p, &inb, &mut outb).0, AcStatus::Overflow);
    // row_bytes * height overflows for a huge row_bytes as well.
    let mut big = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: AcGeometry {
            width: 4,
            height: 4,
            row_bytes: usize::MAX / 2 + 1,
        },
        depth: 8,
    };
    assert_eq!(call(&p, &inb, &mut big).0, AcStatus::Overflow);
}

#[test]
fn err_pointer_is_optional_and_consistent() {
    let p = params();
    let mut a = vec![0u8; 64];
    let mut b = vec![0u8; 64];
    let inb = AcBuffer {
        ptr: a.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    let mut outb = AcBuffer {
        ptr: b.as_mut_ptr(),
        geom: geom(4, 4, 16),
        depth: 8,
    };
    // Null err pointer is allowed.
    // SAFETY: metadata under test is valid; buffers are properly allocated.
    let rc = unsafe { render_ffi::border_render_frame(&p, &inb, &mut outb, std::ptr::null_mut()) };
    assert_eq!(rc, AcStatus::Ok);
    // Invalid direction (product-specific param validation).
    let mut bad = p;
    bad.direction = 7;
    assert_eq!(call(&bad, &inb, &mut outb).0, AcStatus::Internal);
}
