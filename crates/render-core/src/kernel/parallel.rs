//! Chunked row-group parallelism — safe equivalent of the legacy
//! `BorderParallelFor` / `BorderParallelForRange` (default single-threaded;
//! the thread count is a caller parameter here instead of the legacy
//! `BORDER_THREADS` env / process-global cache).
//!
//! All call sites are row-independent work, so results are identical for any
//! thread count.

/// Splits `buf` into `height` rows of `row_len` elements and runs `f(y0, y1,
/// rows)` on contiguous row groups in parallel. `rows[i]` is the slice of
/// output row `y0 + i` (full row length, padding included when used on a
/// strided pixel buffer). Every group is disjoint, so no synchronization is
/// needed inside `f`.
///
/// Panics if `buf.len() < height * row_len` (callers pass exact-size buffers
/// or validated pixel buffers).
pub fn parallel_row_groups<T, F>(buf: &mut [T], height: usize, row_len: usize, threads: usize, f: F)
where
    T: Send,
    F: Fn(usize, usize, Vec<&mut [T]>) + Sync,
{
    assert!(buf.len() >= height * row_len, "buffer shorter than rows");
    if height == 0 {
        return;
    }
    let threads = threads.max(1).min(height);
    if threads <= 1 || height == 1 {
        let rows: Vec<&mut [T]> = buf.chunks_mut(row_len).take(height).collect();
        f(0, height, rows);
        return;
    }
    let mut rows: Vec<&mut [T]> = buf.chunks_mut(row_len).take(height).collect();
    let chunk = height.div_ceil(threads);
    std::thread::scope(|scope| {
        for t in 0..threads {
            let start = t * chunk;
            let end = (start + chunk).min(height);
            if start >= end {
                break;
            }
            let group: Vec<&mut [T]> = rows.drain(..end - start).collect();
            let f = &f;
            scope.spawn(move || f(start, end, group));
        }
    });
}
