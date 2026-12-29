// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strided batched `axpy` and `copy` through the shim on the CPU (OpenCL) device, all four
//! precisions, against hand-computed vectors. The gaps between vectors must be left untouched.
//! Compiled out without oneAPI; the oneAPI CI job sets `BONEFISH_REQUIRE_SYCL=1` so that cannot
//! hide a skipped run.
#![cfg(bonefish_sycl)]

use bonefish_sys::*;
use std::ffi::{CStr, c_void};
mod common;

fn err() -> String {
    unsafe { CStr::from_ptr(bf_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// Copy `v` into a new shared USM allocation.
fn usm<T: Copy>(q: *mut c_void, v: &[T]) -> *mut T {
    let p = unsafe { bf_malloc(q, 0, std::mem::size_of_val(v) as i64) }.cast::<T>();
    assert!(!p.is_null(), "{}", err());
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
    p
}

/// `W` reals per element (1 real, 2 complex). Two vectors of 2 elements: `x` with stride 2, `y`
/// with stride 3, so `y[2]` and `y[5]` are gaps. `alpha` is 2 (real) or `i` (complex, which
/// moves each product into the imaginary part).
macro_rules! vec_test {
    ($name:ident, $t:ty, $w:expr, $axpy:ident, $copy:ident) => {
        #[test]
        fn $name() {
            common::arm();
            let q = unsafe { bf_queue_new(1) };
            assert!(!q.is_null(), "no CPU SYCL device: {}", err());
            const W: usize = $w;
            let widen = |v: &[$t]| -> Vec<$t> {
                let mut out = vec![0.0; v.len() * W];
                for (i, x) in v.iter().enumerate() {
                    out[i * W] = *x;
                }
                out
            };
            let x = usm(q, &widen(&[1.0, 2.0, 3.0, 4.0]));
            let y = usm(q, &widen(&[10.0, 20.0, 99.0, 30.0, 40.0, 99.0]));
            let z = usm(q, &widen(&[7.0; 6]));
            let mut alpha: [$t; 2] = [0.0, 0.0];
            alpha[W - 1] = if W == 1 { 2.0 } else { 1.0 };
            let finish = |ev: *mut c_void| {
                assert!(!ev.is_null(), "no event: {}", err());
                assert_eq!(unsafe { bf_event_wait(ev) }, 0, "{}", err());
                unsafe { bf_event_free(ev) };
            };
            let read = |p: *mut $t| unsafe { std::slice::from_raw_parts(p, 6 * W) }.to_vec();
            finish(unsafe {
                $axpy(
                    q,
                    2,
                    alpha.as_ptr(),
                    x,
                    1,
                    2,
                    y,
                    1,
                    3,
                    2,
                    std::ptr::null(),
                    0,
                )
            });
            let mut want = widen(&[10.0, 20.0, 99.0, 30.0, 40.0, 99.0]);
            for (j, v) in [(0, 1.0), (1, 2.0), (3, 3.0), (4, 4.0)] {
                if W == 1 {
                    want[j] += 2.0 * v;
                } else {
                    want[j * W + 1] += v;
                }
            }
            assert_eq!(read(y), want);
            finish(unsafe { $copy(q, 2, x, 1, 2, z, 1, 3, 2, std::ptr::null(), 0) });
            assert_eq!(read(z), widen(&[1.0, 2.0, 7.0, 3.0, 4.0, 7.0]));
            for p in [x, y, z] {
                unsafe { bf_free(q, p.cast::<c_void>()) };
            }
            unsafe { bf_queue_free(q) };
        }
    };
}

vec_test!(
    svec_batch,
    f32,
    1,
    bf_saxpy_batch_strided_async,
    bf_scopy_batch_strided_async
);
vec_test!(
    dvec_batch,
    f64,
    1,
    bf_daxpy_batch_strided_async,
    bf_dcopy_batch_strided_async
);
vec_test!(
    cvec_batch,
    f32,
    2,
    bf_caxpy_batch_strided_async,
    bf_ccopy_batch_strided_async
);
vec_test!(
    zvec_batch,
    f64,
    2,
    bf_zaxpy_batch_strided_async,
    bf_zcopy_batch_strided_async
);
