// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strided batched `gemv` and `dgmm` through the shim on the CPU (OpenCL) device, all four
//! precisions, against hand-computed results over a batch of 2. Compiled out without oneAPI; the
//! oneAPI CI job sets `BONEFISH_REQUIRE_SYCL=1` so that cannot hide a skipped run.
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

/// `W` reals per element (1 real, 2 complex). All data is real; the complex cases carry zero
/// imaginary parts. `gemv` runs transposed with `alpha = 2`, `beta = 3`; `dgmm` scales rows
/// (side 0) then columns (side 1). The second batch reuses `x` through a zero stride in `dgmm`.
macro_rules! mv_test {
    ($name:ident, $t:ty, $w:expr, $gemv:ident, $dgmm:ident) => {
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
            // Column-major: [[1,2],[3,4]] then [[5,6],[7,8]].
            let a = usm(q, &widen(&[1.0, 3.0, 2.0, 4.0, 5.0, 7.0, 6.0, 8.0]));
            let x = usm(q, &widen(&[1.0, 2.0, 2.0, 1.0]));
            let y = usm(q, &widen(&[1.0; 4]));
            let c = usm(q, &widen(&[9.0; 8]));
            let (alpha, beta) = (widen(&[2.0]), widen(&[3.0]));
            let finish = |ev: *mut c_void| {
                assert!(!ev.is_null(), "no event: {}", err());
                assert_eq!(unsafe { bf_event_wait(ev) }, 0, "{}", err());
                unsafe { bf_event_free(ev) };
            };
            let read =
                |p: *mut $t, n: usize| unsafe { std::slice::from_raw_parts(p, n * W) }.to_vec();
            let (al, be) = (alpha.as_ptr(), beta.as_ptr());
            let none = std::ptr::null();
            finish(unsafe { $gemv(q, 1, 2, 2, al, a, 2, 4, x, 1, 2, be, y, 1, 2, 2, none, 0) });
            // A0^T [1,2] = [7,10]; A1^T [2,1] = [17,20]; each is doubled, plus 3.
            assert_eq!(read(y, 4), widen(&[17.0, 23.0, 37.0, 43.0]));
            finish(unsafe { $dgmm(q, 0, 2, 2, a, 2, 4, x, 1, 0, c, 2, 4, 2, none, 0) });
            assert_eq!(
                read(c, 8),
                widen(&[1.0, 6.0, 2.0, 8.0, 5.0, 14.0, 6.0, 16.0])
            );
            finish(unsafe { $dgmm(q, 1, 2, 2, a, 2, 4, x, 1, 0, c, 2, 4, 2, none, 0) });
            assert_eq!(
                read(c, 8),
                widen(&[1.0, 3.0, 4.0, 8.0, 5.0, 7.0, 12.0, 16.0])
            );
            for p in [a, x, y, c] {
                unsafe { bf_free(q, p.cast::<c_void>()) };
            }
            unsafe { bf_queue_free(q) };
        }
    };
}

mv_test!(
    smv_batch,
    f32,
    1,
    bf_sgemv_batch_strided_async,
    bf_sdgmm_batch_strided_async
);
mv_test!(
    dmv_batch,
    f64,
    1,
    bf_dgemv_batch_strided_async,
    bf_ddgmm_batch_strided_async
);
mv_test!(
    cmv_batch,
    f32,
    2,
    bf_cgemv_batch_strided_async,
    bf_cdgmm_batch_strided_async
);
mv_test!(
    zmv_batch,
    f64,
    2,
    bf_zgemv_batch_strided_async,
    bf_zdgmm_batch_strided_async
);
