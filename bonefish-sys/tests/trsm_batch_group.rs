// SPDX-License-Identifier: MIT OR Apache-2.0
//! Group (pointer-array) batched `trsm` through the shim on the CPU (OpenCL) device, all four
//! precisions, against hand-computed solves: two groups of different shape, side, triangle,
//! transpose, diagonal and `alpha`. Entries a solve must not read are poisoned with 99. Compiled
//! out without oneAPI; the oneAPI CI job sets `BONEFISH_REQUIRE_SYCL=1` so that cannot hide a
//! skipped run.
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

/// `W` reals per element (1 real, 2 complex). Group 0: two left, upper, non-unit 2 x 1 solves with
/// `alpha = 2`. Group 1: one right, lower, transposed, unit-diagonal 1 x 2 solve with `alpha = 1`.
/// All data is real; the complex cases carry zero imaginary parts.
macro_rules! group_test {
    ($name:ident, $t:ty, $w:expr, $f:ident) => {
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
            // Column-major.
            let a0 = usm(q, &widen(&[2.0, 99.0, 1.0, 4.0])); // [[2,1],[.,4]]
            let a1 = usm(q, &widen(&[2.0, 99.0, 0.0, 2.0])); // 2 I
            let a2 = usm(q, &widen(&[99.0, 3.0, 99.0, 99.0])); // unit lower [[1,.],[3,1]]
            let b0 = usm(q, &widen(&[4.0, 8.0]));
            let b1 = usm(q, &widen(&[6.0, 4.0]));
            let b2 = usm(q, &widen(&[5.0, 17.0])); // 1 x 2
            let (side, uplo) = ([0_i32, 1], [0_i32, 1]);
            let (trans, diag) = ([0_i32, 1], [0_i32, 1]);
            let (m, n) = ([2_i64, 1], [1_i64, 2]);
            let (lda, ldb) = ([2_i64, 2], [2_i64, 1]);
            let size = [2_i64, 1];
            let alpha = widen(&[2.0, 1.0]);
            let ev = {
                // Host arrays that are gone before the wait: the shim must have copied them.
                let a: Vec<*const $t> = vec![a0, a1, a2];
                let b: Vec<*mut $t> = vec![b0, b1, b2];
                unsafe {
                    $f(
                        q,
                        2,
                        side.as_ptr(),
                        uplo.as_ptr(),
                        trans.as_ptr(),
                        diag.as_ptr(),
                        m.as_ptr(),
                        n.as_ptr(),
                        alpha.as_ptr(),
                        a.as_ptr(),
                        lda.as_ptr(),
                        b.as_ptr(),
                        ldb.as_ptr(),
                        size.as_ptr(),
                        std::ptr::null(),
                        0,
                    )
                }
            };
            assert!(!ev.is_null(), "no event: {}", err());
            assert_eq!(unsafe { bf_event_wait(ev) }, 0, "{}", err());
            unsafe { bf_event_free(ev) };
            let read = |p: *mut $t| unsafe { std::slice::from_raw_parts(p, 2 * W) }.to_vec();
            assert_eq!(read(b0), widen(&[2.0, 4.0]));
            assert_eq!(read(b1), widen(&[6.0, 4.0]));
            // X * A^T = B with A^T = [[1,3],[0,1]]: x0 = 5, 3 * x0 + x1 = 17.
            assert_eq!(read(b2), widen(&[5.0, 2.0]));
            for p in [a0, a1, a2, b0, b1, b2] {
                unsafe { bf_free(q, p.cast::<c_void>()) };
            }
            unsafe { bf_queue_free(q) };
        }
    };
}

group_test!(strsm_batch_group, f32, 1, bf_strsm_batch_group_async);
group_test!(dtrsm_batch_group, f64, 1, bf_dtrsm_batch_group_async);
group_test!(ctrsm_batch_group, f32, 2, bf_ctrsm_batch_group_async);
group_test!(ztrsm_batch_group, f64, 2, bf_ztrsm_batch_group_async);
