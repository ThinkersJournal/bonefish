// SPDX-License-Identifier: MIT OR Apache-2.0
//! Group (pointer-array) batched `gemm` through the shim on the CPU (OpenCL) device, all four
//! precisions, against hand-computed results: two groups of different shape, transpose and
//! scalars. Compiled out without oneAPI; the oneAPI CI job sets `BONEFISH_REQUIRE_SYCL=1` so that
//! cannot hide a skipped run.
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

/// `W` reals per element (1 real, 2 complex). Group 0: two 2 x 2 x 2 products with `alpha = 1`,
/// `beta = 0`. Group 1: one 1 x 1 x 2 product `alpha * A^T B + beta * C` with `alpha = 2`,
/// `beta = 3`. All data is real; the complex cases carry zero imaginary parts.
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
            let a0 = usm(q, &widen(&[1.0, 3.0, 2.0, 4.0])); // [[1,2],[3,4]]
            let b0 = usm(q, &widen(&[1.0, 0.0, 0.0, 1.0])); // I
            let a1 = usm(q, &widen(&[2.0, 0.0, 0.0, 2.0])); // 2 I
            let b1 = usm(q, &widen(&[1.0, 3.0, 2.0, 4.0]));
            let a2 = usm(q, &widen(&[5.0, 7.0])); // 2 x 1, used transposed
            let b2 = usm(q, &widen(&[1.0, 2.0])); // 2 x 1
            let c0 = usm(q, &widen(&[9.0; 4]));
            let c1 = usm(q, &widen(&[9.0; 4]));
            let c2 = usm(q, &widen(&[10.0]));
            let (ta, tb) = ([0_i32, 1], [0_i32, 0]);
            let (m, n, k) = ([2_i64, 1], [2_i64, 1], [2_i64, 2]);
            let (lda, ldb, ldc) = ([2_i64, 2], [2_i64, 2], [2_i64, 1]);
            let size = [2_i64, 1];
            let alpha = widen(&[1.0, 2.0]);
            let beta = widen(&[0.0, 3.0]);
            let ev = {
                // Host arrays that are gone before the wait: the shim must have copied them.
                let a: Vec<*const $t> = vec![a0, a1, a2];
                let b: Vec<*const $t> = vec![b0, b1, b2];
                let c: Vec<*mut $t> = vec![c0, c1, c2];
                unsafe {
                    $f(
                        q,
                        2,
                        ta.as_ptr(),
                        tb.as_ptr(),
                        m.as_ptr(),
                        n.as_ptr(),
                        k.as_ptr(),
                        alpha.as_ptr(),
                        a.as_ptr(),
                        lda.as_ptr(),
                        b.as_ptr(),
                        ldb.as_ptr(),
                        beta.as_ptr(),
                        c.as_ptr(),
                        ldc.as_ptr(),
                        size.as_ptr(),
                        std::ptr::null(),
                        0,
                    )
                }
            };
            assert!(!ev.is_null(), "no event: {}", err());
            assert_eq!(unsafe { bf_event_wait(ev) }, 0, "{}", err());
            unsafe { bf_event_free(ev) };
            let read =
                |p: *mut $t, n: usize| unsafe { std::slice::from_raw_parts(p, n * W) }.to_vec();
            assert_eq!(read(c0, 4), widen(&[1.0, 3.0, 2.0, 4.0]));
            assert_eq!(read(c1, 4), widen(&[2.0, 6.0, 4.0, 8.0]));
            // 2 * (5*1 + 7*2) + 3 * 10
            assert_eq!(read(c2, 1), widen(&[68.0]));
            for p in [a0, b0, a1, b1, a2, b2, c0, c1, c2] {
                unsafe { bf_free(q, p.cast::<c_void>()) };
            }
            unsafe { bf_queue_free(q) };
        }
    };
}

group_test!(sgemm_batch_group, f32, 1, bf_sgemm_batch_group_async);
group_test!(dgemm_batch_group, f64, 1, bf_dgemm_batch_group_async);
group_test!(cgemm_batch_group, f32, 2, bf_cgemm_batch_group_async);
group_test!(zgemm_batch_group, f64, 2, bf_zgemm_batch_group_async);

/// No groups is refused by the shim before anything is read.
#[test]
fn zero_groups_is_refused() {
    common::arm();
    let q = unsafe { bf_queue_new(1) };
    assert!(!q.is_null(), "no CPU SYCL device: {}", err());
    let n = std::ptr::null();
    let ev = unsafe {
        bf_sgemm_batch_group_async(
            q,
            0,
            std::ptr::null(),
            std::ptr::null(),
            n,
            n,
            n,
            std::ptr::null(),
            std::ptr::null(),
            n,
            std::ptr::null(),
            n,
            std::ptr::null(),
            std::ptr::null(),
            n,
            n,
            std::ptr::null(),
            0,
        )
    };
    assert!(ev.is_null());
    assert!(err().contains("at least one group"), "{}", err());
    unsafe { bf_queue_free(q) };
}
