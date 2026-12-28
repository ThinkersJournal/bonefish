// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strided batched `trsm` (non-blocking) through the shim on the CPU (OpenCL) device, single and
//! double precision, against hand-computed 2 x 1 solves over a batch of 2 (complex below). The triangle a solve
//! must not touch is poisoned with 99. Compiled out without oneAPI; the oneAPI CI job sets
//! `BONEFISH_REQUIRE_SYCL=1` so that cannot hide a skipped run.
#![cfg(bonefish_sycl)]

use bonefish_sys::*;
use std::ffi::{CStr, c_void};
mod common;

fn err() -> String {
    unsafe { CStr::from_ptr(bf_last_error()) }
        .to_string_lossy()
        .into_owned()
}

macro_rules! trsm_batch_test {
    ($name:ident, $t:ty, $f:ident) => {
        #[test]
        fn $name() {
            common::arm();
            let q = unsafe { bf_queue_new(1) };
            assert!(!q.is_null(), "no CPU SYCL device: {}", err());
            // Left, upper, no-transpose, non-unit; alpha = 2; m = 2, n = 1, column-major.
            // Batch 0: A0 = [[2,1],[0,4]] (lower entry poisoned), B0 = [4,8]  -> X0 = 2 * A0^-1 B0 = [2,4].
            // Batch 1: A1 = 2 I, B1 = [6,4] -> X1 = [6,4]. A strides 4, B strides 2.
            let a: [$t; 8] = [2.0, 99.0, 1.0, 4.0, 2.0, 99.0, 0.0, 2.0];
            let b: [$t; 4] = [4.0, 8.0, 6.0, 4.0];
            let alloc = |v: &[$t]| {
                let bytes = (v.len() * std::mem::size_of::<$t>()) as i64;
                let p = unsafe { bf_malloc(q, 0, bytes) }.cast::<$t>();
                assert!(!p.is_null(), "{}", err());
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
                p
            };
            let (pa, pb) = (alloc(&a), alloc(&b));
            let ev = unsafe {
                $f(
                    q,
                    0,
                    0,
                    0,
                    0,
                    2,
                    1,
                    2.0,
                    pa,
                    2,
                    4,
                    pb,
                    2,
                    2,
                    2,
                    std::ptr::null(),
                    0,
                )
            };
            assert!(!ev.is_null(), "no event: {}", err());
            assert_eq!(unsafe { bf_event_wait(ev) }, 0, "{}", err());
            unsafe { bf_event_free(ev) };
            let got = unsafe { std::slice::from_raw_parts(pb, 4) }.to_vec();
            assert_eq!(got, vec![2.0, 4.0, 6.0, 4.0]);
            for p in [pa, pb] {
                unsafe { bf_free(q, p.cast::<c_void>()) };
            }
            unsafe { bf_queue_free(q) };
        }
    };
}

trsm_batch_test!(strsm_batch_strided, f32, bf_strsm_batch_strided_async);
trsm_batch_test!(dtrsm_batch_strided, f64, bf_dtrsm_batch_strided_async);

/// Complex: left, upper, conjugate transpose, non-unit, `alpha = i`, m = 2, n = 1, batch of 2.
/// Batch 0: A0 = [[2, 1+i], [-, 4]], X0 = [1, i]. Batch 1: A1 = [[i, 0], [-, 2]], X1 = [2, 1+i].
/// Each B is `A^H X / i`. Values are (re, im) pairs; A strides 4 and B strides 2 complex elements.
macro_rules! complex_trsm_batch_test {
    ($name:ident, $t:ty, $f:ident) => {
        #[test]
        fn $name() {
            common::arm();
            let q = unsafe { bf_queue_new(1) };
            assert!(!q.is_null(), "no CPU SYCL device: {}", err());
            let a: [$t; 16] = [
                2.0, 0.0, 99.0, 99.0, 1.0, 1.0, 4.0, 0.0, // A0
                0.0, 1.0, 99.0, 99.0, 0.0, 0.0, 2.0, 0.0, // A1
            ];
            let b: [$t; 8] = [0.0, -2.0, 3.0, -1.0, -2.0, 0.0, 2.0, -2.0];
            let alpha: [$t; 2] = [0.0, 1.0];
            let alloc = |v: &[$t]| {
                let bytes = std::mem::size_of_val(v) as i64;
                let p = unsafe { bf_malloc(q, 0, bytes) }.cast::<$t>();
                assert!(!p.is_null(), "{}", err());
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
                p
            };
            let (pa, pb) = (alloc(&a), alloc(&b));
            let ev = unsafe {
                $f(
                    q,
                    0,
                    0,
                    2,
                    0,
                    2,
                    1,
                    alpha.as_ptr(),
                    pa,
                    2,
                    4,
                    pb,
                    2,
                    2,
                    2,
                    std::ptr::null(),
                    0,
                )
            };
            assert!(!ev.is_null(), "no event: {}", err());
            assert_eq!(unsafe { bf_event_wait(ev) }, 0, "{}", err());
            unsafe { bf_event_free(ev) };
            let got = unsafe { std::slice::from_raw_parts(pb, 8) }.to_vec();
            let want: [$t; 8] = [1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0, 1.0];
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-5, "got {got:?}, want {want:?}");
            }
            for p in [pa, pb] {
                unsafe { bf_free(q, p.cast::<c_void>()) };
            }
            unsafe { bf_queue_free(q) };
        }
    };
}

complex_trsm_batch_test!(ctrsm_batch_strided, f32, bf_ctrsm_batch_strided_async);
complex_trsm_batch_test!(ztrsm_batch_strided, f64, bf_ztrsm_batch_strided_async);
