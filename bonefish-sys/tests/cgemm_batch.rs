// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strided batched complex `gemm` (non-blocking) through the shim on the CPU (OpenCL) device, single
//! and double precision, against hand-computed 1 x 1 products over a batch of 2. Complex data is
//! interleaved (re, im) and the strides count complex elements. Compiled out without oneAPI; the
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

macro_rules! cgemm_batch_test {
    ($name:ident, $t:ty, $f:ident) => {
        #[test]
        fn $name() {
            common::arm();
            let q = unsafe { bf_queue_new(1) };
            assert!(!q.is_null(), "no CPU SYCL device: {}", err());
            // m = n = k = 1, batch 2, alpha = i, beta = 0.
            // A = [1+2i, 3-i], B = [2+i, 1+i]: A*B = [5i, 4+2i]; times i = [-5, -2+4i].
            let a: [$t; 4] = [1.0, 2.0, 3.0, -1.0];
            let b: [$t; 4] = [2.0, 1.0, 1.0, 1.0];
            let alloc = |v: &[$t]| {
                let bytes = (v.len() * std::mem::size_of::<$t>()) as i64;
                let p = unsafe { bf_malloc(q, 0, bytes) }.cast::<$t>();
                assert!(!p.is_null(), "{}", err());
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
                p
            };
            let (pa, pb, pc) = (alloc(&a), alloc(&b), alloc(&[0.0; 4]));
            let alpha: [$t; 2] = [0.0, 1.0];
            let beta: [$t; 2] = [0.0, 0.0];
            let ev = unsafe {
                $f(
                    q,
                    0,
                    0,
                    1,
                    1,
                    1,
                    alpha.as_ptr(),
                    pa,
                    1,
                    1,
                    pb,
                    1,
                    1,
                    beta.as_ptr(),
                    pc,
                    1,
                    1,
                    2,
                    std::ptr::null(),
                    0,
                )
            };
            assert!(!ev.is_null(), "no event: {}", err());
            assert_eq!(unsafe { bf_event_wait(ev) }, 0, "{}", err());
            unsafe { bf_event_free(ev) };
            let got = unsafe { std::slice::from_raw_parts(pc, 4) }.to_vec();
            assert_eq!(got, vec![-5.0, 0.0, -2.0, 4.0]);
            for p in [pa, pb, pc] {
                unsafe { bf_free(q, p.cast::<c_void>()) };
            }
            unsafe { bf_queue_free(q) };
        }
    };
}

cgemm_batch_test!(cgemm_batch_strided, f32, bf_cgemm_batch_strided_async);
cgemm_batch_test!(zgemm_batch_strided, f64, bf_zgemm_batch_strided_async);
