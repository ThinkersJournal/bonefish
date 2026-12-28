// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stand-ins for: group batched `gemm` (build without the shim).

use std::ffi::c_void;

pub unsafe extern "C" fn bf_sgemm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _ta: *const i32,
    _tb: *const i32,
    _m: *const i64,
    _n: *const i64,
    _k: *const i64,
    _alpha: *const f32,
    _a: *const *const f32,
    _lda: *const i64,
    _b: *const *const f32,
    _ldb: *const i64,
    _beta: *const f32,
    _c: *const *mut f32,
    _ldc: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_dgemm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _ta: *const i32,
    _tb: *const i32,
    _m: *const i64,
    _n: *const i64,
    _k: *const i64,
    _alpha: *const f64,
    _a: *const *const f64,
    _lda: *const i64,
    _b: *const *const f64,
    _ldb: *const i64,
    _beta: *const f64,
    _c: *const *mut f64,
    _ldc: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_cgemm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _ta: *const i32,
    _tb: *const i32,
    _m: *const i64,
    _n: *const i64,
    _k: *const i64,
    _alpha: *const f32,
    _a: *const *const f32,
    _lda: *const i64,
    _b: *const *const f32,
    _ldb: *const i64,
    _beta: *const f32,
    _c: *const *mut f32,
    _ldc: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_zgemm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _ta: *const i32,
    _tb: *const i32,
    _m: *const i64,
    _n: *const i64,
    _k: *const i64,
    _alpha: *const f64,
    _a: *const *const f64,
    _lda: *const i64,
    _b: *const *const f64,
    _ldb: *const i64,
    _beta: *const f64,
    _c: *const *mut f64,
    _ldc: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}
