// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stand-ins for: group batched `gemm` and strided complex `trsm` (build without the shim).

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

pub unsafe extern "C" fn bf_ctrsm_batch_strided_async(
    _q: *mut c_void,
    _side: i32,
    _uplo: i32,
    _trans: i32,
    _diag: i32,
    _m: i64,
    _n: i64,
    _alpha: *const f32,
    _a: *const f32,
    _lda: i64,
    _stride_a: i64,
    _b: *mut f32,
    _ldb: i64,
    _stride_b: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_ztrsm_batch_strided_async(
    _q: *mut c_void,
    _side: i32,
    _uplo: i32,
    _trans: i32,
    _diag: i32,
    _m: i64,
    _n: i64,
    _alpha: *const f64,
    _a: *const f64,
    _lda: i64,
    _stride_a: i64,
    _b: *mut f64,
    _ldb: i64,
    _stride_b: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_strsm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _side: *const i32,
    _uplo: *const i32,
    _trans: *const i32,
    _diag: *const i32,
    _m: *const i64,
    _n: *const i64,
    _alpha: *const f32,
    _a: *const *const f32,
    _lda: *const i64,
    _b: *const *mut f32,
    _ldb: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_dtrsm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _side: *const i32,
    _uplo: *const i32,
    _trans: *const i32,
    _diag: *const i32,
    _m: *const i64,
    _n: *const i64,
    _alpha: *const f64,
    _a: *const *const f64,
    _lda: *const i64,
    _b: *const *mut f64,
    _ldb: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_ctrsm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _side: *const i32,
    _uplo: *const i32,
    _trans: *const i32,
    _diag: *const i32,
    _m: *const i64,
    _n: *const i64,
    _alpha: *const f32,
    _a: *const *const f32,
    _lda: *const i64,
    _b: *const *mut f32,
    _ldb: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_ztrsm_batch_group_async(
    _q: *mut c_void,
    _groups: i64,
    _side: *const i32,
    _uplo: *const i32,
    _trans: *const i32,
    _diag: *const i32,
    _m: *const i64,
    _n: *const i64,
    _alpha: *const f64,
    _a: *const *const f64,
    _lda: *const i64,
    _b: *const *mut f64,
    _ldb: *const i64,
    _group_size: *const i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_saxpy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _alpha: *const f32,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f32,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_daxpy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _alpha: *const f64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f64,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_caxpy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _alpha: *const f32,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f32,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_zaxpy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _alpha: *const f64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f64,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_scopy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f32,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_dcopy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f64,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_ccopy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f32,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_zcopy_batch_strided_async(
    _q: *mut c_void,
    _n: i64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _y: *mut f64,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_sgemv_batch_strided_async(
    _q: *mut c_void,
    _trans: i32,
    _m: i64,
    _n: i64,
    _alpha: *const f32,
    _a: *const f32,
    _lda: i64,
    _stride_a: i64,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _beta: *const f32,
    _y: *mut f32,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_dgemv_batch_strided_async(
    _q: *mut c_void,
    _trans: i32,
    _m: i64,
    _n: i64,
    _alpha: *const f64,
    _a: *const f64,
    _lda: i64,
    _stride_a: i64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _beta: *const f64,
    _y: *mut f64,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_cgemv_batch_strided_async(
    _q: *mut c_void,
    _trans: i32,
    _m: i64,
    _n: i64,
    _alpha: *const f32,
    _a: *const f32,
    _lda: i64,
    _stride_a: i64,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _beta: *const f32,
    _y: *mut f32,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_zgemv_batch_strided_async(
    _q: *mut c_void,
    _trans: i32,
    _m: i64,
    _n: i64,
    _alpha: *const f64,
    _a: *const f64,
    _lda: i64,
    _stride_a: i64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _beta: *const f64,
    _y: *mut f64,
    _incy: i64,
    _stride_y: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_sdgmm_batch_strided_async(
    _q: *mut c_void,
    _side: i32,
    _m: i64,
    _n: i64,
    _a: *const f32,
    _lda: i64,
    _stride_a: i64,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _c: *mut f32,
    _ldc: i64,
    _stride_c: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_ddgmm_batch_strided_async(
    _q: *mut c_void,
    _side: i32,
    _m: i64,
    _n: i64,
    _a: *const f64,
    _lda: i64,
    _stride_a: i64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _c: *mut f64,
    _ldc: i64,
    _stride_c: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_cdgmm_batch_strided_async(
    _q: *mut c_void,
    _side: i32,
    _m: i64,
    _n: i64,
    _a: *const f32,
    _lda: i64,
    _stride_a: i64,
    _x: *const f32,
    _incx: i64,
    _stride_x: i64,
    _c: *mut f32,
    _ldc: i64,
    _stride_c: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}

pub unsafe extern "C" fn bf_zdgmm_batch_strided_async(
    _q: *mut c_void,
    _side: i32,
    _m: i64,
    _n: i64,
    _a: *const f64,
    _lda: i64,
    _stride_a: i64,
    _x: *const f64,
    _incx: i64,
    _stride_x: i64,
    _c: *mut f64,
    _ldc: i64,
    _stride_c: i64,
    _batch: i64,
    _deps: *const *mut c_void,
    _n_deps: i64,
) -> *mut c_void {
    std::ptr::null_mut()
}
