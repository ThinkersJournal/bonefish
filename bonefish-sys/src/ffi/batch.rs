// SPDX-License-Identifier: MIT OR Apache-2.0
//! Foreign declarations: group (pointer-array) batched `gemm` and strided batched complex `trsm`.

use std::ffi::c_void;

unsafe extern "C" {
    /// Group batched `gemm`: `groups` groups, each with one shape, transposes and `alpha`/`beta`;
    /// `a`, `b`, `c` hold one USM pointer per product, group after group. The host arrays are
    /// copied before the call returns. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_sgemm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        ta: *const i32,
        tb: *const i32,
        m: *const i64,
        n: *const i64,
        k: *const i64,
        alpha: *const f32,
        a: *const *const f32,
        lda: *const i64,
        b: *const *const f32,
        ldb: *const i64,
        beta: *const f32,
        c: *const *mut f32,
        ldc: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Group batched `gemm`: `groups` groups, each with one shape, transposes and `alpha`/`beta`;
    /// `a`, `b`, `c` hold one USM pointer per product, group after group. The host arrays are
    /// copied before the call returns. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_dgemm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        ta: *const i32,
        tb: *const i32,
        m: *const i64,
        n: *const i64,
        k: *const i64,
        alpha: *const f64,
        a: *const *const f64,
        lda: *const i64,
        b: *const *const f64,
        ldb: *const i64,
        beta: *const f64,
        c: *const *mut f64,
        ldc: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Group batched `gemm`: `groups` groups, each with one shape, transposes and `alpha`/`beta`;
    /// `a`, `b`, `c` hold one USM pointer per product, group after group. The host arrays are
    /// copied before the call returns. Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_cgemm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        ta: *const i32,
        tb: *const i32,
        m: *const i64,
        n: *const i64,
        k: *const i64,
        alpha: *const f32,
        a: *const *const f32,
        lda: *const i64,
        b: *const *const f32,
        ldb: *const i64,
        beta: *const f32,
        c: *const *mut f32,
        ldc: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Group batched `gemm`: `groups` groups, each with one shape, transposes and `alpha`/`beta`;
    /// `a`, `b`, `c` hold one USM pointer per product, group after group. The host arrays are
    /// copied before the call returns. Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_zgemm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        ta: *const i32,
        tb: *const i32,
        m: *const i64,
        n: *const i64,
        k: *const i64,
        alpha: *const f64,
        a: *const *const f64,
        lda: *const i64,
        b: *const *const f64,
        ldb: *const i64,
        beta: *const f64,
        c: *const *mut f64,
        ldc: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched complex `trsm`; `alpha` points at (re, im) and the strides count complex
    /// elements. `b` is overwritten. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_ctrsm_batch_strided_async(
        q: *mut c_void,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i64,
        n: i64,
        alpha: *const f32,
        a: *const f32,
        lda: i64,
        stride_a: i64,
        b: *mut f32,
        ldb: i64,
        stride_b: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched complex `trsm`; `alpha` points at (re, im) and the strides count complex
    /// elements. `b` is overwritten. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_ztrsm_batch_strided_async(
        q: *mut c_void,
        side: i32,
        uplo: i32,
        trans: i32,
        diag: i32,
        m: i64,
        n: i64,
        alpha: *const f64,
        a: *const f64,
        lda: i64,
        stride_a: i64,
        b: *mut f64,
        ldb: i64,
        stride_b: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Group batched `trsm`: `groups` groups, each with one shape, side, triangle, transpose,
    /// diagonal and `alpha`; `a` and `b` hold one USM pointer per solve, group after group, and
    /// each `b` is overwritten. The host arrays are copied before the call returns.
    /// Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_strsm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        side: *const i32,
        uplo: *const i32,
        trans: *const i32,
        diag: *const i32,
        m: *const i64,
        n: *const i64,
        alpha: *const f32,
        a: *const *const f32,
        lda: *const i64,
        b: *const *mut f32,
        ldb: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Group batched `trsm`: `groups` groups, each with one shape, side, triangle, transpose,
    /// diagonal and `alpha`; `a` and `b` hold one USM pointer per solve, group after group, and
    /// each `b` is overwritten. The host arrays are copied before the call returns.
    /// Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_dtrsm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        side: *const i32,
        uplo: *const i32,
        trans: *const i32,
        diag: *const i32,
        m: *const i64,
        n: *const i64,
        alpha: *const f64,
        a: *const *const f64,
        lda: *const i64,
        b: *const *mut f64,
        ldb: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Group batched `trsm`: `groups` groups, each with one shape, side, triangle, transpose,
    /// diagonal and `alpha`; `a` and `b` hold one USM pointer per solve, group after group, and
    /// each `b` is overwritten. The host arrays are copied before the call returns.
    /// Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_ctrsm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        side: *const i32,
        uplo: *const i32,
        trans: *const i32,
        diag: *const i32,
        m: *const i64,
        n: *const i64,
        alpha: *const f32,
        a: *const *const f32,
        lda: *const i64,
        b: *const *mut f32,
        ldb: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Group batched `trsm`: `groups` groups, each with one shape, side, triangle, transpose,
    /// diagonal and `alpha`; `a` and `b` hold one USM pointer per solve, group after group, and
    /// each `b` is overwritten. The host arrays are copied before the call returns.
    /// Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_ztrsm_batch_group_async(
        q: *mut c_void,
        groups: i64,
        side: *const i32,
        uplo: *const i32,
        trans: *const i32,
        diag: *const i32,
        m: *const i64,
        n: *const i64,
        alpha: *const f64,
        a: *const *const f64,
        lda: *const i64,
        b: *const *mut f64,
        ldb: *const i64,
        group_size: *const i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `axpy`: `y = alpha x + y` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_saxpy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        alpha: *const f32,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        y: *mut f32,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `axpy`: `y = alpha x + y` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_daxpy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        alpha: *const f64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        y: *mut f64,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `axpy`: `y = alpha x + y` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_caxpy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        alpha: *const f32,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        y: *mut f32,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `axpy`: `y = alpha x + y` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_zaxpy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        alpha: *const f64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        y: *mut f64,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `copy`: `y = x` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_scopy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        y: *mut f32,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `copy`: `y = x` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_dcopy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        y: *mut f64,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `copy`: `y = x` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_ccopy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        y: *mut f32,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `copy`: `y = x` for `batch` vectors of `n` elements, vector `i` at
    /// `base + i * stride_*`. Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_zcopy_batch_strided_async(
        q: *mut c_void,
        n: i64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        y: *mut f64,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `gemv`: `y = alpha op(A) x + beta y`; `alpha` and `beta` point at one scalar. Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_sgemv_batch_strided_async(
        q: *mut c_void,
        trans: i32,
        m: i64,
        n: i64,
        alpha: *const f32,
        a: *const f32,
        lda: i64,
        stride_a: i64,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        beta: *const f32,
        y: *mut f32,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `gemv`: `y = alpha op(A) x + beta y`; `alpha` and `beta` point at one scalar. Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_dgemv_batch_strided_async(
        q: *mut c_void,
        trans: i32,
        m: i64,
        n: i64,
        alpha: *const f64,
        a: *const f64,
        lda: i64,
        stride_a: i64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        beta: *const f64,
        y: *mut f64,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `gemv`: `y = alpha op(A) x + beta y`; `alpha` and `beta` point at one scalar. Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_cgemv_batch_strided_async(
        q: *mut c_void,
        trans: i32,
        m: i64,
        n: i64,
        alpha: *const f32,
        a: *const f32,
        lda: i64,
        stride_a: i64,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        beta: *const f32,
        y: *mut f32,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `gemv`: `y = alpha op(A) x + beta y`; `alpha` and `beta` point at one scalar. Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_zgemv_batch_strided_async(
        q: *mut c_void,
        trans: i32,
        m: i64,
        n: i64,
        alpha: *const f64,
        a: *const f64,
        lda: i64,
        stride_a: i64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        beta: *const f64,
        y: *mut f64,
        incy: i64,
        stride_y: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `dgmm`: `C = diag(x) A` (side 0) or `C = A diag(x)` (side 1). Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_sdgmm_batch_strided_async(
        q: *mut c_void,
        side: i32,
        m: i64,
        n: i64,
        a: *const f32,
        lda: i64,
        stride_a: i64,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        c: *mut f32,
        ldc: i64,
        stride_c: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `dgmm`: `C = diag(x) A` (side 0) or `C = A diag(x)` (side 1). Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure).
    #[allow(clippy::too_many_arguments)]
    pub fn bf_ddgmm_batch_strided_async(
        q: *mut c_void,
        side: i32,
        m: i64,
        n: i64,
        a: *const f64,
        lda: i64,
        stride_a: i64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        c: *mut f64,
        ldc: i64,
        stride_c: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `dgmm`: `C = diag(x) A` (side 0) or `C = A diag(x)` (side 1). Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_cdgmm_batch_strided_async(
        q: *mut c_void,
        side: i32,
        m: i64,
        n: i64,
        a: *const f32,
        lda: i64,
        stride_a: i64,
        x: *const f32,
        incx: i64,
        stride_x: i64,
        c: *mut f32,
        ldc: i64,
        stride_c: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
    /// Strided batched `dgmm`: `C = diag(x) A` (side 0) or `C = A diag(x)` (side 1). Operand `i` is at `base + i * stride_*`.
    /// Non-blocking, returns the event (null on failure). Complex elements and scalars are interleaved (re, im) reals.
    #[allow(clippy::too_many_arguments)]
    pub fn bf_zdgmm_batch_strided_async(
        q: *mut c_void,
        side: i32,
        m: i64,
        n: i64,
        a: *const f64,
        lda: i64,
        stride_a: i64,
        x: *const f64,
        incx: i64,
        stride_x: i64,
        c: *mut f64,
        ldc: i64,
        stride_c: i64,
        batch: i64,
        deps: *const *mut c_void,
        n_deps: i64,
    ) -> *mut c_void;
}
