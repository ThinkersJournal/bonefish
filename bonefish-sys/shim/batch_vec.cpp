// SPDX-License-Identifier: MIT OR Apache-2.0
// Strided batched vector routines over oneapi::mkl::blas::column_major (`axpy_batch`,
// `copy_batch`, `gemv_batch`, `dgmm_batch`): `batch` independent operations, operand `i` at
// `base + i * stride_*`. Increments and strides count elements (complex elements for c/z, whose
// scalars and data are interleaved (re, im) reals). Non-blocking.
#include "common.hpp"

#include <complex>

namespace blas = oneapi::mkl::blas::column_major;

namespace {
template <class TY, class R>
void *axpy_batch(void *q, int64_t n, const R *alpha, const R *x, int64_t incx, int64_t stride_x,
                 R *y, int64_t incy, int64_t stride_y, int64_t batch, void *const *deps,
                 int64_t n_deps) {
  void *out = nullptr;
  bf::guard_mkl([&] {
    const TY al = *reinterpret_cast<const TY *>(alpha);
    out = bf::new_event(blas::axpy_batch(bf::Q(q), n, al, reinterpret_cast<const TY *>(x), incx,
                                         stride_x, reinterpret_cast<TY *>(y), incy, stride_y, batch,
                                         bf::deps_chained(*bf::Store(q), deps, n_deps)),
                        bf::Store(q));
  });
  return out;
}

template <class TY, class R>
void *copy_batch(void *q, int64_t n, const R *x, int64_t incx, int64_t stride_x, R *y,
                 int64_t incy, int64_t stride_y, int64_t batch, void *const *deps,
                 int64_t n_deps) {
  void *out = nullptr;
  bf::guard_mkl([&] {
    out = bf::new_event(blas::copy_batch(bf::Q(q), n, reinterpret_cast<const TY *>(x), incx,
                                         stride_x, reinterpret_cast<TY *>(y), incy, stride_y, batch,
                                         bf::deps_chained(*bf::Store(q), deps, n_deps)),
                        bf::Store(q));
  });
  return out;
}
template <class TY, class R>
void *gemv_batch(void *q, int32_t trans, int64_t m, int64_t n, const R *alpha, const R *a, int64_t lda, int64_t stride_a, const R *x, int64_t incx, int64_t stride_x, const R *beta, R *y, int64_t incy, int64_t stride_y, int64_t batch, void *const *deps, int64_t n_deps) {
  void *out = nullptr;
  bf::guard_mkl([&] {
    const TY al = *reinterpret_cast<const TY *>(alpha);
    const TY be = *reinterpret_cast<const TY *>(beta);
    const auto tr = trans == 1   ? oneapi::mkl::transpose::trans
                    : trans == 2 ? oneapi::mkl::transpose::conjtrans
                                 : oneapi::mkl::transpose::nontrans;
    out = bf::new_event(
        blas::gemv_batch(bf::Q(q), tr, m, n, al, reinterpret_cast<const TY *>(a), lda, stride_a,
                         reinterpret_cast<const TY *>(x), incx, stride_x, be,
                         reinterpret_cast<TY *>(y), incy, stride_y, batch,
                         bf::deps_chained(*bf::Store(q), deps, n_deps)),
        bf::Store(q));
  });
  return out;
}

template <class TY, class R>
void *dgmm_batch(void *q, int32_t side, int64_t m, int64_t n, const R *a, int64_t lda, int64_t stride_a, const R *x, int64_t incx, int64_t stride_x, R *c, int64_t ldc, int64_t stride_c, int64_t batch, void *const *deps, int64_t n_deps) {
  void *out = nullptr;
  bf::guard_mkl([&] {
    const auto sd = side == 0 ? oneapi::mkl::side::left : oneapi::mkl::side::right;
    out = bf::new_event(
        blas::dgmm_batch(bf::Q(q), sd, m, n, reinterpret_cast<const TY *>(a), lda, stride_a,
                         reinterpret_cast<const TY *>(x), incx, stride_x,
                         reinterpret_cast<TY *>(c), ldc, stride_c, batch,
                         bf::deps_chained(*bf::Store(q), deps, n_deps)),
        bf::Store(q));
  });
  return out;
}
} // namespace

#define BF_AXPY_BATCH(name, TY, R)                                                                \
  BF_API void *name(void *q, int64_t n, const R *alpha, const R *x, int64_t incx,                \
                    int64_t stride_x, R *y, int64_t incy, int64_t stride_y, int64_t batch,       \
                    void *const *deps, int64_t n_deps) {                                         \
    return axpy_batch<TY, R>(q, n, alpha, x, incx, stride_x, y, incy, stride_y, batch, deps,     \
                             n_deps);                                                            \
  }

#define BF_COPY_BATCH(name, TY, R)                                                                \
  BF_API void *name(void *q, int64_t n, const R *x, int64_t incx, int64_t stride_x, R *y,        \
                    int64_t incy, int64_t stride_y, int64_t batch, void *const *deps,            \
                    int64_t n_deps) {                                                            \
    return copy_batch<TY, R>(q, n, x, incx, stride_x, y, incy, stride_y, batch, deps, n_deps);   \
  }

BF_AXPY_BATCH(bf_saxpy_batch_strided_async, float, float)
BF_AXPY_BATCH(bf_daxpy_batch_strided_async, double, double)
BF_AXPY_BATCH(bf_caxpy_batch_strided_async, std::complex<float>, float)
BF_AXPY_BATCH(bf_zaxpy_batch_strided_async, std::complex<double>, double)
BF_COPY_BATCH(bf_scopy_batch_strided_async, float, float)
BF_COPY_BATCH(bf_dcopy_batch_strided_async, double, double)
BF_COPY_BATCH(bf_ccopy_batch_strided_async, std::complex<float>, float)
BF_COPY_BATCH(bf_zcopy_batch_strided_async, std::complex<double>, double)

#define BF_GEMV_BATCH(name, TY, R) \
  BF_API void *name(void *q, int32_t trans, int64_t m, int64_t n, const R *alpha, const R *a, int64_t lda, int64_t stride_a, const R *x, int64_t incx, int64_t stride_x, const R *beta, R *y, int64_t incy, int64_t stride_y, int64_t batch, void *const *deps, int64_t n_deps) { \
    return gemv_batch<TY, R>(q, trans, m, n, alpha, a, lda, stride_a, x, incx, stride_x, beta, y, incy, stride_y, batch, deps, n_deps); \
  }

BF_GEMV_BATCH(bf_sgemv_batch_strided_async, float, float)
BF_GEMV_BATCH(bf_dgemv_batch_strided_async, double, double)
BF_GEMV_BATCH(bf_cgemv_batch_strided_async, std::complex<float>, float)
BF_GEMV_BATCH(bf_zgemv_batch_strided_async, std::complex<double>, double)

#define BF_DGMM_BATCH(name, TY, R) \
  BF_API void *name(void *q, int32_t side, int64_t m, int64_t n, const R *a, int64_t lda, int64_t stride_a, const R *x, int64_t incx, int64_t stride_x, R *c, int64_t ldc, int64_t stride_c, int64_t batch, void *const *deps, int64_t n_deps) { \
    return dgmm_batch<TY, R>(q, side, m, n, a, lda, stride_a, x, incx, stride_x, c, ldc, stride_c, batch, deps, n_deps); \
  }

BF_DGMM_BATCH(bf_sdgmm_batch_strided_async, float, float)
BF_DGMM_BATCH(bf_ddgmm_batch_strided_async, double, double)
BF_DGMM_BATCH(bf_cdgmm_batch_strided_async, std::complex<float>, float)
BF_DGMM_BATCH(bf_zdgmm_batch_strided_async, std::complex<double>, double)
