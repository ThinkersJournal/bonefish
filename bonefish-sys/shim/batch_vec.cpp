// SPDX-License-Identifier: MIT OR Apache-2.0
// Strided batched vector routines over oneapi::mkl::blas::column_major (`axpy_batch`,
// `copy_batch`): `batch` independent vectors of `n` elements, vector `i` at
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
