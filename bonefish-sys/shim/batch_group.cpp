// SPDX-License-Identifier: MIT OR Apache-2.0
// Group (pointer-array) batched GEMM and TRSM over oneapi::mkl::blas::column_major: `groups`
// groups, each with one shape, leading dimensions, transposes and scalars; `a`, `b`, `c` hold one
// USM pointer per product, `group_size[g]` of them for group g, group after group. Non-blocking.
//
// The caller's host arrays are copied before the call returns, so they may be freed at once. The
// copies (the pointer arrays in shared USM) live until a host task that depends on the product has
// run; the returned event is that host task's.
#include "common.hpp"

#include <complex>

namespace blas = oneapi::mkl::blas::column_major;

namespace {
oneapi::mkl::transpose Tg(int32_t t) {
  switch (t) {
  case 1: return oneapi::mkl::transpose::trans;
  case 2: return oneapi::mkl::transpose::conjtrans;
  default: return oneapi::mkl::transpose::nontrans;
  }
}

template <class TY> struct GroupArgs {
  sycl::context ctx;
  std::vector<oneapi::mkl::transpose> ta, tb;
  std::vector<int64_t> m, n, k, lda, ldb, ldc, size;
  std::vector<TY> alpha, beta;
  const TY **a = nullptr, **b = nullptr;
  TY **c = nullptr;

  explicit GroupArgs(const sycl::context &x) : ctx(x) {}
  GroupArgs(const GroupArgs &) = delete;
  GroupArgs &operator=(const GroupArgs &) = delete;
  ~GroupArgs() { release(); }
  void release() {
    if (a) sycl::free(a, ctx);
    if (b) sycl::free(b, ctx);
    if (c) sycl::free(c, ctx);
    a = b = nullptr;
    c = nullptr;
  }
};

// `R` is the real type behind `TY`: `alpha` and `beta` are `groups` values of `TY`, i.e. for a
// complex `TY` twice as many interleaved (re, im) reals.
template <class TY, class R>
void *gemm_batch_group_async(void *q, int64_t groups, const int32_t *ta, const int32_t *tb,
                             const int64_t *m, const int64_t *n, const int64_t *k, const R *alpha,
                             const R *const *a, const int64_t *lda, const R *const *b,
                             const int64_t *ldb, const R *beta, R *const *c, const int64_t *ldc,
                             const int64_t *group_size, void *const *deps, int64_t n_deps) {
  void *out = nullptr;
  bf::guard_mkl([&] {
    if (groups < 1) throw std::invalid_argument("gemm_batch: need at least one group");
    int64_t total = 0;
    for (int64_t g = 0; g < groups; g++) {
      if (group_size[g] < 0) throw std::invalid_argument("gemm_batch: negative group size");
      total += group_size[g];
    }
    if (total < 1) throw std::invalid_argument("gemm_batch: every group is empty");

    sycl::queue &queue = bf::Q(q);
    auto args = std::make_shared<GroupArgs<TY>>(queue.get_context());
    const TY *al = reinterpret_cast<const TY *>(alpha);
    const TY *be = reinterpret_cast<const TY *>(beta);
    for (int64_t g = 0; g < groups; g++) {
      args->ta.push_back(Tg(ta[g]));
      args->tb.push_back(Tg(tb[g]));
    }
    args->m.assign(m, m + groups);
    args->n.assign(n, n + groups);
    args->k.assign(k, k + groups);
    args->lda.assign(lda, lda + groups);
    args->ldb.assign(ldb, ldb + groups);
    args->ldc.assign(ldc, ldc + groups);
    args->size.assign(group_size, group_size + groups);
    args->alpha.assign(al, al + groups);
    args->beta.assign(be, be + groups);
    args->a = sycl::malloc_shared<const TY *>(total, queue);
    args->b = sycl::malloc_shared<const TY *>(total, queue);
    args->c = sycl::malloc_shared<TY *>(total, queue);
    if (!args->a || !args->b || !args->c)
      throw std::runtime_error("gemm_batch: could not allocate the pointer arrays");
    for (int64_t i = 0; i < total; i++) {
      args->a[i] = reinterpret_cast<const TY *>(a[i]);
      args->b[i] = reinterpret_cast<const TY *>(b[i]);
      args->c[i] = reinterpret_cast<TY *>(c[i]);
    }

    sycl::event product = blas::gemm_batch(
        queue, args->ta.data(), args->tb.data(), args->m.data(), args->n.data(), args->k.data(),
        args->alpha.data(), args->a, args->lda.data(), args->b, args->ldb.data(),
        args->beta.data(), args->c, args->ldc.data(), groups, args->size.data(),
        bf::deps_chained(*bf::Store(q), deps, n_deps));
    sycl::event done;
    try {
      done = queue.submit([&](sycl::handler &h) {
        h.depends_on(product);
        h.host_task([args] { args->release(); });
      });
    } catch (...) {
      product.wait();
      throw;
    }
    out = bf::new_event(done, bf::Store(q));
  });
  return out;
}

template <class TY> struct GroupTrsmArgs {
  sycl::context ctx;
  std::vector<oneapi::mkl::side> side;
  std::vector<oneapi::mkl::uplo> uplo;
  std::vector<oneapi::mkl::transpose> trans;
  std::vector<oneapi::mkl::diag> diag;
  std::vector<int64_t> m, n, lda, ldb, size;
  std::vector<TY> alpha;
  const TY **a = nullptr;
  TY **b = nullptr;

  explicit GroupTrsmArgs(const sycl::context &x) : ctx(x) {}
  GroupTrsmArgs(const GroupTrsmArgs &) = delete;
  GroupTrsmArgs &operator=(const GroupTrsmArgs &) = delete;
  ~GroupTrsmArgs() { release(); }
  void release() {
    if (a) sycl::free(a, ctx);
    if (b) sycl::free(b, ctx);
    a = nullptr;
    b = nullptr;
  }
};

template <class TY, class R>
void *trsm_batch_group_async(void *q, int64_t groups, const int32_t *side, const int32_t *uplo,
                             const int32_t *trans, const int32_t *diag, const int64_t *m,
                             const int64_t *n, const R *alpha, const R *const *a,
                             const int64_t *lda, R *const *b, const int64_t *ldb,
                             const int64_t *group_size, void *const *deps, int64_t n_deps) {
  void *out = nullptr;
  bf::guard_mkl([&] {
    if (groups < 1) throw std::invalid_argument("trsm_batch: need at least one group");
    int64_t total = 0;
    for (int64_t g = 0; g < groups; g++) {
      if (group_size[g] < 0) throw std::invalid_argument("trsm_batch: negative group size");
      total += group_size[g];
    }
    if (total < 1) throw std::invalid_argument("trsm_batch: every group is empty");

    sycl::queue &queue = bf::Q(q);
    auto args = std::make_shared<GroupTrsmArgs<TY>>(queue.get_context());
    for (int64_t g = 0; g < groups; g++) {
      args->side.push_back(side[g] == 0 ? oneapi::mkl::side::left : oneapi::mkl::side::right);
      args->uplo.push_back(uplo[g] == 0 ? oneapi::mkl::uplo::upper : oneapi::mkl::uplo::lower);
      args->trans.push_back(Tg(trans[g]));
      args->diag.push_back(diag[g] == 0 ? oneapi::mkl::diag::nonunit : oneapi::mkl::diag::unit);
    }
    args->m.assign(m, m + groups);
    args->n.assign(n, n + groups);
    args->lda.assign(lda, lda + groups);
    args->ldb.assign(ldb, ldb + groups);
    args->size.assign(group_size, group_size + groups);
    const TY *al = reinterpret_cast<const TY *>(alpha);
    args->alpha.assign(al, al + groups);
    args->a = sycl::malloc_shared<const TY *>(total, queue);
    args->b = sycl::malloc_shared<TY *>(total, queue);
    if (!args->a || !args->b)
      throw std::runtime_error("trsm_batch: could not allocate the pointer arrays");
    for (int64_t i = 0; i < total; i++) {
      args->a[i] = reinterpret_cast<const TY *>(a[i]);
      args->b[i] = reinterpret_cast<TY *>(b[i]);
    }

    sycl::event product = blas::trsm_batch(
        queue, args->side.data(), args->uplo.data(), args->trans.data(), args->diag.data(),
        args->m.data(), args->n.data(), args->alpha.data(), args->a, args->lda.data(), args->b,
        args->ldb.data(), groups, args->size.data(),
        bf::deps_chained(*bf::Store(q), deps, n_deps));
    sycl::event done;
    try {
      done = queue.submit([&](sycl::handler &h) {
        h.depends_on(product);
        h.host_task([args] { args->release(); });
      });
    } catch (...) {
      product.wait();
      throw;
    }
    out = bf::new_event(done, bf::Store(q));
  });
  return out;
}
} // namespace

#define BF_GEMM_BATCH_GROUP(name, TY, R)                                                          \
  BF_API void *name(void *q, int64_t groups, const int32_t *ta, const int32_t *tb,               \
                    const int64_t *m, const int64_t *n, const int64_t *k, const R *alpha,        \
                    const R *const *a, const int64_t *lda, const R *const *b,                    \
                    const int64_t *ldb, const R *beta, R *const *c, const int64_t *ldc,          \
                    const int64_t *group_size, void *const *deps, int64_t n_deps) {              \
    return gemm_batch_group_async<TY, R>(q, groups, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, \
                                         c, ldc, group_size, deps, n_deps);                      \
  }

BF_GEMM_BATCH_GROUP(bf_sgemm_batch_group_async, float, float)
BF_GEMM_BATCH_GROUP(bf_dgemm_batch_group_async, double, double)
BF_GEMM_BATCH_GROUP(bf_cgemm_batch_group_async, std::complex<float>, float)
BF_GEMM_BATCH_GROUP(bf_zgemm_batch_group_async, std::complex<double>, double)

#define BF_TRSM_BATCH_GROUP(name, TY, R)                                                          \
  BF_API void *name(void *q, int64_t groups, const int32_t *side, const int32_t *uplo,           \
                    const int32_t *trans, const int32_t *diag, const int64_t *m,                 \
                    const int64_t *n, const R *alpha, const R *const *a, const int64_t *lda,     \
                    R *const *b, const int64_t *ldb, const int64_t *group_size,                  \
                    void *const *deps, int64_t n_deps) {                                         \
    return trsm_batch_group_async<TY, R>(q, groups, side, uplo, trans, diag, m, n, alpha, a,     \
                                         lda, b, ldb, group_size, deps, n_deps);                 \
  }

BF_TRSM_BATCH_GROUP(bf_strsm_batch_group_async, float, float)
BF_TRSM_BATCH_GROUP(bf_dtrsm_batch_group_async, double, double)
BF_TRSM_BATCH_GROUP(bf_ctrsm_batch_group_async, std::complex<float>, float)
BF_TRSM_BATCH_GROUP(bf_ztrsm_batch_group_async, std::complex<double>, double)
