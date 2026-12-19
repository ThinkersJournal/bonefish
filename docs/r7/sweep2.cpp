// SPDX-License-Identifier: MIT OR Apache-2.0
// ROADMAP R7 (second harness): the cases sweep.cpp does not cover.
//   part 1: double unary math. Reference = the host libm in double, so the figure is the device's
//           disagreement with the host libm in ULPs of double, NOT an error against a correctly
//           rounded value (no wider type is portable to the MSVC target).
//   part 2: float binary ops pow and atan2 (reference in double, as sweep.cpp), libm vs sycl:: spelling.
//   part 3: sycl::vec<float,4> exp/sin/log against the scalar double reference (sycl:: spelling only).
// Build once per flag set (run.sh does it) and compare the tables.
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <string>

static const int N = 8192;

static double ulp_f(float got, double ref) {
  float rf = static_cast<float>(ref);
  if (std::isnan(ref)) return std::isnan(got) ? 0.0 : 1e30;
  if (std::isinf(ref)) return (got == rf) ? 0.0 : 1e30;
  if (std::isnan(got) || std::isinf(got)) return 1e30;
  float up = std::nextafter(rf, INFINITY);
  float dn = std::nextafter(rf, -INFINITY);
  double ulp = std::fmax(static_cast<double>(up) - rf, static_cast<double>(rf) - dn) / 2.0;
  if (ulp == 0.0) ulp = std::ldexp(1.0, -149);
  return std::fabs(static_cast<double>(got) - ref) / ulp;
}

static double ulp_d(double got, double ref) {
  if (std::isnan(ref)) return std::isnan(got) ? 0.0 : 1e30;
  if (std::isinf(ref)) return (got == ref) ? 0.0 : 1e30;
  if (std::isnan(got) || std::isinf(got)) return 1e30;
  double up = std::nextafter(ref, INFINITY);
  double dn = std::nextafter(ref, -INFINITY);
  double ulp = std::fmax(up - ref, ref - dn);
  if (ulp == 0.0) ulp = std::ldexp(1.0, -1074);
  return std::fabs(got - ref) / ulp;
}

#define DOPS(X)                                                                                   \
  X(exp, exp(x), sycl::exp(x), -10.0, 10.0)                                                       \
  X(log, log(x), sycl::log(x), 1e-3, 1e3)                                                         \
  X(sin, sin(x), sycl::sin(x), -100.0, 100.0)                                                     \
  X(cos, cos(x), sycl::cos(x), -100.0, 100.0)                                                     \
  X(tan, tan(x), sycl::tan(x), -1.4, 1.4)                                                         \
  X(tanh, tanh(x), sycl::tanh(x), -10.0, 10.0)                                                    \
  X(erf, erf(x), sycl::erf(x), -4.0, 4.0)                                                         \
  X(sqrt, sqrt(x), sycl::sqrt(x), 0.0, 1e4)

int main() {
  sycl::queue q{sycl::default_selector_v};
  sycl::device dev = q.get_device();
  std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
  if (!dev.has(sycl::aspect::fp64)) std::printf("fp64: NOT supported, part 1 skipped\n");
  double *din = sycl::malloc_shared<double>(N, q);
  double *d1 = sycl::malloc_shared<double>(N, q);
  double *d2 = sycl::malloc_shared<double>(N, q);
  if (dev.has(sycl::aspect::fp64)) {
    std::printf("part 1: double unary, ULP of double vs host libm\n%-10s %14s %14s\n", "op",
                "libm-spelling", "sycl::-spelling");
#define RUND(NAME, LIBM, SYCLF, LO, HI)                                                           \
  {                                                                                               \
    for (int i = 0; i < N; i++) din[i] = (LO) + ((HI) - (LO)) * (static_cast<double>(i) / (N - 1)); \
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {                                       \
       double x = din[id];                                                                        \
       d1[id] = LIBM;                                                                             \
       d2[id] = SYCLF;                                                                            \
     }).wait();                                                                                   \
    double m1 = 0, m2 = 0;                                                                        \
    for (int i = 0; i < N; i++) {                                                                 \
      double x = din[i];                                                                          \
      double r = LIBM;                                                                            \
      m1 = std::fmax(m1, ulp_d(d1[i], r));                                                        \
      m2 = std::fmax(m2, ulp_d(d2[i], r));                                                        \
    }                                                                                             \
    std::printf("%-10s %14.2f %14.2f\n", #NAME, m1, m2);                                          \
  }
    DOPS(RUND)
  }
  float *a = sycl::malloc_shared<float>(N, q);
  float *b = sycl::malloc_shared<float>(N, q);
  float *o1 = sycl::malloc_shared<float>(N, q);
  float *o2 = sycl::malloc_shared<float>(N, q);
  std::printf("part 2: float binary, ULP vs double reference\n%-10s %14s %14s\n", "op",
              "libm-spelling", "sycl::-spelling");
#define RUNB(NAME, LIBM, SYCLF, REF, ALO, AHI, BLO, BHI)                                          \
  {                                                                                               \
    for (int i = 0; i < N; i++) {                                                                 \
      float t = static_cast<float>(i) / (N - 1);                                                  \
      a[i] = (ALO) + ((AHI) - (ALO)) * t;                                                         \
      b[i] = (BLO) + ((BHI) - (BLO)) * (1.0f - t * t);                                            \
    }                                                                                             \
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {                                       \
       float x = a[id], y = b[id];                                                                \
       o1[id] = LIBM;                                                                             \
       o2[id] = SYCLF;                                                                            \
     }).wait();                                                                                   \
    double m1 = 0, m2 = 0;                                                                        \
    for (int i = 0; i < N; i++) {                                                                 \
      double x = a[i], y = b[i];                                                                  \
      double r = REF;                                                                             \
      m1 = std::fmax(m1, ulp_f(o1[i], r));                                                        \
      m2 = std::fmax(m2, ulp_f(o2[i], r));                                                        \
    }                                                                                             \
    std::printf("%-10s %14.2f %14.2f\n", #NAME, m1, m2);                                          \
  }
  RUNB(pow, powf(x, y), sycl::pow(x, y), std::pow(x, y), 0.1f, 20.0f, -5.0f, 5.0f)
  RUNB(atan2, atan2f(y, x), sycl::atan2(y, x), std::atan2(y, x), -50.0f, 50.0f, -50.0f, 50.0f)
  RUNB(hypot, hypotf(x, y), sycl::hypot(x, y), std::hypot(x, y), -50.0f, 50.0f, -50.0f, 50.0f)
  RUNB(fmod, fmodf(x, y), sycl::fmod(x, y), std::fmod(x, y), -50.0f, 50.0f, 0.5f, 7.0f)
  std::printf("part 3: sycl::vec<float,4>, sycl:: spelling, ULP vs double reference\n%-10s %14s\n", "op",
              "vec4");
#define RUNV(NAME, SYCLF, REF, LO, HI)                                                            \
  {                                                                                               \
    for (int i = 0; i < N; i++) a[i] = (LO) + ((HI) - (LO)) * (static_cast<float>(i) / (N - 1));  \
    q.parallel_for(sycl::range<1>(N / 4), [=](sycl::id<1> id) {                                   \
       sycl::vec<float, 4> v(a[4 * id], a[4 * id + 1], a[4 * id + 2], a[4 * id + 3]);             \
       sycl::vec<float, 4> r = SYCLF;                                                             \
       o1[4 * id] = r[0]; o1[4 * id + 1] = r[1]; o1[4 * id + 2] = r[2]; o1[4 * id + 3] = r[3];    \
     }).wait();                                                                                   \
    double m1 = 0;                                                                                \
    for (int i = 0; i < N; i++) {                                                                 \
      double x = a[i];                                                                            \
      m1 = std::fmax(m1, ulp_f(o1[i], REF));                                                      \
    }                                                                                             \
    std::printf("%-10s %14.2f\n", #NAME, m1);                                                     \
  }
  RUNV(exp, sycl::exp(v), std::exp(x), -10.0f, 10.0f)
  RUNV(sin, sycl::sin(v), std::sin(x), -100.0f, 100.0f)
  RUNV(log, sycl::log(v), std::log(x), 1e-3f, 1e3f)
  sycl::free(din, q); sycl::free(d1, q); sycl::free(d2, q);
  sycl::free(a, q); sycl::free(b, q); sycl::free(o1, q); sycl::free(o2, q);
  return 0;
}
