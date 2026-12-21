// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP R4b: how much of the SYCL a developer writes by hand lifts today.
//!
//! The cases below are 20 kernel bodies written in the styles found in SYCL tutorials and samples
//! (USM pointers named `in0`/`out`, one `parallel_for`). They are hand-written by this project, NOT
//! a measured corpus of third-party code, so the fraction printed is a floor on what the front end
//! recognises, not an estimate of the lift rate on real-world SYCL. The test pins each case to its
//! current verdict, so a front-end change that moves one shows up here.
//! Toolchain-free: nothing here compiles SYCL.

use bonefish_sycl_parse::SYCL;
use unpopped::LiftError;
use unpopped_convert::lift_elementwise;
use unpopped_vocab::ElementKind;

const F32: &[ElementKind] = &[ElementKind::F32];

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Verdict {
    Lifts,
    Unrecognized,
    Inexpressible,
    NotAKernel,
}

fn kernel(body: &str) -> String {
    format!(
        "q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {{\n  size_t i = id[0];\n  {body}\n}});"
    )
}

fn verdict(src: &str) -> Verdict {
    match lift_elementwise(&SYCL, src, "case", F32) {
        Ok(_) => Verdict::Lifts,
        Err(LiftError::Unrecognized(_)) => Verdict::Unrecognized,
        Err(LiftError::Inexpressible(_)) => Verdict::Inexpressible,
        Err(LiftError::NotAKernel) => Verdict::NotAKernel,
        Err(e) => panic!("unclassified: {e:?}"),
    }
}

#[test]
fn the_hand_written_idiom_set_has_a_pinned_lift_fraction() {
    use Verdict::{Inexpressible as Inex, Lifts, NotAKernel as NotK, Unrecognized as Unrec};
    let cases: Vec<(&str, String, Verdict)> = vec![
        ("saxpy", kernel("out[i] = 2.0f * in0[i] + in1[i];"), Lifts),
        ("relu ternary", kernel("out[i] = in0[i] > 0.0f ? in0[i] : 0.0f;"), Lifts),
        ("sycl::fmax relu", kernel("out[i] = sycl::fmax(in0[i], 0.0f);"), Lifts),
        ("sigmoid", kernel("out[i] = 1.0f / (1.0f + sycl::exp(-in0[i]));"), Lifts),
        ("local binding", kernel("float t = in0[i] * in0[i];\n  out[i] = sycl::sqrt(t + 1.0f);"), Lifts),
        ("fabs", kernel("out[i] = sycl::fabs(in0[i]);"), Lifts),
        ("expf libm", kernel("out[i] = expf(in0[i]);"), Unrec),
        ("std::exp", kernel("out[i] = std::exp(in0[i]);"), Unrec),
        ("sycl::max", kernel("out[i] = sycl::max(in0[i], in1[i]);"), Unrec),
        ("sycl::fma", kernel("out[i] = sycl::fma(in0[i], in1[i], 1.0f);"), Unrec),
        ("static_cast", kernel("out[i] = static_cast<float>(in0[i]);"), Unrec),
        ("pointer offset", kernel("out[i] = in0[i + 1];"), Unrec),
        ("2d index", kernel("out[i] = in0[i * 4 + 1];"), Unrec),
        ("atomic", kernel("sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device> a(out[0]); a += in0[i];"), Inex),
        ("local memory", kernel("sycl::local_accessor<float, 1> tile(64, h); out[i] = in0[i];"), Inex),
        ("barrier", kernel("sycl::group_barrier(it.get_group()); out[i] = in0[i];"), Inex),
        ("sub-group", kernel("auto sg = it.get_sub_group(); out[i] = sycl::sub_group_shuffle(in0[i], 1);"), Inex),
        ("mkl call", kernel("oneapi::mkl::blas::gemm(q, a, b, c); out[i] = in0[i];"), Inex),
        ("no parallel_for", "void f(float* out, const float* in0) { out[0] = in0[0]; }".to_string(), NotK),
        ("plain loop", "void f(float* out, const float* in0, int n) { for (int i = 0; i < n; i++) out[i] = in0[i]; }".to_string(), NotK),
    ];
    let mut lifted = 0;
    let mut wrong = Vec::new();
    for (name, src, want) in &cases {
        let got = verdict(src);
        if got == Verdict::Lifts {
            lifted += 1;
        }
        println!("{name:<16} {got:?}");
        if got != *want {
            wrong.push(format!("{name}: want {want:?}, got {got:?}"));
        }
    }
    println!("lifted {lifted} of {}", cases.len());
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert_eq!(lifted, 6);
}
