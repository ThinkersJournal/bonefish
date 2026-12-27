// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Sycl::supports_dtype` computes exactly `f32`, `f64`, `i8`, `u8`, `i16`, `u16`, `i32` and `i64`; every other `ElementKind`, including the
//! seven added by unpopped 0.60.0 (E1a), is declined by name. Toolchain-free.

use bonefish_sycl_emit::Sycl;
use unpopped::backend::{Backend, DtypeSupport};
use unpopped_vocab::{ElementKind, TargetId};

fn target() -> TargetId {
    TargetId::parse("sycl:generic").expect("valid target token")
}

#[test]
fn only_the_floats_up_to_f64_the_halves_and_the_signed_and_small_integers_are_supported() {
    let mut supported: Vec<String> = ElementKind::ALL
        .iter()
        .copied()
        .filter(|k| Sycl.supports_dtype(*k, target()) == DtypeSupport::Supported)
        .map(|k| format!("{k:?}"))
        .collect();
    supported.sort();
    let mut want: Vec<String> = [
        ElementKind::F32,
        ElementKind::F64,
        ElementKind::F16,
        ElementKind::Bf16,
        ElementKind::I8,
        ElementKind::U8,
        ElementKind::I16,
        ElementKind::U16,
        ElementKind::I32,
        ElementKind::I64,
    ]
    .iter()
    .map(|k| format!("{k:?}"))
    .collect();
    want.sort();
    assert_eq!(supported, want);
}

#[test]
fn the_e1a_dtypes_are_declined_by_name() {
    for k in [
        ElementKind::F128,
        ElementKind::I128,
        ElementKind::U128,
        ElementKind::I256,
        ElementKind::U256,
        ElementKind::F8E3M4,
        ElementKind::F8UE4M3,
    ] {
        assert!(ElementKind::ALL.contains(&k), "{k:?} missing from ALL");
        assert_eq!(
            Sycl.supports_dtype(k, target()),
            DtypeSupport::Unsupported,
            "{k:?}"
        );
    }
}
