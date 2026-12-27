// SPDX-License-Identifier: MIT OR Apache-2.0
//! f16 and bf16 contiguous elementwise lowering (ROADMAP R4a). Toolchain-free: these pin the emitted
//! SOURCE text and the typed declines. The halves are stored as 16 bits and computed as `float`.

use bonefish_sycl_emit::Sycl;
use unpopped::backend::LowerError;
use unpopped::ir::{OpDef, input};
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

fn key_for(cat: OpCategory, dt: ElementKind, arity: usize, n: i64) -> unpopped_vocab::StructureKey {
    let d = OperandDesc::new(1, &[n], &[1], dt, 256);
    let ops = vec![d; arity + 1];
    structure_key(cat, &ops, ArchSku::Sm89)
}

fn src(dt: ElementKind, op: &OpDef, cat: OpCategory, arity: usize) -> Result<String, LowerError> {
    try_generate(op, &key_for(cat, dt, arity, 7), &Sycl).map(|k| k.source)
}

#[test]
fn positive_control_f32_still_lowers() {
    let op = OpDef::elementwise("add", 2, &[ElementKind::F32], input(0) + input(1));
    assert!(src(ElementKind::F32, &op, OpCategory::BinaryElementwise, 2).is_ok());
}

#[test]
fn add_mul_axpy_lower_at_f16_and_bf16_with_float_compute() {
    for (dt, load) in [
        (ElementKind::F16, "unpopped_f16_load"),
        (ElementKind::Bf16, "unpopped_bf16_load"),
    ] {
        for (name, e) in [
            ("add", input(0) + input(1)),
            ("mul", input(0) * input(1)),
            ("axpy", input(0) * input(1) + input(0)),
        ] {
            let op = OpDef::elementwise(name, 2, &[dt], e);
            let s = src(dt, &op, OpCategory::BinaryElementwise, 2)
                .unwrap_or_else(|e| panic!("{name} at {dt:?} must lower: {e:?}"));
            assert!(
                s.contains(load),
                "{name} at {dt:?}: operands decode through {load}:\n{s}"
            );
            assert!(
                s.contains("unsigned short"),
                "{name} at {dt:?}: 16-bit storage:\n{s}"
            );
        }
    }
}

#[test]
fn exp_lowers_at_f16_and_bf16_through_the_sycl_overload() {
    for dt in [ElementKind::F16, ElementKind::Bf16] {
        let op = OpDef::elementwise("expop", 1, &[dt], input(0).exp());
        let s = src(dt, &op, OpCategory::UnaryElementwise, 1)
            .unwrap_or_else(|e| panic!("exp at {dt:?} must lower: {e:?}"));
        assert!(s.contains("sycl::exp"), "exp at {dt:?}:\n{s}");
        assert!(!s.contains(" exp("), "no bare libm call at {dt:?}:\n{s}");
    }
}

#[test]
fn the_other_small_floats_stay_declined() {
    for dt in [ElementKind::Fp8E5M2, ElementKind::Fp8E4M3FN] {
        let op = OpDef::elementwise("add", 2, &[dt], input(0) + input(1));
        match src(dt, &op, OpCategory::BinaryElementwise, 2) {
            Err(LowerError::UnsupportedDtype { dtype, .. }) => assert_eq!(dtype, dt),
            other => panic!("expected UnsupportedDtype at {dt:?}, got {other:?}"),
        }
    }
}
