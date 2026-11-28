// SPDX-License-Identifier: MIT OR Apache-2.0
//! I32/I64 contiguous elementwise lowering (ROADMAP R4a, "more dtypes"). Toolchain-free: these pin the
//! emitted SOURCE and the typed declines. Whether the source computes the oracle's values on a SYCL
//! device is `int_device.rs` (skips loudly without icpx).
//!
//! Semantics the oracle fixes (unpopped `oracle::binary_op_int`, read at 0.65.1): `+ - *` WRAP; a shift
//! count is read as unsigned and taken modulo the promoted width (32 for I32, 64 for I64); `Shr` is
//! arithmetic on signed types. C++ makes signed overflow and an out-of-range shift count UB, so the
//! emission computes in the UNSIGNED type and masks the count.

use bonefish_sycl_emit::Sycl;
use unpopped::backend::LowerError;
use unpopped::ir::{BinaryOp, OpDef, input};
use unpopped::try_generate;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

fn key_for(dt: ElementKind, n: i64) -> unpopped_vocab::StructureKey {
    let d = OperandDesc::new(1, &[n], &[1], dt, 256);
    structure_key(OpCategory::BinaryElementwise, &[d, d, d], ArchSku::Sm89)
}

fn src(dt: ElementKind, op: &OpDef) -> Result<String, LowerError> {
    try_generate(op, &key_for(dt, 7), &Sycl).map(|k| k.source)
}

#[test]
fn positive_control_f32_still_lowers() {
    let op = OpDef::elementwise("add", 2, &[ElementKind::F32], input(0) + input(1));
    assert!(src(ElementKind::F32, &op).is_ok());
}

#[test]
fn add_sub_mul_lower_at_i32_and_i64_through_the_unsigned_type() {
    for (dt, signed, unsigned) in [
        (ElementKind::I32, "int", "unsigned int"),
        (ElementKind::I64, "long long", "unsigned long long"),
    ] {
        for (name, e) in [
            ("add", input(0) + input(1)),
            ("sub", input(0) - input(1)),
            ("mul", input(0) * input(1)),
        ] {
            let op = OpDef::elementwise(name, 2, &[dt], e);
            let s = src(dt, &op).unwrap_or_else(|e| panic!("{name} at {dt:?} must lower: {e:?}"));
            assert!(
                s.contains(&format!("static_cast<{unsigned}>(in0[i])")),
                "{name} at {dt:?}: operands must be read as {unsigned}:\n{s}"
            );
            assert!(
                s.contains(&format!("out[i] = static_cast<{signed}>(")),
                "{name} at {dt:?}: the store must cast back to {signed}:\n{s}"
            );
        }
    }
}

#[test]
fn shifts_mask_the_count_to_the_promoted_width() {
    for (dt, mask) in [(ElementKind::I32, "31"), (ElementKind::I64, "63")] {
        for (name, bop) in [("shl", BinaryOp::Shl), ("shr", BinaryOp::Shr)] {
            let op = OpDef::elementwise(name, 2, &[dt], input(0).binary(bop, input(1)));
            let s = src(dt, &op).unwrap_or_else(|e| panic!("{name} at {dt:?} must lower: {e:?}"));
            assert!(
                s.contains(&format!("& {mask}")),
                "{name} at {dt:?}: the count must be masked with {mask}:\n{s}"
            );
        }
    }
}

#[test]
fn bit_ops_lower() {
    for (name, bop) in [
        ("and", BinaryOp::BitAnd),
        ("or", BinaryOp::BitOr),
        ("xor", BinaryOp::BitXor),
    ] {
        let op = OpDef::elementwise(name, 2, &[ElementKind::I32], input(0).binary(bop, input(1)));
        assert!(src(ElementKind::I32, &op).is_ok(), "{name}");
    }
}

#[test]
fn narrower_and_other_dtypes_stay_declined() {
    for dt in [
        ElementKind::I8,
        ElementKind::U8,
        ElementKind::I16,
        ElementKind::U16,
        ElementKind::U32,
        ElementKind::U64,
        ElementKind::F16,
        ElementKind::Bool,
    ] {
        let op = OpDef::elementwise("add", 2, &[dt], input(0) + input(1));
        match src(dt, &op) {
            Err(_) => {}
            Ok(s) => panic!("{dt:?} must stay declined, lowered:\n{s}"),
        }
    }
}

#[test]
fn ops_with_no_integer_lowering_are_typed_declines_not_panics() {
    // Positive control: add at i32 lowers (see above). Each of these must come back as an error value:
    // upstream's integer spellers panic on them, so an unwind here would be this crate's bug.
    let dt = ElementKind::I32;
    let cases = [
        (
            "div",
            OpDef::elementwise("div", 2, &[dt], input(0) / input(1)),
        ),
        (
            "min",
            OpDef::elementwise("min", 2, &[dt], input(0).binary(BinaryOp::Min, input(1))),
        ),
    ];
    for (name, op) in cases {
        let r = std::panic::catch_unwind(|| src(dt, &op));
        match r {
            Ok(Err(_)) => {}
            Ok(Ok(s)) => panic!(
                "{name} at i32 must be declined, lowered:
{s}"
            ),
            Err(_) => panic!("{name} at i32 panicked instead of declining"),
        }
    }
}
