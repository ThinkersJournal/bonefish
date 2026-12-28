// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP R4b: `nd_range` / `item` kernel forms. Each case is pinned to its verdict; the last
//! cases are controls that must not lift. Toolchain-free.

use bonefish_sycl_parse::SYCL;
use unpopped_convert::lift_elementwise;
use unpopped_vocab::ElementKind;

fn nd(sig: &str, body: &str) -> String {
    format!(
        "q.parallel_for(sycl::nd_range<1>(sycl::range<1>(n), sycl::range<1>(64)), [=]({sig}) {{\n  {body}\n}});"
    )
}

fn lifts(src: &str) -> bool {
    lift_elementwise(&SYCL, src, "case", &[ElementKind::F32]).is_ok()
}

#[test]
fn nd_range_and_item_kernels_lift() {
    let nd_item = "sycl::nd_item<1> it";
    for (name, src) in [
        (
            "get_global_id",
            nd(
                nd_item,
                "size_t i = it.get_global_id(0);\n  out[i] = in0[i] * 2.0f;",
            ),
        ),
        (
            "get_global_linear_id",
            nd(
                nd_item,
                "size_t i = it.get_global_linear_id();\n  out[i] = in0[i] + 1.0f;",
            ),
        ),
        (
            "item get_id",
            nd(
                "sycl::item<1> it",
                "size_t i = it.get_id(0);\n  out[i] = in0[i] + 1.0f;",
            ),
        ),
        (
            "item subscript",
            nd(
                "sycl::item<1> it",
                "size_t i = it[0];\n  out[i] = in0[i] + 1.0f;",
            ),
        ),
    ] {
        assert!(lifts(&src), "{name} should lift");
    }
}

#[test]
fn nd_item_kernels_using_work_group_state_do_not_lift() {
    let nd_item = "sycl::nd_item<1> it";
    for (name, src) in [
        (
            "barrier",
            nd(
                nd_item,
                "size_t i = it.get_global_id(0);\n  sycl::group_barrier(it.get_group());\n  out[i] = in0[i];",
            ),
        ),
        (
            "local accessor",
            nd(
                nd_item,
                "size_t i = it.get_global_id(0);\n  sycl::local_accessor<float,1> t;\n  out[i] = in0[i];",
            ),
        ),
        (
            "no store",
            nd(
                nd_item,
                "size_t i = it.get_global_id(0);\n  float t = in0[i];",
            ),
        ),
    ] {
        assert!(!lifts(&src), "{name} must not lift");
    }
}

fn two_d(sig: &str, body: &str) -> String {
    format!("q.parallel_for(sycl::range<2>(r, c), [=]({sig}) {{\n  {body}\n}});")
}

#[test]
fn two_d_kernels_lift_when_the_index_is_the_linear_position() {
    for (name, src) in [
        (
            "id[0] * c + id[1]",
            two_d(
                "sycl::id<2> id",
                "size_t i = id[0] * c + id[1];\n  out[i] = in0[i] * 2.0f;",
            ),
        ),
        (
            "row and column locals",
            two_d(
                "sycl::id<2> id",
                "size_t i = id[0];\n  size_t j = id[1];\n  out[i * c + j] = in0[i * c + j] * 2.0f;",
            ),
        ),
        (
            "get_linear_id",
            two_d(
                "sycl::item<2> it",
                "size_t i = it.get_linear_id();\n  out[i] = in0[i] * 2.0f;",
            ),
        ),
    ] {
        assert!(lifts(&src), "{name} should lift");
    }
}

#[test]
fn two_d_kernels_indexed_by_one_coordinate_do_not_lift() {
    for (name, src) in [
        (
            "bare id[0]",
            two_d(
                "sycl::id<2> id",
                "size_t i = id[0];\n  out[i] = in0[i] * 2.0f;",
            ),
        ),
        (
            "item get_id(0)",
            two_d(
                "sycl::item<2> it",
                "size_t i = it.get_id(0);\n  out[i] = in0[i] * 2.0f;",
            ),
        ),
        (
            "row stride that is not the range's second extent",
            two_d(
                "sycl::id<2> id",
                "size_t i = id[0] * d + id[1];\n  out[i] = in0[i] * 2.0f;",
            ),
        ),
    ] {
        assert!(!lifts(&src), "{name} should not lift");
    }
}

#[test]
fn two_d_whole_id_and_global_linear_id_lift() {
    for (name, src) in [
        (
            "whole id",
            two_d("sycl::id<2> id", "out[id] = in0[id] * 2.0f;"),
        ),
        (
            "nd_item global linear id",
            two_d(
                "sycl::nd_item<2> it",
                "size_t i = it.get_global_linear_id();\n  out[i] = in0[i] * 2.0f;",
            ),
        ),
    ] {
        assert!(lifts(&src), "{name} should lift");
    }
}

#[test]
fn two_d_work_group_local_indexes_do_not_lift() {
    for (name, body) in [
        (
            "local linear id",
            "size_t i = it.get_local_linear_id();\n  out[i] = in0[i] * 2.0f;",
        ),
        (
            "local linear id through another name",
            "size_t l = it.get_local_linear_id();\n  size_t i = l;\n  out[i] = in0[i] * 2.0f;",
        ),
    ] {
        let src = two_d("sycl::nd_item<2> it", body);
        assert!(!lifts(&src), "{name} should not lift");
    }
}
