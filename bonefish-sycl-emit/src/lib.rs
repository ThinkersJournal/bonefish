// SPDX-License-Identifier: MIT OR Apache-2.0
//! SYCL/DPC++ backend for the neutral `unpopped` kernel generator.
//!
//! [`Sycl`] lowers a [`KernelPlan`] to SYCL C++ source: one `extern "C"` host function that
//! submits a `parallel_for` on a caller-provided `sycl::queue`. Modelled on the normative
//! reference emitter `unpopped-cpu-c` (0.34.11), and like it deliberately narrow in v1.
//!
//! # v1 scope (honest boundary)
//!
//! - Dtypes: `f32` and `f64` ([`Backend::supports_dtype`]). Everything else is a typed decline.
//! - Schedule: [`Schedule::Scalar`] and [`Schedule::Vectorized`] (the contiguous, single-output
//!   elementwise cell). A vectorized plan is a request for wider accesses, never a different
//!   result, so it lowers to the same one-element-per-work-item kernel; `n` stays the element count.
//!   Every other schedule is [`LowerError::UnsupportedSchedule`].
//! - Kernel layer: none. `Backend::lower_kernel` is not overridden, so any `KernelFn` (including
//!   unpopped 0.40's `Stmt::AtomicRmw`) is refused with `LowerError::UnsupportedKernel`; top-level
//!   `MbarInit`/`MbarArrive`/`MbarCompleteTx`/`MbarWait`/`CopyBulk`/`Tcgen05Commit`/`WgmmaWait` (unpopped 0.56.2),
//!   `LaunchGrid` and a function's `max_depth` are named in that reason; a future
//!   path would spell an atomic with `sycl::atomic_ref` (`fetch_add` / `fetch_max` / `fetch_min`).
//! - Body nodes: input, constant, parameter, `+ - * /`, unary, binary, select, fma. A body with
//!   casts, bitcasts, qualifiers, locals, coordinates, reductions or packs is refused
//!   ([`LowerError::UnsupportedOp`]) rather than lowered through a default seam that panics.
//!
//! # The generated ABI
//!
//! ```text
//! extern "C" int NAME(void* queue, const T* in0, ..., T* out, long long n, T p0, ...);
//! ```
//!
//! `queue` is a `sycl::queue*`; every pointer must be USM reachable from that queue. The return
//! value is `0` on success, `1` for a SYCL exception, `2` for any other exception, `3` when a
//! `double` kernel is submitted to a device without `aspect::fp64`. `n` counts elements
//! ([`Backend::effective_count_width`] is the default `1`). This ABI is Bonefish's own: the
//! `GeneratedKernel` type carries only a name and source, so nothing in the contract describes
//! the extra queue argument or the status return yet.
//!
//! # Floating-point semantics
//!
//! Intel's compilers default to a fast floating-point model. The neutral IR requires NaN
//! propagation through `Max`/`Min` and spells it as a longhand ternary; the end-to-end tests
//! compile with the default flags *and* run a NaN case, so a compiler that folded that ternary
//! away would fail them rather than silently change the answer.

pub mod target;

use unpopped::backend::{
    Backend, Decline, DeclinedOp, DtypeSupport, GeneratedKernel, LowerError, Lowering, Spelling,
    const_lit, lower_dag,
};
use unpopped::cfamily::{
    SpellError, binary_f32, binary_f64, dtype_tag, half_helpers, out_ctype_of, param_args,
    param_ctype, promote_load_f32, scalar_ctype, select_f32, select_f64, store_expr_of, unary_f32,
    unary_f64,
};
use unpopped::ir::{BinaryOp, DagNode, ExprDag, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, KernelFn, ParamKind, Stmt};
use unpopped::plan::{KernelPlan, Schedule};
use unpopped_vocab::{ElementKind, TargetId};

/// The SYCL/DPC++ backend. Lowers a [`KernelPlan`] to SYCL C++ source.
#[derive(Copy, Clone, Debug, Default)]
pub struct Sycl;

/// Statements declined by name: no SYCL lowering exists for them.
const DECLINED_STMTS: &[&str] = &[
    "MbarInit",
    "MbarArrive",
    "MbarCompleteTx",
    "MbarWait",
    "CopyBulk",
    "Tcgen05Commit",
    "WgmmaWait",
    "WgmmaCommit",
    "Tcgen05Ld",
    "ProxyFence",
    "Wgmma",
    "Tcgen05Mma",
    "Tcgen05Alloc",
    "Tcgen05Dealloc",
    "Tcgen05RelinquishPermit",
    "CopyUnpack",
    "AsyncWait",
    "CopyAsync",
    "AsyncCommit",
    "Collective",
    "CollectiveTuple",
    // Unpopped 0.62.0 opaque-tile statements: not declined by name.
    "TileLoad",
    "TileMma",
    "TileFill",
    "TileStore",
    "TileConvert",
    "TileAxpby",
    "TileShape",
    // Unpopped 0.79.0: the wgmma fence, NVIDIA like the rest of the family.
    "WgmmaFence",
    // Unpopped 0.67.0: CUDA dynamic parallelism. Only a CUDA target may spell it.
    "LaunchGrid",
];

/// The first wide-integer dtype a kernel declares as its compute type, a parameter, a local or an allocation.
fn find_wide_dtype(kernel: &KernelFn) -> Option<ElementKind> {
    let params = kernel.params.iter().filter_map(|p| match &p.kind {
        ParamKind::Buffer { elem, .. } => Some(*elem),
        ParamKind::Scalar { ty, .. } => Some(*ty),
        _ => None,
    });
    std::iter::once(kernel.compute)
        .chain(params)
        .chain(kernel.locals.iter().map(|l| l.elem))
        .chain(kernel.allocs.iter().map(|a| a.elem))
        .find(|d| {
            matches!(
                d,
                ElementKind::I128 | ElementKind::U128 | ElementKind::I256 | ElementKind::U256
            )
        })
}

/// The first declined statement in `block`, searching `If`, `For` and `While` bodies to any depth.
fn find_declined(block: &Block) -> Option<&'static str> {
    for st in &block.0 {
        let found = match st {
            Stmt::If { then, els, .. } => find_declined(then).or_else(|| find_declined(els)),
            Stmt::For { body, .. } | Stmt::While { body, .. } => find_declined(body),
            _ => None,
        };
        if found.is_some() {
            return found;
        }
        let dbg = format!("{st:?}");
        let name = dbg
            .split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap_or("");
        if let Some(n) = DECLINED_STMTS.iter().find(|n| **n == name) {
            return Some(n);
        }
    }
    None
}

impl Backend for Sycl {
    fn name(&self) -> &str {
        "sycl"
    }

    fn provider(&self) -> &str {
        "bonefish"
    }

    fn lower_kernel(&self, kernel: &KernelFn) -> Result<GeneratedKernel, LowerError> {
        // No kernel-layer path: every kernel is refused. A statement of a family that has no Intel
        // counterpart here is named in the reason at any depth (NVIDIA mbarrier / bulk-copy / wgmma /
        // tcgen05; see unpopped's `Stmt::MbarInit`).
        // A wide integer (unpopped 0.61.3+ computes I128/U128/I256/U256) is refused by dtype name;
        // lowering it is held (carry-flag emit-lowering hold).
        if let Some(dt) = find_wide_dtype(kernel) {
            return Err(LowerError::UnsupportedKernel {
                detail: format!(
                    "backend `sycl` declines dtype `{dt:?}` by name (no SYCL lowering of wide integers; kernel `{}`)",
                    kernel.name
                ),
            });
        }
        // Unpopped 0.67.0 bounded recursion: declined by name.
        if kernel.max_depth.is_some() {
            return Err(LowerError::UnsupportedKernel {
                detail: format!(
                    "backend `sycl` declines `max_depth` by name (no SYCL lowering of bounded recursion; kernel `{}`)",
                    kernel.name
                ),
            });
        }
        if let Some(name) = find_declined(&kernel.body) {
            return Err(LowerError::UnsupportedKernel {
                detail: format!(
                    "backend `sycl` declines `Stmt::{name}` by name (no SYCL lowering; kernel `{}`)",
                    kernel.name
                ),
            });
        }
        Err(LowerError::UnsupportedKernel {
            detail: format!(
                "backend `sycl` does not lower kernel-layer kernels (kernel `{}`)",
                kernel.name
            ),
        })
    }

    fn supports_dtype(&self, dtype: ElementKind, _target: TargetId) -> DtypeSupport {
        // The answer is by dtype alone: `unpopped-vocab` 0.40.0 has no SYCL target namespace,
        // so there is nothing to condition on. `f64` is spelled correctly, but a device may lack
        // fp64; the generated host function reports that at run time (status 3) instead of
        // crashing. Exhaustive on purpose (`ElementKind` is not `#[non_exhaustive]`): a new
        // dtype is a build error here, and someone has to say whether this emitter computes it.
        match dtype {
            ElementKind::F32
            | ElementKind::F64
            | ElementKind::I32
            | ElementKind::I64
            | ElementKind::I8
            | ElementKind::U8
            | ElementKind::I16
            | ElementKind::U16
            | ElementKind::F16
            | ElementKind::Bf16 => DtypeSupport::Supported,
            ElementKind::F32Strict
            | ElementKind::U32
            | ElementKind::U64
            | ElementKind::Bool
            | ElementKind::Fp8E4M3FN
            | ElementKind::Fp8E5M2
            | ElementKind::I4
            | ElementKind::U4
            | ElementKind::B1
            | ElementKind::Complex64
            | ElementKind::Complex128
            | ElementKind::F8E8M0
            | ElementKind::F8E6M2
            | ElementKind::Fp8E4M3FNUZ
            | ElementKind::Fp8E5M2FNUZ
            | ElementKind::F4E2M1
            | ElementKind::F6E2M3
            | ElementKind::F6E3M2
            // Unpopped 0.60.0 (E1a): declined by name. The verified reason is this emitter's own:
            // v1 computes f32 and f64 only (see `lower`), so every other dtype is Unsupported.
            // UNVERIFIED: not re-read at this ref - any claim that SYCL itself lacks 128/256-bit
            // integers, binary128, f8e3m4 or f8ue4m3 is from memory, not checked against the SYCL
            // 2020 spec or Intel DPC++ docs, and nothing here depends on it.
            | ElementKind::F128
            | ElementKind::I128
            | ElementKind::U128
            | ElementKind::I256
            | ElementKind::U256
            | ElementKind::F8E3M4
            | ElementKind::F8UE4M3
            // Unpopped 0.143.x: declined by name, same reason (v1 computes f32/f64/i32/i64 only).
            | ElementKind::Fp8E4M3B15
            | ElementKind::F8UE5M3
            | ElementKind::I2
            | ElementKind::U2
            | ElementKind::S1Z4M11 => DtypeSupport::Unsupported,
        }
    }

    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        if !self
            .supports_dtype(plan.dtype, plan.key.target)
            .is_supported()
        {
            return Err(LowerError::UnsupportedDtype {
                dtype: plan.dtype,
                detail: "sycl backend v1: f32, f64, f16, bf16 and the i8/u8/i16/u16/i32/i64 integers only (see `Sycl::supports_dtype`)"
                    .to_string(),
            });
        }
        if plan.out_dtype != plan.dtype {
            return Err(LowerError::UnsupportedPlanShape {
                detail: format!(
                    "sycl backend v1: output dtype must equal the compute dtype; op '{}' has \
                     {:?} -> {:?}",
                    plan.op_name, plan.dtype, plan.out_dtype
                ),
            });
        }
        if plan.n_outputs != 1 {
            return Err(LowerError::UnsupportedPlanShape {
                detail: format!(
                    "sycl backend v1: single-output only; op '{}' has {} outputs",
                    plan.op_name, plan.n_outputs
                ),
            });
        }
        match plan.schedule {
            Schedule::Scalar | Schedule::Vectorized { .. } => {}
            other => {
                return Err(LowerError::UnsupportedSchedule {
                    detail: format!(
                        "sycl backend v1: the scalar and vectorized contiguous Elementwise schedules ONLY, got \
                         {other:?}"
                    ),
                });
            }
        }
        refuse_unsupported_nodes(plan.body, plan.dtype)?;
        emit_scalar(plan)
    }
}

/// Refuse any body node whose lowering seam this backend has not been given, up front and as a
/// typed error: the builder's defaults for those seams panic, and a lowering must never unwind.
fn refuse_unsupported_nodes(body: &ScalarExpr, dtype: ElementKind) -> Result<(), LowerError> {
    let int = is_int(dtype);
    let dag = ExprDag::from_expr(body);
    for id in 0..dag.len() as u32 {
        let node = dag.node(id);
        let ok = matches!(
            node,
            DagNode::Input(_)
                | DagNode::Const(_)
                | DagNode::Param(_)
                | DagNode::Add(..)
                | DagNode::Sub(..)
                | DagNode::Mul(..)
                | DagNode::Div(..)
                | DagNode::Unary(..)
                | DagNode::Binary(..)
                | DagNode::Select(..)
                | DagNode::Fma(..)
        );
        // An integer kernel has no constant (a `Const` is a double literal), no division (C `/` by zero is
        // UB and the oracle has no integer divide), no select, fma, unary or launch param: refused here as
        // typed errors, because the upstream spellers panic on them.
        let ok = ok
            && (!int
                || matches!(
                    node,
                    DagNode::Input(_)
                        | DagNode::Add(..)
                        | DagNode::Sub(..)
                        | DagNode::Mul(..)
                        | DagNode::Binary(..)
                ));
        if !ok {
            return Err(LowerError::UnsupportedOp {
                detail: format!("sycl backend v1 has no lowering for body node {node:?}"),
            });
        }
    }
    Ok(())
}

fn emit_scalar(plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
    let ctype = scalar_ctype(plan.dtype).expect("supports_dtype gate guarantees a scalar ctype");
    let octype = out_ctype_of(plan, 0, ctype);
    // Integers compute in the UNSIGNED type: `+ - *` then wrap as the oracle does instead of hitting C++
    // signed-overflow UB. The store casts back (modulo on DPC++; implementation-defined before C++20).
    // The halves are stored as 16 bits and computed as `float` through unpopped's emitted codec.
    let narrow = matches!(plan.dtype, ElementKind::F16 | ElementKind::Bf16);
    let compute_ctype = if is_int(plan.dtype) {
        unsigned_ctype(plan.dtype)
    } else if narrow {
        "float"
    } else {
        ctype
    };
    let name = format!("bonefish_sycl_{}_{}", plan.op_name, dtype_tag(plan.dtype));
    let dtype = plan.dtype;
    // Operators and math are spelled at the compute dtype.
    let mdt = if narrow { ElementKind::F32 } else { dtype };

    let acc = |idx: u8| {
        Ok(Spelling::Spelled(if is_int(dtype) {
            format!("static_cast<{compute_ctype}>(in{idx}[i])")
        } else if narrow {
            promote_load_f32(dtype, &format!("in{idx}[i]"))
        } else {
            format!("in{idx}[i]")
        }))
    };
    let un = |op, x: String| sycl_unary(op, x, mdt);
    let bin = |op, a: String, b: String| sycl_binary(op, a, b, mdt);
    let sel = |c, a, b| sycl_select(c, a, b, mdt);
    let fm = |a, b, c| sycl_fma(a, b, c, mdt);
    // Constants stay `const_lit`'s double literals, as in `unpopped-cpu-c`: an f32 expression with
    // a constant evaluates in double and rounds once at the store, which is what the f64 oracle
    // does. Measured: spelling it as an f32 literal (`0.1f`) differs from the oracle by 1 ulp
    // (`f32_constant_matches_the_oracle`), so it was tried and reverted.
    let cst = |v| Ok(Spelling::Spelled(const_lit(v)));
    let lowering = Lowering::builder(&acc, &un, &bin)
        .select(&sel)
        .fma(&fm)
        .compute_dtype(mdt)
        .constant(&cst)
        .build();
    let dag = ExprDag::from_expr(plan.body);
    let (prelude, root) = lower_dag(&dag, compute_ctype, &lowering)?;
    let store = store_expr_of(plan, 0, root);
    let store = if is_int(dtype) {
        format!("static_cast<{octype}>({store})")
    } else {
        store
    };

    let mut s = String::new();
    s.push_str("// Generated by bonefish (sycl backend) — do not edit.\n");
    s.push_str(&format!(
        "// op: {} | cell: {}\n",
        plan.op_name,
        plan.key.to_token()
    ));
    s.push_str("#include <sycl/sycl.hpp>\n#include <cmath>\n\n");
    if let Some(h) = half_helpers(dtype) {
        s.push_str(h);
        s.push('\n');
    }
    s.push_str("#if defined(_WIN32)\n#define BONEFISH_EXPORT __declspec(dllexport)\n#else\n");
    s.push_str("#define BONEFISH_EXPORT __attribute__((visibility(\"default\")))\n#endif\n\n");
    s.push_str(
        "// Returns 0 ok, 1 SYCL exception, 2 other exception, 3 device lacks fp64.\n\
         // `queue` is a sycl::queue*; every pointer must be USM reachable from it.\n",
    );
    s.push_str(&format!(
        "extern \"C\" BONEFISH_EXPORT int {name}(void* queue,\n"
    ));
    for i in 0..plan.n_inputs {
        s.push_str(&format!("    const {ctype}* in{i},\n"));
    }
    s.push_str(&format!("    {octype}* out,\n"));
    s.push_str(&format!(
        "    long long n{}) {{\n",
        param_args(plan.body, param_ctype(plan))
    ));
    s.push_str("  try {\n");
    s.push_str("    sycl::queue& q = *static_cast<sycl::queue*>(queue);\n");
    if plan.dtype == ElementKind::F64 {
        s.push_str("    if (!q.get_device().has(sycl::aspect::fp64)) return 3;\n");
    }
    s.push_str("    if (n <= 0) return 0;\n");
    s.push_str(
        "    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {\n",
    );
    s.push_str("      const long long i = static_cast<long long>(id[0]);\n");
    for decl in &prelude {
        s.push_str(&format!("      {decl}\n"));
    }
    s.push_str(&format!("      out[i] = {store};\n"));
    s.push_str("    }).wait();\n    return 0;\n");
    s.push_str("  } catch (const sycl::exception&) { return 1; } catch (...) { return 2; }\n}\n");
    Ok(GeneratedKernel::new(name, s))
}

fn declined_unary(op: UnaryOp, dtype: ElementKind) -> Result<Spelling, LowerError> {
    Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
        op: DeclinedOp::Unary(op),
        dtype,
        why: "no lowering at this dtype in the sycl backend v1".to_string(),
    }))
}

/// The libm functions the neutral C spellers emit (`expf`, `fabs`, ...), each of which has a
/// same-named overload in the `sycl::` namespace.
const MATH: &[&str] = &[
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "ceil",
    "copysign",
    "cos",
    "cosh",
    "erf",
    "erfc",
    "exp",
    "exp2",
    "expm1",
    "fabs",
    "floor",
    "fma",
    "fmax",
    "fmin",
    "fmod",
    "lgamma",
    "log",
    "log1p",
    "log10",
    "log2",
    "nextafter",
    "pow",
    "rint",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "trunc",
];

/// The decode functions that `unpopped::cfamily::half_helpers` emits into the kernel source, so a
/// spelling may call them as they are.
const CODEC: &[&str] = &["unpopped_f16_load", "unpopped_bf16_load"];

/// Rewrite every libm call in a neutral C spelling to its `sycl::` overload, or return the name
/// of a call that has no SYCL spelling here.
///
/// Why not leave `expf` alone: measured with icpx 2026.1 on the CPU device, the default
/// (fast) floating-point model compiles `expf(3.0f)` to 20.08906 where the correct value is
/// 20.08554, a relative error of 1.8e-4; `sycl::exp` is accurate under the same flags, and
/// `-ffp-model=precise` fixes `expf` but cannot travel with generated source. Refuse rather than
/// approximate: a call this table does not know is returned as `Err`, never emitted.
fn sycl_math(spelled: &str) -> Result<String, String> {
    let bytes = spelled.as_bytes();
    let mut out = String::with_capacity(spelled.len() + 16);
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if !(c.is_ascii_alphabetic() || c == '_') {
            out.push(c);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let ident = &spelled[start..i];
        let qualified = start >= 2 && &spelled[start - 2..start] == "::";
        let is_call = bytes.get(i) == Some(&b'(');
        if !is_call || qualified {
            out.push_str(ident);
            continue;
        }
        if CODEC.contains(&ident) {
            out.push_str(ident);
            continue;
        }
        let stem = if MATH.contains(&ident) {
            Some(ident)
        } else {
            ident.strip_suffix('f').filter(|s| MATH.contains(s))
        };
        match stem {
            Some(s) => {
                out.push_str("sycl::");
                out.push_str(s);
            }
            None => return Err(ident.to_string()),
        }
    }
    Ok(out)
}

/// A neutral spelling, rewritten for SYCL, or the typed decline naming the call it cannot spell.
fn spelled(s: String, op: DeclinedOp, dtype: ElementKind) -> Result<Spelling, LowerError> {
    match sycl_math(&s) {
        Ok(s) => Ok(Spelling::Spelled(s)),
        Err(call) => Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op,
            dtype,
            why: format!(
                "the neutral spelling calls `{call}`, which has no SYCL spelling in the sycl backend v1"
            ),
        })),
    }
}

/// Unpopped 0.65.0: the neutral float spellers return `Result<String, SpellError>` (they used to panic on
/// `Popc`/`Clz`/`Brev`). A refusal becomes the typed decline naming the op; `SpellError` is `non_exhaustive`,
/// so the wildcard arm declines any future refusal by its message instead of failing to compile.
fn spelled_or_declined(
    r: Result<String, SpellError>,
    op: UnaryOp,
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    match r {
        Ok(s) => spelled(s, DeclinedOp::Unary(op), dtype),
        Err(SpellError::IntegerBitOp(bit)) => {
            Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Unary(bit),
                dtype,
                why: format!(
                    "{bit:?} is an integer bit operation; the sycl backend computes f32 and f64 only"
                ),
            }))
        }
        Err(e) => Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Unary(op),
            dtype,
            why: e.to_string(),
        })),
    }
}

/// Unpopped 0.66.0: `binary_f32`/`binary_f64` return `Result<String, SpellError>` too (an integer-only
/// operation or a CUDA-only libm member has no portable C spelling). A refusal is the typed decline naming
/// the op; `SpellError` is `non_exhaustive`, so the wildcard arm covers future refusals.
fn spelled_binary(
    r: Result<String, SpellError>,
    op: BinaryOp,
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    match r {
        Ok(s) => spelled(s, DeclinedOp::Binary(op), dtype),
        Err(e) => Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Binary(op),
            dtype,
            why: e.to_string(),
        })),
    }
}

fn sycl_unary(op: UnaryOp, x: String, dtype: ElementKind) -> Result<Spelling, LowerError> {
    // Unpopped 0.61.0: `Popc`, `Clz` and `Brev` are integer bit operations; this emitter computes `f32` and
    // `f64` only and has no integer path, so they are declined by name at every dtype. Without this arm
    // the neutral float spellers panic on them (unpopped 0.61.0 `cfamily.rs`). SYCL facts: none cited.
    if op.is_bit_op() {
        return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Unary(op),
            dtype,
            why: format!(
                "{op:?} is an integer bit operation; the sycl backend computes f32 and f64 only"
            ),
        }));
    }
    match dtype {
        ElementKind::F32 => spelled_or_declined(unary_f32(op, x), op, dtype),
        ElementKind::F64 => spelled_or_declined(unary_f64(op, x), op, dtype),
        _ => declined_unary(op, dtype),
    }
}

fn is_int(dtype: ElementKind) -> bool {
    matches!(
        dtype,
        ElementKind::I32
            | ElementKind::I64
            | ElementKind::I8
            | ElementKind::U8
            | ElementKind::I16
            | ElementKind::U16
    )
}

fn unsigned_ctype(dtype: ElementKind) -> &'static str {
    match dtype {
        ElementKind::I64 => "unsigned long long",
        _ => "unsigned int",
    }
}

/// Integer binary ops over operands already in the UNSIGNED type. Spelled to match the oracle
/// (`oracle::binary_op_int`): a shift count is taken modulo the width (`& 31` / `& 63`), so no count is
/// ever out of range (C++ UB); `Shr` is arithmetic for the signed dtype, which DPC++ gives for a signed
/// right shift (implementation-defined before C++20). Any other op is declined by name.
fn sycl_binary_int(op: BinaryOp, a: String, b: String, dtype: ElementKind) -> Spelling {
    // (the dtype's own C type, signed?, shift-count mask). The 8 and 16 bit dtypes compute in 32 bits like the
    // oracle, so a shift count is taken modulo 32 as the oracle does, and they use `unsigned int`
    // like i32 and rely on the store cast: `+ - * & | ^` and `<<` agree modulo 2^bits, so one reduction at
    // the store equals the oracle's reduction at every step. `>>` is not a ring operation, so its operand is
    // first cast to the dtype's own type (a canonical value), then shifted as signed or unsigned.
    let (own, signed, mask) = match dtype {
        ElementKind::I64 => ("long long", true, 63),
        ElementKind::I8 => ("signed char", true, 31),
        ElementKind::U8 => ("unsigned char", false, 31),
        ElementKind::I16 => ("short", true, 31),
        ElementKind::U16 => ("unsigned short", false, 31),
        _ => ("int", true, 31),
    };
    let u = unsigned_ctype(dtype);
    Spelling::Spelled(match op {
        BinaryOp::BitAnd => format!("({a} & {b})"),
        BinaryOp::BitOr => format!("({a} | {b})"),
        BinaryOp::BitXor => format!("({a} ^ {b})"),
        BinaryOp::Shl => format!("({a} << ({b} & {mask}))"),
        BinaryOp::Shr if signed => {
            let wide = if dtype == ElementKind::I64 {
                "long long"
            } else {
                "int"
            };
            format!(
                "static_cast<{u}>(static_cast<{wide}>(static_cast<{own}>({a})) >> ({b} & {mask}))"
            )
        }
        BinaryOp::Shr => format!("static_cast<{u}>(static_cast<{own}>({a}) >> ({b} & {mask}))"),
        _ => {
            return Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Binary(op),
                dtype,
                why: format!("{op:?} has no integer lowering in the sycl backend v1"),
            });
        }
    })
}

fn sycl_binary(
    op: BinaryOp,
    a: String,
    b: String,
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    match dtype {
        d if is_int(d) => Ok(sycl_binary_int(op, a, b, dtype)),
        ElementKind::F32 => spelled_binary(binary_f32(op, a, b), op, dtype),
        ElementKind::F64 => spelled_binary(binary_f64(op, a, b), op, dtype),
        _ => Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Binary(op),
            dtype,
            why: "no lowering at this dtype in the sycl backend v1".to_string(),
        })),
    }
}

fn sycl_select(
    c: String,
    a: String,
    b: String,
    dtype: ElementKind,
) -> Result<Spelling, LowerError> {
    match dtype {
        ElementKind::F32 => spelled(select_f32(c, a, b), DeclinedOp::Select, dtype),
        ElementKind::F64 => spelled(select_f64(c, a, b), DeclinedOp::Select, dtype),
        _ => Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Select,
            dtype,
            why: "no lowering at this dtype in the sycl backend v1".to_string(),
        })),
    }
}

fn sycl_fma(a: String, b: String, c: String, dtype: ElementKind) -> Result<Spelling, LowerError> {
    match dtype {
        ElementKind::F32 | ElementKind::F64 => {
            spelled(format!("fma({a}, {b}, {c})"), DeclinedOp::Fma, dtype)
        }
        _ => Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Fma,
            dtype,
            why: "Fma is f32/f64 only in the sycl backend v1".to_string(),
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libm_calls_become_sycl_overloads() {
        assert_eq!(sycl_math("expf(in0[i])").unwrap(), "sycl::exp(in0[i])");
        assert_eq!(
            sycl_math("fabs(sqrtf(x))").unwrap(),
            "sycl::fabs(sycl::sqrt(x))"
        );
        assert_eq!(sycl_math("(a + b) * in1[i]").unwrap(), "(a + b) * in1[i]");
    }

    #[test]
    fn bit_ops_are_declined_by_name_at_every_dtype() {
        // Positive control: a float op at f32 spells.
        assert!(matches!(
            sycl_unary(UnaryOp::Exp, "x".to_string(), ElementKind::F32),
            Ok(Spelling::Spelled(_))
        ));
        for op in [UnaryOp::Popc, UnaryOp::Clz, UnaryOp::Brev] {
            for dt in [
                ElementKind::F32,
                ElementKind::F64,
                ElementKind::I32,
                ElementKind::U32,
            ] {
                match sycl_unary(op, "x".to_string(), dt) {
                    Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                        op: d, dtype, ..
                    })) => {
                        assert_eq!(d, DeclinedOp::Unary(op));
                        assert_eq!(dtype, dt);
                    }
                    other => panic!("{op:?} at {dt:?} must decline, got {other:?}"),
                }
            }
        }
    }

    #[test]
    fn an_integer_bit_op_reaching_a_float_speller_declines_instead_of_panicking() {
        // Unpopped 0.65.0: the neutral speller returns Err(IntegerBitOp) (it used to panic). Pin the mapping
        // directly, bypassing the `is_bit_op` guard in `sycl_unary`. Positive control: Ok maps to Spelled.
        assert!(matches!(
            spelled_or_declined(
                unary_f32(UnaryOp::Exp, "x".to_string()),
                UnaryOp::Exp,
                ElementKind::F32
            ),
            Ok(Spelling::Spelled(_))
        ));
        for op in [UnaryOp::Popc, UnaryOp::Clz, UnaryOp::Brev] {
            for (r, dt) in [
                (unary_f32(op, "x".to_string()), ElementKind::F32),
                (unary_f64(op, "x".to_string()), ElementKind::F64),
            ] {
                assert_eq!(r, Err(SpellError::IntegerBitOp(op)));
                match spelled_or_declined(r, op, dt) {
                    Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                        op: d,
                        dtype,
                        why,
                    })) => {
                        assert_eq!(d, DeclinedOp::Unary(op));
                        assert_eq!(dtype, dt);
                        assert!(why.contains(&format!("{op:?}")), "{why}");
                    }
                    other => panic!("{op:?} must decline, got {other:?}"),
                }
            }
        }
    }

    /// Unpopped 0.66.0 added 22 libm members (15 `UnaryOp`, 7 `BinaryOp`). None may panic or fail to compile
    /// here: each is either spelled or declined BY NAME with the typed decline. The 16 with no portable C99
    /// spelling (unpopped CHANGELOG 0.66.0) must be declined. Positive control: `Exp` / `Atan2` spell.
    #[test]
    fn the_unpopped_0_66_libm_members_decline_by_name_never_panic() {
        use BinaryOp as B;
        use UnaryOp as U;
        assert!(matches!(
            sycl_unary(U::Exp, "x".to_string(), ElementKind::F32),
            Ok(Spelling::Spelled(_))
        ));
        assert!(matches!(
            sycl_binary(B::Atan2, "a".into(), "b".into(), ElementKind::F32),
            Ok(Spelling::Spelled(_))
        ));
        let unary_c99 = [U::RoundAway, U::Tgamma];
        let unary_cuda_only = [
            U::Erfinv,
            U::Erfcinv,
            U::Erfcx,
            U::Normcdf,
            U::Normcdfinv,
            U::Sinpi,
            U::Cospi,
            U::J0,
            U::J1,
            U::Y0,
            U::Y1,
            U::CylBesselI0,
            U::CylBesselI1,
        ];
        let binary_c99 = [B::Hypot, B::Ldexp, B::RemIeee, B::Fdim];
        let binary_cuda_only = [B::Rhypot, B::Jn, B::Yn];
        assert_eq!(
            unary_c99.len() + unary_cuda_only.len() + binary_c99.len() + binary_cuda_only.len(),
            22
        );
        for dt in [ElementKind::F32, ElementKind::F64] {
            for op in unary_c99.into_iter().chain(unary_cuda_only) {
                match sycl_unary(op, "x".to_string(), dt) {
                    Ok(Spelling::Spelled(_)) => assert!(unary_c99.contains(&op), "{op:?}"),
                    Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp { op: d, .. })) => {
                        assert_eq!(d, DeclinedOp::Unary(op))
                    }
                    other => panic!("{op:?} at {dt:?}: {other:?}"),
                }
            }
            for op in binary_c99.into_iter().chain(binary_cuda_only) {
                match sycl_binary(op, "a".into(), "b".into(), dt) {
                    Ok(Spelling::Spelled(_)) => assert!(binary_c99.contains(&op), "{op:?}"),
                    Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp { op: d, .. })) => {
                        assert_eq!(d, DeclinedOp::Binary(op))
                    }
                    other => panic!("{op:?} at {dt:?}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn rewriting_is_idempotent() {
        let once = sycl_math("powf(expf(a), log2f(b))").unwrap();
        assert_eq!(once, "sycl::pow(sycl::exp(a), sycl::log2(b))");
        assert_eq!(sycl_math(&once).unwrap(), once);
    }

    #[test]
    fn a_call_with_no_sycl_spelling_is_refused_by_name() {
        // Positive control: the neighbouring known call in the same string is fine on its own.
        assert!(sycl_math("expf(x)").is_ok());
        assert_eq!(sycl_math("expf(heaviside(x))").unwrap_err(), "heaviside");
        // An f-suffixed name that is not libm must not be mistaken for one.
        assert_eq!(sycl_math("stuff(x)").unwrap_err(), "stuff");
    }

    #[test]
    fn identifiers_that_are_not_calls_are_left_alone() {
        assert_eq!(sycl_math("exp + in0[i] * p0").unwrap(), "exp + in0[i] * p0");
    }
}
