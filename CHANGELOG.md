# Changelog

## 0.7.14 - 2026-12-29 (allocated by pm-assist; additive, not breaking)

- `bonefish-sys` shim gains group and strided batched routines (gemm, trsm, axpy, copy, gemv, dgmm) with FFI, stub entries and tests; GPU unverified, nothing added to the safe API.

## 0.7.13 - 2026-12-28 (allocated by pm-assist; additive, not breaking)

- `bonefish-sys` gains a strided batched complex `gemm` in the oneMKL shim, with its FFI and stub entries and tests; 2-D parser form tests.

## 0.7.12 - 2026-12-27 (allocated by pm-assist; additive, not breaking)

- Emitter: f16/bf16 add, mul, axpy and exp as source text; 2-D linear-index parser forms; unpopped pins =0.166.9.

## 0.7.11 - 2026-12-25 (allocated by pm-assist; additive, not breaking)

- `bonefish-sys` gains a strided batched `trsm` (single and double precision) in the oneMKL shim, with its FFI and stub entries and tests. Checked on CPU and OpenCL only; GPU is unverified.

## 0.7.10 - 2026-12-24 (allocated by pm-assist; tests and docs only, not breaking)

- Rank 2-4 contiguous-cell test against the oracle; ROADMAP statuses.

## 0.7.9 - 2026-12-23 (allocated by pm-assist; wording and tests only, not breaking)

- Reworded capability text in `bonefish-sycl-emit` and updated its end-to-end test.

## 0.7.8 - 2026-12-21 (allocated by pm-assist; additive, not breaking)

- Small-integer and vectorised lowering, nd_item idioms and the SYCL parser/emitter tests from the lane's PR (see ROADMAP R4).

## 0.7.7 - 2026-12-20 (allocated by pm-assist; additive, not breaking)

- The SYCL parser recognises 20 more `sycl::` unary math names and `hypot`, `nextafter`, `fdim`; bare libm names are still refused. Tests only exercise the parser.

## [0.7.6] — 2026-12-19 (allocated by pm-assist; additive, not breaking)

- R2: shim `tbmv`, `tbsv`, `tpmv`, `tpsv` and `spr`; R7 second sweep harness and results; lock refresh (no direct dependency change).

## [0.7.5] — 2026-12-18 (allocated by pm-assist; additive, not breaking)

- R2: shim `sbmv` (symmetric band matrix-vector) and `spmv` (packed symmetric matrix-vector), single and double precision, blocking and async, with tests. CPU and OpenCL only.

## [0.7.4] — 2026-12-17 (docs; not breaking)

- Docs: README and ROADMAP R13 wording simplified; the declined-by-name list and its tests are unchanged.

## 0.7.3 (allocated by pm-assist 2026-12-17; dependency bump, not breaking)

- Dependencies: `unpopped` and `unpopped-vocab` 0.79.0 to 0.143.12 (exact pins). The emitter declines the new dtypes and the `TileConvert`, `TileAxpby` and `TileShape` operations by name.

## 0.7.2 (2026-12-17 (allocated by pm-assist; CI only))

- CI: the `deny` job's cargo-deny action is repinned to the composite action's fixed defaults (`--all-features`, the Docker action's argument order).

## 0.7.1 (allocated by pm-assist 2026-12-17; CI only)

- CI: the `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (no Docker Hub pull).

## 0.7.0 (allocated by pm-assist 2026-12-08; BREAKING: unpopped =0.79.0 take; the public API exposes unpopped types)

- Take of unpopped =0.79.0 over =0.66.0. `bonefish-sycl-emit` declines `Stmt::LaunchGrid` and `Stmt::WgmmaFence` by name at any depth, and a `KernelFn` with `max_depth` by that name (unpopped 0.67.0: only a CUDA target spells a device launch; CireSnave board 539). Nothing new is lowered. `bonefish-sycl-parse` needed no change; `unpopped-convert` 0.71.0 raises its minimum Rust to 1.90. Checks: stub build (`BONEFISH_NO_SYCL=1`) workspace tests, fmt, clippy -D warnings. SYCL-device tests NOT run.

## 0.6.1 (allocated by pm-assist 2026-11-29; additive: new dtypes lower where they were declined)

- R4a slice: `bonefish-sycl-emit` lowers I32 and I64 contiguous elementwise kernels (scalar schedule): Add, Sub, Mul, BitAnd, BitOr, BitXor, Shl, Shr. Computed in the UNSIGNED type and cast back at the store, so `+ - *` wrap as the oracle does instead of hitting C++ signed-overflow UB (the cast back is modulo on DPC++, implementation-defined before C++20; SYCL 2020 builds on C++17). A shift count is masked to the width (`& 31` / `& 63`), which is what `unpopped::oracle` does (count read as unsigned, modulo the promoted width); `Shr` is arithmetic via a signed cast. Div, Const, Select, Fma, Unary, Params and min/max/compare at integer dtypes are refused as typed errors (upstream's integer spellers panic on them). U32/U64/I8/I16 and the rest stay declined: upstream keys no compute plan on U32 (`unpopped` cfamily.rs:85-89). Tests: `tests/int_elementwise.rs` (source and declines, red first), `tests/int_device.rs` (icpx, SYCL CPU device, oracle compare on wrap and shift edges, both dtypes). Checks: fmt, clippy -D warnings. GPU runs UNVERIFIED; also includes the R3d ROADMAP status-cell correction.

## 0.6.0 (allocated by pm-assist 2026-11-28; BREAKING: unpopped =0.66.0 take; the public API exposes unpopped types and 0.66.0 changes the binary float spellers to return `Result`, adds `Stmt::ScheduleHint` and 22 libm members; written by pm-assist from the diff)

- Take of unpopped =0.66.0 (0.66.0 BREAKING: `cfamily::binary_f32`/`binary_f64` return `Result<String, SpellError>`; new `Stmt::ScheduleHint`; 22 CUDA libm members of `UnaryOp`/`BinaryOp`). `bonefish-sycl-emit`: `spelled_binary` (2 sites) maps a `SpellError` to the typed decline; `Stmt::ScheduleHint` is IGNORED (emits nothing) with a byte-equal test (nothing lowers the hint); a table test covers the 22 libm members. The lane's checks: `NO_SYCL` build, emit and parse tests, fmt and clippy green; SYCL device tests NOT run. Bonefish is a 0.0.0 placeholder on crates.io: a repo version only.

## 0.5.0 (allocated by pm-assist 2026-11-28; BREAKING: unpopped 0.65.1 take; the public API exposes unpopped types and 0.65.0 changes the float spellers to return `Result`)

- Take of unpopped =0.65.1 (0.65.0 BREAKING: `cfamily::unary_f32`/`unary_f64` return `Result<String, SpellError>`; they panicked on Popc/Clz/Brev). New `spelled_or_declined` maps `SpellError::IntegerBitOp(op)` to the typed `Decline::UnsupportedDtypeForOp` naming the op, with a wildcard arm for the `non_exhaustive` enum. Test: `an_integer_bit_op_reaching_a_float_speller_declines_instead_of_panicking`. Checks: fmt, clippy -D warnings, stub-build (BONEFISH_NO_SYCL=1) emit and parse tests. SYCL-device tests not rerun locally. The unpopped crate package carries no CHANGELOG.md, so the migration text was taken from the `SpellError` source docs, not a changelog entry.

## 0.4.0 (allocated by pm-assist 2026-11-28; BREAKING: unpopped 0.64.0 take; the public API exposes unpopped types and 0.64.0 adds a variant to the exhaustive `Stmt`; take of unpopped =0.64.0 over =0.63.8)

- Take of unpopped =0.64.0 (BREAKING upstream: `Stmt::Assume`, U50). Bonefish has no exhaustive `match` on `Stmt` (the kernel layer refuses every kernel; declined statements are matched by name), so no code change was needed. Per the cluster ruling 2026-11-28 `Assume` is a pure value fact and is IGNORED, not declined: new test `an_assume_never_changes_the_refusal_of_the_rest_of_the_kernel` pins that the refusal reason is byte-equal with and without an `Assume` (bare and nested), caught by a mutant that adds `Assume` to the decline list. Lowering it to an optimiser hint is a later row. Checks: fmt, clippy -D warnings, stub-build (BONEFISH_NO_SYCL=1) emit and parse tests. SYCL-device tests not rerun locally.

## 0.3.1 (allocated by pm-assist 2026-11-27; take of unpopped =0.63.8 over =0.63.3: additive upstream patches 0.63.4-0.63.8, exact pins moved; not Breaking: the lane called it breaking, the number follows the upstream change kind)

- Take of unpopped =0.63.8 (0.63.4-0.63.8 over the 0.63.3 take). Version bump only: no code change. Checks: fmt, clippy -D warnings, stub-build emit and parse tests. SYCL-device tests not rerun locally.

## 0.3.0 (allocated by pm-assist 2026-11-27; BREAKING: unpopped 0.63.3 take; the public API exposes unpopped types)

- Take of unpopped =0.63.3 (0.63.0-0.63.3; Numerics gains a spelling field). Version bump only: no `Numerics` use in bonefish (grep of all .rs, positive control ElementKind::F32 found). Checks: fmt, clippy -D warnings, stub-build emit and parse tests. SYCL-device tests not rerun locally.

## 0.2.0 (allocated by pm-assist 2026-11-27; BREAKING: unpopped 0.62.0 take: the public API exposes unpopped types, Sycl implements unpopped::backend::Backend and bonefish_sycl_parse::SYCL is an unpopped_convert::Frontend)

- Take of unpopped =0.61.0 (UnaryOp gains Popc, Clz, Brev). The emitter computes f32/f64 only, so it declines all three by name at every dtype (`DeclinedOp::Unary`); the parser maps none of them. Test: `bit_ops_are_declined_by_name_at_every_dtype`. SYCL-device tests not rerun (stub build gate only).
- `lower_kernel` refuses a kernel that declares I128/U128/I256/U256 (compute type, param, local or alloc) BY dtype name instead of the generic kernel-layer refusal; the plan path already refused (unpopped InadmissiblePlan before the backend). Wide-int lowering stays held (carry-flag emit hold). Test: `tests/wide_int_refusal.rs` (red on the generic message first).
- Take of unpopped =0.62.0 (supersedes 0.61.0; Stmt gains TileLoad, TileMma, TileFill, TileStore; MemorySpace gains Tile). The emitter declines the four statements by name (kernel-layer, any depth); no SYCL lowering is built. Tile text: lifted by CireSnave 2026-11-26 (board 519 B) as his risk call; not a clearance; no attorney; the Intel/NVIDIA tile-instruction method and medium claims remain NEEDS MORE as read. The collective decline for SYCL/Intel stands.

## 0.1.0 (allocated by pm-assist 2026-11-27; BREAKING: unpopped 0.60.1 take, seven new dtype rows declined by name)

- One day PR: the support fixes, the take of unpopped ~0.60.1 (the public emitter and parser now decline the seven KISS 0.24.0 dtype rows F128 I128 U128 I256 U256 F8E3M4 F8UE4M3 by name; `dtype_support` tests), and the fixtures test (the old Wgmma/Tcgen05Mma tests did not compile on 0.60.1). SYCL-device tests were not rerun (stub build gate only). The 0.58 and 0.59 pins were skipped.

## 0.0.45 (allocated by pm-assist 2026-11-26)

- Internal: R15 module splits (`level3/complex`, `scope/{event,gemm}`, sys `stub/half`), the CodeRipper 0.48.1 CI pin, ROADMAP R5f row. No API change; not breaking.

## 0.0.44 (allocated by pm-assist 2026-11-25)

- `bonefish` (R5c): `blas::gemm_row_major` (row-major `gemm`, the transposed column-major call with operands and `m`/`n` swapped; bounds-check messages name the operand as `gemm` sees it).
- `bonefish`, `bonefish-sys` (R5c, R3): strided batched half-precision `gemm`, the four oneMKL `gemm_batch` variants: `Scope::{hgemm,hgemm_f32,bgemm,bgemm_f32}_batch_strided` and blocking `blas::` forms; shim `bf_{h,hf32,b,bf32}gemm_batch_strided_async` (alpha/beta cross as f32). Extents of the whole batch, `stride_c` and output aliasing are checked in Rust. Tested on the SYCL CPU (OpenCL) device only: transposed A, stride-0 shared B, padded strides and `ldc`, alpha and beta, f32 accumulation (3000-term dot). GPU UNVERIFIED. oneMKL has no other half/bf16 level 3 (`syrk`, `trsm` and the rest have no half declaration in `usm_decls.hpp`).
- `bonefish-bench` (R5d, new workspace member, `publish = false`): a benchmark CLI for row-major `x[M,K] @ W[K,N]` through the safe API: f32, f64 and the four half/bf16 variants, plain or strided-batched. One JSON object per line carrying its own predicate: shape, dtype, accumulate variant, declared warm-ups and timed runs, median/min/max device time (event profiling; `wall_minus_floor` only if the device cannot report it), the empty-kernel launch floor, GFLOP/s, GB/s for M=1, the device with its driver version, OS, build profile, the exact command line, and verification as max error vs a sampled f64 reference with the tolerance used. `--preset fuel` is Fuel row 127's shapes. `--inject-wrong-shape` shows verification can fail. Tests assert no speed; sabotage margins >10x. SYCL CPU (OpenCL) device only; GPU UNVERIFIED, and power/clock state is recorded by hand (`--power-note`).
- `bonefish-sycl-emit`, `bonefish-sycl-parse`: unpopped, unpopped-vocab, unpopped-convert 0.56.2 -> 0.56.12 (exact pins).

## 0.0.43

- `bonefish-sys` shim (bonefish#40, Windows): the shim creates CRYPT32's default chain engine once (`warm_trust_engine`, a `WinVerifyTrust` on `tbb12.dll`) before the first queue or device enumeration. Cause found by stack dumps: Intel's OpenCL runtime loads `tbb12`, whose DllMain calls `WinVerifyTrust` under the loader lock, while an NVIDIA `nvdiagclt64` thread does the same from another thread; the two deadlocked inside CRYPT32 whenever several threads made their first queue together (`tests/level3.rs` hung, 4 of 4 processes within 35 runs without the change; 0 of 4 x 120 runs with it, same binary layout and loop). Vendor DLL bug worked around here, not fixed. A per-process queue mutex did NOT help (the lock is inside the vendor DLLs); `ONEAPI_DEVICE_SELECTOR` and `OCL_ICD_FILENAMES` did not either. New `tests/queue_concurrent.rs` (8 threads, first queues together, watchdog-guarded). The R17 per-test watchdog is also armed in every root-crate test binary (`BONEFISH_TEST_WATCHDOG_SECS`; process-state dump then abort). Measured on this laptop only (Windows, oneAPI 2026.1, NVIDIA + Intel OpenCL); no Linux or other GPU run.
- `bonefish` (R5c): safe half-precision `gemm` on `Scope`, one method per oneMKL variant so the accumulation is explicit in the name: `hgemm` (`f16`, `f16` out; internal accumulation unstated by oneMKL), `hgemm_f32` (`f16`, `f32` out), `bgemm` (`bf16`, `bf16` out, f32 scalars), `bgemm_f32` (`bf16`, `f32` out). `alpha`/`beta` are `f32`. New dependency `half` 2.7.1 (re-exported as `bonefish::half`); `f16`/`bf16` are now `Element`s. Extents and output aliasing checked in Rust. New `tests/gemm_half.rs`: all four RAN on the CPU/OpenCL device (hand values), a refused variant prints `NOT RUN` and `BONEFISH_REQUIRE_HALF=1` makes it a failure. GPU UNVERIFIED. Blocking forms `blas::{hgemm, hgemm_f32, bgemm, bgemm_f32}` (queue-mismatch checked; tests with `BONEFISH_REQUIRE_HALF=1`). No `gemm_row_major` yet. (0.0.43 is a placeholder; the gate allocates the number.)

## 0.0.42

- `bonefish-sys` shim (R5c, async): half-precision `gemm`, the four oneMKL variants: `bf_hgemm_async` (half,half,half,half; alpha/beta cross as f32), `bf_hgemm_f32_async` (half,half,f32,f32), `bf_bgemm_async` (bf16,bf16,bf16,f32), `bf_bgemm_f32_async` (bf16,bf16,f32,f32); A, B (and a 16-bit C) are raw `u16` words. New `shim/half.cpp`, `tests/gemm_half.rs` (hand values; a device that refuses a variant prints `NOT RUN`, `BONEFISH_REQUIRE_HALF=1` makes it a failure), mkl_lock classifies all four. All four RAN on the CPU/OpenCL device; the all-half variant's internal accumulation precision is unstated by oneMKL; GPU UNVERIFIED. No safe wrapper yet (needs the `half` crate decision, design doc section 4).
- `bonefish` (R3): safe strided batched `gemm` for `f32`/`f64`: blocking `blas::gemm_batch_strided` and non-blocking `Scope::gemm_batch_strided` (sealed `BatchedGemm`). The whole batch extent of each operand is checked in Rust, `stride_c` must cover one `c` matrix (no overlapping outputs), stride 0 on `a`/`b` reuses one matrix, `c` distinct from `a`/`b`. New `tests/gemm_batch.rs` (hand values, stride 0, scope form, error cases). CPU/OpenCL only; GPU UNVERIFIED.

## 0.0.41

- `bonefish-sys` shim (R2, async): strided batched `gemm` (`bf_sgemm_batch_strided_async`, `bf_dgemm_batch_strided_async`; `tests/gemm_batch.rs`, hand values over a batch of 2; mkl_lock classifies both). `bonefish-sys` `tests/shim_fresh.rs`: the loaded shim DLL must be the one this build produced (Windows), seeded stale case fails by name. Safe wrapper: see the entry above.
- `bonefish-sys` shim (R2, async): complex level 3 `c/z` `symm`, `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, `trmm`, `trsm`; `tests/complex_level3.rs` hand-value tests; mkl_lock classifies all sixteen. `bonefish` (R15): `Scope` split into `scope/{dft,level1,level3}.rs`, no API change. `bonefish` (R3): `Level3` now covers `Complex<f32/f64>`; new `Hermitian3` (`hemm`, `herk`, `her2k`, real alpha/beta for `herk`) blocking and on `Scope`; new `tests/complex_level3.rs`. CPU/OpenCL only; GPU UNVERIFIED. Batched, half/bf16 level 3 not done; #40 still unreproduced. (0.0.41 is a placeholder; the gate allocates the number.)

## 0.0.40

- `bonefish-sys` shim (R2, blocking and async, `f32` and `f64`): level 3 `symm`, `syrk`, `syr2k`, `trmm`, `trsm` (side 0 left / 1 right, uplo 0 upper / 1 lower, diag 0 non-unit / 1 unit). New `tests/level3.rs` (8 hand-value tests, the untouched triangle poisoned, trmm/trsm round trip, unit diagonal) and the oneMKL lock classification and counter test cover all twenty entry points. CPU/OpenCL device only; GPU UNVERIFIED. Batched, half/bf16 and complex level 3 not yet in the shim; no safe-API wrapper yet (R3).
- `bonefish` (R3): safe level 3 API for `f32` and `f64`: blocking `level3::{symm, syrk, syr2k, trmm, trsm}` and the same on `Scope`, with `Side`. Extents (the special matrix is `m x m` on the left, `n x n` on the right; `syrk`/`syr2k` operands `n x k` or `k x n`) and output aliasing are checked in Rust. New `tests/level3.rs`: 5 hand-value and error tests. CPU/OpenCL only; GPU UNVERIFIED. Batched, half/bf16 and complex level 3 not done.
- `bonefish-sys` `tests/dftr.rs`: the 120 s guard now has its own test (`guard_fires_on_overrun_and_not_otherwise`) with the limit injected: an overrunning body fails by name in under 3 s; quick bodies pass; a body's own panic is re-raised. Mutation: with the timeout removed the test fails after 10.00 s. #40 itself still not reproduced.

## 0.0.39

- `bonefish` (R3): safe level 2 API for `f32` and `f64`: blocking `level2::{rotm, symv, syr, syr2, trmv, trsv, gbmv}` and the same on `Scope` (non-blocking, chained like the other scope operations), with `Uplo` and `Diag`. Extents, band storage (`lda >= kl + ku + 1`), `rotm` parameter length (5) and write/read aliasing are checked in Rust. New `tests/level2.rs`: 9 hand-value tests, the unreferenced triangle poisoned. CPU/OpenCL device only; GPU UNVERIFIED. Complex Hermitian counterparts not wrapped.
- `bonefish-sys` `tests/dftr.rs`: every test body now runs under a 120 s timeout so a hang fails by name (issue #40, a once-seen ~1 h hang of the whole file in a full run; not reproduced, cause unknown).

## 0.0.38

- `bonefish-sycl-emit` and `bonefish-sycl-parse`: **unpopped, unpopped-vocab and unpopped-convert 0.56.1 -> 0.56.2** (exact pins; latest on crates.io, PM notice 2026-11-18). Local tests CPU/OpenCL device only.
- Version number is a placeholder for the PM (stacks after 0.0.37, which is #38).

## 0.0.37

- `bonefish-sys` shim (R2, blocking and async, `f32` and `f64`): level 2 `rotm`, `symv`, `syr`, `syr2`, `trmv`, `trsv`, `gbmv`. Hand-value tests in `tests/blas_ext.rs`; lock classification in `tests/mkl_lock.rs`. Not in the safe API yet (R3).
- `bonefish-sycl-emit` and `bonefish-sycl-parse`: **unpopped, unpopped-vocab and unpopped-convert 0.47.0 -> 0.56.1** (exact pins; pre-1.0 upstream, notice from pm-kernels).
- `bonefish-sycl-emit`: `Sycl::lower_kernel` declines BY NAME, at any depth inside `If`/`For`/`While`, `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit`, `WgmmaWait`, `AsyncWait`, `CopyAsync`, `AsyncCommit`, `Collective` and `CollectiveTuple`. Test `nvidia_sync_and_bulk_copy_statements_are_declined_by_name` (12 names x 4 depths), mutation-checked per name and per recursion arm. `CollectiveTuple` is the tuple form of `Collective`: 434 C read as covering it; not named in the ruling's list.
- Version number is a placeholder for the PM (stacks after 0.0.36, which is #37).

## 0.0.36

- `bonefish-sys` shim (R2, blocking and async, `f32` and `f64`): level 1 `iamin` (zero-based, first on ties) and `rot` (Givens rotation), level 2 `ger` (rank-one update). New `tests/blas_ext.rs` (hand values, strided and error cases, both precisions) and the oneMKL lock classification and counter test cover all twelve entry points. CPU/OpenCL device only; GPU UNVERIFIED. No safe-API wrapper yet (R3).
- Docs: README describes the real crates (it said "Planned. No code yet"); ROADMAP R3 states corrected to merged, R2 updated, new rows R14 (module cycle, Portfolio MOD-002), R15 (oversized modules, MOD-005), R16 (`Queue::status`, MOD-008).
- Docs (ROADMAP R13, README): `WgmmaWait` joins the declined list (declined by name, never lowered), per CireSnave 2026-11-16, via the PM.
- Version number is a placeholder for the PM (stacks after 0.0.35, which is #36).

## 0.0.35

- CI: the shared portfolio workflow pin moves to coderipper `03d8ac318c9afe63bff67a165d447f406a96befe` (0.47.7; PM pin-move recipe, which allows pinning it directly). `tools/migrate-rule-ids.py` run over all 76 tracked files: nothing to migrate (no `.coderipper.toml`, no old rule names; control: the same tool rewrites `coderipper check reachability`).
- Docs (ROADMAP R13, README): the emitter declines `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `Tcgen05Commit` and `CopyBulk` by name (whole-kernel `UnsupportedKernel`, no code change), per CireSnave 2026-11-16.
- Version number is a placeholder for the PM (stacks after 0.0.34, which is #35).

## 0.0.34

- `bonefish-sycl-emit` and `bonefish-sycl-parse`: **unpopped and unpopped-vocab 0.45.17 -> 0.47.0** (exact pins; BREAKING upstream, KISS 0.18.0). `unpopped` 0.47.0 dropped its `convert` feature: the parser now depends on the new crate `unpopped-convert =0.47.0` and imports `unpopped_convert::{Frontend, lift_elementwise, lift_reduction}`. No other source change. Checked: `cargo build --all-features --workspace --tests`, fmt and clippy `-D warnings` clean; emit 11+4+11+1 and parse 7+1 tests pass on the CPU/OpenCL device (same counts as at 0.45.17). `structure_key` is only called at runtime in `sycl_end_to_end.rs`; no stored keyed data (grep).
- Version number is a placeholder for the PM (stacks after 0.0.33, which is #34). Breaking upstream (unpopped 0.47.0).

## 0.0.33

- `bonefish` (R3, scoped async `RealDft`): `Scope::real_plan(&RealDft)` binds a real plan to a scope (new type `RealPlan`, exported), and `Scope::rdft_forward` / `Scope::rdft_backward` submit the real <-> half-spectrum transform without waiting, returning an `Event` like the complex `Scope::dft_*`. They call the existing shim entry point `bf_dftr_compute_async`; no shim or FFI change. Checked before submission: plan queue (`QueueMismatch`), each buffer at least the plan's `real_len` / `complex_len` (`InvalidArgument`, message names the needed count). Operations on one queue still run in submission order, so a backward submitted after a forward in the same scope sees the forward's output.
- Tests (`tests/real_dft.rs`, 2 new): a scoped forward equals the blocking forward to 1e-12 and a scoped forward + backward in one scope round-trips the input (1-D n=9 and 2-D 4x6, `f64`); a short output buffer and a plan from another queue are refused, with the correct call accepted as the control. Negative control: with the output-length check weakened to 0 the refusal test fails (run, then reverted).
- Measured on the CPU/OpenCL device only (Windows 11, icpx 2026.1); not verified: any GPU, `f32` through the scoped path, in-place real transforms (still not offered).
- Version number is a placeholder for the PM (stacks after 0.0.32, which is #33).

## 0.0.32

- `bonefish-sycl-emit` and `bonefish-sycl-parse`: **unpopped and unpopped-vocab 0.43.2 -> 0.45.17** (exact pins; newest on crates.io, checked 2026-11-14). No source change was needed: `cargo check --workspace --all-targets` passes unchanged.
- Declines by name hold with no new code: the emitter does not override `Backend::lower_kernel`, whose default returns `UnsupportedKernel`, so a kernel using `AtomicRmw`, `AtomicCas`, `Fence`, `Call`, `Collective`, `AsyncWait`, `CopyAsync` or `AsyncCommit` is refused before anything is generated (ROADMAP R13). Only the atomic case has a test.
- KISS 0.16.0 window-op attrs (`padding` -> `padding_lo` + `padding_hi`): **no window-op lowering yet** here. A search of every `.rs` for `padding`, `avg_pool`, `max_pool`, `im2col` and `OpAttrs` finds only DFT-padding comments.
- Version number is a placeholder for the PM (stacks after 0.0.31, which is #32).

## 0.0.31

- Docs only: ROADMAP row R13, the declined-by-name list of the emitter (CireSnave rulings 2026-11-13). Exposure today: none (no kernel-layer lowering). Future lowering of async-copy/wait and collective reduce/scan declines by name for non-NVIDIA targets.
- Version number is a placeholder for the PM (stacks after 0.0.30, which is #31; the PM allocates).

## 0.0.30

- `bonefish-sycl-emit` and `bonefish-sycl-parse`: **unpopped and unpopped-vocab 0.40.0 -> 0.43.2** (exact pins; 0.43.2 is the newest on crates.io, checked 2026-11-13; 0.45.x is not published). Source change: only `tests/kernel_layer_decline.rs`, which now builds its atomic with `Stmt::atomic_rmw(op, place, value)` (0.41 added `old`, `order`, `scope` to `Stmt::AtomicRmw`; the constructor gives the same relaxed device-scope form). The emitter still does not override `Backend::lower_kernel`, so atomics stay declined by name.
- Checked on 0.43.2, Windows 11 / icpx 2026.1 on the CPU/OpenCL device: emit 11 unit + 1 decline + 11 end-to-end + 4 token tests, parse 7 + 1 doctest, all pass. Not verified: Linux locally, any GPU.
- Not done: E16 integer Div/Rem/Shl/Shr total rule and the U4 sync/atomic spellings (`sycl::atomic_ref`) in the emitter.
- Version number is a placeholder for the PM.

## 0.0.29

- New crate **`bonefish-sycl-parse`** (R4b): the SYCL/DPC++ front end on Unpopped's parse contract. It supplies a `Frontend` (`SYCL`) and a tree-sitter C++ binding (`parse_sycl`, `tree-sitter-cpp` 0.23, `tree-sitter` 0.27) to the shared `unpopped::convert` walkers (`convert` feature of `unpopped` =0.40.0), the way `baracuda-cuda-parse` does for CUDA and `vulkane-slang-parse` for Slang. Idiom set (v1): a `parallel_for` kernel storing `out[i] = <expr>` over `in{K}[i]`, literals, ternaries, locals and `sycl::` math; the naive reduction and scan loops of the other front ends. `SYCL_RESIDUE` (local memory, group barriers and fences, atomics, sub-groups, SYCL reductions, oneMKL calls) is refused as `Inexpressible`.
- **Math is `sycl::`-qualified only, by design**: `sycl::exp(x)` lifts to `Exp`, but `expf`, `sinf`, bare `exp` are refused as `Unrecognized`, because under the compiler's default flags the libm spellings are off by up to thousands of ULP (R7, `docs/r7/RESULTS.md`; CPU devices). `sycl::max`/`min` are not mapped (NaN behaviour unspecified in the SYCL spec).
- Tests (`tests/lift.rs`, 7, plus a doctest; toolchain-free): grammar loads and broken source is an `ERROR` node, a multiply, `sycl::exp` lifts / libm refused, every residue marker refused, not-a-kernel, a reduction loop lifts as a reduction only, and a **round trip**: the emitter's output for add, mul, sub, div and exp parses back to exactly the `OpDef` body it was generated from.
- Not done: `nd_range` / `nd_item` kernels (not refused by name; the walkers decide), 2-D or higher ranks, `ResourceMap`-declared names are supported by the shared walker but not tested here, anything on a GPU. Stacked on #29 (unpopped 0.40.0).
- Version number is a placeholder for the PM (stacks after 0.0.28, which is #29).


## 0.0.28

- `bonefish-sycl-emit`: **unpopped and unpopped-vocab 0.34.11 -> 0.40.0** (exact pins, as before). Unpopped 0.40.0 is Breaking (it adds `Stmt::AtomicRmw`, relaxed, global integer element); the emitter needed no source change because it lowers `KernelPlan`s through `Backend::lower` and never matches `Stmt`. The emitter does not override `Backend::lower_kernel`, so a `KernelFn` with an atomic is **declined** with the typed `LowerError::UnsupportedKernel` (new toolchain-free test `kernel_layer_decline`, for add, max and min; the kernel passes `check_kernel`, so the refusal is the backend's). A kernel-layer path emitting `sycl::atomic_ref` is not built.
- Checked on 0.40.0: the existing emitter tests, including the 11 end-to-end tests compiled with icpx 2026.1 on the CPU/OpenCL device (Windows), pass unchanged. `unpopped-vocab` 0.40.0 still has no SYCL target namespace (grep for `sycl` in its source: no files; same grep for `cuda` finds files).
- Not verified: any GPU, Linux locally.
- Version number is a placeholder for the PM (stacks after 0.0.27, which is #28).

## 0.0.27

- Docs and CI only (R7). New `docs/r7/` (`sweep.cpp`, `run.sh`, `RESULTS.md`) and a manual workflow `.github/workflows/r7-sweep.yml`: a sweep of 27 float unary-math cases (25 functions; `sin` and `cos` also over a wide range) in two spellings (libm name, `sycl::`) under four flag sets, against a double-precision host reference. **Under the compiler's default flags the libm spelling is wrong by hundreds to thousands of ULP for `exp` (7620), `sin`/`cos` (about 5000), `tan` (1579), and by 16 to 29 ULP for `exp2`, `log`, `log2`, `log10`**; with `-ffp-model=precise`, `-fno-fast-math` or `-fp-model=precise` (identical tables) or with `sycl::` they are within 4.3 ULP. The other ops are unaffected. `erf` is 7.94 ULP in every cell (`sycl::erf` itself, not a flag effect).
- Measured on CPU (OpenCL) devices only: Windows 11 / AMD Ryzen 9 7940HX / icpx 2026.1.0.20260617 and Ubuntu (GitHub runner) / AMD EPYC 9V74 / icpx 2026.2.0.20261001; **the two gave identical tables in every cell**. Not measured: any GPU (no Intel GPU available to this project), double precision, binary ops, other releases.
- Version number is a placeholder for the PM (stacks after 0.0.26).

## 0.0.26

- `bonefish-sys` shim (R3d): **every blocking entry point now reports asynchronous errors.** `bf_sgemm`, `bf_dgemm`, the complex gemm, the level-1 and `gemv` functions, `bf_dft_compute`, `bf_dftr_compute` and `bf_memcpy` end with `wait_and_throw` on their queue and drain the queue's error store (new `bf::settle` / `bf::guard_blocking` in `common.hpp`), after the oneMKL lock is released. A failure that surfaces during the call is returned by it (status 1, message in `bf_last_error`) and reported once; before, the call waited for the failing task, returned 0 and left the error for the next `bf_queue_wait` / `bf_event_wait` / `Queue::scope` (measured for `bf_memcpy`, 3 of 3 runs, Windows, oneAPI 2026.1, CPU/OpenCL).
- Behaviour change to know about: a blocking call now waits for the whole queue, not only its own event. On the in-order queues the library creates that is the same set of work; work submitted earlier by `*_async` calls on the same queue is waited for as well.
- Tests: `a_blocking_call_behind_a_failing_task_does_not_report_its_error` is replaced by `a_blocking_call_behind_a_failing_task_reports_its_error`, which checks `bf_memcpy` (and that the copy still happened), `bf_saxpy`, `bf_sdot`, `bf_sgemm`, `bf_dgemm` and `bf_dft_compute`: each returns 1 with the message and leaves nothing for the next wait. Control: against the unchanged shim the same test fails (`bf_memcpy` returned 0).
- Not individually tested: the complex gemm and `bf_dftr_compute` blocking calls and the other level-1 functions (they use the same helper). Not verified: any GPU, whether a real failing kernel (not a throwing host task) is asynchronous in a blocking call.
- Also: the 0.0.25 entry no longer says the Intel reproducer workflow runs on pushes (it is manual only).
- Version number is a placeholder for the PM (stacks after 0.0.25).

## 0.0.25

- Docs and CI only. `docs/INTEL-REPORT-DRAFT.md` is rewritten to be **ready to send (not sent)**: a one-page summary with what we ask Intel, a machine table (OS, compiler build, oneMKL version, OpenCL runtime, CPU) that every number refers to, findings 1 to 3 with the laptop's numbers beside a second set measured on GitHub-hosted runners, and no local paths or machine names. Finding 4 (R12) is not in it (no standalone reproducer).
- Second-machine results (reproducers built with the one `icpx` command each, 40 fresh processes per cell, three runs for finding 2): **finding 1 did NOT reproduce, with 3 unexplained exceptions**: over 18 runner jobs (7 Ubuntu 24.04 / AMD EPYC with oneAPI 2026.2; 6 Windows Server 2025 with 2026.2; 5 Windows Server 2025 with 2026.1, the same compiler build as the laptop) 7197 of 7200 runs were clean; the other 3, in the first cell of one 2026.1 job, exited 127 (shell "command not found", not a crash code), their output had been discarded, and they did not recur in the 3 later 2026.1 jobs. The report states this as unexplained and keeps finding 1 labelled as one machine. It is reported as "reproduced on one machine (Windows, oneAPI 2026.1, 28/40 crashes); not reproduced on Linux/EPYC oneAPI 2026.2 (0/400)" plus the other nulls. On the laptop a later re-run of the same source was 40/40 and 39/40 clean, and 37/40 and 23/40 clean when restricted to 4 logical CPUs: the rate depends on load and is not explained by core count. Finding 2 reproduced on all of them (97 to 100 stale of 100 for `dot` after `axpy`/`copy`/`gemm`; controls and explicit dependency 0). Finding 3 (zero-length DFT) threw on every EPYC and Windows job, as in the existing Xeon data.
- New: `docs/intel-report/run_all.sh` (builds all three reproducers and prints every table; Linux, or Windows in Git Bash) and `.github/workflows/intel-repro.yml` (manual only (`workflow_dispatch`; the push trigger was removed so the frozen numbers stop moving); Ubuntu, and Windows Server with toolkit 2026.2.0.661 and 2026.1.0.191; not a required check). Reproducer headers no longer mention our project.
- Not verified: any GPU, Windows on an Intel CPU, other oneMKL releases.
- Version number is a placeholder for the PM (stacks after 0.0.24).

## 0.0.24

- `bonefish`: a one-time, per-process **warm-up** (`src/warmup.rs`). The first `Queue` created in a process runs one tiny call of each BLAS routine family (level 1, `gemv`, `gemm`; `f32`, `f64`, `Complex<f32>`, `Complex<f64>`) serially; other threads creating a queue wait for it. Failures are ignored on purpose (a warm-up must never turn a working queue into an error). `BONEFISH_NO_WARMUP=1` skips it. Why: on Windows, different oneMKL routines running for the first time on parallel threads crashed about 1 run in 10 (ROADMAP R12). **This is a guard, not a fix: the mechanism is not shown and R12 stays open.** Cost: a few milliseconds on a CPU device; on a GPU queue it also pays first-call kernel setup up front (not measured).
- Tests: `complex_blas` no longer warms up by itself, so it exercises the library guard: 0 crashes in 150 runs with the guard (Windows, oneAPI 2026.1, CPU device); with `BONEFISH_NO_WARMUP=1` (control, same binary, same session) 18 of 150 runs ended non-zero without a test failure (17 crashes plus one run that hung for 16 minutes at 0.4 s CPU and was killed by hand; a hang is the same unexplained family as ROADMAP R8).
- Docs: `docs/R12-DELAY-LOAD-NOTE.md` (internal) records the delay-load failure; it is NOT in the Intel report (no standalone reproducer yet; PM ruling).
- Not verified: any GPU, Linux locally, other oneMKL releases, DFT routines (not warmed up; no evidence they are affected).
- Version number is a placeholder for the PM (stacks after 0.0.23).

## 0.0.23

- `bonefish`: complex level 1 and `gemv` (R3). `blas::{axpy, scal, copy, swap, dot, dotc, nrm2, asum, iamax, gemv}` and the matching `Scope` methods now take `Complex<f32>` and `Complex<f64>` as well as `f32` and `f64`, through a new sealed trait `BlasElement` (its associated `Real` type is the result type of `nrm2` and `asum`, which are real even for complex input; the bound on those functions changed from `Scalar` to `BlasElement`, which every previously accepted type satisfies). `dot` is the **unconjugated** product (BLAS `dotu`); the new `dotc` conjugates the first vector (for real data the two are the same). `iamax` follows oneMKL's rule, the largest `|re| + |im|` (not the modulus), first index on ties; a test whose data separates the two rules checks it. `bonefish-sys`: 20 `bf_{c,z}{axpy,scal,copy,swap,dotu,dotc,nrm2,asum,iamax,gemv}_async` (`shim/complex.cpp`), all under the oneMKL lock and in the lock-counter test, each moving it by exactly one.
- Tests (`tests/complex_blas.rs`, 8): each op against a naive reference with strides, `Complex<f32>` within float tolerance, the `dotu`/`dotc` split, the `iamax` rule, `gemv` for all three ops, the scoped chain, and refusals as for real data. The real-data tests are unchanged and pass.
- **Known problem, not fixed (ROADMAP R12):** on Windows, running these tests on parallel threads crashed about 1 run in 10 inside oneMKL (a delay-load failure in `mkl_sycl_blas.6.dll` followed by a jump to an unmapped address), only when different routines ran for the first time concurrently. The test file warms up every op serially first (0 of 100 crashes vs 11 of 100 without, same binary); the mechanism is not shown. The library does not warm up for you.
- Not verified: any GPU, Linux locally, other oneMKL releases.
- Version number is a placeholder for the PM (stacks after 0.0.22).

## 0.0.22

- `bonefish`: complex `gemm` (R3b/R3). `blas::gemm`, `Scope::gemm` and `Scope::gemm_after` now accept `Complex<f32>` and `Complex<f64>` as well as `f32` and `f64`, through a new sealed trait `GemmElement` (the real types forward to the existing `Scalar` methods, so nothing changes for existing callers; the bound on those three functions changed from `Scalar` to `GemmElement`, which every previously accepted type satisfies). `Transpose::ConjTrans` is honoured for complex data (it is the same as `Trans` for real data). `bonefish-sys`: `bf_cgemm`, `bf_zgemm`, `bf_cgemm_async`, `bf_zgemm_async` (new `shim/complex.cpp`; all under the oneMKL lock and in the lock-counter test, each moving it by exactly one). Complex `alpha` and `beta` cross the C boundary **by pointer to two reals**, never by value: passing a C++ `std::complex` through `extern "C"` by value is not something to rely on.
- Tests (`tests/complex_gemm.rs`): all nine `(op(A), op(B))` pairs of `{No, Trans, ConjTrans}` for `Complex<f64>` against a naive reference (max error < 1e-12, 5x4x3, `alpha = 0.5 - 2i`, `beta = 1 + i`), `Complex<f32>` within 1e-4, the scoped form against the blocking one, and the same refusals as real `gemm`. Controls: `ConjTrans` must differ from `Trans` on data with imaginary parts, and swapping `alpha`'s real and imaginary parts must change the answer. **Mutation-checked on both paths:** swapping `alpha`'s halves in the blocking hand-off fails the double-precision and control tests (max error 40.25); swapping `beta`'s halves in the async hand-off fails the scoped test; both files restored byte-identical.
- Not verified: any GPU, Linux locally, other oneMKL releases. Complex level 1 (`axpy`, `scal`, `copy`, `swap`, `dotu`/`dotc`, `nrm2`, `asum`, `iamax`) and complex `gemv` are not in this release.
- Version number is a placeholder for the PM (stacks after 0.0.21).

## 0.0.21

- Docs only, a correction to 0.0.20. 0.0.20 presented oneMKL's padded default real-domain DFT layout as a finding and listed "whether Intel documents it" as unchecked. It is documented: Intel's oneMKL DPC++ Developer Reference 2026.0 (Document ID 772045, dated 4/28/2026), page "Configuring data layouts", says descriptors are "default-configured for unbatched, in-place transforms" and that "for real descriptors, minimal padding is used in forward domain" (section "Configuring strides in forward and backward domains"), and that this "leads to some data padding to be used in forward domain if unit strides are used" (section "Data layout requirements"). So it is a footgun, not a defect, and it was never in `docs/INTEL-REPORT-DRAFT.md`. Replaced (not annotated) in ROADMAP R11, the 0.0.20 entry below and the `src/rdft.rs` module docs. Limits of the check: the page's stride formulas are images that were not in the text I could read, so the exact default formula is not quoted (the measured row stride of 8 for a last dimension of 6 is consistent with it, but is a measurement); the page does not state an out-of-place default; the oneAPI specification page returned HTTP 404 and was not read. No code change.
- Version number is a placeholder for the PM (stacks after 0.0.20).

## 0.0.20

- `bonefish`: `RealDft<T>` (R3b), the real-domain DFT: `RealDft::new(&queue, &lengths, fwd_scale, bwd_scale)`, `forward` (real array to half spectrum) and `backward` (half spectrum to real array), `f32` and `f64`, 1-D to N-D, **out of place only**, blocking. Both sides are dense and row-major; the complex side's last dimension has `n_last/2 + 1` entries. `real_len()` / `complex_len()` report the sizes. Refusals before the device is touched: no dimensions, a zero length, a buffer shorter than the plan, a buffer from another queue. Like `Dft`, neither `Send` nor `Sync` (compile_fail `E0277` pins with a `Queue` control). `bonefish-sys`: `bf_dftr_new`, `bf_dftr_free`, `bf_dftr_compute`, `bf_dftr_compute_async` (new `shim/dftr.cpp`; all four take the oneMKL lock and are in the lock-counter test, each moving it by exactly one). The zero/negative-length guard is now one shared helper (`bf::check_dft_lengths`) used by the complex and the real paths.
- **Documented, and easy to trip on: oneMKL's DEFAULT real-domain layout is the in-place one, with padded rows, even for an out-of-place transform** (ROADMAP R11, which cites Intel's 'Configuring data layouts' page; a footgun, not a defect, so it is not in the Intel report draft). A delta at element (1, 0) of a dense 4 x 6 real array gave an all-zero spectrum because the default input is read with a row stride of 8, not 6; the 2-D comparison against a naive DFT was off by 8.08. The shim therefore sets `FWD_STRIDES` / `BWD_STRIDES` explicitly. After that, 1-D (lengths 1, 2, 3, 4, 5, 7, 8, 12, 16), 2-D (4x6, 5x3, 3x8), 3-D (2x3x4, 3x2x5), single precision, scales, backward and the 2-D round trip all match the naive DFT, and a deliberately transposed reference is detected (negative control).
- Not verified: any GPU, Linux locally, other oneMKL releases; in-place real transforms (not offered); the scoped async real DFT (not built).
- Version number is a placeholder for the PM (stacks after 0.0.19).

## 0.0.19

- `bonefish`: device-time profiling and a launch floor (R5b, `docs/FUEL-INTEL-GPU-DESIGN.md`). `Queue::new_profiling(kind)` and `Queue::with_device_profiling(&info)` make a queue whose events can report device time (profiling can only be chosen at creation; `Queue::is_profiling()`); `Event::device_time()` waits for the operation and returns `DeviceTime { start_ns, end_ns }` (SYCL `command_start` / `command_end`, nanoseconds on the device's own clock, so only differences are meaningful); on a queue made without profiling it is `Error::InvalidArgument`, never a zero. `Scope::noop()` submits an empty kernel (chained like any other operation): its device time is the launch floor. `bonefish-sys`: `bf_queue_new_ex(kind, device_index, flags)`, `bf_event_profiling`, `bf_noop_async`.
- Measured (Windows laptop, OpenCL CPU device, oneAPI 2026.1): empty kernel about 70 us, 1024^2 f32 `gemm` about 4 to 5 ms (median of 7). **Not verified:** that a GPU queue supports profiling, what its timestamps mean, and the profiling overhead.
- Tests (`tests/profiling.rs`): a `gemm` reports `0 < start < end` and its result is right; the same call on a non-profiling queue is a named error, with the identical call on a profiling queue as the control; the empty kernel is at least 10 times faster than a real `gemm`; consecutive operations' device timestamps do not overlap. **That last test has no teeth against the shim's submission chain** (it passes 25 of 25 with the chain off, because an in-order queue orders native kernels); it only checks the timestamps are consistent, and its comment says so.
- ROADMAP R8 gains a third unexplained stall: the new test binary hit a 120 s timeout once in 40 runs and was clean in 400 more (240 whole-binary, 160 single-test); the tests now have a 60 s watchdog that names the test.
- Version number is a placeholder for the PM (stacks after 0.0.18).

## 0.0.18

- `bonefish`: device enumeration and selection (R5a, `docs/FUEL-INTEL-GPU-DESIGN.md`). `Queue::devices()` lists every SYCL device with name, vendor, backend, type, driver version and, where the device offers them, PCI address, UUID and Intel device id (`None` otherwise, never a guess). A queue can be made on a chosen device with `Queue::with_device(&info)` (re-reads the list first and refuses a stale description), `with_device_index`, `with_pci_address` or `with_uuid` (the pure matchers `find_by_pci_address` / `find_by_uuid` refuse zero or several matches instead of taking the first). `bonefish-sys`: `bf_device_count`, `bf_device_info`, `bf_queue_new_device` (new `shim/devices.cpp`, no oneMKL, no lock).
- Measured on the only devices available (an OpenCL CPU device on the Windows laptop, and the Linux CI runner's): one device each; the name is space-padded; no PCI address; a UUID and an "Intel device id" are reported even on an AMD CPU, so that id is opaque. Documented in `src/device.rs`.
- **Not verified:** selection of an index above 0 (one device only), and everything a GPU reports (PCI address, UUID, device id, driver version): no GPU has run any of this. Mutation: with the stale-description guard disabled the test fails ('called `Result::unwrap_err()` on an `Ok` value').
- Version number is a placeholder for the PM (stacks after 0.0.17).

## 0.0.17

- **Fix: a queue freed right after a wait could terminate the process.** `bf_queue_free` now retires the queue and destroys it only after a grace period (default 2 s, after a `wait_and_throw`), instead of at once. Found as an intermittent Linux CI abort (`async_shim` SIGABRT: SYCL's default async handler printed 'forced asynchronous failure' and called terminate; 5 of 180 looped runs on main). Reproduced on Windows with 4 threads each looping {new queue, failing host task, one wait, free}: destroying at once killed 25 of 25 processes, one thread 0 of 25. Cause: a wait can return before the runtime posts a task's error (R3c); if the queue is gone when the error arrives it goes to the default handler, which terminates. Compared under that probe: destroy at once 0 of 20 survive; wait then destroy at once 0 of 20 (so waiting alone does not help); never destroy 59 of 60; grace 50 ms 20 of 20; grace 2 s 40 of 40.
- `BONEFISH_UNSAFE_QUEUE_GRACE_MS` sets the grace period for A/B runs (0 reproduces the abort). Retired queues are leaked at process exit on purpose. New test file `bonefish-sys/tests/queue_drop.rs`. ROADMAP R10 has the numbers and the list of what is NOT shown (the real bound of the posting delay; a real failing kernel; Linux in a loop until measured; one unexplained residual in 'never destroy' mode).
- Cost: a program that frees many queues keeps each alive 2 s longer (memory and device handles, not data).
- Version number is a placeholder for the PM (stacks after 0.0.16; PR #18 uses the same placeholder and needs the next number after this one).

## 0.0.16

- Docs only: `docs/FUEL-INTEL-GPU-DESIGN.md` (R5), the Bonefish-side interface proposal for Fuel's ROADMAP row 127 (Intel Arc A770, Fuel's Vulkan path against oneMKL via SYCL). It records Fuel's answers as answers (not measurements), lists the gaps found in the tree and the oneAPI 2026.1 headers (no f16/bf16 `gemm`, no half `gemv` in oneMKL, column-major only, no device enumeration or PCI/UUID matching, no profiling, not on crates.io), states the ordering/error/thread-safety contract including the finding that an in-order queue does not order oneMKL `dot` (Windows, CPU device; Linux not measured), and proposes four small steps and a JSON CLI. No code. Every GPU statement is UNVERIFIED.
- Version number is a placeholder for the PM (stacks after 0.0.15, which is on main).

## 0.0.15

- `bonefish::blas`: blocking safe wrappers for level 1 and `gemv`, `f32` and `f64` (R3): `axpy`, `scal`, `copy`, `swap`, `dot`, `nrm2`, `asum`, `iamax` (zero-based, an error for `n = 0`) and `gemv`. Each is "submit on a `Queue::scope`, wait", so the bounds checks, the output-is-not-an-input refusal, the submission chain and the collection of asynchronous errors are the scope's, with one implementation of each. Scalar results (`dot`, `nrm2`, `asum`, `iamax`) are returned as values.
- Consequence, stated so nobody is surprised: these report an asynchronous device error the way `Queue::scope` does (collected at the wait, and rarely delivered by a later wait on the same queue, see `Queue::scope`), whereas the older blocking `blas::gemm`, `Dft::forward*` and `UsmBuffer::copy_from_slice`/`to_vec` call the shim's blocking entry points, which wait with `wait()`. Measured for `bf_memcpy` (3 of 3 runs, `a_blocking_call_behind_a_failing_task_does_not_report_its_error`): a failing task submitted just before it is waited for, the call returns success, and the error stays in the queue's store until a later wait that collects it. The other blocking entry points share the same `wait()` but were not measured individually (ROADMAP R3d). Not changed in this release.
- Tests: `tests/blas_blocking.rs` (hand-computed answers for all nine in both precisions, strided `x`, transposed `gemv`; refusals: short buffer, zero increment, a buffer or queue mismatch, `iamax` of nothing; the refused calls leave their buffers untouched). CPU/OpenCL device only; GPU UNVERIFIED.
- Version number is a placeholder for the PM (stacks after 0.0.14).

## 0.0.14

- **Fix: `bf_dft_c2c_new` refuses a DFT length below 1 itself, before oneMKL.** Committing a oneMKL SYCL DFT descriptor of length 0 kills the process with SIGFPE on Intel Xeon CPUs under default instruction-set dispatch (Xeon Platinum 8370C and 8573C, oneAPI 2026.2, Linux CI), while AMD EPYC and `MKL_ENABLE_INSTRUCTIONS=AVX2` get the expected `FFT_INVALID_DESCRIPTOR` exception. This is what made the Linux `oneapi` CI job fail intermittently on `bonefish-sys --test dft` (main@772c5bc post-merge, #15 twice): the runner CPU is assigned at random and every failure was on a Xeon, every pass on an AMD EPYC. It is not caused by the async work: the commit before it (7ecf94a) crashes the same way. Cause pinned by a standalone C++ program with no Bonefish code, `docs/intel-report/repro_dft.cpp` (12 of 12 crashes on 3 Intel runners, 0 on AMD, stage markers place it inside `commit`); written up as finding 3 in `docs/INTEL-REPORT-DRAFT.md` (draft, **not sent**). The safe `Dft::c2c` already refused 0; only the raw shim entry (and the sys-level test that calls it) passed it through.
- Test: `invalid_plan_is_an_error_not_a_crash` now checks five bad shapes (`[0]`, `[4, 0]`, `[0, 4]`, `[-1]`, `[4, -3]`) and that the refusal carries the shim's own message, so it cannot pass by oneMKL happening to refuse; with a valid length as the control. Mutation: with the guard disabled the test fails here with 'refused by oneMKL or not at all, not by the shim: FFT_INVALID_DESCRIPTOR'.
- ROADMAP R9 records the measurements and what was NOT measured (default dispatch path, AVX512 levels, other invalid descriptors, Windows on Intel hardware, DFTI, any GPU). Version number is a placeholder for the PM.

## 0.0.13

- `bonefish`: scoped non-blocking level 1 (`axpy`, `scal`, `copy`, `swap`, `dot`, `nrm2`, `asum`, `iamax`), `gemv` and DFT (`Scope::plan` binds a `Dft` with a shared borrow; `dft_forward`/`dft_backward`, in place and out of place) on `Scope`, for `f32` and `f64` (R3c step 3). Vector increments must be at least 1. Refusals before anything is submitted: a buffer too short for its extent, a zero increment, a result buffer that is empty, an output that is the same buffer as an input, a plan of the wrong placement, a plan or buffer from another queue. `i64` is now an `Element` (the index `iamax` writes).
- `bonefish-sys`: `bf_{s,d}{axpy,scal,copy,swap,dot,nrm2,asum,iamax,gemv}_async` and `bf_dft_compute_async` (each returns the event, takes a dependency array; only the submission is under the oneMKL lock), and the DFT plan handle now carries its queue's error store so an async DFT's errors are attributed to that queue.
- **Retraction (reaches `docs/ASYNC-DESIGN.md` 3.4/6 and the `Queue::scope` docs, replaced in this release): an in-order queue does not order oneMKL calls.** 0.0.11 and 0.0.12 said the scope's operations cannot overlap because the queue is in-order (a "soundness requirement" the SYCL specification supplies). That was never measured for oneMKL and is false on this build: on an `in_order` queue, `dot` submitted right after `axpy`/`copy`/`gemm` read the old data in 98 to 100 of 100 rounds (Windows, oneAPI 2026.1, CPU/OpenCL; standalone C++, three runs); 0 of 100 with the earlier event passed as a dependency; `scal`->`axpy`, `axpy`->`asum`/`nrm2`, `gemm`->`gemm`, `dot`->`axpy` were ordered. The only operation the 0.0.12 safe API exposed was `gemm`, and `gemm`->`gemm` was ordered, so no wrong result from 0.0.12 is known; the argument was wrong, and it would have broken with the next operation added.
- Fix: the shim chains every asynchronous submission to the queue's previous asynchronous event (`deps_chained`), so the order does not depend on which calls the library happens to order. With the chain on all eight measured pairs are right in every round; with it off the same binary reproduces the stale reads. `BONEFISH_UNSAFE_NO_ASYNC_CHAIN=1` (or `bf_test_set_async_chain(0)`) turns the chain off: a diagnostic for exactly that A/B and for retesting a newer oneMKL, not a feature. Safe-API end-to-end test `dot_straight_after_axpy_sees_the_axpy`: passes 5 of 5 with the chain, fails 5 of 5 without (10 instead of 70).
- Docs: `docs/INTEL-REPORT-DRAFT.md` finding 2 with the standalone reproducer `docs/intel-report/repro_order.cpp` (draft, **not sent**). `bonefish-sys/tests/mkl_lock.rs` classifies and counts the 19 new functions (mutation: submitting without the lock fails with "bf_saxpy_async moved the oneMKL lock counter by 0, not 1").
- Not measured: any GPU; Linux locally; other oneMKL releases; `iamax` and the DFT call without the chain; a failing kernel (as opposed to the forced host-task error) in the async level-1/DFT paths.
- Version number is a placeholder for the PM (stacks after 0.0.12).

## 0.0.12

- `bonefish`: the scoped non-blocking API (R3c step 2, `docs/ASYNC-DESIGN.md`). `Queue::scope(|s| ...)` gives a `Scope` on which `gemm`/`gemm_after` (f32, f64) return an `Event<'scope>` without waiting; buffers are bound once with `s.read(&buf)` / `s.write(&mut buf)` (a `Read`/`Write` handle holding a shared/exclusive borrow until the scope ends), and the scope waits for the queue on normal return, on error and on panic, then returns the first asynchronous error. Bounds are checked as in the blocking `gemm`; an output that is also an input of the same call is `InvalidArgument`; a buffer from another queue is `QueueMismatch` at binding. `Scope` is `Send` and `!Sync`. The blocking functions are unchanged.
- Pinned by tests: `compile_fail,E0502` (host read while bound for writing), `compile_fail,E0505` (drop while bound for reading), a compile_fail that an `Event` cannot leave the scope (the compiler's error is "lifetime may not live long enough" at the returned value), `compile_fail,E0277` for `Scope: Sync` with a `Send` control; `tests/scope.rs` (dependent chain, explicit event dependency, queue mismatch, aliasing, bounds, **a panic inside the scope still waits**: mutation-checked, with the wait disarmed that test fails 12 of 12 runs, and passes with it); an in-crate test that an asynchronous failure comes back from `scope` and is not reported twice.
- **Fix to 0.0.11 (shim): asynchronous errors are now kept per queue, not per thread.** 0.0.11 collected them in a per-thread list on the assumption that SYCL runs the async handler on the waiting thread; it does not promise that. Measured on Windows (oneAPI 2026.1, CPU) with four threads on four queues: 138 of 300 failures lost on failing queues (343 of 600 in another shape) and a clean queue once reported another queue's error. Now `bf_queue_new` gives each queue an error store its handler captures, event handles carry their queue's store, and each wait drains its own queue's. After the fix: 0 foreign errors in 9 runs, 0 of 150 lost single-threaded. Remaining, and not ours: with four threads active about 2 to 5 in 100 errors are not yet posted when the first wait returns; all 66 of 66 missed ones were reported by a later wait on the same queue. So `Ok` from `scope` is not proof the work succeeded; documented on `Queue::scope`. A failing kernel (as opposed to the forced host-task error) was not measured; GPU UNVERIFIED. Found when the Linux oneapi CI job failed once on the in-crate scope test (lost error, then passed on rerun).
- Not shown: that in-order matters for correctness on any device (the CPU device ran an out-of-order queue in order, ROADMAP R3c); any GPU. Level 1/`gemv` and `Dft` are still blocking-only.
- Version number is a placeholder for the PM (stacks after 0.0.11).

## 0.0.11

- `bonefish-sys`: the non-blocking shim layer (R3c step 1, `docs/ASYNC-DESIGN.md`). Every queue is now in-order and has an `async_handler`; new `bf_sgemm_async`/`bf_dgemm_async` (return a `sycl::event*`, take an array of dependency events; only the submission is under the oneMKL lock), `bf_event_wait`, `bf_event_free`, `bf_queue_wait`, `bf_queue_is_in_order`, and a diagnostic `bf_test_async_failure`. Asynchronous errors come back as status 1 through both wait calls. No safe-API change yet (the scoped API is step 2), so no `bonefish` behaviour changes except that its queues are in-order.
- Measured, not assumed: without the `async_handler` an asynchronous failure kills the process (the test fails by exit code 127, mutation-checked); with `in_order` removed the dependent-chain test still passes on the CPU device (15/15), so it has no teeth there and `is_in_order()` is what is pinned. GPU UNVERIFIED.
- `bonefish-sys/tests/mkl_lock.rs` classifies and counts the new functions. ROADMAP: R3c added; R8 gains a second unexplained stall (first run of the new test binary, not reproduced in 40 runs); the tests now carry a 60 s watchdog.
- Version number is a placeholder for the PM (stacks after 0.0.10).

## 0.0.10

- Docs only: `docs/ASYNC-DESIGN.md`, the design note for asynchronous work (scoped API over an unsafe layer, in-order queues, explicit dependency lists). No code change. Version number is a placeholder for the PM; it stacks after #10's 0.0.9.

## 0.0.9

- **Finding: oneMKL is not host-thread-safe in the shipped build, contrary to the oneAPI specification.** With oneAPI 2026.1 on Windows (CPU/OpenCL device), concurrent first use of `gemm` from four threads crashes inside `mkl_sycl_blas.6.dll` (exception `0xC06D007F` or an access violation): 28 of 40 runs of a standalone C++ program with no bonefish code, and 15 of 15 fresh-process runs of the Rust threading tests. On Linux CI (oneAPI 2026.2, OpenCL CPU, ubuntu runner) the same tests hung. SYCL allocation under threads alone was fine (25 of 25).
- `bonefish-sys`: every oneMKL entry point in the shim (all BLAS, all DFT including plan creation and free) now takes one process-wide mutex. With it, the same Rust threading tests pass 15 of 15 (and 20 of 20 earlier) fresh-process runs, the same binary with `BONEFISH_UNSAFE_NO_MKL_LOCK=1` passes 0 of 15. That switch is a diagnostic only, for retesting a newer oneMKL. Cost: oneMKL calls from different threads take turns; SYCL allocation and copies still overlap.
- `bonefish`: `Queue` and `UsmBuffer<T>` are `Send + Sync` (`Rc` became `Arc`). The basis is the SYCL 2020 rule for SYCL calls plus **our lock** for oneMKL calls, not Intel's thread-safety claim. Unverified: any GPU, other oneMKL releases, Linux with 2026.1.
- `Dft` stays neither `Send` nor `Sync` (the oneAPI specification says class-based objects "may not be shared between concurrent host threads unless otherwise specified"), pinned by `compile_fail,E0277` doctests with `Queue` and `UsmBuffer` as the passing control.
- `bonefish-sys/tests/mkl_lock.rs` fails if a oneMKL call bypasses the lock. The shim exports `bf_mkl_lock_acquisitions` (a counter of entries into the lock path); every foreign function declared in `src/lib.rs` must be classified as oneMKL or not (an unclassified one fails the test, so a new function cannot slip through), each oneMKL function must move the counter by exactly one, and the non-oneMKL ones must leave it unchanged (the control). Checked by mutation: switching `nrm2` from `guard_mkl` to `guard` fails it with "bf_snrm2 moved the oneMKL lock counter by 0, not 1"; reverted.
- Docs: `docs/INTEL-REPORT-DRAFT.md` and the reproducer `docs/intel-report/repro.cpp`, a draft report for Intel with versions, numbers and what was not measured. **Not sent**; whether and where to send it is for CireSnave (board).
- OPEN (not explained, not attributed to load): one `safe_api` test process hung with the lock on (see ROADMAP R8).
- Tests (`tests/threads.rs`): a watchdog turns a hang into a named failure; each operation is run alone (allocation, copies, `gemm`, one DFT plan per thread) with a shared queue, at 1, 2 and 4 threads, plus the control of one queue per thread; the threading tests are serialised against each other. CPU/OpenCL device only; GPU UNVERIFIED.

## 0.0.8

- Test: no tracked file may contain a NUL byte (`tests/no_nul_bytes.rs`; files from `git ls-files`; a tracked binary needs an `ALLOWED_BINARY` entry with a reason). Added after a raw NUL in a Rust byte string compiled, passed every check, and made git treat the file as binary. Negative controls: a planted NUL is found at its offset and the `\0` escape is not flagged.
- ROADMAP R3b: records the SYCL 2020 thread-safety text and why `Queue` stays `!Send + !Sync` (see the row).

## 0.0.7

- `bonefish`: the safe API. `Queue` (`DeviceKind`), `UsmBuffer<T>` (Shared/Device/Host; `f32`, `f64`, `Complex<_>`), `blas::gemm` and `Dft` (complex-to-complex, `f32`/`f64`, 1-D and N-D, in/out-of-place, scales). Every extent is bounds-checked in Rust before the device is touched; a buffer from another queue is `QueueMismatch`. Blocking only, so no `Event` yet. `Queue` is `!Send + !Sync` (thread-safety of `sycl::queue` not verified).
- `bonefish-sys`: without oneAPI the same foreign functions exist as failing stand-ins, so `bonefish` compiles either way and `Queue::new` returns `Error::Unavailable`; `BONEFISH_NO_SYCL=1` builds that way on purpose. Fixed a literal NUL byte in the stand-ins' message.
- CPU/OpenCL device only (Windows laptop, Linux CI); GPU UNVERIFIED.

## 0.0.6

- `bonefish-sys`: BLAS level 1 (`axpy scal copy swap dot nrm2 asum iamax`) and `gemv`, single and double precision, in `shim/blas1.cpp`. Tests are generated from one macro for both precisions and include strided access, `iamax` ties, a transposed `gemv` and a rejected `lda`. CPU/OpenCL device only (Windows laptop, Linux CI); GPU UNVERIFIED. Docs: the `sycl:` proposal now states that its witness proves reachability only, never device admission.

## 0.0.5

- `bonefish-sycl-emit::target`: proposed `sycl:` capability-set vocabulary (36 tokens, each with the DPC++ release that first produces it; `intel_gpu_cri` arrives in 2026.2) with its KISS-CLASSIFY-6.8-0014 derivability witness and a named gate (`tests/sycl_target_tokens.rs`); `docs/sycl-namespace-proposal.md`. ROADMAP R7: icpx fast-math accuracy finding with measured flags. A proposal to KISS, not a registered namespace.

## 0.0.4

- New crate `bonefish-sycl-emit`: SYCL/DPC++ `Backend` for `unpopped` 0.34.11 (pinned exactly). v1 scope: contiguous elementwise, f32/f64, single output; everything else is a typed decline. Math is spelled as `sycl::` calls because icpx's default fast model compiles `expf` to a result 1.8e-4 off. Verified by compiling with icpx and running on the CPU/OpenCL device against `unpopped::oracle`; GPU UNVERIFIED. `publish = false`.

## 0.0.3

- `bonefish-sys`: complex-to-complex DFT (`bf_dft_c2c_new`, `bf_dft_compute`, `bf_dft_free`): single and double precision, 1-D and N-D, in-place and out-of-place, forward/backward scales. Shim split into `shim.cpp`, `dft.cpp`, `common.hpp`. CPU/OpenCL device only; GPU UNVERIFIED. Real-domain transforms not yet covered.

## 0.0.2

- `bonefish-sys`: C shim over oneMKL SYCL (queues, USM, column-major sgemm/dgemm), built with `icpx -fsycl` when oneAPI is found; non-required `oneapi-linux` CI job. Measured on CPU/OpenCL devices only (Windows laptop, Linux CI); GPU UNVERIFIED. Both crates stay `publish = false`.

## 0.0.1

- Docs: R1 survey and design note (`docs/SURVEY.md`); ROADMAP R0 done, R1 in review. No code change; stub crate stays `publish = false`.
