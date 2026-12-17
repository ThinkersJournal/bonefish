# bonefish

Rust interface to Intel oneAPI / oneMKL on SYCL devices (`bonefish`, over the `bonefish-sys` C++ shim), plus a SYCL/DPC++ parser (`bonefish-sycl-parse`) and emitter (`bonefish-sycl-emit`) on Unpopped's contract. Measured on CPU/OpenCL devices only; every GPU statement is UNVERIFIED. The crate names `bonefish` and `bonefish-sys` are reserved on crates.io. Status and open work: `ROADMAP.md`.

Licensed under MIT or Apache-2.0, at your option.

## Declined statements

The SYCL emitter targets non-NVIDIA hardware and does not lower NVIDIA-specific operations to hardware operations; it refuses them by name (typed `UnsupportedKernel` error). Declined: async copy / commit / wait, collective barrier-reductions, the mbarrier statements `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `Tcgen05Commit`, `CopyBulk`, and `WgmmaWait`. Not legal advice; detail and limits in `ROADMAP.md` row R13.
