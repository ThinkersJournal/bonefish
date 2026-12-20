// SPDX-License-Identifier: MIT OR Apache-2.0
//! I32/I64 elementwise kernels, generated -> compiled with `icpx -fsycl` -> run on a SYCL CPU device ->
//! compared with `unpopped::oracle`. Edge inputs are the point: signed overflow (wraps in the oracle,
//! UB in plain C++), shift counts at and past the width, negative counts, and negative `Shr`.
//! Skips loudly without icpx unless `BONEFISH_REQUIRE_SYCL=1`. GPU runs are UNVERIFIED.

use std::path::{Path, PathBuf};
use std::process::Command;

use bonefish_sycl_emit::Sycl;
use unpopped::ir::{BinaryOp, OpDef, input};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::{build_plan, generate};
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

fn find_icpx() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "icpx.exe" } else { "icpx" };
    if let Ok(p) = std::env::var("BONEFISH_ICPX") {
        return Some(p.into());
    }
    let mut roots: Vec<PathBuf> = std::env::var("ONEAPI_ROOT")
        .map(|r| vec![r.into()])
        .unwrap_or_default();
    roots.push(if cfg!(windows) {
        r"C:\Program Files (x86)\Intel\oneAPI".into()
    } else {
        "/opt/intel/oneapi".into()
    });
    for root in roots {
        let p = root.join("compiler").join("latest").join("bin").join(exe);
        if p.is_file() {
            return Some(p);
        }
    }
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|d| d.join(exe))
            .find(|p| p.is_file())
    })
}

/// The compiler, or `None` after a loud skip. With `BONEFISH_REQUIRE_SYCL=1` a missing compiler
/// is a failure.
fn toolchain(test: &str) -> Option<PathBuf> {
    let found = find_icpx();
    if found.is_none() {
        assert!(
            std::env::var("BONEFISH_REQUIRE_SYCL").map_or(true, |v| v != "1"),
            "{test}: BONEFISH_REQUIRE_SYCL=1 but icpx was not found"
        );
        eprintln!("SKIP {test}: no icpx (set BONEFISH_ICPX or ONEAPI_ROOT). Nothing was compiled.");
    }
    found
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("bonefish-sycl-e2e")
        .join(format!("{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Variables for running the compiler and the program it builds without `setvars`: the
/// compiler's own `lib` (Intel's math runtime, `libmmd.lib`) for linking, and its `bin` for the
/// SYCL runtime. Prepended, so whatever the shell already set still applies.
fn oneapi_vars(icpx: &Path) -> Vec<(&'static str, std::ffi::OsString)> {
    let Some(root) = icpx.parent().and_then(Path::parent) else {
        return Vec::new();
    };
    let prepend = |var: &str, dir: PathBuf| {
        let mut parts = vec![dir];
        if let Some(old) = std::env::var_os(var) {
            parts.extend(std::env::split_paths(&old));
        }
        std::env::join_paths(parts).expect("path list")
    };
    let mut vars = vec![("PATH", prepend("PATH", root.join("bin")))];
    // Not `LIB` on Windows: setting it would replace the MSVC library paths icpx finds itself
    // (measured: `msvcrt.lib` then goes missing). The link step gets `-L` instead.
    if !cfg!(windows) {
        vars.push((
            "LD_LIBRARY_PATH",
            prepend("LD_LIBRARY_PATH", root.join("lib")),
        ));
    }
    vars
}

/// Wall-time caps, so a stuck child can never hold a build slot: the compile (icpx) and the run of the
/// kernel executable each get this long. Measured on the CPU device: a whole compile is under a minute.
const COMPILE_CAP: std::time::Duration = std::time::Duration::from_secs(300);
const RUN_CAP: std::time::Duration = std::time::Duration::from_secs(120);

/// `Command::output` with a deadline: the child is killed and an error returned once `cap` passes.
fn output_within(
    cmd: &mut Command,
    cap: std::time::Duration,
    what: &str,
) -> Result<std::process::Output, String> {
    use std::io::Read;
    use std::process::Stdio;
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {what}: {e}"))?;
    let mut so = child.stdout.take().expect("piped stdout");
    let mut se = child.stderr.take().expect("piped stderr");
    let to = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = so.read_to_end(&mut v);
        v
    });
    let te = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = se.read_to_end(&mut v);
        v
    });
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().map_err(|e| format!("wait {what}: {e}"))? {
            break s;
        }
        if start.elapsed() > cap {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "{what} exceeded its {}s cap and was killed",
                cap.as_secs()
            ));
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    Ok(std::process::Output {
        status,
        stdout: to.join().unwrap_or_default(),
        stderr: te.join().unwrap_or_default(),
    })
}

fn compile_and_run(icpx: &Path, dir: &Path, src: &str) -> Result<(i32, Vec<i128>), String> {
    let vars = oneapi_vars(icpx);
    let cpp = dir.join("k.cpp");
    let exe = dir.join(if cfg!(windows) { "k.exe" } else { "k" });
    std::fs::write(&cpp, src).map_err(|e| format!("write: {e}"))?;
    let out = output_within(
        Command::new(icpx)
            .envs(vars.iter().map(|(k, v)| (*k, v)))
            .args(["-fsycl", "-O2", "-o"])
            .arg(&exe)
            .arg(&cpp)
            .args(icpx.parent().and_then(Path::parent).map(|r| {
                let mut flag = std::ffi::OsString::from("-L");
                flag.push(r.join("lib"));
                flag
            })),
        COMPILE_CAP,
        "icpx",
    )?;
    if !out.status.success() {
        return Err(format!(
            "icpx failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let run = output_within(
        Command::new(&exe).envs(vars.iter().map(|(k, v)| (*k, v))),
        RUN_CAP,
        "kernel exe",
    )?;
    if !run.status.success() {
        return Err(format!(
            "kernel exe exited {:?}\n{}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&run.stdout);
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let rc_line = lines.next().ok_or("no output")?;
    let rc: i32 = rc_line
        .trim()
        .strip_prefix("rc=")
        .ok_or_else(|| format!("first line was {rc_line:?}, expected rc=N"))?
        .parse()
        .map_err(|e| format!("bad rc: {e}"))?;
    let vals = lines
        .map(|l| {
            l.trim()
                .parse::<i128>()
                .map_err(|e| format!("unparseable element {l:?}: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((rc, vals))
}

fn harness(src: &str, name: &str, ty: &str, inputs: &[Vec<i64>]) -> String {
    let n = inputs[0].len();
    let mut s = String::from(src);
    s.push_str("\n#include <cstdio>\n\nint main() {\n  sycl::queue q{sycl::cpu_selector_v};\n");
    s.push_str(&format!(
        "  {ty}* out = sycl::malloc_shared<{ty}>({n}, q);\n"
    ));
    for (i, data) in inputs.iter().enumerate() {
        s.push_str(&format!(
            "  {ty}* in{i} = sycl::malloc_shared<{ty}>({n}, q);\n"
        ));
        for (j, v) in data.iter().enumerate() {
            // `LL` literal, cast: -9223372036854775808 has no direct literal, so build it as -MAX - 1.
            s.push_str(
                &format!("  in{i}[{j}] = ({ty})({v}LL + 0LL);\n")
                    .replace("-9223372036854775808LL", "(-9223372036854775807LL - 1)"),
            );
        }
    }
    // Sentinel: a value no case below produces (0x5A5A...), so a kernel that never writes is NEVER-WROTE.
    s.push_str(&format!(
        "  for (int i = 0; i < {n}; ++i) out[i] = ({ty})0x5A5A5A5A;\n"
    ));
    let args: Vec<String> = (0..inputs.len()).map(|i| format!("in{i}")).collect();
    s.push_str(&format!(
        "  int rc = {name}(&q, {}, out, {n});\n  printf(\"rc=%d\\n\", rc);\n",
        args.join(", ")
    ));
    s.push_str(&format!(
        "  for (int i = 0; i < {n}; ++i) printf(\"%lld\\n\", (long long)out[i]);\n  return 0;\n}}\n"
    ));
    s
}

fn run(
    icpx: &Path,
    tag: &str,
    op: &OpDef,
    dt: ElementKind,
    inputs: &[Vec<i64>],
) -> (Vec<i128>, Vec<i128>) {
    let n = inputs[0].len() as i64;
    let d = OperandDesc::new(1, &[n], &[1], dt, 256);
    let mut operands = vec![d; inputs.len()];
    operands.push(d);
    let key = structure_key(OpCategory::BinaryElementwise, &operands, ArchSku::Sm89);
    let kernel = generate(op, &key, &Sycl);
    let ty = match dt {
        ElementKind::I64 => "long long",
        ElementKind::I8 => "signed char",
        ElementKind::U8 => "unsigned char",
        ElementKind::I16 => "short",
        ElementKind::U16 => "unsigned short",
        _ => "int",
    };
    let src = harness(&kernel.source, &kernel.name, ty, inputs);
    let (rc, actual) =
        compile_and_run(icpx, &scratch(tag), &src).unwrap_or_else(|e| panic!("{tag}: {e}"));
    assert_eq!(rc, 0, "{tag}: kernel status");
    let plan = build_plan(op, &key);
    let bufs: Vec<TypedBuffer> = inputs
        .iter()
        .map(|d| match dt {
            ElementKind::I64 => TypedBuffer::from_i64(&[n], d),
            ElementKind::I8 | ElementKind::U8 | ElementKind::I16 | ElementKind::U16 => {
                // Little-endian bytes of each value reduced to the dtype's width.
                let w = if matches!(dt, ElementKind::I8 | ElementKind::U8) {
                    1
                } else {
                    2
                };
                let bytes: Vec<u8> = d
                    .iter()
                    .flat_map(|v| v.to_le_bytes()[..w].to_vec())
                    .collect();
                TypedBuffer::new(dt, vec![n], vec![1], bytes)
            }
            _ => TypedBuffer::from_i32(&[n], &d.iter().map(|v| *v as i32).collect::<Vec<_>>()),
        })
        .collect();
    let want = evaluate(&plan, &operands, &bufs, &[])
        .into_iter()
        .next()
        .unwrap()
        .to_i128_vec();
    (actual, want)
}

fn i32_edges() -> (Vec<i64>, Vec<i64>) {
    let (mn, mx) = (i32::MIN as i64, i32::MAX as i64);
    (
        vec![mx, mn, mn, 7, -8, -8, 1, 1, -1, 123456789, 5],
        vec![1, -1, mn, 3, 1, 33, 31, 32, 63, -7, 0],
    )
}

fn small_edges(bits: u32) -> (Vec<i64>, Vec<i64>) {
    // Wrap, sign and shift-count edges for an 8 or 16 bit dtype: counts at and past the width.
    let (mx, mn) = ((1i64 << (bits - 1)) - 1, -(1i64 << (bits - 1)));
    let w = i64::from(bits);
    (
        vec![mx, mn, mn, 7, -8, -8, 1, 1, -1, 100, 5, 0xAB],
        vec![1, -1, mn, 3, 1, w + 1, w - 1, w, 2 * w - 1, -7, 0, 4],
    )
}

fn i64_edges() -> (Vec<i64>, Vec<i64>) {
    let (mn, mx) = (i64::MIN, i64::MAX);
    (
        vec![mx, mn, mn, 7, -8, -8, 1, 1, -1, 1 << 40, 5],
        vec![1, -1, mn, 3, 1, 65, 63, 64, 127, -7, 0],
    )
}

#[test]
fn int_ops_match_the_oracle_on_wrap_and_shift_edges() {
    let Some(icpx) = toolchain("int_ops") else {
        return;
    };
    for (dt, (a, b)) in [
        (ElementKind::I32, i32_edges()),
        (ElementKind::I64, i64_edges()),
        (ElementKind::I8, small_edges(8)),
        (ElementKind::U8, small_edges(8)),
        (ElementKind::I16, small_edges(16)),
        (ElementKind::U16, small_edges(16)),
    ] {
        let one = |name: &str, f: &dyn Fn() -> unpopped::ir::Expr| {
            OpDef::elementwise(name, 2, &[dt], f())
        };
        let cases: Vec<(&str, OpDef)> = vec![
            ("add", one("add", &|| input(0) + input(1))),
            ("sub", one("sub", &|| input(0) - input(1))),
            ("mul", one("mul", &|| input(0) * input(1))),
            (
                "and",
                one("and", &|| input(0).binary(BinaryOp::BitAnd, input(1))),
            ),
            (
                "or",
                one("or", &|| input(0).binary(BinaryOp::BitOr, input(1))),
            ),
            (
                "xor",
                one("xor", &|| input(0).binary(BinaryOp::BitXor, input(1))),
            ),
            (
                "shl",
                one("shl", &|| input(0).binary(BinaryOp::Shl, input(1))),
            ),
            (
                "shr",
                one("shr", &|| input(0).binary(BinaryOp::Shr, input(1))),
            ),
        ];
        for (name, op) in cases {
            let tag = format!("{name}_{dt:?}");
            let (got, want) = run(&icpx, &tag, &op, dt, &[a.clone(), b.clone()]);
            assert_eq!(got, want, "{tag}: device vs oracle (inputs {a:?} / {b:?})");
        }
    }
}
