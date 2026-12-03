//! The item's test code: the Python module end to end. The test builds the
//! extension in this test's profile, into the target directory this test
//! was built in, copies the library as `MODULE` into a scratch directory,
//! and runs `PYTHON` on scripts that import it. Where `PYTHON` does not
//! run, the test fails.

use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use grobx_core::VERSION;

use crate::systems::dense;

/// The interpreter the scripts run under.
const PYTHON: &str = if cfg!(windows) { "python" } else { "python3" };
/// The file the module is imported from. Python on Windows imports an
/// extension module from a `.pyd` file alone.
const MODULE: &str = if cfg!(windows) {
    "grobx.pyd"
} else {
    "grobx.so"
};

// blocks-at-once-row-work.12 design-checked -- the profile directory is the directory under the target directory, CARGO_TARGET_TMPDIR's parent, that holds the test binary at any depth, not the test binary's directory's parent, which cargo 1.100.0's layout of build/<package>/<hash>/out/ makes the package's directory (log 0239-1)
/// The profile directory this test was built in: the directory under the
/// target directory that holds the test binary.
fn profile_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).parent().unwrap();
    let below = exe.strip_prefix(target).unwrap();
    target.join(below.components().next().unwrap())
}

/// The directory `MODULE` is imported from.
fn module_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let profile_dir = profile_dir();
        let target = profile_dir.parent().unwrap();
        let name = profile_dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        // Cargo builds the profile dev into debug/.
        let profile = if name == "debug" {
            "dev".to_string()
        } else {
            name
        };
        let status = Command::new(env!("CARGO"))
            .args([
                "build",
                "--offline",
                "--profile",
                &profile,
                "-p",
                "grobx-python",
                "--manifest-path",
            ])
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.toml"))
            .arg("--target-dir")
            .arg(target)
            .status()
            .expect("cargo runs");
        assert!(status.success(), "the extension does not build: {status}");
        let built = profile_dir.join(format!("{DLL_PREFIX}grobx{DLL_SUFFIX}"));
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("python-module");
        fs::create_dir_all(&dir).unwrap();
        fs::copy(&built, dir.join(MODULE))
            .unwrap_or_else(|e| panic!("{built}: {e}", built = built.display()));
        dir
    })
}

/// Runs `script` under `PYTHON` with the module importable; fails with
/// its output where it fails.
pub(crate) fn python(script: &str) {
    let out = Command::new(PYTHON)
        .arg("-c")
        .arg(script)
        .env("PYTHONPATH", module_dir())
        .output()
        .unwrap_or_else(|e| panic!("{PYTHON} does not run: {e}"));
    assert!(
        out.status.success(),
        "the script failed: {status}\n--- stdout\n{stdout}\n--- stderr\n{stderr}",
        status = out.status,
        stdout = String::from_utf8_lossy(&out.stdout),
        stderr = String::from_utf8_lossy(&out.stderr)
    );
}

const PRELUDE: &str = r#"
import os, threading, time
import grobx
TINY = "x,y\n65521\nx^2+y,\nx*y+1\n"
def raises(kind, f):
    try:
        f()
    except kind as e:
        return e
    raise AssertionError(f"no {kind.__name__}")
"#;

pub(crate) fn run(body: &str) {
    run_with(&[], body);
}

/// As `run`, each `(name, text)` of `texts` bound to the Python variable
/// `name` before `body`. A text is ASCII with no control character but a
/// tab, a line feed, and a carriage return, whose escapes in Rust's `{:?}`
/// are Python's; the function asserts the ASCII alone.
pub(crate) fn run_with(texts: &[(&str, &str)], body: &str) {
    let mut bound = String::new();
    for (name, text) in texts {
        assert!(text.is_ascii(), "{name}: not ASCII");
        bound.push_str(&format!("{name} = {text:?}\n"));
    }
    python(&format!("{PRELUDE}\n{bound}{body}"));
}

// python-report-temp-dir.2 design-checked -- the suite's scratch stands once, here beside python and run_with, not in text_copy_peak.rs with call_report.rs taking it from there (not measured)
// python-report-temp-dir.3 design-checked -- each test's directory is python/<test> under cargo's scratch directory, as the CLI's suite keeps cli/ and the C interface's c/, not a directory per test file at its top (not measured)
/// A directory of this test's own, empty, under cargo's scratch directory.
pub(crate) fn scratch(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("python")
        .join(test);
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The call `bin/measure.py` makes, and its result.
#[test]
fn the_measured_call() {
    run(r#"
r = grobx.groebner(TINY, order="grevlex", threads=1, seed=0)
assert r.basis == "[y^2+65520*x,\nx*y+1,\nx^2+y]:\n", repr(r.basis)
assert r.cofactors is None
fields = {name for name in dir(r) if not name.startswith("_")}
assert fields == {"basis", "cofactors", "report", "sink_error", "seed"}, fields
r = grobx.groebner(TINY, order="grevlex", threads=0, seed=2**64 - 1)
assert r.basis.startswith("[y^2")
"#);
}

#[test]
fn keywords_and_their_defaults() {
    run(r#"
r = grobx.groebner(TINY)
assert r.basis == grobx.groebner(TINY, order="grevlex", threads=0, seed=r.seed).basis, repr(r.basis)
assert grobx.groebner(TINY).seed != r.seed, r.seed
assert grobx.groebner(TINY, seed=7).seed == 7
assert grobx.groebner(TINY, seed=2**64 - 1).seed == 2**64 - 1
raises(TypeError, lambda: grobx.groebner(TINY, "grevlex", 1, 1))
raises(Exception, lambda: grobx.groebner(TINY, order="grevlex", threads=1, seed=-1))
raises(Exception, lambda: grobx.groebner(TINY, order="grevlex", threads=1, seed=2**64))
"#);
}

#[test]
fn errors_are_grobx_error() {
    run(r#"
assert issubclass(grobx.Error, Exception) and not issubclass(grobx.Error, ValueError)
assert issubclass(grobx.Invalid, grobx.Error) and issubclass(grobx.Invalid, ValueError)
for kind in (grobx.Stopped, grobx.Rejected):
    assert issubclass(kind, grobx.Error) and not issubclass(kind, ValueError), kind
raises(grobx.Invalid, lambda: grobx.groebner("x\n7\nx+y\n", order="grevlex", threads=1, seed=1))
raises(grobx.Invalid, lambda: grobx.groebner(TINY, order="degneglex", threads=1, seed=1))
raises(grobx.Invalid, lambda: grobx.groebner("x\n4\nx\n", order="grevlex", threads=1, seed=1))
for checker in [1, 1.0, -0.5, float("nan"), 4294967295]:
    raises(grobx.Invalid, lambda: grobx.groebner(TINY, order="grevlex", threads=1, seed=1, checker=checker))
for checker in [True, "exact", "0", "sometimes"]:
    raises(TypeError, lambda: grobx.groebner(TINY, order="grevlex", threads=1, seed=1, checker=checker))
"#);
}

#[test]
fn cofactors_and_the_checker() {
    run_with(
        &[("DENSE", &dense(3, 3, 65521, 1))],
        r#"
r = grobx.groebner(TINY, order="grevlex", threads=1, seed=1, cofactors=True)
assert r.cofactors.startswith("[[") and r.cofactors.endswith("]:\n"), repr(r.cofactors)
plain = grobx.groebner(DENSE, order="grevlex", threads=1, seed=1).basis
for checker in [0, 0.0, 1e-20, 0.5]:
    r = grobx.groebner(DENSE, order="grevlex", threads=1, seed=1, checker=checker)
    assert r.basis == plain, checker
    assert r.cofactors is None
drawn = grobx.groebner(DENSE, order="grevlex", threads=1, seed=1)
exact = grobx.groebner(DENSE, order="grevlex", threads=1, seed=1, exact_reduction=True, report=True)
assert exact.basis == drawn.basis
assert "reduce-by=exact-reduction" in exact.report, exact.report
"#,
    );
}

/// The bounds stop calls on `LONG`, `dense(8, 3, 65521, 1)`, which runs
/// for seconds without them, and so does a Ctrl-C, after which the call
/// raises `KeyboardInterrupt`. Bounds that are not reached leave the basis
/// of `MID` as the call without them gives it.
#[test]
fn every_bound_stops_the_run() {
    run_with(
        &[
            ("MID", &dense(4, 3, 65521, 1)),
            ("LONG", &dense(8, 3, 65521, 1)),
        ],
        r#"
e = raises(grobx.Stopped, lambda: grobx.groebner(LONG, order="grevlex", threads=1, seed=1, deadline=0))
assert e.stopped == "deadline", e.stopped
e = raises(grobx.Stopped, lambda: grobx.groebner(LONG, order="grevlex", threads=1, seed=1, memory=1))
assert e.stopped == "memory", e.stopped
cancel = grobx.Cancel()
assert not cancel.is_set()
cancel.set()
assert cancel.is_set()
e = raises(grobx.Stopped, lambda: grobx.groebner(LONG, order="grevlex", threads=1, seed=1, cancel=cancel))
assert e.stopped == "cancel", e.stopped
cancel = grobx.Cancel()
timer = threading.Timer(0.1, cancel.set)
start = time.monotonic()
timer.start()
e = raises(grobx.Stopped, lambda: grobx.groebner(LONG, order="grevlex", threads=1, seed=1, cancel=cancel))
timer.join()
assert e.stopped == "cancel", e.stopped
assert time.monotonic() - start < 10, time.monotonic() - start
# Windows's os.kill ends the process at SIGINT, where elsewhere it is a Ctrl-C.
if os.name != "nt":
    import signal
    timer = threading.Timer(0.1, os.kill, (os.getpid(), signal.SIGINT))
    start = time.monotonic()
    timer.start()
    raises(KeyboardInterrupt, lambda: grobx.groebner(LONG, order="grevlex", threads=1, seed=1))
    timer.join()
    assert time.monotonic() - start < 10, time.monotonic() - start
r = grobx.groebner(MID, order="grevlex", threads=1, seed=1, deadline=3_600_000, memory=2**40, cancel=grobx.Cancel())
assert r.basis == grobx.groebner(MID, order="grevlex", threads=1, seed=1).basis
"#,
    );
}

/// `groebner` on polynomials where python-flint is not installed: its
/// refusals before flint is loaded, which leave flint unimported, and a
/// stand-in flint whose libflint does not open, which every call on its
/// types raises as `grobx.Error`. `grobx/python/flint/test_flint.py` tests
/// it on python-flint.
#[test]
fn polynomials_without_python_flint() {
    run(r#"
import sys, types
raises(TypeError, lambda: grobx.groebner([]))
raises(TypeError, lambda: grobx.groebner(iter(())))
raises(TypeError, lambda: grobx.groebner([1]))
raises(TypeError, lambda: grobx.groebner(7))
assert "flint" not in sys.modules
flint = types.ModuleType("flint")
flint.__file__ = "/nonexistent/flint/__init__.py"
flint.__version__ = "0"
class nmod_mpoly: pass
class fmpq_mpoly: pass
flint.nmod_mpoly, flint.fmpq_mpoly = nmod_mpoly, fmpq_mpoly
flint.types = types.ModuleType("flint.types")
flint.types.nmod_mpoly = types.ModuleType("flint.types.nmod_mpoly")
flint.types.nmod_mpoly.__file__ = "/nonexistent/flint/types/nmod_mpoly.so"
sys.modules.update({"flint": flint, "flint.types": flint.types, "flint.types.nmod_mpoly": flint.types.nmod_mpoly})
for _ in range(2):
    for kind in (nmod_mpoly, fmpq_mpoly):
        e = raises(grobx.Error, lambda: grobx.groebner([kind()]))
        assert "libflint does not open" in str(e), e
raises(TypeError, lambda: grobx.groebner([1]))
"#);
}

/// `groebner` where its input is not SymPy's: it imports no SymPy, a module
/// named sympy that is not SymPy takes no input from the other paths, and
/// `gens` and `modulus` are refused. `grobx/python/sympy/test_sympy.py`
/// tests it on SymPy.
#[test]
fn polynomials_without_sympy() {
    run(r#"
import sys, types
text = "x\n7\nx\n"
raises(grobx.Invalid, lambda: grobx.groebner(text, gens=("x",)))
raises(grobx.Invalid, lambda: grobx.groebner(text, modulus=7))
raises(grobx.Invalid, lambda: grobx.groebner([1], gens=("x",)))
raises(grobx.Invalid, lambda: grobx.groebner([1], modulus=7))
raises(TypeError, lambda: grobx.groebner([], modulus=7))
raises(TypeError, lambda: grobx.groebner([1]))
grobx.groebner(text)
assert "sympy" not in sys.modules
sys.modules["sympy"] = types.ModuleType("sympy")
raises(TypeError, lambda: grobx.groebner([1]))
"#);
}

#[test]
fn the_version_is_the_crates() {
    run(&format!(
        "assert grobx.__version__ == {VERSION:?}, grobx.__version__"
    ));
}
