//! Test code shared by the C interface's tests: the library and the
//! programs built for this test's profile, an instance file in a scratch
//! directory, a run of the C driver, and what the crate's entry point gives
//! for the same arguments.

use std::collections::HashMap;
use std::env::consts::{DLL_PREFIX, DLL_SUFFIX, EXE_SUFFIX};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use grobx::{CheckerMode, Error, MonomialOrder, Outcome, Params, Stop, Threads};
use grobxc::*;

/// The directory of `grobx.h`.
pub const HEADER_DIR: &str = env!("CARGO_MANIFEST_DIR");
/// The C and C++ programs of the test code.
pub const PROGRAMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/programs");
/// The C compiler. On Windows clang takes the flags cc takes and links
/// against the C runtime of Visual Studio.
pub const CC: &str = if cfg!(windows) { "clang" } else { "cc" };
/// The C++ compiler.
pub const CXX: &str = if cfg!(windows) { "clang++" } else { "c++" };
/// The warnings every C and C++ file of the test code is compiled with,
/// each an error.
pub const WARNINGS: [&str; 4] = ["-Wall", "-Wextra", "-Werror", "-pedantic"];

/// The file of the C interface's library: `libgrobxc.so`,
/// `libgrobxc.dylib`, or `grobxc.dll`.
pub fn lib_file() -> String {
    format!("{DLL_PREFIX}grobxc{DLL_SUFFIX}")
}

// blocks-at-once-row-work.11 design-checked -- the suite builds the library by a cargo build of the C interface for its own profile and takes the file cargo puts in the profile's directory, the directory under the target directory that holds the test binary at any depth, not the file beside the test binary, where cargo 1.100.0's layout of build/<package>/<hash>/out/ leaves none (log 0239-1)
/// The directory of the library: the test's profile directory, into which
/// a cargo build of the C interface, run once by the suite, puts the
/// cdylib.
pub fn lib_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let exe = std::env::current_exe().unwrap();
        let target = Path::new(env!("CARGO_TARGET_TMPDIR")).parent().unwrap();
        let below = exe.strip_prefix(target).unwrap();
        let dir = target.join(below.components().next().unwrap());
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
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
                "grobx-c",
                "--manifest-path",
            ])
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../Cargo.toml"))
            .arg("--target-dir")
            .arg(target)
            .status()
            .expect("cargo runs");
        assert!(status.success(), "the library does not build: {status}");
        let file = lib_file();
        assert!(
            dir.join(&file).is_file(),
            "{dir}/{file}",
            dir = dir.display()
        );
        dir
    })
}

/// The directory the programs are built in. On Windows it holds a copy of
/// the library, which a program finds beside itself, copied before the
/// first program runs: Windows refuses to overwrite a loaded library.
fn programs_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("c-programs");
        fs::create_dir_all(&dir).unwrap();
        #[cfg(windows)]
        {
            let file = lib_file();
            fs::copy(lib_dir().join(&file), dir.join(&file))
                .unwrap_or_else(|e| panic!("{file}: {e}"));
        }
        dir
    })
}

/// The program `programs/<file>`, compiled once per run against
/// `grobx.h` and linked against the library: a `.c` file by `CC`, a
/// `.cpp` file by `CXX`, every warning an error.
pub fn program(file: &str) -> PathBuf {
    static BUILT: OnceLock<Mutex<HashMap<String, PathBuf>>> = OnceLock::new();
    let mut built = BUILT.get_or_init(Default::default).lock().unwrap();
    if let Some(exe) = built.get(file) {
        return exe.clone();
    }
    let lib = lib_dir();
    let dir = programs_dir();
    let (stem, cpp) = match file.strip_suffix(".cpp") {
        Some(stem) => (stem, true),
        None => (file.strip_suffix(".c").expect("a .c or .cpp file"), false),
    };
    let exe = dir.join(format!("{stem}{EXE_SUFFIX}"));
    let compiler = if cpp { CXX } else { CC };
    let mut cmd = Command::new(compiler);
    if cpp {
        cmd.args(["-std=c++17"]);
    } else {
        cmd.args(["-std=c11"]);
        #[cfg(unix)]
        cmd.arg("-pthread");
    }
    cmd.args(WARNINGS)
        .args(["-I", HEADER_DIR])
        .arg(Path::new(PROGRAMS).join(file));
    // c-suite-library-path.1 design-checked -- the program links the library by its file in deps/ and records that path, so the loader opens it and searches no directory, not -L and -l with a DT_RPATH that the loader searches before LD_LIBRARY_PATH (log 0119-1)
    // c-suite-library-path.2 design-checked -- the program's link fixes the library it loads, not LD_LIBRARY_PATH removed from each program the suite starts (not measured)
    // c-suite-library-path.3 design-checked -- the rpath stays beside the path on every unix, not dropped where the path makes it unread (not measured)
    #[cfg(unix)]
    cmd.arg(lib.join(lib_file()))
        .arg(format!("-Wl,-rpath,{lib}", lib = lib.display()));
    // The C runtime of Visual Studio deprecates strdup and fopen, among
    // others, in favour of its own names. The program links against the
    // library's import library, which cargo writes beside the DLL.
    #[cfg(windows)]
    cmd.args(["-D_CRT_SECURE_NO_WARNINGS", "-D_CRT_NONSTDC_NO_DEPRECATE"])
        .arg(lib.join(format!("{file}.lib", file = lib_file())));
    cmd.arg("-o").arg(&exe);
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("{compiler} does not run ({e}): the test code needs it"));
    assert!(
        out.status.success(),
        "{file} does not compile: {status}\n{stderr}",
        status = out.status,
        stderr = String::from_utf8_lossy(&out.stderr)
    );
    built.insert(file.to_string(), exe.clone());
    exe
}

/// Runs `exe` with `args` and fails where it does not exit 0.
pub fn run(exe: &Path, args: &[String]) -> Output {
    run_command(Command::new(exe).args(args))
}

/// Runs `cmd` and fails where it does not exit 0.
pub fn run_command(cmd: &mut Command) -> Output {
    let out = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(
        out.status.success(),
        "{cmd:?}: {status}\n--- stdout\n{stdout}\n--- stderr\n{stderr}",
        status = out.status,
        stdout = String::from_utf8_lossy(&out.stdout),
        stderr = String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// A directory of this test's own, empty, under cargo's scratch directory.
pub fn scratch(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("c").join(test);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The file `instance.ms` in `dir`, holding `text`.
pub fn write_instance(dir: &Path, text: &str) -> PathBuf {
    let file = dir.join("instance.ms");
    fs::write(&file, text).unwrap();
    file
}

/// When the driver raises the cancel flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Raise {
    /// No flag.
    None,
    /// A flag that is never raised.
    Never,
    /// Raised before the call.
    Before,
    /// Raised by a thread of its own after this many milliseconds.
    After(u64),
}

/// The driver's arguments, and the `Params` they stand for.
#[derive(Clone, Debug)]
pub struct Args {
    pub order: MonomialOrder,
    pub threads: usize,
    pub seed: u64,
    pub deadline: Option<u64>,
    pub memory: Option<u64>,
    pub checker: Option<CheckerMode>,
    pub cofactors: bool,
    pub cancel: Raise,
}

impl Args {
    /// `order`, one thread, and `seed`, nothing else.
    pub fn new(order: MonomialOrder, seed: u64) -> Args {
        Args {
            order,
            threads: 1,
            seed,
            deadline: None,
            memory: None,
            checker: None,
            cofactors: false,
            cancel: Raise::None,
        }
    }

    /// The crate's parameters for these arguments, and a flag raised before
    /// the call where the driver raises one before.
    pub fn params(&self) -> Params {
        let threads = match std::num::NonZeroUsize::new(self.threads) {
            None => Threads::All,
            Some(n) => Threads::Count(n),
        };
        let mut params = Params::new(self.order.clone(), threads, self.seed);
        params.options.deadline = self.deadline.map(Duration::from_millis);
        params.options.memory = self.memory;
        params.options.checker = self.checker;
        params.options.cofactors = self.cofactors;
        match self.cancel {
            Raise::Before => {
                let cancel = grobx::Cancel::new();
                cancel.set();
                params.options.cancel = Some(cancel);
            }
            Raise::None | Raise::Never | Raise::After(_) => {}
        }
        params
    }

    /// The driver's arguments for the instance file `instance` and the
    /// out dir `out`: the order as its `GROBX_*` value and the block sizes
    /// joined by commas, `-` for an order without blocks.
    pub fn argv(&self, instance: &Path, out: &Path) -> Vec<String> {
        let or_dash = |v: Option<u64>| v.map_or("-".to_string(), |v| v.to_string());
        let (order, blocks) = match &self.order {
            MonomialOrder::Grevlex => (GROBX_GREVLEX, "-".to_string()),
            MonomialOrder::Deglex => (GROBX_DEGLEX, "-".to_string()),
            MonomialOrder::Lex => (GROBX_LEX, "-".to_string()),
            MonomialOrder::Block(sizes) => (
                GROBX_BLOCK,
                sizes
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        };
        vec![
            instance.display().to_string(),
            order.to_string(),
            blocks,
            self.threads.to_string(),
            self.seed.to_string(),
            or_dash(self.deadline),
            or_dash(self.memory),
            match self.checker {
                None => "-".to_string(),
                Some(CheckerMode::Exact) => "0".to_string(),
                Some(CheckerMode::Bounded(bound)) => format!("{error:e}", error = bound.error()),
            },
            if self.cofactors { "1" } else { "0" }.to_string(),
            match self.cancel {
                Raise::None => "-".to_string(),
                Raise::Never => "never".to_string(),
                Raise::Before => "set".to_string(),
                Raise::After(ms) => ms.to_string(),
            },
            out.display().to_string(),
        ]
    }
}

/// What a call through the C interface handed back, or what the crate's
/// call gives as the library maps it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Driven {
    pub status: i32,
    pub stopped: i32,
    pub basis: Option<String>,
    pub cofactors: Option<String>,
    pub flaw: Option<String>,
    pub error: Option<String>,
}

/// The driver's run on `text` with `args`, in the scratch directory
/// `dir`: what it handed back, and `grobx_version()`.
pub fn drive(dir: &Path, text: &str, args: &Args) -> (Driven, String) {
    let instance = write_instance(dir, text);
    let out = dir.join("out");
    let _ = fs::remove_dir_all(&out);
    fs::create_dir_all(&out).unwrap();
    let ran = run(&program("driver.c"), &args.argv(&instance, &out));
    let stdout = String::from_utf8(ran.stdout).unwrap();
    let line = |key: &str| -> String {
        stdout
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{key} ")))
            .unwrap_or_else(|| panic!("no line {key}: {stdout}"))
            .to_string()
    };
    let file = |name: &str| fs::read_to_string(out.join(name)).ok();
    let driven = Driven {
        status: line("status").parse().unwrap(),
        stopped: line("stopped").parse().unwrap(),
        basis: file("basis"),
        cofactors: file("cofactors"),
        flaw: file("flaw"),
        error: file("error"),
    };
    (driven, line("version"))
}

/// What the C interface hands back where the crate's call returns `got`.
pub fn mapped(got: Result<Outcome, Error>) -> Driven {
    let none = |status: i32, error: String| Driven {
        status,
        stopped: GROBX_STOP_NONE,
        basis: None,
        cofactors: None,
        flaw: None,
        error: Some(error),
    };
    match got {
        Ok(o) => Driven {
            status: GROBX_OK,
            stopped: GROBX_STOP_NONE,
            basis: Some(o.basis),
            cofactors: o.cofactors,
            flaw: None,
            error: None,
        },
        Err(Error::Stopped { stop, .. }) => {
            let message = format!("the call stopped at its {name}", name = stop.name());
            let stopped = match stop {
                Stop::Deadline => GROBX_STOP_DEADLINE,
                Stop::Cancel => GROBX_STOP_CANCEL,
                Stop::Memory => GROBX_STOP_MEMORY,
            };
            Driven {
                stopped,
                ..none(GROBX_STOPPED, message)
            }
        }
        Err(Error::Rejected { flaw, .. }) => {
            let message = format!("the checker rejected the basis: {flaw}");
            Driven {
                flaw: Some(flaw),
                ..none(GROBX_REJECTED, message)
            }
        }
        Err(e) => {
            let status = match e {
                Error::Syntax { .. } => GROBX_SYNTAX,
                Error::UnknownVariable { .. } => GROBX_UNKNOWN_VARIABLE,
                Error::RepeatedVariable { .. } => GROBX_REPEATED_VARIABLE,
                Error::Characteristic { .. } => GROBX_CHARACTERISTIC,
                Error::Overflow { .. } => GROBX_OVERFLOW,
                Error::Size => GROBX_SIZE,
                Error::NoInverse { .. } => GROBX_NO_INVERSE,
                Error::Order { .. } => GROBX_ORDER,
                Error::Memory => GROBX_MEMORY,
                Error::Drops { .. } => GROBX_DROPS,
                Error::NotBuilt { .. } => GROBX_NOT_BUILT,
                Error::Unsupported { .. } => GROBX_UNSUPPORTED,
                Error::Threads => GROBX_THREADS,
                _ => GROBX_ERROR,
            };
            none(status, e.to_string())
        }
    }
}

/// What the crate's entry point gives for `text` with `args`, as the C
/// interface hands it back.
pub fn expected(text: &str, args: &Args) -> Driven {
    mapped(grobx::groebner(text, &args.params()))
}

/// Runs the driver on `text` with `args` and asserts that it hands back
/// what the crate gives. Returns what it handed back.
pub fn assert_matches(name: &str, text: &str, args: &Args) -> Driven {
    let dir = scratch(name);
    let (got, _) = drive(&dir, text, args);
    let want = expected(text, args);
    assert_eq!(got, want, "{name}: {args:?}");
    got
}
