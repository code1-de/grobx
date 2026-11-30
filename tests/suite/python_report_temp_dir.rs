//! python-report-temp-dir, the item's test code: no source of the workspace
//! names the system's temporary directory, so that the test command leaves
//! no file of its own outside the workspace's target directory
//! (`iterations/0218-python-report-temp-dir/plan.md`, _Test code_, 1 and
//! 2).

use crate::common::sources::{Source, lex, workspace_sources};

// python-report-temp-dir.6 design-checked -- the scan leaves out its own file, whose literals name what it looks for, not the names put together from pieces at run time (not measured)
/// The file the scan leaves out: its literals name what the scan looks for
/// and write out the sources test 1 reads.
const THIS_FILE: &str = "tests/suite/python_report_temp_dir.rs";

/// The names of the system's temporary directory: Python's module, Rust's
/// function `std::env::temp_dir`, the directory's path, and the variable
/// that moves it.
const NAMES: [&str; 4] = ["tempfile", "temp_dir(", "/tmp", "TMPDIR"];

/// The variable of cargo's scratch directory, whose name holds `TMPDIR`.
const CARGO_SCRATCH: &str = "CARGO_TARGET_TMPDIR";

// python-report-temp-dir.4 design-checked -- the item's test code is a scan of the workspace's sources for the names of the system's temporary directory, not a test that lists /tmp/ around the others nor TMPDIR set for each Python script (not measured)
// python-report-temp-dir.5 design-checked -- the scan reads every source, production code among them, comments blanked and string literals kept, not the code alone nor the test files alone (not measured)
/// The lines of `sources` but `THIS_FILE`'s whose text, comments blanked and
/// string literals kept, holds a name of `NAMES` outside `CARGO_SCRATCH`,
/// each name as `<path>:<line> <name>`, in the order of the sources, their
/// lines, and `NAMES`.
fn temp_names(sources: &[Source]) -> Vec<String> {
    let mut found = Vec::new();
    for source in sources.iter().filter(|source| source.path != THIS_FILE) {
        let path = &source.path;
        for (k, line) in lex(&source.text).uncommented.lines().enumerate() {
            let line = line.replace(CARGO_SCRATCH, "");
            for name in NAMES {
                if line.contains(name) {
                    let number = k + 1;
                    found.push(format!("{path}:{number} {name}"));
                }
            }
        }
    }
    found
}

/// Test 1: the scan reads the code and the string literals, a script a
/// test writes out among them, of test files and production files alike,
/// and leaves the comments, `CARGO_TARGET_TMPDIR`, a word that holds `temp`
/// alone, and `THIS_FILE`.
#[test]
fn the_scan_reads_code_and_literals() {
    let sources = [
        Source::new(
            "python/tests/suite/a.rs",
            "fn a() {\n    run(r#\"\nimport os, tempfile\nd = tempfile.mkdtemp()\n\"#);\n}\n",
        ),
        Source::new(
            "tests/suite/b.rs",
            "fn b() -> PathBuf {\n    std::env::temp_dir()\n}\n",
        ),
        Source::new(
            "cli/tests/suite/c.rs",
            "const C: &str = \"/tmp/c.report\";\nfn c() -> String {\n    std::env::var(\"TMPDIR\").unwrap()\n}\n",
        ),
        Source::new(
            "c/tests/suite/d.rs",
            "// not /tmp, nor tempfile\n/// TMPDIR is left alone.\nfn d(attempt: u32) -> &'static Path {\n    Path::new(env!(\"CARGO_TARGET_TMPDIR\"))\n}\n",
        ),
        Source::new("src/e.rs", "const E: &str = \"/tmp/e.out\";\n"),
        Source::new(THIS_FILE, "const T: &str = \"/tmp\";\n"),
    ];
    let found = temp_names(&sources);
    assert_eq!(
        found,
        [
            "python/tests/suite/a.rs:3 tempfile",
            "python/tests/suite/a.rs:4 tempfile",
            "tests/suite/b.rs:2 temp_dir(",
            "cli/tests/suite/c.rs:1 /tmp",
            "cli/tests/suite/c.rs:3 TMPDIR",
            "src/e.rs:1 /tmp",
        ],
        "{found:#?}"
    );
}

/// Test 2: no source of the workspace but `THIS_FILE` names the system's
/// temporary directory. Before the item the scan names
/// `python/tests/suite/call_report.rs` lines 64 and 65, where the call
/// report test's script made its directory by `tempfile.mkdtemp()`.
#[test]
fn no_source_names_the_systems_temporary_directory() {
    let found = temp_names(&workspace_sources());
    assert!(found.is_empty(), "{n} lines: {found:#?}", n = found.len());
}
