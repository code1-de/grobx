//! `--checker` reads its value by `CheckerMode::from_value`: 0 in any
//! spelling is the exact checker, a number in (0, 1) the checker at that
//! error bound, and each certifies a true result.

use std::ffi::OsString;

use grobx::CheckerMode;
use grobx_cli::{Command, Usage, parse};

use crate::common::grobx;

/// The checker `--checker value` reads as.
fn read(value: &str) -> Option<CheckerMode> {
    let args = ["--checker", value, "--seed", "1"].map(OsString::from);
    match parse(args) {
        Ok(Command::Run(run)) => run.params.options.checker,
        Ok(other @ (Command::Help | Command::Version)) => {
            panic!("--checker {value:?} reads as {other:?}")
        }
        Err(Usage(message)) => panic!("--checker {value:?}: {message}"),
    }
}

#[test]
fn every_spelling_of_a_bound_is_read_and_certifies() {
    for value in ["0", "0.0", "0e0", "-0", "1e-20", "0.5", "1E-3"] {
        let want = CheckerMode::from_error(value.parse().expect("a float"));
        assert_eq!(read(value), want, "{value}");
        let ran = grobx(
            &["--seed", "1", "--checker", value],
            "x,y\n7\nx^2+y,\nx*y-1\n",
        );
        assert_eq!(ran.code(), 0, "{value}: {ran:?}");
        assert_eq!(
            ran.stderr, "grobx: checker: certified\n",
            "{value}: {ran:?}"
        );
    }
    assert_eq!(read("0"), Some(CheckerMode::Exact));
    assert!(matches!(read("1e-20"), Some(CheckerMode::Bounded(_))));
}

/// A bound above 0 and below 2^−256 reads as the exact checker, and the run
/// says so on standard error before the verdict; 0 and a bound from the
/// floor up give no warning.
#[test]
fn a_bound_below_the_floor_warns() {
    const WARNING: &str = "grobx: warning: the checker's seed of 256 bits keeps no error bound \
                           below 2^-256: the checker rules exactly\n";
    for (value, floored) in [
        ("1e-100", true),
        ("5e-324", true),
        ("8.6e-78", true),
        ("8.7e-78", false),
        ("1e-20", false),
        ("0", false),
    ] {
        if floored {
            assert_eq!(read(value), Some(CheckerMode::Exact), "{value}");
        }
        let ran = grobx(
            &["--seed", "1", "--checker", value],
            "x,y\n7\nx^2+y,\nx*y-1\n",
        );
        let want = format!(
            "{warning}grobx: checker: certified\n",
            warning = if floored { WARNING } else { "" }
        );
        assert_eq!(ran.code(), 0, "{value}: {ran:?}");
        assert_eq!(ran.stderr, want, "{value}: {ran:?}");
    }
}
