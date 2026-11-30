//! The checker's separation (`OBJECTIVES.md`, _Checker_): the module
//! `src/checker/` makes visible outside itself the functions named here
//! and no others. A caller reaches it through a call of grobx.

use std::fs;

/// The functions of `src/checker/mod.rs` that the rest of grobx may call.
/// A function added here is a decision of the user's.
const SURFACE: [&str; 2] = ["certify_polled", "check_polled"];

const MANIFEST: &str = env!("CARGO_MANIFEST_DIR");

fn read(path: &str) -> String {
    fs::read_to_string(format!("{MANIFEST}/{path}")).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The names of the functions `src/checker/mod.rs` declares visible
/// outside itself, outside the test build: a line that starts with `pub`
/// and holds ` fn `, its item not preceded by `#[cfg(test)]`.
fn visible_functions(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut found = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !line.starts_with("pub") || !line.contains(" fn ") {
            continue;
        }
        let test_only = lines[..i]
            .iter()
            .rev()
            .take_while(|l| !l.trim().is_empty())
            .any(|l| l.trim() == "#[cfg(test)]");
        if test_only {
            continue;
        }
        let name = line
            .split(" fn ")
            .nth(1)
            .and_then(|rest| rest.split(['(', '<']).next())
            .unwrap_or_else(|| panic!("no function name in {line:?}"));
        found.push(name.trim().to_string());
    }
    found.sort();
    found
}

#[test]
fn the_checker_shows_the_listed_functions_and_no_others() {
    let mut want: Vec<String> = SURFACE.iter().map(ToString::to_string).collect();
    want.sort();
    let got = visible_functions(&read("src/checker/mod.rs"));
    assert_eq!(
        got, want,
        "src/checker/mod.rs shows other functions than `SURFACE` lists"
    );
}

#[test]
fn the_checkers_modules_are_private() {
    let mut breaches = Vec::new();
    let mod_rs = read("src/checker/mod.rs");
    for line in mod_rs.lines() {
        let line = line.trim_start();
        if line.starts_with("pub mod ") || line.starts_with("pub(crate) mod ") {
            breaches.push(format!("src/checker/mod.rs: {line}"));
        }
    }
    let lib = read("src/lib.rs");
    if !lib.lines().any(|l| l == "mod checker;") {
        breaches.push("src/lib.rs does not declare `mod checker;` privately".to_string());
    }
    assert!(breaches.is_empty(), "{breaches:#?}");
}

#[test]
fn the_function_scan_sees_what_it_should() {
    let sample = "pub(crate) fn shown(x: u8) {}\n\n#[cfg(test)]\npub(crate) fn hidden() {}\n\n\
                  /// doc\n#[allow(\n    clippy::x,\n)]\npub fn also<'a>(y: &'a str) {}\nfn private() {}\n";
    assert_eq!(visible_functions(sample), ["also", "shown"]);
}
