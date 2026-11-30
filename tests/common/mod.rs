//! Test code shared by the engine's tests: the call's checker, the digest,
//! the generated systems, and the degree bound that sizes the checker's
//! cheap mode.
//!
//! The digest here comes from sha2 directly, not from `grobx::digest`, so
//! that no oracle leans on the engine.

pub mod sources;
pub mod systems;

use std::fmt::Write;
use std::num::NonZeroUsize;
use std::time::Duration;

use grobx::id::RowId;
use grobx::trace::{RowSource, Trace};
use grobx::{Cancel, CheckerMode, MonomialOrder, Outcome, Params, Threads};
use sha2::{Digest, Sha256};

pub use systems::{Rng, dense, random_square, random_system};

pub const P: u64 = 65521;
/// The largest prime below 2^31, the largest `Gf31` takes (f4-gfp.9).
pub const P31: u64 = 2_147_483_647;
/// The primes of the random systems.
pub const PRIMES: [u64; 5] = [2, 3, 7, P, P31];
/// Three primes of `Gf31`: 7, below the combinations' bound, which reduces
/// each row on its own (gfp-unsolved.5); 65521, which delays its
/// subtractions; and the largest below 2^31.
pub const GF31_PRIMES: [u64; 3] = [7, P, P31];

/// Three orders: grevlex, lex, and a block order, which is not graded.
pub const ORDERS: [&str; 3] = ["grevlex", "lex", "block:1"];

pub fn sha256(text: &str) -> String {
    let mut hex = String::with_capacity(64);
    for b in Sha256::digest(text.as_bytes()) {
        write!(hex, "{b:02x}").unwrap();
    }
    hex
}

// --- calls ---

/// A trace that listens and keeps nothing: a run under it reduces each row
/// of its matrices on its own (`grobx::trace::Trace::LISTENS`), and rules no
/// row zero by a test (signature-zero-time.10).
pub struct Listening;

impl Trace for Listening {
    fn matrix(&mut self, _: &[RowSource]) {}

    fn counted(&mut self, _: &[RowId]) {}
}

// hygiene.24 design-checked -- the trace tests' recorder, its events, and the check that they alternate are one definition, a matrix's event holding its rows, of which `signatures.rs` reads the count, not a recorder for each file's events nor one generic over them (not measured)
/// What a recording trace hears: a matrix's rows, and the rows of it that
/// were counted.
#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    Matrix(Vec<RowSource>),
    Counted(Vec<RowId>),
}

/// A trace that records every event it hears.
#[derive(Default)]
pub struct Recorder(pub Vec<Event>);

impl Trace for Recorder {
    fn matrix(&mut self, rows: &[RowSource]) {
        self.0.push(Event::Matrix(rows.to_vec()));
    }

    fn counted(&mut self, rows: &[RowId]) {
        self.0.push(Event::Counted(rows.to_vec()));
    }
}

/// matrix and counted alternate, the counted rows lie in their matrix and
/// increase.
pub fn assert_well_formed(name: &str, events: &[Event]) {
    assert!(
        events.len().is_multiple_of(2),
        "{name}: {len} events",
        len = events.len()
    );
    for pair in events.chunks(2) {
        let (rows, counted) = match (&pair[0], &pair[1]) {
            (Event::Matrix(rows), Event::Counted(counted)) => (rows, counted),
            (Event::Matrix(_) | Event::Counted(_), Event::Matrix(_) | Event::Counted(_)) => {
                panic!("{name}: matrix and counted do not alternate: {pair:?}")
            }
        };
        assert!(
            counted.windows(2).all(|w| w[0] < w[1]),
            "{name}: {counted:?}"
        );
        assert!(
            counted.iter().all(|&r| r.index() < rows.len()),
            "{name}: {counted:?} of {len}",
            len = rows.len()
        );
    }
}

/// The parameters of a measured call (`OBJECTIVES.md`, _Measurement_), every
/// bound absent.
pub fn params(seed: u64) -> Params {
    Params::new(
        MonomialOrder::Grevlex,
        Threads::Count(NonZeroUsize::new(1).unwrap()),
        seed,
    )
}

pub fn with_cofactors(seed: u64) -> Params {
    let mut p = params(seed);
    p.options.cofactors = true;
    p
}

/// `params` with the call's exact checker.
pub fn checked(seed: u64) -> Params {
    let mut p = params(seed);
    p.options.checker = Some(CheckerMode::Exact);
    p
}

/// `params` in the monomial order named `order`.
pub fn params_in(order: &str, seed: u64) -> Params {
    let mut p = params(seed);
    p.order = order.parse().expect("a name of the family");
    p
}

/// `with_cofactors` in the monomial order named `order`.
pub fn with_cofactors_in(order: &str, seed: u64) -> Params {
    let mut p = params_in(order, seed);
    p.options.cofactors = true;
    p
}

/// `checked` in the monomial order named `order`.
pub fn checked_in(order: &str, seed: u64) -> Params {
    let mut p = params_in(order, seed);
    p.options.checker = Some(CheckerMode::Exact);
    p
}

/// `with_cofactors` with the call's exact checker, which rules on the
/// derivation and leaves the cofactor matrix unread.
pub fn checked_with_cofactors(seed: u64) -> Params {
    let mut p = checked(seed);
    p.options.cofactors = true;
    p
}

/// `checked_with_cofactors` in the monomial order named `order`.
pub fn checked_with_cofactors_in(order: &str, seed: u64) -> Params {
    let mut p = checked_in(order, seed);
    p.options.cofactors = true;
    p
}

/// `params` with the call's checker at `BOUND`.
pub fn bounded_checked(seed: u64) -> Params {
    let mut p = params(seed);
    p.options.checker = Some(bounded());
    p
}

/// `bounded_checked` in the monomial order named `order`.
pub fn bounded_checked_in(order: &str, seed: u64) -> Params {
    let mut p = params_in(order, seed);
    p.options.checker = Some(bounded());
    p
}

/// The parameters of a measured call, with or without signatures and
/// cofactors.
pub fn with(seed: u64, signatures: bool, cofactors: bool) -> Params {
    let mut p = params(seed);
    p.options.signatures = signatures;
    p.options.cofactors = cofactors;
    p
}

// hygiene.10 practice-checked: Parameterize Function (Fowler's refactoring) -- the two files' copies, which differ in their seed alone, are one `fn` that takes it, not one copy's seed for both files' tests (not measured)
/// The parameters of a call in `order` under `seed`, signatures as
/// `signatures` says.
pub fn signatures_in(order: &str, signatures: bool, seed: u64) -> Params {
    let mut p = params_in(order, seed);
    p.options.signatures = signatures;
    p
}

/// The parameters of a measured call with signatures off: with no
/// cofactors the plain run reduces the rows in random combinations
/// (gfp-unsolved.2).
pub fn plain(seed: u64) -> Params {
    let mut p = params(seed);
    p.options.signatures = false;
    p
}

// hygiene.22 design-checked -- the call report tests' `reported(seed)` joins `reported(params)` as `reported(params(seed))`, which gives the same, not a definition beside it under a name of its own (not measured)
/// `params` with the report on.
pub fn reported(params: Params) -> Params {
    let mut params = params;
    params.options.report = true;
    params
}

/// A deadline far past what each call that sets it takes: a fault that
/// keeps a call from completing, the lift's among them, stops it there and
/// fails the test. A fault that makes the replays misfit, or makes the call
/// learn afresh, ends it in `Error::Drops` before.
pub const FAR_DEADLINE: Duration = Duration::from_secs(60);

/// `params_in` with `FAR_DEADLINE`.
pub fn bounded_in(order: &str, seed: u64) -> Params {
    let mut p = params_in(order, seed);
    p.options.deadline = Some(FAR_DEADLINE);
    p
}

/// `p` with every bound set, none of them reached.
pub fn generous(mut p: Params) -> Params {
    p.options.deadline = Some(Duration::from_secs(3600));
    p.options.cancel = Some(Cancel::new());
    p.options.memory = Some(1 << 40);
    p
}

/// The seeds of each prime's random calls in lex.
pub const LEX_SEEDS: u64 = 2;
/// The deadline of a random call in lex.
pub const LEX_DEADLINE: Duration = Duration::from_secs(1);
/// The deadline of the `block:1,…,1` call beside it.
pub const BLOCKS_DEADLINE: Duration = Duration::from_millis(200);

/// The outcome of a call that must succeed and must not be stopped.
pub fn run(instance: &str, params: &Params) -> Outcome {
    grobx::groebner(instance, params)
        .unwrap_or_else(|e| panic!("groebner failed or stopped: {e:?}\non\n{instance}"))
}

pub fn basis(instance: &str) -> String {
    run(instance, &params(1)).basis
}

/// The basis texts of `text` under `params` with signatures off, the plain
/// run from the start, and on: one text. Returns it.
pub fn agree(case: &str, text: &str, params: &Params) -> String {
    let mut plain = params.clone();
    plain.options.signatures = false;
    let mut signatures = params.clone();
    signatures.options.signatures = true;
    let got = run(text, &plain).basis;
    let want = run(text, &signatures).basis;
    assert_eq!(got, want, "{case}: signatures off and on\n{text}");
    got
}

// --- the systems ---

// hygiene.25 design-checked -- the suite's shared systems, its edge cases among them, stand here, not in `systems.rs`, which the engine's unit tests and the suites of the C interface, the CLI, and the Python extension declare as well, where each would take an allowance of dead code (not measured)
/// A tiny instance over GF(65521): x^2 + y and xy + 1.
pub const TINY: &str = "x,y\n65521\nx^2+y,\nx*y+1\n";

/// The edge cases of `OBJECTIVES.md` on x, y, z: name and generators, over
/// any field.
pub const EDGE_GENERATORS: [(&str, &str); 7] = [
    ("the zero ideal", "0"),
    ("F = (0, 0)", "0,\n0"),
    ("no generator", ""),
    ("the unit ideal", "x*z-1,\nx"),
    ("already a Gröbner basis", "x+z,\nz^2+1"),
    (
        "the zero polynomial among the generators",
        "x*y-z,\n0,\ny^2-x",
    ),
    ("an eliminable variable", "x-y^2-z,\ny*z-1,\nz^2-y"),
];

// hygiene.23 design-checked -- the edge cases' names and generators stand once, in `EDGE_GENERATORS`, and a list of their bases takes them by `with_bases`, not each list written out with the names and generators again (not measured)
/// The cases of `EDGE_GENERATORS`, each with its basis of `bases`, in their
/// order: name, generators, and basis.
pub const fn with_bases(
    bases: [&'static str; 7],
) -> [(&'static str, &'static str, &'static str); 7] {
    let mut cases = [("", "", ""); 7];
    let mut i = 0;
    while i < cases.len() {
        let (name, generators) = EDGE_GENERATORS[i];
        cases[i] = (name, generators, bases[i]);
        i += 1;
    }
    cases
}

/// `EDGE_GENERATORS` with their bases over GF(65521) in grevlex.
pub const EDGE_BASES: [(&str, &str, &str); 7] = with_bases([
    "[]:\n",
    "[]:\n",
    "[]:\n",
    "[1]:\n",
    "[x+z,\nz^2+1]:\n",
    "[y^2+65520*x,\nx*y+65520*z,\nx^2+65520*y*z]:\n",
    "[x+65519*z,\nz^2+65520*y,\ny*z+65520,\ny^2+65520*z]:\n",
]);

/// The edge cases of `iterations/0006-trace-replay/plan.md`, _Edge cases_,
/// over GF(65521), a constant generator among them: name and instance.
pub const TRACE_REPLAY_EDGE: &[(&str, &str)] = &[
    ("zero", "x,y\n65521\n0\n"),
    ("no generator", "x,y\n65521\n"),
    ("unit", "x,y\n65521\nx*y-1,\nx\n"),
    ("constant", "x,y\n65521\n1\n"),
    ("constant among others", "x,y\n65521\nx^2+y,\nx*y+1,\n7\n"),
    ("already a basis", "x,y\n65521\nx+y,\ny^2+1\n"),
    ("zero generator", "x,y,z\n65521\nx*y-z,\n0,\ny^2-x\n"),
    ("eliminable", "x,y,z\n65521\nx-y^2-z,\ny*z-1,\nz^2-y\n"),
];

/// The edge cases of `OBJECTIVES.md`, _Domain specifics the workflow points
/// at_, over GF(65521), and a unit ideal that a round reaches: name and
/// instance.
pub const GFP_UNSOLVED_EDGE: &[(&str, &str)] = &[
    ("zero-ideal", "x,y\n65521\n0,\n0\n"),
    ("f-is-zero", "x,y\n65521\n0\n"),
    ("unit", "x,y\n65521\nx*y-1,\nx\n"),
    (
        "unit-from-a-round",
        "x,y,z\n65521\nx*y-1,\nx*z,\ny*z-1,\nz^2\n",
    ),
    ("already-a-basis", "x,y\n65521\nx+y,\ny^2+1\n"),
    ("zero-generator", "x,y,z\n65521\nx*y-z,\n0,\ny^2-x\n"),
    ("eliminable", "x,y,z\n65521\nx-y^2-z,\ny*z-1,\nz^2-y\n"),
];

/// The dense cubic systems on two to four variables over GF(65521), each
/// with its name.
pub fn dense_systems() -> Vec<(String, String)> {
    (2..=4)
        .map(|m| (format!("cubic-{m}"), dense(m, 3, P, m as u64)))
        .collect()
}

/// Two long calls, over GF(65521) and over ℚ: each runs for seconds without
/// a bound.
pub fn long() -> [(&'static str, String); 2] {
    [
        ("cubic-8-p65521", dense(8, 3, P, 1)),
        ("cubic-5-p0", dense(5, 3, 0, 1)),
    ]
}

/// The seeds of each size of the falling systems. Each seed's systems run
/// through every check with cofactors, and seeds 2 to 7 took most of the
/// time of the tests that take them.
pub const FALLING_SEEDS: u64 = 2;

// --- the checker ---

/// 2^-64, the error bound of the bounded checks of the test code.
pub const BOUND: f64 = 5.421_010_862_427_522e-20;

/// A call's checker at `BOUND`.
pub fn bounded() -> CheckerMode {
    CheckerMode::from_error(BOUND).expect("2^-64 lies in (0, 1)")
}

/// As `run`, of a call that asks for the checker, so that its success is
/// the checker's certificate: a Gröbner basis of the instance's ideal, and
/// reduced.
pub fn run_certified(instance: &str, params: &Params) -> Outcome {
    assert!(
        params.options.checker.is_some(),
        "a certified call asks for the checker"
    );
    run(instance, params)
}

// hygiene.10 practice-checked: Parameterize Function (Fowler's refactoring) -- the two files' copies, which differ in their seed alone, are one `fn` that takes it, not one copy's seed for both files' tests (not measured)
/// Computes `text` under `seed` with the exact checker, which certifies
/// the result, compares it with `want` where given, and returns the basis.
pub fn accept(name: &str, text: &str, want: Option<&str>, seed: u64) -> String {
    let basis = run_certified(text, &checked(seed)).basis;
    if let Some(want) = want {
        assert_eq!(basis, want, "{name}");
    }
    basis
}

/// The largest total degree of a term in `text`, read from its variable
/// factors alone.
pub fn max_degree(text: &str) -> u64 {
    let mut best = 0;
    let mut term = 0u64;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_alphabetic() || c == '_' {
            while chars
                .peek()
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
            {
                chars.next();
            }
            let mut e = 1;
            if chars.peek() == Some(&'^') {
                chars.next();
                let mut digits = String::new();
                while chars.peek().is_some_and(char::is_ascii_digit) {
                    digits.push(chars.next().unwrap());
                }
                e = digits.parse().unwrap();
            }
            term += e;
        } else if matches!(c, '+' | '-' | ',' | '[' | ']' | '\n') {
            best = best.max(term);
            term = 0;
        }
    }
    best.max(term)
}

// --- the test code's sources ---

/// Every call `dense(` in the `.rs` files under the directories `dirs` of
/// `grobx/` whose second argument is the literal 2, as `<file>:<line>`:
/// the systems of the instance corpus's `mq` family (test-mq-systems.1).
/// A line's text from `//` on is a comment and left out.
pub fn dense_quadric_calls(dirs: &[&str]) -> Vec<String> {
    let mut found = Vec::new();
    for source in sources::rust_sources(dirs) {
        let code: Vec<&str> = source
            .text
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect();
        let code = code.join("\n");
        for (at, _) in code.match_indices("dense(") {
            let named = code[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_');
            if !named && second_argument(&code[at + "dense(".len()..]) == Some("2") {
                let line = code[..at].matches('\n').count() + 1;
                found.push((source.path.clone(), line));
            }
        }
    }
    found.sort();
    found
        .into_iter()
        .map(|(file, line)| format!("{file}:{line}"))
        .collect()
}

/// The second argument, trimmed, of a call whose argument list `rest`
/// starts: the text between its first and second comma, or its closing
/// parenthesis, at the call's own depth of brackets.
fn second_argument(rest: &str) -> Option<&str> {
    let mut depth = 0usize;
    let mut start = None;
    for (i, c) in rest.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' if depth == 0 => return start.map(|s| rest[s..i].trim()),
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => match start {
                None => start = Some(i + 1),
                Some(s) => return Some(rest[s..i].trim()),
            },
            _ => {}
        }
    }
    None
}
