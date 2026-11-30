//! The checker's tests, one module of grobx's unit tests (test-build-time.1). Each
//! other `.rs` file of this directory is a module of it, declared below.
//! A test file added later goes here too (test-build-time.6).

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]
#![allow(
    clippy::expect_used,
    clippy::let_underscore_must_use,
    clippy::let_underscore_untyped,
    clippy::maybe_infinite_iter,
    clippy::panic,
    clippy::unreachable,
    clippy::unwrap_used,
    clippy::wildcard_enum_match_arm,
    reason = "test code, where these lints carry no weight"
)]

// test-build-time.1 design-checked -- the package's integration tests are one test binary, each test file a module of it, not a test binary per file (log 0019-1)
// test-build-time.2 design-checked -- the test files lie in tests/suite/ and cargo discovers the test targets, not autotests = false with the suite named as the one [[test]] target (not measured)
// test-build-time.4 design-checked -- every test file is a module here, those that run calls with a deadline among them, not kept as test binaries of their own (log 0019-1)

// test-build-time.3 design-checked -- the shared modules stay where they were, declared here by #[path], not moved into tests/suite/ (not measured)
#[path = "../common/mod.rs"]
mod common;
#[path = "../orders/mod.rs"]
mod orders;

mod bounded;
mod characteristic;
mod derivation_steps;
mod grammar;
mod grammar_q;
mod instance_grammar;
mod instance_reading;
mod layout;
mod long_rows;
mod monomials;
mod orders_verdicts;
mod points;
mod poll_units;
mod random;
mod rejection;
mod rows_verdicts;
mod stop_in_a_term;
mod verdicts;
mod verdicts_q;
