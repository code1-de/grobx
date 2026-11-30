//! The bridge to FLINT's polynomials (`grobx::bridge::flint`) against a
//! FLINT of the test's own (`fake`), whose functions take FLINT's
//! signatures; the Python package's tests and the C test program run it
//! against FLINT itself.

#![allow(
    clippy::cast_possible_wrap,
    clippy::missing_panics_doc,
    clippy::undocumented_unsafe_blocks,
    reason = "test code, where these lints carry no weight, and whose pointers are its own fakes'"
)]

mod bridge;
mod fake;
mod texts;
