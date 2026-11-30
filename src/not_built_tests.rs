//! A call that asks for the cofactors, the checker, or threads other than
//! one in a build without the feature that provides them is refused with
//! `Error::NotBuilt` (`call::built`); a build with the feature returns
//! them. The test runs in every build of the features, so that
//! `cargo test --lib not_built` under `--no-default-features`, under
//! `--no-default-features --features cofactors`, and under
//! `--no-default-features --features threads` checks the refusals.

use std::num::NonZeroUsize;

use crate::{CheckerMode, Error, MonomialOrder, Params, Threads, groebner};

/// One instance over GF(p) and over Q: the refusal comes before the
/// header is read, and the checker runs in `Run::finish` and in the lift.
const TEXTS: [&str; 2] = ["x,y\n65521\nx^2-y,\ny^2-x\n", "x,y\n0\nx^2-y,\ny^2-x\n"];

/// The feature a call refuses for, the cofactors' first, then the
/// checker's, by the features of this build.
fn refused(
    cofactors: bool,
    checker: Option<CheckerMode>,
    threads: Threads,
) -> Option<&'static str> {
    let many = match threads {
        Threads::Count(n) => n > NonZeroUsize::MIN,
        Threads::All => true,
    };
    if cofactors && !cfg!(feature = "cofactors") {
        Some("cofactors")
    } else if checker.is_some() && !cfg!(feature = "checker") {
        Some("checker")
    } else if many && !cfg!(feature = "threads") {
        Some("threads")
    } else {
        None
    }
}

#[test]
fn built_refuses_what_the_build_leaves_out() {
    let mut failures = Vec::new();
    let exact = Some(CheckerMode::Exact);
    let two = Threads::Count(NonZeroUsize::MIN.saturating_add(1));
    for text in TEXTS {
        for (cofactors, checker) in [(false, None), (true, None), (false, exact), (true, exact)] {
            for threads in [Threads::Count(NonZeroUsize::MIN), two, Threads::All] {
                let mut params = Params::new(MonomialOrder::Grevlex, threads, 1);
                params.options.cofactors = cofactors;
                params.options.checker = checker;
                let case =
                    format!("{text:?} cofactors={cofactors} checker={checker:?} {threads:?}");
                match (
                    groebner(text, &params),
                    refused(cofactors, checker, threads),
                ) {
                    (Err(Error::NotBuilt { feature }), Some(want)) if feature == want => {}
                    // An outcome holds a basis, certified where the checker was asked.
                    (Ok(outcome), None) => {
                        let got = &outcome.cofactors;
                        if got.is_some() != cofactors {
                            failures.push(format!("{case}: cofactors {got:?}"));
                        }
                    }
                    (got, want) => {
                        failures.push(format!("{case}: {got:?}, refused for {want:?}"));
                    }
                }
            }
        }
    }
    let e = Error::NotBuilt { feature: "checker" };
    let (name, said) = (e.name(), e.to_string());
    if name != "NotBuilt" {
        failures.push(format!("name {name:?}"));
    }
    let message =
        "checker: not implemented in this build, which leaves out the Cargo feature checker";
    if said != message {
        failures.push(format!("message {said:?}"));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
