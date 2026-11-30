//! Sub-item 3: the call's parameters (`OBJECTIVES.md`, _Call parameters_)
//! through the Rust API: the order, the threads, the seed, the checker,
//! which certifies the results it accepts, and the cofactors.

use std::num::NonZeroUsize;

use grobx::{CheckerMode, Error, MonomialOrder, Params, Threads};

use crate::common::{P, TINY, basis, bounded, dense, params, random_system, run, run_certified};
use crate::report::report;

#[test]
fn params_new_leaves_every_option_absent() {
    let p = Params::new(MonomialOrder::Grevlex, Threads::All, 7);
    assert_eq!(p.order, MonomialOrder::Grevlex);
    assert_eq!(p.options.threads, Threads::All);
    assert_eq!(p.options.seed, 7);
    assert_eq!(p.options.deadline, None);
    assert!(p.options.cancel.is_none());
    assert_eq!(p.options.memory, None);
    assert_eq!(p.options.checker, None);
    assert!(!p.options.cofactors);
}

#[test]
fn unknown_orders_are_refused() {
    for name in ["degneglex", "degrevlex", "drl", "", "GREVLEX"] {
        assert!(
            matches!(name.parse::<MonomialOrder>(), Err(Error::Order { .. })),
            "{name:?}"
        );
    }
}

#[test]
fn threads_bound_but_do_not_change_the_basis() {
    let text = dense(4, 3, P, 1);
    let want = basis(&text);
    for threads in [Threads::All, Threads::Count(NonZeroUsize::new(4).unwrap())] {
        let mut p = params(1);
        p.options.threads = threads;
        assert_eq!(run(&text, &p).basis, want);
    }
}

#[test]
fn seeds_change_no_basis() {
    let text = dense(4, 3, P, 2);
    let want = basis(&text);
    for seed in [0, 1, 2, u64::MAX, 0x5eed] {
        assert_eq!(run(&text, &params(seed)).basis, want, "seed {seed}");
    }
    assert_eq!(run(&text, &params(9)), run(&text, &params(9)));
}

fn certified(text: &str, mode: CheckerMode, cofactors: bool) -> grobx::Outcome {
    let mut p = params(3);
    p.options.checker = Some(mode);
    p.options.cofactors = cofactors;
    run_certified(text, &p)
}

#[test]
fn the_checker_certifies_in_both_modes() {
    for text in [
        TINY.to_string(),
        dense(3, 3, P, 1),
        dense(4, 3, P, 2),
        random_system(7, 11),
        "x,y\n65521\n0\n".to_string(),
        "x,y\n65521\nx*y-1,\nx\n".to_string(),
    ] {
        for mode in [CheckerMode::Exact, bounded()] {
            let outcome = certified(&text, mode, false);
            assert_eq!(outcome.cofactors, None, "cofactors were not asked for");
            assert_eq!(outcome.basis, basis(&text), "{mode:?} on\n{text}");
        }
    }
    let outcome = certified(TINY, CheckerMode::Exact, true);
    assert!(outcome.cofactors.is_some());
}

/// A call without the checker returns its basis, and its report has no
/// `check` line.
#[test]
fn without_the_checker_nothing_is_certified() {
    let mut p = params(1);
    p.options.report = true;
    let lines = report(&run(TINY, &p));
    assert!(lines.iter().all(|l| l.kind != "check"), "{lines:?}");
}
