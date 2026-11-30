//! The checker's rejection, from its verdict to the call's error: `entry::check` names the flaw of
//! a result the checker does not certify, and `call::settle` turns that flaw into
//! `Error::Rejected`, which carries no basis.

use std::cell::Cell;

use crate::budget::Budget;
use crate::call::settle;
use crate::checker::tests::common::{BASIS, BOUND, COFACTORS, INSTANCE_GF7, parts};
use crate::entry::check;
use crate::{CheckerMode, Ended, Error, ErrorBound, MonomialOrder, Stats, Stop};

/// The modes the checker rules in.
fn modes() -> [CheckerMode; 2] {
    [
        CheckerMode::Exact,
        CheckerMode::Bounded(ErrorBound::new(BOUND).expect("2^-64 is a bound in [0, 1)")),
    ]
}

/// `entry::check` gives no flaw for a result the checker certifies, the verdict's flaw for one it
/// does not, and a flaw that says so for one it cannot rule on, in either mode.
#[test]
fn entry_check() {
    let mut failures = Vec::new();
    let unreduced = "x,y\n7\nx^2-y,\nx*y-1\n";
    let cases: [(&str, &str, &str, &str, Option<&str>); 3] = [
        ("certified", INSTANCE_GF7, BASIS, COFACTORS, None),
        (
            "S(x^2 − y, xy − 1) = x − y^2 does not reduce",
            unreduced,
            "[x*y+6,\nx^2+6*y]:\n",
            "[[0,1],\n[1,0]]:\n",
            Some("groebner: SPair(0, 1)"),
        ),
        (
            "a step that names itself",
            INSTANCE_GF7,
            BASIS,
            "e[0] = e[0]\nbasis: e[0]\n",
            Some("the checker cannot rule on the result"),
        ),
    ];
    for (name, instance, basis, cofactors, want) in cases {
        let (f, g, d) = parts(instance, basis, cofactors);
        for mode in modes() {
            let got = check(
                &f,
                &g,
                &d,
                &MonomialOrder::Grevlex,
                2,
                mode,
                &mut Budget::unbounded(),
            );
            let fits = match (&got, want) {
                (Ok(None), None) => true,
                (Ok(Some(flaw)), Some(want)) => flaw.starts_with(want),
                (Ok(None), Some(_)) | (Ok(Some(_)), None) | (Err(_), None | Some(_)) => false,
            };
            if !fits {
                failures.push(format!("{name}, {mode:?}: {got:?}, not {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A run's end, stopped by `stopped` and rejected for `flaw`, with figures of its own.
fn ended(stopped: Option<Stop>, flaw: Option<&str>) -> Ended {
    Ended {
        basis: Some("[x]:\n".to_string()),
        terms: None,
        stopped,
        cofactors: None,
        cofactor_terms: None,
        derivation: None,
        derivation_terms: None,
        flaw: flaw.map(str::to_string),
        stats: Stats {
            rounds: 7,
            ..Stats::default()
        },
        report: Some("report\n".to_string()),
        sink_error: Some("sink".to_string()),
    }
}

/// `settle` returns a stop before a flaw, a flaw as `Error::Rejected` with the run's figures and no
/// basis, and else the outcome `result` takes from the run.
#[test]
fn call_settle() {
    let mut failures = Vec::new();
    let stats = ended(None, None).stats;
    let (report, sink) = (Some("report\n".to_string()), Some("sink".to_string()));
    let taken = Cell::new(false);
    let result = |e: &mut Ended| {
        taken.set(true);
        (e.basis.take(), None::<()>, None::<()>)
    };
    match settle(
        ended(Some(Stop::Deadline), Some("groebner: SPair(0, 1)")),
        result,
    ) {
        Err(Error::Stopped {
            stop: Stop::Deadline,
            ..
        }) => {}
        got @ (Ok(_) | Err(_)) => failures.push(format!("a stopped run with a flaw: {got:?}")),
    }
    match settle(ended(None, Some("groebner: SPair(0, 1)")), result) {
        Err(Error::Rejected {
            flaw,
            stats: s,
            report: r,
            sink_error: e,
        }) if flaw == "groebner: SPair(0, 1)" && s == stats && r == report && e == sink => {}
        got @ (Ok(_) | Err(_)) => failures.push(format!("a rejected run: {got:?}")),
    }
    if taken.get() {
        failures.push("a stopped or rejected run gave its basis".to_string());
    }
    match settle(ended(None, None), result) {
        Ok(outcome) if outcome.basis.as_deref() == Some("[x]:\n") && outcome.stats == stats => {}
        got @ (Ok(_) | Err(_)) => failures.push(format!("a certified run: {got:?}")),
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
