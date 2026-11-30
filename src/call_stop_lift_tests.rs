//! call-stop-latency, sub-item 6's test code: the lift's verification, its result's finish, its
//! merge, its reconstruction, FGLM's steps, and the cofactor tracking's kept rows each stop a call
//! from inside (`iterations/0138-call-stop-latency/plan.md`, _Test code_,
//! `call_stop_lift_tests.rs`).

use crate::budget::{STOP_SKIPS, Site};
use crate::call_stop_sites_tests::{Case, forced, stops_at};
use crate::shared_tests::{error_report, stop_of};
use crate::systems::{dense, random_system};
use crate::{Error, Stop};

/// The lift's, FGLM's, and the cofactors' sites, each with a call that reaches it: random systems
/// over ℚ; a dense zero-dimensional system in lex over GF(65521), which FGLM changes; a random
/// system with cofactors.
pub(crate) fn cases() -> Vec<(Site, Case)> {
    let q = || Case::new(random_system(0, 11), "grevlex", false);
    vec![
        (Site::Verify, q()),
        (Site::Finish, q()),
        (Site::Merge, q()),
        (Site::Reconstruct, q()),
        (Site::Fglm, Case::new(dense(3, 3, 65521, 2), "lex", false)),
        (
            Site::Cofactors,
            Case::new(random_system(65521, 12), "grevlex", true),
        ),
    ]
}

/// Test 1: every site of the lift, FGLM, and the cofactors stops a call from inside it, the
/// call's result unchanged with every spend checking (call-stop-latency.30 to .33).
#[test]
fn every_site_of_the_lift_stops() {
    let mut failures = Vec::new();
    for (site, case) in cases() {
        if let Err(e) = stops_at(site, &case) {
            failures.push(e);
        }
    }
    let joined = failures.join("\n");
    assert!(failures.is_empty(), "{joined}");
}

/// `forced`'s call of `case` with the first `skips` checks at `site` passed.
fn forced_past(case: &Case, site: Site, skips: u64) -> Error {
    STOP_SKIPS.set(skips);
    let (got, _) = forced(case, Some(site));
    STOP_SKIPS.set(0);
    got.expect_err("a stopped call")
}

/// The checks at `site` of `case`'s call, with every spend checking and no stop.
fn checks_at(case: &Case, site: Site) -> u64 {
    let (got, sites) = forced(case, None);
    got.expect("the call without a stop");
    sites
        .into_iter()
        .map(|s| u64::from(s as usize == site as usize))
        .sum()
}

/// call-stop-latency.30: a stop at any check of the images of a lift over ℚ, the check among them
/// where the run's shape is kept, returns the counts of a run that reached a round.
#[test]
fn a_stop_in_the_images_keeps_the_counts() {
    let case = Case::new(random_system(0, 11), "grevlex", false);
    let checks = checks_at(&case, Site::Images);
    assert!(checks > 1, "{checks} checks at the images");
    for skips in 0..checks {
        let error = forced_past(&case, Site::Images, skips);
        let (stop, stats) = stop_of(&error).unwrap_or_else(|| panic!("no stop: {error:?}"));
        assert_eq!(stop, Stop::Deadline, "check {skips}");
        assert!(stats.rounds > 0, "check {skips}: {stats:?}");
    }
}

/// fglm-lex.4: a lex call on a curve checks once as FGLM finds no staircase and once more as the
/// report's verdict asks why; a stop at either ends FGLM's lines on `verdict=stop`.
#[test]
fn a_stop_in_fglms_verdict() {
    let mut case = Case::new("x,y\n65521\nx*y-1\n", "lex", false);
    case.params.options.report = true;
    assert_eq!(checks_at(&case, Site::Fglm), 2);
    for skips in 0..2 {
        let error = forced_past(&case, Site::Fglm, skips);
        let lines = error_report(&error);
        assert!(
            lines.iter().any(|l| l.is("fglm", &[("verdict", "stop")])),
            "check {skips}: {lines:?}"
        );
    }
}
