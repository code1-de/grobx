//! checker-stop-latency, the item's test code: calls with the checker whose
//! check reaches a full check of the budget within its work
//! (checker-stop-latency.1 to .12). Calls whose deadline falls inside the
//! check stop soon past it, and generous bounds change no verdict
//! (plan.md, _Test code_, 5 and 7). Test 6, a cancel read inside the
//! check, is `cancel_check_race.rs`' test 1.

use std::time::{Duration, Instant};

use grobx::{CheckerMode, Error, Params, Stop};

use crate::common::{P, bounded, dense, generous, random_square, run_certified, with_cofactors};

/// How long past its deadline or its cancel a call with the checker may
/// return.
pub(crate) const LATENCY: Duration = Duration::from_millis(500);

/// A call with cofactors and the checker in `mode`, under `seed`.
pub(crate) fn checked(mode: CheckerMode, seed: u64) -> Params {
    let mut p = with_cofactors(seed);
    p.options.checker = Some(mode);
    p
}

/// The time of an unbounded call under seed 1, which the checker
/// certifies, and its basis.
fn unbounded(case: &str, text: &str, mode: CheckerMode) -> (Duration, String) {
    let start = Instant::now();
    let got = grobx::groebner(text, &checked(mode, 1));
    let took = start.elapsed();
    let outcome = got.unwrap_or_else(|e| panic!("{case}: {e:?}"));
    (took, outcome.basis)
}

/// The calls of test 5, dense cubic systems whose check takes much of
/// their time; `cancel_check_race.rs`' test 1 takes them too.
pub(crate) fn long() -> [(&'static str, String, CheckerMode); 3] {
    [
        ("cubic-3 over ℚ", dense(3, 3, 0, 1), CheckerMode::Exact),
        (
            "cubic-4 over GF(65521)",
            dense(4, 3, P, 1),
            CheckerMode::Exact,
        ),
        ("cubic-3 over ℚ", dense(3, 3, 0, 1), bounded()),
    ]
}

/// Test 5, .1 to .12: a call with the checker with a deadline at 0.6,
/// 0.8, or 0.95 of its time stops with `Deadline`, with no basis and no
/// verdict, or returns the unbounded call's basis certified, within 0.5 s
/// past the deadline.
#[test]
fn calls_with_the_checker_stop_soon_past_the_deadline() {
    for (case, text, mode) in long() {
        let (took, basis) = unbounded(case, &text, mode);
        for share in [0.6, 0.8, 0.95] {
            let deadline = took.mul_f64(share);
            let mut p = checked(mode, 1);
            p.options.deadline = Some(deadline);
            let start = Instant::now();
            let got = grobx::groebner(&text, &p);
            let ended = start.elapsed();
            // Success is the checker's certificate, and a stop carries no
            // verdict.
            match got {
                Ok(outcome) => assert_eq!(outcome.basis, basis, "{case} {mode:?} at {share}"),
                Err(Error::Stopped {
                    stop: Stop::Deadline,
                    ..
                }) => {}
                Err(e) => panic!("{case} {mode:?} at {share}: {e:?}"),
            }
            assert!(
                ended < deadline + LATENCY,
                "{case} {mode:?} at {share}: returned {late:?} past the deadline",
                late = ended.saturating_sub(deadline)
            );
        }
    }
}

/// Test 7, .1 to .12: with a deadline of an hour, a cancel flag never
/// raised, and a memory ceiling of 2^40 bytes, under seeds 1 and 2, each
/// call with the checker, exact and at an error bound, returns the basis and
/// the cofactor text of the same call without bounds, both calls certified.
#[test]
fn generous_bounds_change_no_verdict() {
    for text in [
        dense(3, 3, P, 1),
        random_square(P, 2),
        dense(2, 3, 0, 1),
        random_square(0, 1),
    ] {
        for mode in [CheckerMode::Exact, bounded()] {
            for seed in [1, 2] {
                let bounded = run_certified(&text, &generous(checked(mode, seed)));
                let free = run_certified(&text, &checked(mode, seed));
                let case = format!("{mode:?}, seed {seed}\n{text}");
                assert_eq!(bounded.basis, free.basis, "{case}");
                assert_eq!(bounded.cofactors, free.cofactors, "{case}");
            }
        }
    }
}
