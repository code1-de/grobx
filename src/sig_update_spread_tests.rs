//! sig-update-threads, sub-item 1's test code: with the spread forced, the signature run's loop
//! over a new element's S-pairs runs its assessment over the call's crew and its replay on the
//! call's thread, and a call returns the cofactors and the basis the call on one thread returns
//! (`iterations/0214-sig-update-threads/plan.md`, _Test code_, 2 and 3). Tests 1 and 4 are the
//! item's tests 5 and 7 (`sig_update_threads_tests.rs`) since sub-item 2 wired the spread. The
//! oracle is the call on one thread and the checker. The systems are `systems::dense` at degree 3
//! and 4, `systems::boolean` and `systems::cubics` over GF(2) with cofactors, where the signature
//! run starts the call, and the edge cases over x, y, z (`split_piece_time_tests::EDGE`), of no
//! family of the instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds.
//! `SPREAD_FORCED` spreads every loop of an element with an earlier one, and `TASK_PIECE` cuts it
//! into pieces of `PIECE` earlier elements.

use crate::q_replays_threads_tests::{COUNTS, basis, count};
use crate::reduce_threads_tests::params;
use crate::split_piece_time_tests::EDGE;
use crate::systems::{boolean, cubics, dense};
use crate::tasks::{SPREAD_FORCED, TASK_PIECE};
use crate::unshared_rounds_eight_threads_tests::signature_rounds;
use crate::{CheckerMode, Error, Outcome, Params, groebner};

/// The earlier elements of a piece of a forced spread: two, so that a loop of a few S-pairs spreads
/// in several pieces.
const PIECE: usize = 2;

/// `f` with `SPREAD_FORCED` on and `TASK_PIECE` at `PIECE` on this thread, both back after.
pub(crate) fn forced_spread<T>(f: impl FnOnce() -> T) -> T {
    SPREAD_FORCED.set(true);
    TASK_PIECE.set(Some(PIECE));
    let out = f();
    SPREAD_FORCED.set(false);
    TASK_PIECE.set(None);
    out
}

/// The `update-fanned` counts of a report's signature round lines, in order, None for a line
/// without one: a call on one thread names none.
pub(crate) fn signature_update_fanned(report: &str) -> Vec<Option<u64>> {
    signature_rounds(report)
        .iter()
        .map(|l| l.get("update-fanned").map(|s| s.parse().expect("a count")))
        .collect()
}

/// The systems of test 1 for `seed`, with their names and whether the call tracks cofactors:
/// `dense(3, 3, p, seed)` and `dense(3, 4, p, seed)` over 65521 and 0 without; over GF(2)
/// `boolean(n, 2n, 0xc140 + seed)` for n = 7 and 8 and `cubics(7, 8, 0xc148 + seed)` with them,
/// so that the signature run starts the call there.
pub(crate) fn systems(seed: u64) -> Vec<(String, String, bool)> {
    let mut out = Vec::new();
    for p in [65521, 0] {
        for d in [3, 4] {
            out.push((
                format!("dense(3, {d}, {p}, {seed})"),
                dense(3, d, p, seed),
                false,
            ));
        }
    }
    let s = 0xc140 + seed;
    for n in 7..=8usize {
        out.push((
            format!("boolean({n}, {m}, {s:#x})", m = 2 * n),
            boolean(n, 2 * n, s),
            true,
        ));
    }
    let s = 0xc148 + seed;
    out.push((format!("cubics(7, 8, {s:#x})"), cubics(7, 8, s), true));
    out
}

/// The parameters of a call on `threads` threads, seed `seed`, signatures on, the report on, and
/// cofactors where `cofactors`.
pub(crate) fn with(threads: usize, seed: u64, cofactors: bool) -> Params {
    let mut p = params(count(threads), seed, true);
    p.options.cofactors = cofactors;
    p
}

/// The cofactor text of `got`, which must be an outcome.
fn cofactors_of(case: &str, got: &Result<Outcome, Error>) -> String {
    match got {
        Ok(Outcome {
            cofactors: Some(text),
            ..
        }) => text.clone(),
        other @ (Ok(_) | Err(_)) => panic!("{case}: no cofactors: {other:?}"),
    }
}

/// Test 2, sig-update-threads.3: the systems of `systems` over GF(2) and `dense(3, 3, 65521,
/// seed)` with cofactors and the exact checker, seeds 1 and 2, the spread forced: on every count
/// of `COUNTS` the cofactor text of the call on one thread, certified.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn cofactors_on_threads() {
    for seed in 1..=2 {
        let mut cases: Vec<(String, String)> = systems(seed)
            .into_iter()
            .filter(|(_, _, cofactors)| *cofactors)
            .map(|(name, text, _)| (name, text))
            .collect();
        cases.push((
            format!("dense(3, 3, 65521, {seed})"),
            dense(3, 3, 65521, seed),
        ));
        for (name, text) in cases {
            let call = |n: usize| {
                let mut p = with(n, seed, true);
                p.options.checker = Some(CheckerMode::Exact);
                forced_spread(|| groebner(&text, &p))
            };
            let one = call(1);
            let c1 = cofactors_of(&name, &one);
            for n in COUNTS {
                let case = format!("{name}, {n} threads");
                let got = call(n);
                // An outcome of a call with the checker is certified.
                assert_eq!(cofactors_of(&case, &got), c1, "{case}");
            }
        }
    }
}

/// Test 3: the edge cases of `OBJECTIVES.md` on x, y, z over GF(2), GF(65521), and ℚ, signatures
/// on, cofactors off and on, the spread forced: on every count of `COUNTS` the basis of the call
/// on one thread.
#[test]
#[cfg_attr(
    not(feature = "cofactors"),
    ignore = "the build leaves out the cofactors"
)]
fn edge_cases_on_threads() {
    for p in [2, 65521, 0] {
        for (k, gens) in EDGE.iter().enumerate() {
            let text = format!("x,y,z\n{p}\n{gens}\n");
            for cofactors in [false, true] {
                let case = format!("edge case {k} over {p}, cofactors {cofactors}");
                let one = basis(
                    &case,
                    &forced_spread(|| groebner(&text, &with(1, 1, cofactors))),
                );
                for n in COUNTS {
                    let got = forced_spread(|| groebner(&text, &with(n, 1, cofactors)));
                    assert_eq!(basis(&case, &got), one, "{case}, {n} threads");
                }
            }
        }
    }
}
