//! backsub-eight-threads, the item's test code: on more than one thread a round's banded
//! back-substitution runs in batches of band jobs over the call's crew, and a reduction and a call
//! return what they return on one thread, along the one-thread path where a round takes no bands
//! or reduces in packed rows, with the call's bounds kept
//! (`iterations/0206-backsub-eight-threads/plan.md`, _Test code_, the item's, 1 to 5). The oracle
//! is the reduction and the call on one thread, the call report's path, and the checker. The
//! systems are `systems::dense`, `reduce_threads_tests::edge`, and `cyclic_gap_tests::Random`'s
//! matrices, of no family of the instance corpus (`WORKFLOW.md`, step 5), each call in
//! milliseconds. Every test but test 5's last part sets `BACK_FORCED`, so that every
//! back-substitution that may spread does.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::time::Duration;

use crate::budget::Budget;
use crate::cyclic_gap_tests::{Random, long};
use crate::field::Gf31;
use crate::matrix::{BACK_FORCED, BACK_ROWS, Reduction};
use crate::packed::split::SPLIT_ROWS;
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, edge, params, report_of};
use crate::report_tests::lines;
use crate::shared_round_setup_tests::BANDLESS;
use crate::shared_tests::{COMBINING, budget, rows, stop_of};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::dense;
use crate::unshared_reduce_threads_tests::{banded_path, pivoted, reduced};
use crate::{Cancel, CheckerMode, ReportSink, Stop, groebner};

/// The matrices of test 1 over p under seed, each with its name: the long shapes of 300 and of 500
/// given rows, which take bands, as `fanned_blocks_eight_threads_tests` draws them.
fn matrices(p: u64, seed: u64) -> Vec<(String, Random)> {
    let lengthy = |pairs| long(12 + (seed % 6) as usize, pairs, 3, 12);
    vec![
        (
            format!("300 pairs, p {p}, seed {seed}"),
            Random::new(p, 0x8e10 + seed, &lengthy(300)),
        ),
        (
            format!("500 pairs, p {p}, seed {seed}"),
            Random::new(p, 0x8e20 + seed, &lengthy(500)),
        ),
    ]
}

/// `m`'s reduction, full, on the budget `b`: with a `Combine` of seed s where `combined` holds
/// (`unshared_reduce_threads_tests::reduced`), else each row on its own.
fn reduction(m: &Random, combined: Option<u64>, b: &mut Budget) -> Reduction<Gf31> {
    match combined {
        Some(s) => reduced(m, s, b).0,
        None => m
            .reduce_in(None, b)
            .unwrap_or_else(|h| panic!("an unbounded budget: {h:?}")),
    }
}

/// Test 1, backsub-eight-threads.1, .2, .4, and .7: the matrices of `matrices` over each of
/// `COMBINING`, seeds 1 to 4, reduced by `matrix::reduce`, full, with and without a `Combine` of
/// the seed, on a budget of eight threads with a crew and on a budget of one thread: the same made
/// rows, entry for entry, after the back-substitution, and the same columns with a pivot; on eight
/// threads some job of the back-substitution ran on a helper, and on one thread none did.
#[test]
fn reductions_on_eight_threads() {
    BACK_FORCED.set(true);
    let mut cases = 0;
    for p in COMBINING {
        for seed in 1..=4 {
            for (name, m) in matrices(p, seed) {
                for combined in [None, Some(0x8e31 ^ seed)] {
                    let case = format!("{name}, combined {combined:?}");
                    let one = reduction(&m, combined, &mut budget());
                    let eight = reduction(&m, combined, &mut on_threads(8, false, None));
                    assert_eq!(rows(&eight), rows(&one), "{case}: the made rows");
                    assert_eq!(pivoted(&eight), pivoted(&one), "{case}: the pivots");
                    assert!(eight.backsub_fanned > 0, "{case}: no job on a helper");
                    assert_eq!(one.backsub_fanned, 0, "{case}: a job on one thread");
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 32, "{cases} reductions");
    BACK_FORCED.set(false);
}

/// The `backsub-fanned` fields of a report's round lines, None for a round line without one, each
/// with whether its run is the signature run, whose rounds back-substitute nothing (`reduce_sig`).
fn backsub_fanned(report: &str) -> Vec<(bool, Option<u64>)> {
    let mut signature = false;
    let mut out = Vec::new();
    for l in lines(report) {
        match l.kind.as_str() {
            "run" => signature = l.get("engine") == Some("signature"),
            "round" => out.push((
                signature,
                l.get("backsub-fanned").map(|s| s.parse().expect("a count")),
            )),
            _ => {}
        }
    }
    out
}

/// Test 2, backsub-eight-threads.1, .10, and .12: `dense(6, 3, p, seed)` and `dense(5, 4, p,
/// seed)` over each of `COMBINING`, the seeds of `SEEDS`, signatures on and off, on the thread
/// counts of `COUNTS`:
/// the basis of the call on one thread and its call report's path but for the fields of a banded
/// round that fans out (`unshared_reduce_threads_tests::banded_path`); on more than one thread
/// every round line names `backsub-fanned`, a round of the signature run's 0, and with signatures
/// off some round's is past 0; on one thread no round line names it.
#[test]
fn calls_on_threads() {
    BACK_FORCED.set(true);
    for p in COMBINING {
        for seed in SEEDS {
            for (name, text) in [
                (format!("dense(6, 3, {p}, {seed})"), dense(6, 3, p, seed)),
                (format!("dense(5, 4, {p}, {seed})"), dense(5, 4, p, seed)),
            ] {
                for signatures in [true, false] {
                    let name = format!("{name}, signatures {signatures}");
                    let one = groebner(&text, &params(count(1), seed, signatures));
                    let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
                    assert!(
                        backsub_fanned(r1).iter().all(|(_, f)| f.is_none()),
                        "{name}: backsub-fanned on one thread"
                    );
                    for n in COUNTS {
                        let case = format!("{name}, {n} threads");
                        let got = groebner(&text, &params(count(n), seed, signatures));
                        assert_eq!(basis(&case, &got), b1, "{case}");
                        let r = report_of(&case, &got);
                        assert_eq!(banded_path(r), banded_path(r1), "{case}");
                        let fanned = backsub_fanned(r);
                        assert!(
                            fanned.iter().all(|(_, f)| f.is_some()),
                            "{case}: a round line without backsub-fanned"
                        );
                        assert!(
                            fanned.iter().all(|&(sig, f)| !sig || f == Some(0)),
                            "{case}: a signature round spread"
                        );
                        assert!(
                            signatures || fanned.iter().any(|&(_, f)| f > Some(0)),
                            "{case}: no back-substitution spread"
                        );
                    }
                }
            }
        }
    }
    BACK_FORCED.set(false);
}

// gf2-packed-backsub-threads.15 design-checked -- test 3 keeps backsub-fanned=0 on the rounds in packed rows of fewer made rows than SPLIT_ROWS, as backsub-eight-threads.6 kept the rounds in packed rows on the call's thread, which gf2-packed-backsub-threads changes past SPLIT_ROWS rows, not the test kept whole, which fails where a round in packed rows of that test makes SPLIT_ROWS rows, nor the assertion dropped (not measured)
/// Test 3, the rounds that keep their back-substitution (backsub-eight-threads.6):
/// `dense(6, 3, 2^61 − 1, seed)`, the seeds of `SEEDS`, whose matrices take no bands, and
/// `dense(6, 3, 2, seed)` and `dense(5, 4, 2, seed)` over GF(2), whose rounds in packed rows
/// back-substitute in them, signatures off, on 3 and 8 threads: the basis of the call on one
/// thread; every round line
/// over 2^61 − 1, and every round line in packed rows of fewer made rows than `SPLIT_ROWS`, which
/// `SPLIT_FORCED` off keeps on the call's thread, names `backsub-fanned=0`
/// (gf2-packed-backsub-threads.15).
#[test]
fn bandless_and_packed_rounds_keep_theirs() {
    BACK_FORCED.set(true);
    for seed in SEEDS {
        for (name, text, bandless) in [
            (
                format!("dense(6, 3, 2^61 - 1, {seed})"),
                dense(6, 3, BANDLESS, seed),
                true,
            ),
            (
                format!("dense(6, 3, 2, {seed})"),
                dense(6, 3, 2, seed),
                false,
            ),
            (
                format!("dense(5, 4, 2, {seed})"),
                dense(5, 4, 2, seed),
                false,
            ),
        ] {
            let b1 = basis(&name, &groebner(&text, &params(count(1), seed, false)));
            for n in [3, 8] {
                let case = format!("{name}, {n} threads");
                let got = groebner(&text, &params(count(n), seed, false));
                assert_eq!(basis(&case, &got), b1, "{case}");
                let r = report_of(&case, &got);
                for l in lines(r).iter().filter(|l| l.kind == "round") {
                    let packed = l.get("packed").is_some_and(|w| w != "no");
                    let made: usize = l
                        .get("pivots")
                        .expect("a round line's pivots")
                        .parse()
                        .expect("a count");
                    if bandless || (packed && made < SPLIT_ROWS) {
                        assert_eq!(l.get("backsub-fanned"), Some("0"), "{case}: {l:?}");
                    }
                }
            }
        }
    }
    BACK_FORCED.set(false);
}

/// Test 4, backsub-eight-threads.1: the edge cases over 65521, 2^31 − 1, 2^61 − 1, 2, and ℚ on 2,
/// 3, and 8 threads, signatures on and off: the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    BACK_FORCED.set(true);
    for p in [65521, 2_147_483_647, BANDLESS, 2, 0] {
        for (name, text) in edge(p) {
            for signatures in [true, false] {
                let case = format!("{name} over {p}, signatures {signatures}");
                let one = basis(&case, &groebner(&text, &params(count(1), 1, signatures)));
                for n in COUNTS {
                    let got = basis(&case, &groebner(&text, &params(count(n), 1, signatures)));
                    assert_eq!(got, one, "{case}, {n} threads");
                }
            }
        }
    }
    BACK_FORCED.set(false);
}

/// Test 4, the cofactors (backsub-eight-threads.6): `dense(3, 3, p, 1)` over 65521 and over ℚ,
/// with cofactors and the exact checker, on eight threads: certified, and the basis of the call on
/// one thread.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn cofactors_on_threads() {
    BACK_FORCED.set(true);
    for p in [65521, 0] {
        let text = dense(3, 3, p, 1);
        let with = |n| {
            let mut params = params(count(n), 1, true);
            params.options.cofactors = true;
            params.options.checker = Some(CheckerMode::Exact);
            groebner(&text, &params).unwrap_or_else(|e| panic!("over {p}: {e:?}"))
        };
        // Both are outcomes under the exact checker: it certified them.
        let (a, b) = (with(1), with(8));
        assert_eq!(b.basis, a.basis, "over {p}");
    }
    BACK_FORCED.set(false);
}

/// Test 5, backsub-eight-threads.8: on 3 threads, signatures off, `dense(6, 3, 65521, 1)`, whose
/// back-substitutions spread: a cancel the report's sink raises at the first `round` line returns
/// `Cancel`, a deadline of 1 ms `Deadline`, and a memory ceiling of one page `Memory`; a call after
/// each returns the basis of the call on one thread. Then, without `BACK_FORCED`, the same system
/// on 8 threads: every round line of fewer made rows than `BACK_ROWS` names `backsub-fanned=0`
/// (backsub-eight-threads.5).
#[test]
fn bounds_on_threads() {
    BACK_FORCED.set(true);
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let again = || basis("again", &groebner(&text, &params(count(3), 1, false)));
    let cancel = Cancel::new();
    let mut p = params(count(3), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    BACK_FORCED.set(false);
    let got = groebner(&text, &params(count(8), 1, false));
    assert_eq!(basis("8 threads", &got), one);
    for l in lines(report_of("8 threads", &got))
        .iter()
        .filter(|l| l.kind == "round")
    {
        let made: usize = l
            .get("pivots")
            .expect("a round line's pivots")
            .parse()
            .expect("a count");
        if made < BACK_ROWS {
            assert_eq!(l.get("backsub-fanned"), Some("0"), "{l:?}");
        }
    }
}
