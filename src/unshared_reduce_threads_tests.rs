//! unshared-reduce-threads, the item's test code: on more than one thread a plain round's blocks
//! of combinations reduce in batches over the call's crew, and a call returns what the call on one
//! thread returns, along its path where the rounds take no bands, with the call's bounds kept on
//! every thread (`iterations/0189-unshared-reduce-threads/plan.md`, _Test code_, sub-item 2, 1 to
//! 7). The oracle is the call and the reduction on one thread, the call report, and the checker.
//! The systems are `systems::dense`, `reduce_threads_tests::edge`, and `cyclic_gap_tests::Random`'s
//! matrices, of no family of the instance corpus (`WORKFLOW.md`, step 5), each call in
//! milliseconds. Every test but test 6 sets `FANOUT_FORCED`, so that every round that may fan out
//! does.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::collections::HashSet;
use std::time::Duration;

use crate::budget::Budget;
use crate::call_stop_sites_tests::{Case, forced};
use crate::cyclic_gap_tests::{Random, long, short, with_rest};
use crate::fanout::FANOUT_FORCED;
use crate::field::Gf31;
use crate::matrix::{BLOCK, Combine, Reduction};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, edge, params, path, report_of};
use crate::report_tests::lines;
use crate::shared_tests::{COMBINING, budget, rows, stop_of};
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::dense;
use crate::{Cancel, CheckerMode, MonomialOrder, ReportSink, Stop, Threads, groebner};

/// The characteristics of the calls: 65521, whose rows delay their reduction; 2^31 − 1, which
/// adds p²; and 2^61 − 1, over `Gf64`, which takes no bands. Each combines rows (`combines_rows`).
const CHARACTERISTICS: [u64; 3] = [65521, 2_147_483_647, 2_305_843_009_213_693_951];

/// The fields of a round line with bands that fans out which another thread count may change: its
/// combinations, those that reduced to zero, and the entries subtracted and added
/// (unshared-reduce-threads.7).
const BANDED: [&str; 4] = ["reductions", "zero", "subtracted", "added"];

/// The fields of a `ran` line that sum the round lines' reductions and zeros, which a round with
/// bands that fans out changes (`Stats`).
const RAN_BANDED: [&str; 2] = ["reduced", "zero"];

/// A call report's path, `reduce_threads_tests::path`, its round lines with bands without the
/// fields `BANDED` names, and where a round line has bands its `ran` lines without the fields
/// `RAN_BANDED` names. `shared_round_setup_tests.rs` takes it too.
pub(crate) fn banded_path(report: &str) -> Vec<(String, Vec<(String, String)>)> {
    let lines = path(report);
    let banded = |kind: &str, fields: &[(String, String)]| {
        kind == "round" && fields.iter().any(|(k, v)| k == "bands" && v == "yes")
    };
    let any = lines.iter().any(|(kind, fields)| banded(kind, fields));
    lines
        .into_iter()
        .map(|(kind, fields)| {
            let left: &[&str] = if banded(&kind, &fields) {
                &BANDED
            } else if kind == "ran" && any {
                &RAN_BANDED
            } else {
                &[]
            };
            let fields = fields
                .into_iter()
                .filter(|(k, _)| !left.contains(&k.as_str()))
                .collect();
            (kind, fields)
        })
        .collect()
}

/// The `fanned` fields of a report's round lines, None for a round line without one.
/// `gf2_packed_reduce_threads_tests.rs` takes it too.
pub(crate) fn fanned(report: &str) -> Vec<Option<u64>> {
    lines(report)
        .into_iter()
        .filter(|l| l.kind == "round")
        .map(|l| l.get("fanned").map(|s| s.parse().expect("a count")))
        .collect()
}

/// The systems of test 1 over p under seed, with their names.
fn systems(p: u64, seed: u64) -> Vec<(String, String)> {
    vec![
        (format!("dense(3, 5, {p}, {seed})"), dense(3, 5, p, seed)),
        (format!("dense(4, 4, {p}, {seed})"), dense(4, 4, p, seed)),
        (format!("dense(5, 3, {p}, {seed})"), dense(5, 3, p, seed)),
    ]
}

/// Test 1, unshared-reduce-threads.1, .4, .7, .8, and .14: the systems over every characteristic,
/// the seeds of `SEEDS`, signatures off, on one thread and on every count of `COUNTS`: the basis of
/// the call on one thread, and the call report's path of the one-thread report, the round lines
/// with
/// bands but for the fields `BANDED` names. On one thread no round line names `fanned`; on more
/// every round line names it, and some round fans out.
#[test]
fn calls_on_every_thread_count() {
    FANOUT_FORCED.set(true);
    for p in CHARACTERISTICS {
        for seed in SEEDS {
            for (name, text) in systems(p, seed) {
                let one = groebner(&text, &params(count(1), seed, false));
                let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
                assert!(fanned(r1).iter().all(Option::is_none), "{name}: one thread");
                for n in COUNTS {
                    let case = format!("{name}, {n} threads");
                    let got = groebner(&text, &params(count(n), seed, false));
                    assert_eq!(basis(&case, &got), b1, "{case}");
                    let r = report_of(&case, &got);
                    assert_eq!(banded_path(r), banded_path(r1), "{case}");
                    let f = fanned(r);
                    assert!(f.iter().all(Option::is_some), "{case}: {f:?}");
                    assert!(f.iter().any(|&k| k > Some(0)), "{case}: {f:?}");
                }
            }
        }
    }
    FANOUT_FORCED.set(false);
}

/// The matrices of test 2 over p under seed, each with its name and whether its rows are short:
/// the shapes of `cyclic_gap_tests::blocks_go_from_the_right`, of long rows, which take bands, and
/// of short rows, which take none; and the short shape with 4·`BLOCK` rows before its own, copies
/// of a pivot row (`with_rest`), which make no pivot, so that its blocks grow and the grown block
/// that reaches the shape's own rows stops past `GROWN_PIVOTS`.
fn matrices(p: u64, seed: u64) -> Vec<(String, bool, Random)> {
    let lengthy = long(12 + (seed % 6) as usize, 160 + 8 * seed as usize, 3, 12);
    let brief = short(30 + (seed % 10) as usize, 180 + 6 * seed as usize, 4, 20);
    let base = Random::new(p, 0x7c20 + seed, &brief).split().1.len();
    let mut out = vec![
        (
            format!("long rows, p {p}, seed {seed}"),
            false,
            Random::new(p, 0x7c10 + seed, &lengthy),
        ),
        (
            format!("short rows, p {p}, seed {seed}"),
            true,
            Random::new(p, 0x7c20 + seed, &brief),
        ),
    ];
    if let Some(m) = with_rest(p, 0x7c20 + seed, &brief, base + 4 * BLOCK) {
        out.push((format!("grown blocks, p {p}, seed {seed}"), true, m));
    }
    out
}

/// The columns that hold a pivot at a reduction's end. `fanned_blocks_eight_threads_tests.rs` takes
/// it too.
pub(crate) fn pivoted(reduction: &Reduction<Gf31>) -> Vec<usize> {
    reduction
        .pivot
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_none())
        .map(|(c, _)| c)
        .collect()
}

/// `m`'s reduction, full, with a `Combine` of seed s, on the budget `b`, and the budget's counts
/// over it. `fanned_blocks_eight_threads_tests.rs` takes it too.
pub(crate) fn reduced(m: &Random, s: u64, b: &mut Budget) -> (Reduction<Gf31>, (u64, u64)) {
    let before = b.counts();
    let mut combine = Combine::new(s);
    let reduction = m
        .reduce_in(Some(&mut combine), b)
        .unwrap_or_else(|h| panic!("an unbounded budget: {h:?}"));
    let after = b.counts();
    (reduction, (after.0 - before.0, after.1 - before.1))
}

/// Test 2, unshared-reduce-threads.1, .2, .3, and .6: the matrices of `matrices` over each of
/// `COMBINING`, seeds 1 to 4, reduced by `matrix::reduce` with a `Combine` of the same seed, full,
/// on a budget of eight threads with a crew and on a budget of one thread: the same made rows,
/// entry for entry, after the back-substitution, and the same columns with a pivot; where the rows
/// are short, which take no bands, the same reductions, zeros, and counts.
#[test]
fn matrices_on_threads() {
    FANOUT_FORCED.set(true);
    let mut cases = 0;
    for p in COMBINING {
        for seed in 1..=4 {
            for (name, brief, m) in matrices(p, seed) {
                let (one, c1) = reduced(&m, 0x7c31 ^ seed, &mut budget());
                let (eight, c8) = reduced(&m, 0x7c31 ^ seed, &mut on_threads(8, false, None));
                assert_eq!(rows(&eight), rows(&one), "{name}: the made rows");
                assert_eq!(pivoted(&eight), pivoted(&one), "{name}: the pivots");
                assert!(eight.fanned > 0, "{name}: no job fanned out");
                if brief {
                    assert_eq!(
                        (eight.reductions, eight.zeros, c8),
                        (one.reductions, one.zeros, c1),
                        "{name}: the reductions, the zeros, and the counts"
                    );
                }
                cases += 1;
            }
        }
    }
    assert!(cases >= 16, "{cases} matrices");
    FANOUT_FORCED.set(false);
}

/// Test 3, unshared-reduce-threads.10: on eight threads, `dense(5, 3, 65521, 1)`, signatures off:
/// a cancel the report's sink raises at the first `round` line returns `Cancel`; a deadline of 1 ms
/// returns `Deadline`; a memory ceiling of one page returns `Memory`; and a call after each returns
/// the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    FANOUT_FORCED.set(true);
    let text = dense(5, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let again = || basis("again", &groebner(&text, &params(count(8), 1, false)));
    let cancel = Cancel::new();
    let mut p = params(count(8), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    FANOUT_FORCED.set(false);
}

/// Test 4, unshared-reduce-threads.9 and .10: a stop forced at each site the call of
/// `dense(4, 4, 65521, 1)` on one thread checks, signatures off, every spend checking, stops the
/// call on four threads there, as `Deadline`; the sites a call on four threads checks are those of
/// the call on one.
#[test]
fn forced_stops_on_threads() {
    FANOUT_FORCED.set(true);
    let text = dense(4, 4, 65521, 1);
    let mut one = Case::new(text.clone(), "grevlex", false);
    one.params.options.signatures = false;
    let mut four = Case::new(text, "grevlex", false);
    four.params.options.signatures = false;
    four.params.options.threads = count(4);
    let (got, sites1) = forced(&one, None);
    assert!(got.is_ok(), "one thread, forced checks");
    let (got, sites4) = forced(&four, None);
    assert!(got.is_ok(), "four threads, forced checks");
    let (sites1, sites4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(sites4, sites1);
    for &site in &sites1 {
        let (got, _) = forced(&four, Some(site));
        let stop = got.as_ref().err().and_then(stop_of).map(|s| s.0);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
    FANOUT_FORCED.set(false);
}

/// Test 5, unshared-reduce-threads.1: the edge cases over 65521 and 2^31 − 1 on every count of
/// `COUNTS`, signatures on and off, return the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    FANOUT_FORCED.set(true);
    for p in COMBINING {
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
    FANOUT_FORCED.set(false);
}

/// Test 6, unshared-reduce-threads.5: without `FANOUT_FORCED`, `dense(3, 3, 65521, seed)` on eight
/// threads, seeds 1 to 3, signatures off, whose matrices hold fewer than `FANOUT_ENTRIES` entries:
/// the basis and the report path of the call on one thread, and every round line `fanned=0`.
#[test]
fn a_call_below_the_bound() {
    for seed in 1..=3 {
        let text = dense(3, 3, 65521, seed);
        let one = groebner(&text, &params(count(1), seed, false));
        let (b1, r1) = (basis("one thread", &one), report_of("one thread", &one));
        let got = groebner(&text, &params(count(8), seed, false));
        assert_eq!(basis("eight threads", &got), b1, "seed {seed}");
        let r = report_of("eight threads", &got);
        assert_eq!(path(r), path(r1), "seed {seed}");
        assert!(fanned(r).iter().all(|&f| f == Some(0)), "seed {seed}");
    }
}

/// Test 7, unshared-reduce-threads.4: under `FANOUT_FORCED`, with cofactors and the exact checker
/// on eight threads, over 65521 and over ℚ: certified, the basis and the cofactor text of the call
/// on one thread, and every round line `fanned=0`, as a run that tracks cofactors combines no rows
/// and the lift's replays run on one thread each. In lex over 65521 on eight threads, whose grevlex
/// run fans out, the basis of the call on one thread.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn no_fanout_with_cofactors() {
    FANOUT_FORCED.set(true);
    for seed in SEEDS {
        for (p, text) in [(65521, dense(4, 4, 65521, seed)), (0, dense(3, 3, 0, seed))] {
            let with = |threads: Threads| {
                let mut p = params(threads, seed, false);
                p.options.cofactors = true;
                p.options.checker = Some(CheckerMode::Exact);
                groebner(&text, &p).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"))
            };
            let (a, b) = (with(count(1)), with(count(8)));
            assert_eq!(
                (&b.basis, &b.cofactors),
                (&a.basis, &a.cofactors),
                "over {p}, seed {seed}"
            );
            let r = b.report.as_deref().expect("the report on");
            assert!(
                fanned(r).iter().all(|&f| f == Some(0)),
                "over {p}, seed {seed}"
            );
        }
        let text = dense(4, 4, 65521, seed);
        let lex = |threads: Threads| {
            let mut p = params(threads, seed, false);
            p.order = MonomialOrder::Lex;
            basis("lex", &groebner(&text, &p))
        };
        assert_eq!(lex(count(8)), lex(count(1)), "lex, seed {seed}");
    }
    FANOUT_FORCED.set(false);
}
