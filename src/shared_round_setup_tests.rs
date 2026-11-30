//! shared-round-setup, the item's test code: on more than one thread a plain round whose run
//! combines rows and whose matrix takes bands shares its sweeps only where its rows hold
//! `BLOCK_SHARE_ENTRIES` entries a range in the mean, and below that fans its blocks out; every
//! other round keeps the share's own bound; and a call returns what the call on one thread returns,
//! the edge cases among them, with the call's bounds kept
//! (`iterations/0203-shared-round-setup/plan.md`, _Test code_, 1 to 5). The oracle is the call on
//! one thread, its call report's path, and the bounds as `share::long` states them. The systems are
//! `systems::dense` and `reduce_threads_tests::edge`, of no family of the instance corpus
//! (`WORKFLOW.md`, step 5), each call in milliseconds.

use std::time::Duration;

use crate::columns::Row;
use crate::fanout::FANOUT_ENTRIES;
use crate::id::RowId;
use crate::q_replays_threads_tests::{COUNTS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, edge, params, report_of};
use crate::report_tests::lines;
use crate::share::{self, BLOCK_SHARE_ENTRIES, Rows, SHARE_ENTRIES, SHARE_FORCED};
use crate::shared_tests::{COMBINING, stop_of};
use crate::systems::dense;
use crate::unshared_reduce_threads_tests::banded_path;
use crate::{Cancel, ReportSink, Stop, groebner};

/// The prime of test 3's plain run: 2^61 − 1, over `Gf64`, whose matrices take no bands.
/// `fanned_blocks_eight_threads_tests.rs` takes it too.
pub(crate) const BANDLESS: u64 = 2_305_843_009_213_693_951;

/// A matrix of `count` rows, all given, and `entries` entries, each row without a column: what
/// `share::long` reads.
struct Counted {
    count: usize,
    entries: usize,
}

impl Rows for Counted {
    fn width(&self) -> usize {
        0
    }

    fn count(&self) -> usize {
        self.count
    }

    fn given(&self) -> usize {
        self.count
    }

    fn entries(&self) -> usize {
        self.entries
    }

    fn cols(&self, _: RowId) -> Row<'_> {
        Row::Narrow(&[])
    }
}

/// A round line of a call report: its run's engine, its matrix's rows and entries, the sweeps it
/// shared, and the jobs its helpers ran.
struct Round {
    engine: String,
    rows: u64,
    entries: u64,
    shared: u64,
    fanned: u64,
}

/// The round lines of `report`, a call's on more than one thread, each with the engine of the
/// `run` line before it.
fn rounds(case: &str, report: &str) -> Vec<Round> {
    let mut engine = String::new();
    let mut out = Vec::new();
    for line in lines(report) {
        if line.kind == "run" {
            engine = line.get("engine").expect("a run's engine").to_string();
        }
        if line.kind != "round" {
            continue;
        }
        let field = |key: &str| -> u64 {
            line.get(key)
                .unwrap_or_else(|| panic!("{case}: a round line without {key}"))
                .parse()
                .expect("a count")
        };
        out.push(Round {
            engine: engine.clone(),
            rows: field("rows"),
            entries: field("entries"),
            shared: field("shared"),
            fanned: field("fanned"),
        });
    }
    out
}

/// Whether `round`'s matrix holds `bound` entries a range in the mean on `threads` threads, a range
/// a thread.
fn reaches(round: &Round, threads: usize, bound: u64) -> bool {
    round.entries >= round.rows * threads as u64 * bound
}

/// Test 1, shared-round-setup.1, .2, .4, and .7: `share::long` holds where a matrix's rows hold the
/// bound's entries a range in the mean, a range a thread, and not one entry below; rows at
/// `SHARE_ENTRIES` fall short of `BLOCK_SHARE_ENTRIES`; under `SHARE_FORCED` it holds at either
/// bound for a matrix of no entry.
#[test]
fn the_bounds_of_a_share() {
    let per = |bound: u64| usize::try_from(bound).expect("a bound of a few entries");
    for threads in COUNTS {
        for rows in [1, 7, 1000] {
            for bound in [SHARE_ENTRIES, BLOCK_SHARE_ENTRIES] {
                let case = format!("{rows} rows on {threads} threads at {bound} entries a range");
                let at = rows * threads * per(bound);
                let full = Counted {
                    count: rows,
                    entries: at,
                };
                assert!(share::long(&full, threads, bound), "{case}");
                let short = Counted {
                    count: rows,
                    entries: at - 1,
                };
                assert!(
                    !share::long(&short, threads, bound),
                    "{case}, one entry below"
                );
            }
            let own = Counted {
                count: rows,
                entries: rows * threads * per(SHARE_ENTRIES),
            };
            assert!(
                !share::long(&own, threads, BLOCK_SHARE_ENTRIES),
                "{rows} rows on {threads} threads at the share's own bound"
            );
        }
    }
    SHARE_FORCED.set(true);
    let none = Counted {
        count: 1000,
        entries: 0,
    };
    for bound in [SHARE_ENTRIES, BLOCK_SHARE_ENTRIES] {
        assert!(
            share::long(&none, 8, bound),
            "forced, {bound} entries a range"
        );
    }
    SHARE_FORCED.set(false);
}

/// Test 2, shared-round-setup.1, .2, .4, and .5: `dense(6, 3, p, seed)` over the primes that
/// combine rows, seeds 1 and 2, signatures off, on the thread counts of `COUNTS`: the basis of the call
/// on
/// one thread and its report's path but for a banded round's fields that the fan-out changes. No
/// round shares below `BLOCK_SHARE_ENTRIES` entries a range; no round below it whose matrix holds
/// fewer than `FANOUT_ENTRIES` entries shares or fans out; some round fans out that the share's own
/// bound shares; and on 2 threads some round shares.
#[test]
fn plain_rounds_of_short_rows_fan_out() {
    let small = u64::try_from(FANOUT_ENTRIES).expect("2^16 entries");
    for p in COMBINING {
        for seed in 1..=2 {
            let name = format!("dense(6, 3, {p}, {seed})");
            let text = dense(6, 3, p, seed);
            let one = groebner(&text, &params(count(1), seed, false));
            let (b1, r1) = (basis(&name, &one), report_of(&name, &one));
            for n in COUNTS {
                let case = format!("{name}, {n} threads");
                let got = groebner(&text, &params(count(n), seed, false));
                assert_eq!(basis(&case, &got), b1, "{case}");
                let r = report_of(&case, &got);
                assert_eq!(banded_path(r), banded_path(r1), "{case}");
                let rounds = rounds(&case, r);
                for (k, round) in rounds.iter().enumerate() {
                    let long = reaches(round, n, BLOCK_SHARE_ENTRIES);
                    assert!(round.shared == 0 || long, "{case}: round line {k}");
                    if !long && round.entries < small {
                        let ran = (round.shared, round.fanned);
                        assert_eq!(ran, (0, 0), "{case}: round line {k}");
                    }
                }
                assert!(
                    rounds
                        .iter()
                        .any(|r| r.fanned > 0 && reaches(r, n, SHARE_ENTRIES)),
                    "{case}: no round fans out that the share's own bound shares"
                );
                if n == 2 {
                    assert!(
                        rounds.iter().any(|r| r.shared > 0),
                        "{case}: no round shares"
                    );
                }
            }
        }
    }
}

/// Test 3, shared-round-setup.3: the plain run over 2^61 − 1, whose matrices take no bands, on 3
/// threads, and the signature run over 65521 on 2 threads, `dense(6, 3, p, seed)`, seeds 1 and 2:
/// the basis of the call on one thread, and some round of the run shares below
/// `BLOCK_SHARE_ENTRIES` entries a range, by the share's own bound.
#[test]
fn other_rounds_keep_the_share() {
    for seed in 1..=2 {
        for (p, signatures, n, engine) in
            [(BANDLESS, false, 3, "plain"), (65521, true, 2, "signature")]
        {
            let case = format!("dense(6, 3, {p}, {seed}), signatures {signatures}, {n} threads");
            let text = dense(6, 3, p, seed);
            let one = basis(&case, &groebner(&text, &params(count(1), seed, signatures)));
            let got = groebner(&text, &params(count(n), seed, signatures));
            assert_eq!(basis(&case, &got), one, "{case}");
            let rounds = rounds(&case, report_of(&case, &got));
            assert!(
                rounds.iter().any(|r| r.engine == engine
                    && r.shared > 0
                    && !reaches(r, n, BLOCK_SHARE_ENTRIES)),
                "{case}: no {engine} round shares below the bound"
            );
        }
    }
}

/// Test 4, shared-round-setup.1: the edge cases over 65521, 2, and ℚ on the thread counts of
/// `COUNTS`,
/// signatures on and off: the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    for p in [65521, 2, 0] {
        for (name, text) in edge(p) {
            for signatures in [true, false] {
                let case = format!("{name} over {p}, signatures {signatures}");
                let one = basis(&case, &groebner(&text, &params(count(1), 1, signatures)));
                for n in COUNTS {
                    let got = groebner(&text, &params(count(n), 1, signatures));
                    assert_eq!(basis(&case, &got), one, "{case}, {n} threads");
                }
            }
        }
    }
}

/// Test 5, shared-round-setup.1: on 3 threads, signatures off, `dense(6, 3, 65521, 1)`, whose
/// rounds that the share's own bound shares fan out: a cancel the report's sink raises at the
/// first `round` line returns `Cancel`, a deadline of 1 ms `Deadline`, and a memory ceiling of one
/// page `Memory`; a call after each returns the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    let again = || basis("again", &groebner(&text, &params(count(3), 1, false)));
    let cancel = Cancel::new();
    let mut p = params(count(3), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
}
