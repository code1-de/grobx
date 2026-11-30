//! short-rows-eight-threads, the item's test code: on more than one thread a plain round that
//! combines rows, whose matrix takes no bands and whose blocks fan out, reduces the rows after its
//! first block in the blocks' mode with no probe, every other round's mode the probe's as on one
//! thread, and a reduction and a call return what they return on one thread, the edge cases among
//! them, with the call's bounds kept (`iterations/0222-short-rows-eight-threads/plan.md`, _Test
//! code_, 1 to 5). The oracle is the reduction and the call on one thread, the probe's decision
//! there, and the round lines' `mode`, `zero-rows`, and `fanned`. The systems are
//! `systems::random_binomials`, the random matrices of short rows of `short_row_probe_tests.rs`'
//! test 8, `reduce_threads_tests::edge`, and `split_piece_time_tests::EDGE`, of no family of the
//! instance corpus (`WORKFLOW.md`, step 5), each call in milliseconds.

use std::time::Duration;

use crate::budget::Budget;
use crate::cofactors::NoCofactors;
use crate::cyclic_gap_tests::{Random, led};
use crate::fanout::{FANOUT_ENTRIES, FANOUT_FORCED};
use crate::field::Gf31;
use crate::matrix::{self, BLOCK, Buffers, Combine, Modes, PROBE, Reduction};
use crate::module::Rank1;
use crate::monomial::Dense16;
use crate::q_replays_threads_tests::{COUNTS, basis, count};
use crate::rebuilt_reducer_tests::{Call, call, reported};
use crate::reduce_threads_tests::{CancelAtRound, edge, params};
use crate::report::RoundMode;
use crate::report_tests::Line;
use crate::shared_tests::{budget, plain_rounds, rows, stop_of};
use crate::split_piece_time_tests::EDGE;
use crate::symbolic_threads_crew_tests::on_threads;
use crate::systems::random_binomials;
use crate::{Cancel, MonomialOrder, ReportSink, Stop, groebner};

/// The rows to reduce of test 1's matrices: `BLOCK` + `PROBE` + 4, so that their round probes
/// where its blocks do not fan out.
const TO_REDUCE: usize = BLOCK + PROBE + 4;

/// The random matrix of short rows of `short_row_probe_tests.rs`' test 8 at 65521, seed `seed`,
/// whose rows to reduce number `TO_REDUCE` or more.
fn short_rows(seed: u64) -> Random {
    let m = Random::new(65521, seed, &led(40, TO_REDUCE));
    let to_reduce = m.split().1.len();
    assert!(
        to_reduce >= TO_REDUCE,
        "seed {seed}: {to_reduce} rows to reduce"
    );
    m
}

/// `m`'s reduction, full, with a `Combine` of seed `s` and the run's modes `modes`, on the budget
/// `b`.
fn reduce(m: &Random, modes: &mut Modes, s: u64, b: &mut Budget) -> Reduction<Gf31> {
    matrix::reduce::<Gf31, Dense16, Rank1, NoCofactors>(
        &m.field,
        &m.basis,
        &m.matrix,
        &mut NoCofactors,
        b,
        true,
        Some(&mut Combine::new(s)),
        &mut Buffers::new(),
        None,
        Some(modes),
    )
    .unwrap_or_else(|h| panic!("an unbounded budget: {h:?}"))
}

/// The name of a decision, for a comparison of two.
fn named(mode: Option<RoundMode>) -> String {
    format!("{mode:?}")
}

/// Test 1, short-rows-eight-threads.1 and .2: the random matrices of short rows at 65521, seeds 1 to
/// 6, reduced with a fresh `Modes` on one thread, where the probe decides; on the thread counts of
/// `COUNTS`
/// with a crew under `FANOUT_FORCED` with a fresh `Modes`, where the reduction takes the blocks'
/// mode, some job fans out, no probe decides, and the made rows are the one thread's; and on 8
/// threads under `FANOUT_FORCED` with the one-thread reduction's `Modes`, whose decision stands.
#[test]
fn the_blocks_mode_where_the_blocks_fan_out() {
    for seed in 1..=6u64 {
        let m = short_rows(seed);
        let s = 0x5f0e ^ seed;
        let mut decided = Modes::new();
        let one = reduce(&m, &mut decided, s, &mut budget());
        assert!(
            decided.decision.is_some(),
            "seed {seed}: the probe decided on one thread"
        );
        FANOUT_FORCED.set(true);
        for n in COUNTS {
            let case = format!("seed {seed}, {n} threads");
            let mut fresh = Modes::new();
            let got = reduce(&m, &mut fresh, s, &mut on_threads(n, false, None));
            assert!(
                matches!(got.mode, Some(RoundMode::Blocks)),
                "{case}: the blocks' mode, {mode:?}",
                mode = got.mode
            );
            assert!(got.fanned > 0, "{case}: no job fanned out");
            assert!(
                fresh.decision.is_none(),
                "{case}: a probe decided {decision:?}",
                decision = fresh.decision
            );
            assert_eq!(rows(&got), rows(&one), "{case}: the made rows");
        }
        let held = named(decided.decision);
        let got = reduce(&m, &mut decided, s, &mut on_threads(8, false, None));
        assert!(
            matches!(got.mode, Some(RoundMode::Blocks)),
            "seed {seed}, a decided run: the blocks' mode"
        );
        assert_eq!(
            named(decided.decision),
            held,
            "seed {seed}: the run's decision stands"
        );
        assert_eq!(
            rows(&got),
            rows(&one),
            "seed {seed}, a decided run: the made rows"
        );
        FANOUT_FORCED.set(false);
    }
}

/// Test 2, short-rows-eight-threads.1: the matrices of test 1, whose entries lie below
/// `FANOUT_ENTRIES`, on the thread counts of `COUNTS` without `FANOUT_FORCED`: no job fans out, the
/// probe
/// decides, the reduction takes the one-thread reduction's mode, and the made rows are its rows.
#[test]
fn the_probe_where_the_blocks_do_not_fan_out() {
    for seed in 1..=6u64 {
        let m = short_rows(seed);
        assert!(
            m.matrix.entries() < FANOUT_ENTRIES,
            "seed {seed}: {entries} entries",
            entries = m.matrix.entries()
        );
        let s = 0x5f0e ^ seed;
        let one = reduce(&m, &mut Modes::new(), s, &mut budget());
        for n in COUNTS {
            let case = format!("seed {seed}, {n} threads");
            let mut modes = Modes::new();
            let got = reduce(&m, &mut modes, s, &mut on_threads(n, false, None));
            assert_eq!(got.fanned, 0, "{case}: a job fanned out");
            assert!(modes.decision.is_some(), "{case}: the probe decided");
            assert_eq!(named(got.mode), named(one.mode), "{case}: the mode");
            assert_eq!(rows(&got), rows(&one), "{case}: the made rows");
        }
    }
}

/// The parameters of test 3's calls: `rebuilt_reducer_tests::reported` in grevlex, its report on
/// and its signatures off, on `n` threads.
fn on(n: usize) -> crate::Params {
    let mut p = reported(MonomialOrder::Grevlex);
    p.options.threads = count(n);
    p
}

/// A count field of a round line.
fn field(case: &str, l: &Line, key: &str) -> u64 {
    l.get(key)
        .unwrap_or_else(|| panic!("{case}: a round line without {key}"))
        .parse()
        .expect("a count")
}

/// Test 3, short-rows-eight-threads.1: `random_binomials(65521, s)`, seeds 1 to 4, signatures off.
/// On one thread some plain round of the four names `mode=rows`. On the thread counts of `COUNTS`
/// under
/// `FANOUT_FORCED` every plain round that names a mode names `blocks` and holds no `zero-rows`, some
/// plain round fans out, and the basis is the one thread's. On the thread counts of `COUNTS`
/// without
/// `FANOUT_FORCED` each plain round that fans nothing out names the mode of the same round on one
/// thread, the round of its number with its given rows and pivots, and the basis is the one
/// thread's.
#[test]
fn calls_on_threads() {
    let mut rows_mode = 0;
    let mut kept = 0;
    for s in 1..=4 {
        let text = random_binomials(65521, s);
        let one: Call = call(&text, &on(1));
        let alone: Vec<(u64, u64, u64, Option<String>)> = plain_rounds(&one.1)
            .iter()
            .map(|l| {
                let case = format!("seed {s}, one thread");
                (
                    field(&case, l, "number"),
                    field(&case, l, "given"),
                    field(&case, l, "pivots"),
                    l.get("mode").map(str::to_string),
                )
            })
            .collect();
        rows_mode += alone
            .iter()
            .filter(|r| r.3.as_deref() == Some("rows"))
            .count();
        for n in COUNTS {
            let case = format!("seed {s}, {n} threads, forced");
            FANOUT_FORCED.set(true);
            let got = call(&text, &on(n));
            FANOUT_FORCED.set(false);
            assert_eq!(got.0, one.0, "{case}: the basis");
            let mut fanned = 0;
            for l in plain_rounds(&got.1) {
                if let Some(mode) = l.get("mode") {
                    assert_eq!(mode, "blocks", "{case}: the mode");
                    assert!(l.get("zero-rows").is_none(), "{case}: zero-rows");
                }
                fanned += field(&case, l, "fanned");
            }
            assert!(fanned > 0, "{case}: no plain round fanned out");
            let case = format!("seed {s}, {n} threads");
            let got = call(&text, &on(n));
            assert_eq!(got.0, one.0, "{case}: the basis");
            for l in plain_rounds(&got.1) {
                if field(&case, l, "fanned") > 0 {
                    continue;
                }
                let key = (
                    field(&case, l, "number"),
                    field(&case, l, "given"),
                    field(&case, l, "pivots"),
                );
                if let Some(same) = alone.iter().find(|r| (r.0, r.1, r.2) == key) {
                    assert_eq!(
                        l.get("mode"),
                        same.3.as_deref(),
                        "{case}: round {number} keeps the probe's mode",
                        number = key.0
                    );
                    if same.3.as_deref() == Some("rows") {
                        kept += 1;
                    }
                }
            }
        }
    }
    assert!(
        rows_mode > 0,
        "no binomial round takes the rows' mode on one thread"
    );
    assert!(
        kept > 0,
        "no round that fans nothing out keeps the rows' mode on more threads"
    );
}

/// Test 4, short-rows-eight-threads.1: the edge cases of `reduce_threads_tests::edge` over 65521,
/// 2^31 − 1, and ℚ, those of `split_piece_time_tests::EDGE` over 65521 and ℚ, and
/// `random_binomials(p, s)` over 2^31 − 1 and ℚ, seeds 1 and 2, on the thread counts of `COUNTS`
/// under
/// `FANOUT_FORCED`, signatures on and off: the basis of the call on one thread.
#[test]
fn edge_cases_and_fields_on_threads() {
    let mut systems: Vec<(String, String)> = Vec::new();
    for p in [65521, 2_147_483_647, 0] {
        for (name, text) in edge(p) {
            systems.push((format!("{name} over {p}"), text));
        }
    }
    for p in [65521, 0] {
        for (i, system) in EDGE.iter().enumerate() {
            systems.push((
                format!("EDGE {i} over {p}"),
                format!("x,y,z\n{p}\n{system}\n"),
            ));
        }
    }
    for p in [2_147_483_647, 0] {
        for s in 1..=2 {
            systems.push((format!("binomials {s} over {p}"), random_binomials(p, s)));
        }
    }
    for (name, text) in &systems {
        for signatures in [false, true] {
            let one = basis(name, &groebner(text, &params(count(1), 1, signatures)));
            FANOUT_FORCED.set(true);
            for n in COUNTS {
                let case = format!("{name}, signatures {signatures}, {n} threads");
                let got = basis(&case, &groebner(text, &params(count(n), 1, signatures)));
                assert_eq!(got, one, "{case}");
            }
            FANOUT_FORCED.set(false);
        }
    }
}

/// Test 5, short-rows-eight-threads.1: on 3 threads, signatures off, `random_binomials(65521, 1)`
/// under `FANOUT_FORCED`: a cancel the report's sink raises at the first `round` line returns
/// `Cancel`, and a memory ceiling of one page `Memory`; a deadline of 0, 1, 2, 4, 8, 16, and 32 ms
/// returns no basis where it stops the call and the unbounded call's basis where it does not; a
/// call after each returns the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    let text = random_binomials(65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, false)));
    FANOUT_FORCED.set(true);
    let again = || basis("again", &groebner(&text, &params(count(3), 1, false)));
    let cancel = Cancel::new();
    let mut p = params(count(3), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, false);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    for ms in [0, 1, 2, 4, 8, 16, 32] {
        let mut p = params(count(3), 1, false);
        p.options.deadline = Some(Duration::from_millis(ms));
        match groebner(&text, &p) {
            Ok(got) => assert_eq!(got.basis, one, "{ms} ms: the basis"),
            Err(e) => {
                let stop = stop_of(&e).map(|s| s.0);
                assert_eq!(stop, Some(Stop::Deadline), "{ms} ms: {e:?}");
            }
        }
        assert_eq!(again(), one);
    }
    FANOUT_FORCED.set(false);
}
