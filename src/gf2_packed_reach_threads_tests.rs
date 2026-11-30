//! gf2-packed-reach-threads, the item's test code: on more than one thread the plain rounds over
//! GF(2) in packed rows that reduce in batches compute their early pivots' reduced rows by the
//! flow over the call's crew, and a call returns what the call on one thread returns, along its
//! path, with the call's bounds kept on every thread
//! (`iterations/0208-gf2-packed-reach-threads/plan.md`, _Test code_, 1 to 3). The oracle is the
//! call on one thread, the call report, and the checker. The systems are
//! `gf2_packed_reduce_threads_tests::systems` and the edge cases over x, y, z
//! (`split_piece_time_tests::EDGE`), of no family of the instance corpus (`WORKFLOW.md`, step 5),
//! each call in milliseconds. Every test sets `PACK_FORCED` and `BATCH_FORCED`, so that every
//! round packs, every round in packed rows on the plain run's path batches on more than one
//! thread, and every flow of more than one early pivot goes over the crew in chunks of one.

use std::collections::HashSet;
use std::time::Duration;

use crate::call_stop_sites_tests::{Case, forced};
use crate::gf2_bound_losses_tests::certified;
use crate::gf2_packed_reduce_threads_tests::{batched_at, batched_path, systems};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, params, report_of};
use crate::shared_tests::stop_of;
use crate::split_piece_time_tests::EDGE;
use crate::systems::boolean;
use crate::unshared_reduce_threads_tests::fanned;
use crate::{Cancel, ReportSink, Stop, groebner};

/// Test 1, gf2-packed-reach-threads.1 to .11: the systems of `systems`, the seeds of `SEEDS`,
/// signatures on and off, the batches forced at 1 row and at 3: on every count of `COUNTS` the
/// basis of the call on one thread, which the exact checker certifies, and the path of the
/// one-thread report but the round lines' `subtracted`; some round line of some call on more than
/// one thread names `fanned` above 0.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn calls_on_every_thread_count() {
    let mut ran = 0;
    for seed in SEEDS {
        for (name, text) in systems(seed) {
            let want = certified(&name, &text, seed);
            for signatures in [false, true] {
                for rows in [1, 3] {
                    let case = format!("{name}, signatures {signatures}, batches of {rows}");
                    let one = batched_at(rows, || {
                        groebner(&text, &params(count(1), seed, signatures))
                    });
                    let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
                    assert_eq!(b1, want, "{case}: one thread");
                    for n in COUNTS {
                        let got = batched_at(rows, || {
                            groebner(&text, &params(count(n), seed, signatures))
                        });
                        let case = format!("{case}, {n} threads");
                        assert_eq!(basis(&case, &got), b1, "{case}");
                        let r = report_of(&case, &got);
                        assert_eq!(batched_path(r), batched_path(r1), "{case}");
                        ran += fanned(r).iter().flatten().sum::<u64>();
                    }
                }
            }
        }
    }
    assert!(ran > 0, "no helper ran a part of a batch or a flow");
}

/// Test 2, gf2-packed-reach-threads.1 and .8: the edge cases of `OBJECTIVES.md` over GF(2) on x,
/// y, z, signatures on and off, the batches forced at 1 row: on every count of `COUNTS` the basis
/// of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    for (k, gens) in EDGE.iter().enumerate() {
        let text = format!("x,y,z\n2\n{gens}\n");
        for signatures in [false, true] {
            let case = format!("edge case {k}, signatures {signatures}");
            let one = basis(
                &case,
                &batched_at(1, || groebner(&text, &params(count(1), 1, signatures))),
            );
            for n in COUNTS {
                let got = batched_at(1, || groebner(&text, &params(count(n), 1, signatures)));
                assert_eq!(basis(&case, &got), one, "{case}, {n} threads");
            }
        }
    }
}

/// Test 3, gf2-packed-reach-threads.9 and .10: `boolean(11, 22, 0xab60)`, one of `systems`'
/// kind, on eight threads, signatures off, the batches forced at 1 row: a cancel the report's sink
/// raises at the first `round` line returns `Cancel`; a deadline of 1 ms returns `Deadline`; a
/// memory ceiling of one page returns `Memory`; a call after each returns the basis of the call on
/// one thread. A stop forced at each site the call on one thread checks, every spend checking,
/// stops the call on four threads there, as `Deadline`, and the sites a call on four threads
/// checks are those of the call on one.
#[test]
fn bounds_on_threads() {
    let text = boolean(11, 22, 0xab60);
    let one = basis(
        "one thread",
        &batched_at(1, || groebner(&text, &params(count(1), 1, false))),
    );
    let again = || {
        basis(
            "again",
            &batched_at(1, || groebner(&text, &params(count(8), 1, false))),
        )
    };
    let cancel = Cancel::new();
    let mut p = params(count(8), 1, false);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = batched_at(1, || groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = batched_at(1, || groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, false);
    p.options.memory = Some(4096);
    let got = batched_at(1, || groebner(&text, &p)).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    let mut on_one = Case::new(text.clone(), "grevlex", false);
    on_one.params.options.signatures = false;
    let mut on_four = Case::new(text, "grevlex", false);
    on_four.params.options.signatures = false;
    on_four.params.options.threads = count(4);
    let (got, sites1) = batched_at(1, || forced(&on_one, None));
    assert!(got.is_ok(), "one thread, forced checks");
    let (got, sites4) = batched_at(1, || forced(&on_four, None));
    assert!(got.is_ok(), "four threads, forced checks");
    let (sites1, sites4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(sites4, sites1);
    for &site in &sites1 {
        let (got, _) = batched_at(1, || forced(&on_four, Some(site)));
        let stop = got.as_ref().err().and_then(stop_of).map(|(s, _)| s);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
}
