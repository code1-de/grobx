//! reduce-threads, the item's test code: a call on several threads, its long sweeps shared over
//! its threads, returns what the call on one thread returns, along the same path, with the call's
//! bounds kept on every thread (`iterations/0185-reduce-threads/plan.md`, _Test code_, 1 to 6).
//! The oracle is the call on one thread, its call report, and the checker. The systems are
//! `systems::dense` of degree 3 to 5 and `systems::random_sparse`, of no family of the instance
//! corpus (`WORKFLOW.md`, step 5), each call in milliseconds, and the edge cases written out.
//! Every test but test 6 sets `SHARE_FORCED`, so that every sweep that may share does.

use std::collections::HashSet;
use std::io::{self, Write};
use std::time::Duration;

use crate::call_stop_sites_tests::{Case, forced};
use crate::matrix::{BACK_FORCED, BACK_ROWS};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::report_tests::{Line, lines};
use crate::share::SHARE_FORCED;
use crate::shared_tests::{LIFT_DEADLINE, stop_of};
use crate::systems::{dense, random_sparse};
use crate::{
    Cancel, CheckerMode, Error, MonomialOrder, Outcome, Params, ReportSink, Stop, Threads, groebner,
};

/// The characteristics of test 1: a prime below 2^16, whose rows delay their reduction; the
/// largest prime below 2^31; a prime past 2^31; 2; and 0, ℚ. `symbolic_threads_tests.rs` takes
/// them too.
pub(crate) const CHARACTERISTICS: [u64; 5] =
    [65521, 2_147_483_647, 2_305_843_009_213_693_951, 2, 0];

/// The parameters of a call in grevlex on `threads` under `seed`, the signatures as `signatures`
/// says, with the lift's deadline and the report on. The symbolic-threads tests take it too.
pub(crate) fn params(threads: Threads, seed: u64, signatures: bool) -> Params {
    let mut p = Params::new(MonomialOrder::Grevlex, threads, seed);
    p.options.signatures = signatures;
    p.options.deadline = Some(LIFT_DEADLINE);
    p.options.report = true;
    p
}

/// The systems of test 1 over characteristic `p`, seed `seed`, with their names.
/// `symbolic_threads_tests.rs` takes them too.
pub(crate) fn systems(p: u64, seed: u64) -> Vec<(String, String)> {
    let mut out = vec![(format!("dense(3, 5, {p}, {seed})"), dense(3, 5, p, seed))];
    if p != 0 {
        out.push((format!("dense(4, 4, {p}, {seed})"), dense(4, 4, p, seed)));
        out.push((format!("dense(5, 3, {p}, {seed})"), dense(5, 3, p, seed)));
    }
    if p == 2 {
        out.push((
            format!("random_sparse(6, 2, {seed})"),
            random_sparse(6, 2, seed),
        ));
    }
    out
}

/// Whether `v` is a duration: digits, a point, and six digits.
fn is_duration(v: &str) -> bool {
    v.split_once('.').is_some_and(|(s, f)| {
        !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
            && f.len() == 6
            && f.bytes().all(|b| b.is_ascii_digit())
    })
}

/// The fields of a line that another thread count may change: the call line's `threads`, a
/// run's `shape` (q-replays-threads.5), a round's `shared`, `fanned`, `update-fanned`
/// (gf2-pair-update-threads.16), and `backsub-fanned` (backsub-eight-threads.10), a `combine`
/// line's `fanned` (q-combine-threads.12) and `deferred` (q-combine-eight-threads.4), a `text`
/// line's `fanned` (q-text-threads.12), and an `inter` line's `fanned` (final-inter-threads.7).
/// `path` leaves out the `subtracted` of a round whose back-substitution may run in batches
/// (`backs`).
fn varies(line: &Line, key: &str) -> bool {
    matches!(
        (line.kind.as_str(), key),
        ("call", "threads")
            | ("run", "shape")
            | (
                "round",
                "shared" | "fanned" | "update-fanned" | "backsub-fanned"
            )
            | ("combine", "fanned" | "deferred")
            | ("text" | "inter", "fanned")
    ) || key.starts_with("process-rss-")
}

/// Whether the round line `round` of the run whose `run` line is `run` names a round whose
/// back-substitution may run in batches over the call's crew on more than one thread
/// (`Reducer::back_round`): a round of the plain run over a field with bands, `gf31`, `gf8`, or `gf2`,
/// with no cofactors tracked, that reduced in no packed rows and made `BACK_ROWS` rows or more, or
/// any such round where `BACK_FORCED` holds. Both lines read the same on every thread count.
fn backs(run: &Line, round: &Line) -> bool {
    let made: usize = round
        .get("pivots")
        .expect("a round line's pivots")
        .parse()
        .expect("a count");
    run.get("engine") == Some("plain")
        && run
            .get("field")
            .is_some_and(|f| f == "gf31" || f == "gf8" || f == "gf2")
        && run.get("cofactors") == Some("off")
        && round.get("packed") == Some("no")
        && (BACK_FORCED.get() || made >= BACK_ROWS)
}

// backsub-eight-threads.12 design-checked -- the path leaves out a round line's backsub-fanned, and its subtracted where the round's back-substitution may run in batches by its round line and its run line, as a batch's sweeps subtract the entries its rows leave unreduced, not its subtracted where its backsub-fanned is past 0, which the line on one thread does not name, nor the earlier items' paths kept whole (not measured)
/// A call report's path: its lines but the `alloc` lines, each its kind and its fields but its
/// durations, the fields that `varies` names, and the `subtracted` of a round line whose
/// back-substitution may run in batches (`backs`). The symbolic-threads tests take it too.
pub(crate) fn path(report: &str) -> Vec<(String, Vec<(String, String)>)> {
    // The run line read last.
    let mut run: Option<Line> = None;
    lines(report)
        .into_iter()
        .filter(|l| l.kind != "alloc")
        .map(|l| {
            if l.kind == "run" {
                run = Some(l.clone());
            }
            let spreads = l.kind == "round" && run.as_ref().is_some_and(|run| backs(run, &l));
            let fields = l
                .fields
                .iter()
                .filter(|(k, v)| !(is_duration(v) || varies(&l, k) || spreads && k == "subtracted"))
                .cloned()
                .collect();
            (l.kind.clone(), fields)
        })
        .collect()
}

/// The `shared` fields of a report's round lines, None for a round line without one.
fn shared(report: &str) -> Vec<Option<u64>> {
    lines(report)
        .into_iter()
        .filter(|l| l.kind == "round")
        .map(|l| l.get("shared").map(|s| s.parse().expect("a count")))
        .collect()
}

/// The report of `got`, which the call asked for. The symbolic-threads tests take it too.
pub(crate) fn report_of<'a>(case: &str, got: &'a Result<Outcome, Error>) -> &'a str {
    match got {
        Ok(o) => o.report.as_deref().expect("the report on"),
        Err(e) => panic!("{case}: {e:?}"),
    }
}

/// Test 1, reduce-threads.1, .3, .6, .8, .11, and .13: the systems over every characteristic,
/// signatures on and off, the seeds of `SEEDS`, on every thread count: the basis of the call on one
/// thread, and the call report's path of the one-thread report. On one thread no round line names
/// `shared`; on more every round line names it, and over 65521 some round shares a sweep.
#[test]
fn results_and_reports_on_every_thread_count() {
    SHARE_FORCED.set(true);
    for p in CHARACTERISTICS {
        for seed in SEEDS {
            for (name, text) in systems(p, seed) {
                for signatures in [true, false] {
                    let case = format!("{name}, signatures {signatures}");
                    let one = groebner(&text, &params(count(1), seed, signatures));
                    let (b1, r1) = (basis(&case, &one), report_of(&case, &one));
                    assert!(shared(r1).iter().all(Option::is_none), "{case}: one thread");
                    for n in COUNTS {
                        let got = groebner(&text, &params(count(n), seed, signatures));
                        let case = format!("{case}, {n} threads");
                        assert_eq!(basis(&case, &got), b1, "{case}");
                        let r = report_of(&case, &got);
                        assert_eq!(path(r), path(r1), "{case}");
                        let s = shared(r);
                        assert!(s.iter().all(Option::is_some), "{case}: {s:?}");
                        if p == 65521 && n > 1 {
                            assert!(s.iter().any(|&k| k > Some(0)), "{case}: {s:?}");
                        }
                    }
                }
            }
        }
    }
    SHARE_FORCED.set(false);
}

/// `OBJECTIVES.md`'s edge cases over characteristic `p`, written out without fractions.
/// `symbolic_threads_tests.rs` takes them too.
pub(crate) fn edge(p: u64) -> Vec<(&'static str, String)> {
    vec![
        ("the zero ideal, no generator", format!("x,y\n{p}\n")),
        ("F = (0)", format!("x,y\n{p}\n0\n")),
        ("the unit ideal", format!("x,y\n{p}\nx*y-1,\nx,\ny+3\n")),
        (
            "a Gröbner basis already",
            format!("x,y\n{p}\n3*x+1,\n2*y^2-5\n"),
        ),
        (
            "the zero polynomial among the generators",
            format!("x,y\n{p}\nx^2+y,\n0,\nx*y+1\n"),
        ),
        (
            "an eliminable variable",
            format!("x,y\n{p}\nx-3*y^2,\ny^3-2\n"),
        ),
    ]
}

/// Test 2, reduce-threads.1 and .11: the edge cases over 65521, 2, and ℚ on eight threads return
/// the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    SHARE_FORCED.set(true);
    for p in [65521, 2, 0] {
        for (name, text) in edge(p) {
            let case = format!("{name} over {p}");
            let one = basis(&case, &groebner(&text, &params(count(1), 1, true)));
            let eight = basis(&case, &groebner(&text, &params(count(8), 1, true)));
            assert_eq!(eight, one, "{case}");
        }
    }
    SHARE_FORCED.set(false);
}

/// A report sink that raises `cancel` at the first `round` line it takes.
/// `symbolic_threads_tests.rs` takes it too.
pub(crate) struct CancelAtRound(pub(crate) Cancel);

impl Write for CancelAtRound {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.windows(7).any(|w| w == b" round ") {
            self.0.set();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Test 3, reduce-threads.9: on eight threads, `dense(5, 3, 65521, 1)`: a cancel the report's
/// sink raises at the first `round` line returns `Cancel`; a deadline of 1 ms returns
/// `Deadline`; a memory ceiling of one page returns `Memory`; and a call after each returns the
/// basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    SHARE_FORCED.set(true);
    let text = dense(5, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, true)));
    let again = || basis("again", &groebner(&text, &params(count(8), 1, true)));
    let cancel = Cancel::new();
    let mut p = params(count(8), 1, true);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, true);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1, true);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    SHARE_FORCED.set(false);
}

/// Test 4, reduce-threads.9: a stop forced at each site the call of `dense(4, 4, 65521, 1)` on one
/// thread checks, every spend checking, stops the call on four threads there, as `Deadline`; the
/// sites a call on four threads checks are those of the call on one.
#[test]
fn forced_stops_on_threads() {
    SHARE_FORCED.set(true);
    let text = dense(4, 4, 65521, 1);
    let one = Case::new(text.clone(), "grevlex", false);
    let mut four = Case::new(text, "grevlex", false);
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
    SHARE_FORCED.set(false);
}

/// Test 5, reduce-threads.8: with cofactors and the exact checker on eight threads, certified, the
/// basis and the cofactor text of the call on one thread, and over 65521 no sweep shared; over ℚ
/// the learn runs, which track no cofactors, may share. In lex over 65521 on eight threads, the
/// basis of the call on one thread.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn no_sharing_with_cofactors() {
    SHARE_FORCED.set(true);
    for seed in SEEDS {
        for (p, text) in [(65521, dense(4, 4, 65521, seed)), (0, dense(3, 3, 0, seed))] {
            let with = |threads: Threads| {
                let mut p = params(threads, seed, true);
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
            if p != 0 {
                assert!(shared(r).iter().all(|&s| s == Some(0)), "seed {seed}");
            }
        }
        let text = dense(4, 4, 65521, seed);
        let lex = |threads: Threads| {
            let mut p = params(threads, seed, true);
            p.order = MonomialOrder::Lex;
            basis("lex", &groebner(&text, &p))
        };
        assert_eq!(lex(count(8)), lex(count(1)), "lex, seed {seed}");
    }
    SHARE_FORCED.set(false);
}

/// Test 6, reduce-threads.6 and .7: without `SHARE_FORCED`, `dense(3, 3, 65521, seed)` on eight
/// threads, seeds 1 to 3, whose sweeps are short: the basis of the call on one thread, and no
/// sweep shared.
#[test]
fn a_call_of_short_sweeps() {
    for seed in 1..=3 {
        let text = dense(3, 3, 65521, seed);
        let one = basis(
            "one thread",
            &groebner(&text, &params(count(1), seed, true)),
        );
        let got = groebner(&text, &params(count(8), seed, true));
        assert_eq!(basis("eight threads", &got), one, "seed {seed}");
        let r = report_of("eight threads", &got);
        assert!(shared(r).iter().all(|&s| s == Some(0)), "seed {seed}");
    }
}
