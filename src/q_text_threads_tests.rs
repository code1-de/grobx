//! q-text-threads, the item's test code: on more than one thread the basis text over ℚ spreads
//! its pieces over the call's crew and joins them in order, and a call returns the text the call
//! on one thread returns, along the same path under any schedule, with the call's bounds kept on
//! every thread (`iterations/0191-q-text-threads/plan.md`, _Test code_, the item's, 1 to 7). The
//! oracle is the call on one thread, the call report, and the checker. The systems are
//! `text_pieces_tests::wide_linear`'s and `attempt_windows_tests::system`'s linear ones and
//! `q_replays_threads_tests::wide`'s, of no family of the instance corpus (`WORKFLOW.md`, step 5),
//! each call in milliseconds. Every test but test 6 sets `TEXT_FORCED`, so that every text of two
//! pieces or more spreads.

use std::collections::HashSet;
use std::io::{self, Write};
use std::time::Duration;

use rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::attempt_windows_tests::{DENS, denominators, numerators, system};
use crate::budget::{STOP_SKIPS, Site};
use crate::call::built;
use crate::call_stop_sites_tests::{Case, forced};
use crate::chain_tests::EDGE;
use crate::lift::{TEXT_FORCED, TEXT_PIECE_FORCED};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count, params, timeless, wide};
use crate::report_tests::lines;
use crate::shared_tests::stop_of;
use crate::text_pieces_tests::{SHAPES, pieces_of, terms_of, wide_linear};
use crate::{Cancel, CheckerMode, MonomialOrder, Params, ReportSink, Stop, groebner};

/// The piece works of the tests that spread: a piece per term, and pieces of a few terms.
const SPREAD_WORKS: [u64; 2] = [1, 1 << 10];

/// The `fanned` field of the call report's line of the basis text over ℚ, None where the line
/// names none.
fn fanned_of(case: &str, report: &str) -> Option<u64> {
    let found: Vec<Option<u64>> = lines(report)
        .into_iter()
        .filter(|l| l.kind == "text" && l.get("kind") == Some("basis"))
        .map(|l| l.get("fanned").map(|f| f.parse().expect("0 or 1")))
        .collect();
    assert_eq!(found.len(), 1, "{case}: one basis text");
    found[0]
}

/// The outcome of `text` under `p` with the report on, the pieces' work forced to `work` where
/// Some: the basis text and the call report.
fn spread_call(case: &str, text: &str, mut p: Params, work: Option<u64>) -> (String, String) {
    p.options.report = true;
    TEXT_PIECE_FORCED.set(work);
    let got = groebner(text, &p);
    TEXT_PIECE_FORCED.set(None);
    let report = match &got {
        Ok(o) => o
            .report
            .clone()
            .unwrap_or_else(|| panic!("{case}: the report on")),
        Err(e) => panic!("{case}: {e:?}"),
    };
    (basis(case, &got), report)
}

/// The systems of test 1 under `seed`, with their names: `wide_linear`'s of every shape of
/// `SHAPES`, `system`'s of 10 and 30 variables nested, and `wide(2, 40, seed)`.
fn spread_systems(seed: u64) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (k, m) in SHAPES {
        let (text, _, _) = wide_linear(k, m, seed);
        out.push((format!("wide_linear({k}, {m}, {seed})"), text));
    }
    for n in [10, 30] {
        let (name, dens) = DENS[0];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5e9b + seed);
        let ds = denominators(&mut rng, n, 200, dens);
        let nums = numerators(&mut rng, &ds, &vec![200; n]);
        out.push((format!("system({n}, {name}, {seed})"), system(&nums, &ds).0));
    }
    out.push((format!("wide(2, 40, {seed})"), wide(2, 40, seed)));
    out
}

/// Test 1, q-text-threads.1, .2, .5, .8, and .12: the systems of `spread_systems`, seeds 1 to 3,
/// under every work of `SPREAD_WORKS`, on one thread and on every count of `COUNTS`: the basis
/// text of one thread and its pieces; on one thread no `fanned`, on more `fanned=1` where the text
/// holds two pieces or more and `fanned=0` where it holds fewer.
#[test]
fn texts_on_every_thread_count() {
    TEXT_FORCED.set(true);
    for seed in 1..=3 {
        for (name, text) in spread_systems(seed) {
            for work in SPREAD_WORKS {
                let case = format!("{name}, work {work}");
                let (one, r1) = spread_call(&case, &text, params(count(1), seed), Some(work));
                let p1 = pieces_of(&case, &r1);
                assert_eq!(fanned_of(&case, &r1), None, "{case}: one thread");
                for n in COUNTS {
                    let case = format!("{case}, {n} threads");
                    let (got, r) = spread_call(&case, &text, params(count(n), seed), Some(work));
                    assert_eq!(got, one, "{case}");
                    assert_eq!(pieces_of(&case, &r), p1, "{case}");
                    let want = u64::from(p1 >= 2);
                    assert_eq!(fanned_of(&case, &r), Some(want), "{case}");
                }
            }
        }
    }
    TEXT_FORCED.set(false);
}

/// Test 2, q-text-threads.1 and .9: `wide_linear(9, 40)` under a piece per term on four and eight
/// threads, five calls each under one seed: the same basis text and the same call report but for
/// what varies from run to run (`timeless`).
#[test]
fn the_same_text_under_any_schedule() {
    TEXT_FORCED.set(true);
    let (text, _, _) = wide_linear(9, 40, 1);
    for n in [4, 8] {
        let case = format!("{n} threads");
        let (first, r1) = spread_call(&case, &text, params(count(n), 1), Some(1));
        let r1 = timeless(&r1);
        for call in 1..5 {
            let case = format!("{n} threads, call {call}");
            let (got, r) = spread_call(&case, &text, params(count(n), 1), Some(1));
            assert_eq!(got, first, "{case}");
            assert_eq!(timeless(&r), r1, "{case}");
        }
    }
    TEXT_FORCED.set(false);
}

/// A report sink that raises `cancel` at the call report's `verify` line, the lift's last before
/// its texts.
struct CancelAtVerify(Cancel);

impl Write for CancelAtVerify {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if String::from_utf8_lossy(buf)
            .lines()
            .any(|l| l.split(' ').nth(1) == Some("verify"))
        {
            self.0.set();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Test 3, q-text-threads.7: on eight threads, `wide_linear(9, 40)` under a piece per term: a
/// deadline of 1 ms returns `Deadline`; a memory ceiling of one page returns `Memory`; a cancel
/// raised at the `verify` line returns `Cancel`; and a call after each returns the basis text of
/// one thread.
#[test]
fn bounds_on_threads() {
    TEXT_FORCED.set(true);
    TEXT_PIECE_FORCED.set(Some(1));
    let (text, _, _) = wide_linear(9, 40, 2);
    let one = basis("one thread", &groebner(&text, &params(count(1), 2)));
    let again = || basis("again", &groebner(&text, &params(count(8), 2)));
    let mut p = params(count(8), 2);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(8), 2);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    let cancel = Cancel::new();
    let mut p = params(count(8), 2);
    p.options.cancel = Some(cancel.clone());
    p.options.report = true;
    p.options.report_sink = Some(ReportSink::new(CancelAtVerify(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    TEXT_PIECE_FORCED.set(None);
    TEXT_FORCED.set(false);
}

/// Test 4, q-text-threads.7 and .9: `wide_linear(9, 40)` under a piece per term on four threads,
/// every spend checking: the sites the call's full checks name are those of the call on one
/// thread; a stop forced at each of them returns `Deadline`; and a stop at `Site::Text` past its
/// first k full checks, k by tens up to the text's terms, each joined or written with a check at
/// least, returns `Deadline` once every helper has left, and a call after it the basis text.
#[test]
fn stops_in_the_spread() {
    TEXT_FORCED.set(true);
    TEXT_PIECE_FORCED.set(Some(1));
    let (text, want, coefs) = wide_linear(9, 40, 3);
    let mut one = Case::new(text.clone(), "grevlex", false);
    one.params = params(count(1), 3);
    let mut four = Case::new(text.clone(), "grevlex", false);
    four.params = params(count(4), 3);
    let (got, sites1) = forced(&one, None);
    assert_eq!(got.ok().map(|o| o.basis).as_deref(), Some(want.as_str()));
    let (got, sites4) = forced(&four, None);
    assert_eq!(got.ok().map(|o| o.basis).as_deref(), Some(want.as_str()));
    let (s1, s4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(s4, s1);
    for &site in &s1 {
        let (got, _) = forced(&four, Some(site));
        let stop = got.as_ref().err().and_then(stop_of).map(|(s, _)| s);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
    let terms = u64::try_from(terms_of(&coefs)).expect("a count of terms");
    for k in (0..terms).step_by(10) {
        STOP_SKIPS.set(k);
        let (got, _) = forced(&four, Some(Site::Text));
        let stop = got.as_ref().err().and_then(stop_of).map(|(s, _)| s);
        assert_eq!(stop, Some(Stop::Deadline), "past {k}: {got:?}");
        STOP_SKIPS.set(0);
        let again = groebner(&text, &params(count(4), 3));
        assert_eq!(basis(&format!("after {k}"), &again), want, "after {k}");
    }
    STOP_SKIPS.set(0);
    TEXT_PIECE_FORCED.set(None);
    TEXT_FORCED.set(false);
}

/// Test 5, q-text-threads.2: `OBJECTIVES.md`'s edge cases over ℚ (`chain_tests::EDGE`) on the
/// thread counts of `COUNTS` under a piece per term, the seeds of `SEEDS`: the basis text of one
/// thread.
#[test]
fn edge_cases_on_threads() {
    TEXT_FORCED.set(true);
    for seed in SEEDS {
        for (name, text) in EDGE {
            let (one, _) = spread_call(name, text, params(count(1), seed), Some(1));
            for n in COUNTS {
                let case = format!("{name}, {n} threads, seed {seed}");
                let (got, _) = spread_call(&case, text, params(count(n), seed), Some(1));
                assert_eq!(got, one, "{case}");
            }
        }
    }
    TEXT_FORCED.set(false);
}

/// Test 6, q-text-threads.10: without `TEXT_FORCED` and with the pieces unforced, the edge cases
/// and `wide(2, 40, 1)` on eight threads spread no text: every basis text over ℚ names
/// `fanned=0`.
#[test]
fn no_spread_below_the_bound() {
    TEXT_FORCED.set(false);
    let mut texts: Vec<(String, String)> = EDGE
        .iter()
        .map(|&(name, text)| (name.to_owned(), text.to_owned()))
        .collect();
    texts.push(("wide(2, 40, 1)".to_owned(), wide(2, 40, 1)));
    for (name, text) in texts {
        let (_, r) = spread_call(&name, &text, params(count(8), 1), None);
        assert_eq!(fanned_of(&name, &r), Some(0), "{name}");
    }
}

/// Test 7, q-text-threads.11: `wide_linear(3, 5)` with cofactors and the exact checker on four
/// threads under a piece per term: certified, its basis and cofactor text those of one thread; in
/// lex its basis text that of one thread.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn cofactors_and_lex_on_threads() {
    TEXT_FORCED.set(true);
    TEXT_PIECE_FORCED.set(Some(1));
    for seed in SEEDS {
        let (text, want, _) = wide_linear(3, 5, seed);
        let mut one = params(count(1), seed);
        one.options.cofactors = true;
        one.options.checker = Some(CheckerMode::Exact);
        if built(&one).is_err() {
            continue;
        }
        let mut four = one.clone();
        four.options.threads = count(4);
        let a = groebner(&text, &one).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let b = groebner(&text, &four).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        // `b` is an outcome under the exact checker: it certified it.
        assert_eq!(b.basis, want, "seed {seed}");
        assert_eq!(
            (b.basis, b.cofactors),
            (a.basis, a.cofactors),
            "seed {seed}"
        );
        let mut lex = params(count(1), seed);
        lex.order = MonomialOrder::Lex;
        let mut lex4 = lex.clone();
        lex4.options.threads = count(4);
        let a = groebner(&text, &lex).unwrap_or_else(|e| panic!("lex, seed {seed}: {e:?}"));
        let b = groebner(&text, &lex4).unwrap_or_else(|e| panic!("lex, seed {seed}: {e:?}"));
        assert_eq!(b.basis, a.basis, "lex, seed {seed}");
    }
    TEXT_PIECE_FORCED.set(None);
    TEXT_FORCED.set(false);
}
