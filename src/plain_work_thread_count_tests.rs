//! plain-work-thread-count, the item's test code: over a field that packs, the bounded run's turns
//! on a call of more than one thread take `PLAIN_SPREAD` times the units they take on one thread,
//! and the signature run's turns the same units on every thread count
//! (`iterations/0241-plain-work-thread-count/plan.md`, _Test code_, 1 to 6). The oracle is the call
//! without signatures on one thread. The systems are `gf2_bounded_run_losses_tests::systems`'
//! boolean systems and `gf2_input_time_tests::EDGE`'s cases, each call in milliseconds.

use std::num::NonZeroUsize;

use crate::budget::{STOP_FORCED, STOP_SKIPS, Site};
use crate::entry::{GROWTH, PLAIN_SPREAD, PLAIN_WORK, TRIAL_WORK, plain_units, turn_units};
use crate::gf2_bounded_run_losses_tests::{
    Turn, assert_turns, attempt, call, params, runs, systems,
};
use crate::gf2_input_time_tests::EDGE;
use crate::shared_tests::stop_of;
use crate::systems::random_system;
use crate::{Cancel, MonomialOrder, Params, Stop, Threads};

/// The thread counts past one that test 3 calls on.
const SPREAD: [usize; 3] = [2, 3, 8];

/// The most a plain base takes in test 3's bisection: 2^40.
const BISECT_TOP: u64 = 1 << 40;

/// The least plain base, in units, at which test 3 counts a system's plain run long enough to tell
/// the doubled turn from the single.
const LONG_RUN: u64 = 64;

/// `n` as a thread count.
fn count(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("a thread count past 0")
}

/// The parameters of a call over GF(2) in `order` on `threads` threads under `seed` with
/// signatures and its report, `None` for `Threads::All`; and the call's thread count, the
/// machine's for `Threads::All`.
fn on(order: MonomialOrder, threads: Option<usize>, seed: u64) -> (Params, NonZeroUsize) {
    if let Some(n) = threads {
        return (params(order, n, seed, true), count(n));
    }
    let mut p = params(order, 1, seed, true);
    p.options.threads = Threads::All;
    let all = std::thread::available_parallelism().expect("the machine's parallelism");
    (p, all)
}

/// Test 1: the units (plan.md, _Decisions_, .1, .2, and .3): `plain_units` is its base on one
/// thread and `PLAIN_SPREAD` times it on every count past one, saturating at `u64::MAX`; and the
/// turns from it take the plain run's units `GROWTH` times at each later turn and the trial's
/// units as on one thread.
#[test]
fn the_plain_units() {
    const { assert!(PLAIN_SPREAD > 1, "PLAIN_SPREAD exceeds 1") };
    for base in [0, 1, 1 << 20, PLAIN_WORK] {
        assert_eq!(plain_units(count(1), base), base, "base {base}, one thread");
        for n in [2, 3, 4, 8, 28, 64, usize::MAX] {
            assert_eq!(
                plain_units(count(n), base),
                base * PLAIN_SPREAD,
                "base {base}, {n} threads"
            );
        }
    }
    assert_eq!(plain_units(count(8), u64::MAX), u64::MAX);
    assert_eq!(plain_units(count(1), u64::MAX), u64::MAX);
    let spread = plain_units(count(8), PLAIN_WORK);
    assert_eq!(turn_units(0, spread, TRIAL_WORK), PLAIN_WORK * PLAIN_SPREAD);
    assert_eq!(turn_units(1, spread, TRIAL_WORK), TRIAL_WORK);
    assert_eq!(
        turn_units(2, spread, TRIAL_WORK),
        PLAIN_WORK * PLAIN_SPREAD * GROWTH
    );
    assert_eq!(turn_units(3, spread, TRIAL_WORK), TRIAL_WORK * GROWTH);
}

/// The bounds the runs of `got` name, up to a carry or a handover and but for a start in a wider
/// width, each against `turn_units` at its turn's number from `plain` and `trial`.
fn assert_bounds(case: &str, got: &[Turn], plain: u64, trial: u64) {
    let mut turn = 0u32;
    for (k, run) in got.iter().enumerate() {
        if run.why == "carry" || run.why == "handover" {
            break;
        }
        if run.why != "wider" {
            assert_eq!(
                run.bound,
                run.work.is_some().then_some(turn_units(turn, plain, trial)),
                "{case}: run {k}: {got:?}"
            );
        }
        if run.outcome == "outworked" {
            turn += 1;
        }
    }
}

/// Test 2: the bounds a call names (plan.md, _Decisions_, .1, .3, and .5): over GF(2), the boolean
/// systems with the plain base forced to 1 and to 64 and the trial's to 0, on one thread, on two,
/// three, and eight, and on `Threads::All`, in grevlex: the basis of the call without signatures;
/// the turns as `assert_turns` states; each run that started a turn names as its bound
/// `turn_units` at the turn's number from `plain_units` of the call's count and the base, and 0;
/// and on every count past one some call's first run names `PLAIN_SPREAD` times the base, asserted
/// present. In lex on one thread and on eight, the first run's bound alike and the lex basis of
/// the call without signatures.
#[test]
fn the_bounds_by_threads() {
    let counts = [Some(1), Some(2), Some(3), Some(8), None];
    let mut doubled = vec![0usize; counts.len()];
    for (name, text, seed, want) in systems() {
        for (c, &threads) in counts.iter().enumerate() {
            let (p, n) = on(MonomialOrder::Grevlex, threads, seed);
            for base in [1, 64] {
                let case = format!("{name}, {n} threads, base {base}");
                let (basis, lines) = call(&text, &p, Some(base), Some(0));
                assert_eq!(basis, want, "{case}");
                let got = runs(&lines);
                assert_turns(&case, &got);
                assert_bounds(&case, &got, plain_units(n, base), 0);
                if n.get() > 1 && got[0].bound == Some(base * PLAIN_SPREAD) {
                    doubled[c] += 1;
                }
            }
        }
        let without = params(MonomialOrder::Lex, 1, seed, false);
        let (lex, _) = call(&text, &without, None, None);
        for threads in [1, 8] {
            let (p, n) = on(MonomialOrder::Lex, Some(threads), seed);
            let case = format!("{name}, lex, {threads} threads");
            let (basis, lines) = call(&text, &p, Some(64), Some(0));
            assert_eq!(basis, lex, "{case}");
            let got = runs(&lines);
            assert_eq!(
                got[0].bound,
                got[0].work.is_some().then_some(plain_units(n, 64)),
                "{case}: {got:?}"
            );
        }
    }
    for (c, threads) in counts.iter().enumerate() {
        let (_, n) = on(MonomialOrder::Grevlex, *threads, 0);
        if n.get() > 1 {
            assert!(
                doubled[c] > 0,
                "no call on {n} threads named a doubled first bound"
            );
        }
    }
}

/// Whether the call of `text` under `p` with the plain base forced to `base` and the trial's
/// unforced returned the basis from its first run, and the basis.
fn first_ends(text: &str, p: &Params, base: u64) -> (bool, String) {
    let (basis, lines) = call(text, p, Some(base), None);
    let got = runs(&lines);
    (got[0].outcome == "basis", basis)
}

/// The least plain base up to `BISECT_TOP` at which the call of `text` on one thread under `seed`
/// returns the basis from its first run, by bisection.
fn least_base(text: &str, seed: u64) -> u64 {
    let p = params(MonomialOrder::Grevlex, 1, seed, true);
    assert!(
        first_ends(text, &p, BISECT_TOP).0,
        "the first run does not end within {BISECT_TOP} units"
    );
    let (mut low, mut high) = (0u64, BISECT_TOP);
    while low < high {
        let mid = low + (high - low) / 2;
        if first_ends(text, &p, mid).0 {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

/// Test 3: the doubled turn ends the call (plan.md, _Decisions_, .1): over GF(2), for each boolean
/// system on one thread, `w` the least plain base at which the call's first run returns the basis;
/// for each system whose `w` passes `LONG_RUN`, at the base `w − 1` the first run on one thread
/// passes its bound, and on two, three, and eight threads it returns the basis; every basis the
/// call's without signatures; such a system asserted present.
#[test]
fn the_doubled_turn_ends() {
    let mut long = 0;
    for (name, text, seed, want) in systems() {
        let w = least_base(&text, seed);
        if w <= LONG_RUN {
            continue;
        }
        long += 1;
        let one = params(MonomialOrder::Grevlex, 1, seed, true);
        let (ended, basis) = first_ends(&text, &one, w - 1);
        assert!(
            !ended,
            "{name}: one thread at {w} − 1 ended in its first run"
        );
        assert_eq!(basis, want, "{name}: one thread");
        for n in SPREAD {
            let p = params(MonomialOrder::Grevlex, n, seed, true);
            let (ended, basis) = first_ends(&text, &p, w - 1);
            assert!(ended, "{name}: {n} threads at {w} − 1 took the turns");
            assert_eq!(basis, want, "{name}: {n} threads");
        }
    }
    assert!(long > 0, "no system's plain run passed {LONG_RUN} units");
}

/// Test 4: the edge cases (plan.md, _Edge cases_): `gf2_input_time_tests::EDGE` on x, y, z, on one
/// thread, two, and eight, with the plain base forced to 0, to 1, and unforced: the basis of the
/// call without signatures.
#[test]
fn the_edge_cases() {
    for generators in EDGE {
        let text = format!("x,y,z\n2\n{generators}\n");
        let without = params(MonomialOrder::Grevlex, 1, 0xa4c0, false);
        let (want, _) = call(&text, &without, None, None);
        for threads in [1, 2, 8] {
            let p = params(MonomialOrder::Grevlex, threads, 0xa4c0, true);
            for base in [Some(0), Some(1), None] {
                let case = format!("{generators:?}, {threads} threads, base {base:?}");
                let (basis, _) = call(&text, &p, base, None);
                assert_eq!(basis, want, "{case}");
            }
        }
    }
}

/// Test 5: the bounds of _Call parameters_ (plan.md, _Edge cases_): over GF(2), on the boolean
/// system of n = 9 of `systems()`, with the plain base at `w − 1` for it as test 3 finds `w`, on
/// two threads and on eight: a cancel raised before the call stops it with `Stop::Cancel`; a
/// memory ceiling of one byte stops it with `Stop::Memory`; and a stop forced at the call's (k +
/// 1)-th full check at `Site::Run`, k = 0 to 6, stops it with `Stop::Deadline`, or, where its runs
/// check there k times or fewer, returns the basis of the call without signatures, and at k = 0
/// stops it.
#[test]
fn the_bounds_kept() {
    let (name, text, seed, want) = systems()
        .into_iter()
        .find(|(name, ..)| name.starts_with("boolean(9,"))
        .expect("the boolean system of n = 9");
    let base = least_base(&text, seed).saturating_sub(1);
    for threads in [2, 8] {
        let p = params(MonomialOrder::Grevlex, threads, seed, true);
        let mut cancelled = p.clone();
        let cancel = Cancel::new();
        cancel.set();
        cancelled.options.cancel = Some(cancel);
        let got = attempt(&text, &cancelled, Some(base), None);
        assert_eq!(
            got.as_ref().err().and_then(stop_of).map(|(s, _)| s),
            Some(Stop::Cancel),
            "{name}, {threads} threads, cancel: {got:?}"
        );
        let mut ceiling = p.clone();
        ceiling.options.memory = Some(1);
        let got = attempt(&text, &ceiling, Some(base), None);
        assert_eq!(
            got.as_ref().err().and_then(stop_of).map(|(s, _)| s),
            Some(Stop::Memory),
            "{name}, {threads} threads, memory: {got:?}"
        );
        for k in 0..=6 {
            STOP_FORCED.set(Some(Site::Run));
            STOP_SKIPS.set(k);
            let got = attempt(&text, &p, Some(base), None);
            STOP_FORCED.set(None);
            STOP_SKIPS.set(0);
            let case = format!("{name}, {threads} threads, stop past {k} checks at Site::Run");
            match got {
                Ok(got) => {
                    assert!(k > 0, "{case}: the first check did not stop the call");
                    assert_eq!(got.basis, want, "{case}");
                }
                Err(e) => assert_eq!(
                    stop_of(&e).map(|(s, _)| s),
                    Some(Stop::Deadline),
                    "{case}: {e:?}"
                ),
            }
        }
    }
}

/// Test 6: the calls without turns (plan.md, _Edge cases_): over GF(2) with cofactors and with
/// signatures off, and over 65521 and ℚ, on two threads and on eight, with the plain base forced
/// to 1 and the trial's to 0: no run line names `outworked` and no `ran` line either; each basis
/// that of the call without signatures.
#[test]
fn the_calls_without_turns() {
    let mut cases: Vec<(String, String, u64, String, bool)> = Vec::new();
    for (name, text, seed, want) in systems() {
        cases.push((
            format!("{name}, cofactors"),
            text.clone(),
            seed,
            want.clone(),
            true,
        ));
        cases.push((format!("{name}, signatures off"), text, seed, want, false));
    }
    for (prime, seed) in [(65521, 0xa4d0), (0, 0xa4d1)] {
        let text = random_system(prime, seed);
        let without = params(MonomialOrder::Grevlex, 1, seed, false);
        let (want, _) = call(&text, &without, None, None);
        cases.push((
            format!("random_system({prime}, {seed:#x})"),
            text,
            seed,
            want,
            false,
        ));
    }
    for (case, text, seed, want, cofactors) in cases {
        for threads in [2, 8] {
            let signatures = cofactors || !case.ends_with("signatures off");
            let mut p = params(MonomialOrder::Grevlex, threads, seed, signatures);
            p.options.cofactors = cofactors;
            let case = format!("{case}, {threads} threads");
            let (basis, lines) = call(&text, &p, Some(1), Some(0));
            assert_eq!(basis, want, "{case}");
            let got = runs(&lines);
            assert!(
                got.iter()
                    .all(|r| r.why != "outworked" && r.outcome != "outworked"),
                "{case}: {got:?}"
            );
        }
    }
}
