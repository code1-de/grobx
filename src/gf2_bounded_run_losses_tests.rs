//! gf2-bounded-run-losses, the item's test code: over a field that packs,
//! a call takes turns between the plain run and the signature run, each
//! from the input under a bound on its row work that grows by `GROWTH` at
//! the engine's next turn, until a run ends; a turn's bound holds over its
//! starts in wider widths (`iterations/0237-gf2-bounded-run-losses/plan.md`,
//! _Test code_, 1 to 9).

use std::num::NonZeroUsize;

use crate::budget::{STOP_FORCED, STOP_SKIPS, Site, TRIAL_FORCED, WORK_FORCED};
use crate::entry::{GROWTH, PLAIN_WORK, TRIAL_WORK, turn_units};
use crate::gf2_input_time_tests::EDGE;
use crate::gf2_start_over_tests::reported;
use crate::report_tests::{Line, lines};
use crate::shared_tests::stop_of;
use crate::systems::{boolean, random_system};
use crate::{Cancel, Error, MonomialOrder, Outcome, Params, Stop, Threads};

/// What `f` returns with `WORK_FORCED` at `plain` and `TRIAL_FORCED` at
/// `trial` on this thread, both back to None after.
fn forcing<T>(plain: Option<u64>, trial: Option<u64>, f: impl FnOnce() -> T) -> T {
    WORK_FORCED.set(plain);
    TRIAL_FORCED.set(trial);
    let got = f();
    WORK_FORCED.set(None);
    TRIAL_FORCED.set(None);
    got
}

/// The parameters of a call in `order` on `threads` threads under `seed`,
/// with its report, signatures as `signatures` says.
pub(crate) fn params(order: MonomialOrder, threads: usize, seed: u64, signatures: bool) -> Params {
    let mut p = reported(seed, signatures);
    p.order = order;
    p.options.threads = Threads::Count(NonZeroUsize::new(threads).unwrap());
    p
}

/// What the call of `text` under `params` returns, with the bounds forced
/// as `forcing` forces them.
pub(crate) fn attempt(
    text: &str,
    params: &Params,
    plain: Option<u64>,
    trial: Option<u64>,
) -> Result<Outcome, Error> {
    forcing(plain, trial, || crate::groebner(text, params))
}

/// The basis text and the report's lines of the call of `text` under
/// `params`, the bounds forced, where no bound of the call stopped it.
pub(crate) fn call(
    text: &str,
    params: &Params,
    plain: Option<u64>,
    trial: Option<u64>,
) -> (String, Vec<Line>) {
    let got = attempt(text, params, plain, trial)
        .unwrap_or_else(|e| panic!("the call failed or stopped: {e:?}"));
    let report = got.report.clone().unwrap();
    (got.basis, lines(&report))
}

/// A run as its `run` line and its `ran` line name it: the engine, what
/// decided it, and why it started; and how it ended, with the row work it
/// spent and its bound where the line names them.
#[derive(Debug)]
pub(crate) struct Turn {
    pub(crate) engine: String,
    pub(crate) by: String,
    pub(crate) why: String,
    pub(crate) outcome: String,
    pub(crate) work: Option<u64>,
    pub(crate) bound: Option<u64>,
}

/// The call's runs in their order, each `run` line with the `ran` line
/// after it.
pub(crate) fn runs(lines: &[Line]) -> Vec<Turn> {
    let mut got: Vec<Turn> = Vec::new();
    for l in lines {
        let get = |k: &str| l.get(k).unwrap_or_default().to_string();
        let num = |k: &str| l.get(k).map(|v| v.parse::<u64>().unwrap());
        match l.kind.as_str() {
            "run" => got.push(Turn {
                engine: get("engine"),
                by: get("engine-by"),
                why: get("why"),
                outcome: String::new(),
                work: None,
                bound: None,
            }),
            "ran" => {
                let turn = got.last_mut().expect("a ran line after its run line");
                turn.outcome = get("outcome");
                turn.work = num("work");
                turn.bound = num("bound");
            }
            _ => {}
        }
    }
    got
}

/// Asserts the turns of a call whose runs `got` are, over a field that
/// packs: the first the plain run by its field for the start; each run
/// that passed its bound followed by the other engine's for `outworked`, a
/// signature run's by the plain run by its field, a plain run's by the
/// signature run, or by the same engine's in a wider width, its `ran`
/// line naming its row work and its bound, a signature run's row work
/// past the bound, where a plain run's may lie at or below it after a
/// halt by the projection (gf2-bound-losses.7); and the last ended with
/// the basis. Returns the turns: the runs that passed their bounds and
/// one.
pub(crate) fn assert_turns(case: &str, got: &[Turn]) -> usize {
    let first = got.first().unwrap_or_else(|| panic!("{case}: no run line"));
    assert_eq!(
        (first.engine.as_str(), first.by.as_str(), first.why.as_str()),
        ("plain", "field", "start"),
        "{case}: the first run line: {got:?}"
    );
    let mut turns = 1;
    for (k, pair) in got.windows(2).enumerate() {
        let (before, next) = (&pair[0], &pair[1]);
        if next.why == "wider" {
            assert_eq!(before.outcome, "overflow", "{case}: run {k}: {got:?}");
            assert_eq!(before.engine, next.engine, "{case}: run {k}: {got:?}");
            continue;
        }
        if before.outcome != "outworked" {
            continue;
        }
        turns += 1;
        let at = k + 1;
        assert_eq!(next.why, "outworked", "{case}: run {at}: {got:?}");
        let want = if before.engine == "plain" {
            ("signature", "signatures")
        } else {
            ("plain", "field")
        };
        assert_eq!(
            (next.engine.as_str(), next.by.as_str()),
            want,
            "{case}: run {at}: {got:?}"
        );
        let (work, bound) = (before.work.unwrap(), before.bound.unwrap());
        assert!(
            work > bound || before.engine == "plain",
            "{case}: run {k} outworked at {work} of {bound}"
        );
    }
    assert_eq!(
        got.last().unwrap().outcome,
        "basis",
        "{case}: the last run: {got:?}"
    );
    turns
}

/// Test 1: the units of each turn (plan.md, _Decisions_, .1, .6, .7, and
/// .8): the first turn the plain base, the second the trial's base, each
/// later turn of an engine `GROWTH` times its turn before, a base of 0
/// growing from 1, saturating at `u64::MAX`, and never falling from one
/// turn of an engine to its next.
#[test]
fn the_turns_units() {
    let (p, t) = (PLAIN_WORK, TRIAL_WORK);
    assert_eq!(turn_units(0, p, t), p);
    assert_eq!(turn_units(1, p, t), t);
    assert_eq!(turn_units(2, p, t), p * GROWTH);
    assert_eq!(turn_units(3, p, t), t * GROWTH);
    assert_eq!(turn_units(4, p, t), p * GROWTH * GROWTH);
    assert_eq!(turn_units(5, p, t), t * GROWTH * GROWTH);
    assert_eq!(turn_units(0, 0, 0), 0);
    assert_eq!(turn_units(1, 0, 0), 0);
    assert_eq!(turn_units(2, 0, 0), GROWTH);
    assert_eq!(turn_units(3, 0, 5), 5 * GROWTH);
    assert_eq!(turn_units(200, p, t), u64::MAX);
    assert_eq!(turn_units(u32::MAX, 1, 1), u64::MAX);
    assert_eq!(turn_units(u32::MAX - 1, 0, 0), u64::MAX);
    for (plain, trial) in [(p, t), (0, 0), (1, 3), (u64::MAX, 0)] {
        for k in 0..140 {
            assert!(
                turn_units(k + 2, plain, trial) >= turn_units(k, plain, trial),
                "turn {k} of ({plain}, {trial})"
            );
        }
    }
}

/// The boolean systems of tests 2, 3, and 7: `boolean(n, 2n, seed)` for n
/// = 6 to 10, each with its name and the basis of the call without
/// signatures on one thread.
pub(crate) fn systems() -> Vec<(String, String, u64, String)> {
    (6..=10usize)
        .map(|n| {
            let seed = 0xa3b0 + n as u64;
            let text = boolean(n, 2 * n, seed);
            let without = params(MonomialOrder::Grevlex, 1, seed, false);
            let (want, _) = call(&text, &without, None, None);
            (
                format!("boolean({n}, {m}, {seed:#x})", m = 2 * n),
                text,
                seed,
                want,
            )
        })
        .collect()
}

/// Test 2: over GF(2), the boolean systems with both bases forced to 0, to
/// 1, and to the constants, and the plain base alone forced to 0: one
/// basis, the call's without signatures; the runs take their turns as
/// `assert_turns` states; and at both bases 0 a call takes three turns or
/// more, asserted present.
#[test]
fn the_turns_basis() {
    let mut three = 0;
    for (name, text, seed, want) in systems() {
        let p = params(MonomialOrder::Grevlex, 1, seed, true);
        for (plain, trial) in [
            (Some(0), Some(0)),
            (Some(1), Some(1)),
            (Some(0), None),
            (None, None),
        ] {
            let case = format!("{name}, forced ({plain:?}, {trial:?})");
            let (basis, lines) = call(&text, &p, plain, trial);
            assert_eq!(basis, want, "{case}");
            let turns = assert_turns(&case, &runs(&lines));
            if (plain, trial) == (Some(0), Some(0)) && turns >= 3 {
                three += 1;
            }
        }
    }
    assert!(three > 0, "no call at both bases 0 took a third turn");
}

/// Test 3: the bounds the turns name (plan.md, _Decisions_, .4 and .9): in
/// the calls of test 2 at both bases 0, the `ran` line of each run that
/// started a turn names the turn's units as its bound, `turn_units` at the
/// turn's number from 0 with both bases 0, and its row work; and with the
/// trial's base at the constant, the plain run's turn alone passes its
/// bound and the signature run's turn ends the call.
#[test]
fn the_turns_bounds() {
    for (name, text, seed, _) in systems() {
        let p = params(MonomialOrder::Grevlex, 1, seed, true);
        let (_, lines) = call(&text, &p, Some(0), Some(0));
        let got = runs(&lines);
        let mut turn = 0u32;
        for (k, run) in got.iter().enumerate() {
            if run.why == "carry" || run.why == "handover" {
                break;
            }
            if run.why != "wider" {
                assert_eq!(
                    run.bound,
                    run.work.is_some().then_some(turn_units(turn, 0, 0)),
                    "{name}: run {k}: {got:?}"
                );
            }
            if run.outcome == "outworked" {
                turn += 1;
            }
        }
        let (_, lines) = call(&text, &p, Some(0), None);
        let got = runs(&lines);
        let outworked = got.iter().filter(|r| r.outcome == "outworked").count();
        assert_eq!(outworked, 1, "{name}: {got:?}");
        assert_eq!(got[1].engine, "signature", "{name}: {got:?}");
        assert_ne!(got[1].outcome, "outworked", "{name}: {got:?}");
    }
}

/// Test 4: the edge cases over GF(2) on x, y, z (plan.md, _Edge cases_),
/// in grevlex on one thread and on eight, with both bases forced to 0 and
/// unforced: the basis of the call without signatures.
#[test]
fn the_edge_cases() {
    for generators in EDGE {
        let text = format!("x,y,z\n2\n{generators}\n");
        let without = params(MonomialOrder::Grevlex, 1, 0xa3c0, false);
        let (want, _) = call(&text, &without, None, None);
        for threads in [1, 8] {
            let p = params(MonomialOrder::Grevlex, threads, 0xa3c0, true);
            for (plain, trial) in [(Some(0), Some(0)), (None, None)] {
                let case = format!("{generators:?}, {threads} threads, ({plain:?}, {trial:?})");
                let (basis, _) = call(&text, &p, plain, trial);
                assert_eq!(basis, want, "{case}");
            }
        }
    }
}

/// Test 5: a turn's bound over the widening (plan.md, _Decisions_, .4):
/// over GF(2) a lex call whose staircase passes `Dense4`'s bound, the field
/// equations on x, y, z with D = 8, its zero polynomial among them, and w
/// = x·y beside them, starts over in `Dense8` after its change, with both
/// bases forced to 0 and unforced, on one thread and on eight: its lex
/// basis.
#[test]
fn the_turns_over_the_widening() {
    let cases = [
        (
            "x,y,z\n2\nx^2+x,\ny^2+y,\nz^2+z\n",
            "[z^2+z,\ny^2+y,\nx^2+x]:\n",
        ),
        (
            "x,y,z\n2\nx^2+x,\n0,\ny^2+y,\nz^2+z\n",
            "[z^2+z,\ny^2+y,\nx^2+x]:\n",
        ),
        (
            "w,x,y,z\n2\nw+x*y,\nw^2+w,\nx^2+x,\ny^2+y,\nz^2+z\n",
            "[z^2+z,\ny^2+y,\nx^2+x,\nw+x*y]:\n",
        ),
    ];
    for (text, want) in cases {
        for threads in [1, 8] {
            let p = params(MonomialOrder::Lex, threads, 0xa3d0, true);
            for (plain, trial) in [(Some(0), Some(0)), (None, None)] {
                let case = format!("{text:?}, {threads} threads, ({plain:?}, {trial:?})");
                let (basis, _) = call(text, &p, plain, trial);
                assert_eq!(basis, want, "{case}");
            }
        }
    }
}

/// Test 6: the bounds of _Call parameters_ in the turns: over GF(2), on
/// `boolean(9, 18, 0xa3e0)` with both bases forced to 0, on one thread and
/// on eight, a cancel raised before the call stops it with `Stop::Cancel`
/// and no basis; a memory ceiling of one byte stops it with `Stop::Memory`;
/// and a stop forced at the call's (k + 1)-th full check at `Site::Run`, k
/// = 0 to 6, stops it with `Stop::Deadline` and no basis, or, where its
/// runs check there k times or fewer, returns the basis of the call
/// without signatures, and at k = 0 stops it.
#[test]
fn the_turns_stopped() {
    let text = boolean(9, 18, 0xa3e0);
    let without = params(MonomialOrder::Grevlex, 1, 0xa3e0, false);
    let (want, _) = call(&text, &without, None, None);
    for threads in [1, 8] {
        let p = params(MonomialOrder::Grevlex, threads, 0xa3e0, true);
        let mut cancelled = p.clone();
        let cancel = Cancel::new();
        cancel.set();
        cancelled.options.cancel = Some(cancel);
        let got = attempt(&text, &cancelled, Some(0), Some(0));
        assert_eq!(
            got.as_ref().err().and_then(stop_of).map(|(s, _)| s),
            Some(Stop::Cancel),
            "{threads} threads, cancel: {got:?}"
        );
        let mut ceiling = p.clone();
        ceiling.options.memory = Some(1);
        let got = attempt(&text, &ceiling, Some(0), Some(0));
        assert_eq!(
            got.as_ref().err().and_then(stop_of).map(|(s, _)| s),
            Some(Stop::Memory),
            "{threads} threads, memory: {got:?}"
        );
        for k in 0..=6 {
            STOP_FORCED.set(Some(Site::Run));
            STOP_SKIPS.set(k);
            let got = attempt(&text, &p, Some(0), Some(0));
            STOP_FORCED.set(None);
            STOP_SKIPS.set(0);
            let case = format!("{threads} threads, stop past {k} checks at Site::Run");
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

/// Test 7: eight threads (plan.md, _Edge cases_): the boolean systems with
/// both bases forced to 0 and unforced, on eight threads: the basis of the
/// call without signatures on one thread, and the turns as `assert_turns`
/// states.
#[test]
fn the_turns_on_eight_threads() {
    for (name, text, seed, want) in systems() {
        let p = params(MonomialOrder::Grevlex, 8, seed, true);
        for (plain, trial) in [(Some(0), Some(0)), (None, None)] {
            let case = format!("{name}, 8 threads, ({plain:?}, {trial:?})");
            let (basis, lines) = call(&text, &p, plain, trial);
            assert_eq!(basis, want, "{case}");
            assert_turns(&case, &runs(&lines));
        }
    }
}

/// Test 8: the calls that take no turns (plan.md, _Edge cases_): over GF(2)
/// with cofactors and with signatures off, and over 65521 and ℚ, with both
/// bases forced to 0: no run line names `outworked` and no `ran` line
/// either; a call with cofactors and a call over another field start in
/// the signature run, and a call with signatures off in the plain run by
/// `signatures-off`; each basis that of the call without signatures.
#[test]
fn the_calls_without_turns() {
    let mut cases = Vec::new();
    for (name, text, seed, want) in systems() {
        let mut cof = params(MonomialOrder::Grevlex, 1, seed, true);
        cof.options.cofactors = true;
        cases.push((
            format!("{name}, cofactors"),
            text.clone(),
            cof,
            want.clone(),
            ("signature", "signatures"),
        ));
        let off = params(MonomialOrder::Grevlex, 1, seed, false);
        cases.push((
            format!("{name}, signatures off"),
            text,
            off,
            want,
            ("plain", "signatures-off"),
        ));
    }
    for (p, seed) in [(65521, 0xa3f0), (0, 0xa3f1)] {
        let text = random_system(p, seed);
        let without = params(MonomialOrder::Grevlex, 1, seed, false);
        let (want, _) = call(&text, &without, None, None);
        let with = params(MonomialOrder::Grevlex, 1, seed, true);
        cases.push((
            format!("random_system({p}, {seed:#x})"),
            text,
            with,
            want,
            ("signature", "signatures"),
        ));
    }
    for (case, text, p, want, first) in cases {
        let (basis, lines) = call(&text, &p, Some(0), Some(0));
        assert_eq!(basis, want, "{case}");
        let got = runs(&lines);
        assert!(
            got.iter()
                .all(|r| r.why != "outworked" && r.outcome != "outworked"),
            "{case}: {got:?}"
        );
        assert_eq!(
            (got[0].engine.as_str(), got[0].by.as_str()),
            first,
            "{case}: {got:?}"
        );
    }
}

/// Test 9: the seed (`OBJECTIVES.md`, _Call parameters_): over GF(2), each
/// boolean system on one thread with both bases forced to 0, called twice
/// under its seed: the same basis and the same report path, the runs'
/// engines, reasons, outcomes, row work, and bounds alike.
#[test]
fn the_turns_by_seed() {
    for (name, text, seed, _) in systems() {
        let p = params(MonomialOrder::Grevlex, 1, seed, true);
        let (a, la) = call(&text, &p, Some(0), Some(0));
        let (b, lb) = call(&text, &p, Some(0), Some(0));
        assert_eq!(a, b, "{name}");
        let key = |r: &Turn| {
            (
                r.engine.clone(),
                r.why.clone(),
                r.outcome.clone(),
                r.work,
                r.bound,
            )
        };
        let ka: Vec<_> = runs(&la).iter().map(key).collect();
        let kb: Vec<_> = runs(&lb).iter().map(key).collect();
        assert_eq!(ka, kb, "{name}");
    }
}
