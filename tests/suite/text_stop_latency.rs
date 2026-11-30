//! text-stop-latency, the item's test code. A call with cofactors stops
//! soon past its deadline and soon after a cancel, both read in its run;
//! generous bounds change no text (text-stop-latency.1 to .9); and
//! the edge cases of `OBJECTIVES.md` hold (plan.md, _Test code_, 6 and 8,
//! and 5 and 7 cut to stops in the run).

use std::thread;
use std::time::{Duration, Instant};

use grobx::{Cancel, CheckerMode, Error, Stop};

use crate::common::{
    EDGE_GENERATORS, P, P31, bounded_checked, dense, generous, long, params, params_in,
    random_square, run, run_certified, with_cofactors, with_cofactors_in,
};
use crate::orders::{accepted_in, assert_canonical};
use crate::q::accepted_q;

/// Test 5: a call with cofactors and a deadline of 200 ms stops in its run
/// with `Deadline`, with no text, within 0.5 s past its deadline.
#[test]
fn a_call_with_cofactors_stops_soon_past_the_deadline() {
    let deadline = Duration::from_millis(200);
    for (name, text) in long() {
        let mut p = with_cofactors(1);
        p.options.deadline = Some(deadline);
        let start = Instant::now();
        let got = grobx::groebner(&text, &p);
        let took = start.elapsed();
        assert!(
            matches!(
                got,
                Err(Error::Stopped {
                    stop: Stop::Deadline,
                    ..
                })
            ),
            "{name}: {got:?}"
        );
        assert!(
            took < deadline + Duration::from_millis(500),
            "{name}: returned {late:?} past the deadline",
            late = took.saturating_sub(deadline)
        );
    }
}

/// The systems of test 6: two over GF(65521) and two over ℚ.
fn systems() -> [(&'static str, String); 4] {
    [
        ("cubic-3-p65521", dense(3, 3, P, 1)),
        ("square-p65521", random_square(P, 2)),
        ("cubic-2-p0", dense(2, 3, 0, 1)),
        ("square-p0", random_square(0, 2)),
    ]
}

/// Test 6, .1 to .9: with a deadline of an hour, a cancel flag never
/// raised, and a memory ceiling of 2^40 bytes, under seeds 1 and 2, each
/// basis and each cofactor text is that of the call without bounds, and
/// over GF(65521) the call's checker at an error bound certifies the
/// result. With the exact checker the call on cubic-3-p65521 is certified.
#[test]
fn generous_bounds_change_no_text() {
    for (name, text) in systems() {
        let over_q = text.lines().nth(1) == Some("0");
        for seed in [1, 2] {
            let outcome = run(&text, &generous(params(seed)));
            let plain = run(&text, &params(seed));
            assert_eq!(outcome.basis, plain.basis, "{name}, seed {seed}");
            let mut tracked = if over_q {
                with_cofactors(seed)
            } else {
                bounded_checked(seed)
            };
            tracked.options.cofactors = true;
            let bounded = run(&text, &generous(tracked));
            let free = run(&text, &with_cofactors(seed));
            assert_eq!(bounded.basis, free.basis, "{name}, seed {seed}");
            assert_eq!(bounded.cofactors, free.cofactors, "{name}, seed {seed}");
        }
    }
    let text = dense(3, 3, P, 1);
    let mut p = generous(with_cofactors(1));
    p.options.checker = Some(CheckerMode::Exact);
    run_certified(&text, &p);
}

/// Test 7: a cancel raised from another thread 100 ms into a long call
/// with cofactors over ℚ stops the call, in its run, with `Cancel` within
/// 0.5 s of the raise.
#[test]
fn a_cancel_stops_a_call_with_cofactors_soon() {
    let [_, (name, text)] = long();
    let at = Duration::from_millis(100);
    let cancel = Cancel::new();
    let mut p = with_cofactors(1);
    p.options.cancel = Some(cancel.clone());
    let stopper = thread::spawn(move || {
        thread::sleep(at);
        cancel.set();
        Instant::now()
    });
    let got = grobx::groebner(&text, &p);
    let ended = Instant::now();
    let raised = stopper.join().unwrap();
    assert!(
        matches!(
            got,
            Err(Error::Stopped {
                stop: Stop::Cancel,
                ..
            })
        ),
        "{name}: {got:?}"
    );
    assert!(
        ended.saturating_duration_since(raised) < Duration::from_millis(500),
        "{took:?} after the raise",
        took = ended.saturating_duration_since(raised)
    );
}

/// Test 8, .1: the edge cases over GF(65521), GF(2^31 − 1), and ℚ, in
/// grevlex, lex, and `block:1`. With generous bounds each basis and
/// cofactor text is the one without bounds, and the basis is canonical; a
/// call with the exact checker and no bounds is certified by it; with a
/// deadline of zero each call stops with `Deadline`.
#[test]
fn the_edge_cases() {
    for (case, generators) in EDGE_GENERATORS {
        for p in [P, P31, 0] {
            let text = format!("x,y,z\n{p}\n{generators}\n");
            for order in ["grevlex", "lex", "block:1"] {
                let name = format!("{case} over {p} in {order}");
                let free = run(&text, &params_in(order, 0x7e47)).basis;
                let bounded = run(&text, &generous(params_in(order, 0x7e47)));
                assert_eq!(bounded.basis, free, "{name}");
                if p == 0 {
                    accepted_q(&name, &text, order);
                } else {
                    assert_canonical(&name, &text, &free, order);
                    accepted_in(&name, &text, order);
                }
                let with = run(&text, &generous(with_cofactors_in(order, 0x7e47)));
                let without = run(&text, &with_cofactors_in(order, 0x7e47));
                assert_eq!(with.basis, free, "{name}");
                assert_eq!(with.cofactors, without.cofactors, "{name}");

                let mut zero = params_in(order, 0x7e47);
                zero.options.deadline = Some(Duration::ZERO);
                let got = grobx::groebner(&text, &zero);
                assert!(
                    matches!(
                        got,
                        Err(Error::Stopped {
                            stop: Stop::Deadline,
                            ..
                        })
                    ),
                    "{name}: {got:?}"
                );
            }
        }
    }
}
