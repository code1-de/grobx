//! cofactor-stop-latency, the item's test code (cofactor-stop-latency.1 to
//! .8). Calls with cofactors stop soon past their deadline and soon after a
//! cancel; generous bounds change no result; and the edge cases of
//! `OBJECTIVES.md` hold (plan.md, _Test code_, 6 to 9).

use std::thread;
use std::time::{Duration, Instant};

use grobx::{Cancel, Error, Stop};

use crate::common::{
    EDGE_GENERATORS, P, P31, bounded_checked_in, dense, generous, long, params_in, random_square,
    run, run_certified, with_cofactors, with_cofactors_in,
};
use crate::orders::accepted_in;
use crate::q::accepted_q;

/// Test 6, .1 to .8: a call with cofactors with a deadline of 100, 200, or
/// 300 ms stops with `Deadline`, with no basis and no cofactors, within
/// 0.5 s past the deadline.
#[test]
fn calls_with_cofactors_stop_soon_past_the_deadline() {
    for (name, text) in long() {
        for ms in [100, 200, 300] {
            let deadline = Duration::from_millis(ms);
            let mut p = with_cofactors(1);
            p.options.deadline = Some(deadline);
            let start = Instant::now();
            let got = grobx::groebner(&text, &p);
            let ended = start.elapsed();
            assert!(
                matches!(
                    got,
                    Err(Error::Stopped {
                        stop: Stop::Deadline,
                        ..
                    })
                ),
                "{name} at {ms} ms: {got:?}"
            );
            assert!(
                ended < deadline + Duration::from_millis(500),
                "{name} at {ms} ms: returned {late:?} past the deadline",
                late = ended.saturating_sub(deadline)
            );
        }
    }
}

/// The calls of test 7: name, system, and order.
fn systems() -> [(&'static str, String, &'static str); 4] {
    [
        ("cubic-2-p0", dense(2, 3, 0, 1), "grevlex"),
        ("square-p0", random_square(0, 3), "grevlex"),
        ("cubic-3-p65521", dense(3, 3, P, 1), "lex"),
        ("cubic-2-p65521", dense(2, 3, P, 2), "lex"),
    ]
}

/// Test 7, .1 to .8: with a deadline of an hour, a cancel flag never
/// raised, and a memory ceiling of 2^40 bytes, under seeds 1 and 2, each
/// call with cofactors returns the basis and the cofactor text of the same
/// call without bounds. Over GF(65521) the call's checker at an error bound
/// certifies each.
#[test]
fn generous_bounds_change_no_result() {
    for (stem, text, order) in systems() {
        for seed in [1, 2] {
            let checked = !stem.ends_with("-p0");
            let mut tracked = if checked {
                bounded_checked_in(order, seed)
            } else {
                params_in(order, seed)
            };
            tracked.options.cofactors = true;
            let tracked = generous(tracked);
            let bounded = if checked {
                run_certified(&text, &tracked)
            } else {
                run(&text, &tracked)
            };
            let free = run(&text, &with_cofactors_in(order, seed));
            assert_eq!(bounded.basis, free.basis, "{stem} in {order}, seed {seed}");
            assert_eq!(
                bounded.cofactors, free.cofactors,
                "{stem} in {order}, seed {seed}"
            );
        }
    }
}

/// Test 8, .1: a cancel raised from another thread 100 ms into a long call
/// with cofactors over ℚ stops the call with `Cancel` within 0.5 s of the
/// raise.
#[test]
fn a_cancel_stops_a_call_with_cofactors_soon() {
    let [_, (stem, text)] = long();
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
        "{stem}: {got:?}"
    );
    assert!(
        ended.saturating_duration_since(raised) < Duration::from_millis(500),
        "{took:?} after the raise",
        took = ended.saturating_duration_since(raised)
    );
}

/// Test 9, .1: the edge cases over GF(65521), GF(2^31 − 1), and ℚ, in
/// grevlex, lex, and `block:1`, with cofactors. With generous bounds each
/// basis and cofactor text is the one without bounds, and the basis is the
/// one the exact checker certifies; with a deadline of zero each call
/// stops with `Deadline`.
#[test]
fn the_edge_cases() {
    for (case, generators) in EDGE_GENERATORS {
        for p in [P, P31, 0] {
            let text = format!("x,y,z\n{p}\n{generators}\n");
            for order in ["grevlex", "lex", "block:1"] {
                let name = format!("{case} over {p} in {order}");
                let certified = if p == 0 {
                    accepted_q(&name, &text, order)
                } else {
                    accepted_in(&name, &text, order)
                };
                let free = run(&text, &with_cofactors_in(order, 0x0de7));
                let bounded = run(&text, &generous(with_cofactors_in(order, 0x0de7)));
                assert_eq!(free.basis, certified.basis, "{name}");
                assert_eq!(bounded.basis, free.basis, "{name}");
                assert_eq!(bounded.cofactors, free.cofactors, "{name}");

                let mut zero = with_cofactors_in(order, 0x0de7);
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
