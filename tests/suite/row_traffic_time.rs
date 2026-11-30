//! row-traffic-time, the item's test code: the edge cases of
//! `OBJECTIVES.md`; the checker on generated systems; a deadline; and one
//! basis over 2^31 − 1 with signatures on and off and with the checker
//! (`iterations/0044-row-traffic-time/plan.md`, _Test code_, 5 and 8, and
//! `iterations/0060-row-traffic-time/plan.md`, _Test code_, 11 and 12).

use std::time::{Duration, Instant};

use grobx::{Error, Stop};

use crate::common::{
    EDGE_BASES, P, P31, bounded, checked, dense, params, random_square, run, run_certified,
};
use crate::large::over;
use crate::orders::assert_canonical;
use crate::q::accepted_q;

/// Test 5: the edge cases over 65521 and ℚ in grevlex, signatures on and
/// off: each basis canonical and certified by the exact checker, and over
/// 65521 as written.
#[test]
fn the_edge_cases() {
    for (case, generators, want) in EDGE_BASES {
        let text = format!("x,y,z\n{P}\n{generators}\n");
        for signatures in [true, false] {
            let mut params = checked(0x7a1e);
            params.options.signatures = signatures;
            let outcome = run_certified(&text, &params);
            let basis = outcome.basis.as_str();
            let name = format!("{case} over {P}, signatures {signatures}");
            assert_canonical(&name, &text, basis, "grevlex");
            assert_eq!(basis, want, "{name}");
        }
        let text = format!("x,y,z\n0\n{generators}\n");
        accepted_q(&format!("{case} over ℚ"), &text, "grevlex");
    }
}

/// Generated systems over 65521: name and text.
fn systems() -> [(&'static str, String); 2] {
    [
        ("cubic-3", dense(3, 3, P, 1)),
        ("square", random_square(P, 2)),
    ]
}

/// Test 8: the oracle. Generated systems over GF(65521) with the checker
/// at an error bound: certified.
#[test]
fn the_checker_certifies_them() {
    for (_, text) in systems() {
        let mut p = params(0x7a22);
        p.options.checker = Some(bounded());
        run_certified(&text, &p);
    }
}

/// Test 11: row-traffic-time.12. A dense cubic system on eight variables over
/// GF(65521), which runs for seconds, under seed 1 with a deadline of
/// 300 ms: the call stops with `Deadline`, no basis, and returns within 1 s
/// past the deadline.
#[test]
fn a_deadline_stops_a_long_call() {
    const DEADLINE: Duration = Duration::from_millis(300);
    let stem = "cubic-8-p65521";
    let text = dense(8, 3, P, 1);
    let mut p = params(1);
    p.options.deadline = Some(DEADLINE);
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
        "{stem}: {got:?}"
    );
    assert!(
        took < DEADLINE + Duration::from_secs(1),
        "{stem}: returned {late:?} past the deadline",
        late = took.saturating_sub(DEADLINE)
    );
}

/// Test 12: generated systems with their
/// characteristic set to 2^31 − 1, in grevlex under seeds 1 and 2: the
/// basis with signatures on and no checker is the basis with signatures
/// on and the exact checker, and the basis with signatures off. The call's
/// exact checker certifies the second.
#[test]
fn cofactors_and_signatures_keep_the_basis_over_2_31() {
    for (stem, text) in systems() {
        let text = over(&text, P31);
        for seed in [1, 2] {
            let name = format!("{stem} over {P31}, seed {seed}");
            let banded = run(&text, &params(seed)).basis;
            let tracked = run_certified(&text, &checked(seed));
            let mut p = params(seed);
            p.options.signatures = false;
            let plain = run(&text, &p).basis;
            assert_eq!(banded, tracked.basis, "{name}: with the checker");
            assert_eq!(banded, plain, "{name}: signatures off");
        }
    }
}
