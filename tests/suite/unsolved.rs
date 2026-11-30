//! gfp-unsolved, the item's test code: calls with the checker and without,
//! signatures on and off, on dense systems, the edge cases, and random
//! systems, each returning the basis of signatures off and certified by the
//! checker; lex calls; and a learned record replayed over its prime and
//! over another (plan.md, _Test code_). How long a call takes in the
//! measuring condition is step 7's to rule.

use grobx::trace::NoTrace;

use crate::common::{
    GFP_UNSOLVED_EDGE, P, P31, bounded_checked, checked, checked_in, dense, params, params_in,
    random_system, run, run_certified,
};
use crate::large::over;

/// With the checker at an error bound, signatures on and off: dense cubic
/// systems over GF(65521) give one basis, and the call certifies it.
#[test]
fn certified_with_signatures_on_and_off() {
    for seed in 1..=3 {
        let text = dense(4, 3, P, seed);
        let mut bases = Vec::new();
        for signatures in [true, false] {
            let mut p = bounded_checked(0xc0f);
            p.options.signatures = signatures;
            bases.push(run_certified(&text, &p).basis);
        }
        assert_eq!(bases[0], bases[1], "seed {seed}: signatures on and off");
    }
}

#[test]
fn the_edge_cases_with_signatures() {
    for &(name, text) in GFP_UNSOLVED_EDGE {
        for p in [7, P, P31] {
            let text = over(text, p);
            let outcome = run_certified(&text, &checked(3));
            let mut off = checked(3);
            off.options.signatures = false;
            let plain = run(&text, &off).basis;
            assert_eq!(
                outcome.basis, plain,
                "{name} over {p}: the plain run's basis"
            );
            assert_eq!(
                run(&text, &params(3)).basis,
                plain,
                "{name} over {p}, no checker: the plain run's basis"
            );
        }
    }
}

#[test]
fn random_systems_with_signatures() {
    for p in [P, P31] {
        for seed in 0..30 {
            let text = random_system(p, seed);
            let on = run_certified(&text, &checked(seed));
            let mut off = params(seed);
            off.options.signatures = false;
            let plain = run(&text, &off).basis;
            assert_eq!(on.basis, plain, "random-p{p}-{seed}\n{text}");
            assert_eq!(
                run(&text, &params(seed)).basis,
                plain,
                "random-p{p}-{seed}, no checker\n{text}"
            );
        }
    }
}

/// A lex call with signatures on and one with the checker return the lex
/// basis of the call with signatures off, and the checker certifies the
/// basis.
#[test]
fn a_lex_call_with_signatures_returns_the_plain_basis() {
    let text = dense(3, 3, P, 1);
    let case = "cubic-3";
    let mut off = params_in("lex", 4);
    off.options.signatures = false;
    let plain = run(&text, &off).basis;
    assert_eq!(run(&text, &params_in("lex", 4)).basis, plain, "{case}");
    let with = run_certified(&text, &checked_in("lex", 4));
    assert_eq!(with.basis, plain, "{case}, checker");
}

/// A learned record replays over its prime to the learned basis, and over
/// another prime to the basis of a call there.
#[test]
fn a_record_replays() {
    for m in [3, 4] {
        let text = dense(m, 3, P, 2);
        let case = format!("cubic-{m}");
        let (outcome, record) = grobx::learn(&text, &params(1), &mut NoTrace).unwrap();
        let again = grobx::replay(&text, &params(2), &record, &mut NoTrace).unwrap();
        assert_eq!(again.basis, outcome.basis, "{case}");
        let other = over(&text, P31);
        let replayed = grobx::replay(&other, &params(2), &record, &mut NoTrace).unwrap();
        assert_eq!(
            replayed.basis,
            run(&other, &params(1)).basis,
            "{case} over {P31}"
        );
    }
}
