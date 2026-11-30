//! row-scan-time, the item's test code: random binomial systems, whose
//! rows hold two entries in wide matrices, with signatures off and on in
//! three orders over four fields, the checker on their results, and the
//! edge cases of `OBJECTIVES.md`
//! (`iterations/0072-row-scan-time/plan.md`, _Test code_, 7 and 8).

use crate::common::{P, P31, agree, checked_in, params_in, systems::random_binomials};
use crate::many_variables_time::{EDGE, P62};

/// The call's exact checker certifies the result in grevlex, signatures
/// off and on.
fn assert_both_accepted(case: &str, text: &str, seed: u64) {
    for signatures in [false, true] {
        let mut params = checked_in("grevlex", seed);
        params.options.signatures = signatures;
        let got = grobx::groebner(text, &params);
        assert!(
            got.is_ok(),
            "{case}, signatures {signatures}: {got:?}\n{text}"
        );
    }
}

/// Test 7, row-scan-time.1 to .10: `random_binomials`, seeds 0 to 5, over
/// 65521, 2^31 − 1, 2^62 − 57, and ℚ, in grevlex, lex, and block:1: the
/// basis texts with signatures off and on are one; in grevlex over 65521
/// and ℚ the call's exact checker certifies both results.
#[test]
fn binomial_systems() {
    for p in [P, P31, P62, 0] {
        for seed in 0..6 {
            let text = random_binomials(p, seed);
            for order in ["grevlex", "lex", "block:1"] {
                let case = format!("binomials {seed} over {p} in {order}");
                agree(&case, &text, &params_in(order, seed));
            }
            if p == P || p == 0 {
                assert_both_accepted(&format!("binomials {seed} over {p}"), &text, seed);
            }
        }
    }
}

/// Test 8: the edge cases on a and b over 65521 and ℚ, signatures off and
/// on: one basis text, the bases known before the call as written, and
/// the call's exact checker certifies both results.
#[test]
fn the_edge_cases() {
    for p in [P, 0] {
        for (case, generators, known) in EDGE {
            let text = format!("a,b\n{p}\n{generators}\n");
            let case = format!("{case} over {p}");
            let got = agree(&case, &text, &params_in("grevlex", 1));
            if let Some(known) = known {
                assert_eq!(got, known, "{case}");
            }
            assert_both_accepted(&case, &text, 1);
        }
    }
}
