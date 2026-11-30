//! divisibility-time, the item's test code: the edge cases of
//! `OBJECTIVES.md`, and the checker on dense systems in the plain run and
//! in the signature run (plan.md, _Test code_, 7 and 10).

use crate::common::{EDGE_BASES, P, bounded, checked, dense, params, run_certified};
use crate::orders::{accepted_in, assert_canonical};
use crate::q::accepted_q;

/// Test 7: the edge cases over 65521 in grevlex, signatures on and off,
/// over 65521 in lex, and over ℚ in grevlex: each basis canonical and
/// certified by the exact checker, and over 65521 in grevlex as written.
#[test]
fn the_edge_cases() {
    for (case, generators, want) in EDGE_BASES {
        let text = format!("x,y,z\n{P}\n{generators}\n");
        for signatures in [true, false] {
            let mut params = checked(0xd1f2);
            params.options.signatures = signatures;
            let basis = run_certified(&text, &params).basis;
            let name = format!("{case} over {P}, signatures {signatures}");
            assert_canonical(&name, &text, &basis, "grevlex");
            assert_eq!(basis, want, "{name}");
        }
        accepted_in(&format!("{case} over {P}"), &text, "lex");
        let text = format!("x,y,z\n0\n{generators}\n");
        accepted_q(&format!("{case} over ℚ"), &text, "grevlex");
    }
}

/// Test 10: the oracle. A dense cubic system over GF(65521) in the plain run,
/// signatures off, and another in the signature run, with the checker at
/// an error bound: certified.
#[test]
fn the_checker_certifies_them() {
    for (seed, signatures) in [(1, false), (2, true)] {
        let mut p = params(0xd1f5);
        p.options.signatures = signatures;
        p.options.checker = Some(bounded());
        let got = grobx::groebner(&dense(4, 3, P, seed), &p);
        assert!(got.is_ok(), "seed {seed}: {got:?}");
    }
}
