//! table-read-time, the item's test code: the edge cases of
//! `OBJECTIVES.md`, and the checker on dense systems in the signature run
//! and in the plain run (plan.md, _Test code_, 3 and 6). The test profile
//! checks every read the item takes unchecked, so each test runs them
//! checked.

use crate::common::{EDGE_BASES, P, bounded, checked, dense, params, run_certified};
use crate::orders::{accepted_in, assert_canonical};
use crate::q::accepted_q;

/// Test 3: the edge cases over 65521 in grevlex, signatures on and off,
/// with the exact checker, each basis canonical, certified, and as
/// written; over 65521 in lex and `block:1`, certified; and over ℚ in
/// grevlex, certified.
#[test]
fn the_edge_cases() {
    for (case, generators, want) in EDGE_BASES {
        let text = format!("x,y,z\n{P}\n{generators}\n");
        for signatures in [true, false] {
            let mut params = checked(0x7a1c);
            params.options.signatures = signatures;
            let basis = run_certified(&text, &params).basis;
            let name = format!("{case} over {P}, signatures {signatures}");
            assert_canonical(&name, &text, &basis, "grevlex");
            assert_eq!(basis, want, "{name}");
        }
        for order in ["lex", "block:1"] {
            accepted_in(&format!("{case} over {P}"), &text, order);
        }
        let text = format!("x,y,z\n0\n{generators}\n");
        accepted_q(&format!("{case} over ℚ"), &text, "grevlex");
    }
}

/// Test 6: the oracle. A dense cubic system over GF(65521) in the signature run
/// and another in the plain run, signatures off, with the checker at an
/// error bound: certified.
#[test]
fn the_checker_certifies_them() {
    for (seed, signatures) in [(3, true), (4, false)] {
        let mut p = params(0x7a1f);
        p.options.signatures = signatures;
        p.options.checker = Some(bounded());
        run_certified(&dense(4, 3, P, seed), &p);
    }
}
