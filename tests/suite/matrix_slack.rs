//! matrix-slack, the item's test code: the edge cases of `OBJECTIVES.md`,
//! whose matrices take no reservation; and the checker at an error bound on a
//! dense system (plan.md, _Test code_, 6 and 8).

use crate::common::{EDGE_BASES, P, bounded, checked, dense, params, run_certified};
use crate::orders::assert_canonical;
use crate::q::accepted_q;

/// Test 6: the edge cases in grevlex, over 65521 with signatures on and
/// off and over ℚ with them on: each basis canonical and certified by the
/// exact checker, and over 65521 as written.
#[test]
fn the_edge_cases() {
    for (case, generators, want) in EDGE_BASES {
        let text = format!("x,y,z\n{P}\n{generators}\n");
        for signatures in [true, false] {
            let mut params = checked(0x51a0);
            params.options.signatures = signatures;
            let basis = run_certified(&text, &params).basis;
            let name = format!("{case} over {P}, signatures {signatures}");
            assert_canonical(&name, &text, &basis, "grevlex");
            assert_eq!(basis, want, "{name}");
        }
        let text = format!("x,y,z\n0\n{generators}\n");
        accepted_q(&format!("{case} over ℚ"), &text, "grevlex");
    }
}

/// Test 8: the oracle. A dense cubic system over GF(65521) on four variables with
/// the checker at an error bound: certified.
#[test]
fn the_checker_certifies_at_an_error_bound() {
    let mut p = params(0x51a3);
    p.options.checker = Some(bounded());
    run_certified(&dense(4, 3, P, 1), &p);
}
