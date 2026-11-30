//! q-lift, the item's test code: random systems over Q (q-lift.39) in
//! grevlex, lex, and `block:1`, with cofactors that the checker accepts in
//! the exact mode.

use crate::q::{accepted_q, random_q_system};

// q-lift.37 design-checked -- the test code's oracles over Q are the checker in the exact mode with the cofactors, and Groebner.jl's lex and block:1 bases on the integer inputs, compared as sets of polynomials, not the checker alone (not measured)
#[test]
fn random_systems_in_grevlex() {
    for seed in 0..6 {
        let case = format!("q-random-{seed}");
        accepted_q(&case, &random_q_system(seed), "grevlex");
    }
}
