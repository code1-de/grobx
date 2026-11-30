//! outgrown-round-size, the item's test code: random and dense systems
//! with signatures off and on over five fields, the checker on their
//! results, and the edge cases of `OBJECTIVES.md`
//! (`iterations/0075-outgrown-round-size/plan.md`, _Test code_, 4 and 5).

use crate::common::{
    P, P31, agree, checked_in, dense, params_in, random_square, random_system, run_certified,
};
use crate::many_variables_time::{EDGE, P62};

/// The fields of tests 4 and 5: 65521, 7, whose plain run reduces each row
/// alone, 2^31 − 1, 2^62 − 57, and ℚ, whose learn runs listen.
const FIELDS: [u64; 5] = [P, 7, P31, P62, 0];

/// With the exact checker in `order`: the call certifies the result in the
/// order. Over ℚ in lex the cofactors of a dense cubic system on three
/// variables took seconds (log 0084-2, `q-lex-cofactors`), so test 4 asks
/// this in grevlex alone.
fn assert_certified_in(text: &str, order: &str, seed: u64) {
    run_certified(text, &checked_in(order, seed));
}

/// Test 4, outgrown-round-size.1 to .5: `random_system` in grevlex, and
/// `random_square` and `dense(m, 3, ·)` in grevlex and lex, m from 2 to 3,
/// seeds 0 to 3, over the five fields: the
/// basis texts with signatures off and on are one; over 65521 and ℚ, with
/// the exact checker in grevlex, the call certifies the result.
#[test]
fn systems_by_both_runs() {
    for p in FIELDS {
        for seed in 0..4 {
            let mut systems = vec![
                (
                    "random".to_string(),
                    random_system(p, seed),
                    &["grevlex"][..],
                ),
                (
                    "square".to_string(),
                    random_square(p, seed),
                    &["grevlex", "lex"][..],
                ),
            ];
            for m in 2..=3 {
                systems.push((
                    format!("cubic-{m}"),
                    dense(m, 3, p, seed),
                    &["grevlex", "lex"][..],
                ));
            }
            for (name, text, orders) in systems {
                for &order in orders {
                    let case = format!("{name} {seed} over {p} in {order}");
                    agree(&case, &text, &params_in(order, seed));
                    if (p == P || p == 0) && order == "grevlex" {
                        assert_certified_in(&text, order, seed);
                    }
                }
            }
        }
    }
}

/// Test 5: the edge cases on a and b over the five fields, in grevlex,
/// lex, and `block:1`: one basis text with signatures off and on, the bases
/// known before the call as written; over 65521 and ℚ, with the exact
/// checker, the call certifies the result in its order.
#[test]
fn the_edge_cases() {
    for p in FIELDS {
        for (case, generators, known) in EDGE {
            let text = format!("a,b\n{p}\n{generators}\n");
            for order in ["grevlex", "lex", "block:1"] {
                let case = format!("{case} over {p} in {order}");
                let got = agree(&case, &text, &params_in(order, 1));
                if let Some(known) = known {
                    assert_eq!(got, known, "{case}");
                }
                if p == P || p == 0 {
                    assert_certified_in(&text, order, 1);
                }
            }
        }
    }
}
