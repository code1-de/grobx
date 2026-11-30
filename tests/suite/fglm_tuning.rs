//! fglm-lex, the item's test code: dense systems over GF(65521) in lex,
//! zero-dimensional on most seeds. Each is computed with the checker,
//! canonical in lex, and certified at an error bound.

use crate::common::{P, bounded_checked_in, dense, run_certified};
use crate::orders::assert_canonical;

fn in_lex(name: &str, text: &str) {
    let ours = run_certified(text, &bounded_checked_in("lex", 0x0de7)).basis;
    assert_canonical(name, text, &ours, "lex");
}

/// Dense cubic systems on two and three variables in lex.
#[test]
fn dense_systems_in_lex() {
    for m in 2..=3 {
        in_lex(&format!("cubic-{m}"), &dense(m, 3, P, m as u64));
    }
}
