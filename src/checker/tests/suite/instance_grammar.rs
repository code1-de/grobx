//! instance-grammar-agreement, the item's test code: a form feed between two
//! generators reads through the crate to a basis the exact checker
//! certifies (plan.md, _Test code_, 6). The reader's grammar is
//! `reader_grammar_tests`.

use std::num::NonZeroUsize;

use crate::{CheckerMode, MonomialOrder, Params, Threads};

/// Test 6: a form feed between two generators. The call returns the basis
/// and the exact checker certifies it.
#[test]
fn a_form_feed_through_the_crate() {
    let mut p = with_cofactors(0x9a3);
    p.options.checker = Some(CheckerMode::Exact);
    let outcome = crate::groebner("x,y\n7\nx^2+y,\x0cx*y-1\n", &p).unwrap();
    // A call under the exact checker returns an outcome only where the
    // checker certified it.
    assert_eq!(outcome.basis, "[y^2+x,\nx*y+6,\nx^2+y]:\n");
}

/// The call's parameters: grevlex, one thread, and `seed`.
fn params(seed: u64) -> Params {
    Params::new(
        MonomialOrder::Grevlex,
        Threads::Count(NonZeroUsize::MIN),
        seed,
    )
}

/// `params` with cofactors.
fn with_cofactors(seed: u64) -> Params {
    let mut p = params(seed);
    p.options.cofactors = true;
    p
}
