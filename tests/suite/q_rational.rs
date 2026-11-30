//! q-rational-time, the item's test code: calls over Q with the checker are
//! certified by it in the exact mode, in grevlex and in lex (plan.md,
//! _Test code_).

use crate::common::{checked, dense, params_in, random_square, run, run_certified};
use crate::q::accepted_q;

/// The seed of every call here.
const SEED: u64 = 0x9a7;

/// Calls over Q with the exact checker (q-rational-time.4 to .6): the call
/// certifies each result.
#[test]
fn certified_over_q() {
    for text in [dense(3, 3, 0, 4), random_square(0, 3)] {
        run_certified(&text, &checked(SEED));
    }
}

/// Two systems over Q in lex, as `q_tuning.rs`'s `in_lex` checks them: the
/// call's exact checker certifies the call, and the call without the
/// checker gives its basis.
#[test]
fn in_lex() {
    for (name, text) in [
        ("cubic-2", dense(2, 3, 0, 5)),
        ("square-3", random_square(0, 3)),
    ] {
        let checked = accepted_q(name, &text, "lex");
        let plain = run(&text, &params_in("lex", SEED));
        assert_eq!(plain.basis, checked.basis, "{name}");
    }
}
