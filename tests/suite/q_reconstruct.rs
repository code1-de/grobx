//! q-reconstruct-time, the item's test code: two calls over Q with the
//! checker are certified by it in the exact mode (plan.md, _Test code_).

use crate::common::{checked, dense, random_square, run_certified};

/// Two calls over Q with the exact checker (q-lift.17): the call certifies
/// both results.
#[test]
fn certified_over_q() {
    for text in [dense(3, 3, 0, 2), random_square(0, 1)] {
        run_certified(&text, &checked(0x5eed));
    }
}
