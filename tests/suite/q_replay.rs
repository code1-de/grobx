//! q-replay-time, the item's test code: a call over Q with the checker is
//! certified by it in the exact mode (plan.md, _Test code_).

use crate::common::{checked, dense, run_certified};

/// A call over Q with the exact checker (q-replay-time.7): the call
/// certifies its result.
#[test]
fn certified_over_q() {
    let text = dense(3, 3, 0, 1);
    run_certified(&text, &checked(0x5eed));
}
