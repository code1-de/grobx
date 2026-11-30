//! q-crt-time, the item's test code: a call over Q with the checker is
//! certified by it in the exact mode (plan.md, _Test code_).

use crate::common::{checked, dense, run_certified};

/// The seed of every call here.
const SEED: u64 = 0xc47;

/// q-crt-time.1: a call over Q with the exact checker. The call certifies
/// its result.
#[test]
fn certified_over_q() {
    let text = dense(3, 3, 0, 3);
    run_certified(&text, &checked(SEED));
}
