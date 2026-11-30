//! plain-zero-time, the item's test code: calls whose plain run reduces
//! rounds of rows that mostly lie in the span of their pivots, against the
//! call that reduces each row on its own
//! (`iterations/0077-plain-zero-time/plan.md`, _Test code_, 4).

use crate::common::{P, P31, checked, params, run, run_certified, systems::random_sparse};
use crate::orders::assert_canonical;

/// The primes and seeds of `random_sparse` on six variables whose plain
/// run, signatures off, reduces a block of more than 64 rows, `BLOCK`: a
/// probe in a scratch copy found them in session 0077-1, the first of each
/// prime. The probe's other five took most of the test's time in their
/// cofactor calls.
const CASES: [(u64, u64); 2] = [(P, 2), (P31, 0)];

/// Test 4: random sparse systems on 6 variables over 65521 and 2^31 − 1,
/// signatures off: the basis is the one the call with the exact checker
/// returns, which reduces each row on its own and which the call
/// certifies, and it is canonical.
#[test]
fn calls_over_rows_that_reduce_to_zero() {
    for (p, seed) in CASES {
        let text = random_sparse(6, p, seed);
        let name = format!("sparse-6 over {p}, seed {seed}");
        let mut plain = params(0x9e10 ^ seed);
        plain.options.signatures = false;
        let combined = run(&text, &plain).basis;
        let mut tracked = checked(0x9e10 ^ seed);
        tracked.options.signatures = false;
        let outcome = run_certified(&text, &tracked);
        assert_canonical(&name, &text, &combined, "grevlex");
        assert_eq!(combined, outcome.basis, "{name}");
    }
}
