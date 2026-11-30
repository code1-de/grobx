//! rebuilt-reducer-time, sub-item 1, the suite's test code: random sparse
//! systems on four variables computed with the exact checker and certified
//! by it over every prime, and over ℚ
//! (`iterations/0102-rebuilt-reducer-time/plan.md`, _Test code_, 8).

use crate::common::{PRIMES, checked, run_certified, systems::random_sparse};
use crate::q::accepted_q;

#[test]
fn random_sparse_systems_are_accepted() {
    sparse_systems_accepted(0x0eb1);
}

/// Random sparse systems on four variables, seeds 1 and 2, computed with
/// the exact checker under `seed` plus the system's seed and certified by
/// it over every prime, and over ℚ. The cofactor calls of the systems on
/// five variables took most of the time of this test and of its copy in
/// `column_index_peak.rs`, which takes it too.
pub(crate) fn sparse_systems_accepted(seed: u64) {
    for p in PRIMES {
        for system in 1..=2 {
            let text = random_sparse(4, p, system);
            run_certified(&text, &checked(seed + system));
        }
    }
    for system in 1..=2 {
        accepted_q(
            &format!("sparse4-q-{system}"),
            &random_sparse(4, 0, system),
            "grevlex",
        );
    }
}
