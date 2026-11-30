//! column-index-peak, the item's test code in the suite: random sparse
//! systems on four variables computed with cofactors and accepted by the
//! checker in the exact mode over every prime, and over ℚ, their matrices'
//! columns in 2 bytes where the round's monomials allow
//! (`iterations/0115-column-index-peak/plan.md`, _Test code_, 14).

use crate::rebuilt_reducer::sparse_systems_accepted;

#[test]
fn random_sparse_systems_are_accepted() {
    sparse_systems_accepted(0x0c1d);
}
