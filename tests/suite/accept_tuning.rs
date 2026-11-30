//! The item's test code: generated systems over GF(65521), each certified
//! by the call's checker at an error bound.

use crate::common::{P, bounded_checked, dense, random_square, run_certified};

/// Dense cubic systems on two to four variables and random square systems:
/// the call's checker certifies each at an error bound.
#[test]
fn the_bounded_checker_accepts() {
    let cubics = (2..=4).map(|m| dense(m, 3, P, m as u64));
    let squares = (1..=3).map(|seed| random_square(P, seed));
    for text in cubics.chain(squares) {
        run_certified(&text, &bounded_checked(0x7a11));
    }
}
