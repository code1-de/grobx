//! The checker's monomial table past its first slots.

use crate::checker::table::Monomials;

/// Several times the monomials the table's first slots hold, each interned anew with the next id,
/// and each found again under that id with its words.
#[test]
fn ids_stay_while_the_table_grows() {
    let monomial = |k: u32| [k % 7, k / 7, k];
    let mut table = Monomials::new(3);
    for k in 0..10_000 {
        assert_eq!(table.intern(&monomial(k)), Some((k, true)));
    }
    let mut wrong = Vec::new();
    for k in 0..10_000 {
        let got = table.intern(&monomial(k));
        if got != Some((k, false)) || table.key(k) != monomial(k) {
            wrong.push((k, got));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
    assert_eq!(table.len(), 10_000);
}
