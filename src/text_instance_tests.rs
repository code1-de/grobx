//! `Parsed::to_instance`, the checker's instance of a text: none of a text
//! the map refuses, whose error the call returns before the checker reads.

use crate::budget::Budget;
use crate::shared_tests::params;
use crate::text::Header;
use crate::{CheckerMode, groebner};

/// A text, its generators, and the call's error with the index of its
/// generator, None where it gives a basis.
type Case = (&'static str, usize, Option<(&'static str, usize)>);

/// Over GF(7) with the exact checker: a text the map takes gives its
/// generators and a basis; a term past `Dense32` gives no generators and
/// `Overflow` in its generator, alone, after a generator, and after a broken
/// grammar; a denominator 7 before it gives `NoInverse` in its own generator,
/// the map's first error.
#[test]
fn to_instance() {
    let overflow = |generator| Some(("Overflow", generator));
    let cases: [Case; 5] = [
        ("x\n7\nx^2+1\n", 1, None),
        ("x\n7\nx^4294967295\n", 0, overflow(0)),
        ("x\n7\nx,\nx^4294967295\n", 0, overflow(1)),
        ("x\n7\nx^4294967295+*\n", 0, overflow(0)),
        ("x\n7\n1/7*x,\nx^4294967295\n", 0, Some(("NoInverse", 0))),
    ];
    let mut p = params(1);
    p.options.checker = Some(CheckerMode::Exact);
    let mut failures = Vec::new();
    for (text, generators, want) in cases {
        let header = Header::read(text, &mut Budget::unbounded()).unwrap();
        match header.instance(&mut Budget::unbounded()) {
            Ok(instance) if instance.generators().count() == generators => {}
            got @ (Ok(_) | Err(_)) => {
                failures.push(format!("{text:?}: {generators} generators, got {got:?}"));
            }
        }
        let got = groebner(text, &p);
        let named = got.as_ref().err().map(|e| {
            let index = e.clone().generator_mut().map(|g| g.index);
            (e.name(), index)
        });
        if named != want.map(|(name, index)| (name, Some(index))) {
            failures.push(format!("{text:?}: got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
