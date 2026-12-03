//! `grobx.groebner_sage` over Sage's `MPolynomial_polydict`, the polynomials
//! of a ring Singular does not hold. Sage keeps the terms of one in a dict
//! from an `ETuple` of exponents to a coefficient, which is read as it
//! stands, with no text between. Sage takes a key of any length and a
//! negative exponent into that dict, so every term is checked.

use grobx_core::terms::{Coefficient, Instance, TermSource};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::iter::BoundDictIterator;
use pyo3::types::{PyDict, PyType};

use crate::dicts::{Generator, exponents, limbs_of};
use crate::sage::{characteristic, two_rings};

const MODULE: &str = "sage.rings.polynomial.multi_polynomial_element";
const TYPE: &str = "MPolynomial_polydict";

/// Whether `ty` is Sage's `MPolynomial_polydict`, which no type is before
/// Sage's module of it is loaded.
pub(crate) fn is_polydict(py: Python<'_>, ty: &Bound<'_, PyType>) -> PyResult<bool> {
    let modules = py
        .import(intern!(py, "sys"))?
        .getattr(intern!(py, "modules"))?
        .cast_into::<PyDict>()?;
    let Some(module) = modules.get_item(MODULE)? else {
        return Ok(false);
    };
    Ok(module.getattr(TYPE)?.is(ty))
}

/// The instance of `polys`, at least one, the first of the type `ty`, which
/// `is_polydict` passes.
pub(crate) fn read(
    py: Python<'_>,
    ty: &Bound<'_, PyType>,
    polys: &[Bound<'_, PyAny>],
) -> PyResult<Instance> {
    debug_assert!(!polys.is_empty(), "no polynomial");
    let ring = polys[0].call_method0(intern!(py, "parent"))?;
    let p = characteristic(&ring)?;
    for (g, poly) in polys.iter().enumerate() {
        if !(poly.is_exact_instance(ty) && poly.call_method0(intern!(py, "parent"))?.is(&ring)) {
            return Err(two_rings(g, poly));
        }
    }
    let base = ring.call_method0(intern!(py, "base_ring"))?;
    let variables: usize = ring.call_method0(intern!(py, "ngens"))?.extract()?;
    let mut instance = Instance::new(variables, p);
    for (index, poly) in polys.iter().enumerate() {
        // A copy of the polynomial's dict, which no call below changes.
        let terms = poly
            .call_method0(intern!(py, "monomial_coefficients"))?
            .cast_into::<PyDict>()?;
        instance.read(&mut PolydictTerms {
            generator: Generator { index, poly },
            terms: terms.iter(),
            base: &base,
            p,
            numerator: Vec::new(),
            denominator: Vec::new(),
        })?;
    }
    Ok(instance)
}

/// The terms of one polynomial's dict, over the field `base` of
/// characteristic `p`.
struct PolydictTerms<'a, 'py> {
    generator: Generator<'a, 'py>,
    terms: BoundDictIterator<'py>,
    base: &'a Bound<'py, PyAny>,
    p: u64,
    /// Over Q, the limbs of the term's coefficient.
    numerator: Vec<u64>,
    denominator: Vec<u64>,
}

impl TermSource for PolydictTerms<'_, '_> {
    type Error = PyErr;

    fn next(&mut self, out: &mut [u64]) -> PyResult<Option<Coefficient<'_>>> {
        let Some((key, coefficient)) = self.terms.next() else {
            return Ok(None);
        };
        let py = key.py();
        let of_base = match coefficient.getattr_opt(intern!(py, "parent"))? {
            Some(parent) => parent.call0()?.is(self.base),
            None => false,
        };
        if !of_base {
            return Err(self.generator.refused(
                py,
                &format!(
                    "a coefficient {coefficient} is no element of {base}",
                    base = self.base
                ),
            ));
        }
        let read = if self.p == 0 {
            let negative = limbs_of(
                &coefficient.call_method0(intern!(py, "numerator"))?,
                &mut self.numerator,
            )?;
            if limbs_of(
                &coefficient.call_method0(intern!(py, "denominator"))?,
                &mut self.denominator,
            )? {
                return Err(self
                    .generator
                    .refused(py, &format!("the denominator of {coefficient} is negative")));
            }
            Coefficient::Rational {
                negative,
                numerator: &self.numerator,
                denominator: &self.denominator,
            }
        } else {
            let residue: u64 = coefficient.extract()?;
            if residue >= self.p {
                return Err(self.generator.refused(
                    py,
                    &format!("a coefficient {residue} is no residue of {p}", p = self.p),
                ));
            }
            Coefficient::Residue(residue)
        };
        exponents(&key, out, self.generator)?;
        Ok(Some(read))
    }
}
