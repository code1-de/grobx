//! `grobx.groebner` of SymPy's `Poly`s or `Expr`s: their reduced Gröbner
//! basis, read as terms with no text between and given back as monic `Poly`s.
//!
//! `sympy/terms.py`, which the module holds and runs at the first call whose
//! input is SymPy's, does what takes SymPy: it finds the variables, the
//! field, and the order, hands over each generator's terms, and makes the
//! `Poly`s of the basis. It calls SymPy's public interface alone, so no
//! layout is probed.

use std::ffi::CStr;

use grobx_core::terms::{Coefficient, Instance, TermSource};
use grobx_core::{MonomialOrder, Params};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::iter::BoundListIterator;
use pyo3::types::{PyDict, PyList, PyString};
use pyo3::{ffi, intern};

use crate::dicts::{Generator, cofactor_rows, elements, exponents, limbs_of};
use crate::{
    Answer, characteristic_of, completed, in_generator, interruptible, invalid, no_cofactors,
    raised, written,
};

const SOURCE: &CStr = ffi::c_str!(include_str!("../sympy/terms.py"));
const FILE: &CStr = c"grobx/python/sympy/terms.py";
const NAME: &CStr = c"_grobx_sympy_terms";

static TERMS: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

/// The keywords of a call that name the ring of SymPy's polynomials and the
/// order, as the call got them.
pub(crate) struct Keywords<'a, 'py> {
    pub(crate) gens: Option<Bound<'py, PyAny>>,
    pub(crate) modulus: Option<Bound<'py, PyAny>>,
    pub(crate) order: Option<&'a str>,
}

/// Whether `first` is an object of SymPy's, which none is before SymPy is
/// loaded: the test imports nothing.
pub(crate) fn is_sympy(first: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = first.py();
    let modules = py
        .import(intern!(py, "sys"))?
        .getattr(intern!(py, "modules"))?
        .cast_into::<PyDict>()?;
    let Some(sympy) = modules.get_item(intern!(py, "sympy"))? else {
        return Ok(false);
    };
    match sympy.getattr_opt(intern!(py, "Basic"))? {
        Some(basic) => first.is_instance(&basic),
        None => Ok(false),
    }
}

/// The reduced Gröbner basis of the ideal `polys`, at least one, generate,
/// the first of which `is_sympy` passes: monic `Poly`s over QQ or GF(p), in
/// increasing order of their leading monomials. The polynomials are all
/// `Poly`s of one set of gens and one field, over ZZ or QQ for Q, or all
/// `Expr`s in `keywords.gens`, over GF(p) where `keywords.modulus` is p and
/// else over Q. `params` makes the call's parameters of the order.
///
/// Raises `TypeError` for another type, `Poly`s and `Expr`s together, or
/// `Poly`s of two sets of gens or two fields; `grobx.Invalid` for another
/// field, `Expr`s without gens, what is no polynomial in them, a gens or
/// modulus that is not the `Poly`s', and what the core refuses; and
/// `grobx.Stopped` and `grobx.Rejected` as `grobx.groebner` does.
pub(crate) fn groebner<'py>(
    py: Python<'py>,
    polys: &[Bound<'py, PyAny>],
    keywords: Keywords<'_, 'py>,
    params: impl FnOnce(MonomialOrder) -> PyResult<Params>,
) -> PyResult<Answer> {
    debug_assert!(!polys.is_empty(), "no polynomial");
    let module = TERMS
        .get_or_try_init(py, || {
            PyModule::from_code(py, SOURCE, FILE, NAME).map(Bound::unbind)
        })?
        .bind(py);
    let ring = module
        .call_method1(
            intern!(py, "ring"),
            (&polys[0], keywords.gens, keywords.modulus, keywords.order),
        )
        .map_err(|e| refusal(module, e, None))?;
    let order: String = ring.getattr(intern!(py, "order"))?.extract()?;
    let order: MonomialOrder = order.parse().map_err(|e| raised(py, &e))?;
    let p = characteristic_of(&ring.getattr(intern!(py, "characteristic"))?)?;
    let variables = ring.getattr(intern!(py, "gens"))?.len()?;
    let instance = read(module, &ring, polys, variables, p)?;
    let mut params = params(order)?;
    let called = interruptible(py, &mut params, |params| {
        grobx_core::groebner_terms(&instance, params)
    })?;
    let called = called.map_err(|e| written(e, polys));
    let outcome = completed(py, called, params.options.seed)?;
    let cofactors = match &outcome.cofactors {
        None if params.options.cofactors => return Err(no_cofactors(py)),
        None => None,
        Some(matrix) => Some(cofactor_rows(py, matrix)?),
    };
    let (basis, cofactors): (Py<PyAny>, Option<Py<PyAny>>) = module
        .call_method1(
            intern!(py, "polys"),
            (&ring, elements(py, &outcome.basis)?, cofactors),
        )?
        .extract()?;
    Ok(Answer {
        basis,
        cofactors,
        report: outcome.report.map(|t| PyString::new(py, &t).unbind()),
        sink_error: outcome.sink_error,
        seed: params.options.seed,
    })
}

/// The instance of `polys` on `variables` variables over `p`, their terms as
/// `module` hands them over in the ring `ring`.
fn read<'py>(
    module: &Bound<'py, PyModule>,
    ring: &Bound<'py, PyAny>,
    polys: &[Bound<'py, PyAny>],
    variables: usize,
    p: u64,
) -> PyResult<Instance> {
    let py = module.py();
    let mut instance = Instance::new(variables, p);
    for (index, poly) in polys.iter().enumerate() {
        let generator = Generator { index, poly };
        let terms = module
            .call_method1(intern!(py, "terms"), (ring, poly))
            .map_err(|e| refusal(module, e, Some(generator)))?
            .cast_into::<PyList>()?;
        instance.read(&mut SympyTerms {
            generator,
            terms: terms.iter(),
            numerator: Vec::new(),
            denominator: Vec::new(),
        })?;
    }
    Ok(instance)
}

/// The error of what `module` raised, `e`, about the generator `generator`
/// where it is about one: `grobx.Invalid` for the module's `RefusedError`, and
/// a `TypeError` as one; any other error stays.
fn refusal(module: &Bound<'_, PyModule>, e: PyErr, generator: Option<Generator>) -> PyErr {
    let py = module.py();
    let refused = match module.getattr(intern!(py, "RefusedError")) {
        Ok(class) => class,
        Err(e) => return e,
    };
    let message = || {
        let message = e.value(py).to_string();
        match generator {
            Some(g) => in_generator(&message, g.index, g.poly),
            None => message,
        }
    };
    if e.is_instance(py, &refused) {
        invalid(py, message())
    } else if e.is_instance_of::<PyTypeError>(py) {
        PyTypeError::new_err(message())
    } else {
        e
    }
}

/// The terms of one generator as `terms.terms` lists them: each its
/// exponents, numerator, and denominator.
struct SympyTerms<'a, 'py> {
    generator: Generator<'a, 'py>,
    terms: BoundListIterator<'py>,
    /// The limbs of the term's coefficient.
    numerator: Vec<u64>,
    denominator: Vec<u64>,
}

impl TermSource for SympyTerms<'_, '_> {
    type Error = PyErr;

    fn next(&mut self, out: &mut [u64]) -> PyResult<Option<Coefficient<'_>>> {
        let Some(term) = self.terms.next() else {
            return Ok(None);
        };
        let py = term.py();
        let (key, numerator, denominator): (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>) =
            term.extract()?;
        let negative = limbs_of(&numerator, &mut self.numerator)?;
        if limbs_of(&denominator, &mut self.denominator)? {
            return Err(self
                .generator
                .refused(py, &format!("the denominator {denominator} is negative")));
        }
        exponents(&key, out, self.generator)?;
        Ok(Some(Coefficient::Rational {
            negative,
            numerator: &self.numerator,
            denominator: &self.denominator,
        }))
    }
}
