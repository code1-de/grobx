//! Polynomials through Python objects, for the calls that take them as dicts
//! or lists of terms (`polydict`, `sympy`): the exponents and integers they
//! read, and a basis and its cofactors given back as dicts from a term's tuple
//! of exponents to its coefficient.

use grobx_core::terms::{Basis, Coefficient, Cofactors, Element, TermSink};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList, PyTuple};

use crate::{in_generator, invalid};

/// A polynomial of the call: its index among the generators, from 0.
#[derive(Clone, Copy)]
pub(crate) struct Generator<'a, 'py> {
    pub(crate) index: usize,
    pub(crate) poly: &'a Bound<'py, PyAny>,
}

impl Generator<'_, '_> {
    /// `grobx.Invalid` with `message`, which this generator causes.
    pub(crate) fn refused(self, py: Python<'_>, message: &str) -> PyErr {
        invalid(py, in_generator(message, self.index, self.poly))
    }
}

/// Writes the exponents `key`, a tuple or an `ETuple` of a term of
/// `generator`, into `out`, one per variable.
pub(crate) fn exponents(
    key: &Bound<'_, PyAny>,
    out: &mut [u64],
    generator: Generator,
) -> PyResult<()> {
    let py = key.py();
    let len = key.len()?;
    if len != out.len() {
        return Err(generator.refused(
            py,
            &format!(
                "a term of {len} exponents in a ring of {n} variables",
                n = out.len()
            ),
        ));
    }
    for (o, e) in out.iter_mut().zip(key.try_iter()?) {
        let e: i64 = e?.extract()?;
        *o = u64::try_from(e).map_err(|_| {
            generator.refused(py, &format!("a term holds the negative exponent {e}"))
        })?;
    }
    Ok(())
}

/// Fills `limbs` with the magnitude of the integer `v`, little-endian 64-bit
/// limbs, and returns whether `v` is negative.
pub(crate) fn limbs_of(v: &Bound<'_, PyAny>, limbs: &mut Vec<u64>) -> PyResult<bool> {
    let py = v.py();
    limbs.clear();
    match v.extract::<i64>() {
        Ok(small) => {
            limbs.push(small.unsigned_abs());
            Ok(small < 0)
        }
        Err(e) if e.is_instance_of::<PyOverflowError>(py) => {
            let int = v.call_method0(intern!(py, "__index__"))?;
            let magnitude = int.call_method0(intern!(py, "__abs__"))?;
            let bits: usize = magnitude
                .call_method0(intern!(py, "bit_length"))?
                .extract()?;
            let bytes = magnitude
                .call_method1(
                    intern!(py, "to_bytes"),
                    (bits.div_ceil(64) * size_of::<u64>(), intern!(py, "little")),
                )?
                .cast_into::<PyBytes>()?;
            let (chunks, _) = bytes.as_bytes().as_chunks();
            limbs.extend(chunks.iter().map(|&c| u64::from_le_bytes(c)));
            int.lt(0)
        }
        Err(e) => Err(e),
    }
}

/// The elements of `basis` in its order: of each a dict from a term's tuple
/// of exponents to its coefficient, a residue over GF(p) and an integer
/// over Q, in the terms' decreasing order.
pub(crate) fn elements<'py>(py: Python<'py>, basis: &Basis) -> PyResult<Bound<'py, PyList>> {
    dicts(py, basis.elements(), None)
}

/// The rows of `matrix`: per element of the basis the list of its cofactors,
/// one per generator, each a dict as `elements` gives an element, a
/// coefficient over Q a `fractions.Fraction`.
pub(crate) fn cofactor_rows<'py>(
    py: Python<'py>,
    matrix: &Cofactors,
) -> PyResult<Bound<'py, PyList>> {
    let fraction = py
        .import(intern!(py, "fractions"))?
        .getattr(intern!(py, "Fraction"))?;
    let rows = PyList::empty(py);
    for i in 0..matrix.rows() {
        let row = (0..matrix.columns()).filter_map(|j| matrix.entry(i, j));
        rows.append(dicts(py, row, Some(&fraction))?)?;
    }
    Ok(rows)
}

/// A dict per polynomial of `polys`, as `DictSink` writes one.
fn dicts<'py, 'a>(
    py: Python<'py>,
    polys: impl Iterator<Item = Element<'a>>,
    fraction: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let mut sink = DictSink {
        py,
        out: PyList::empty(py),
        element: PyDict::new(py),
        fraction: fraction.cloned(),
    };
    for poly in polys {
        poly.write(&mut sink)?;
    }
    Ok(sink.out)
}

/// The list `dicts` fills, and the dict of the polynomial being written.
struct DictSink<'py> {
    py: Python<'py>,
    out: Bound<'py, PyList>,
    element: Bound<'py, PyDict>,
    /// `fractions.Fraction` for cofactors; None for a basis, whose
    /// coefficients are integers.
    fraction: Option<Bound<'py, PyAny>>,
}

impl TermSink for DictSink<'_> {
    type Error = PyErr;

    fn begin(&mut self, _terms: usize) -> PyResult<()> {
        self.element = PyDict::new(self.py);
        Ok(())
    }

    fn term(&mut self, exponents: &[u32], coefficient: Coefficient<'_>) -> PyResult<()> {
        let py = self.py;
        let coefficient = match coefficient {
            Coefficient::Residue(residue) => residue.into_pyobject(py)?.into_any(),
            Coefficient::Integer {
                negative,
                magnitude,
            } => int_of(py, negative, magnitude)?,
            Coefficient::Rational {
                negative,
                numerator,
                denominator,
            } => {
                let Some(fraction) = &self.fraction else {
                    return Err(PyRuntimeError::new_err(
                        "grobx: a basis holds a fraction, where its coefficients are integers",
                    ));
                };
                fraction.call1((
                    int_of(py, negative, numerator)?,
                    int_of(py, false, denominator)?,
                ))?
            }
        };
        self.element
            .set_item(PyTuple::new(py, exponents)?, coefficient)
    }

    fn end(&mut self) -> PyResult<()> {
        self.out.append(&self.element)
    }
}

/// The Python int `±magnitude`, little-endian 64-bit limbs.
pub(crate) fn int_of<'py>(
    py: Python<'py>,
    negative: bool,
    magnitude: &[u64],
) -> PyResult<Bound<'py, PyAny>> {
    let int = if let [limb] = magnitude {
        limb.into_pyobject(py)?.into_any()
    } else {
        let bytes: Vec<u8> = magnitude.iter().flat_map(|l| l.to_le_bytes()).collect();
        py.get_type::<PyInt>().call_method1(
            intern!(py, "from_bytes"),
            (PyBytes::new(py, &bytes), intern!(py, "little")),
        )?
    };
    if negative { int.neg() } else { Ok(int) }
}
