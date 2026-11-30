//! `grobx.groebner_sage`: the reduced Gröbner basis of Sage's polynomials
//! over GF(p) or Q, read from the structures Sage holds them in, with no
//! text between: Singular's polynomials in place, and those of a ring
//! Singular does not hold from their dicts (`polydict`). The basis comes
//! back as terms (`elements`), in a `grobx.SageResult`.
//!
//! `sage/layout.py`, which the module holds, finds where Sage's objects
//! keep Singular's polynomial and ring at the first call that meets Sage's
//! libsingular loaded, and the module checks the layout by a basis it
//! computes through it, over two primes and over Q. Each call checks its
//! ring before it reads a term: Singular's count of the ring's variables,
//! the read of every exponent of monomials of the ring against Singular's
//! own `pGetExp_Var`, and how Singular holds the ring's coefficients: over
//! GF(p) by the word of an odd residue, over Q by constants of every form
//! Singular holds a rational in, each read for its value and its form.

use std::ffi::{c_int, c_void};
use std::path::PathBuf;
use std::ptr;

use grobx_core::terms::{Basis, Coefficient, Cofactors, Element, Instance, TermSink, TermSource};
use grobx_core::{Error as CoreError, MonomialOrder};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList, PyTuple, PyType};
use pyo3::{ffi, intern};

use crate::probe::{
    Kind, LayoutModule, WORD, basic_size, detect, items, layout_of_type, probe_params, table,
    type_name, word, word_inside,
};
use crate::{
    Cancel, SageAnswer, call_params, checker_mode, in_generator, interruptible, polydict, raised,
    sage_answer, written,
};

/// The layout's detection.
const LAYOUT: LayoutModule = LayoutModule {
    source: ffi::c_str!(include_str!("../sage/layout.py")),
    file: c"grobx/python/sage/layout.py",
    name: c"_grobx_sage_layout",
};

/// The module of Sage's libsingular polynomials, whose load the first call
/// meets.
const PACKAGE: &str = "sage.rings.polynomial.multi_polynomial_libsingular";

/// Singular's `VarOffset[v]` holds the index of the variable's exponent
/// word in its low 24 bits and the exponent's shift in that word above them
/// (`p_polys.h`, `p_GetExp`).
const SLOT_BITS: u32 = 24;
const SLOT_MASK: i32 = (1 << SLOT_BITS) - 1;

/// The type `layout.py` names, and its layout or why it has none: set at
/// the first call that meets Sage's libsingular loaded.
static KINDS: PyOnceLock<Vec<Kind<Layout>>> = PyOnceLock::new();

/// Singular's `pGetExp_Var(spolyrec*, int, ip_sring*)`.
type GetExp = unsafe extern "C" fn(*const c_void, c_int, *const c_void) -> c_int;

/// Singular holds an integer over Q in [-2^28, 2^28) in the coefficient's
/// word, `value << 2 | 1` (`longrat.h`, `INT_TO_SR`), and a coefficient of
/// a larger magnitude or a fraction in an `snumber`. The bound is 2^28 on
/// 64 bits too: `longrat.cc` holds the bound of 2^60 under `#if 0`.
const IMMEDIATE_TAG: usize = 1;
const IMMEDIATE_SHIFT: u32 = 2;
const IMMEDIATE_BOUND: i64 = 1 << 28;

/// `snumber.s` of an integer, whose denominator is unset (`longrat.h`); 0
/// and 1 are a fraction, not reduced and reduced.
const NUMBER_INTEGER: c_int = 3;

/// `layout.Layout.table`: the offsets of the fields of Singular's term
/// (`spolyrec`), of its ring (`ip_sring`), of its rational (`snumber`), and
/// of GMP's integer that the read reaches, and `pGetExp_Var`.
#[derive(Clone, Copy)]
struct Table {
    term_next: usize,
    term_coef: usize,
    term_exp: usize,
    ring_var_offset: usize,
    ring_n: usize,
    ring_bitmask: usize,
    mpz_size: usize,
    mpz_limbs: usize,
    number_z: usize,
    number_n: usize,
    number_s: usize,
    get_exp: Option<GetExp>,
}

/// Where Sage's polynomials keep Singular's polynomial and ring, checked to
/// lie inside its objects, and Singular's structs.
struct Layout {
    /// The offset inside a polynomial of its Singular polynomial.
    poly: usize,
    /// The offset inside a polynomial of its Singular ring.
    parent_ring: usize,
    table: Table,
    get_exp: GetExp,
    /// The `layout.Layout`, whose `field` says how a ring's polynomials read.
    entry: Py<PyAny>,
}

/// The reduced Gröbner basis of the ideal `polys` generate, that of their
/// instance text on the variables x0, x1, …, the ring's generators in their
/// order, as `elements` gives it. The polynomials are
/// Sage's `MPolynomial_libsingular` or `MPolynomial_polydict`, all of one
/// ring over Q or GF(p), p a prime below 2^64. `order` and the other
/// keywords are `grobx.groebner`'s.
///
/// Raises `TypeError` for no polynomial, another type, polynomials of two
/// rings, or a ring over another field; `grobx.Invalid` for what the core
/// refuses, such as a prime past 2^64, and for a term of an
/// `MPolynomial_polydict` that is none of its ring; and `RuntimeError` where
/// the first call found no layout of the type, or a ring's polynomials do
/// not read as its check of the ring expects.
#[pyfunction]
#[pyo3(signature = (polys, *, order="grevlex", threads=0, seed=None, deadline=None, cancel=None,
                    memory=None, checker=None, cofactors=false, exact_reduction=false, report=false,
                    report_file=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "the keywords of grobx.groebner, which pyo3 takes as one argument each"
)]
pub(crate) fn groebner_sage(
    py: Python<'_>,
    polys: &Bound<'_, PyAny>,
    order: &str,
    threads: usize,
    seed: Option<u64>,
    deadline: Option<u64>,
    cancel: Option<Bound<'_, Cancel>>,
    memory: Option<u64>,
    checker: Option<Bound<'_, PyAny>>,
    cofactors: bool,
    exact_reduction: bool,
    report: bool,
    report_file: Option<PathBuf>,
) -> PyResult<SageAnswer> {
    let polys = items(polys)?;
    let Some(first) = polys.first() else {
        return Err(PyTypeError::new_err(
            "groebner_sage takes at least one polynomial, whose ring the basis is of",
        ));
    };
    let ty = first.get_type();
    let layout = layout_of_type(
        py,
        &KINDS,
        PACKAGE,
        &ty,
        || detect(py, &LAYOUT, "Sage", |ty, entry| layout_of(py, ty, entry)),
        PyRuntimeError::new_err,
    )?;
    if layout.is_none() && !polydict::is_polydict(py, &ty)? {
        return Err(not_sage(&ty, first));
    }
    let order: MonomialOrder = order.parse().map_err(|e| raised(py, &e))?;
    let mut params = call_params(
        order,
        threads,
        seed,
        deadline,
        cancel,
        memory,
        report,
        report_file,
    )?;
    params.options.checker = checker.map(|c| checker_mode(&c)).transpose()?;
    params.options.cofactors = cofactors;
    params.options.exact_reduction = exact_reduction;
    let instance = match layout {
        Some(layout) => read(py, layout, &ty, &polys)?,
        None => polydict::read(py, &ty, &polys)?,
    };
    let called = interruptible(py, &mut params, |params| {
        grobx_core::groebner_terms(&instance, params)
    })?;
    sage_answer(py, called.map_err(|e| written(e, &polys)), &params)
}

/// The error of the first generator `first`, of the type `ty`.
fn not_sage(ty: &Bound<'_, PyType>, first: &Bound<'_, PyAny>) -> PyErr {
    let message = format!(
        "groebner_sage takes Sage's MPolynomial_libsingular or MPolynomial_polydict, not {name}",
        name = type_name(ty)
    );
    PyTypeError::new_err(in_generator(&message, 0, first))
}

/// The error of the generator `g`, `poly`, which is not of the first one's
/// ring.
pub(crate) fn two_rings(g: usize, poly: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(in_generator(
        "groebner_sage takes polynomials of one ring, which differ",
        g,
        poly,
    ))
}

/// The characteristic of the field of `ring`, a Sage ring over GF(p) or Q:
/// `TypeError` over another field, `grobx.Invalid` for a prime past 2^64.
pub(crate) fn characteristic(ring: &Bound<'_, PyAny>) -> PyResult<u64> {
    let py = ring.py();
    let base = ring.call_method0(intern!(py, "base_ring"))?;
    if !base
        .call_method0(intern!(py, "is_prime_field"))?
        .is_truthy()?
    {
        return Err(PyTypeError::new_err(format!(
            "groebner_sage takes polynomials over QQ or GF(p), not over {base}"
        )));
    }
    let value = base.call_method0(intern!(py, "characteristic"))?;
    value.extract().map_err(|_| {
        raised(
            py,
            &CoreError::Characteristic {
                value: value.to_string(),
            },
        )
    })
}

/// The layout `entry`, a `layout.Layout`, of polynomials of `ty`: its
/// offsets checked to lie inside the objects, and the basis of each probe
/// checked against the one it expects.
fn layout_of(py: Python<'_>, ty: &Bound<'_, PyType>, entry: &Bound<'_, PyAny>) -> PyResult<Layout> {
    let poly: usize = entry.getattr(intern!(py, "poly"))?.extract()?;
    let parent_ring: usize = entry.getattr(intern!(py, "parent_ring"))?.extract()?;
    let ring: usize = entry.getattr(intern!(py, "ring"))?.extract()?;
    let generators: Vec<Vec<Bound<'_, PyAny>>> =
        entry.getattr(intern!(py, "generators"))?.extract()?;
    let expected: Vec<Bound<'_, PyAny>> = entry.getattr(intern!(py, "expected"))?.extract()?;
    let Some(first) = generators.first().and_then(|g| g.first()) else {
        return Err(PyValueError::new_err("the probe has no generator"));
    };
    if generators.len() != expected.len() {
        return Err(PyValueError::new_err(format!(
            "{g} probes and {e} bases they expect",
            g = generators.len(),
            e = expected.len()
        )));
    }
    let poly_size = basic_size(ty)?;
    let ring_size = basic_size(&first.call_method0(intern!(py, "parent"))?.get_type())?;
    let inside = word_inside(poly, poly_size)
        && word_inside(parent_ring, poly_size)
        && word_inside(ring, ring_size);
    if !inside {
        return Err(PyValueError::new_err(format!(
            "offsets {poly} and {parent_ring} past polynomials of {poly_size} bytes, \
             or {ring} past rings of {ring_size}"
        )));
    }
    let fields = entry.getattr(intern!(py, "table"))?.cast_into::<PyDict>()?;
    let table = table!(
        &fields,
        Table {
            offsets: [
                term_next,
                term_coef,
                term_exp,
                ring_var_offset,
                ring_n,
                ring_bitmask,
                mpz_size,
                mpz_limbs,
                number_z,
                number_n,
                number_s
            ],
            functions: [get_exp]
        }
    );
    let get_exp = table
        .get_exp
        .ok_or_else(|| PyValueError::new_err("the table's get_exp is NULL"))?;
    let layout = Layout {
        poly,
        parent_ring,
        table,
        get_exp,
        entry: entry.clone().unbind(),
    };
    let params = probe_params(MonomialOrder::Grevlex);
    for (gens, want) in generators.iter().zip(&expected) {
        let instance = read(py, &layout, ty, gens)?;
        let outcome = grobx_core::groebner_terms(&instance, &params).map_err(|e| raised(py, &e))?;
        let got = elements(py, &outcome.basis)?;
        if !got.eq(want)? {
            return Err(PyRuntimeError::new_err(format!(
                "the probe's basis came back as {got}, not {want}"
            )));
        }
    }
    Ok(layout)
}

/// The elements of `basis` in its order: of each a dict from a term's tuple
/// of exponents to its coefficient, a residue over GF(p) and an integer
/// over Q, which Sage's ring takes as a polynomial.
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
fn int_of<'py>(py: Python<'py>, negative: bool, magnitude: &[u64]) -> PyResult<Bound<'py, PyAny>> {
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

/// The instance of `polys`, at least one, through `layout`, the layout of
/// their type `ty`.
fn read(
    py: Python<'_>,
    layout: &Layout,
    ty: &Bound<'_, PyType>,
    polys: &[Bound<'_, PyAny>],
) -> PyResult<Instance> {
    debug_assert!(!polys.is_empty(), "no polynomial");
    let p = characteristic(&polys[0].call_method0(intern!(py, "parent"))?)?;
    let field = layout
        .entry
        .bind(py)
        .call_method1(intern!(py, "field"), (&polys[0],))?;
    let ring = ptr::with_exposed_provenance::<c_void>(
        field.getattr(intern!(py, "ring"))?.extract::<usize>()?,
    );
    let variables: usize = field.getattr(intern!(py, "variables"))?.extract()?;
    let constants: Vec<Constant<'_>> = field.getattr(intern!(py, "constants"))?.extract()?;
    let monomials: Vec<(Bound<'_, PyAny>, Vec<u64>)> =
        field.getattr(intern!(py, "monomials"))?.extract()?;
    let of_ring = |p: &Bound<'_, PyAny>| {
        p.is_exact_instance(ty) && {
            // SAFETY: `p` is of `ty`, whose objects hold their Singular ring
            // at `layout.parent_ring`.
            let held = unsafe { word(p, layout.parent_ring) };
            held.cast_const() == ring
        }
    };
    if let Some((g, p)) = polys.iter().enumerate().find(|&(_, p)| !of_ring(p)) {
        return Err(two_rings(g, p));
    }
    if !constants
        .iter()
        .map(|(c, _, _)| c)
        .chain(monomials.iter().map(|(m, _)| m))
        .all(of_ring)
    {
        return Err(mismatch("the check of a ring made polynomials of another"));
    }
    // SAFETY: `ring` is the Singular ring of polynomials of `ty`, of
    // each of `constants`, and of each of `monomials` among them.
    let reader = unsafe { Reader::new(py, layout, ring, variables, p, &constants, &monomials) }?;
    let mut instance = Instance::new(variables, p);
    for poly in polys {
        // SAFETY: `poly` is of `ty`, checked above, whose objects hold their
        // Singular polynomial at `layout.poly`.
        let term = unsafe { word(poly, layout.poly) }.cast_const();
        instance.read(&mut SingularTerms {
            reader: &reader,
            term,
            immediate: [0],
        })?;
    }
    Ok(instance)
}

/// The terms of one Singular polynomial, which `read` makes: `term` NULL or a
/// term of a polynomial of the ring `reader` checked, which outlives the
/// source.
struct SingularTerms<'a> {
    reader: &'a Reader,
    term: *const c_void,
    /// The magnitude of an integer Singular holds in the coefficient's word.
    immediate: [u64; 1],
}

impl TermSource for SingularTerms<'_> {
    type Error = PyErr;

    fn next(&mut self, exponents: &mut [u64]) -> PyResult<Option<Coefficient<'_>>> {
        let term = self.term;
        if term.is_null() {
            return Ok(None);
        }
        // SAFETY: `term` is a term of a polynomial of the reader's ring.
        unsafe {
            self.reader.exponents(term, exponents);
            self.term = self.reader.next(term);
        }
        // SAFETY: as above, and the polynomial outlives the source.
        unsafe { self.reader.term_coefficient(term, &mut self.immediate) }.map(Some)
    }
}

/// The error of a ring whose polynomials do not read as its check expects.
fn mismatch(what: &str) -> PyErr {
    PyRuntimeError::new_err(format!(
        "grobx: {what}: Sage's Singular holds its polynomials in a layout grobx does not read"
    ))
}

/// A constant polynomial of `layout.Field.constants`, its numerator, and its
/// denominator.
type Constant<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

/// How Singular holds a ring's coefficients.
#[derive(Clone, Copy, Debug)]
enum Coefficients {
    /// Singular's Zp: the word is the residue.
    Residue,
    /// Singular's Zn: the word points to a GMP integer, the residue.
    Gmp,
    /// Singular's Q: the word is a `Number`.
    Rational,
}

/// A coefficient over Q as Singular holds it, its limbs in Singular's
/// memory.
#[derive(Clone, Copy, Debug)]
enum Number<'t> {
    /// An integer held in the word itself, not 0.
    Immediate(i64),
    /// An `snumber` whose `s` is 3.
    Integer {
        negative: bool,
        magnitude: &'t [u64],
    },
    /// An `snumber` whose `s` is 0 or 1.
    Fraction {
        negative: bool,
        numerator: &'t [u64],
        denominator: &'t [u64],
    },
}

impl Number<'_> {
    /// The form's name, which an error gives.
    fn form(&self) -> &'static str {
        match self {
            Number::Immediate(_) => "an immediate integer",
            Number::Integer { .. } => "an integer snumber",
            Number::Fraction { .. } => "a fraction snumber",
        }
    }

    /// The numerator and the denominator, Python ints.
    fn ints<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let one = 1u64.into_pyobject(py)?.into_any();
        Ok(match *self {
            Number::Immediate(v) => (v.into_pyobject(py)?.into_any(), one),
            Number::Integer {
                negative,
                magnitude,
            } => (int_of(py, negative, magnitude)?, one),
            Number::Fraction {
                negative,
                numerator,
                denominator,
            } => (
                int_of(py, negative, numerator)?,
                int_of(py, false, denominator)?,
            ),
        })
    }
}

/// How the terms of one ring's polynomials read, checked on that ring.
struct Reader {
    table: Table,
    /// Per variable, the offset inside a term of its exponent's word, and
    /// the exponent's shift in that word.
    slots: Vec<(usize, u32)>,
    /// Singular's `bitmask`, which an exponent's bits fill.
    mask: u64,
    p: u64,
    coefficients: Coefficients,
}

impl Reader {
    /// The reader of the Singular ring `ring` of `variables` variables over
    /// GF(p), or over Q for `p` 0, checked: on each of `monomials`, against
    /// its exponents as Sage gives them and against `pGetExp_Var`; and on
    /// `constants`, for how the ring holds its coefficients. Over GF(p)
    /// `constants` is one, an odd residue; over Q each reads its numerator
    /// and denominator, in the form Singular normalizes it to.
    ///
    /// # Safety
    ///
    /// `ring` is the Singular ring of polynomials of the layout's type, and
    /// each of `constants` and of `monomials` is such a polynomial of it.
    unsafe fn new(
        py: Python<'_>,
        layout: &Layout,
        ring: *const c_void,
        variables: usize,
        p: u64,
        constants: &[Constant<'_>],
        monomials: &[(Bound<'_, PyAny>, Vec<u64>)],
    ) -> PyResult<Reader> {
        let t = layout.table;
        // SAFETY: `ring` is a Singular ring, whose struct holds N, VarOffset,
        // and bitmask at the table's offsets in the Singular the layout
        // module named; the checks below catch another.
        let (n, var_offset, mask) = unsafe {
            (
                ring.byte_add(t.ring_n).cast::<i16>().read(),
                ring.byte_add(t.ring_var_offset).cast::<*const i32>().read(),
                ring.byte_add(t.ring_bitmask).cast::<u64>().read(),
            )
        };
        if usize::try_from(n).ok() != Some(variables) {
            return Err(mismatch(&format!(
                "a ring of {variables} variables reads N = {n}"
            )));
        }
        if var_offset.is_null() || !var_offset.is_aligned() {
            return Err(mismatch(&format!(
                "a ring's VarOffset reads {var_offset:?}"
            )));
        }
        if mask == 0 || mask & mask.wrapping_add(1) != 0 {
            return Err(mismatch(&format!("a ring's bitmask reads {mask:#x}")));
        }
        let mut slots = Vec::with_capacity(variables);
        for v in 1..=variables {
            // SAFETY: VarOffset holds an entry per variable, counted from 1.
            let entry = unsafe { var_offset.add(v).read() };
            let (Ok(slot), Ok(shift)) = (
                usize::try_from(entry & SLOT_MASK),
                u32::try_from(entry >> SLOT_BITS),
            ) else {
                return Err(mismatch(&format!("variable {v}'s VarOffset reads {entry}")));
            };
            if shift >= u64::BITS {
                return Err(mismatch(&format!("variable {v}'s VarOffset reads {entry}")));
            }
            slots.push((t.term_exp + slot * WORD, shift));
        }
        let mut reader = Reader {
            table: t,
            slots,
            mask,
            p,
            coefficients: Coefficients::Residue,
        };
        let mut exponents = vec![0u64; variables];
        for (m, sage) in monomials {
            // SAFETY: `m` is a polynomial of `ring`.
            let term = unsafe { reader.only_term(layout, m) }?;
            // SAFETY: `term` is a term of a polynomial of `ring`, and
            // `exponents` holds one per variable.
            unsafe { reader.exponents(term, &mut exponents) };
            if exponents != *sage {
                return Err(mismatch(&format!(
                    "the monomial {m} reads {exponents:?}, where Sage's exponents are {sage:?}"
                )));
            }
            for (i, &got) in exponents.iter().enumerate() {
                let v = c_int::try_from(i + 1)?;
                // SAFETY: `term` is a term of `ring`, of which `v` is a
                // variable, and pGetExp_Var is Singular's.
                let want = unsafe { (layout.get_exp)(term, v, ring) };
                if u64::try_from(want).ok() != Some(got) {
                    return Err(mismatch(&format!(
                        "variable {v} of {m} reads {got}, where Singular's pGetExp_Var reads {want}"
                    )));
                }
            }
        }
        if p == 0 {
            reader.coefficients = Coefficients::Rational;
            for (constant, numerator, denominator) in constants {
                // SAFETY: `constant` is a polynomial of `ring`.
                let term = unsafe { reader.only_term(layout, constant) }?;
                // SAFETY: `term` is a term of a polynomial of `ring`.
                let number = unsafe { reader.rational(term) }?;
                let (got_n, got_d) = number.ints(py)?;
                let form = if !denominator.eq(1)? {
                    "a fraction snumber"
                } else if numerator
                    .extract::<i64>()
                    .is_ok_and(|v| (-IMMEDIATE_BOUND..IMMEDIATE_BOUND).contains(&v))
                {
                    "an immediate integer"
                } else {
                    "an integer snumber"
                };
                if !(got_n.eq(numerator)? && got_d.eq(denominator)? && number.form() == form) {
                    return Err(mismatch(&format!(
                        "the constant {constant} reads {got_n}/{got_d} as {got}, where Singular \
                         holds {numerator}/{denominator} as {form}",
                        got = number.form()
                    )));
                }
            }
            return Ok(reader);
        }
        let [(constant, odd, _)] = constants else {
            return Err(mismatch(&format!(
                "a ring over GF({p}) is checked on {n} constants, not one",
                n = constants.len()
            )));
        };
        let odd: u64 = odd.extract()?;
        // SAFETY: `constant` is a polynomial of `ring`.
        let term = unsafe { reader.only_term(layout, constant) }?;
        // SAFETY: `term` is a term of a polynomial of `ring`.
        let held = unsafe { term.byte_add(t.term_coef).cast::<usize>().read() };
        if u64::try_from(held).ok() != Some(odd) {
            reader.coefficients = Coefficients::Gmp;
            // SAFETY: as above; an odd word is no GMP integer's address, which
            // `coefficient` refuses before it reads through it.
            let got = unsafe { reader.coefficient(term) }?;
            if got != odd {
                return Err(mismatch(&format!("the constant {constant} reads {got}")));
            }
        }
        Ok(reader)
    }

    /// The one term of `poly`.
    ///
    /// # Safety
    ///
    /// `poly` is a polynomial of the layout's type, of the reader's ring.
    unsafe fn only_term(
        &self,
        layout: &Layout,
        poly: &Bound<'_, PyAny>,
    ) -> PyResult<*const c_void> {
        // SAFETY: `poly` is of the layout's type, this function's condition.
        let term = unsafe { word(poly, layout.poly) }.cast_const();
        // SAFETY: `term` is a term of a polynomial of the reader's ring.
        if term.is_null() || !unsafe { self.next(term) }.is_null() {
            return Err(mismatch(&format!("{poly} reads as no one term")));
        }
        Ok(term)
    }

    /// The coefficient of `term`, the magnitude of an immediate integer
    /// written to `immediate`.
    ///
    /// # Safety
    ///
    /// `term` is a term of a polynomial of the reader's ring, which outlives
    /// `'t`.
    unsafe fn term_coefficient<'t>(
        &self,
        term: *const c_void,
        immediate: &'t mut [u64; 1],
    ) -> PyResult<Coefficient<'t>> {
        match self.coefficients {
            Coefficients::Residue | Coefficients::Gmp => {
                // SAFETY: `term` is a term, this function's condition.
                return Ok(Coefficient::Residue(unsafe { self.coefficient(term) }?));
            }
            Coefficients::Rational => {}
        }
        // SAFETY: as above.
        Ok(match unsafe { self.rational(term) }? {
            Number::Immediate(v) => {
                *immediate = [v.unsigned_abs()];
                Coefficient::Integer {
                    negative: v < 0,
                    magnitude: immediate,
                }
            }
            Number::Integer {
                negative,
                magnitude,
            } => Coefficient::Integer {
                negative,
                magnitude,
            },
            Number::Fraction {
                negative,
                numerator,
                denominator,
            } => Coefficient::Rational {
                negative,
                numerator,
                denominator,
            },
        })
    }

    /// The coefficient of `term` over Q.
    ///
    /// # Safety
    ///
    /// `term` is a term of a polynomial of the reader's ring, over Q, which
    /// outlives `'t`.
    unsafe fn rational<'t>(&self, term: *const c_void) -> PyResult<Number<'t>> {
        // SAFETY: `term` is a term, this function's condition.
        let held = unsafe {
            term.byte_add(self.table.term_coef)
                .cast::<*const c_void>()
                .read()
        };
        if held.addr() & IMMEDIATE_TAG != 0 {
            let v = i64::try_from(held.addr().cast_signed() >> IMMEDIATE_SHIFT)?;
            if v == 0 {
                return Err(mismatch("a coefficient reads the immediate integer 0"));
            }
            return Ok(Number::Immediate(v));
        }
        if held.is_null() || !held.addr().is_multiple_of(WORD) {
            return Err(mismatch(&format!("a coefficient reads {held:?}")));
        }
        // SAFETY: `held` is no immediate integer, so it points to the
        // coefficient's snumber, whose fields lie at the table's offsets.
        let s = unsafe { held.byte_add(self.table.number_s).cast::<c_int>().read() };
        // SAFETY: as above.
        let (negative, numerator) = unsafe { self.mpz(held.byte_add(self.table.number_z)) }?;
        match s {
            NUMBER_INTEGER => Ok(Number::Integer {
                negative,
                magnitude: numerator,
            }),
            0 | 1 => {
                // SAFETY: as above; a fraction's denominator is set.
                let (below, denominator) = unsafe { self.mpz(held.byte_add(self.table.number_n)) }?;
                if below {
                    return Err(mismatch("a coefficient's denominator reads negative"));
                }
                Ok(Number::Fraction {
                    negative,
                    numerator,
                    denominator,
                })
            }
            _ => Err(mismatch(&format!("a coefficient's snumber reads s = {s}"))),
        }
    }

    /// The sign and the magnitude of the GMP integer at `z`, not 0.
    ///
    /// # Safety
    ///
    /// `z` points to a GMP integer of a coefficient of the reader's ring,
    /// whose polynomial outlives `'t`.
    unsafe fn mpz<'t>(&self, z: *const c_void) -> PyResult<(bool, &'t [u64])> {
        // SAFETY: `z` is a GMP integer, this function's condition.
        let (size, limbs) = unsafe {
            (
                z.byte_add(self.table.mpz_size).cast::<c_int>().read(),
                z.byte_add(self.table.mpz_limbs).cast::<*const u64>().read(),
            )
        };
        let len = usize::try_from(size.unsigned_abs())?;
        if len == 0 || limbs.is_null() || !limbs.is_aligned() {
            return Err(mismatch(&format!(
                "a coefficient's GMP integer reads {size} limbs at {limbs:?}"
            )));
        }
        // SAFETY: the integer holds `len` limbs at `limbs`.
        let magnitude = unsafe { std::slice::from_raw_parts(limbs, len) };
        if magnitude.last() == Some(&0) {
            return Err(mismatch("a coefficient's GMP integer reads a top limb 0"));
        }
        Ok((size < 0, magnitude))
    }

    /// The coefficient of `term`, a residue in [1, p).
    ///
    /// # Safety
    ///
    /// `term` is a term of a polynomial of the reader's ring.
    unsafe fn coefficient(&self, term: *const c_void) -> PyResult<u64> {
        // SAFETY: `term` is a term, this function's condition.
        let held = unsafe {
            term.byte_add(self.table.term_coef)
                .cast::<*const c_void>()
                .read()
        };
        let c = match self.coefficients {
            Coefficients::Residue => u64::try_from(held.addr())?,
            Coefficients::Gmp => {
                if held.is_null() || !held.addr().is_multiple_of(WORD) {
                    return Err(mismatch(&format!("a coefficient reads {held:?}")));
                }
                // SAFETY: `held` points to the GMP integer of a coefficient
                // of a ring over Zn, which the reader checked.
                match unsafe { self.mpz(held) }? {
                    (false, &[c]) => c,
                    (negative, limbs) => {
                        return Err(mismatch(&format!(
                            "a coefficient's GMP integer reads {limbs:?}, negative {negative}"
                        )));
                    }
                }
            }
            Coefficients::Rational => {
                return Err(mismatch("a residue was read in a ring over Q"));
            }
        };
        if c == 0 || c >= self.p {
            return Err(mismatch(&format!(
                "a coefficient reads {c}, no residue of {p} but 0",
                p = self.p
            )));
        }
        Ok(c)
    }

    /// Writes the exponents of `term` into `out`, one per variable.
    ///
    /// # Safety
    ///
    /// `term` is a term of a polynomial of the reader's ring.
    unsafe fn exponents(&self, term: *const c_void, out: &mut [u64]) {
        debug_assert_eq!(out.len(), self.slots.len());
        for (o, &(at, shift)) in out.iter_mut().zip(&self.slots) {
            // SAFETY: the term's exponent words hold the variable's at `at`,
            // which the reader checked against pGetExp_Var.
            let held = unsafe { term.byte_add(at).cast::<u64>().read() };
            *o = (held >> shift) & self.mask;
        }
    }

    /// The term after `term`, NULL after the last.
    ///
    /// # Safety
    ///
    /// `term` is a term of a polynomial of the reader's ring.
    unsafe fn next(&self, term: *const c_void) -> *const c_void {
        // SAFETY: `term` is a term, this function's condition.
        unsafe {
            term.byte_add(self.table.term_next)
                .cast::<*const c_void>()
                .read()
        }
    }
}
