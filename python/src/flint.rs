//! `grobx.groebner` of python-flint's `nmod_mpoly` or `fmpq_mpoly`: their
//! reduced Gröbner basis, read from their FLINT structs and written into
//! new ones by the bridge (`grobx::bridge::flint`), with no text between.
//!
//! `flint/layout.py`, which the module holds, finds the structs at the
//! first call that meets python-flint loaded, and the module checks each
//! type's layout by a basis it computes and writes through it. A later
//! call checks its polynomials' type and context by a pointer each and
//! goes through Python only to make the basis's polynomials.

use std::ffi::c_void;

use grobx_core::bridge::flint::{
    self, Bridge, Fmpq, Nmod, Refusal, grobx_fmpq_mpoly_fns, grobx_nmod_mpoly_fns,
};
use grobx_core::{MonomialOrder, Params};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyString, PyType};
use pyo3::{ffi, intern};

use crate::probe::{
    HEADER, Kind, LayoutModule, basic_size, detect, layout_of_type, probe_params, table, type_name,
    word, word_inside,
};
use crate::{
    Answer, completed, failure, in_generator, interruptible, invalid, no_cofactors, raised, written,
};

/// The layout's detection.
const LAYOUT: LayoutModule = LayoutModule {
    source: ffi::c_str!(include_str!("../flint/layout.py")),
    file: c"grobx/python/flint/layout.py",
    name: c"_grobx_flint_layout",
};

/// Each type `layout.py` names, and its layout or why it has none: set at
/// the first call that meets python-flint loaded.
static KINDS: PyOnceLock<Vec<Kind<Layout>>> = PyOnceLock::new();

/// Where a polynomial type keeps its FLINT struct and its context, checked
/// to lie inside its objects, and the bridge of its table.
struct Layout {
    /// The offset of the FLINT struct inside a polynomial.
    poly: usize,
    /// The offset of the FLINT struct inside a context.
    ctx: usize,
    /// The offset of a polynomial's reference to its context.
    context: usize,
    /// The type of every polynomial's context.
    ctx_type: Py<PyType>,
    bridge: Bridge,
}

/// The reduced Gröbner basis of the ideal `polys` generate, in their
/// context's order: monic polynomials of that context, in increasing order
/// of their leading monomials. The polynomials are python-flint's
/// `nmod_mpoly` over GF(p), p a prime, or `fmpq_mpoly`, all of one type
/// and one context; the zero ideal's basis is []. `order`, where given,
/// is the context's; `params` makes the call's parameters of it.
///
/// Raises `TypeError` for no polynomial, another type, or polynomials of
/// two types or contexts; `grobx.Invalid` for an order that is not the
/// context's and for what the core refuses, such as a modulus that is no
/// prime; `grobx.Stopped` and `grobx.Rejected` as `grobx.groebner` does;
/// `ValueError` for what the bridge refuses; and `grobx.Error` where the
/// first call found no layout of the type.
pub(crate) fn groebner<'py>(
    py: Python<'py>,
    polys: &[Bound<'py, PyAny>],
    order: Option<MonomialOrder>,
    params: impl FnOnce(MonomialOrder) -> PyResult<Params>,
) -> PyResult<Answer> {
    let Some(first) = polys.first() else {
        return Err(PyTypeError::new_err(
            "groebner takes at least one polynomial, whose context or gens name the ring; the \
             zero ideal is [ctx.from_dict({})] for python-flint and [sympy.Poly(0, x)] for SymPy",
        ));
    };
    let ty = first.get_type();
    let layout = layout_of_type(
        py,
        &KINDS,
        "flint",
        &ty,
        || {
            detect(py, &LAYOUT, "python-flint", |ty, entry| {
                layout_of(py, ty, entry)
            })
        },
        |reason| failure(py, reason),
    )?
    .ok_or_else(|| PyTypeError::new_err(in_generator(&not_flint(&ty), 0, first)))?;
    let computed = compute(py, layout, &ty, polys, |own| {
        if let Some(order) = order
            && order != own
        {
            return Err(invalid(
                py,
                format!("order {order}: the polynomials' context orders by {own}"),
            ));
        }
        params(own)
    })?;
    Ok(Answer {
        basis: computed.basis.into_any().unbind(),
        cofactors: computed.cofactors.map(|c| c.into_any().unbind()),
        report: computed.report.map(|t| PyString::new(py, &t).unbind()),
        sink_error: computed.sink_error,
        seed: computed.seed,
    })
}

/// The message of an input or a generator of the type `ty`, which no path of
/// `grobx.groebner` takes.
pub(crate) fn not_flint(ty: &Bound<'_, PyType>) -> String {
    format!(
        "groebner takes an instance text, python-flint's nmod_mpoly or fmpq_mpoly, or SymPy's \
         Poly or Expr, not {name}",
        name = type_name(ty)
    )
}

/// The layout `entry`, a `layout.Layout`, of polynomials of `ty`: its
/// offsets checked to lie inside the objects, and the basis of its probe
/// checked against the one it expects.
fn layout_of(py: Python<'_>, ty: &Bound<'_, PyType>, entry: &Bound<'_, PyAny>) -> PyResult<Layout> {
    let generators = entry
        .getattr(intern!(py, "generators"))?
        .cast_into::<PyList>()?;
    let generators: Vec<Bound<'_, PyAny>> = generators.iter().collect();
    let Some(first) = generators.first() else {
        return Err(PyValueError::new_err("the probe has no generator"));
    };
    let ctx_type = first.call_method0(intern!(py, "context"))?.get_type();
    let poly_size = basic_size(ty)?;
    let ctx_size = basic_size(&ctx_type)?;
    let poly: usize = entry.getattr(intern!(py, "poly"))?.extract()?;
    let ctx: usize = entry.getattr(intern!(py, "ctx"))?.extract()?;
    let context: usize = entry.getattr(intern!(py, "context"))?.extract()?;
    let inside = (HEADER..poly_size).contains(&poly)
        && (HEADER..ctx_size).contains(&ctx)
        && word_inside(context, poly_size);
    if !inside {
        return Err(PyValueError::new_err(format!(
            "offsets {poly}, {ctx}, and {context} past objects of {poly_size} and {ctx_size} bytes"
        )));
    }
    let table = entry.getattr(intern!(py, "table"))?.cast_into::<PyDict>()?;
    let kind: String = entry.getattr(intern!(py, "kind"))?.extract()?;
    let bridge = match kind.as_str() {
        "nmod_mpoly" => Bridge::Nmod(nmod_bridge(&table)?),
        "fmpq_mpoly" => Bridge::Fmpq(fmpq_bridge(&table)?),
        other => {
            return Err(PyValueError::new_err(format!(
                "the table of {other:?}: nmod_mpoly or fmpq_mpoly"
            )));
        }
    };
    let layout = Layout {
        poly,
        ctx,
        context,
        ctx_type: ctx_type.unbind(),
        bridge,
    };
    let got = compute(py, &layout, ty, &generators, |order| {
        Ok(probe_params(order))
    })?
    .basis;
    let expected = entry.getattr(intern!(py, "expected"))?;
    if !got.eq(&expected)? {
        return Err(PyRuntimeError::new_err(format!(
            "the probe's basis came back as {got}, not {expected}"
        )));
    }
    Ok(layout)
}

/// What `compute` returns: the basis's polynomials, the cofactors' as a
/// list of rows where the call asked for them, the call report and the
/// sink's first write error as the core returned them, and the call's seed.
struct Computed<'py> {
    basis: Bound<'py, PyList>,
    cofactors: Option<Bound<'py, PyList>>,
    report: Option<String>,
    sink_error: Option<String>,
    seed: u64,
}

/// The basis of `polys`, at least one, through `layout`, the layout of
/// their type `ty`, under the parameters `params` makes of their context's
/// order.
fn compute<'py>(
    py: Python<'py>,
    layout: &Layout,
    ty: &Bound<'py, PyType>,
    polys: &[Bound<'py, PyAny>],
    params: impl FnOnce(MonomialOrder) -> PyResult<Params>,
) -> PyResult<Computed<'py>> {
    debug_assert!(!polys.is_empty(), "no polynomial");
    // SAFETY: each polynomial is checked to be of `ty` before its context
    // is read, the first by the caller, which took `ty` from it.
    let ctx = unsafe { context(layout, &polys[0]) };
    for (g, p) in polys.iter().enumerate() {
        // SAFETY: as above, `p` is of `ty` where its context is read.
        if !p.is_exact_instance(ty) || unsafe { context(layout, p) } != ctx {
            return Err(PyTypeError::new_err(in_generator(
                "groebner takes polynomials of one type and one context, which differ",
                g,
                p,
            )));
        }
    }
    // SAFETY: `ctx` is the reference the polynomials, which `polys` holds,
    // hold to their context, which stays alive while they do.
    let ctx = unsafe { Bound::from_borrowed_ptr(py, ctx) };
    if !ctx.is_exact_instance(layout.ctx_type.bind(py)) {
        return Err(PyRuntimeError::new_err(
            "grobx: a polynomial's context is of a type its layout's probe did not meet",
        ));
    }
    let ctx_struct = flint_struct(&ctx, layout.ctx).cast_const();
    let gens: Vec<*const c_void> = polys
        .iter()
        .map(|p| flint_struct(p, layout.poly).cast_const())
        .collect();
    // SAFETY: each address is the FLINT struct of a polynomial of the
    // layout's type, held by `polys` through the call, and `ctx_struct`
    // that of their context, which the probe found and checked.
    let read = unsafe { layout.bridge.read(&gens, ctx_struct) };
    let read = read.map_err(|e| match e {
        Refusal::Call(e) => Refusal::Call(written(e, polys)),
        Refusal::Argument(message) => Refusal::Argument(message),
    });
    let (instance, order, contents) = read.map_err(|e| refused(py, &e))?;
    let mut params = params(order.clone())?;
    let called = interruptible(py, &mut params, |params| {
        flint::groebner(&instance, order, params)
    })?;
    let called = called.map_err(|e| written(e, polys));
    let outcome = completed(py, called, params.options.seed)?;
    // A new polynomial of the context, checked to be one.
    let fresh = || -> PyResult<Bound<'py, PyAny>> {
        let b = ty.call1((0, &ctx))?;
        // SAFETY: `b` is checked to be of `ty` before its context is read.
        if !b.is_exact_instance(ty) || unsafe { context(layout, &b) } != ctx.as_ptr() {
            return Err(PyRuntimeError::new_err(
                "grobx: python-flint's (0, ctx) made no polynomial of ctx",
            ));
        }
        Ok(b)
    };
    let basis = outcome.basis;
    let mut out = Vec::with_capacity(basis.len());
    for i in 0..basis.len() {
        let b = fresh()?;
        // SAFETY: the struct is `b`'s, a new polynomial of the context of
        // `ctx_struct` that nothing else holds.
        let written = unsafe {
            layout
                .bridge
                .write(&basis, i, flint_struct(&b, layout.poly), ctx_struct)
        };
        written.map_err(|e| refused(py, &e))?;
        out.push(b);
    }
    let cofactors = match &outcome.cofactors {
        None if params.options.cofactors => return Err(no_cofactors(py)),
        None => None,
        Some(matrix) => {
            let mut rows = Vec::with_capacity(matrix.rows());
            for i in 0..matrix.rows() {
                let mut row = Vec::with_capacity(matrix.columns());
                for j in 0..matrix.columns() {
                    let c = fresh()?;
                    // SAFETY: as the basis's polynomial above.
                    let written = unsafe {
                        layout.bridge.write_cofactor(
                            (matrix, &basis, &contents),
                            (i, j),
                            flint_struct(&c, layout.poly),
                            ctx_struct,
                        )
                    };
                    written.map_err(|e| refused(py, &e))?;
                    row.push(c);
                }
                rows.push(PyList::new(py, row)?);
            }
            Some(PyList::new(py, rows)?)
        }
    };
    Ok(Computed {
        basis: PyList::new(py, out)?,
        cofactors,
        report: outcome.report,
        sink_error: outcome.sink_error,
        seed: params.options.seed,
    })
}

/// The address of the FLINT struct at `offset` inside `obj`.
fn flint_struct(obj: &Bound<'_, PyAny>, offset: usize) -> *mut c_void {
    obj.as_ptr().wrapping_byte_add(offset).cast()
}

/// The context object `p` refers to.
///
/// # Safety
///
/// `p` is of the type of `layout`, whose objects hold the reference at
/// `layout.context`, a word-aligned offset inside them.
unsafe fn context(layout: &Layout, p: &Bound<'_, PyAny>) -> *mut ffi::PyObject {
    // SAFETY: this function's condition.
    unsafe { word(p, layout.context).cast() }
}

/// The error of what the bridge refuses: `ValueError` for an argument, and
/// the core's error as `raised` raises it.
fn refused(py: Python<'_>, e: &Refusal) -> PyErr {
    match e {
        Refusal::Argument(message) => PyValueError::new_err(message.clone()),
        Refusal::Call(e) => raised(py, e),
    }
}

/// The bridge of `nmod_mpoly` of the table `fields`.
fn nmod_bridge(fields: &Bound<'_, PyDict>) -> PyResult<Nmod> {
    let fns = table!(
        fields,
        grobx_nmod_mpoly_fns {
            offsets: [],
            functions: [
                ctx_nvars,
                ctx_ord,
                ctx_modulus,
                length,
                degrees_fit_si,
                get_term_exp_ui,
                get_term_coeff_ui,
                zero,
                fit_length,
                push_term_ui_ui
            ]
        }
    );
    Nmod::new(&fns).map_err(|e| refused(fields.py(), &e))
}

/// The bridge of `fmpq_mpoly` of the table `fields`.
fn fmpq_bridge(fields: &Bound<'_, PyDict>) -> PyResult<Fmpq> {
    let fns = table!(
        fields,
        grobx_fmpq_mpoly_fns {
            offsets: [content_offset, zpoly_offset, zctx_offset],
            functions: [
                ctx_nvars,
                ctx_ord,
                length,
                degrees_fit_si,
                get_term_exp_ui,
                term_coeff_ref,
                zero,
                fit_length,
                push_term_fmpz_ui,
                fmpz_bits,
                fmpz_sgn,
                fmpz_abs,
                fmpz_neg,
                fmpz_one,
                fmpz_clear,
                fmpz_get_ui_array,
                fmpz_set_ui_array,
                fmpq_set_fmpz_frac
            ]
        }
    );
    Fmpq::new(&fns).map_err(|e| refused(fields.py(), &e))
}
