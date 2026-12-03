//! The Python extension module `grobx`, a thin wrapper over the core: the
//! one API every measurement goes through (`OBJECTIVES.md`, _Measurement_).

use std::ffi::CStr;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::ptr;
use std::time::Duration;

use grobx_core::terms::{Basis, Cofactors, Derivation};
use grobx_core::{
    BadGenerator, CheckerMode, Error as CoreError, MonomialOrder, Outcome, Params, ReportSink,
    Threads, VERSION,
};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyList, PyString, PyType};
use pyo3::{ffi, intern};

use crate::interrupt::interruptible;
use crate::probe::items;

mod dicts;
mod flint;
mod interrupt;
mod polydict;
mod probe;
mod sage;
mod sympy;

// small-block-time.4 design-checked -- the Python module sets the crate's allocator as its global allocator, not the crate setting it for every program that links it (not measured)
#[global_allocator]
static GLOBAL: grobx_core::Allocator = grobx_core::Allocator;

/// The exceptions' source, run as the module `ERRORS_MODULE` at the
/// module's import.
const ERRORS_SOURCE: &CStr = ffi::c_str!(include_str!("errors.py"));
const ERRORS_FILE: &CStr = c"grobx/python/src/errors.py";
const ERRORS_MODULE: &CStr = c"_grobx_errors";

/// The classes of `errors.py`, set at the module's import.
static ERRORS: PyOnceLock<Errors> = PyOnceLock::new();

// f4-gfp.37 design-checked -- every error of the core is raised as a subclass of grobx.Error: grobx.Invalid, also a ValueError, for an instance or a parameter the call cannot take, grobx.Stopped for a bound that stopped the call and grobx.Rejected for the checker's rejection, each with its fields, and grobx.Error itself for the rest, not returned in a result's field (not measured)
struct Errors {
    error: Py<PyType>,
    invalid: Py<PyType>,
    stopped: Py<PyType>,
    rejected: Py<PyType>,
}

/// A flag another thread raises to stop a call.
// f4-gfp.33 practice-checked: releasing the GIL -- grobx.Cancel wraps the engine's flag, which the call polls with the GIL released, not a threading.Event polled through the GIL
#[pyclass(name = "Cancel", module = "grobx", frozen)]
struct Cancel(grobx_core::Cancel);

#[pymethods]
impl Cancel {
    #[new]
    fn new() -> Cancel {
        Cancel(grobx_core::Cancel::new())
    }

    fn set(&self) {
        self.0.set();
    }

    fn is_set(&self) -> bool {
        self.0.is_set()
    }
}

/// What `grobx.groebner` returns. A stop and the checker's rejection raise,
/// so a result always holds a basis, one the checker accepted where the call
/// asked for it.
#[pyclass(name = "Result", module = "grobx", frozen)]
struct Answer {
    /// The basis in the input's kind: the canonical basis text for a text,
    /// a list of polynomials of their context for python-flint's, a list of
    /// `Poly`s for SymPy's `Poly`s and `Expr`s.
    // f4-gfp.54 design-checked -- the basis and cofactor texts become Python strings inside the call, and every read returns the same object, not a copy made at each read (not measured)
    #[pyo3(get)]
    basis: Py<PyAny>,
    /// The cofactors where the call asked for them, as the basis comes: the
    /// cofactor text, or a list per element of a polynomial per generator.
    #[pyo3(get)]
    cofactors: Option<Py<PyAny>>,
    /// The call report where the call asked for it, else None.
    // call-report.16 design-checked -- Python takes a keyword report, False by default, and Result.report is a str made inside the call, or None, not a list of parsed lines nor a callback per line (not measured)
    #[pyo3(get)]
    report: Option<Py<PyString>>,
    /// The first error `report_file`'s writes met, after which the call
    /// wrote no line to it; None where every line reached it.
    #[pyo3(get)]
    sink_error: Option<String>,
    /// The seed the call ran under, the one drawn where `seed` was None.
    #[pyo3(get)]
    seed: u64,
}

/// What `grobx.groebner_sage` returns.
#[pyclass(name = "SageResult", module = "grobx", frozen)]
struct SageAnswer {
    /// The basis as `dicts::elements` gives it, made inside the call; None
    /// where a bound stopped the run or the checker rejected the result.
    #[pyo3(get)]
    basis: Option<Py<PyList>>,
    /// "deadline", "cancel", or "memory" where a bound stopped the run.
    #[pyo3(get)]
    stopped: Option<&'static str>,
    /// The cofactors as `dicts::cofactor_rows` gives them where the call
    /// asked for them and holds a basis.
    #[pyo3(get)]
    cofactors: Option<Py<PyList>>,
    #[pyo3(get)]
    certified: Option<bool>,
    #[pyo3(get)]
    flaw: Option<String>,
    /// The call report where the call asked for it, else None.
    // call-report.16 design-checked -- Python takes a keyword report, False by default, and Result.report is a str made inside the call, or None, not a list of parsed lines nor a callback per line (not measured)
    #[pyo3(get)]
    report: Option<Py<PyString>>,
    /// The first error `report_file`'s writes met, after which the call
    /// wrote no line to it; None where every line reached it.
    #[pyo3(get)]
    sink_error: Option<String>,
    /// The seed the call ran under, the one drawn where `seed` was None.
    #[pyo3(get)]
    seed: u64,
}

/// The reduced Gröbner basis of `input` (`OBJECTIVES.md`, _Measurement_
/// and _Call parameters_): an instance text, python-flint's polynomials
/// (`flint::groebner`), or SymPy's `Poly`s or `Expr`s (`sympy::groebner`).
/// `order` None is the input's order: grevlex for a text and for SymPy's,
/// the context's for python-flint's polynomials. A text takes
/// "grevlex", "deglex", "lex", or a block order "block:k1,…,km", as the
/// core's `MonomialOrder::from_str` says, and SymPy's polynomials "grlex"
/// for "deglex" too. `gens`, the variables, and `modulus`, the prime of
/// GF(p), are for SymPy's polynomials alone. In lex the grevlex basis of a
/// zero-dimensional ideal of degree at
/// most 65535 is changed to lex by FGLM, and otherwise F4 runs in lex. The
/// characteristic is a prime below 2^64, or 0 for Q, where the basis is
/// lifted from runs over primes of [2^61, 2^62), as the core's `groebner`
/// says.
/// `threads` 0 is all the machine has, `seed` None draws one
/// (`grobx_core::random_seed`), `deadline` is in milliseconds,
/// `memory` in bytes, and `checker` is an error bound in [0, 1), an int or
/// a float, 0 for exact. `exact_reduction` reduces every row on its own
/// at every prime (`Options::exact_reduction`). `report` asks for the call
/// report. `report_file`, a
/// path, asks for it too, and the file, created at the call's start,
/// takes each line as the call meets it, unbuffered, so a call that raises
/// or never returns leaves its report so far, a raising call's ending with
/// its `error` line.
#[pyfunction]
#[pyo3(signature = (input, *, order=None, gens=None, modulus=None, threads=0, seed=None,
                    deadline=None, cancel=None, memory=None, checker=None, cofactors=false,
                    exact_reduction=false, report=false, report_file=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "the keywords of grobx.groebner, which pyo3 takes as one argument each"
)]
fn groebner(
    py: Python<'_>,
    input: &Bound<'_, PyAny>,
    order: Option<&str>,
    gens: Option<Bound<'_, PyAny>>,
    modulus: Option<Bound<'_, PyAny>>,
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
) -> PyResult<Answer> {
    // SymPy's input alone has `gens` and `modulus`, and an order name of its
    // own, so every other input's order is read once its kind is known.
    let parsed = || {
        order
            .map(str::parse::<MonomialOrder>)
            .transpose()
            .map_err(|e| raised(py, &e))
    };
    let sympy_alone = || {
        if gens.is_none() && modulus.is_none() {
            return Ok(());
        }
        Err(invalid(
            py,
            "gens and modulus: for SymPy's polynomials alone".to_string(),
        ))
    };
    let checker = checker.map(|c| checker_mode(&c)).transpose()?;
    let params = |order: MonomialOrder| {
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
        params.options.checker = checker;
        params.options.cofactors = cofactors;
        params.options.exact_reduction = exact_reduction;
        Ok(params)
    };
    let Ok(text) = input.cast::<PyString>() else {
        let polys =
            items(input).map_err(|_| PyTypeError::new_err(flint::not_flint(&input.get_type())))?;
        if let Some(first) = polys.first() {
            if sympy::is_sympy(first)? {
                let ring = sympy::Keywords {
                    gens,
                    modulus,
                    order,
                };
                return sympy::groebner(py, &polys, ring, params);
            }
            sympy_alone()?;
        }
        return flint::groebner(py, &polys, parsed()?, params);
    };
    sympy_alone()?;
    let mut params = params(parsed()?.unwrap_or(MonomialOrder::Grevlex))?;
    let text = text.to_str()?;
    // f4-gfp.33 practice-checked: releasing the GIL -- the call releases the GIL while it computes, so another Python thread can raise the flag
    let called = interruptible(py, &mut params, |params| grobx_core::groebner(text, params))?;
    let outcome = completed(py, called, params.options.seed)?;
    // text-stop-latency.10 design-checked -- the Python module's copy of each text into a Python string, and the C interface's handover of its texts, stay without a check, not a copy in chunks with a check between them (log 0057-1)
    Ok(Answer {
        basis: string_of(py, outcome.basis)?.into_any(),
        cofactors: outcome
            .cofactors
            .map(|t| string_of(py, t).map(Py::into_any))
            .transpose()?,
        report: outcome.report.map(|t| PyString::new(py, &t).unbind()),
        sink_error: outcome.sink_error,
        seed: params.options.seed,
    })
}

/// The generator `index`, `poly`, as an error names it: written by Python's
/// `str`, and where that raises, as a polynomial of a broken ring's does, by
/// what it raised.
fn bad_generator(index: usize, poly: &Bound<'_, PyAny>) -> BadGenerator {
    match poly.str() {
        Ok(string) => BadGenerator::new(index, string),
        Err(e) => BadGenerator::new(index, format_args!("(str raised {e})")),
    }
}

/// `error`, its generator written as Python writes that of `polys`.
fn written(mut error: CoreError, polys: &[Bound<'_, PyAny>]) -> CoreError {
    if let Some(at) = error.generator_mut()
        && let Some(poly) = polys.get(at.index)
    {
        *at = bad_generator(at.index, poly);
    }
    error
}

/// `message`, which the generator `index`, `poly`, causes, with that
/// generator as an error of the core names it.
fn in_generator(message: &str, index: usize, poly: &Bound<'_, PyAny>) -> String {
    format!("{message} in {at}", at = bad_generator(index, poly))
}

/// The outcome of the core's call that returned `called` and ran under
/// `seed`: `grobx.Stopped` where a bound stopped the call,
/// `grobx.Rejected` where the checker rejected the result, and `raised`'s
/// exception for any other error.
fn completed<B, C, D>(
    py: Python<'_>,
    called: Result<Outcome<B, C, D>, CoreError>,
    seed: u64,
) -> PyResult<Outcome<B, C, D>> {
    let error = match called {
        Ok(outcome) => return Ok(outcome),
        Err(error) => error,
    };
    match error {
        CoreError::Stopped {
            stop,
            report,
            sink_error,
            ..
        } => {
            let name = stop.name();
            let message = format!("Stopped: the call stopped at its {name} (seed {seed})");
            let fields = (message, name, seed, report, sink_error);
            let class = &errors_of(py)?.stopped;
            Err(PyErr::from_type(class.bind(py).clone(), fields))
        }
        CoreError::Rejected {
            flaw,
            report,
            sink_error,
            ..
        } => {
            let message = format!("Rejected: the checker rejected the basis (seed {seed}): {flaw}");
            let fields = (message, flaw, seed, report, sink_error);
            let class = &errors_of(py)?.rejected;
            Err(PyErr::from_type(class.bind(py).clone(), fields))
        }
        CoreError::Syntax { .. }
        | CoreError::UnknownVariable { .. }
        | CoreError::RepeatedVariable { .. }
        | CoreError::Characteristic { .. }
        | CoreError::Overflow { .. }
        | CoreError::Size
        | CoreError::NoInverse { .. }
        | CoreError::Order { .. }
        | CoreError::Memory
        | CoreError::Clock
        | CoreError::Misfit { .. }
        | CoreError::Drops { .. }
        | CoreError::NotBuilt { .. }
        | CoreError::Unsupported { .. }
        | CoreError::Threads
        | _ => Err(raised(py, &error)),
    }
}

/// The `grobx.SageResult` of the core's call of `params` that returned
/// `called`: a stop and a rejection are fields of the result, which then
/// holds no basis; any other error is `raised`'s exception.
fn sage_answer(
    py: Python<'_>,
    called: Result<Outcome<Basis, Cofactors, Derivation>, CoreError>,
    params: &Params,
) -> PyResult<SageAnswer> {
    let seed = params.options.seed;
    let without_basis = |report: Option<String>, sink_error: Option<String>| SageAnswer {
        basis: None,
        stopped: None,
        cofactors: None,
        certified: None,
        flaw: None,
        report: report.map(|t| PyString::new(py, &t).unbind()),
        sink_error,
        seed,
    };
    match called {
        Ok(outcome) => {
            let cofactors = match &outcome.cofactors {
                None if params.options.cofactors => {
                    return Err(PyRuntimeError::new_err(
                        "grobx: the call returned no cofactors",
                    ));
                }
                None => None,
                Some(matrix) => Some(dicts::cofactor_rows(py, matrix)?.unbind()),
            };
            Ok(SageAnswer {
                basis: Some(dicts::elements(py, &outcome.basis)?.unbind()),
                cofactors,
                certified: params.options.checker.map(|_| true),
                ..without_basis(outcome.report, outcome.sink_error)
            })
        }
        Err(CoreError::Stopped {
            stop,
            report,
            sink_error,
            ..
        }) => Ok(SageAnswer {
            stopped: Some(stop.name()),
            ..without_basis(report, sink_error)
        }),
        Err(CoreError::Rejected {
            flaw,
            report,
            sink_error,
            ..
        }) => Ok(SageAnswer {
            certified: Some(false),
            flaw: Some(flaw),
            ..without_basis(report, sink_error)
        }),
        Err(e) => Err(raised(py, &e)),
    }
}

/// The parameters of a call of the keywords `grobx.groebner` and the flint
/// calls share, as `grobx.groebner` says, in `order`.
#[allow(
    clippy::too_many_arguments,
    reason = "the keywords the calls share, which pyo3 takes as one argument each"
)]
fn call_params(
    order: MonomialOrder,
    threads: usize,
    seed: Option<u64>,
    deadline: Option<u64>,
    cancel: Option<Bound<'_, Cancel>>,
    memory: Option<u64>,
    report: bool,
    report_file: Option<PathBuf>,
) -> PyResult<Params> {
    // f4-gfp.31 design-checked -- threads = 0 means all the machine has, not None (not measured)
    let threads = match NonZeroUsize::new(threads) {
        None => Threads::All,
        Some(n) => Threads::Count(n),
    };
    // input-redundancy-time.10 design-checked -- no keyword, switch, or field sets Params::echelon: the call runs with it on, as with signatures, not a keyword, a switch, and a field for it (not measured)
    let mut params = Params::new(order, threads, seed.unwrap_or_else(grobx_core::random_seed));
    params.options.deadline = deadline.map(Duration::from_millis);
    params.options.cancel = cancel.map(|c| c.get().0.clone());
    params.options.memory = memory;
    params.options.report = report || report_file.is_some();
    // error-report.3 design-checked -- Python's report_file names a file the call writes each report line to as it meets it, unbuffered, not the report returned in Result.report alone, which a raising or aborted call never returns (not measured)
    if let Some(path) = report_file {
        let file = File::create(&path)
            .map_err(|e| PyOSError::new_err(format!("{path}: {e}", path = path.display())))?;
        params.options.report_sink = Some(ReportSink::new(file));
    }
    Ok(params)
}

// text-copy-peak.3 tuned-checked -- a text is handed to its Python string 2^18 bytes at a time, not 2^16, 2^20, or 2^21 bytes (log 0081-1)
/// The bytes `string_of` copies into a Python string at a time; a text of
/// at most this many is copied at once.
#[allow(
    clippy::expect_used,
    reason = "a constant: 2^18 is not zero, which the compiler evaluates"
)]
const TEXT_CHUNK: NonZeroUsize = NonZeroUsize::new(1 << 18).expect("2^18 is not zero");

// text-copy-peak.1 design-checked -- a long text is copied into its Python string a chunk at a time by text::hand_over, which gives back the core's pages behind each chunk, not copied whole while the core's text stands, nor made a string at its first read after the call, nor written by the core into the string (log 0081-1)
// text-copy-peak.5 design-checked -- a text of at most TEXT_CHUNK bytes is copied into its string at once, not handed over in chunks (not measured)
// text-copy-peak.8 design-checked -- the basis and the cofactor texts become strings by string_of, and the report text by one copy, not the report text as well, whose CPU name may hold bytes past ASCII (not measured)
/// `text`, the core's ASCII, as a Python string. A text of at most
/// `TEXT_CHUNK` bytes is copied at once. A longer one is copied into a
/// string of its length a chunk at a time by `grobx_core::text::hand_over`,
/// which gives back the pages of `text` behind each chunk, so that the two
/// stand together about once; the string is then read back at its first,
/// middle, and last character.
fn string_of(py: Python<'_>, text: String) -> PyResult<Py<PyString>> {
    let len = text.len();
    if len <= TEXT_CHUNK.get() {
        return Ok(PyString::new(py, &text).unbind());
    }
    let ends = [0, len / 2, len - 1];
    let written = ends.map(|i| text.as_bytes()[i]);
    let (string, at) = blank(py, len)?;
    grobx_core::text::hand_over(text, TEXT_CHUNK, |from, part| {
        // SAFETY: `hand_over` hands chunks that cover [0, len) once, each
        // at its offset, and `at` points at the string's len characters,
        // which nothing else reads or writes before the string is
        // returned.
        unsafe { ptr::copy_nonoverlapping(part.as_ptr(), at.add(from), part.len()) };
    })?;
    // text-copy-peak.7 design-checked -- the string is read back at its first, middle, and last character, not trusted unread, since the limited API does not say that PyUnicode_AsUTF8AndSize points at the string's characters (not measured)
    for (i, byte) in ends.into_iter().zip(written) {
        let index = ffi::Py_ssize_t::try_from(i)?;
        // SAFETY: `string` is a str of len characters, and index < len.
        let read = unsafe { ffi::PyUnicode_ReadChar(string.as_ptr(), index) };
        if read == ffi::Py_UCS4::MAX {
            return Err(PyErr::fetch(py));
        }
        if read != ffi::Py_UCS4::from(byte) {
            return Err(PyRuntimeError::new_err(format!(
                "the text's string reads {read} at {i}, where the text holds {byte}"
            )));
        }
    }
    Ok(string.unbind())
}

// text-copy-peak.2 design-checked -- a string of len ASCII characters is made under the limited API by growing a string of two characters with PyUnicode_Resize, its characters reached by PyUnicode_AsUTF8AndSize, not by PyUnicode_New and PyUnicode_DATA outside the limited API, nor by a module built without abi3 for one interpreter (f4-gfp.32) (not measured)
/// The characters of the string `blank` grows: two, since the
/// interpreter may share a string of one character, which no resize may
/// change in place.
const SEED: &CStr = c"..";

/// A new Python string of `len` ASCII characters not yet written, `len`
/// at least 2, and a pointer to its characters, which nothing else holds.
fn blank(py: Python<'_>, len: usize) -> PyResult<(Bound<'_, PyString>, *mut u8)> {
    debug_assert!(len >= 2, "{len} characters");
    let size = ffi::Py_ssize_t::try_from(len)?;
    let seed = ffi::Py_ssize_t::try_from(SEED.count_bytes())?;
    // SAFETY: the string of `SEED` is new, so its one reference is this
    // function's, which PyUnicode_Resize may replace and gives back where
    // it fails; `raw` is then owned by `string`.
    let string = unsafe {
        let mut raw = ffi::PyUnicode_FromStringAndSize(SEED.as_ptr(), seed);
        if raw.is_null() {
            return Err(PyErr::fetch(py));
        }
        if ffi::PyUnicode_Resize(&raw mut raw, size) != 0 {
            ffi::Py_DecRef(raw);
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr(py, raw).cast_into_unchecked::<PyString>()
    };
    let mut got: ffi::Py_ssize_t = 0;
    // SAFETY: `string` is a str, and `got` a Py_ssize_t to write.
    let at = unsafe { ffi::PyUnicode_AsUTF8AndSize(string.as_ptr(), &raw mut got) };
    if at.is_null() {
        return Err(PyErr::fetch(py));
    }
    if got != size {
        return Err(PyRuntimeError::new_err(format!(
            "a string of {len} characters reads {got} bytes"
        )));
    }
    Ok((string, at.cast_mut().cast::<u8>()))
}

// f4-gfp.34 design-checked -- one keyword, the error bound as a number, int or float, 0 for exact, read by `CheckerMode::from_error`, not two keywords for the mode and the bound nor a word for the exact checker beside 0 (not measured)
fn checker_mode(value: &Bound<'_, PyAny>) -> PyResult<CheckerMode> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "checker: an error bound in [0, 1), not a bool",
        ));
    }
    let error: f64 = value.extract()?;
    CheckerMode::from_error(error).ok_or_else(|| {
        invalid(
            value.py(),
            format!("checker {error}: an error bound in [0, 1), 0 for exact"),
        )
    })
}

/// The core's error `e` as its exception of `errors.py`, its message
/// opening with the variant's name (`variant`): `grobx.Invalid` for what the
/// caller passed, `grobx.Error` for the rest.
fn raised(py: Python<'_>, e: &CoreError) -> PyErr {
    let message = format!("{variant}: {e}", variant = variant(e));
    match e {
        CoreError::Syntax { .. }
        | CoreError::UnknownVariable { .. }
        | CoreError::RepeatedVariable { .. }
        | CoreError::Characteristic { .. }
        | CoreError::Overflow { .. }
        | CoreError::Size
        | CoreError::NoInverse { .. }
        | CoreError::Order { .. }
        | CoreError::Memory
        | CoreError::NotBuilt { .. }
        | CoreError::Unsupported { .. } => invalid(py, message),
        CoreError::Threads
        | CoreError::Drops { .. }
        | CoreError::Misfit { .. }
        | CoreError::Clock
        | _ => failure(py, message),
    }
}

/// The characteristic the Python int `value` names, `grobx.Invalid` past
/// 2^64, as the core refuses a number that is no prime.
fn characteristic_of(value: &Bound<'_, PyAny>) -> PyResult<u64> {
    value.extract().map_err(|_| {
        raised(
            value.py(),
            &CoreError::Characteristic {
                value: value.to_string(),
            },
        )
    })
}

/// The error of a call that asked for cofactors and got none.
fn no_cofactors(py: Python<'_>) -> PyErr {
    failure(py, "the call returned no cofactors".to_string())
}

/// `grobx.Invalid` with `message`: what the caller passed.
fn invalid(py: Python<'_>, message: String) -> PyErr {
    match errors_of(py) {
        Ok(errors) => PyErr::from_type(errors.invalid.bind(py).clone(), (message,)),
        Err(e) => e,
    }
}

/// `grobx.Error` with `message`: a failure that is none of the caller's.
fn failure(py: Python<'_>, message: String) -> PyErr {
    match errors_of(py) {
        Ok(errors) => PyErr::from_type(errors.error.bind(py).clone(), (message,)),
        Err(e) => e,
    }
}

/// The exceptions' classes, which the module's import sets.
fn errors_of(py: Python<'_>) -> PyResult<&'static Errors> {
    ERRORS
        .get(py)
        .ok_or_else(|| PyRuntimeError::new_err("grobx's exceptions are not set up"))
}

/// The classes of `errors.py`, run as its module.
fn errors(py: Python<'_>) -> PyResult<Errors> {
    let module = PyModule::from_code(py, ERRORS_SOURCE, ERRORS_FILE, ERRORS_MODULE)?;
    let class = |name: &Bound<'_, PyString>| -> PyResult<Py<PyType>> {
        Ok(module.getattr(name)?.cast_into::<PyType>()?.unbind())
    };
    Ok(Errors {
        error: class(intern!(py, "Error"))?,
        invalid: class(intern!(py, "Invalid"))?,
        stopped: class(intern!(py, "Stopped"))?,
        rejected: class(intern!(py, "Rejected"))?,
    })
}

/// The name of the error's variant, which the message of its exception
/// opens with: "Error" for `Misfit`, which `groebner` never returns, for
/// `Clock`, which it returns only on wasm32 in a browser, and for a variant
/// the crate adds later.
fn variant(e: &CoreError) -> &'static str {
    match e {
        CoreError::Syntax { .. }
        | CoreError::UnknownVariable { .. }
        | CoreError::RepeatedVariable { .. }
        | CoreError::Characteristic { .. }
        | CoreError::Overflow { .. }
        | CoreError::Size
        | CoreError::NoInverse { .. }
        | CoreError::Order { .. }
        | CoreError::Memory
        | CoreError::Drops { .. }
        | CoreError::NotBuilt { .. }
        | CoreError::Unsupported { .. }
        | CoreError::Threads
        | CoreError::Stopped { .. }
        | CoreError::Rejected { .. } => e.name(),
        CoreError::Misfit { .. } | CoreError::Clock | _ => "Error",
    }
}

// trace-replay.14 design-checked -- the wrapper exposes neither grobx::learn nor grobx::replay, not keywords of grobx.groebner for the trace mode (not measured)
// The module's state is PyOnceLock and frozen classes, and a call computes on a thread of its own and stops by
// the engine's atomic flag, so a free-threaded CPython keeps its GIL off on import.
#[pymodule(gil_used = false)]
fn grobx(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let errors = ERRORS.get_or_try_init(py, || errors(py))?;
    m.add_function(wrap_pyfunction!(groebner, m)?)?;
    m.add_function(wrap_pyfunction!(sage::groebner_sage, m)?)?;
    m.add_class::<Cancel>()?;
    m.add_class::<Answer>()?;
    m.add_class::<SageAnswer>()?;
    m.add("Error", errors.error.bind(py))?;
    m.add("Invalid", errors.invalid.bind(py))?;
    m.add("Stopped", errors.stopped.bind(py))?;
    m.add("Rejected", errors.rejected.bind(py))?;
    m.add("__version__", VERSION)?;
    Ok(())
}
