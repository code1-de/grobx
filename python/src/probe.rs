//! What the bridges to other packages' polynomials share: the run of a
//! layout module, after `grobx_probe.py`, which every layout module
//! imports; the types a layout module names, each with its layout or why
//! it has none, detected at the first call that meets the package loaded;
//! the words a layout's offsets read inside a Python object; a layout's
//! table; and a probe's parameters.

use std::ffi::{CStr, c_void};
use std::num::NonZeroUsize;

use grobx_core::{MonomialOrder, Params, Threads};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyString, PyType};
use pyo3::{ffi, intern};

const PROBE_SOURCE: &CStr = ffi::c_str!(include_str!("../grobx_probe.py"));
const PROBE_FILE: &CStr = c"grobx/python/grobx_probe.py";
/// The name a layout module imports, which `PyModule::from_code` enters in
/// `sys.modules`.
const PROBE_MODULE: &CStr = c"grobx_probe";

static PROBE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

/// A pointer-sized word.
pub(crate) const WORD: usize = size_of::<*mut c_void>();
/// The Python header every object starts with.
pub(crate) const HEADER: usize = size_of::<ffi::PyObject>();

/// A layout module the extension holds: its source, the file it came from,
/// and the module it runs as.
pub(crate) struct LayoutModule {
    pub(crate) source: &'static CStr,
    pub(crate) file: &'static CStr,
    pub(crate) name: &'static CStr,
}

/// A type a layout module names, and its layout or why it has none.
pub(crate) struct Kind<L> {
    ty: Py<PyType>,
    layout: Result<L, String>,
}

/// The layout of `ty`, detected by `detect` into `kinds` at the first call
/// that meets the module `package` loaded: None before, and where `ty` is
/// no type the layout module names; where `ty` has none, the error
/// `unusable` makes of the reason.
pub(crate) fn layout_of_type<'a, L>(
    py: Python<'_>,
    kinds: &'a PyOnceLock<Vec<Kind<L>>>,
    package: &str,
    ty: &Bound<'_, PyType>,
    detect: impl FnOnce() -> PyResult<Vec<Kind<L>>>,
    unusable: impl FnOnce(String) -> PyErr,
) -> PyResult<Option<&'a L>> {
    let found = if let Some(found) = kinds.get(py) {
        found
    } else {
        let loaded = py
            .import(intern!(py, "sys"))?
            .getattr(intern!(py, "modules"))?
            .contains(package)?;
        if !loaded {
            return Ok(None);
        }
        kinds.get_or_try_init(py, detect)?
    };
    let Some(kind) = found.iter().find(|k| k.ty.bind(py).is(ty)) else {
        return Ok(None);
    };
    kind.layout
        .as_ref()
        .map(Some)
        .map_err(|reason| unusable(reason.clone()))
}

/// The types `module`'s `layouts()` names, each with its layout, which
/// `layout_of` makes of the module's entry and checks, or why it has none;
/// `package` names the package whose types they are in a reason.
pub(crate) fn detect<L>(
    py: Python<'_>,
    module: &LayoutModule,
    package: &str,
    layout_of: impl Fn(&Bound<'_, PyType>, &Bound<'_, PyAny>) -> PyResult<L>,
) -> PyResult<Vec<Kind<L>>> {
    PROBE.get_or_try_init(py, || {
        PyModule::from_code(py, PROBE_SOURCE, PROBE_FILE, PROBE_MODULE).map(Bound::unbind)
    })?;
    let module = PyModule::from_code(py, module.source, module.file, module.name)?;
    let found = module.getattr(intern!(py, "layouts"))?.call0()?;
    let mut kinds = Vec::new();
    for (ty, entry) in found.cast_into::<PyDict>()?.iter() {
        let ty = ty.cast_into::<PyType>()?;
        let layout = match entry.cast::<PyString>() {
            Ok(reason) => Err(reason.to_str()?.to_string()),
            Err(_) => layout_of(&ty, &entry).map_err(|e| {
                format!(
                    "grobx: no layout of {package}'s {name}: {e}",
                    name = type_name(&ty)
                )
            }),
        };
        kinds.push(Kind {
            ty: ty.unbind(),
            layout,
        });
    }
    Ok(kinds)
}

/// The name of the type `ty`, "?" where it has none.
pub(crate) fn type_name(ty: &Bound<'_, PyType>) -> String {
    ty.name()
        .map_or_else(|_| "?".to_string(), |n| n.to_string())
}

/// The size of `ty`'s objects, `__basicsize__`.
pub(crate) fn basic_size(ty: &Bound<'_, PyType>) -> PyResult<usize> {
    ty.getattr(intern!(ty.py(), "__basicsize__"))?.extract()
}

/// Whether a word at `offset` lies inside objects of `size` bytes, past
/// their Python header, at a word-aligned offset.
pub(crate) fn word_inside(offset: usize, size: usize) -> bool {
    offset >= HEADER && offset.is_multiple_of(WORD) && offset + WORD <= size
}

/// The word at `offset` inside `obj`.
///
/// # Safety
///
/// `obj`'s type holds a pointer-sized field at `offset`, which
/// `word_inside` passes for its objects.
pub(crate) unsafe fn word(obj: &Bound<'_, PyAny>, offset: usize) -> *mut c_void {
    // SAFETY: this function's condition.
    unsafe { obj.as_ptr().byte_add(offset).cast::<*mut c_void>().read() }
}

/// The address of field `name` in `fields`: `ValueError` where it is
/// absent, `TypeError` where it is no int, and `OverflowError` where it
/// lies outside `usize`.
pub(crate) fn address(fields: &Bound<'_, PyDict>, name: &str) -> PyResult<usize> {
    fields
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("the table has no field {name}")))?
        .extract()
}

/// The function at `address`, None for 0.
///
/// # Safety
///
/// `address` is 0 or the address of a function of the type `F`, a
/// function pointer.
pub(crate) unsafe fn function<F: Copy>(address: usize) -> Option<F> {
    debug_assert_eq!(size_of::<F>(), size_of::<usize>(), "a function pointer");
    // SAFETY: `address` is a function of type F, this function's condition,
    // and a function pointer is an address.
    (address != 0).then(|| unsafe { std::mem::transmute_copy::<usize, F>(&address) })
}

/// The table `$ty` of the dict `fields`, each of its fields an offset or the
/// address of a function; `ValueError` for a field missing or one the table
/// does not hold.
macro_rules! table {
    ($fields:expr, $ty:ident { offsets: [$($offset:ident),*], functions: [$($f:ident),*] }) => {{
        let fields: &::pyo3::Bound<'_, ::pyo3::types::PyDict> = $fields;
        let names = [$(stringify!($offset),)* $(stringify!($f),)*];
        for key in ::pyo3::types::PyDictMethods::keys(fields) {
            let key: String = ::pyo3::types::PyAnyMethods::extract(&key)?;
            if !names.contains(&key.as_str()) {
                return Err(::pyo3::exceptions::PyValueError::new_err(format!(
                    "the table holds no field {key}"
                )));
            }
        }
        $ty {
            $($offset: $crate::probe::address(fields, stringify!($offset))?,)*
            // SAFETY: the layout module hands the addresses of the functions
            // of these names, whose types the fields hold.
            $($f: unsafe { $crate::probe::function($crate::probe::address(fields, stringify!($f))?) },)*
        }
    }};
}
pub(crate) use table;

/// The seed of a probe's call, whose basis is the same under every seed.
const PROBE_SEED: u64 = 1;

/// The parameters of a probe's call in `order`: one thread, `PROBE_SEED`.
pub(crate) fn probe_params(order: MonomialOrder) -> Params {
    Params::new(order, Threads::Count(NonZeroUsize::MIN), PROBE_SEED)
}

/// The items of `polys`, a list or another iterable.
pub(crate) fn items<'py>(polys: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    match polys.cast::<PyList>() {
        Ok(list) => Ok(list.iter().collect()),
        Err(_) => polys.try_iter()?.collect(),
    }
}
