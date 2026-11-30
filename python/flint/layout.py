"""layout -- where python-flint keeps FLINT's structs, for grobx.groebner on python-flint's polynomials.

grobx's extension module holds this file and runs it at its first flint call, once python-flint is loaded:
`layouts()` finds, for `nmod_mpoly` and `fmpq_mpoly`, the libflint python-flint loaded and the offsets inside
the objects of FLINT's structs and of a polynomial's reference to its context.

python-flint does not say where an object keeps its FLINT struct. Of the offsets inside the object, the one is
taken at which FLINT's functions read a probe context and probe polynomials as python-flint reads them. The
extension then checks a type's layout by a basis it computes and writes through it, against the basis known,
which `Layout` carries. Where a python-flint matches no offset, the type's entry is the reason, and every
call on that type raises it.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import flint
from grobx_probe import Library, offset, word

if TYPE_CHECKING:
    from collections.abc import Sequence

    Poly = flint.nmod_mpoly | flint.fmpq_mpoly

__all__ = ["Layout", "layouts"]

# FLINT's ordering_t.
ORD_LEX = 0
ORD_DEGLEX = 1
ORD_DEGREVLEX = 2

# FLINT's fmpq_mpoly_struct is an fmpq, two words, then the fmpz_mpoly; fmpq_mpoly_ctx_struct is the fmpz_mpoly
# context alone (fmpq_types.h, mpoly_types.h). The probe checks them.
CONTENT_OFFSET = 0
ZPOLY_OFFSET = 16
ZCTX_OFFSET = 0

# The probe context: as many variables, an order, and a prime no other word of an object is likely to hold.
PROBE_VARIABLES = 13
PROBE_PRIME = 1_000_003

# What an error names the library and the package by.
LIBRARY = "python-flint's libflint"
OWNER = f"python-flint {flint.__version__}"

# The fields of the bridge's tables, grobx_flint.h's grobx_nmod_mpoly_fns and grobx_fmpq_mpoly_fns, by the
# FLINT function each takes.
NMOD_FUNCTIONS = {
    "ctx_nvars": "nmod_mpoly_ctx_nvars",
    "ctx_ord": "nmod_mpoly_ctx_ord",
    "ctx_modulus": "nmod_mpoly_ctx_modulus",
    "length": "nmod_mpoly_length",
    "degrees_fit_si": "nmod_mpoly_degrees_fit_si",
    "get_term_exp_ui": "nmod_mpoly_get_term_exp_ui",
    "get_term_coeff_ui": "nmod_mpoly_get_term_coeff_ui",
    "zero": "nmod_mpoly_zero",
    "fit_length": "nmod_mpoly_fit_length",
    "push_term_ui_ui": "nmod_mpoly_push_term_ui_ui",
}
FMPQ_FUNCTIONS = {
    "ctx_nvars": "fmpz_mpoly_ctx_nvars",
    "ctx_ord": "fmpz_mpoly_ctx_ord",
    "length": "fmpz_mpoly_length",
    "degrees_fit_si": "fmpz_mpoly_degrees_fit_si",
    "get_term_exp_ui": "fmpz_mpoly_get_term_exp_ui",
    "term_coeff_ref": "fmpz_mpoly_term_coeff_ref",
    "zero": "fmpq_mpoly_zero",
    "fit_length": "fmpz_mpoly_fit_length",
    "push_term_fmpz_ui": "fmpz_mpoly_push_term_fmpz_ui",
    "fmpz_bits": "fmpz_bits",
    "fmpz_sgn": "fmpz_sgn",
    "fmpz_abs": "fmpz_abs",
    "fmpz_neg": "fmpz_neg",
    "fmpz_one": "fmpz_one",
    "fmpz_clear": "fmpz_clear",
    "fmpz_get_ui_array": "fmpz_get_ui_array",
    "fmpz_set_ui_array": "fmpz_set_ui_array",
    "fmpq_set_fmpz_frac": "fmpq_set_fmpz_frac",
}

SLONG = ctypes.c_int64
ULONG = ctypes.c_uint64
ADDRESS = ctypes.c_void_p


@dataclass(frozen=True)
class Layout:
    """Where a polynomial type and its context type keep their FLINT structs, the bridge's table, and the probe
    the extension checks them by: the basis of `generators` is `expected`."""

    # The bridge's table: "nmod_mpoly" or "fmpq_mpoly".
    kind: str
    poly: int
    ctx: int
    # The offset inside a polynomial of its reference to its context object.
    context: int
    table: dict[str, int]
    generators: list[Poly]
    expected: list[Poly]


def library() -> Library:
    """The libflint python-flint loaded. On Linux and macOS a handle of python-flint's extension module finds the
    symbols of the libraries it links. On Windows it does not, and the one flint DLL beside python-flint, as its
    wheel or conda installs it, is opened: a DLL loaded already opens as itself."""
    import flint.types.nmod_mpoly as extension  # noqa: PLC0415 -- the module whose file holds the extension

    if sys.platform != "win32":
        return Library(ctypes.CDLL(extension.__file__), LIBRARY)
    root = Path(flint.__file__).parent.parent
    found = sorted(
        {*root.glob("python_flint.libs/flint*.dll"), *Path(sys.prefix).glob("Library/bin/flint*.dll")},
    )
    if len(found) != 1:
        raise RuntimeError(f"grobx: {len(found)} flint DLLs beside python-flint, not one: {found}")
    return Library(ctypes.CDLL(str(found[0])), LIBRARY)


def context_offset(polys: Sequence[Poly]) -> int:
    """The offset inside the polynomials, all of one context, of their reference to that context object."""
    ctx = polys[0].context()
    at = offset(polys[0], lambda a: word(a) == id(ctx), OWNER)
    if any(word(id(p) + at) != id(ctx) for p in polys):
        raise RuntimeError(f"grobx: python-flint's {type(polys[0]).__name__} holds its context at two offsets")
    return at


def probe_names() -> tuple[str, ...]:
    return tuple(f"v{i}" for i in range(PROBE_VARIABLES))


def probe_terms(ctx: flint.nmod_mpoly_ctx | flint.fmpq_mpoly_ctx, terms: int) -> dict[tuple[int, ...], int]:
    """A polynomial's terms in the probe context: `terms` of them, distinct monomials, primitive integers, the
    leading one positive."""
    n = ctx.nvars()
    return {tuple((k * (i + 3)) % 5 + (i == k % n) for i in range(n)): 2 * k + 1 for k in range(terms)}


def nmod_layout(lib: Library) -> Layout:
    """`nmod_mpoly`'s layout, probed; its check the basis of v0*v1 - 1, v0 - 2."""
    nvars = lib.function("nmod_mpoly_ctx_nvars", SLONG, ADDRESS)
    ordering = lib.function("nmod_mpoly_ctx_ord", ctypes.c_int, ADDRESS)
    modulus = lib.function("nmod_mpoly_ctx_modulus", ULONG, ADDRESS)
    length = lib.function("nmod_mpoly_length", SLONG, ADDRESS, ADDRESS)
    coeff = lib.function("nmod_mpoly_get_term_coeff_ui", ULONG, ADDRESS, SLONG, ADDRESS)
    exp = lib.function("nmod_mpoly_get_term_exp_ui", None, ADDRESS, ADDRESS, SLONG, ADDRESS)
    ctx = flint.nmod_mpoly_ctx.get(names=probe_names(), ordering="deglex", modulus=PROBE_PRIME)
    at_ctx = offset(
        ctx,
        lambda a: nvars(a) == PROBE_VARIABLES and ordering(a) == ORD_DEGLEX and modulus(a) == PROBE_PRIME,
        OWNER,
    )
    c = id(ctx) + at_ctx
    polys = [ctx.from_dict(probe_terms(ctx, terms)) for terms in (7, 11)]

    def holds(poly: flint.nmod_mpoly, a: int) -> bool:
        if length(a, c) != len(poly):
            return False
        e = (ULONG * PROBE_VARIABLES)()
        for i, (monomial, coefficient) in enumerate(zip(poly.monoms(), poly.coeffs(), strict=True)):
            exp(e, a, i, c)
            if coeff(a, i, c) != int(coefficient) or tuple(e) != monomial:
                return False
        return True

    at_poly = offset(polys[0], lambda a: holds(polys[0], a), OWNER)
    if not holds(polys[1], id(polys[1]) + at_poly):
        raise RuntimeError("grobx: python-flint's nmod_mpoly holds a second probe elsewhere than the first")
    v0, v1 = ctx.gens()[:2]
    half = pow(2, -1, PROBE_PRIME)
    return Layout(
        kind="nmod_mpoly",
        poly=at_poly,
        ctx=at_ctx,
        context=context_offset(polys),
        table=lib.table(NMOD_FUNCTIONS),
        generators=[v0 * v1 - 1, v0 - 2],
        expected=[v1 - half, v0 - 2],
    )


def fmpq_layout(lib: Library) -> Layout:
    """`fmpq_mpoly`'s layout, probed; its check the basis of 2*v0 - 1, v0*v1 - 3, whose content 1/2 checks the
    content's offset."""
    nvars = lib.function("fmpz_mpoly_ctx_nvars", SLONG, ADDRESS)
    ordering = lib.function("fmpz_mpoly_ctx_ord", ctypes.c_int, ADDRESS)
    length = lib.function("fmpz_mpoly_length", SLONG, ADDRESS, ADDRESS)
    coeff_ref = lib.function("fmpz_mpoly_term_coeff_ref", ADDRESS, ADDRESS, SLONG, ADDRESS)
    get_si = lib.function("fmpz_get_si", SLONG, ADDRESS)
    exp = lib.function("fmpz_mpoly_get_term_exp_ui", None, ADDRESS, ADDRESS, SLONG, ADDRESS)
    ctx = flint.fmpq_mpoly_ctx.get(names=probe_names(), ordering="deglex")
    at_ctx = offset(
        ctx,
        lambda a: nvars(a + ZCTX_OFFSET) == PROBE_VARIABLES and ordering(a + ZCTX_OFFSET) == ORD_DEGLEX,
        OWNER,
    )
    z = id(ctx) + at_ctx + ZCTX_OFFSET
    polys = [ctx.from_dict(probe_terms(ctx, terms)) for terms in (7, 11)]

    def holds(poly: flint.fmpq_mpoly, a: int) -> bool:
        a += ZPOLY_OFFSET
        if length(a, z) != len(poly):
            return False
        e = (ULONG * PROBE_VARIABLES)()
        for i, (monomial, coefficient) in enumerate(zip(poly.monoms(), poly.coeffs(), strict=True)):
            exp(e, a, i, z)
            if get_si(coeff_ref(a, i, z)) != int(coefficient) or tuple(e) != monomial:
                return False
        return True

    at_poly = offset(polys[0], lambda a: holds(polys[0], a), OWNER)
    if not holds(polys[1], id(polys[1]) + at_poly):
        raise RuntimeError("grobx: python-flint's fmpq_mpoly holds a second probe elsewhere than the first")
    fields = lib.table(FMPQ_FUNCTIONS)
    fields |= {"content_offset": CONTENT_OFFSET, "zpoly_offset": ZPOLY_OFFSET, "zctx_offset": ZCTX_OFFSET}
    v0, v1 = ctx.gens()[:2]
    half = flint.fmpq(1, 2)
    return Layout(
        kind="fmpq_mpoly",
        poly=at_poly,
        ctx=at_ctx,
        context=context_offset(polys),
        table=fields,
        generators=[2 * v0 - 1, v0 * v1 - 3],
        expected=[v1 - 6, v0 - half],
    )


def layouts() -> dict[type, Layout | str]:
    """Each type's layout, or why it has none."""
    try:
        lib = library()
    except (OSError, RuntimeError) as e:
        failed = f"grobx: python-flint's libflint does not open: {e}"
        return {flint.nmod_mpoly: failed, flint.fmpq_mpoly: failed}
    out: dict[type, Layout | str] = {}
    for kind, probe in ((flint.nmod_mpoly, nmod_layout), (flint.fmpq_mpoly, fmpq_layout)):
        try:
            out[kind] = probe(lib)
        except RuntimeError as e:
            out[kind] = str(e)
    return out
