"""layout -- where Sage keeps Singular's polynomials, for grobx.groebner_sage.

grobx's extension module holds this file and runs it at its first Sage call, once Sage's libsingular polynomials
are loaded: `layouts()` finds, for `MPolynomial_libsingular`, the libpolys Sage loaded, the offset inside a
polynomial of its Singular polynomial and of its Singular ring, and the offset inside a ring of its Singular ring.

Sage does not say where an object keeps its pointers to Singular's structs. The offsets are found by the words'
values alone, and no word is read through before its offset is found. A polynomial's Singular polynomial is the
one word that is NULL in 0 and differs between polynomials of a ring. Its Singular ring is the one word that the
polynomials of a ring share, those of another ring do not, and the ring holds. Singular's own structs are read at
the offsets its headers give, which the extension checks: on each ring, by `pGetExp_Var`, Singular's own read of
an exponent, on monomials; and at the first call, by a basis it computes through the layout against the basis
known. Where a Sage matches no offset, the type's entry is the reason, and every call on that type raises it.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass

import sage.rings.polynomial.multi_polynomial_libsingular as libsingular
import sage.version
from grobx_probe import HEADER, WORD, Library, offset, word
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ

__all__ = ["Field", "Layout", "layouts"]

Poly = libsingular.MPolynomial_libsingular
# A basis as grobx.groebner_sage returns one: per element, each term's coefficient by its tuple of exponents, a
# residue over GF(p) and an integer over QQ.
Basis = list[dict[tuple[int, ...], int]]

# What an error names the library and the package by.
LIBRARY = "Sage's libpolys"
OWNER = f"Sage {sage.version.version}"

# pGetExp_Var(spolyrec*, int, ip_sring*), C++'s name: the largest exponent of a variable, counted from 1, in a
# polynomial's terms. On a monomial it is the monomial's exponent.
GET_EXP = "_Z11pGetExp_VarP8spolyreciP8ip_sring"

# Singular's spolyrec is the next term, the coefficient, then the exponent words (monomials.h, whose comment fixes
# the first two).
TERM_NEXT = 0
TERM_COEF = WORD
TERM_EXP = 2 * WORD
# Singular's ip_sring holds VarOffset, N, and bitmask at these offsets in Singular 4.4.1 as Sage 10.10 builds it
# (ring.h). A term's exponent of variable v is (exp[VarOffset[v] & 0xffffff] >> (VarOffset[v] >> 24)) & bitmask
# (p_polys.h, p_GetExp).
RING_VAR_OFFSET = 72
RING_N = 140
RING_BITMASK = 216
# GMP's __mpz_struct: the int _mp_alloc, the int _mp_size, then the pointer to the limbs (gmp.h). Over a prime of
# 2^29 or more Sage has Singular hold a coefficient as a pointer to one.
MPZ_SIZE = 4
MPZ_LIMBS = 8
# Singular's snumber, a coefficient over QQ that is no immediate integer: the numerator z, the denominator n, then
# the int s, 3 for an integer whose n is unset (longrat.h, in a Singular built without LDEBUG, whose debug field
# would come before s).
NUMBER_Z = 0
NUMBER_N = 16
NUMBER_S = 32

# The probe rings: a prime below 2^29, whose coefficients Singular holds as residues, and one above, whose
# coefficients it holds as GMP integers.
PROBE_PRIMES = (1_000_003, 2**61 - 1)
PROBE_VARIABLES = 5

# The constants over QQ the extension reads on each ring before its terms, as (numerator, denominator). Sage has
# Singular normalize each (nlInit2gmp), which holds an integer in [-2^28, 2^28) in the word itself, on 64 bits
# too, and a larger one as an snumber of s 3, and a fraction as one of s 1: the list reaches each at its bounds,
# of one limb and of several, and fractions of large numerators and denominators.
RATIONALS = (
    (3, 1),
    (-3, 1),
    (2**28 - 1, 1),
    (-(2**28), 1),
    (2**28, 1),
    (-(2**28) - 1, 1),
    (2**63, 1),
    (2**64, 1),
    (-(2**127) - 3, 1),
    (1, 3),
    (-5, 7),
    (2**70 + 1, 3**50),
    (-1, 2**64 + 13),
)


@dataclass(frozen=True)
class Field:
    """How the extension reads the polynomials of a ring over GF(p) or QQ: the address of its Singular ring, the
    count of its variables, `constants`, each a constant polynomial with its numerator and denominator, on which the
    extension checks how the ring holds its coefficients, and `monomials`, each with its exponents as Sage gives
    them, on which it checks its read of every exponent, against them and against `pGetExp_Var`. Over GF(p) the one
    constant is an odd residue, over QQ they are `RATIONALS`."""

    ring: int
    variables: int
    constants: list[tuple[Poly, int, int]]
    monomials: list[tuple[Poly, list[int]]]


@dataclass(frozen=True)
class Layout:
    """Where Sage's polynomials and rings keep Singular's polynomial and ring, the offsets inside Singular's and
    GMP's structs and the address of `pGetExp_Var`, which `table` holds, and the probes the extension checks them
    by: the basis of each of `generators`, as `groebner_sage` returns one, is that of `expected`."""

    poly: int
    parent_ring: int
    ring: int
    table: dict[str, int]
    generators: list[list[Poly]]
    expected: list[Basis]

    def field(self, poly: Poly) -> Field:
        """How the extension reads the polynomials of `poly`'s ring, a ring over GF(p) or QQ."""
        ring = poly.parent()
        base = ring.base_ring()
        p = int(base.characteristic())
        if p == 0:
            constants = [(ring(n / base(d)), n, d) for n, d in RATIONALS]
        else:
            # An odd residue is no address Singular allocates: its word tells a residue from a pointer to a GMP
            # integer.
            odd = 1 if p == 2 else p - 2
            constants = [(ring(odd), odd, 1)]
        gens = ring.gens()
        n = len(gens)
        monomials = [
            *gens,
            ring.monomial(*(1 + i % 5 for i in range(n))),
            ring.monomial(*(5 - i % 5 for i in range(n))),
        ]
        at = word(id(ring) + self.ring)
        if at is None:
            raise RuntimeError(f"grobx: {OWNER}'s {type(ring).__name__} holds no Singular ring")
        return Field(
            ring=at,
            variables=n,
            constants=constants,
            monomials=[(m, list(m.exponents()[0])) for m in monomials],
        )


def library() -> Library:
    """The libpolys Sage loaded. A handle of Sage's libsingular extension module finds the symbols of the libraries
    it links."""
    if sys.platform == "win32":
        raise RuntimeError("grobx: Sage's libsingular runs on Linux and macOS")
    return Library(ctypes.CDLL(libsingular.__file__), LIBRARY)


def poly_offset(zero: Poly, polys: list[Poly]) -> int:
    """The offset inside the polynomials of their Singular polynomial: NULL in `zero`, and a word of its own in each
    of `polys`, nonzero polynomials of the ring of `zero`."""

    def own(a: int) -> bool:
        at = a - id(zero)
        words = [word(id(p) + at) for p in polys]
        return word(a) is None and None not in words and len(set(words)) == len(words)

    return offset(zero, own, OWNER)


def ring_offsets(f: Poly, g: Poly, h: Poly) -> tuple[int, int]:
    """The offset inside a polynomial of its Singular ring, and inside a ring of that ring: `f` and `g` are
    polynomials of one ring, `h` one of another."""
    ring_f, ring_h = f.parent(), h.parent()
    size = type(ring_f).__basicsize__
    held = {word(id(ring_f) + at) for at in range(HEADER, size - WORD + 1, WORD)}

    def shared(a: int) -> bool:
        at = a - id(f)
        w = word(a)
        return w not in (None, id(ring_f)) and w in held and word(id(g) + at) == w and word(id(h) + at) not in (None, w)

    at_poly = offset(f, shared, OWNER)
    in_f, in_h = word(id(f) + at_poly), word(id(h) + at_poly)
    at_ring = offset(ring_f, lambda a: word(a) == in_f and word(id(ring_h) + a - id(ring_f)) == in_h, OWNER)
    return at_poly, at_ring


def probe(p: int) -> tuple[list[Poly], Basis]:
    """The probe over GF(p): v0*v1 - 1, v0 - 2, and its basis v1 - 1/2, v0 - 2."""
    ring = PolynomialRing(GF(p), [f"v{i}" for i in range(PROBE_VARIABLES)], order="degrevlex")
    v0, v1 = ring.gens()[:2]
    one = (0,) * PROBE_VARIABLES
    x0, x1 = (tuple(int(i == k) for i in range(PROBE_VARIABLES)) for k in (0, 1))
    return [v0 * v1 - 1, v0 - 2], [{x1: 1, one: (p - 1) // 2}, {x0: 1, one: p - 2}]


def probe_q() -> tuple[list[Poly], Basis]:
    """The probe over QQ: v0*v1 - 1, v0 - d/c, and its basis d*v1 - c, c*v0 - d, for c and d past 2^64 and
    coprime."""
    ring = PolynomialRing(QQ, [f"v{i}" for i in range(PROBE_VARIABLES)], order="degrevlex")
    v0, v1 = ring.gens()[:2]
    c, d = 2**70 + 1, 3**41
    one = (0,) * PROBE_VARIABLES
    x0, x1 = (tuple(int(i == k) for i in range(PROBE_VARIABLES)) for k in (0, 1))
    return [v0 * v1 - 1, v0 - QQ(d) / c], [{x1: d, one: -c}, {x0: c, one: -d}]


def sage_layout(lib: Library) -> Layout:
    """The layout of `MPolynomial_libsingular`, probed."""
    probes = [*(probe(p) for p in PROBE_PRIMES), probe_q()]
    (f, g), (h, _) = probes[0][0], probes[1][0]
    zero = f.parent()(0)
    at_poly = poly_offset(zero, [f, g, h])
    at_parent_ring, at_ring = ring_offsets(f, g, h)
    table = {
        "get_exp": lib.address(GET_EXP),
        "term_next": TERM_NEXT,
        "term_coef": TERM_COEF,
        "term_exp": TERM_EXP,
        "ring_var_offset": RING_VAR_OFFSET,
        "ring_n": RING_N,
        "ring_bitmask": RING_BITMASK,
        "mpz_size": MPZ_SIZE,
        "mpz_limbs": MPZ_LIMBS,
        "number_z": NUMBER_Z,
        "number_n": NUMBER_N,
        "number_s": NUMBER_S,
    }
    return Layout(
        poly=at_poly,
        parent_ring=at_parent_ring,
        ring=at_ring,
        table=table,
        generators=[gens for gens, _ in probes],
        expected=[basis for _, basis in probes],
    )


def layouts() -> dict[type, Layout | str]:
    """The type's layout, or why it has none."""
    try:
        return {Poly: sage_layout(library())}
    except (OSError, RuntimeError) as e:
        return {Poly: str(e)}
