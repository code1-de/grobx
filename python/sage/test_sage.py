"""test_sage -- grobx.groebner_sage against grobx.groebner on the instance text.

Runs under Sage's Python with grobx installed, as `make test` in grobx/sage/ runs it.
"""

from __future__ import annotations

import ctypes
import re
from fractions import Fraction
from itertools import product
from typing import TYPE_CHECKING

import grobx
from grobx_probe import word
from sage.all import (
    GF,
    QQ,
    ZZ,
    BooleanPolynomialRing,
    PolynomialRing,
    TermOrder,
    Zmod,
    matrix,
    next_prime,
    previous_prime,
)
from sage.rings.ideal import Cyclic, Katsura
from sage.rings.polynomial.multi_polynomial_element import MPolynomial_polydict
from sage.rings.polynomial.polydict import ETuple, PolyDict

import layout

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sage.rings.polynomial.multi_polynomial import MPolynomial

# The keywords of PolynomialRing for a ring Singular holds and for one it does not.
SINGULAR: dict[str, str] = {}
GENERIC = {"implementation": "generic"}
# The largest exponent an ETuple takes.
HIGHEST_GENERIC = 2**31 - 1
# Sage has Singular hold the coefficients of a prime below 2^29 as residues and those of a larger one as GMP
# integers; 2^64 - 59 is the largest prime below 2^64.
PRIMES = (2, 7, 65521, previous_prime(2**29), next_prime(2**29), 2**61 - 1, 2**64 - 59)
ORDERS = ("grevlex", "deglex", "lex", "block:2")
# A ring of more variables than one exponent word of Singular's holds.
MANY = 100
# Exponents at and past 2^8, and one whose terms reach a degree of 2^16 - 1, the largest Sage's Singular rings take.
HIGH = (255, 256, 2**16 - 2)
# Coefficients over QQ in each form Singular holds one in: an integer in [-2^28, 2^28) in the word itself, at its
# bounds, a larger one of one limb and of several, and fractions of small and of large numerators and denominators.
QQ_COEFFICIENTS = (
    (3, 1),
    (-3, 1),
    (2**28 - 1, 1),
    (-(2**28), 1),
    (2**28, 1),
    (-(2**28) - 1, 1),
    (2**64, 1),
    (-(2**127) - 3, 1),
    (1, 3),
    (-5, 7),
    (2**70 + 1, 3**50),
    (-1, 2**64 + 13),
)
# Coefficients at the bounds of a signed and of an unsigned 64-bit word and of two words, where the read of a
# dict's rationals changes its way or its count of limbs.
WORD_BOUNDS = tuple(
    (sign * (2**bits + step), den)
    for bits in (63, 64, 128)
    for step in (-1, 0, 1)
    for sign in (1, -1)
    for den in (1, 2**bits + 3)
)


# Term orders of a ring of four variables, in which Singular lays out a term's exponent words in other ways, and
# which groebner_sage reads and does not follow.
RING_ORDERS = (
    "lex",
    "deglex",
    "degneglex",
    "neglex",
    "negdegrevlex",
    "negdeglex",
    "degrevlex(2),lex(2)",
    TermOrder("wdegrevlex", (1, 2, 3, 4)),
    TermOrder("wdeglex", (4, 3, 2, 1)),
    TermOrder("negwdegrevlex", (1, 2, 3, 4)),
    TermOrder(matrix([[1, 1, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])),
)
# snumber.s of a reduced fraction and of one that is not (longrat.h).
REDUCED, NOT_REDUCED = 1, 0


def text_of(polys: Sequence[MPolynomial]) -> str:
    """The instance text of `polys` on the names x0, x1, …"""
    ring = polys[0].parent()
    over_q = ring.characteristic() == 0
    gens: list[str] = []
    for f in polys:
        terms: list[str] = []
        for exponents, c in f.monomial_coefficients().items():
            sign = "-" if over_q and c < 0 else "+"
            number = str(abs(c)) if over_q else str(c)
            terms.append(sign + "*".join([number, *(f"x{i}^{e}" for i, e in enumerate(exponents) if e)]))
        gens.append("".join(terms) or "0")
    names = ",".join(f"x{i}" for i in range(ring.ngens()))
    return f"{names}\n{ring.characteristic()}\n" + ",\n".join(gens) + "\n"


def basis_of(text: str, polys: Sequence[MPolynomial]) -> list[dict[tuple[int, ...], int]]:
    """The basis text `text` over GF(p) or QQ of the ideal of `polys` in the form groebner_sage gives a basis.
    Sage's own parser overflows on the highest exponents here."""
    n = polys[0].parent().ngens()
    body = text.removeprefix("[").removesuffix("]:\n")
    basis: list[dict[tuple[int, ...], int]] = []
    for element in body.split(",\n") if body else []:
        terms: dict[tuple[int, ...], int] = {}
        for term in re.findall(r"[+-]?[^+-]+", element):
            sign = -1 if term.startswith("-") else 1
            coefficient, exponents = 1, [0] * n
            for factor in term.lstrip("+-").split("*"):
                if factor.startswith("x"):
                    variable, _, power = factor[1:].partition("^")
                    exponents[int(variable)] = int(power or 1)
                else:
                    coefficient = int(factor)
            terms[tuple(exponents)] = sign * coefficient
        basis.append(terms)
    return basis


def mismatch(polys: Sequence[MPolynomial], order: str) -> str | None:
    """Where groebner_sage(polys) is not grobx.groebner's basis of their instance text."""
    got = grobx.groebner_sage(polys, order=order, threads=1, seed=1)
    want = basis_of(grobx.groebner(text_of(polys), order=order, threads=1, seed=1).basis, polys)
    if got.basis != want:
        return f"{list(polys)} in {order}: {got.basis!r}, not {want!r}"
    return None


def unproven(polys: Sequence[MPolynomial], order: str) -> str | None:
    """Where the cofactors of groebner_sage(polys), summed with the polynomials in Sage's arithmetic, are not its
    basis, or the switch changes the basis."""
    ring = polys[0].parent()
    got = grobx.groebner_sage(polys, order=order, cofactors=True, threads=1, seed=1)
    plain = grobx.groebner_sage(polys, order=order, threads=1, seed=1)
    if got.basis != plain.basis or plain.cofactors is not None:
        return f"{list(polys)} in {order}: the basis {got.basis!r}, without cofactors {plain.basis!r}"
    rows = got.cofactors
    if rows is None or len(rows) != len(got.basis) or any(len(row) != len(polys) for row in rows):
        return f"{list(polys)} in {order}: the cofactors {rows!r}"
    kind = Fraction if ring.characteristic() == 0 else int
    if any(type(c) is not kind for row in rows for entry in row for c in entry.values()):
        return f"{list(polys)} in {order}: a cofactor's coefficient is no {kind.__name__}: {rows!r}"
    for row, element in zip(rows, got.basis, strict=True):
        total = sum((ring(entry) * f for entry, f in zip(row, polys, strict=True)), ring(0))
        if total != ring(element):
            return f"{list(polys)} in {order}: the cofactors {row!r} give {total}, not {element!r}"
    return None


def not_reduced() -> str | None:
    """Where groebner_sage reads a fraction that Singular marks as not reduced otherwise than as the reduced one.
    No operation of Sage's tried returns such a fraction, so the mark of a reduced one is written over."""
    found = next(iter(layout.layouts().values()))
    if not isinstance(found, layout.Layout):
        return f"the layout: {found}"
    a, b = PolynomialRing(QQ, "a,b").gens()
    polys = [a**2 - QQ(5) / 7 * b, a * b - QQ(1) / 3]
    want = grobx.groebner_sage(polys, threads=1, seed=1).basis
    marks: list[ctypes.c_int] = []
    for f in polys:
        term = word(id(f) + found.poly)
        while term:
            held = word(term + layout.TERM_COEF)
            # An odd word is an integer Singular holds in the word itself.
            if not held & 1:
                mark = ctypes.c_int.from_address(held + layout.NUMBER_S)
                if mark.value == REDUCED:
                    mark.value = NOT_REDUCED
                    marks.append(mark)
            term = word(term + layout.TERM_NEXT)
    if len(marks) != len(polys):
        return f"{polys}: {len(marks)} reduced fractions, not {len(polys)}"
    got = grobx.groebner_sage(polys, threads=1, seed=1).basis
    if got != want or any(mark.value != NOT_REDUCED for mark in marks):
        return f"fractions marked as not reduced: {got!r}, not {want!r}, marks {[m.value for m in marks]}"
    return None


def raises(call: Callable[[], object], kind: type[Exception], words: str) -> str | None:
    """Where `call` does not raise `kind` with `words` in its message."""
    try:
        call()
    except kind as e:
        return None if words in str(e) else f"{kind.__name__} without {words!r}: {e}"
    return f"no {kind.__name__} with {words!r}"


def test_groebner_sage() -> None:
    failures: list[str | None] = []
    for field, kind in product((*map(GF, PRIMES), Zmod(7), QQ), (SINGULAR, GENERIC)):
        R = PolynomialRing(field, "a,b,c,d", **kind)
        expected_type = "MPolynomial_polydict" if kind else "MPolynomial_libsingular"
        if (got_type := type(R.gen(0)).__name__) != expected_type:
            failures.append(f"{R} holds {got_type}, not {expected_type}")
        a, b, c, d = R.gens()
        cases = [
            list(Cyclic(R).gens()),
            list(Katsura(R).gens()),
            [a**2 * b - 3 * c, b**3 - a * d + 5, c * d - a + 1],
            [a * b - 1, a],
            [R(0)],
            [R(-1)],
            [a - 1, R(0), b**2 + 1],
        ]
        if field is QQ:
            monomials = [a**i * b**j * c ** (i + j) for i in range(4) for j in range(3)]
            mixed = sum(QQ(n) / den * m for (n, den), m in zip(QQ_COEFFICIENTS, monomials, strict=True))
            cases.append([mixed, a * b - c, c**2 - d])
            # One polynomial, whose basis is its primitive part, which every coefficient misread changes.
            cases.append([a**2 + sum(QQ(n) / den * b**i for i, (n, den) in enumerate(WORD_BOUNDS))])
        for order in ORDERS:
            for polys in cases:
                failures.append(mismatch(polys, order))
                failures.append(unproven(polys, order))
        x = PolynomialRing(field, "x", 1, **kind).gen()
        failures.append(mismatch([x**3 - 1, x**2 - 1], "grevlex"))
        failures.append(unproven([x**3 - 1, x**2 - 1], "grevlex"))
        W = PolynomialRing(field, MANY, "w", **kind)
        w = W.gens()
        failures.append(mismatch([w[i] - w[i + 1] for i in range(MANY - 1)] + [w[-1] ** 2 - 2], "grevlex"))
        for e in HIGH:
            failures.append(mismatch([a**e * b - 1, b**e - c, c * d**e - a], "grevlex"))
        if kind:
            highest = R({(HIGHEST_GENERIC, 0, 0, 0): 1, (0, 1, 0, 0): -1})
            failures.append(mismatch([highest, b - c], "lex"))

    for field, order in product((GF(7), GF(next_prime(2**29)), QQ), RING_ORDERS):
        R = PolynomialRing(field, "a,b,c,d", order=order)
        a, b, c, d = R.gens()
        if (got_type := type(a).__name__) != "MPolynomial_libsingular":
            failures.append(f"{R} holds {got_type}, not MPolynomial_libsingular")
        failures.append(mismatch([a**2 * b - c / 3, b**3 - a * d + 5, c * d - a + 1], "grevlex"))
    failures.append(not_reduced())

    gf7 = PolynomialRing(GF(7), "x,y")
    x, y = gf7.gens()
    got = grobx.groebner_sage((f for f in [x**2 + y, x * y - 1]), report=True)
    if got.basis != [{(0, 2): 1, (1, 0): 1}, {(1, 1): 1, (0, 0): 6}, {(2, 0): 1, (0, 1): 1}] or not got.report:
        failures.append(f"an iterable, with the report: {got.basis!r}, report {bool(got.report)}")
    generic = PolynomialRing(GF(7), "x,y", **GENERIC)
    s, t = generic.gens()
    for bound, (u, v) in product((0, 1e-20), ((x, y), (s, t))):
        checked = grobx.groebner_sage([u**2 + v, u * v - 1], checker=bound)
        if checked.certified is not True:
            failures.append(f"the checker at {bound} in {u.parent()}: certified {checked.certified!r}")
    stopped = grobx.groebner_sage([x**2 + y, x * y - 1], cofactors=True, deadline=0)
    if stopped.stopped != "deadline" or stopped.basis is not None or stopped.cofactors is not None:
        failures.append(f"a deadline of 0: {stopped.stopped!r}, {stopped.basis!r}, {stopped.cofactors!r}")
    gf11 = PolynomialRing(GF(11), "x,y")
    B = BooleanPolynomialRing(2, "x,y")

    def held(key: tuple[int, ...], coefficient: object) -> MPolynomial_polydict:
        """The polynomial of `generic` whose dict holds `coefficient` at `key`, neither of them checked by Sage."""
        return MPolynomial_polydict(generic, PolyDict({ETuple(key): coefficient}, check=False))

    other_ring = PolynomialRing(GF(7), "u,v", **GENERIC).gen(0)
    gf11_generic = PolynomialRing(GF(11), "x,y", **GENERIC).gen(0)
    failures += [
        raises(lambda: grobx.groebner_sage([s, other_ring]), TypeError, "one ring"),
        raises(lambda: grobx.groebner_sage([s, gf11_generic]), TypeError, "one ring"),
        raises(lambda: grobx.groebner_sage([s, x]), TypeError, "one ring"),
        raises(lambda: grobx.groebner_sage([x, s]), TypeError, "one ring"),
        raises(lambda: grobx.groebner_sage([s, 1]), TypeError, "one ring"),
        raises(lambda: grobx.groebner_sage([generic({(-1, 0): 1})]), grobx.Invalid, "negative exponent -1"),
        raises(lambda: grobx.groebner_sage([generic({(1, 0, 0): 1})]), grobx.Invalid, "3 exponents"),
        raises(lambda: grobx.groebner_sage([s, generic({(1,): 1})]), grobx.Invalid, "1 exponents"),
        raises(lambda: grobx.groebner_sage([held((1, 0), int(3))]), grobx.Invalid, "no element of"),
        raises(lambda: grobx.groebner_sage([held((1, 0), GF(11)(3))]), grobx.Invalid, "no element of"),
        raises(lambda: grobx.groebner_sage([held((1, 0), ZZ(3))]), grobx.Invalid, "no element of"),
        raises(lambda: grobx.groebner_sage([]), TypeError, "at least one polynomial"),
        raises(lambda: grobx.groebner_sage([x, gf11.gen(0)]), TypeError, "one ring"),
        raises(lambda: grobx.groebner_sage([x, 1]), TypeError, "one ring"),
        raises(lambda: grobx.groebner_sage([1, x]), TypeError, "not int"),
        raises(lambda: grobx.groebner_sage([B.gen(0)]), TypeError, "MPolynomial_polydict, not"),
        raises(lambda: grobx.groebner_sage([x], order="degneglex"), grobx.Error, "Order"),
        raises(lambda: grobx.groebner_sage([s], order="degneglex"), grobx.Error, "Order"),
        raises(lambda: grobx.groebner_sage([x], threads=1, checker=True), TypeError, "checker"),
    ]
    # An error that a generator causes names its index and the polynomial as Sage writes it, and where str raises, as
    # it does on a dict Sage did not check, what it raised.
    high = generic({(2**30, 2**30): 1})
    negative = generic({(-1, 0): 1})
    failures += [
        raises(lambda: grobx.groebner_sage([s, x]), TypeError, f"which differ in generator 1: {x}"),
        raises(lambda: grobx.groebner_sage([s, t, 1]), TypeError, "which differ in generator 2: 1"),
        raises(lambda: grobx.groebner_sage([1, x]), TypeError, "not int in generator 0: 1"),
        raises(lambda: grobx.groebner_sage([s, high]), grobx.Invalid, f"in generator 1: {high}"),
        raises(lambda: grobx.groebner_sage([s, negative]), grobx.Invalid, "exponent -1 in generator 1: "),
        raises(lambda: grobx.groebner_sage([s, held((1, 0), int(3))]), grobx.Invalid, "generator 1: (str raised "),
    ]
    for field, kind in product((GF(4, "z"), ZZ), (SINGULAR, GENERIC)):
        g = PolynomialRing(field, "x,y", **kind).gen(0)
        failures.append(raises(lambda g=g: grobx.groebner_sage([g]), TypeError, "over QQ or GF(p)"))
    for kind in (SINGULAR, GENERIC):
        g = PolynomialRing(GF(next_prime(2**64)), "x,y", **kind).gen(0)
        failures.append(raises(lambda g=g: grobx.groebner_sage([g]), grobx.Invalid, "Characteristic"))

    found = [f for f in failures if f is not None]
    assert not found, "\n".join(found)
