"""test_flint -- grobx.groebner on python-flint's polynomials against grobx.groebner on their instance text.

Runs with python-flint and grobx installed, as the Makefile's `make test` runs it.
"""

from __future__ import annotations

import ctypes
import re
from fractions import Fraction
from functools import cache
from typing import TYPE_CHECKING, cast

import flint
import grobx
import grobx_probe

import layout

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    Poly = flint.nmod_mpoly | flint.fmpq_mpoly
    Terms = dict[tuple[int, ...], Fraction]

# 2^64 - 59 is the largest prime below 2^64, 2^61 - 1 one past 2^31.
PRIMES = (2, 65521, 2**61 - 1, 2**64 - 59)
ORDERINGS = {"degrevlex": "grevlex", "deglex": "deglex", "lex": "lex"}

TERM = re.compile(r"([+-]?)([^+-]+)")


def text_of(polys: Sequence[Poly], p: int) -> str:
    """The instance text of `polys` over `p`, 0 for Q, on the names v0, v1, ..."""
    n = polys[0].context().nvars()
    gens: list[str] = []
    for poly in polys:
        terms = [
            "+" + "*".join([str(coefficient), *(f"v{i}^{e}" for i, e in enumerate(monomial) if e)])
            for monomial, coefficient in zip(poly.monoms(), poly.coeffs(), strict=True)
        ]
        gens.append("".join(terms).replace("+-", "-") or "0")
    return "\n".join([",".join(f"v{i}" for i in range(n)), str(p), ",\n".join(gens)]) + "\n"


def parsed(text: str, n: int) -> list[Terms]:
    """The basis text's elements on `n` variables, each made monic."""
    out: list[Terms] = []
    body = text.strip().removeprefix("[").removesuffix("]:")
    for element in body.split(",\n") if body else []:
        terms: Terms = {}
        if element != "0":
            for sign, factors in TERM.findall(element):
                coefficient = Fraction(-1 if sign == "-" else 1)
                exponents = [0] * n
                for factor in factors.split("*"):
                    if factor.startswith("v"):
                        name, _, e = factor.partition("^")
                        exponents[int(name[1:])] += int(e or 1)
                    else:
                        coefficient *= Fraction(factor)
                terms[tuple(exponents)] = coefficient
            lead = next(iter(terms.values()))
            terms = {e: c / lead for e, c in terms.items()}
        out.append(terms)
    return out


def as_terms(basis: Sequence[Poly]) -> list[Terms]:
    return [{tuple(m): Fraction(str(c)) for m, c in zip(poly.monoms(), poly.coeffs(), strict=True)} for poly in basis]


def residues(elements: list[Terms], p: int) -> list[dict[tuple[int, ...], int]]:
    return [{e: c.numerator * pow(c.denominator, -1, p) % p for e, c in d.items()} for d in elements]


@cache
def layouts() -> dict[type, layout.Layout | str]:
    """The layouts the extension embeds and detects, detected once more."""
    return layout.layouts()


def canonical(polys: Sequence[Poly]) -> bool:
    """Whether FLINT holds each polynomial in canonical form: its terms sorted in its context's order, none 0."""
    if not polys:
        return True
    found = layouts()[type(polys[0])]
    assert isinstance(found, layout.Layout)
    name = "nmod_mpoly_is_canonical" if isinstance(polys[0], flint.nmod_mpoly) else "fmpq_mpoly_is_canonical"
    is_canonical = layout.library().function(name, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    return all(is_canonical(id(p) + found.poly, id(p.context()) + found.ctx) for p in polys)


def mismatch[P: (flint.nmod_mpoly, flint.fmpq_mpoly)](polys: Sequence[P], p: int) -> str | None:
    """Where groebner(polys) is not the monic basis of their instance text, canonical in their context."""
    ctx = polys[0].context()
    order = ORDERINGS[ctx.ordering().value]
    got = grobx.groebner(polys, threads=1, seed=1).basis
    text = grobx.groebner(text_of(polys, p), order=order, threads=1, seed=1).basis
    want = parsed(text, ctx.nvars())
    if any(b.context() is not ctx for b in got) or not canonical(got):
        return f"{polys} in {ctx}: {got} is not canonical in its context"
    same = residues(as_terms(got), p) == residues(want, p) if p else as_terms(got) == want
    return None if same else f"{polys} in {ctx}: {got}, not {want}"


def cyclic[P: (flint.nmod_mpoly, flint.fmpq_mpoly)](gens: Sequence[P], one: P) -> list[P]:
    """The cyclic system of the variables `gens`, `one` their ring's 1."""
    n = len(gens)
    out: list[P] = []
    for k in range(1, n):
        s: P = one - one
        for start in range(n):
            t: P = one
            for j in range(k):
                t = t * gens[(start + j) % n]
            s = s + t
        out.append(s)
    prod: P = one
    for x in gens:
        prod = prod * x
    out.append(prod - one)
    return out


def checked[P: (flint.nmod_mpoly, flint.fmpq_mpoly)](gens: list[P]) -> str | None:
    """Where the checker does not accept the basis of `gens`, or their cofactors do not give it.

    The cofactors are polynomials of the context, a row per element and a column per generator, with
    g_i = Σ_j c_ij·f_j, the checker on and off.
    """
    plain = grobx.groebner(gens, seed=1).basis
    for checker in (0, 1e-9):
        if grobx.groebner(gens, checker=checker, seed=1).basis != plain:
            return f"{gens} under the checker {checker}"
    for checker in (None, 0):
        r = grobx.groebner(gens, cofactors=True, checker=checker, seed=1)
        rows = r.cofactors
        if rows is None or len(rows) != len(r.basis) or any(len(row) != len(gens) for row in rows):
            return f"{gens}: the cofactors {rows}"
        for g, row in zip(r.basis, rows, strict=True):
            total: P = gens[0] - gens[0]
            for c, f in zip(row, gens, strict=True):
                total = total + c * f
            if total != g or any(c.context() is not g.context() for c in row):
                return f"{gens}: {row} gives {total}, not {g}"
    return None


def raises(call: Callable[[], object], kind: type[Exception], words: str) -> str | None:
    """Where `call` does not raise `kind` with `words` in its message."""
    try:
        call()
    except kind as e:
        return None if words in str(e) else f"{kind.__name__} without {words!r}: {e}"
    return f"no {kind.__name__} with {words!r}"


def test_groebner_basis() -> None:
    failures: list[str | None] = []
    for ordering in ORDERINGS:
        for p in PRIMES:
            ctx = flint.nmod_mpoly_ctx.get(names=("a", "b", "c", "d"), ordering=ordering, modulus=p)
            a, b, c, d = ctx.gens()
            one = ctx.from_dict({(0, 0, 0, 0): 1})
            for polys in (
                cyclic(ctx.gens(), one),
                [a**2 * b - 3 * c, b**3 - a * d + 5, c * d - a + 1],
                [a - 1],
                [ctx.from_dict({})],
                [one],
            ):
                failures.append(mismatch(polys, p))
        q = flint.fmpq_mpoly_ctx.get(names=("x", "y", "z"), ordering=ordering)
        x, y, z = q.gens()
        big = flint.fmpq(2**130 + 7, 3**50)
        for polys in (
            cyclic(q.gens(), q.from_dict({(0, 0, 0): 1})),
            [big * x**2 - y + flint.fmpq(1, 7), y**2 * z - x * big, z**3 - flint.fmpq(-5, 3) * x],
            [flint.fmpq(3, 2) * x + flint.fmpq(5, 2)],
            [q.from_dict({})],
            [x * y - flint.fmpq(1, 2**70), x - flint.fmpq(2**65, 3)],
        ):
            failures.append(mismatch(polys, 0))

    for kind in (flint.nmod_mpoly, flint.fmpq_mpoly):
        found = layouts()[kind]
        if not isinstance(found, layout.Layout) or not grobx_probe.HEADER <= found.poly < kind.__basicsize__:
            failures.append(f"the layout of {kind.__name__}: {found}")

    gf7 = flint.nmod_mpoly_ctx.get(names=("x", "y"), ordering="lex", modulus=7)
    gf11 = flint.nmod_mpoly_ctx.get(names=("x", "y"), ordering="lex", modulus=11)
    qq = flint.fmpq_mpoly_ctx.get(names=("x", "y"), ordering="lex")
    zz = flint.fmpz_mpoly_ctx.get(names=("x",), ordering="lex")
    composite = flint.nmod_mpoly_ctx.get(names=("x",), ordering="lex", modulus=15)
    x7 = gf7.gens()[0]
    cancel = grobx.Cancel()
    cancel.set()
    seven = flint.nmod_mpoly_ctx.get(names=tuple(f"v{i}" for i in range(7)), ordering="degrevlex", modulus=65521)
    basis = grobx.groebner
    # The types the call refuses, given as the types it takes.
    integer = cast("list[flint.nmod_mpoly]", [zz.gens()[0]])
    mixed = cast("list[flint.nmod_mpoly]", [x7, qq.gens()[0]])
    seven_cyclic = cyclic(seven.gens(), seven.from_dict({(0,) * 7: 1}))
    failures += [
        raises(lambda: basis(list[flint.nmod_mpoly]()), TypeError, "the zero ideal is [ctx.from_dict({})]"),
        raises(lambda: basis(integer), TypeError, "nmod_mpoly or fmpq_mpoly"),
        raises(lambda: basis([x7, gf11.gens()[0]]), TypeError, "one type and one context"),
        raises(lambda: basis(mixed), TypeError, "one type and one context"),
        raises(lambda: basis([composite.gens()[0]]), grobx.Invalid, "Characteristic"),
        raises(lambda: basis([x7 ** (2**64) - 1]), grobx.Invalid, "Overflow"),
        raises(lambda: basis([x7 ** (2**40) - 1]), grobx.Invalid, "Overflow"),
        raises(lambda: basis([x7], order="grevlex"), grobx.Invalid, "orders by lex"),
        raises(lambda: basis([x7], order="block:1"), grobx.Invalid, "orders by lex"),
        raises(lambda: basis([x7], order="no order"), grobx.Invalid, "Order"),
    ]
    # An error that a generator causes names its index and the polynomial as python-flint writes it.
    foreign = gf11.gens()[0]
    # Past the engine's widest degree, and past what the bridge reads.
    high = [x7 ** (2**40) - 1, x7 ** (2**64) - 1]
    failures += [
        raises(lambda: basis([x7, foreign]), TypeError, f"which differ in generator 1: {foreign}"),
        raises(lambda: basis(mixed), TypeError, f"which differ in generator 1: {qq.gens()[0]}"),
        raises(lambda: basis(integer), TypeError, f"not fmpz_mpoly in generator 0: {zz.gens()[0]}"),
        *(raises(lambda f=f: basis([x7, f]), grobx.Invalid, f"in generator 1: {f}") for f in high),
    ]
    if basis([x7], order="lex").basis != basis([x7]).basis:
        failures.append("an order that is the context's computes as the context's")
    # The checker rules on python-flint's polynomials as on their text, and accepts their basis.
    qx, qy = qq.gens()
    failures += [checked(gens) for gens in ([x7**2 - 1, x7 + 1], seven_cyclic)]
    failures += [
        checked([qx * qy - flint.fmpq(1, 2), qx - flint.fmpq(3, 2)]),
        checked(cyclic(qq.gens(), qq.from_dict({(0, 0): 1}))),
    ]
    stops: list[tuple[str, Callable[[], object]]] = [
        ("cancel", lambda: basis(seven_cyclic, seed=5, report=True, cancel=cancel)),
        ("deadline", lambda: basis(seven_cyclic, seed=5, report=True, threads=1, deadline=0)),
    ]
    for bound, call in stops:
        try:
            call()
            failures.append(f"no grobx.Stopped at the {bound}")
        except grobx.Stopped as e:
            if (e.stopped, e.seed) != (bound, 5) or e.report is None:
                failures.append(f"the {bound}'s grobx.Stopped: {e.stopped}, {e.seed}, {e.report!r}")

    # A tuple and a generator give the list's basis, and the calls after the first give the first's.
    x, y = gf7.gens()
    gens = [x**2 + y, x * y - 1]
    want = basis(gens, threads=1, seed=1).basis
    for again in (tuple(gens), (g for g in gens), *([gens] * 1000)):
        got = basis(again, threads=1, seed=1).basis
        if got != want:
            failures.append(f"{again}: {got}, not {want}")
            break

    missing = [f for f in failures if f is not None]
    assert not missing, "\n".join(missing)
