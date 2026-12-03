"""test_sympy -- grobx.groebner on SymPy's polynomials against sympy.groebner on the same.

Runs with SymPy and grobx installed, as the Makefile's `make test` runs it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import grobx
from sympy import QQ, Eq, I, Poly, Rational, S, groebner, sin, sqrt, symbols

if TYPE_CHECKING:
    from collections.abc import Callable

x, y, z, a = symbols("x y z a")
XYZ = (x, y, z)

# 0 for Q; 2^64 - 59 is the largest prime below 2^64.
FIELDS = (0, 2, 7, 65521, 2**64 - 59)
# grobx's name and SymPy's.
ORDERS = ((None, "grevlex"), ("grevlex", "grevlex"), ("lex", "lex"), ("grlex", "grlex"), ("deglex", "grlex"))
SYSTEMS = (
    [x**2 + y, x * y - 1],
    [x + y + z, x * y + y * z + z * x, x * y * z - 1],
    # Denominators, and coefficients past 64 bits.
    [3 * x**2 - y / 13 + 2**80, x * y - Rational(5, 11) * z, z**2 + x - 3**50],
    # Not zero-dimensional.
    [x * y - z**2, x * z - y**2],
    [x, x + 1],
    [S(0), x - y],
    [S(0)],
)


def over(f: object, p: int) -> Poly:
    """`f` over Q or GF(p), a rational reduced here, which SymPy's GF(p) does not take."""
    exact = Poly(f, *XYZ, domain=QQ)
    if not p:
        return exact
    residues = {m: int(c.p) * pow(int(c.q), -1, p) % p for m, c in exact.as_dict().items()}
    return Poly.from_dict(residues, *XYZ, modulus=p)


def test_groebner_on_sympy() -> None:
    failures: list[str] = []

    def check(case: str, ok: bool) -> None:
        if not ok:
            failures.append(case)

    for p in FIELDS:
        field = {"modulus": p} if p else {"domain": QQ}
        for system in SYSTEMS:
            exact = [over(f, p) for f in system]
            for order, theirs in ORDERS:
                case = f"p={p} order={order} {system}"
                # SymPy lists the elements in decreasing order. It refuses a system of zeros, whose basis is [].
                generated = any(not f.is_zero for f in exact)
                reduced = [f.as_expr() for f in exact]
                want = list(reversed(groebner(reduced, *XYZ, order=theirs, **field).polys)) if generated else []
                from_exprs = grobx.groebner(system, gens=XYZ, modulus=p or None, order=order, cofactors=True, checker=0)
                check(f"{case}: Exprs give {from_exprs.basis}, not {want}", from_exprs.basis == want)
                from_polys = grobx.groebner(exact, order=order)
                check(f"{case}: Polys give {from_polys.basis}, not {want}", from_polys.basis == want)
                cofactors = from_exprs.cofactors
                if cofactors is None or len(cofactors) != len(want):
                    failures.append(f"{case}: the cofactors are {cofactors}")
                    continue
                for g, row in zip(from_exprs.basis, cofactors, strict=True):
                    total = Poly(0, *XYZ, **field)
                    for c, f in zip(row, exact, strict=True):
                        total += c * f
                    # Not `total == g`: SymPy 1.14 leaves a leading zero in a sum of products over GF(2), which
                    # prints as `g` and compares unequal.
                    check(f"{case}: the cofactors {row} give {total}, not {g}", total.as_dict() == g.as_dict())

    # Polys over ZZ and QQ are both over Q, and a modulus that is the Polys' is taken.
    mixed = grobx.groebner([Poly(2 * x - y, x, y), Poly(y / 2 - 1, x, y)], gens=[x, y])
    check(f"ZZ and QQ: {mixed.basis}", mixed.basis == [Poly(y - 2, x, y, domain=QQ), Poly(x - 1, x, y, domain=QQ)])
    over_7 = [Poly(x**2 + y, x, y, modulus=7), Poly(x * y - 1, x, y, modulus=7)]
    check("the Polys' modulus", grobx.groebner(over_7, modulus=7).basis == grobx.groebner(over_7).basis)
    # The order of gens is the variables', and a generator may be any SymPy takes.
    for gens in ((y, x), (sin(a), y)):
        system = [gens[0] ** 2 + gens[1], gens[0] * gens[1] - 1]
        want = list(reversed(groebner(system, *gens, order="lex", domain=QQ).polys))
        got = grobx.groebner(iter(system), gens=gens, order="lex").basis
        check(f"gens {gens}: {got}, not {want}", got == want)
    two = [x**2 + y, x * y - 1]
    block = grobx.groebner(two, gens=(x, y), order="block:1").basis
    check(f"block:1 on two variables is lex: {block}", block == grobx.groebner(two, gens=(x, y), order="lex").basis)
    reported = grobx.groebner(two, gens=(x, y), seed=3, report=True)
    check(f"seed and report: {reported.seed}", reported.seed == 3 and isinstance(reported.report, str))

    def raises(kind: type[Exception], call: Callable[[], object], *words: str) -> None:
        try:
            got = call()
        except Exception as e:  # noqa: BLE001 -- every exception is a case's outcome, which is checked
            check(f"{words}: {type(e).__name__}: {e}", type(e) is kind and all(w in str(e) for w in words))
        else:
            failures.append(f"{words}: returned {got}")

    invalid = grobx.Invalid
    px = Poly(x, x, y)
    raises(invalid, lambda: grobx.groebner([x]), "gens")
    raises(invalid, lambda: grobx.groebner([px], gens=(y, x)), "gens")
    raises(invalid, lambda: grobx.groebner([px], modulus=7), "modulus")
    raises(invalid, lambda: grobx.groebner(over_7, modulus=11), "modulus")
    for modulus in (0, 1, -7):
        raises(invalid, lambda m=modulus: grobx.groebner([x], gens=(x,), modulus=m), "modulus")
    for modulus in (6, 2**89 - 1):
        raises(invalid, lambda m=modulus: grobx.groebner([x], gens=(x,), modulus=m), "Characteristic")
        raises(invalid, lambda m=modulus: grobx.groebner([Poly(x, x, modulus=m)]), "Characteristic")
    for modulus in (True, 7.0, "7"):
        # A wrong type is this case.
        raises(TypeError, lambda m=modulus: grobx.groebner([x], gens=(x,), modulus=m))  # pyright: ignore[reportArgumentType]
    for order in ("ilex", "igrlex", "degrevlex"):
        raises(invalid, lambda o=order: grobx.groebner([x], gens=(x,), order=o), "Order", order)
    for gens in ("x", ("x",), x):
        # A wrong type is this case.
        raises(TypeError, lambda g=gens: grobx.groebner([x], gens=g), "gens")  # pyright: ignore[reportArgumentType]
    for gens in ((), (x, x)):
        raises(invalid, lambda g=gens: grobx.groebner([x], gens=g), "gens")
    # Coefficients outside Q and GF(p), and what is no polynomial in gens, each in the second generator.
    for bad in (a * x, 0.5 * x, sqrt(2) * x, I * x, 1 / a, sin(x), 1 / x):
        raises(invalid, lambda f=bad: grobx.groebner([x, f], gens=(x, y)), "generator 1: ", str(bad))
    for bad_poly in (Poly(0.5 * x, x, y), Poly(a * x, x, y)):
        raises(invalid, lambda f=bad_poly: grobx.groebner([px, f]), "generator 1: ", "QQ and GF(p)")
        raises(invalid, lambda f=bad_poly: grobx.groebner([f]), "generator 0: ", "QQ and GF(p)")
    raises(invalid, lambda: grobx.groebner([x, x / 7], gens=(x,), modulus=7), "NoInverse", "generator 1: x/7")
    raises(TypeError, lambda: grobx.groebner([px, x]), "one kind", "generator 1: x")
    raises(TypeError, lambda: grobx.groebner([x, px], gens=(x, y)), "one kind", "generator 1: ")
    # A wrong type is the case of each line marked reportArgumentType here and below.
    raises(TypeError, lambda: grobx.groebner([x, 1], gens=(x,)), "one kind", "generator 1: 1")  # pyright: ignore[reportArgumentType]
    raises(TypeError, lambda: grobx.groebner([Eq(x, 1)], gens=(x,)), "one kind", "generator 0: ")  # pyright: ignore[reportArgumentType]
    for other in (Poly(x, y, x), Poly(x, x), Poly(x, x, y, modulus=7)):
        raises(TypeError, lambda f=other: grobx.groebner([px, f]), "differ", "generator 1: ")
    raises(TypeError, lambda: grobx.groebner(x, gens=(x,)), "not Symbol")
    raises(TypeError, lambda: grobx.groebner([], gens=(x,)), "at least one polynomial")
    raises(invalid, lambda: grobx.groebner("x\n7\nx\n", gens=(x,)), "SymPy")  # pyright: ignore[reportArgumentType]
    raises(invalid, lambda: grobx.groebner("x\n7\nx\n", modulus=7), "SymPy")  # pyright: ignore[reportArgumentType]

    cancel = grobx.Cancel()
    cancel.set()
    raises(grobx.Stopped, lambda: grobx.groebner(two, gens=(x, y), cancel=cancel), "cancel")

    assert not failures, "\n".join(failures)
