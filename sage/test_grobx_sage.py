"""test_grobx_sage -- grobx_sage.groebner_basis against Sage's own groebner_basis, and grobx_sage.groebner.

Runs under Sage's Python with grobx installed (README.md, _Test_).
"""

from __future__ import annotations

import os
import signal
import threading
import time
from itertools import product
from typing import TYPE_CHECKING

import grobx
from sage.all import (
    GF,
    QQ,
    RR,
    ZZ,
    BooleanPolynomialRing,
    NumberField,
    PolynomialRing,
    TermOrder,
    next_prime,
    set_random_seed,
)
from sage.rings.ideal import Cyclic, Katsura

import grobx_sage

if TYPE_CHECKING:
    from pathlib import Path

    from sage.rings.polynomial.multi_polynomial_ideal import MPolynomialIdeal

# 2^64 - 59 is the largest prime below 2^64.
FIELDS = (QQ, GF(65521), GF(2**64 - 59))
# The keywords of PolynomialRing for a ring Singular holds and for one it does not.
IMPLEMENTATIONS: tuple[dict[str, str], ...] = ({}, {"implementation": "generic"})
# Orders of four variables.
ORDERS = (
    "degrevlex",
    "dp",
    "Dp",
    "deglex",
    "lex",
    "lp",
    "degrevlex(2),degrevlex(2)",
    "degrevlex(1),degrevlex(3)",
    "dp(2),dp(2)",
)
# The orders under Singular's names, whose monomials Sage 10.10 compares in no ring Singular does not hold:
# TermOrder has no greater_tuple_dp and the like there.
SINGULAR_NAMES = ("dp", "Dp", "lp", "dp(2),dp(2)")
# Random Boolean systems per order, under a fixed seed so that a failure repeats.
BOOLEAN_SYSTEMS = 10
BOOLEAN_SEED = 1
# grobx takes tens of seconds on cyclic-9 over GF(65521), so a bound or a Ctrl-C stops it before it ends.
HARD = 9
DEADLINE_MS = 200
INTERRUPT_AFTER_S = 0.5
# How long grobx may take to stop after a Ctrl-C.
CANCEL_LIMIT_S = 10.0


def sages_basis(ideal: MPolynomialIdeal) -> list[object]:
    """Sage's own reduced basis of `ideal`. For a ring Singular does not hold it is computed in the one it does on
    the same field, names, and order: Sage 10.10 fails to compute some in the former."""
    ring = ideal.ring()
    if type(ring.gen(0)).__name__ != "MPolynomial_polydict":
        return list(ideal.groebner_basis())
    twin = PolynomialRing(ring.base_ring(), ring.variable_names(), ring.ngens(), order=ring.term_order())
    basis = twin.ideal([twin(f.monomial_coefficients()) for f in ideal.gens()]).groebner_basis()
    return [ring(g.monomial_coefficients()) for g in basis]


def test_groebner_basis() -> None:
    failures: list[str] = []

    def agree(ideal: MPolynomialIdeal, what: str, **options: float | str) -> None:
        try:
            got = grobx_sage.groebner_basis(ideal, **options)
        except Exception as e:
            failures.append(f"{what}: raised {e!r}")
            return
        want = sages_basis(ideal)
        if list(got) != want:
            failures.append(f"{what}: {list(got)} != Sage's {want}")
        if got.ring() is not ideal.ring() or not got.is_immutable():
            failures.append(f"{what}: ring {got.ring()}, immutable {got.is_immutable()}")

    def raises(kind: type[BaseException], ideal: object, what: str, **options: float | str) -> None:
        try:
            grobx_sage.groebner_basis(ideal, **options)
        except Exception as e:
            if type(e) is not kind:
                failures.append(f"{what}: raised {e!r}, not {kind.__name__}")
            return
        failures.append(f"{what}: raised nothing, not {kind.__name__}")

    for field, kind in product(FIELDS, IMPLEMENTATIONS):
        for order in ORDERS:
            if kind and order in SINGULAR_NAMES:
                continue
            R = PolynomialRing(field, "a,b,c,d", order=order, **kind)
            a, b, c, d = R.gens()
            where = f"{field}, {order}, {kind or 'Singular'}"
            agree(Cyclic(R), f"cyclic-4 over {where}")
            agree(Katsura(R), f"katsura-3 over {where}")
            fractions = [
                a**2 - field(1) / 2 * b * c + 3,
                field(2) / 3 * a * b - d,
                c**2 - a + d**2,
                b * d - field(1) / 5,
            ]
            agree(R.ideal(fractions), f"fractions over {where}")
            agree(R.ideal([a * b - 1, a]), f"the unit ideal over {where}")
            agree(R.ideal(R(0)), f"the zero ideal over {where}")
            agree(R.ideal([]), f"no generators over {where}")

    for kind in IMPLEMENTATIONS:
        U = PolynomialRing(QQ, "α,β,γ", **kind)
        α, β, γ = U.gens()
        agree(U.ideal([α**2 - β, β * γ - 1, γ**2 - α]), f"Unicode names, {kind}")
        x = PolynomialRing(GF(7), "x", 1, **kind).gen()
        agree(x.parent().ideal([x**3 - 1, x**2 - 1]), f"one variable, {kind}")
        W = PolynomialRing(GF(65521), 12, "w", **kind)
        w = W.gens()
        agree(W.ideal([w[i] - w[i + 1] for i in range(11)] + [w[11] ** 2 - 2]), f"twelve variables, {kind}")

    K = Katsura(PolynomialRing(QQ, "a,b,c,d"))
    agree(K, "the exact checker", checker=0)
    agree(K, "the checker at an error bound", checker=1e-20)
    agree(K, "a seed and one thread", seed=1, threads=1)

    raises(TypeError, list(K.gens()), "a list")
    t = PolynomialRing(QQ, "t").gen()
    raises(TypeError, t.parent().ideal([t**2]), "a univariate ring")
    for field in (GF(4), ZZ, RR, NumberField(t**2 + 1, "i"), PolynomialRing(QQ, "s").fraction_field()):
        raises(ValueError, PolynomialRing(field, "a,b").ideal([field(1)]), f"over {field}")
    for kind in IMPLEMENTATIONS:
        big = PolynomialRing(GF(next_prime(2**64)), "a,b", **kind)
        raises(grobx.Invalid, big.ideal([1]), f"over GF(p), p above 2^64, {kind}")
    for order in (
        "degneglex",
        "negdegrevlex",
        "degrevlex(2),lex(2)",
        "degrevlex(2),deglex(2)",
        "deglex(2),deglex(2)",
        "lex(2),lex(2)",
        TermOrder("wdegrevlex", (1, 2, 3, 4)),
    ):
        raises(ValueError, PolynomialRing(QQ, "a,b,c,d", order=order).ideal([1]), f"order {order}")
    B = BooleanPolynomialRing(2, "a,b", order="degneglex")
    raises(ValueError, B.ideal([B.gen(0) * B.gen(1)]), "a Boolean ring in degneglex")
    raises(TypeError, K, "a checker given as text", checker="exact")
    raises(grobx.Invalid, K, "an error bound of 1", checker=1)

    set_random_seed(BOOLEAN_SEED)
    for order in ORDERS:
        R2 = PolynomialRing(GF(2), "a,b,c,d", order=order)
        agree(Cyclic(R2), f"cyclic-4 over GF(2), {order}")
        agree(Katsura(R2), f"katsura-3 over GF(2), {order}")
        B = BooleanPolynomialRing(4, "a,b,c,d", order=order)
        for k in range(BOOLEAN_SYSTEMS):
            gens = [B.random_element(degree=2, terms=4) for _ in range(2)]
            agree(B.ideal(gens), f"Boolean system {k} {gens}, {order}")
        a = B.gen(0)
        agree(B.ideal([a + 1, a]), f"the Boolean unit ideal, {order}")
        # Sage's own Boolean groebner_basis raises IndexError on the zero ideal.
        for zero in (B.ideal(B(0)), B.ideal([])):
            if list(got := grobx_sage.groebner_basis(zero)) != [0]:
                failures.append(f"the Boolean zero ideal, {order}: {list(got)}, not [0]")
    B1 = BooleanPolynomialRing(1, "x")
    agree(B1.ideal([B1.gen(0) + 1]), "a Boolean ring in one variable")

    hard = Cyclic(PolynomialRing(GF(65521), HARD, "x"))
    for stopped in (hard, Cyclic(PolynomialRing(QQ, HARD, "x"))):
        what = f"cyclic-{HARD} over {stopped.base_ring()} under a deadline"
        raises(grobx.Stopped, stopped, what, deadline=DEADLINE_MS)
    timer = threading.Timer(INTERRUPT_AFTER_S, os.kill, (os.getpid(), signal.SIGINT))
    start = time.monotonic()
    timer.start()
    try:
        grobx_sage.groebner_basis(hard)
        failures.append(f"cyclic-{HARD} under Ctrl-C: finished")
    except KeyboardInterrupt:
        if (elapsed := time.monotonic() - start) > INTERRUPT_AFTER_S + CANCEL_LIMIT_S:
            failures.append(f"cyclic-{HARD} under Ctrl-C: stopped only after {elapsed:.1f} s")
    finally:
        timer.cancel()

    assert not failures, "\n".join(failures)


def test_groebner(tmp_path: Path) -> None:
    failures: list[str] = []

    def check(ideal: MPolynomialIdeal, what: str, **options: float | str) -> None:
        try:
            got = grobx_sage.groebner(ideal, cofactors=True, **options)
            want = grobx_sage.groebner_basis(ideal)
        except Exception as e:
            failures.append(f"{what}: raised {e!r}")
            return
        ring, gens = ideal.ring(), ideal.gens()
        if list(got.basis) != list(want) or got.basis.ring() is not ring or not got.basis.is_immutable():
            failures.append(f"{what}: the basis {got.basis}, not {want}")
        rows = got.cofactors
        if rows is None or len(rows) != len(got.basis) or any(len(row) != len(gens) for row in rows):
            failures.append(f"{what}: the cofactors {rows}")
            return
        if any(c.parent() is not ring for row in rows for c in row):
            failures.append(f"{what}: cofactors of another ring than {ring}: {rows}")
            return
        sums = [sum((c * f for c, f in zip(row, gens, strict=True)), ring(0)) for row in rows]
        if sums != list(got.basis):
            failures.append(f"{what}: the cofactors {rows} give {sums}, not {got.basis}")

    for field, kind in product(FIELDS, IMPLEMENTATIONS):
        for order in ("degrevlex", "lex", "degrevlex(2),degrevlex(2)"):
            R = PolynomialRing(field, "a,b,c,d", order=order, **kind)
            a, b, c, d = R.gens()
            where = f"{field}, {order}, {kind or 'Singular'}"
            check(Cyclic(R), f"cyclic-4 over {where}")
            check(Katsura(R), f"katsura-3 over {where}")
            fractions = [a**2 - field(1) / 2 * b * c + 3, field(2) / 3 * a * b - d, c**2 - a + d**2]
            check(R.ideal(fractions), f"fractions over {where}")
            check(R.ideal([a - 1, R(0), b**2 + 1]), f"a zero generator over {where}")
            check(R.ideal([a * b - 1, a]), f"the unit ideal over {where}")
            check(R.ideal(R(0)), f"the zero ideal over {where}")
            check(R.ideal([]), f"no generators over {where}")

    set_random_seed(BOOLEAN_SEED)
    for order in ORDERS:
        B = BooleanPolynomialRing(4, "a,b,c,d", order=order)
        for k in range(BOOLEAN_SYSTEMS):
            gens = [B.random_element(degree=2, terms=4) for _ in range(2)]
            check(B.ideal(gens), f"Boolean system {k} {gens}, {order}")
        a = B.gen(0)
        check(B.ideal([a + 1, a]), f"the Boolean unit ideal, {order}")
        for zero in (B.ideal(B(0)), B.ideal([])):
            check(zero, f"the Boolean zero ideal, {order}")

    K = Katsura(PolynomialRing(QQ, "a,b,c,d"))
    check(K, "the exact checker", checker=0)
    check(K, "exact reduction", exact_reduction=True)
    plain = grobx_sage.groebner(K, seed=1)
    if plain.cofactors is not None or plain.report is not None or plain.sink_error is not None or plain.seed != 1:
        failures.append(f"without a switch: {plain}")
    if not grobx_sage.groebner(K, report=True).report:
        failures.append("report=True: no report")
    path = tmp_path / "report"
    if not grobx_sage.groebner(K, report_file=path).report or not path.read_text():
        failures.append("report_file: no report")
    hard = Cyclic(PolynomialRing(GF(65521), HARD, "x"))
    for ideal, kind_raised, options in (
        (hard, grobx.Stopped, {"deadline": DEADLINE_MS}),
        (list(K.gens()), TypeError, {}),
        (K, OSError, {"report_file": tmp_path / "missing" / "report"}),
    ):
        try:
            grobx_sage.groebner(ideal, cofactors=True, **options)
        except Exception as e:
            if type(e) is not kind_raised:
                failures.append(f"{options}: raised {e!r}, not {kind_raised.__name__}")
        else:
            failures.append(f"{options}: raised nothing, not {kind_raised.__name__}")

    assert not failures, "\n".join(failures)
