"""grobx_sage -- reduced Gröbner bases of Sage's polynomial ideals, computed by grobx.

`groebner_basis(I)` is called as Sage's `I.groebner_basis()` is and returns what Sage's returns, for the
fields and orders grobx computes in. `groebner(I)` returns a `Result`, which holds the basis and what else
the call was asked for, such as the cofactors. The ideal's polynomials reach grobx as Sage holds them
(`grobx.groebner_sage`), and the results come back as terms, with no text between.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import grobx
from sage.misc.lazy_import import lazy_import
from sage.rings.polynomial.multi_polynomial_ideal import MPolynomialIdeal
from sage.rings.polynomial.multi_polynomial_ring_base import MPolynomialRing_base
from sage.rings.polynomial.multi_polynomial_sequence import PolynomialSequence

lazy_import('sage.rings.polynomial.pbori.pbori', 'BooleanPolynomialRing')

if TYPE_CHECKING:
    import os

    from sage.rings.polynomial.multi_polynomial import MPolynomial
    from sage.rings.polynomial.multi_polynomial_sequence import PolynomialSequence_generic
    from sage.rings.polynomial.term_order import TermOrder

# grobx's name of each term order, by the name Sage's TermOrder keeps. Sage keeps Singular's dp and lp as given,
# and lowercases Dp to dp, so a ring in order="Dp" is grevlex in Sage as it is here.
ORDERS = {"degrevlex": "grevlex", "dp": "grevlex", "deglex": "deglex", "lex": "lex", "lp": "lex"}


@dataclass(frozen=True)
class Result:
    """What `groebner` returns, its attributes those of `grobx.Result`."""

    basis: PolynomialSequence_generic
    # Where the call asked for them: per element of the basis a polynomial of the ring per generator of the ideal,
    # basis[i] == sum(cofactors[i][j] * I.gens()[j]). Else None.
    cofactors: list[list[MPolynomial]] | None
    report: str | None
    sink_error: str | None
    seed: int


def groebner_basis(
    ideal: MPolynomialIdeal,
    *,
    threads: int | None = None,
    seed: int | None = None,
    deadline: int | None = None,
    memory: int | None = None,
    checker: float | None = None,
) -> PolynomialSequence_generic:
    """The reduced Gröbner basis of `ideal` in its ring's term order, as `ideal.groebner_basis()` gives it.

    The ring is a multivariate polynomial ring over QQ or GF(p), p a prime below 2^64, or a Boolean
    polynomial ring, in degrevlex, deglex, lex, or a block order of degrevlex blocks. The basis is an immutable
    sequence of monic polynomials of that ring, the largest leading monomial first. The zero ideal's basis is
    [0]. The keywords are those of `grobx.groebner`, and one left at None takes grobx's default.

    Raises TypeError where `ideal` is no ideal of a multivariate polynomial ring or an argument has a type grobx
    does not take, ValueError for a ring grobx does not compute in or an argument grobx rejects, grobx.Stopped
    where a deadline or memory ceiling stopped the call, grobx.Rejected where the checker rejected the basis,
    and KeyboardInterrupt on Ctrl-C once grobx has stopped.
    """
    return groebner(ideal, threads=threads, seed=seed, deadline=deadline, memory=memory, checker=checker).basis


def groebner(
    ideal: MPolynomialIdeal,
    *,
    threads: int | None = None,
    seed: int | None = None,
    deadline: int | None = None,
    memory: int | None = None,
    checker: float | None = None,
    cofactors: bool = False,
    exact_reduction: bool = False,
    report: bool = False,
    report_file: str | os.PathLike[str] | None = None,
) -> Result:
    """The basis `groebner_basis` returns for `ideal`, with what else the call returns, as `grobx.groebner` does.

    The keywords are those of `grobx.groebner` but `order`, which the ring gives, and `cancel`, whose place
    Ctrl-C takes. Raises what `groebner_basis` raises, and OSError where `report_file` cannot be created.
    """
    if not isinstance(ideal, MPolynomialIdeal):
        raise TypeError(
            "grobx_sage takes an ideal R.ideal(F) of a multivariate polynomial ring, "
            f"PolynomialRing(K, 'x', 1) for one variable, not {type(ideal).__name__}"
        )
    ring = ideal.ring()
    if not isinstance(ring, MPolynomialRing_base):
        raise ValueError(f"grobx computes in rings PolynomialRing(K, names), not in {ring}")
    given = {"threads": threads, "seed": seed, "deadline": deadline, "memory": memory, "checker": checker}
    options: dict[str, object] = {k: v for k, v in given.items() if v is not None}
    options |= {
        "cofactors": cofactors,
        "exact_reduction": exact_reduction,
        "report": report,
        "report_file": report_file,
    }
    if isinstance(ring, BooleanPolynomialRing):
        return boolean_groebner(ideal, options)
    return ring_groebner(ideal, options)


def ring_groebner(ideal: MPolynomialIdeal, options: dict[str, object]) -> Result:
    """The result `groebner` returns for `ideal`, an ideal of a ring other than a Boolean ring."""
    ring = ideal.ring()
    check_field(ring)
    order = grobx_order(ring.term_order())
    answer = grobx.groebner_sage(list(ideal.gens()), order=order, **options)
    # grobx gives the smallest leading monomial first, and over QQ integer coefficients.
    elements = [ring(e) for e in reversed(sage_basis(answer))]
    scales = [~g.lc() for g in elements]
    basis = [g * s for g, s in zip(elements, scales, strict=True)]
    cofactors = None
    if answer.cofactors is not None:
        rows = zip(reversed(answer.cofactors), scales, strict=True)
        cofactors = [[ring(c) * s for c in row] for row, s in rows]
    return result_of(ideal, basis, cofactors, answer)


def boolean_groebner(ideal: MPolynomialIdeal, options: dict[str, object]) -> Result:
    """The result `groebner` returns for `ideal`, an ideal of a Boolean ring.

    The Boolean ring is its cover ring GF(2)[x], in the same term order, modulo the field equations
    x^2 + x. The cover ring's reduced basis of the ideal and the field equations holds the field equation of
    each variable that no other leading monomial divides, and multilinear elements. The field equations map
    to 0 in the Boolean ring, and the multilinear elements are the Boolean basis, in Sage's order.
    """
    ring = ideal.ring()
    cover = ring.cover_ring()
    generators = [cover(f) for f in ideal.gens()]
    lifted = ring_groebner(cover.ideal(generators + [x**2 + x for x in cover.gens()]), options)
    kept = [(i, g) for i, g in enumerate(map(ring, lifted.basis)) if g != 0]
    cofactors = None
    if lifted.cofactors is not None:
        # The field equations' cofactors, the last of each row, go with them.
        cofactors = [[ring(c) for c in lifted.cofactors[i][: len(generators)]] for i, _ in kept]
    return result_of(ideal, [g for _, g in kept], cofactors, lifted)


def result_of(
    ideal: MPolynomialIdeal,
    basis: list[MPolynomial],
    cofactors: list[list[MPolynomial]] | None,
    answer: grobx.SageResult | Result,
) -> Result:
    """The result of `basis` and `cofactors`, polynomials of `ideal`'s ring, with `answer`'s other attributes."""
    ring = ideal.ring()
    # The zero ideal's basis is [0], as Sage gives it; Sage's own Boolean groebner_basis raises IndexError there.
    if not basis:
        basis = [ring(0)]
        if cofactors is not None:
            cofactors = [[ring(0)] * len(ideal.gens())]
    sequence = PolynomialSequence(ring, basis, immutable=True)
    return Result(sequence, cofactors, answer.report, answer.sink_error, answer.seed)


def check_field(ring: MPolynomialRing_base) -> None:
    """Raises ValueError where `ring`'s base ring is neither QQ nor GF(p); grobx checks the bound p < 2^64."""
    field = ring.base_ring()
    if not field.is_prime_field():
        raise ValueError(f"grobx computes over QQ and GF(p), p a prime, not over {field}")


def grobx_order(order: TermOrder) -> str:
    """grobx's name of the term order `order`."""
    name = order.name()
    if name in ORDERS:
        return ORDERS[name]
    if name == "block" and all(ORDERS.get(b.name()) == "grevlex" for b in order.blocks()):
        return "block:" + ",".join(str(len(b)) for b in order.blocks()[:-1])
    raise ValueError(f"grobx computes in degrevlex, deglex, lex, and blocks of degrevlex, not in {order}")


def sage_basis(result: grobx.SageResult) -> list[dict[tuple[int, ...], int]]:
    """The basis of `result`; where a bound stopped the call or the checker rejected the basis,
    grobx.Stopped or grobx.Rejected as grobx.groebner raises them."""
    seed, report, sink_error = result.seed, result.report, result.sink_error
    if (stopped := result.stopped) is not None:
        message = f"Stopped: the call stopped at its {stopped} (seed {seed})"
        raise grobx.Stopped(message, stopped, seed, report, sink_error)
    if result.certified is False:
        flaw = result.flaw or ""
        message = f"Rejected: the checker rejected the basis (seed {seed}): {flaw}"
        raise grobx.Rejected(message, flaw, seed, report, sink_error)
    if result.basis is None:
        raise grobx.Error("grobx returned no basis and named no bound that stopped it")
    return result.basis
